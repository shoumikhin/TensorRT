# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Export Inkling 2 Mini to ExecuTorch with TensorRT, time its decoding, and check it against PyTorch.

python inkling2_mini.py reference   # PyTorch logits to compare against
python inkling2_mini.py export      # writes inkling2_mini.pte and inkling2_mini.ptd
python inkling2_mini.py bench       # decode time per token after a 1024-token prompt
python inkling2_mini.py accuracy    # ExecuTorch + TensorRT against the reference logits
"""

import argparse
import json
import statistics
import threading
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from inkling_export import DecodeStep
from transformers import AutoTokenizer
from transformers.models.inkling2_loop import Inkling2LoopForCausalLM

parser = argparse.ArgumentParser()
parser.add_argument("step", choices=["reference", "export", "bench", "accuracy"])
parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
parser.add_argument("--revision", default="ed40e7da625f594fc9c4990f5f66be24873c22d7")
parser.add_argument("--out", type=Path, default=Path("inkling2_mini_out"))
parser.add_argument(
    "--max-len",
    type=int,
    default=2048,
    help="KV cache length, the longest prompt plus output",
)
parser.add_argument(
    "--prompt-len", type=int, default=1024, help="random prompt tokens for bench"
)
parser.add_argument(
    "--new-tokens", type=int, default=128, help="generated tokens timed by bench"
)
args = parser.parse_args()

args.out.mkdir(parents=True, exist_ok=True)
path = snapshot_download(args.model, revision=args.revision)
tok = AutoTokenizer.from_pretrained(path)
messages = [
    {"role": "user", "content": "Explain in one sentence why the sky is usually blue."}
]
prompt = tok.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
)["input_ids"]
pte, ptd = args.out / "inkling2_mini.pte", args.out / "inkling2_mini.ptd"


def load_model(packed_experts: bool):
    model = Inkling2LoopForCausalLM.from_pretrained(
        path,
        dtype=torch.bfloat16,
        experts_implementation="batched_mm",
        device_map="cuda",
    ).eval()
    if packed_experts:
        from quant_experts import quantize_experts

        quantize_experts(model, f"{path}/model-00001-of-00001.safetensors")
    return model


def load_program(cuda_graphs: bool):
    import torch_tensorrt_executorch_runtime  # noqa: F401
    from executorch.runtime import Runtime

    options = {"TensorRTBackend": {"use_cuda_graphs": cuda_graphs}}
    program = Runtime.get().load_program(pte, data_path=ptd, backend_options=options)
    method = program.load_method("forward")
    return lambda ids, pos: method.execute((ids, pos))[0]


def teacher_forced(step_fn, seq):
    """Logits at every position of one token sequence, fed one token at a time."""
    return torch.stack(
        [
            step_fn(seq[:, i : i + 1], torch.tensor([i]))[0, -1].float().cpu()
            for i in range(seq.shape[1])
        ]
    )


if args.step == "reference":
    # Plain bfloat16 PyTorch: experts dequantized on load and the model's own attention.
    with torch.no_grad():
        step = DecodeStep(load_model(packed_experts=False), args.max_len)
        out = []
        for i in range(prompt.shape[1] + 31):
            ids = (
                prompt[:, i : i + 1]
                if i < prompt.shape[1]
                else torch.tensor([[out[-1]]])
            )
            logits = step(ids.cuda(), torch.tensor([i], device="cuda"))
            if i >= prompt.shape[1] - 1:
                out.append(int(logits[0, -1].float().argmax()))
        seq = torch.tensor([prompt[0].tolist() + out])
        step.reset()
        ref = teacher_forced(lambda t, p: step(t.cuda(), p.cuda()), seq)
    torch.save({"seq": seq, "logits": ref}, args.out / "reference.pt")
    print(f"reference: {seq.shape[1]} positions, text {tok.decode(out)!r}")

if args.step == "export":
    import torch_tensorrt

    with torch.no_grad():
        step = DecodeStep(load_model(packed_experts=True), args.max_len, sink_slot=True)
        example = (prompt[:, :1].cuda(), torch.tensor([0], device="cuda"))
        t0 = time.time()
        exported = torch.export.export(step, example, strict=False)
        trt_gm = torch_tensorrt.dynamo.compile(
            exported,
            arg_inputs=example,
            min_block_size=1,
            truncate_double=True,
            offload_module_to_cpu=True,
            grouped_mm_kernel=True,
            decode_attention_kernel=True,
            matrix_vector_kernel=True,
        )
        torch_tensorrt.save(
            trt_gm,
            str(pte),
            output_format="executorch",
            arg_inputs=example,
            retrace=False,
            zero_copy_kv=True,
            external_engine_data=pte.stem,
        )
    sizes = {p.name: f"{p.stat().st_size / 1e9:.2f} GB" for p in (pte, ptd)}
    print(f"exported in {time.time() - t0:.0f} s: {sizes}")

if args.step == "bench":
    peak = [0]
    done = threading.Event()

    def sample_memory():
        while not done.is_set():
            free, total = torch.cuda.mem_get_info()
            peak[0] = max(peak[0], total - free)
            time.sleep(0.02)

    torch.cuda.init()
    threading.Thread(target=sample_memory, daemon=True).start()
    step_fn = load_program(cuda_graphs=True)
    ids = torch.randint(
        1000, 190000, (1, args.prompt_len), generator=torch.Generator().manual_seed(0)
    )
    for run in range(2):  # the first run warms up
        t = time.perf_counter()
        for i in range(ids.shape[1]):
            logits = step_fn(ids[:, i : i + 1], torch.tensor([i]))
        prompt_s = time.perf_counter() - t
        out, latency = [int(logits[0, -1].float().argmax())], []
        for i in range(ids.shape[1], ids.shape[1] + args.new_tokens - 1):
            t = time.perf_counter()
            logits = step_fn(torch.tensor([[out[-1]]]), torch.tensor([i]))
            out.append(int(logits[0, -1].float().argmax()))
            latency.append(time.perf_counter() - t)
    done.set()
    latency.sort()
    print(
        json.dumps(
            {
                "prompt_tokens": ids.shape[1],
                "prompt_s": round(prompt_s, 2),
                "decode_ms_median": round(statistics.median(latency) * 1000, 2),
                "decode_ms_p10": round(latency[len(latency) // 10] * 1000, 2),
                "decode_ms_p90": round(latency[len(latency) * 9 // 10] * 1000, 2),
                "gpu_peak_gib": round(peak[0] / 2**30, 1),
            },
            indent=1,
        )
    )

if args.step == "accuracy":
    reference = torch.load(args.out / "reference.pt")
    ref = reference["logits"]
    et = teacher_forced(load_program(cuda_graphs=False), reference["seq"])
    top1 = et.argmax(-1) == ref.argmax(-1)
    top2 = (et.argmax(-1)[:, None] == ref.topk(2, -1).indices).any(-1)
    p_ref, p_et = ref.softmax(-1), et.softmax(-1)
    kl = (p_ref * (p_ref.clamp_min(1e-30).log() - p_et.clamp_min(1e-30).log())).sum(-1)
    print(
        f"{len(ref)} positions: same top token {int(top1.sum())}/{len(ref)}, "
        f"top token in the reference's top 2 {int(top2.sum())}/{len(ref)}, mean KL divergence {kl.mean():.2e}"
    )
