# Inkling 2 Mini with ExecuTorch and TensorRT

This folder exports [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), the
mixture-of-experts language model from Thinking Machines, to one ExecuTorch program that runs on
TensorRT. It then times decoding and compares the results with the PyTorch model.

The program is one decoding step. It takes one token and its position, and returns the logits. The
KV cache and the short convolution states live inside the program and are updated in place on the
GPU, so nothing is copied between steps.

What the export turns on:

- **Packed experts.** The checkpoint stores the expert weights in NVFP4 (layers 0 to 19) and MXFP8
  (layers 20 to 23). `quant_experts.py` keeps them packed, and `grouped_mm_kernel=True` multiplies
  them with a kernel that unpacks them on the fly. The engine is about 19 GB instead of 52 GB.
- **One attention call per layer.** The attention sink becomes one extra zero slot at the end of the
  KV cache (`inkling_export.py`), and `decode_attention_kernel=True` runs the one-row attention with
  a split kernel.
- **Matrix vector kernel.** `matrix_vector_kernel=True` runs the linear ops of one token with a
  kernel that reads the weights faster than a general matrix multiply.
- **CUDA graph replay** of each step, at run time.

## Requirements

One GPU with compute capability 8.0 or newer and at least 60 GB of memory (the PyTorch reference
loads the model in bfloat16), Python 3.12, an NVIDIA driver for CUDA 13.0 or newer, and about
100 GB of free disk for the checkpoint and the program. The export needs about 60 GB of host memory and takes about 7 minutes
on an H100.

## Install

This branch is Torch-TensorRT main plus five open pull requests (#5021, #4875, #5092, #5093 and
#5094) and one small fix that lets #5092 run on the current #5021. They change Python code, tests
and docs, no C++, and the nightly wheel of December 8, 2026 was built from this branch's base
commit. So install that nightly and copy this branch's Python package over it:

```bash
pip install --pre "torch==2.16.0.dev20261130+cu132" \
  "torch_tensorrt[executorch]==2.16.0.dev20261208+cu132" \
  "torch_tensorrt_executorch_runtime==0.3.0.dev20261208+cu132" \
  --extra-index-url https://download.pytorch.org/whl/nightly/cu132
git clone -b inkling2-mini-repro https://github.com/shoumikhin/TensorRT
cp -r TensorRT/py/torch_tensorrt/. "$(python -c 'import importlib.util, os; print(os.path.dirname(importlib.util.find_spec("torch_tensorrt").origin))')"
pip install "transformers @ git+https://github.com/shoumikhin/transformers@inkling2-mini-export" tiktoken accelerate
```

A source build of this branch gives the same code. The Transformers branch is the Inkling 2 Mini
pull request plus two small changes to the short convolutions, so that one exported program can
take any number of tokens. They do not change the results.

## Run

```bash
python inkling2_mini.py reference   # PyTorch bfloat16 logits for 58 positions
python inkling2_mini.py export      # writes inkling2_mini_out/inkling2_mini.pte and .ptd
python inkling2_mini.py bench       # decode time per token after a 1024-token prompt
python inkling2_mini.py accuracy    # ExecuTorch + TensorRT against the reference
```

`bench` feeds a random 1024-token prompt one token at a time, then generates 128 tokens and prints
the median time per generated token. `accuracy` feeds the same 58 tokens to both models and counts
the positions where they pick the same next token.

Decoding takes about 10.5 ms per token on an H100. The top token matches the PyTorch model at 55
of 58 positions, and it is in the PyTorch model's top 2 at all 58.
