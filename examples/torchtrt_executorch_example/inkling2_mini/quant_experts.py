# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Keep Inkling 2 Mini's experts in the checkpoint's own NVFP4 (layers 0-19) and MXFP8 (layers 20-23) format.

transformers dequantizes them to bfloat16 on load. This puts the packed checkpoint tensors back
and computes each expert weight with Torch-TensorRT's dequantize op, so eager results are the
same and Torch-TensorRT can run the experts with a kernel that reads the packed weights.
"""
import re

import torch
from safetensors import safe_open
from torch_tensorrt.dynamo.conversion import experts_custom_op  # noqa: F401

PREFIX = "model.llm.layers.{}.mlp.experts."


def _quantized_class(base):
    class QuantizedExperts(base):
        @property
        def gate_up_proj(self):
            return self._dequantize("gate_up")

        @property
        def down_proj(self):
            return self._dequantize("down")

        def _dequantize(self, proj):
            if self.quant_format == "nvfp4":
                return torch.ops.tensorrt.dequantize_nvfp4_experts(
                    getattr(self, f"{proj}_weight"),
                    getattr(self, f"{proj}_scale"),
                    getattr(self, f"{proj}_scale_2"),
                    torch.bfloat16,
                )
            return torch.ops.tensorrt.dequantize_mxfp8_experts(
                getattr(self, f"{proj}_weight"),
                getattr(self, f"{proj}_scale"),
                torch.bfloat16,
            )

    QuantizedExperts.__name__ = "Quantized" + base.__name__
    return QuantizedExperts


def quantize_experts(model, checkpoint_file):
    f = safe_open(checkpoint_file, "pt")
    swapped = {}
    for name, module in model.named_modules():
        m = re.search(r"layers\.(\d+)\.mlp\.experts$", name)
        if not m or not hasattr(module, "gate_up_proj"):
            continue
        layer, device = int(m.group(1)), module.gate_up_proj.device
        p = PREFIX.format(layer)
        nvfp4 = p + "w13_weight_amax" in f.keys()
        for proj, key in (("gate_up", "w13"), ("down", "w2")):
            w, s = f.get_tensor(p + key + "_weight"), f.get_tensor(
                p + key + "_weight_scale"
            )
            if key == "w13":
                # The checkpoint interleaves gate and up rows; transformers splits them into halves.
                rows = w.shape[1]
                order = torch.cat([torch.arange(0, rows, 2), torch.arange(1, rows, 2)])
                w, s = w[:, order].contiguous(), s[:, order].contiguous()
            delattr(module, f"{proj}_proj")
            module.register_buffer(f"{proj}_weight", w.to(device))
            module.register_buffer(f"{proj}_scale", s.to(device))
            if nvfp4:
                g = (
                    f.get_tensor(p + key + "_weight_amax").float()
                    / f.get_tensor(p + key + "_weight_outer_scale_denominator").float()
                )
                module.register_buffer(f"{proj}_scale_2", g.to(device))
        module.quant_format = "nvfp4" if nvfp4 else "mxfp8"
        base = type(module)
        if base not in swapped:
            swapped[base] = _quantized_class(base)
        module.__class__ = swapped[base]
    torch.cuda.empty_cache()
    return model
