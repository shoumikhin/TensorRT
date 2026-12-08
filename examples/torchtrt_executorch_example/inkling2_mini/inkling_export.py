# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""One Inkling 2 Mini decoding step as an exportable module, with its cache held in buffers."""

import torch
from torch import nn


class ExportCache:
    """Fixed-size KV and convolution cache with the calls Inkling2Loop makes, for torch.export.

    Positions are absolute (no ring buffer), so the sliding layers are exact up to `max_len` tokens.
    """

    def __init__(self, is_sliding: list[bool], max_len: int, sink_slot: bool = False):
        self.max_len = max_len
        # One extra key/value slot that stays zero: with the sink logit as its mask value, one
        # attention call computes the softmax over [logits, sink] exactly.
        self.slots = max_len + 1 if sink_slot else max_len
        self.layers = [None] * len(is_sliding)  # the model only checks the length
        self.is_sliding = is_sliding
        self.keys, self.values, self.conv = {}, {}, {}
        self.pos = None
        self.allocate = True

    def update(self, key_states, value_states, layer_idx, **kwargs):
        if layer_idx not in self.keys:
            assert self.allocate, f"layer {layer_idx} was not allocated"
            batch, heads, _, _ = key_states.shape
            self.keys[layer_idx] = key_states.new_zeros(
                batch, heads, self.slots, key_states.shape[-1]
            )
            self.values[layer_idx] = value_states.new_zeros(
                batch, heads, self.slots, value_states.shape[-1]
            )
        self.keys[layer_idx].index_copy_(2, self.pos, key_states)
        self.values[layer_idx].index_copy_(2, self.pos, value_states)
        return self.keys[layer_idx], self.values[layer_idx]

    def get_conv_state(self, layer_idx, state_idx=0):
        return self.conv.get((layer_idx, state_idx))

    def update_conv_state(
        self, states, layer_idx, state_idx=0, conv_kernel_size=None, **kwargs
    ):
        # A ring of the last K inputs, token t in slot t % K, shaped [B, C, K, 1] so a decode step writes
        # one slot along dim 2, the same in-place write as the KV cache, instead of rewriting the state.
        key = (layer_idx, state_idx)
        if key not in self.conv:
            assert self.allocate, f"conv state {key} was not allocated"
            self.conv[key] = states.new_zeros(*states.shape[:-1], conv_kernel_size, 1)
        ring = self.conv[key]
        kernel = ring.shape[2]
        states = states.to(ring.dtype)
        slots = torch.arange(kernel, device=ring.device)
        if states.shape[-1] == 1:
            # Decode reads the ring after the write: it then holds exactly the K inputs the convolution
            # needs, and the read makes the write live, which lets the export keep it in place.
            ring = ring.index_copy_(
                2, torch.remainder(self.pos, kernel), states[..., None]
            )
            return ring.index_select(
                2, torch.remainder(self.pos[0] + 1 + slots, kernel)
            ).squeeze(-1)
        state = ring.index_select(
            2, torch.remainder(self.pos[0] - kernel + slots, kernel)
        ).squeeze(-1)
        full = torch.cat([state, states], dim=-1)
        kept = min(states.shape[-1], kernel)
        ring.index_copy_(
            2, torch.remainder(self.pos[-kept:], kernel), full[..., -kept:, None]
        )
        return full

    def is_recording_past(self, layer_idx):
        # Route every token count through update_conv_state, so one graph serves prefill and decode.
        return True

    def get_mask_sizes(self, query_length, layer_idx):
        return self.max_len, 0

    def get_query_offset(self, layer_idx=0):
        return self.pos[0]


def register_sink_slot_attention():
    """Inkling attention as one scaled_dot_product_attention call per layer.

    The cache keeps one more key/value slot than positions, always zero, so its logit is exactly
    its mask value: putting the sink logit there gives the softmax over [logits, sink] that the
    eager attention computes, with grouped key/value heads read in place (no repeat_kv copies).
    Calls without a sink (the block attention residuals) keep the eager attention."""
    from transformers import AttentionInterface
    from transformers.models.inkling2_loop import modeling_inkling2_loop as modeling

    def attention(
        module,
        query,
        key,
        value,
        attention_mask,
        scaling,
        dropout=0.0,
        position_bias=None,
        sinks=None,
        **kwargs,
    ):
        if sinks is None:
            return modeling.eager_attention_forward(
                module,
                query,
                key,
                value,
                attention_mask,
                scaling,
                dropout,
                position_bias,
                sinks,
                **kwargs,
            )
        bias = (
            position_bias if attention_mask is None else position_bias + attention_mask
        )
        bias = torch.cat(
            [bias, sinks.to(bias.dtype).expand(*bias.shape[:-1], 1)], dim=-1
        )
        out = torch.nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=bias.to(query.dtype),
            scale=scaling,
            enable_gqa=query.shape[1] != key.shape[1],
        )
        return out.transpose(1, 2).contiguous(), None

    # transformers rejects attention names that start with "sdpa".
    AttentionInterface.register("inkling_sink_slot", attention)


class DecodeStep(nn.Module):
    """`forward(input_ids[1, T], input_pos[T]) -> logits[1, T, vocab]` with the cache held in buffers."""

    def __init__(self, lm: nn.Module, max_len: int, sink_slot: bool = False):
        super().__init__()
        self.lm = lm
        config = lm.config
        if sink_slot:
            register_sink_slot_attention()
            lm.set_attn_implementation("inkling_sink_slot")
        sliding = [t == "hybrid_sliding" for t in config.layer_types]
        loop = sliding[config.loop_layer_index_start : config.loop_layer_index_end]
        self.window = config.sliding_window_size
        self.cache = ExportCache(
            sliding + loop * (config.loop_num_passes - 1), max_len, sink_slot
        )
        device = next(lm.parameters()).device
        with torch.no_grad():
            self.forward(
                torch.zeros(1, 1, dtype=torch.long, device=device),
                torch.zeros(1, dtype=torch.long, device=device),
            )
        self.cache.allocate = False
        for idx in sorted(self.cache.keys):
            self.register_buffer(
                f"k_{idx}", self.cache.keys[idx].zero_(), persistent=False
            )
            self.register_buffer(
                f"v_{idx}", self.cache.values[idx].zero_(), persistent=False
            )
        self.conv_names = {}
        for layer_idx, state_idx in sorted(self.cache.conv):
            name = f"conv_{layer_idx}_{state_idx}"
            self.register_buffer(
                name, self.cache.conv[(layer_idx, state_idx)].zero_(), persistent=False
            )
            self.conv_names[(layer_idx, state_idx)] = name

    def _bind_buffers(self):
        # Read the buffers through the module so torch.export sees their mutations.
        if not self.cache.allocate:
            self.cache.keys = {
                idx: getattr(self, f"k_{idx}") for idx in self.cache.keys
            }
            self.cache.values = {
                idx: getattr(self, f"v_{idx}") for idx in self.cache.values
            }
            self.cache.conv = {
                key: getattr(self, name) for key, name in self.conv_names.items()
            }

    def forward(self, input_ids: torch.Tensor, input_pos: torch.Tensor) -> torch.Tensor:
        self._bind_buffers()
        self.cache.pos = input_pos
        dtype = self.lm.lm_head.weight.dtype
        kv_pos = torch.arange(self.cache.max_len, device=input_pos.device)
        causal = kv_pos[None, :] <= input_pos[:, None]
        sliding = causal & (kv_pos[None, :] > input_pos[:, None] - self.window)
        zero = torch.zeros((), dtype=dtype, device=input_pos.device)
        neg = torch.full(
            (), torch.finfo(dtype).min, dtype=dtype, device=input_pos.device
        )
        masks = {
            "full_attention": torch.where(causal, zero, neg)[None, None],
            "sliding_attention": torch.where(sliding, zero, neg)[None, None],
            "linear_attention": None,
        }
        out = self.lm(
            input_ids=input_ids,
            position_ids=input_pos[None],
            attention_mask=masks,
            cache=self.cache,
            use_cache=True,
        )
        return out.logits

    def reset(self):
        # Only the cache: the model's own buffers, such as rotary frequencies, must stay.
        for buf in self.buffers(recurse=False):
            buf.zero_()
