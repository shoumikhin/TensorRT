# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Optional, Sequence, Tuple, Union

import tensorrt as trt
import torch
from tensorrt import ITensor as TRTTensor
from torch.fx.node import Target
from torch_tensorrt.dynamo._SourceIR import SourceIR
from torch_tensorrt.dynamo.conversion import impl
from torch_tensorrt.dynamo.conversion._ConversionContext import ConversionContext
from torch_tensorrt.dynamo.conversion.converter_utils import (
    cast_trt_tensor,
    get_axes_for_reduce_op,
    get_positive_dim,
    get_trt_tensor,
    set_layer_name,
)
from torch_tensorrt.dynamo.utils import DYNAMIC_DIM


def _reduce_0d_as_1d(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input_val: TRTTensor,
    dim: Union[int, Sequence[int]],
    keepdim: bool,
) -> Tuple[TRTTensor, Union[int, Sequence[int]], bool]:
    """TensorRT cannot reduce a 0-d tensor, so reduce it as shape (1,) along that dim. That
    gives the 0-d result PyTorch returns whatever keepdim says."""
    if len(input_val.shape) != 0:
        return input_val, dim, keepdim
    input_val = impl.shuffle.reshape(
        ctx, target, source_ir, f"{name}_1d", input_val, (1,)
    )
    return input_val, 0, False


def _narrows(
    input_dtype: Optional[trt.DataType], output_dtype: Optional[torch.dtype]
) -> bool:
    # Whether an extremum reduced in int64 goes back to its bool or int32 input dtype.
    return bool(
        input_dtype == trt.bool
        or (input_dtype == trt.int32 and output_dtype != torch.int64)
    )


def amax(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input_val: TRTTensor,
    dim: Union[int, Sequence[int]] = [],
    keepdim: bool = False,
    output_dtype: Optional[torch.dtype] = None,
) -> TRTTensor:
    input_dtype = input_val.dtype if isinstance(input_val, TRTTensor) else None
    if input_dtype == trt.int8:
        input_val = cast_trt_tensor(ctx, input_val, trt.float32, name)
    elif input_dtype in (trt.bool, trt.int32):
        # TensorRT reductions reject bool and round int32 through float32 past 2**24,
        # but reduce int64 exactly. The result keeps the graph's dtype, which can be
        # int64 for an int32 engine tensor such as an argmax.
        input_val = cast_trt_tensor(ctx, input_val, trt.int64, name)

    if isinstance(dim, (tuple, list)) and len(dim) == 0:
        dim = tuple(range(len(input_val.shape)))

    input_val, dim, keepdim = _reduce_0d_as_1d(
        ctx, target, source_ir, name, input_val, dim, keepdim
    )
    layer = ctx.net.add_reduce(
        input_val,
        trt.ReduceOperation.MAX,
        axes=get_axes_for_reduce_op(get_positive_dim(dim, len(input_val.shape))),
        keep_dims=keepdim,
    )
    set_layer_name(layer, target, name, source_ir)
    if _narrows(input_dtype, output_dtype):
        return cast_trt_tensor(ctx, layer.get_output(0), input_dtype, f"{name}_output")
    return layer.get_output(0)


def amin(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input_val: TRTTensor,
    dim: Union[int, Sequence[int]] = [],
    keepdim: bool = False,
    output_dtype: Optional[torch.dtype] = None,
) -> TRTTensor:
    input_dtype = input_val.dtype if isinstance(input_val, TRTTensor) else None
    if input_dtype == trt.int8:
        input_val = cast_trt_tensor(ctx, input_val, trt.float32, name)
    elif input_dtype in (trt.bool, trt.int32):
        # TensorRT reductions reject bool and round int32 through float32 past 2**24,
        # but reduce int64 exactly. The result keeps the graph's dtype, which can be
        # int64 for an int32 engine tensor such as an argmax.
        input_val = cast_trt_tensor(ctx, input_val, trt.int64, name)

    if isinstance(dim, (tuple, list)) and len(dim) == 0:
        dim = tuple(range(len(input_val.shape)))

    input_val, dim, keepdim = _reduce_0d_as_1d(
        ctx, target, source_ir, name, input_val, dim, keepdim
    )
    layer = ctx.net.add_reduce(
        input_val,
        trt.ReduceOperation.MIN,
        axes=get_axes_for_reduce_op(get_positive_dim(dim, len(input_val.shape))),
        keep_dims=keepdim,
    )
    set_layer_name(layer, target, name, source_ir)
    if _narrows(input_dtype, output_dtype):
        return cast_trt_tensor(ctx, layer.get_output(0), input_dtype, f"{name}_output")
    return layer.get_output(0)


def sum(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input_val: TRTTensor,
    dim: Optional[Union[int, Sequence[int]]],
    keepdim: bool,
) -> TRTTensor:
    if (isinstance(input_val, TRTTensor)) and (input_val.dtype == trt.bool):
        input_val = cast_trt_tensor(ctx, input_val, trt.int32, name)

    if dim is None or (isinstance(dim, (tuple, list)) and len(dim) == 0):
        dim = tuple(range(len(input_val.shape)))

    input_val, dim, keepdim = _reduce_0d_as_1d(
        ctx, target, source_ir, name, input_val, dim, keepdim
    )
    reduced_dims = get_positive_dim(dim, len(input_val.shape))
    if isinstance(reduced_dims, int):
        reduced_dims = (reduced_dims,)
    # A sum over a zero-size axis is all zeros. TensorRT fails to build many such reduces,
    # some only when fused with other layers. uint8 keeps the reduce, since Torch-TensorRT
    # cannot build a uint8 zero.
    if input_val.dtype != trt.uint8 and 0 in [input_val.shape[d] for d in reduced_dims]:
        out_shape = []
        for i, s in enumerate(input_val.shape):
            if i in reduced_dims:
                if keepdim:
                    out_shape.append(1)
            elif s == DYNAMIC_DIM:
                out_shape.append(
                    impl.shape.shape(
                        ctx, target, source_ir, f"{name}_dim{i}", input_val, i
                    )
                )
            else:
                out_shape.append(s)
        return impl.slice.expand(
            ctx,
            target,
            source_ir,
            f"{name}_empty",
            get_trt_tensor(ctx, 0, f"{name}_zero", input_val.dtype, min_rank=0),
            out_shape,
        )

    layer = ctx.net.add_reduce(
        input_val,
        trt.ReduceOperation.SUM,
        axes=get_axes_for_reduce_op(reduced_dims),
        keep_dims=keepdim,
    )
    set_layer_name(layer, target, name, source_ir)
    return layer.get_output(0)


def prod(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input_val: TRTTensor,
    dim: Optional[Union[int, Sequence[int]]],
    keepdim: bool,
) -> TRTTensor:
    if dim is None:
        dim = tuple(range(len(input_val.shape)))

    input_val, dim, keepdim = _reduce_0d_as_1d(
        ctx, target, source_ir, name, input_val, dim, keepdim
    )
    layer = ctx.net.add_reduce(
        input_val,
        trt.ReduceOperation.PROD,
        axes=get_axes_for_reduce_op(get_positive_dim(dim, len(input_val.shape))),
        keep_dims=keepdim,
    )
    set_layer_name(layer, target, name, source_ir)
    return layer.get_output(0)


def max(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input_val: TRTTensor,
    dim: Optional[Union[int, Sequence[int]]],
    keepdim: bool,
    return_indices: bool,
    output_dtype: Optional[torch.dtype] = None,
) -> Union[TRTTensor, Tuple[TRTTensor, TRTTensor]]:
    input_dtype = input_val.dtype if isinstance(input_val, TRTTensor) else None
    if input_dtype == trt.int8:
        input_val = cast_trt_tensor(ctx, input_val, trt.float32, name)
    elif input_dtype in (trt.bool, trt.int32):
        # TensorRT reductions reject bool and round int32 through float32 past 2**24,
        # but reduce int64 exactly. The result keeps the graph's dtype, which can be
        # int64 for an int32 engine tensor such as an argmax.
        input_val = cast_trt_tensor(ctx, input_val, trt.int64, name)

    if dim is None:
        dim = tuple(range(len(input_val.shape)))

    input_val, dim, keepdim = _reduce_0d_as_1d(
        ctx, target, source_ir, name, input_val, dim, keepdim
    )
    layer = ctx.net.add_reduce(
        input_val,
        trt.ReduceOperation.MAX,
        axes=get_axes_for_reduce_op(get_positive_dim(dim, len(input_val.shape))),
        keep_dims=keepdim,
    )
    set_layer_name(layer, target, name, source_ir)
    output = layer.get_output(0)
    if _narrows(input_dtype, output_dtype):
        output = cast_trt_tensor(ctx, output, input_dtype, f"{name}_output")

    if return_indices:
        return output, None

    return output


def min(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input_val: TRTTensor,
    dim: Optional[Union[int, Sequence[int]]],
    keepdim: bool,
    return_indices: bool,
    output_dtype: Optional[torch.dtype] = None,
) -> Union[TRTTensor, Tuple[TRTTensor, TRTTensor]]:
    input_dtype = input_val.dtype if isinstance(input_val, TRTTensor) else None
    if input_dtype == trt.int8:
        input_val = cast_trt_tensor(ctx, input_val, trt.float32, name)
    elif input_dtype in (trt.bool, trt.int32):
        # TensorRT reductions reject bool and round int32 through float32 past 2**24,
        # but reduce int64 exactly. The result keeps the graph's dtype, which can be
        # int64 for an int32 engine tensor such as an argmax.
        input_val = cast_trt_tensor(ctx, input_val, trt.int64, name)

    if dim is None:
        dim = tuple(range(len(input_val.shape)))

    input_val, dim, keepdim = _reduce_0d_as_1d(
        ctx, target, source_ir, name, input_val, dim, keepdim
    )
    layer = ctx.net.add_reduce(
        input_val,
        trt.ReduceOperation.MIN,
        axes=get_axes_for_reduce_op(get_positive_dim(dim, len(input_val.shape))),
        keep_dims=keepdim,
    )
    set_layer_name(layer, target, name, source_ir)
    output = layer.get_output(0)
    if _narrows(input_dtype, output_dtype):
        output = cast_trt_tensor(ctx, output, input_dtype, f"{name}_output")

    if return_indices:
        return output, None

    return output


def mean(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input_val: TRTTensor,
    dim: Optional[Union[int, Sequence[int]]],
    keepdim: bool,
) -> TRTTensor:
    if (isinstance(input_val, TRTTensor)) and (
        input_val.dtype in (trt.int8, trt.int32, trt.int64)
    ):
        input_val = cast_trt_tensor(ctx, input_val, trt.float32, name)

    if dim is None or (isinstance(dim, (tuple, list)) and len(dim) == 0):
        dim = tuple(range(len(input_val.shape)))

    input_val, dim, keepdim = _reduce_0d_as_1d(
        ctx, target, source_ir, name, input_val, dim, keepdim
    )
    layer = ctx.net.add_reduce(
        input_val,
        trt.ReduceOperation.AVG,
        axes=get_axes_for_reduce_op(get_positive_dim(dim, len(input_val.shape))),
        keep_dims=keepdim,
    )
    set_layer_name(layer, target, name, source_ir)
    return layer.get_output(0)


def any(
    ctx: ConversionContext,
    target: Target,
    source_ir: Optional[SourceIR],
    name: str,
    input_val: TRTTensor,
    dim: Union[int, Optional[Sequence[int]]] = None,
    keepdim: bool = False,
) -> TRTTensor:
    if (isinstance(input_val, TRTTensor)) and (input_val.dtype == trt.bool):
        input_val = cast_trt_tensor(ctx, input_val, trt.int32, f"{name}_cast")

    # abs of the int64 minimum overflows to itself, which is not above 0.
    nonzero = cast_trt_tensor(
        ctx,
        impl.elementwise.ne(ctx, target, source_ir, f"{name}_ne", input_val, 0),
        trt.int32,
        f"{name}_nonzero",
    )
    if dim is None:
        dim = []
    elif isinstance(dim, int):
        dim = [dim]

    max_out = amax(ctx, target, source_ir, f"{name}_amax", nonzero, dim, keepdim)

    return cast_trt_tensor(ctx, max_out, trt.bool, f"{name}_cast_to_bool")
