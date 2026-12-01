# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Tensor metadata and symbolic argument helpers shared by kernel frontends."""

from __future__ import annotations

import functools
import logging
from typing import Any, Callable, Optional, Sequence, Set, Tuple

import torch

_LOGGER = logging.getLogger(__name__)


def to_trt_dtype(value: torch.dtype) -> Any:
    """Require an exact TensorRT representation for a compiled pointer dtype."""
    import tensorrt as trt

    from torch_tensorrt._enums import dtype

    try:
        converted = dtype._from(value).to(trt.DataType)
        if dtype._from(converted).to(torch.dtype) == value:
            return converted
    except (TypeError, ValueError):
        pass
    raise ValueError(
        f"Kernel signature dtype {value} has no exact TensorRT representation. "
        "Use a supported dtype; engine precision conversion cannot change a "
        "compiled kernel's pointer types."
    )


def check_aot_dtypes(
    op_name: str,
    aot_fn: Callable[..., Any],
    input_dtypes: Sequence[torch.dtype],
    output_dtypes: Sequence[torch.dtype],
) -> Callable[..., Any]:
    """Check actual engine bindings before invoking a compiled kernel's launch."""
    expected_inputs = tuple(to_trt_dtype(value) for value in input_dtypes)
    expected_outputs = tuple(to_trt_dtype(value) for value in output_dtypes)

    def checked(inputs: Any, outputs: Any, tactic: int) -> Any:
        for kind, actual, expected in (
            ("input", inputs, expected_inputs),
            ("output", outputs, expected_outputs),
        ):
            if len(actual) != len(expected):
                raise ValueError(
                    f"Kernel '{op_name}' expected {len(expected)} {kind} "
                    f"descriptor(s), got {len(actual)}."
                )
            for index, (desc, want) in enumerate(zip(actual, expected)):
                got = getattr(desc, "dtype", None)
                if got != want:
                    raise ValueError(
                        f"Kernel '{op_name}' {kind} {index} descriptor has dtype "
                        f"{got}, but the compiled kernel requires {want}."
                    )
        return aot_fn(inputs, outputs, tactic)

    return checked


# TensorRT launches AOT plugin kernels without CUDA's opt-in for large shared
# memory, so a launch gets at most the CUDA driver's default dynamic shared
# memory limit for its kernel, usually 48 KiB minus the kernel's static arrays,
# and the driver reports the exact limit for each kernel. A larger launch fails
# when the engine runs, and TensorRT reports no reason.
# TODO(upstream-trt): https://github.com/pytorch/TensorRT/issues/5010. When a
# TensorRT release lifts the limit, skip the check on that release and newer
# instead of deleting it, because older releases keep the limit.
AOT_MAX_SHARED_MEM = 48 * 1024
AOT_SHARED_MEM_ISSUE = "https://github.com/pytorch/TensorRT/issues/5010"


def make_pointer_aot_fn(
    op_name: str,
    layout: Any,
    grid: Callable[..., Any],
    block: Tuple[int, int, int],
    shared_mem: int,
    extra_args_fn: Optional[Callable[..., Any]],
    check_target: Callable[[], None],
    *,
    frontend: str,
) -> Callable[..., Any]:
    """Build a checked launch for the pointer / i32 / pointer AOT convention.

    In this release the grid and scalar checks are ``_triton``'s, which name the
    op as a ``triton_op`` whatever ``frontend`` says.
    """
    import tensorrt.plugin as trtp
    from torch_tensorrt.kernels import _triton

    def aot_fn(inputs: Any, outputs: Any, _tactic: int) -> Any:
        check_target()
        dims = _triton.validate_launch_grid(op_name, grid(inputs, outputs))
        dims += (1,) * (3 - len(dims))
        launch = trtp.KernelLaunchParams(
            grid_x=dims[0],
            grid_y=dims[1],
            grid_z=dims[2],
            block_x=block[0],
            block_y=block[1],
            block_z=block[2],
            shared_mem=shared_mem,
        )
        values = [] if extra_args_fn is None else extra_args_fn(inputs, outputs)
        extras = _triton.make_symint32_args(op_name, layout.scalars, values)
        return launch, extras

    return check_aot_dtypes(
        op_name,
        aot_fn,
        [param.dtype for param in layout.inputs],
        [param.dtype for param in layout.outputs],
    )


def shared_mem_limit_message(shared_mem: int, max_shared_mem: int) -> str:
    """Say why a launch with ``shared_mem`` bytes of dynamic shared memory fails."""
    return (
        f"needs {shared_mem} bytes of dynamic shared memory, but it can use at most "
        f"{max_shared_mem} bytes, because TensorRT launches plugin kernels without "
        f"CUDA's opt-in for large shared memory ({AOT_SHARED_MEM_ISSUE})"
    )


# Kernels (PTX, entry, GPU) whose limit could not be read, already reported.
_UNREAD_SHARED_MEM_LIMITS: Set[Tuple[str, str, Optional[int]]] = set()


def read_max_shared_mem(ptx: str, kernel_name: str) -> Optional[int]:
    """Read the entry's dynamic shared memory limit from the CUDA driver.

    Loading the PTX creates a CUDA context on the current GPU, so callers read
    the limit only while a graph is converted or an engine is built. A limit
    that was read is kept per kernel and GPU. Returns None, after one warning,
    when cuda-python is missing or fails, or the driver cannot load the PTX,
    and the next call tries again.
    """
    # load_ptx reads on the current GPU, so the GPU is part of the cache key.
    device = torch.cuda.current_device() if torch.cuda.is_available() else None
    try:
        return _read_max_shared_mem(ptx, kernel_name, device)
    except RuntimeError as exc:
        if (ptx, kernel_name, device) not in _UNREAD_SHARED_MEM_LIMITS:
            _UNREAD_SHARED_MEM_LIMITS.add((ptx, kernel_name, device))
            _LOGGER.warning(
                "Could not read the shared memory limit of kernel '%s', because %s. A "
                "launch over the limit, usually 48 KiB minus the kernel's static shared "
                "memory, fails when the engine runs (%s).",
                kernel_name,
                exc,
                AOT_SHARED_MEM_ISSUE,
            )
        return None


@functools.lru_cache(maxsize=None)
def _read_max_shared_mem(ptx: str, kernel_name: str, device: Optional[int]) -> int:
    # Raises instead of returning a failure, because lru_cache would keep it.
    try:
        error, max_shared_mem = load_ptx(ptx, kernel_name)
    except ImportError as exc:
        raise RuntimeError("cuda-python is not installed") from exc
    except Exception as exc:
        # For example cuda-python bindings that do not match the driver. The
        # limit only adds a check, so failing to read it must not fail a build.
        raise RuntimeError(f"cuda-python failed: {exc}") from exc
    if int(error) != 0:
        raise RuntimeError(f"the CUDA driver could not load its PTX ({error})")
    return int(max_shared_mem)


def require_eager_fn_above_shared_mem_limit(
    op_name: str,
    frontend: str,
    shared_mem: int,
    eager_fn: Optional[Callable[..., Any]],
    max_shared_mem: int = AOT_MAX_SHARED_MEM,
) -> None:
    """Fail registration when neither TensorRT nor PyTorch could run the op.

    With an ``eager_fn``, warn instead that the op only runs in PyTorch.
    ``max_shared_mem`` is the most dynamic shared memory the kernel can launch with.
    """
    if shared_mem <= max_shared_mem:
        return
    reason = shared_mem_limit_message(shared_mem, max_shared_mem)
    if eager_fn is not None:
        _LOGGER.warning(
            "%s '%s' %s, so the op is never lowered to TensorRT and can only run "
            "through its eager_fn. To run it in TensorRT, use a kernel "
            "configuration that needs less, for example fewer pipeline stages or "
            "smaller tiles.",
            frontend,
            op_name,
            reason,
        )
        return
    raise RuntimeError(
        f"{frontend} '{op_name}' {reason}, and without an eager_fn the op has no "
        "PyTorch fallback. Use a kernel configuration that needs less, for "
        "example fewer pipeline stages or smaller tiles, or pass an eager_fn."
    )


def make_dtype_capability_validator(
    op_name: str,
    frontend: str,
    input_dtypes: Sequence[Optional[torch.dtype]],
    output_dtypes: Sequence[Optional[torch.dtype]],
    user_validator: Optional[Callable[..., bool]] = None,
    *,
    shared_mem: int = 0,
    read_limit: Optional[Callable[[], int]] = None,
) -> Callable[..., bool]:
    """Decline conversion unless every tensor matches the compiled kernel ABI.

    Also declines a kernel whose dynamic ``shared_mem`` is over the most it can
    launch with in TensorRT. ``read_limit()`` returns that limit and is called
    only for a kernel that needs some. Without it, the limit is
    ``AOT_MAX_SHARED_MEM``.
    """

    def _value(node: Any) -> Any:
        meta = getattr(node, "meta", None)
        return meta.get("val") if isinstance(meta, dict) else None

    def _reject(reason: str, *args: Any) -> bool:
        # A declined op falls back to PyTorch; warn so that missing eager
        # implementations do not hide the reason for the eventual CUDA error.
        _LOGGER.warning(
            "Not lowering '%s' to its %s plugin: " + reason,
            op_name,
            frontend,
            *args,
        )
        return False

    def _validator(node: Any, settings: Any = None) -> bool:
        if user_validator is not None and not user_validator(node, settings):
            return False
        if shared_mem:
            limit = AOT_MAX_SHARED_MEM if read_limit is None else read_limit()
            if shared_mem > limit:
                return _reject(
                    "its kernel %s. Use a kernel configuration that needs less, for "
                    "example fewer pipeline stages or smaller tiles.",
                    shared_mem_limit_message(shared_mem, limit),
                )

        args = getattr(node, "args", None)
        if not isinstance(args, (tuple, list)):
            return _reject("FX node has no positional argument metadata.")
        produced = _value(node)
        outputs = list(produced) if isinstance(produced, (tuple, list)) else [produced]
        for kind, actual, expected in (
            ("input", [_value(arg) for arg in args], input_dtypes),
            ("output", outputs, output_dtypes),
        ):
            if len(actual) != len(expected):
                return _reject(
                    "expected %d tensor %s(s), but metadata describes %d.",
                    len(expected),
                    kind,
                    len(actual),
                )
            for index, (got, want) in enumerate(zip(actual, expected)):
                if not isinstance(got, torch.Tensor):
                    return _reject(
                        "%s %d has no Tensor metadata; refusing an unchecked "
                        "pointer binding.",
                        kind,
                        index,
                    )
                if got.dtype != want:
                    return _reject(
                        "%s %d is %s but the kernel was compiled for %s.",
                        kind,
                        index,
                        got.dtype,
                        want,
                    )
                if want == torch.float64 and getattr(
                    settings, "truncate_double", False
                ):
                    return _reject(
                        "%s %d would be bound as float32 with truncate_double=True, "
                        "but the kernel was compiled for float64.",
                        kind,
                        index,
                    )
        return True

    return _validator


def constant_int(value: Any) -> Optional[int]:
    """Read a concrete TensorRT expression without evaluating a symbolic one."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    try:
        is_constant = value.is_constant
        if callable(is_constant):  # raw trt.IDimensionExpr API
            is_constant = is_constant()
        if is_constant:
            getter = getattr(value, "constant_value", None)
            getter = getter if getter is not None else value.get_constant_value
            return int(getter() if callable(getter) else getter)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        # TRT 11.2's public accessor can reference an unset _is_dummy field.
        # Its wrapped IDimensionExpr remains usable in an expression builder.
        try:
            expr = value._expr
            if expr is not None and expr.is_constant():
                return int(expr.get_constant_value())
        except (AttributeError, RuntimeError, TypeError, ValueError):
            pass
    return None


def as_symint32(value: Any, trtp: Any) -> Any:
    """Keep symbolic values intact; AOT extras require the typed i32 wrapper."""
    return value if isinstance(value, trtp.SymInt32) else trtp.SymInt32(value)


def pack_symint32_args(values: Sequence[Any], trtp: Any) -> Any:
    """Pack validated arguments without SymIntExprs converting ints to its base type."""
    args = trtp.SymIntExprs(len(values))
    for index, value in enumerate(values):
        args[index] = as_symint32(value, trtp)
    return args


def load_ptx(ptx: str, kernel_name: str) -> Tuple[Any, int]:
    """JIT the module with the driver and resolve its expected entry.

    Returns the driver's result and the most dynamic shared memory in bytes that
    the entry can launch with without CUDA's opt-in, which is 0 on an error.
    """
    try:
        from cuda.bindings import driver as cuda
    except ImportError:  # cuda-python < 12.8
        from cuda import cuda

    # cuModuleLoadData needs a current context. Asking PyTorch for its current
    # stream establishes the primary context without allocating a tensor.
    torch.cuda.init()
    torch.cuda.current_stream()

    err, module = cuda.cuModuleLoadData(ptx.encode("utf-8"))
    if err != cuda.CUresult.CUDA_SUCCESS:
        return err, 0
    try:
        err, function = cuda.cuModuleGetFunction(module, kernel_name.encode())
        if err != cuda.CUresult.CUDA_SUCCESS:
            return err, 0
        err, max_shared_mem = cuda.cuFuncGetAttribute(
            cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            function,
        )
        if err != cuda.CUresult.CUDA_SUCCESS:
            return err, 0
        return err, max_shared_mem
    finally:
        cuda.cuModuleUnload(module)
