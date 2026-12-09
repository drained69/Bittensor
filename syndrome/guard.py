"""Static checks on a submitted decoder model before any validator runs it.

Miners submit ONNX graphs, not code. A model is accepted only if:
  * it uses a small whitelist of standard operators (no loops, no custom ops,
    no external data files),
  * every MatMul/Gemm/Conv uses a fixed weight tensor, so its cost is known,
  * it has one float input of width `task.input_width` and one output.

The model's compute cost is counted exactly, in multiply-accumulate operations
(MACs) per shot. Every validator gets the same number, unlike wall-clock timing,
and the number maps directly onto FPGA or ASIC budgets.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

from .tasks import Task

MAX_MODEL_BYTES = 50 * 1024 * 1024

ALLOWED_OPS = {
    "MatMul", "Gemm", "Add", "Sub", "Mul", "Div", "Relu", "LeakyRelu", "Sigmoid", "Tanh",
    "Gelu", "Concat", "Reshape", "Flatten", "Identity", "Neg", "Clip", "Slice", "Squeeze",
    "Unsqueeze", "Gather", "Conv",
}
WEIGHTED_OPS = {"MatMul", "Gemm", "Conv"}


class ModelRejected(ValueError):
    pass


@dataclass(frozen=True)
class ModelInfo:
    sha256: str
    num_params: int
    macs_per_shot: int


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _static_dims(value_info) -> list[int | None]:
    dims = []
    for d in value_info.type.tensor_type.shape.dim:
        dims.append(d.dim_value if d.HasField("dim_value") else None)
    return dims


def inspect_model(path: str | Path, task: Task) -> ModelInfo:
    path = Path(path)
    size = path.stat().st_size
    if size > MAX_MODEL_BYTES:
        raise ModelRejected(f"model is {size} bytes, limit is {MAX_MODEL_BYTES}")
    try:
        model = onnx.load(str(path), load_external_data=False)
        onnx.checker.check_model(model)
    except Exception as e:  # noqa: BLE001 - any parse failure is a rejection
        raise ModelRejected(f"invalid ONNX file: {e}") from e

    graph = model.graph
    for init in graph.initializer:
        if init.data_location == onnx.TensorProto.EXTERNAL:
            raise ModelRejected("external tensor data is not allowed")
    for opset in model.opset_import:
        if opset.domain not in ("", "ai.onnx"):
            raise ModelRejected(f"custom operator domain {opset.domain!r} is not allowed")

    initializer_names = {i.name for i in graph.initializer}
    real_inputs = [i for i in graph.input if i.name not in initializer_names]
    if len(real_inputs) != 1 or len(graph.output) != 1:
        raise ModelRejected("model must have exactly one input and one output")
    in_dims = _static_dims(real_inputs[0])
    if len(in_dims) != 2 or in_dims[1] != task.input_width:
        raise ModelRejected(f"input must have shape [batch, {task.input_width}], got {in_dims}")
    if real_inputs[0].type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
        raise ModelRejected("input must be float32")

    weights = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    num_params = int(sum(w.size for w in weights.values()))

    inferred = shape_inference.infer_shapes(model)
    shapes = {vi.name: _static_dims(vi) for vi in
              list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output)}

    macs = 0
    for node in graph.node:
        if node.op_type not in ALLOWED_OPS:
            raise ModelRejected(f"operator {node.op_type!r} is not allowed")
        if node.op_type in WEIGHTED_OPS:
            w_name = node.input[1]
            if w_name not in weights:
                raise ModelRejected(f"{node.op_type} must multiply by a fixed weight tensor")
            w = weights[w_name]
            if node.op_type == "Conv":
                out_dims = shapes.get(node.output[0])
                if not out_dims or any(d is None for d in out_dims[2:]):
                    raise ModelRejected("Conv output shape must be static (except batch)")
                # Each output element costs (Cin / group) * prod(kernel) MACs; the weight
                # tensor's shape is (Cout, Cin / group, *kernel), so it already accounts for groups.
                macs += int(np.prod(w.shape[1:], dtype=np.int64)) * int(out_dims[1]) * \
                    int(np.prod(out_dims[2:], dtype=np.int64))
            else:
                if w.ndim != 2:
                    raise ModelRejected(f"{node.op_type} weights must be 2-D")
                # A MatMul on a [batch, k, n] activation applies the weights k times per shot:
                # count every leading non-batch dimension, so reshaping cannot hide compute.
                out_dims = shapes.get(node.output[0])
                if not out_dims or any(d is None for d in out_dims[1:]):
                    raise ModelRejected(f"{node.op_type} output shape must be static (except batch)")
                macs += int(w.shape[0] * w.shape[1]) * int(np.prod(out_dims[1:-1], dtype=np.int64))
        else:
            # Element-wise work: one operation per output element, per shot.
            out_dims = shapes.get(node.output[0])
            if out_dims:
                per_shot = int(np.prod([d for d in out_dims[1:] if d], dtype=np.int64)) if len(out_dims) > 1 else 1
                macs += per_shot

    return ModelInfo(sha256=sha256_file(path), num_params=num_params, macs_per_shot=macs)
