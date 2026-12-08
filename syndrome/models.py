"""Reference miner tooling: train a residual MLP decoder in numpy and export it to ONNX.

The model reads the detector bits plus PyMatching's prediction (last input
column). It learns *when PyMatching is wrong*: the hidden network outputs a
"flip" logit, and the exported graph turns it into a final prediction:

    final_logit = flip_logit * (1 - 2 * pymatching_prediction)

An untrained network is therefore never worse than PyMatching, and every bit of
improvement is learned on top of the state of the art.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .data import generate
from .tasks import TASKS, Task

OPSET = 17


def _io(task: Task):
    x = helper.make_tensor_value_info("syndrome", TensorProto.FLOAT, ["batch", task.input_width])
    y = helper.make_tensor_value_info("logit", TensorProto.FLOAT, ["batch", 1])
    return x, y


def _hint_nodes(task: Task):
    """Nodes that read the PyMatching column and compute sign = 1 - 2*hint."""
    sel = np.zeros((task.input_width, 1), np.float32)
    sel[-1, 0] = 1.0
    inits = [
        numpy_helper.from_array(sel, "hint_select"),
        numpy_helper.from_array(np.array([1.0], np.float32), "one"),
        numpy_helper.from_array(np.array([2.0], np.float32), "two"),
    ]
    nodes = [
        helper.make_node("MatMul", ["syndrome", "hint_select"], ["hint"]),
        helper.make_node("Mul", ["hint", "two"], ["hint2"]),
        helper.make_node("Sub", ["one", "hint2"], ["sign"]),
    ]
    return nodes, inits


def _save(nodes, inits, task: Task, path: str | Path, name: str) -> Path:
    x, y = _io(task)
    graph = helper.make_graph(nodes, name, [x], [y], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], producer_name="syndrome")
    model.ir_version = 8
    onnx.checker.check_model(model)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def export_reference(task: Task | str, path: str | Path) -> Path:
    """A model that just repeats PyMatching. Useful as a template; it earns nothing."""
    task = TASKS[task] if isinstance(task, str) else task
    nodes, inits = _hint_nodes(task)
    inits.append(numpy_helper.from_array(np.array([[-10.0]], np.float32), "neg_scale"))
    nodes.append(helper.make_node("Mul", ["sign", "neg_scale"], ["logit"]))
    # sign = +1 when hint=0 -> logit -10 (no flip); sign = -1 when hint=1 -> logit +10.
    return _save(nodes, inits, task, path, "reference")


def export_mlp(task: Task | str, params: list[np.ndarray], path: str | Path) -> Path:
    """params = [W1, b1, W2, b2, ..., Wk, bk]; ReLU between layers; last layer has 1 output."""
    task = TASKS[task] if isinstance(task, str) else task
    nodes, inits = _hint_nodes(task)
    cur = "syndrome"
    n_layers = len(params) // 2
    for i in range(n_layers):
        w, b = params[2 * i].astype(np.float32), params[2 * i + 1].astype(np.float32)
        inits += [numpy_helper.from_array(w, f"W{i}"), numpy_helper.from_array(b, f"b{i}")]
        nodes += [
            helper.make_node("MatMul", [cur, f"W{i}"], [f"mm{i}"]),
            helper.make_node("Add", [f"mm{i}", f"b{i}"], [f"z{i}"]),
        ]
        cur = f"z{i}"
        if i < n_layers - 1:
            nodes.append(helper.make_node("Relu", [cur], [f"h{i}"]))
            cur = f"h{i}"
    nodes.append(helper.make_node("Mul", [cur, "sign"], ["logit"]))
    return _save(nodes, inits, task, path, "residual_mlp")


def _forward(params, x):
    acts = [x]
    pre = []
    h = x
    n = len(params) // 2
    for i in range(n):
        z = h @ params[2 * i] + params[2 * i + 1]
        pre.append(z)
        h = np.maximum(z, 0) if i < n - 1 else z
        acts.append(h)
    return pre, acts


def train_mlp(
    task: Task | str,
    hidden: tuple[int, ...] = (128, 128),
    shots: int = 800_000,
    epochs: int = 6,
    lr: float = 1e-3,
    batch_size: int = 512,
    seed: int = 0,
    log=print,
) -> list[np.ndarray]:
    """Train on self-generated data drawn from the task's published noise ranges."""
    task = TASKS[task] if isinstance(task, str) else task
    rng = np.random.default_rng(seed)
    t0 = time.time()
    data = generate(task, seed=seed + 1_000_003, shots=shots, noise_draws=64)
    x = data.model_input()
    y = (data.observable != data.reference).astype(np.float32)[:, None]  # target: is PyMatching wrong?
    n_val = min(50_000, len(x) // 10)
    xv, yv, xt, yt = x[:n_val], y[:n_val], x[n_val:], y[n_val:]
    log(f"[{task.task_id}] generated {len(x)} shots in {time.time() - t0:.1f}s; "
        f"PyMatching error rate {np.mean(data.observable != data.reference):.4f}")

    sizes = [x.shape[1], *hidden, 1]
    params: list[np.ndarray] = []
    for i in range(len(sizes) - 1):
        last = i == len(sizes) - 2
        w = np.zeros((sizes[i], sizes[i + 1]), np.float32) if last else \
            rng.normal(0, np.sqrt(2 / sizes[i]), (sizes[i], sizes[i + 1])).astype(np.float32)
        b = np.full(sizes[i + 1], -4.0 if last else 0.0, np.float32)
        params += [w, b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    step = 0
    for ep in range(epochs):
        order = rng.permutation(len(xt))
        for i in range(0, len(xt), batch_size):
            idx = order[i:i + batch_size]
            xb, yb = xt[idx], yt[idx]
            pre, acts = _forward(params, xb)
            g = (1 / (1 + np.exp(-acts[-1])) - yb) / len(idx)
            grads = [None] * len(params)
            for layer in range(len(params) // 2 - 1, -1, -1):
                grads[2 * layer] = acts[layer].T @ g
                grads[2 * layer + 1] = g.sum(0)
                if layer > 0:
                    g = (g @ params[2 * layer].T) * (pre[layer - 1] > 0)
            step += 1
            for k, gk in enumerate(grads):
                m[k] = 0.9 * m[k] + 0.1 * gk
                v[k] = 0.999 * v[k] + 0.001 * gk * gk
                params[k] -= lr * (m[k] / (1 - 0.9**step)) / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)
        _, acts = _forward(params, xv)
        flip = acts[-1][:, 0] > 0
        val_err = np.mean(flip != (yv[:, 0] > 0.5))
        log(f"[{task.task_id}] epoch {ep + 1}/{epochs}: validation error {val_err:.4f} "
            f"(PyMatching {np.mean(yv):.4f}) {time.time() - t0:.0f}s")
    return params
