"""Reference convolutional decoder (PyTorch), exported to a guard-friendly ONNX graph.

Detectors are placed on their space-time lattice: (round, x/2, y/2). A 3D CNN
reads local error patterns, and a small head combines them with the reference
decoder's prediction:

    detectors --Gather--> (1, T, X, Y) grid --Conv3d x3--> flatten --MLP--> flip logit
    final_logit = flip_logit * (1 - 2 * reference_prediction)

Requires PyTorch (training only). Validators never need it: they run the ONNX file.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from onnx import helper, numpy_helper

from .data import generate
from .models import _hint_nodes, _save
from .tasks import TASKS, Task


def lattice(task: Task) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Return, for every grid cell, the detector index it holds (or -1), and the grid shape (T, X, Y)."""
    circuit = task.circuit(task.nominal_noise())
    coords = circuit.get_detector_coordinates()
    pts = np.array([coords[i] for i in range(circuit.num_detectors)])
    xs, ys, ts = (np.unique(pts[:, k]) for k in range(3))
    shape = (len(ts), len(xs), len(ys))
    cell_of = np.full(int(np.prod(shape)), -1, np.int64)
    for i, (x, y, t) in enumerate(pts[:, :3]):
        flat = np.ravel_multi_index((np.searchsorted(ts, t), np.searchsorted(xs, x), np.searchsorted(ys, y)), shape)
        cell_of[flat] = i
    return cell_of, shape


def _torch():
    try:
        import torch  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover
        raise SystemExit("The CNN reference miner needs PyTorch:  pip install torch") from e
    return torch


def build(task: Task, channels: int = 16, hidden: int = 64):
    torch = _torch()
    nn = torch.nn
    cell_of, shape = lattice(task)

    class GridDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("cell_of", torch.tensor(np.where(cell_of < 0, task.num_detectors, cell_of)))
            self.conv1 = nn.Conv3d(1, channels, 3, padding=1, bias=False)
            self.pos = nn.Parameter(torch.zeros(channels, *shape))  # position-dependent bias
            self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
            self.conv3 = nn.Conv3d(channels, channels, 3, padding=1)
            self.fc1 = nn.Linear(channels * int(np.prod(shape)), hidden)
            self.fc2 = nn.Linear(hidden + 1, 1)
            nn.init.zeros_(self.fc2.weight)
            nn.init.constant_(self.fc2.bias, -4.0)

        def forward(self, x):  # x: (N, num_detectors + 1); returns the flip logit
            hint = x[:, -1:]
            padded = torch.cat([x[:, :-1], torch.zeros_like(hint)], dim=1)
            g = padded[:, self.cell_of].reshape(-1, 1, *shape)
            h = torch.relu(self.conv1(g) + self.pos)
            h = torch.relu(self.conv2(h))
            h = torch.relu(self.conv3(h))
            h = torch.relu(self.fc1(h.flatten(1)))
            return self.fc2(torch.cat([h, hint], dim=1))

    return GridDecoder()


def export(model, task: Task, path: str | Path) -> Path:
    """Hand-built ONNX graph: Gather, Reshape, Conv, Add, Relu, Flatten, MatMul, Concat, Mul."""
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    _, shape = lattice(task)
    nodes, inits = _hint_nodes(task)
    n_det = task.num_detectors
    inits += [
        numpy_helper.from_array(np.zeros((task.input_width, 1), np.float32), "zero_select"),
        numpy_helper.from_array(np.array([-1, 1, *shape], np.int64), "grid_shape"),
        numpy_helper.from_array(sd["conv1.weight"], "c1w"),
        numpy_helper.from_array(sd["pos"], "pos"),
        numpy_helper.from_array(sd["conv2.weight"], "c2w"),
        numpy_helper.from_array(sd["conv2.bias"], "c2b"),
        numpy_helper.from_array(sd["conv3.weight"], "c3w"),
        numpy_helper.from_array(sd["conv3.bias"], "c3b"),
        numpy_helper.from_array(sd["fc1.weight"].T.copy(), "f1w"),
        numpy_helper.from_array(sd["fc1.bias"], "f1b"),
        numpy_helper.from_array(sd["fc2.weight"].T.copy(), "f2w"),
        numpy_helper.from_array(sd["fc2.bias"], "f2b"),
    ]
    assert sd["cell_of"].max() == n_det  # empty cells read the appended zero column
    nodes += [
        helper.make_node("MatMul", ["syndrome", "zero_select"], ["zero_col"]),
        helper.make_node("Concat", ["syndrome", "zero_col"], ["padded_full"], axis=1),
        helper.make_node("Gather", ["padded_full", "cell_of_shift"], ["cells"], axis=1),
        helper.make_node("Reshape", ["cells", "grid_shape"], ["grid"]),
        helper.make_node("Conv", ["grid", "c1w"], ["c1"], pads=[1] * 6),
        helper.make_node("Add", ["c1", "pos"], ["c1p"]),
        helper.make_node("Relu", ["c1p"], ["h1"]),
        helper.make_node("Conv", ["h1", "c2w", "c2b"], ["c2"], pads=[1] * 6),
        helper.make_node("Relu", ["c2"], ["h2"]),
        helper.make_node("Conv", ["h2", "c3w", "c3b"], ["c3"], pads=[1] * 6),
        helper.make_node("Relu", ["c3"], ["h3"]),
        helper.make_node("Flatten", ["h3"], ["flat"], axis=1),
        helper.make_node("MatMul", ["flat", "f1w"], ["f1"]),
        helper.make_node("Add", ["f1", "f1b"], ["f1a"]),
        helper.make_node("Relu", ["f1a"], ["h4"]),
        helper.make_node("Concat", ["h4", "hint"], ["h4h"], axis=1),
        helper.make_node("MatMul", ["h4h", "f2w"], ["f2"]),
        helper.make_node("Add", ["f2", "f2b"], ["flip"]),
        helper.make_node("Mul", ["flip", "sign"], ["logit"]),
    ]
    # padded_full has n_det + 2 columns: detectors, hint, zero. Empty cells must read the zero column.
    shifted = np.where(sd["cell_of"] == n_det, n_det + 1, sd["cell_of"]).astype(np.int64)
    inits.append(numpy_helper.from_array(shifted, "cell_of_shift"))
    return _save(nodes, inits, task, path, "grid_cnn")


def train(
    task: Task | str,
    channels: int = 16,
    hidden: int = 64,
    shots: int = 4_000_000,
    epochs: int = 4,
    batch_size: int = 1024,
    lr: float = 2e-3,
    seed: int = 0,
    threads: int | None = None,
    log=print,
):
    torch = _torch()
    task = TASKS[task] if isinstance(task, str) else task
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    t0 = time.time()
    data = generate(task, seed=seed + 7_000_001, shots=shots, noise_draws=256)
    x = torch.from_numpy(data.model_input())
    y = torch.from_numpy((data.observable != data.reference).astype(np.float32))[:, None]
    n_val = min(100_000, len(x) // 10)
    xv, yv, xt, yt = x[:n_val], y[:n_val], x[n_val:], y[n_val:]
    log(f"[{task.task_id}] {len(x)} shots in {time.time() - t0:.0f}s; reference error {y.mean():.4f}")

    model = build(task, channels, hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(xt) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            flips = torch.cat([model(xv[j:j + 8192]) for j in range(0, len(xv), 8192)]) > 0
        err = (flips != (yv > 0.5)).float().mean().item()
        log(f"[{task.task_id}] epoch {ep + 1}/{epochs}: decoder error {err:.4f} vs reference {yv.mean():.4f} "
            f"({100 * (1 - err / yv.mean().item()):+.1f}%) {time.time() - t0:.0f}s")
    return model
