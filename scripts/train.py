"""Train the reference residual-MLP decoder for a task and export it to ONNX.

    python scripts/train.py --task sc-d3 --hidden 64 64 --out runs/d3-lite.onnx
    python scripts/train.py --task sc-d5 --hidden 256 256 --shots 1500000 --out runs/d5-open.onnx

This is a starting point for miners, not the ceiling. Convolutional, recurrent or
transformer decoders trained on GPUs should do far better; export them to ONNX
with the same input and output contract.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from syndrome.guard import inspect_model  # noqa: E402
from syndrome.models import export_mlp, train_mlp  # noqa: E402
from syndrome.tasks import CATEGORIES, TASKS, mac_budget  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASKS), required=True)
    ap.add_argument("--hidden", type=int, nargs="+", default=[128, 128])
    ap.add_argument("--shots", type=int, default=800_000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    params = train_mlp(a.task, hidden=tuple(a.hidden), shots=a.shots, epochs=a.epochs, seed=a.seed)
    path = export_mlp(a.task, params, a.out)
    info = inspect_model(path, TASKS[a.task])
    fits = [c for c in CATEGORIES if info.macs_per_shot <= mac_budget(TASKS[a.task], c)]
    print(f"saved {path}: {info.num_params} params, {info.macs_per_shot} MACs/shot, "
          f"fits categories: {', '.join(fits) or 'none'}")


if __name__ == "__main__":
    main()
