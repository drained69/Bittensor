"""Train the reference 3D-CNN decoder (needs PyTorch) and export it to ONNX.

    python scripts/train_cnn.py --task sc-d5 --out runs/d5-cnn.onnx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from syndrome.cnn import export, train  # noqa: E402
from syndrome.guard import inspect_model  # noqa: E402
from syndrome.tasks import CATEGORIES, TASKS, mac_budget  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASKS), default="sc-d5")
    ap.add_argument("--channels", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--shots", type=int, default=4_000_000)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model = train(a.task, a.channels, a.hidden, a.shots, a.epochs, lr=a.lr, seed=a.seed)
    path = export(model, TASKS[a.task], a.out)
    info = inspect_model(path, TASKS[a.task])
    fits = [c for c in CATEGORIES if info.macs_per_shot <= mac_budget(TASKS[a.task], c)]
    print(f"saved {path}: {info.num_params} params, {info.macs_per_shot} MACs/shot, fits: {', '.join(fits) or 'none'}")


if __name__ == "__main__":
    main()
