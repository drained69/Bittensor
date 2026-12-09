"""Run a complete Syndrome subnet locally, with no blockchain needed.

Six simulated miners commit models (as file:// URLs), then a validator runs two
epochs using exactly the production code path (syndrome.epoch.evaluate_epoch):

  uid 1  reference     a copy of PyMatching          -> earns nothing (no real progress)
  uid 2  lite          small residual MLP            -> competes in the "lite" category
  uid 3  open          large residual MLP            -> competes in the "open" category
  uid 4  copycat       uid 3's files, byte for byte  -> rejected as a duplicate
  uid 5  tweaked-copy  uid 3's weights + tiny noise  -> rejected: identical predictions
  uid 6  cheater       uses a forbidden operator     -> rejected by the model guard

    python scripts/simulate.py            # trains models (~5-10 min on a laptop CPU)
    python scripts/simulate.py --quick    # smaller models and data (~1 min)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper

# Local run only: models are served as local file:// URLs; production validators accept https only.
os.environ["SYNDROME_ALLOW_INSECURE_URLS"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from syndrome.epoch import Entry, evaluate_epoch, report_to_json, summarize  # noqa: E402
from syndrome.leaderboard import write_leaderboard  # noqa: E402
from syndrome.models import export_mlp, export_reference, train_mlp  # noqa: E402
from syndrome.protocol import Commitment, write_manifest  # noqa: E402
from syndrome.tasks import TASKS  # noqa: E402


def make_cheater(src: Path, dst: Path) -> Path:
    """Take a valid model and smuggle in an operator outside the whitelist."""
    m = onnx.load(str(src))
    out = m.graph.output[0].name
    for node in m.graph.node:
        for i, name in enumerate(node.output):
            if name == out:
                node.output[i] = "pre_cast"
    m.graph.node.append(helper.make_node("Cast", ["pre_cast"], [out], to=onnx.TensorProto.FLOAT))
    onnx.save(m, str(dst))
    return dst


def build_miners(root: Path, quick: bool) -> list[Entry]:
    shots = 200_000 if quick else 1_000_000
    epochs = 3 if quick else 6
    sizes = {"lite": {"sc-d3": (48, 48), "sc-d5": (96, 96)},
             "open": {"sc-d3": (128, 128) if quick else (256, 256), "sc-d5": (128, 128) if quick else (256, 256)}}
    files: dict[str, dict[str, Path]] = {k: {} for k in ["reference", "lite", "open", "copycat", "tweaked", "cheater"]}
    for task_id in TASKS:
        files["reference"][task_id] = export_reference(task_id, root / "reference" / f"{task_id}.onnx")
        for kind, seed in (("lite", 1), ("open", 2)):
            params = train_mlp(task_id, hidden=sizes[kind][task_id], shots=shots, epochs=epochs, seed=seed)
            files[kind][task_id] = export_mlp(task_id, params, root / kind / f"{task_id}.onnx")
            if kind == "open":
                rng = np.random.default_rng(7)
                tweaked = [p + rng.normal(0, 1e-4, p.shape).astype(np.float32) for p in params]
                files["tweaked"][task_id] = export_mlp(task_id, tweaked, root / "tweaked" / f"{task_id}.onnx")
        (root / "copycat").mkdir(parents=True, exist_ok=True)
        files["copycat"][task_id] = Path(shutil.copy(files["open"][task_id], root / "copycat" / f"{task_id}.onnx"))
        (root / "cheater").mkdir(parents=True, exist_ok=True)
        files["cheater"][task_id] = make_cheater(files["lite"][task_id], root / "cheater" / f"{task_id}.onnx")

    entries = []
    # (uid, name, commit block). Copies commit after the original (uid 3, block 100).
    for uid, name, block in [(1, "reference", 90), (2, "lite", 95), (3, "open", 100),
                             (4, "copycat", 140), (5, "tweaked", 150), (6, "cheater", 120)]:
        models = {t: (p.resolve().as_uri(), p) for t, p in files[name].items()}
        manifest, sha = write_manifest(models, root / name / "manifest.json")
        commitment = Commitment(manifest.resolve().as_uri(), sha).encode()
        hotkey = "5" + hashlib.sha256(name.encode()).hexdigest()[:47]
        entries.append(Entry(uid=uid, hotkey=hotkey, commitment=commitment, first_seen_block=block))
    return entries


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workdir", default="runs/simulation")
    ap.add_argument("--shots", type=int, default=None, help="evaluation shots per task")
    a = ap.parse_args()
    root = Path(a.workdir)
    if root.exists():
        shutil.rmtree(root)
    entries = build_miners(root / "miners", a.quick)
    shots = a.shots or (100_000 if a.quick else 300_000)

    champions: dict = {}
    for epoch, block in enumerate([360, 720], start=1):
        block_hash = "0x" + hashlib.sha256(f"simulated-block-{block}".encode()).hexdigest()
        print(f"\n################ epoch {epoch}: block {block}, hash {block_hash[:18]}... ################")
        report = evaluate_epoch(entries, block_hash, cutoff_block=block, cache_dir=root / "validator-cache",
                                champions=champions, shots=shots)
        champions = report.champions
        print(summarize(report))
        (root / "reports").mkdir(parents=True, exist_ok=True)
        (root / "reports" / f"{block}.json").write_text(json.dumps(report_to_json(report, block_hash, block), indent=2))
    board = write_leaderboard(root / "reports", root / "leaderboard.html")
    print(f"\nreports in {root}/reports/, leaderboard at {board}")


if __name__ == "__main__":
    main()
