"""One validator evaluation epoch, independent of how commitments are read.

Shared by the real validator (neurons/validator.py) and the local simulation
(scripts/simulate.py), so the simulation exercises exactly the production logic.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from .data import derive_seed, generate
from .protocol import BadCommitment, resolve
from .scoring import BURN_UID, RoundReport, Submission, run_round
from .tasks import TASKS

log = logging.getLogger("syndrome")

DEFAULT_SHOTS = 200_000


@dataclass
class Entry:
    uid: int
    hotkey: str
    commitment: str
    first_seen_block: int


def evaluate_epoch(
    entries: list[Entry],
    block_hash: str,
    cutoff_block: int,
    cache_dir: Path,
    champions: dict | None = None,
    shots: int = DEFAULT_SHOTS,
    tasks: list[str] | None = None,
) -> RoundReport:
    submissions: list[Submission] = []
    for e in entries:
        if e.first_seen_block > cutoff_block:
            continue  # committed after the cutoff: evaluated next epoch
        try:
            submissions += resolve(e.uid, e.hotkey, e.commitment, e.first_seen_block, cache_dir)
        except (BadCommitment, OSError, ValueError, KeyError) as err:
            log.info("uid %s: skipped commitment (%s)", e.uid, err)

    batches = {t: generate(t, derive_seed(block_hash, t), shots) for t in (tasks or list(TASKS))}
    return run_round(submissions, batches, champions)


def report_to_json(report: RoundReport, block_hash: str, block: int | None = None) -> dict:
    rows = []
    for task_id, outs in report.outcomes.items():
        for o in outs:
            r = o.result
            rows.append({
                "task": task_id,
                "uid": o.submission.uid,
                "hotkey": o.submission.hotkey,
                "sha256": o.submission.sha256[:12],
                "macs": o.info.macs_per_shot if o.info else None,
                "improvement": round(r.improvement, 5) if r else None,
                "wins": r.wins if r else None,
                "losses": r.losses if r else None,
                "p_value": r.p_value if r else None,
                "eligible": o.categories,
                "rejected": o.rejected,
            })
    return {"block": block, "block_hash": block_hash, "champions": report.champions,
            "weights": {str(k): round(v, 6) for k, v in sorted(report.weights.items())}, "submissions": rows}


def chain_weights(weights: dict[int, float], burn_uid: int) -> dict[int, float]:
    """Map the burn sentinel onto a real uid (the subnet owner's) before setting weights."""
    out: dict[int, float] = {}
    for uid, w in weights.items():
        key = burn_uid if uid == BURN_UID else uid
        out[key] = out.get(key, 0.0) + w
    return out


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True))
    tmp.replace(path)


def load_state(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {"champions": {}, "first_seen": {}}


def summarize(report: RoundReport) -> str:
    lines = []
    for task_id, outs in report.outcomes.items():
        lines.append(f"\n== {task_id} ({TASKS[task_id].num_detectors} detectors) ==")
        lines.append(f"{'uid':>4} {'hotkey':<16} {'MACs':>9} {'improve':>8} {'wins':>6} {'losses':>6}  status")
        for o in sorted(outs, key=lambda o: -o.improvement):
            r = o.result
            status = o.rejected or (", ".join(o.categories) if o.categories else "not significant")
            lines.append(
                f"{o.submission.uid:>4} {o.submission.hotkey[:16]:<16} "
                f"{(o.info.macs_per_shot if o.info else 0):>9} "
                f"{(f'{100 * r.improvement:+.2f}%' if r else '-'):>8} "
                f"{(r.wins if r else '-'):>6} {(r.losses if r else '-'):>6}  {status}"
            )
    lines.append("\n== champions ==")
    for slot, c in sorted(report.champions.items()):
        lines.append(f"{slot:<12} uid {c['uid']:>3}  {c['hotkey'][:16]:<16} {100 * c['improvement']:+.2f}%")
    lines.append("\n== weights ==")
    for uid, w in sorted(report.weights.items()):
        label = "burn" if uid == BURN_UID else f"uid {uid:>3}"
        lines.append(f"{label:>7}: {w:.4f}" + ("  (slots where nobody beat the reference)" if uid == BURN_UID else ""))
    return "\n".join(lines)
