"""Turn evaluation results into weights: the incentive mechanism.

Emission is split equally across *slots* (one slot per task x category). In each
slot:
  * Only models that beat PyMatching with statistical significance, and fit the
    category's compute budget, are eligible.
  * The reigning champion keeps the title unless a challenger beats it by
    CHAMPION_MARGIN. Noise between rounds cannot flip the title back and forth,
    and a copy with tiny tweaks cannot steal it.
  * The champion earns CHAMPION_SHARE of the slot. The rest goes to other
    eligible models in proportion to their improvement, which keeps
    participation worthwhile.
  * If nobody beats the baseline, the slot's share goes to BURN_UID, which the
    validator maps to the subnet owner's uid (burned): emission is paid only for
    real progress.

Copy defence happens before any of this. Byte-identical models count only for the
first hotkey seen with them. A model's behavioural fingerprint is the set of
shots where it overrides PyMatching. If that set overlaps an earlier model's by
COPY_SIMILARITY (Jaccard), the model counts as that model's copy, unless it
genuinely improves on it by the margin. Small weight tweaks leave the
fingerprint intact. A substantially retrained model escapes it, but then it
must still beat the champion by the margin to take the title.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .data import Batch
from .evaluate import EvalResult, compare, predict
from .guard import ModelInfo, ModelRejected, inspect_model
from .tasks import CATEGORIES, TASKS, mac_budget

CHAMPION_MARGIN = 0.01  # challenger must remove 1 more percentage point of reference errors
CHAMPION_SHARE = 0.7
COPY_SIMILARITY = 0.95
MIN_OVERRIDES_FOR_FINGERPRINT = 20
BURN_UID = -1  # sentinel; the validator maps it to the subnet owner's uid (the burn convention)


def override_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Jaccard overlap of two models' override sets (0 when either barely overrides)."""
    na, nb = int(a.sum()), int(b.sum())
    if min(na, nb) < MIN_OVERRIDES_FOR_FINGERPRINT:
        return 0.0
    return float(np.sum(a & b)) / float(np.sum(a | b))


@dataclass
class Submission:
    uid: int
    hotkey: str
    task_id: str
    sha256: str
    first_seen_block: int
    model_path: Path


@dataclass
class Outcome:
    submission: Submission
    info: ModelInfo | None = None
    result: EvalResult | None = None
    rejected: str | None = None
    copy_of: str | None = None  # hotkey of the original
    categories: list[str] = field(default_factory=list)  # categories it is eligible in

    @property
    def improvement(self) -> float:
        return self.result.improvement if self.result else 0.0


@dataclass
class RoundReport:
    outcomes: dict[str, list[Outcome]]  # task_id -> outcomes
    champions: dict[str, dict]  # slot -> {"hotkey", "sha256", "uid", "improvement"}
    weights: dict[int, float]


def slot_name(task_id: str, category: str) -> str:
    return f"{task_id}/{category}"


def _evaluate_task(subs: list[Submission], batch: Batch) -> list[Outcome]:
    task = TASKS[batch.task_id]
    subs = sorted(subs, key=lambda s: (s.first_seen_block, s.uid))
    outcomes: list[Outcome] = []
    seen_sha: dict[str, str] = {}
    preds: list[tuple[Outcome, np.ndarray]] = []

    for sub in subs:
        out = Outcome(sub)
        outcomes.append(out)
        if sub.sha256 in seen_sha:
            out.copy_of = seen_sha[sub.sha256]
            out.rejected = "duplicate of an earlier model"
            continue
        seen_sha[sub.sha256] = sub.hotkey
        try:
            out.info = inspect_model(sub.model_path, task)
            if out.info.sha256 != sub.sha256:
                raise ModelRejected("file hash does not match the on-chain commitment")
            p = predict(sub.model_path, batch)
        except (ModelRejected, ValueError, RuntimeError) as e:
            out.rejected = str(e)
            continue
        except Exception as e:  # noqa: BLE001 - onnxruntime raises its own error types
            out.rejected = f"model failed to run: {e}"
            continue
        out.result = compare(p, batch)

        # Fingerprint = the shots where this model overrides PyMatching. Every decoder
        # agrees with PyMatching almost everywhere, so only the overrides tell models apart.
        overrides = p != batch.reference
        for earlier, earlier_overrides in preds:
            sim = override_similarity(overrides, earlier_overrides)
            if sim >= COPY_SIMILARITY and out.improvement < earlier.improvement + CHAMPION_MARGIN:
                out.copy_of = earlier.submission.hotkey
                out.rejected = f"overrides PyMatching on the same shots as an earlier model ({sim:.1%} overlap)"
                break
        if out.rejected:
            continue
        preds.append((out, overrides))

        if out.result.significant and out.improvement > 0:
            out.categories = [c for c in CATEGORIES if out.info.macs_per_shot <= mac_budget(task, c)]
    return outcomes


def run_round(
    submissions: list[Submission],
    batches: dict[str, Batch],
    champions: dict[str, dict] | None = None,
) -> RoundReport:
    champions = dict(champions or {})
    by_task: dict[str, list[Submission]] = {t: [] for t in batches}
    for s in submissions:
        if s.task_id in by_task:
            by_task[s.task_id].append(s)

    outcomes = {t: _evaluate_task(by_task[t], batches[t]) for t in batches}
    slots = [(t, c) for t in batches for c in CATEGORIES]
    slot_share = 1.0 / len(slots)
    weights: dict[int, float] = {}

    def pay(uid: int, amount: float) -> None:
        weights[uid] = weights.get(uid, 0.0) + amount

    for task_id, category in slots:
        name = slot_name(task_id, category)
        eligible = [o for o in outcomes[task_id] if category in o.categories]
        if not eligible:
            champions.pop(name, None)
            pay(BURN_UID, slot_share)
            continue

        best = max(eligible, key=lambda o: (o.improvement, -o.submission.first_seen_block))
        prev = champions.get(name)
        incumbent = next(
            (o for o in eligible
             if prev and o.submission.hotkey == prev["hotkey"] and o.submission.sha256 == prev["sha256"]),
            None,
        )
        champ = best
        if incumbent is not None and best.improvement < incumbent.improvement + CHAMPION_MARGIN:
            champ = incumbent
        champions[name] = {
            "hotkey": champ.submission.hotkey,
            "uid": champ.submission.uid,
            "sha256": champ.submission.sha256,
            "improvement": round(champ.improvement, 6),
        }

        others = [o for o in eligible if o is not champ]
        total_other = sum(o.improvement for o in others)
        if total_other <= 0:
            pay(champ.submission.uid, slot_share)
            continue
        pay(champ.submission.uid, slot_share * CHAMPION_SHARE)
        for o in others:
            pay(o.submission.uid, slot_share * (1 - CHAMPION_SHARE) * o.improvement / total_other)

    return RoundReport(outcomes=outcomes, champions=champions, weights=weights)
