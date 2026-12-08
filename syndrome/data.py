"""Deterministic generation of evaluation data.

Every validator derives the same seed from the same block hash, so every
validator generates exactly the same test shots and computes the same scores.
Miners cannot know the shots in advance, because the block hash used is produced
after the submission cutoff.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .tasks import TASKS, Task, reference_matcher


def derive_seed(block_hash: str, task_id: str, purpose: str = "eval") -> int:
    digest = hashlib.sha256(f"syndrome/v1/{purpose}/{task_id}/{block_hash}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


@dataclass
class Batch:
    task_id: str
    detectors: np.ndarray  # (shots, num_detectors) bool
    observable: np.ndarray  # (shots,) bool, the ground truth: did the logical qubit flip?
    reference: np.ndarray  # (shots,) bool, PyMatching's prediction

    def __len__(self) -> int:
        return len(self.observable)

    def model_input(self) -> np.ndarray:
        """float32 matrix of detectors with PyMatching's prediction as the last column."""
        return np.concatenate([self.detectors, self.reference[:, None]], axis=1).astype(np.float32)


def generate(task: Task | str, seed: int, shots: int, noise_draws: int = 8) -> Batch:
    """Sample `shots` shots, split across `noise_draws` independent hidden noise profiles."""
    task = TASKS[task] if isinstance(task, str) else task
    rng = np.random.default_rng(seed)
    matcher = reference_matcher(task.task_id)
    per_draw = [shots // noise_draws + (1 if i < shots % noise_draws else 0) for i in range(noise_draws)]
    dets, obss = [], []
    for n in per_draw:
        if n == 0:
            continue
        noise = task.draw_noise(rng)
        sampler = task.circuit(noise).compile_detector_sampler(seed=int(rng.integers(2**62)))
        det, obs = sampler.sample(n, separate_observables=True)
        dets.append(det)
        obss.append(obs[:, 0])
    det = np.concatenate(dets)
    obs = np.concatenate(obss)
    ref = matcher.decode_batch(det)[:, 0].astype(bool)
    return Batch(task_id=task.task_id, detectors=det, observable=obs, reference=ref)
