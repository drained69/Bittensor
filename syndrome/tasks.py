"""Task definitions: which error-correcting code, and how the hidden noise drifts.

A *task* is one decoding problem miners compete on (for example the distance-3
rotated surface code). Each evaluation round, the validator draws fresh,
hidden noise profiles for every task from the ranges below. Miners know the
ranges but never the draw, so a model must stay accurate across the whole drift
range instead of being tuned to one calibration. The reference decoder
(correlated PyMatching) is built from the *nominal* calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pymatching
import stim


@dataclass(frozen=True)
class NoiseProfile:
    """One concrete noise draw for a circuit (probabilities per operation type)."""

    gate: float  # depolarization after each Clifford gate
    idle: float  # data-qubit depolarization before each round
    measure: float  # measurement flip probability
    reset: float  # reset flip probability


@dataclass(frozen=True)
class Task:
    task_id: str
    distance: int
    rounds: int
    nominal_p: float
    # Hidden drift: base error rate is drawn from p_range, then each channel is
    # scaled independently by a factor from channel_scale. Miners know the ranges,
    # never the draw.
    p_range: tuple[float, float]
    channel_scale: tuple[float, float]
    # Compute budgets, in multiply-accumulate operations (MACs) per shot.
    mac_budget_open: int  # "open" category: best accuracy under a generous budget
    mac_budget_lite: int  # "lite" category: best accuracy under a hardware-sized budget

    def circuit(self, noise: NoiseProfile) -> stim.Circuit:
        return stim.Circuit.generated(
            "surface_code:rotated_memory_z",
            distance=self.distance,
            rounds=self.rounds,
            after_clifford_depolarization=noise.gate,
            before_round_data_depolarization=noise.idle,
            before_measure_flip_probability=noise.measure,
            after_reset_flip_probability=noise.reset,
        )

    def nominal_noise(self) -> NoiseProfile:
        p = self.nominal_p
        return NoiseProfile(gate=p, idle=p / 2, measure=2 * p, reset=p)

    def draw_noise(self, rng: np.random.Generator) -> NoiseProfile:
        p = rng.uniform(*self.p_range)
        lo, hi = self.channel_scale
        s = rng.uniform(lo, hi, size=4)
        return NoiseProfile(gate=p * s[0], idle=p / 2 * s[1], measure=2 * p * s[2], reset=p * s[3])

    @property
    def num_detectors(self) -> int:
        return self.circuit(self.nominal_noise()).num_detectors

    @property
    def input_width(self) -> int:
        """Model input: every detector bit, plus PyMatching's prediction as the last column."""
        return self.num_detectors + 1


TASKS: dict[str, Task] = {
    t.task_id: t
    for t in [
        Task(
            task_id="sc-d3",
            distance=3,
            rounds=3,
            nominal_p=0.005,
            p_range=(0.003, 0.008),
            channel_scale=(0.5, 2.0),
            mac_budget_open=2_000_000,
            mac_budget_lite=20_000,
        ),
        Task(
            task_id="sc-d5",
            distance=5,
            rounds=5,
            nominal_p=0.004,
            p_range=(0.002, 0.007),
            channel_scale=(0.5, 2.0),
            mac_budget_open=4_000_000,
            mac_budget_lite=60_000,
        ),
    ]
}

CATEGORIES = ("open", "lite")


def mac_budget(task: Task, category: str) -> int:
    if category == "open":
        return task.mac_budget_open
    if category == "lite":
        return task.mac_budget_lite
    raise ValueError(f"unknown category {category!r}")


@lru_cache(maxsize=None)
def reference_matcher(task_id: str) -> pymatching.Matching:
    """Correlated PyMatching, calibrated on the nominal noise model.

    This is the strongest widely available open-source matching decoder. Its
    correlation mode alone removes ~12% of standard matching's errors at
    distance 5, so beating it means a miner learned something matching cannot
    represent, not just that correlations were switched on.
    """
    task = TASKS[task_id]
    dem = task.circuit(task.nominal_noise()).detector_error_model(decompose_errors=True)
    return pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)


def reference_decode(task_id: str, detectors: np.ndarray) -> np.ndarray:
    """The reference decoder's prediction for each shot (bool)."""
    return reference_matcher(task_id).decode_batch(detectors, enable_correlations=True)[:, 0].astype(bool)
