"""Measure where decoder improvements can come from, on the subnet's own tasks.

Compares logical error rates on identical shots for:
  1. standard PyMatching, nominal (stale) calibration
  2. standard PyMatching, calibrated on the true hidden noise (oracle)
  3. correlated PyMatching, nominal calibration   <- the subnet's reference
  4. correlated PyMatching, true calibration (oracle)

    python scripts/headroom.py --shots 640000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pymatching

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from syndrome.tasks import TASKS  # noqa: E402


def matcher(circuit, correlated: bool):
    dem = circuit.detector_error_model(decompose_errors=True)
    return pymatching.Matching.from_detector_error_model(dem, enable_correlations=correlated)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=640_000)
    ap.add_argument("--draws", type=int, default=16)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()

    print(f"{'task':<7} {'std/stale':>10} {'std/true':>10} {'corr/stale':>11} {'corr/true':>10}   (logical error rate)")
    for task in TASKS.values():
        rng = np.random.default_rng(a.seed)
        nominal = task.circuit(task.nominal_noise())
        stale = {c: matcher(nominal, c) for c in (False, True)}
        errors = np.zeros(4)
        n = 0
        for _ in range(a.draws):
            circuit = task.circuit(task.draw_noise(rng))
            det, obs = circuit.compile_detector_sampler(seed=int(rng.integers(2**62))).sample(
                a.shots // a.draws, separate_observables=True)
            obs = obs[:, 0]
            true = {c: matcher(circuit, c) for c in (False, True)}
            for k, (m, c) in enumerate([(stale[False], False), (true[False], False), (stale[True], True), (true[True], True)]):
                errors[k] += np.sum(m.decode_batch(det, enable_correlations=c)[:, 0] != obs)
            n += len(obs)
        r = errors / n
        print(f"{task.task_id:<7} {r[0]:>10.4%} {r[1]:>10.4%} {r[2]:>11.4%} {r[3]:>10.4%}")


if __name__ == "__main__":
    main()
