"""Paired evaluation of a decoder model against the PyMatching reference.

Both decoders see exactly the same shots. Only shots where they disagree carry
information, so we count:
    wins   = model correct, reference wrong
    losses = model wrong,   reference correct
and run an exact one-sided McNemar (binomial) test on wins vs losses. This is
far more sample-efficient than comparing two independent error rates, and it
means "beating the baseline" is a statistical claim, not luck.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.stats import binomtest

from .data import Batch

SIGNIFICANCE = 1e-3
EVAL_CHUNK = 65_536


@dataclass(frozen=True)
class EvalResult:
    shots: int
    model_errors: int
    reference_errors: int
    wins: int
    losses: int
    p_value: float

    @property
    def improvement(self) -> float:
        """Fraction of the reference decoder's logical errors that the model removes."""
        if self.reference_errors == 0:
            return 0.0
        return (self.reference_errors - self.model_errors) / self.reference_errors

    @property
    def significant(self) -> bool:
        return self.wins > self.losses and self.p_value < SIGNIFICANCE


def _session(path: str | Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def predict(path: str | Path, batch: Batch) -> np.ndarray:
    """Return boolean predictions (logit > 0 means 'the logical qubit flipped')."""
    sess = _session(path)
    in_name = sess.get_inputs()[0].name
    x = batch.model_input()
    out = []
    for i in range(0, len(x), EVAL_CHUNK):
        y = sess.run(None, {in_name: x[i:i + EVAL_CHUNK]})[0]
        y = np.asarray(y, dtype=np.float32).reshape(len(x[i:i + EVAL_CHUNK]), -1)
        if y.shape[1] != 1:
            raise ValueError(f"model must output one logit per shot, got shape {y.shape}")
        out.append(y[:, 0])
    logits = np.concatenate(out)
    if not np.all(np.isfinite(logits)):
        raise ValueError("model produced non-finite outputs")
    return logits > 0


def compare(predictions: np.ndarray, batch: Batch) -> EvalResult:
    truth = batch.observable
    model_ok = predictions == truth
    ref_ok = batch.reference == truth
    wins = int(np.sum(model_ok & ~ref_ok))
    losses = int(np.sum(~model_ok & ref_ok))
    n = wins + losses
    p = binomtest(wins, n, 0.5, alternative="greater").pvalue if n else 1.0
    return EvalResult(
        shots=len(truth),
        model_errors=int(np.sum(~model_ok)),
        reference_errors=int(np.sum(~ref_ok)),
        wins=wins,
        losses=losses,
        p_value=float(p),
    )
