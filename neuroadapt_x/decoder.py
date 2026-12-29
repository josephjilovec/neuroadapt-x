"""Bounded offline feature extraction, LDA, and label-free affine alignment."""
from dataclasses import dataclass
from typing import Protocol
import math
import numpy as np
from .simulation import Frame, RATE, SAMPLES, CHANNELS

FEATURES = 2 * len(CHANNELS)


@dataclass(frozen=True)
class Quality:
    valid: bool
    reasons: tuple[str, ...]


def inspect(frame: Frame, context: bool = True) -> Quality:
    x = frame.samples
    if not isinstance(x, np.ndarray) or x.shape != (len(CHANNELS), SAMPLES):
        return Quality(False, ("shape",))
    if x.dtype.kind not in "fiu" or not np.isfinite(x).all():
        return Quality(False, ("invalid_samples",))
    # Guard before spectral calculations; these thresholds are simulation-only.
    if (np.min(x) < -25 or np.max(x) > 25):
        return Quality(False, ("out_of_range",))
    centered = x - x.mean(axis=1, keepdims=True)
    reasons = []
    if np.any(np.std(centered, axis=1) < 0.025):
        reasons.append("flat_channel")
    p = np.abs(np.fft.rfft(centered, axis=1))**2
    freq = np.fft.rfftfreq(SAMPLES, 1/RATE)
    ratio = p[:, freq >= 35].sum(axis=1) / np.maximum(p[:, 1:].sum(axis=1), 1e-12)
    if np.max(ratio) > 0.50:
        reasons.append("broadband_noise")
    if context:
        for key, threshold, is_high in (("motion", 0.70, True), ("contact", 0.30, False)):
            value = getattr(frame, key)
            if value is not None:
                if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                    reasons.append("invalid_context")
                elif (value > threshold if is_high else value < threshold):
                    reasons.append("context_" + key)
    return Quality(not reasons, tuple(reasons))


def features(frame: Frame) -> np.ndarray:
    x = frame.samples
    if not isinstance(x, np.ndarray) or x.shape != (len(CHANNELS), SAMPLES):
        raise ValueError("unexpected signal dimensions")
    if x.dtype.kind not in "fiu" or not np.isfinite(x).all() or (np.min(x) < -25 or np.max(x) > 25):
        raise ValueError("invalid synthetic samples")
    x = x - x.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(x * np.hanning(SAMPLES), axis=1))**2 / SAMPLES**2
    f = np.fft.rfftfreq(SAMPLES, 1/RATE)
    bands = [power[:, (f >= lo) & (f < hi)].sum(axis=1) for lo, hi in ((8, 13), (13, 30))]
    return np.log(np.maximum(np.concatenate(bands), 1e-10))


def _matrix(rows: np.ndarray, minimum: int = 2) -> np.ndarray:
    x = np.asarray(rows, dtype=float)
    if x.ndim != 2 or x.shape[1] != FEATURES or len(x) < minimum or not np.isfinite(x).all():
        raise ValueError("invalid feature matrix or insufficient windows")
    return x


@dataclass(frozen=True)
class Decoder:
    center: np.ndarray
    scale: np.ndarray
    weight: np.ndarray
    bias: float

    @classmethod
    def fit(cls, rows: np.ndarray, labels: np.ndarray) -> "Decoder":
        x = _matrix(rows, 16)
        y = np.asarray(labels)
        if y.shape != (len(x),) or set(y.tolist()) != {0, 1} or min(np.bincount(y.astype(int))) < 4:
            raise ValueError("two adequately represented synthetic classes required")
        center = x.mean(axis=0)
        scale = np.maximum(x.std(axis=0), 0.1)
        z = (x - center) / scale
        left, right = z[y == 0], z[y == 1]
        means = (left.mean(axis=0), right.mean(axis=0))
        residual = np.vstack((left - means[0], right - means[1]))
        cov = residual.T @ residual / (len(x) - 2) + 0.15 * np.eye(FEATURES)
        weight = np.linalg.solve(cov, means[1] - means[0])
        bias = float(-0.5 * (means[0] + means[1]) @ weight)
        return cls(center, scale, weight, bias)

    def score(self, row: np.ndarray) -> float:
        return float(((row - self.center) / self.scale) @ self.weight + self.bias)


def _cov(x: np.ndarray) -> np.ndarray:
    return np.cov(x, rowvar=False) + 0.08 * np.eye(FEATURES)


def _root(cov: np.ndarray, power: float) -> np.ndarray:
    values, vectors = np.linalg.eigh(cov)
    return (vectors * np.maximum(values, 1e-5)**power) @ vectors.T


@dataclass(frozen=True)
class Alignment:
    target_mean: np.ndarray
    source_mean: np.ndarray
    transform: np.ndarray

    @classmethod
    def fit(cls, source: np.ndarray, target_unlabeled: np.ndarray) -> "Alignment":
        source, target = _matrix(source, 16), _matrix(target_unlabeled, 16)
        # CORAL-style target-to-source whitening/recoloring. No target labels.
        transform = _root(_cov(target), -0.5) @ _root(_cov(source), 0.5)
        return cls(target.mean(axis=0), source.mean(axis=0), transform)

    def apply(self, row: np.ndarray) -> np.ndarray:
        return (row - self.target_mean) @ self.transform + self.source_mean


class ScoreBackend(Protocol):
    """An interface for later offline decoder experiments, not hardware control."""
    def score(self, row: np.ndarray) -> float: ...


@dataclass(frozen=True)
class Decision:
    label: int | None  # None = abstain; 0 and 1 are abstract virtual labels
    margin: float | None
    reasons: tuple[str, ...]


def decide(frame: Frame, decoder: ScoreBackend, alignment: Alignment | None = None,
           *, quality_gate: bool = True, context: bool = True, min_margin: float = 1.0) -> Decision:
    if not math.isfinite(min_margin) or min_margin < 0:
        raise ValueError("margin must be finite and nonnegative")
    if quality_gate:
        quality = inspect(frame, context)
        if not quality.valid:
            return Decision(None, None, quality.reasons)
    try:
        row = features(frame)
        if alignment is not None:
            row = alignment.apply(row)
        score = decoder.score(row)
        if not math.isfinite(score):
            return Decision(None, None, ("invalid_score",))
        margin = abs(score)
        if margin < min_margin:
            return Decision(None, margin, ("low_margin",))
        return Decision(int(score >= 0), margin, ())
    except (ValueError, FloatingPointError):
        return Decision(None, None, ("invalid_samples",))
