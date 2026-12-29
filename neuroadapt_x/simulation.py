"""Deterministic, explicitly synthetic neural and context streams.

These are not physiological models or astronaut measurements. The artificial
labels and nuisance parameters are chosen to exercise decoder robustness.
"""
from dataclasses import dataclass
import numpy as np

CHANNELS = ("left_a", "center", "right_a", "reference")
RATE = 128
SAMPLES = 256
SCENARIOS = ("clean", "shift", "artifact", "dropout", "compound")


@dataclass(frozen=True)
class Frame:
    """A single artificial neural window with optional simulated context."""
    samples: np.ndarray  # channels × samples, arbitrary units
    motion: float | None = None  # synthetic 0..1 nuisance level
    contact: float | None = None  # synthetic 0..1 context availability/quality


@dataclass(frozen=True)
class Dataset:
    frames: tuple[Frame, ...]
    labels: np.ndarray  # evaluation only; not passed to target aligner
    partition: str
    subjects: tuple[int, ...]
    seed: int


def generate(n: int, seed: int, partition: str, scenario: str = "clean",
             subjects: tuple[int, ...] = (0, 1, 2, 3)) -> Dataset:
    if not 16 <= n <= 2048 or n % 2:
        raise ValueError("window count must be an even integer from 16 through 2048")
    if scenario not in SCENARIOS or not subjects:
        raise ValueError("unknown scenario or empty subject group")
    if not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be between 0 and 2**32 - 1")
    rng = np.random.default_rng(seed)
    t = np.arange(SAMPLES) / RATE
    labels = np.tile([0, 1], n // 2)
    rng.shuffle(labels)
    frames = []
    shifted = scenario in ("shift", "compound")
    noisy = scenario in ("artifact", "compound")
    missing = scenario in ("dropout", "compound")
    # Target gain is a fixed domain effect, not a label-dependent cue.
    gain = np.array([2.3, 0.8, 0.50, 1.25]) if shifted else np.ones(4)
    for i, y in enumerate(labels):
        subject = subjects[i % len(subjects)]
        person = np.random.default_rng(10000 + subject)
        subject_gain = person.uniform(0.78, 1.22, 4)
        framesignal = np.empty((4, SAMPLES))
        for c in range(4):
            mu, beta = rng.uniform(0.85, 1.15), rng.uniform(0.50, 0.74)
            # Abstract left/right spectral asymmetry, not a clinical EEG model.
            if c == (2 if y == 0 else 0):
                mu *= 0.70
                beta *= 0.70
            if shifted:
                mu *= 0.89
            a = mu * np.sin(2 * np.pi * rng.uniform(9, 12) * t + rng.uniform(0, 2*np.pi))
            b = beta * np.sin(2 * np.pi * rng.uniform(18, 23) * t + rng.uniform(0, 2*np.pi))
            framesignal[c] = (a + b + rng.normal(0, 0.28, SAMPLES)) * gain[c] * subject_gain[c]
            if shifted:
                framesignal[c] += 0.35 * np.sin(2*np.pi*0.5*t + rng.uniform(0, 2*np.pi))
        motion = float(rng.uniform(0, 0.3))
        contact = float(rng.uniform(0.85, 1.0))
        if noisy and rng.random() < 0.35:
            motion = float(rng.uniform(0.75, 1.0))
            framesignal += rng.normal(0, 1.5, framesignal.shape)
        if missing and rng.random() < 0.25:
            contact = 0.05
            framesignal[rng.integers(0, 4), :] = 0.0
        # Context can be absent; neural signal quality still applies.
        if rng.random() < 0.12:
            motion = contact = None
        framesignal.setflags(write=False)
        frames.append(Frame(framesignal, motion, contact))
    labels.setflags(write=False)
    return Dataset(tuple(frames), labels, partition, subjects, seed)
