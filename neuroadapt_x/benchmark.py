"""Leakage-aware simulation benchmark with separate train/calibration/test data."""
from collections import Counter
from time import perf_counter
import numpy as np
from . import __version__
from .simulation import generate, SCENARIOS, Frame
from .decoder import Decoder, Alignment, Decision, decide, features, inspect


def measure(decisions: list[Decision], labels: np.ndarray) -> dict:
    if len(decisions) != len(labels) or not len(labels):
        raise ValueError("decisions and labels must have the same nonzero length")
    predicted = np.array([-1 if d.label is None else d.label for d in decisions])
    accepted = predicted != -1
    correct = int(np.sum(accepted & (predicted == labels)))
    wrong = int(np.sum(accepted & (predicted != labels)))
    count = int(accepted.sum())
    n = len(labels)
    reasons = Counter(r for d in decisions for r in d.reasons)
    return {"windows": n, "accepted": count, "abstained": n - count,
            "correct": correct, "wrong": wrong,
            "coverage": count / n, "accepted_accuracy": correct / count if count else None,
            "overall_correct_fraction": correct / n, "wrong_accepted_fraction": wrong / n,
            "abstention_reasons": dict(sorted(reasons.items()))}


def run_benchmark(seed: int = 42, windows: int = 128, *, heldout_subjects: bool = False) -> dict:
    if not 0 <= seed <= 2**32 - 100 or windows < 32 or windows > 512 or windows % 2:
        raise ValueError("seed must be in 0..4294967196; windows must be even in 32..512")
    train = generate(windows * 2, seed, "source_train", subjects=(0, 1, 2, 3, 4, 5))
    dev = generate(windows, seed + 1, "source_check", subjects=(6, 7))
    src = np.stack([features(f) for f in train.frames])
    model = Decoder.fit(src, train.labels)
    clean = measure([decide(f, model, min_margin=0, quality_gate=False) for f in dev.frames], dev.labels)
    calibration_subjects = (8, 9, 10)
    test_subjects = (11, 12, 13) if heldout_subjects else calibration_subjects
    scenarios = {}
    for i, scenario in enumerate(SCENARIOS):
        # Calibration and test always use independent trial RNG streams.
        # The optional held-out protocol also uses disjoint synthetic subject IDs.
        cal = generate(windows, seed + 10 + i*2, "target_calibration", scenario, calibration_subjects)
        test = generate(windows, seed + 11 + i*2, "target_test", scenario, test_subjects)
        rows = [features(f) for f in cal.frames if inspect(f).valid]
        alignment = Alignment.fit(src, np.stack(rows)) if len(rows) >= 16 else None
        modes = {
            "fixed": (None, False, False, 0.0),
            "aligned": (alignment, False, False, 0.0),
            "aligned_neural_gate": (alignment, True, False, 1.0),
            "aligned_context_gate": (alignment, True, True, 1.0),
        }
        result = {}
        for name, (a, gate, context, margin) in modes.items():
            start = perf_counter()
            decisions = [decide(f, model, a, quality_gate=gate, context=context, min_margin=margin) for f in test.frames]
            elapsed = perf_counter() - start
            result[name] = {**measure(decisions, test.labels), "mean_compute_ms_per_window": elapsed*1000/len(test.frames)}
        scenarios[scenario] = {"calibration_seed": cal.seed, "test_seed": test.seed,
                               "calibration_windows_used": len(rows), "alignment_applied": alignment is not None,
                               "modes": result}
    return {"schema_version": 1, "version": __version__, "data": "synthetic_only",
            "purpose": "offline research; no medical or hardware use",
            "seed": seed, "window_count": windows, "window_seconds": 2.0,
            "source_train_subjects": list(train.subjects), "source_check_subjects": list(dev.subjects),
            "target_subjects": sorted(set(calibration_subjects) | set(test_subjects)),
            "target_calibration_subjects": list(calibration_subjects),
            "target_test_subjects": list(test_subjects),
            "evaluation_protocol": "heldout_synthetic_subjects" if heldout_subjects else "within_target_subjects",
            "target_labels_used_for_fit": False,
            "source_check": clean, "scenarios": scenarios,
            "limitations": ["artificial class patterns and context, not biological or flight data",
                            "margins are not calibrated confidence probabilities",
                            "compute timing excludes two-second window acquisition",
                            ("target calibration and test use disjoint synthetic subject IDs in the same artificial domain"
                             if heldout_subjects else
                             "target calibration and test use same synthetic subjects with separate trials")] }
