import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest

from neuroadapt_x.simulation import Frame, generate, CHANNELS, SAMPLES, SCENARIOS
from neuroadapt_x.decoder import Alignment, Decoder, Decision, decide, features, inspect
from neuroadapt_x.benchmark import measure, run_benchmark


@pytest.fixture
def training():
    data = generate(64, 9, "train")
    x = np.stack([features(f) for f in data.frames])
    return data, x, Decoder.fit(x, data.labels)


def test_reproducible_trials_but_not_duplicates():
    a = generate(32, 10, "train")
    b = generate(32, 10, "train")
    c = generate(32, 11, "test")
    assert np.array_equal(a.labels, b.labels)
    assert np.array_equal(a.frames[0].samples, b.frames[0].samples)
    assert not np.array_equal(a.frames[0].samples, c.frames[0].samples)
    assert not np.array_equal(a.frames[0].samples, a.frames[1].samples)
    assert sorted(np.bincount(a.labels)) == [16, 16]


def test_simulator_does_not_modify_global_rng():
    np.random.seed(14)
    expected = np.random.random(3)
    np.random.seed(14)
    generate(32, 10, "train")
    assert np.array_equal(np.random.random(3), expected)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_scenario_shape_finite_balanced(scenario):
    d = generate(32, 3, "test", scenario)
    assert all(f.samples.shape == (len(CHANNELS), SAMPLES) for f in d.frames)
    assert all(np.isfinite(f.samples).all() for f in d.frames)
    assert np.bincount(d.labels).tolist() == [16, 16]


@pytest.mark.parametrize("n", [0, 15, 17, 2049])
def test_invalid_window_count(n):
    with pytest.raises(ValueError):
        generate(n, 1, "test")


def test_unknown_scenario():
    with pytest.raises(ValueError):
        generate(32, 1, "test", "fake")


@pytest.mark.parametrize("samples,reason", [
    (np.zeros((1, 3)), "shape"),
    (np.full((4, SAMPLES), np.nan), "invalid_samples"),
    (np.full((4, SAMPLES), np.inf), "invalid_samples"),
    (np.full((4, SAMPLES), 30.0), "out_of_range"),
    (np.zeros((4, SAMPLES)), "flat_channel"),
    (np.full((4, SAMPLES), -2**63, dtype=np.int64), "out_of_range"),
    (np.full((4,SAMPLES), "x"), "invalid_samples"),
])
def test_malformed_frames_rejected(training, samples, reason):
    _, _, decoder = training
    result = decide(Frame(samples), decoder)
    assert result.label is None
    assert reason in result.reasons


def test_motion_contact_gate_and_missing_context(training):
    data, _, decoder = training
    signal = data.frames[0].samples
    assert "context_motion" in decide(Frame(signal, 0.99, 0.9), decoder).reasons
    assert "context_contact" in decide(Frame(signal, 0.1, 0.01), decoder).reasons
    assert "invalid_context" in decide(Frame(signal, float("nan"), 0.9), decoder).reasons
    assert inspect(Frame(signal)).valid
    assert inspect(Frame(signal, 0.99, 0.01), context=False).valid


def test_low_margin_abstain(training):
    data, _, _ = training
    class Uncertain:
        def score(self, row):
            return 0.01
    assert decide(data.frames[0], Uncertain()).reasons == ("low_margin",)
    assert decide(data.frames[0], Uncertain(), min_margin=0.0).label == 1


def test_nonfinite_backend_score(training):
    data, _, _ = training
    class Broken:
        def score(self, row):
            return float("nan")
    assert decide(data.frames[0], Broken()).label is None


def test_alignment_removes_mean_shift_and_has_no_label_argument(training):
    data, x, decoder = training
    target = x * 1.4 + 2
    align = Alignment.fit(x, target)
    actual = np.stack([align.apply(row) for row in target])
    assert np.allclose(actual.mean(0), x.mean(0))
    assert np.isfinite(actual).all()
    assert np.isfinite(decoder.score(actual[0]))
    with pytest.raises(ValueError):
        Alignment.fit(x, target[:2])


def test_invalid_training_labels(training):
    _, x, _ = training
    with pytest.raises(ValueError):
        Decoder.fit(x, np.zeros(len(x), dtype=int))


def test_metric_denominators_and_all_abstaining():
    m = measure([Decision(0, 2, ()),Decision(0,2,()),Decision(None,None,("low_margin",))],np.array([0,1,1]))
    assert m["coverage"] == pytest.approx(2/3)
    assert m["accepted_accuracy"] == 0.5
    assert m["wrong_accepted_fraction"] == pytest.approx(1/3)
    m = measure([Decision(None,None,("flat_channel",))],np.array([0]))
    assert m["accepted_accuracy"] is None and m["coverage"] == 0


def test_benchmark_split_and_actual_synthetic_alignment_benefit():
    r = run_benchmark(42, 64)
    assert r["data"] == "synthetic_only"
    assert not r["target_labels_used_for_fit"]
    assert not set(r["source_train_subjects"]) & set(r["target_subjects"])
    assert not set(r["source_train_subjects"]) & set(r["source_check_subjects"])
    for scenario in r["scenarios"].values():
        assert scenario["calibration_seed"] != scenario["test_seed"]
        for m in scenario["modes"].values():
            assert m["accepted"] + m["abstained"] == m["windows"]
            assert m["correct"] + m["wrong"] == m["accepted"]
            assert m["wrong_accepted_fraction"] <= m["coverage"]
    shift = r["scenarios"]["shift"]["modes"]
    assert shift["aligned"]["overall_correct_fraction"] > shift["fixed"]["overall_correct_fraction"]
    compound = r["scenarios"]["compound"]["modes"]
    assert compound["aligned_context_gate"]["coverage"] < compound["fixed"]["coverage"]


def test_benchmark_reproducibility_ignoring_timing():
    def remove_timing(r):
        for s in r["scenarios"].values():
            for m in s["modes"].values():
                m.pop("mean_compute_ms_per_window")
        return r
    assert remove_timing(run_benchmark(4, 32)) == remove_timing(run_benchmark(4, 32))


@pytest.mark.parametrize("seed,windows", [(-1,32),(42,31),(42,513),(2**32,64)])
def test_reject_invalid_benchmark_parameters(seed,windows):
    with pytest.raises(ValueError):
        run_benchmark(seed,windows)


def test_installed_module_invocation_and_nonoverwrite(tmp_path):
    path = tmp_path / "test report.json"
    args = [sys.executable,"-m","neuroadapt_x","benchmark","--windows","32","--output",str(path)]
    proc = subprocess.run(args, capture_output=True,text=True,cwd=tmp_path)
    assert proc.returncode == 0,proc.stderr
    assert json.loads(path.read_text())["data"] == "synthetic_only"
    before = path.read_bytes()
    proc = subprocess.run(args, capture_output=True,text=True,cwd=tmp_path)
    assert proc.returncode == 2
    assert path.read_bytes() == before


def test_heldout_subject_protocol_is_disjoint_and_reproducible():
    def run():
        report = run_benchmark(42, 32, heldout_subjects=True)
        assert report["evaluation_protocol"] == "heldout_synthetic_subjects"
        partitions = [set(report[k]) for k in (
            "source_train_subjects", "source_check_subjects",
            "target_calibration_subjects", "target_test_subjects")]
        assert all(not a & b for i, a in enumerate(partitions) for b in partitions[i+1:])
        assert not report["target_labels_used_for_fit"]
        for scenario in report["scenarios"].values():
            assert scenario["calibration_seed"] != scenario["test_seed"]
            for mode in scenario["modes"].values():
                assert mode["correct"] + mode["wrong"] == mode["accepted"]
                assert mode["accepted"] + mode["abstained"] == mode["windows"]
                mode.pop("mean_compute_ms_per_window")
        return report
    assert run() == run()


def test_heldout_cli(tmp_path):
    result = subprocess.run([sys.executable, "-m", "neuroadapt_x", "benchmark",
                             "--windows", "32", "--heldout-subjects"],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["target_calibration_subjects"] == [8, 9, 10]
    assert report["target_test_subjects"] == [11, 12, 13]
