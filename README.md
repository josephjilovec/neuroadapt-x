# NeuroBio Symbiosis

**v0.2.0 — open-source research into resilient human–machine and biohybrid interfaces**

NeuroBio Symbiosis (formerly NeuroAdapt-X) studies a central challenge for future neurotechnology: decoders trained under one set of recording conditions can fail when signals drift, electrodes change, motion introduces artifacts, or context becomes unavailable. The supported runtime is an offline, lightweight simulation and evaluation platform; its wider research vision is a consent-controlled **neuro-bio symbiosis interface** joining neural, peripheral and environmental signals with adaptive software.

The research vision extends beyond the brain to peripheral biosensing, adaptive AI, and future biohybrid interfaces; these directions are not implemented biomedical capabilities. The existing Python distribution and CLI (`neuroadapt-x`) and import path (`neuroadapt_x`) retain their names for compatibility.

Read the [research and futures roadmap](docs/RESEARCH_ROADMAP.md) for the 2025–2026 evidence, proposed architecture, and longer-term biohybrid hypotheses.

## Quick start — Windows, macOS, Linux

Prerequisites: Python 3.11 or 3.12 and Git. Install a native Python interpreter (arm64 on Apple Silicon, x64 on Intel). The current package needs only NumPy; no GPU, network service, neural device, API key, or real biological data is required. Initial installation needs package registry access.

```sh
git clone https://github.com/josephjilovec/neuroadapt-x.git neurobio-symbiosis
cd neurobio-symbiosis
python -m venv .venv
```

Activate the environment on Windows PowerShell: `.venv\Scripts\Activate.ps1`; macOS/Linux: `source .venv/bin/activate`. On macOS/Linux use `python3` if `python` is unavailable. If PowerShell blocks activation, invoke `.venv\Scripts\python.exe` directly instead of changing system policy.

```sh
python -m pip install -e .
neuroadapt-x --version
neuroadapt-x benchmark --seed 42 --windows 64 --output report.json
```

The output argument is optional; when specified it creates a new file and refuses to overwrite an existing report. The command also prints JSON. Alternatively, `python -m neuroadapt_x benchmark --windows 64` or `python scripts/run_pipeline.py --windows 64` runs the same maintained benchmark. Even window counts 32–512 are supported per scenario.

## What is implemented

| Layer | Current capability |
| --- | --- |
| Synthetic inputs | Four-channel artificial EEG-like windows and optional motion/contact nuisance metadata |
| Baseline encoder | Windowed FFT log-bandpower spectral features spanning two simulated motor-imagery bands (8–13 Hz and 13–30 Hz) |
| Decoder | Regularized two-class linear discriminant model; generic offline score-backend interface |
| Adaptation | CORAL-style whitening/recoloring fitted on separate **unlabeled** target calibration windows |
| Quality gate | Explicit rejection of invalid shape, nonfinite/out-of-range values, flat channels, broadband artifacts, invalid/poor context or small decision margin |
| Benchmark | Fixed versus aligned decoder, neural-only gate versus neural-plus-context gate, independent calibration and test trials |
| Evidence report | Counts, coverage, accepted accuracy, wrong accepted fraction, abstention reasons and measured compute time |

All labels are artificial virtual left/right class indicators. A decision of `None` means abstain, not a command to any external device. Context is simulated metadata, not inferred stress, cognitive state, health status or a clinical sensor reading. The margin is **not** a calibrated probability. No real hardware is accessed or controlled.

The generator separates source train subjects (0–5), source-check subjects (6–7), and target subjects (8–10). Target calibration and test share the synthetic target subjects/domain, but use independent random streams and trials. This is a within-target adaptation demonstration, not a proof of zero-shot generalization to real people. Calibration only receives features from windows that pass quality checks; target labels are never used to fit alignment. The report records when too few calibration windows were available and alignment was not applied.

### Interpreting the evaluation

The benchmark covers clean, channel-gain drift, broadband artifacts, channel dropout and compound conditions. Compare:

- `fixed`: baseline without adaptation or optional quality/margin gate.
- `aligned`: fixed decoder with label-free feature alignment; no quality/margin gate.
- `aligned_neural_gate`: alignment plus neural quality checks and decision margin.
- `aligned_context_gate`: additionally uses optional synthetic motion and contact metadata; missing context falls back to neural checks.

Invalid signal dimensions or nonfinite/out-of-range samples are always refused. Conditional accepted accuracy must be read alongside **coverage** (accepted/total), **overall correct fraction** (correct/total) and **wrong accepted fraction** (wrong accepted/total). A model abstaining on every window has no defined accepted accuracy; the JSON reports null. Compute time excludes acquisition (a simulated window spans two seconds) and is machine-dependent; it is not an implant latency measurement.

No human data, biomedical validity, spaceflight suitability, safety certification or therapeutic benefit has been demonstrated. The simulation intentionally constructs domain shifts; adaptation may improve, worsen or preserve performance depending on assumptions and seed. Use multiple seeds and independent real-world evaluations before any scientific claim.

## Developer checks

```sh
python -m pip install -e ".[test]"
python -m pytest
python -m pip wheel --no-deps . --wheel-dir wheelhouse
```

The optional original MNE Epochs conversion test can be enabled via `python -m pip install -e ".[test,legacy-eeg]"`. Automated checks target Linux, Windows, Intel macOS and Apple Silicon macOS with Python 3.11/3.12, plus an optional MNE conversion job. See [CI results](https://github.com/josephjilovec/neuroadapt-x/actions).

## Design boundaries

- No patient or astronaut data collection, brain-reading claims, stimulation, drug/cell release, actuator control, hardware connection or medical decisions.
- The code is educational and offline; it does not establish medical safety, diagnosis, clinical effectiveness or regulatory readiness.
- Future real-data studies require authorized, appropriately governed datasets, consent, independent validation and relevant clinical/regulatory review. Keep identifiable neural data out of public repositories.
- No online autonomous model replacement. New backends must be benchmarked independently and selected explicitly.

## Historical prototype

The earlier `src/` and `config.py` prototypes are retained for research context. The original EEGNet/training/preprocessing and streaming pipeline referenced missing modules and mock interfaces; those pieces are not part of the maintained install or claimed as functioning. The legacy synthetic generator and configuration tests are preserved with fixes for repeated trial RNG resets, odd-sized datasets and path serialization. MNE conversion is optional, not a default dependency. The supported entry point is now the `neuroadapt_x/` package.

## License

[MIT](LICENSE), consistent with the license stated in the original README and contribution guide.

### Optional held-out artificial subject benchmark

The default benchmark intentionally uses the same synthetic target subject IDs
for unlabeled adaptation and independent test trials. To test a different
synthetic cohort without changing the default protocol:

```sh
neuroadapt-x benchmark --seed 42 --windows 64 --heldout-subjects
```

With this flag, source training IDs 0–5, source-check IDs 6–7, target
calibration IDs 8–10, and target test IDs 11–13 are mutually disjoint.
The report records both target sets, the protocol, independent trial seeds,
and whether alignment was applied. The decoder still sees **no target labels
when fitting**. The artificial domain effect remains shared between
calibration and held-out target cohorts, so this is not a wholly unseen domain.

Illustrative offline result at seed 42 (64 artificial windows per scenario);
each cell is correct / wrong / abstained:

| Scenario | Fixed decoder | Aligned + context gate |
| --- | ---: | ---: |
| Clean | 58 / 6 / 0 | 59 / 1 / 4 |
| Shift | 32 / 32 / 0 | 60 / 0 / 4 |
| Artifact | 54 / 10 / 0 | 42 / 0 / 22 |
| Dropout | 45 / 19 / 0 | 40 / 2 / 22 |
| Compound | 32 / 32 / 0 | 24 / 4 / 36 |

This single seeded comparison shows the important coverage/error trade-off:
abstention can eliminate some wrong decisions while reducing the fraction of
all windows classified correctly. Repeat multiple seeds before interpreting
even the simulated result. These are generated signals, not human EEG,
clinical performance, real-person generalization, hardware results or
biomedical evidence. Compute timings and exact floating-point values depend
on NumPy/platform versions.
