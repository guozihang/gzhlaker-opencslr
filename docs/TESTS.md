# Tests and verification scope

## Lightweight CPU tests

These eight scripts run from `core/` without a GPU, a trained checkpoint, or a
downloaded dataset:

```bash
cd core
PYTHONPATH=. python tests/test_checkpoint_compat.py
PYTHONPATH=. python tests/test_upstream_structure_alignment.py
PYTHONPATH=. python tests/test_runtime_control.py
PYTHONPATH=. python tests/test_training_control_integration.py
PYTHONPATH=. python tests/test_decoder.py
PYTHONPATH=. python tests/test_hst.py
PYTHONPATH=. python tests/test_stats_integration.py
PYTHONPATH=. python tests/test_minimal_cpu.py
```

What they cover:

| Script | Scope |
|---|---|
| `test_checkpoint_compat.py` | Partitioning of checkpoint key differences; only provably inert keys may pass `strict=False` path |
| `test_upstream_structure_alignment.py` | Structural alignment conventions of the five historical architectures (no torch required) |
| `test_runtime_control.py` | Validation rules for mid-run hyperparameter changes |
| `test_training_control_integration.py` | Training-loop control wiring, using stubs rather than real torch modules |
| `test_decoder.py` | Decoder behavior |
| `test_hst.py` | HST resources/update/CAE/padding/save-restore/inference contracts |
| `test_stats_integration.py` | Sample statistics and result-file integration |
| `test_minimal_cpu.py` | Minimal CPU forward path |

## Recorded fresh-environment run

During the audit, the eight scripts above exited 0 in a fresh CPU environment:
Python 3.12.4, torch 2.16.0 (CPU), torchvision 0.29.2, NumPy 2.5.5,
opencv-python-headless 5.1.0.95, and PyYAML 6.0.5 (`pip check` reported no
broken requirements). The four unittest-style scripts reported 14, 21, 23, and
6 tests respectively (64 total); the other four scripts reported success.

The same record notes 64 additional lightweight checks from an earlier audit in
which only PyYAML was installed. Those checks are part of the same eight-script
set listed above, not extra evidence about training.

## Interface example check

The lightweight module example described in
[EXTENDING.md](EXTENDING.md#worked-module-example-a-causal-mean-in-the-temporal-container)
is not part of the eight scripts above. It was run on 2026-12-26 from the
repository root in the same reported CPU environment:

```bash
python core/example_temporal.py
```

It printed `CausalMean passed` and exited 0. The check uses PyTorch for a
weight-free container call and an expected-output assertion; it is an
interface check, not a training or WER result.

## What these tests do not verify

- No GPU training, full forward/backward run, real weight loading, or WER
  reproduction was executed as part of the fresh CPU check.
- No clean installation of `environment.yml` or the HST training environment was
  performed.
- `script/verify_installation.sh` was not run in the fresh CPU environment; it is
  an installation check for the recorded training environment.
- `test_training_control_integration.py` uses stubs for torch components, so it
  does not replace an end-to-end training run.
- The tests do not validate the HST resource contents, which are not in the
  repository, and do not establish that any historical reported WER is
  reproducible from the current checkout.

If you run the tests in another environment, record the interpreter, torch
version, and exact commit with the output.
