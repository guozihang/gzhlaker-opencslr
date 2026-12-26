# Extending OpenCSLR

This is the short extension guide for the paper snapshot. Two worked examples
are in the repository: HST-CSLR (a temporal module on the CorrNet backbone) and
PHOENIX-2014 → PHOENIX-2014T (a dataset adapter for the same recognizer).

## Add a model

1. Create `core/models/my_model.py`. Build a `SignLanguageModel` from four
   containers (spatial → temporal → loss → decoder) and decorate the builder
   function with `@register_model("my_model")`. The contracts and registry are
   defined in `core/models/__init__.py`; reusable building blocks are under
   `core/modules/` (`spatio/`, `temporal/`, `losses/`, `decoders/`, `others/`).
2. Add the module to the import list at the bottom of
   `core/models/__init__.py`. Importing it is what populates the registry.
   There is no dotted-path fallback.
3. Add a network section in `core/configs/network.yaml` with
   `model: my_model`, then reference it from a section in
   `core/configs/exp.yaml` with `network: my_model`. These three YAML files
   (`exp.yaml`, `network.yaml`, `dataset.yaml`) are the configuration entry
   points. Start with `--config configs/exp.yaml --exp <section>` from `core/`.

The data dictionary is shared across containers. A module reads its required
keys, adds or updates fields, and returns the same dictionary. For example, the
HST-CSLR extension adds `hst_updated_logits` while retaining the original
logits; the loss and evaluator entry points do not change. Adding a new field
is fine; removing an existing field or silently changing an existing field's
meaning is not. Register names with `Keys` in `core/models/__init__.py` rather
than scattering string literals.

Worked example: `core/models/hst.py`, `core/utils/hst_resources.py`, and the
`hst` network section in `core/configs/network.yaml`. The HST notes record the
full extension and its differences from the upstream implementation.

## Add a dataset adapter

1. Add a section to `core/configs/dataset.yaml`. The common keys are
   `dataset_root`, `dict_path`, `preprocess_root`, `memmap_root`,
   `memmap_layout`, `memmap_frame_shape`, `evaluation_dir`, and
   `evaluation_prefix`; paths are read relative to `core/` when you run from
   there. Change the site-specific paths for your installation.
2. Add preprocessing for the annotation format in
   `core/preprocess/dataset_preprocess.py` (and any dataset-specific step in
   `core/preprocess/<dataset>/`). The adapter should map each annotation row
   to the fields expected by `core/dataset/dataloader_video.py` and preserve
   the source row in `original_info`; the first field must match the scoring ID
   used by the ground-truth STM. Build the gloss dictionary from the
   training-only annotations. The PHOENIX-2014T section is the worked example.
3. The shared data loader still supplies the video tensor and valid lengths.
   Use the shared feeder (`VideoDataset`) and the shared evaluation manager
   whenever the new dataset fits those conventions. Models select the dataset
   by config section or by `--dataset <name>`; the name is case-sensitive.

The PHOENIX-2014 → PHOENIX-2014T example added a 1,115-entry dictionary plus
the CTC blank (1,116 classes) and left the training loop, data loader, and WER
evaluator intact. Do not infer dataset names, sample counts, or vocabulary
sizes from filenames: record them from the loaded dictionary and manifest.

## Worked module example: a causal mean in the temporal container

[`core/example_temporal.py`](../core/example_temporal.py) is a small,
weight-free temporal module that follows the same batch-dictionary contract.
It reads `Keys.PREDICTIONS` with time-major shape `T × B × D` and the valid
lengths `Keys.FEAT_LEN`. For `t > 0` it writes the mean of `x[t]` and `x[t-1]`
to `Keys.PREDICTIONS`; positions at or beyond each sample's valid length are
zeroed. It returns the unchanged `Keys.FEAT_LEN`. In `build_corrnet`, pass the
existing `conv1d`, `BiLSTM(args)`, `CausalMean()` and the existing `classifier`
to one `Container`; do not instantiate a second copy of the learned blocks.

From the repository root, the following must print `CausalMean passed` and
exit 0 (no checkpoint or dataset is needed):

```bash
python core/example_temporal.py
```

This is an interface check, not a new reported model or a substitute for a
GPU training run. The complete file, including its small expected-output
assertion, is [`core/example_temporal.py`](../core/example_temporal.py).

## Tests and reporting

- Run the CPU tests in [TESTS.md](TESTS.md) and record your interpreter/torch
  version and commit.
- If you run a new configuration, report its complete config section and data
  split alongside WER. The snapshot's historical numbers do not come with a
  complete per-run configuration for every dataset.
- The HST-CSLR resource build is documented in
  [hst/README.md](hst/README.md) and `script/build_hst_resources.py`.
- For path, dataset-name, checkpoint-load, and result-status problems, see
  [TROUBLESHOOTING.md](TROUBLESHOOTING.md).
