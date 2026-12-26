# Troubleshooting the paper snapshot

All commands below assume you are at the repository root unless they say
otherwise. The paper snapshot keeps the original experiment configuration
layout: `exp.yaml` references a `network` and a `dataset` section.

| Symptom | Likely cause | What to do |
|---|---|---|
| `Unknown dataset ...` or config lookup fails | Dataset names are case-sensitive; only the names in `core/configs/dataset.yaml` exist | Use `phoenix2014`, `phoenix2014-T`, or `CSL-Daily`. Check `--dataset` and the section values in `exp.yaml`. |
| `FileNotFoundError` for a dataset, dictionary, memmap, or STM | The snapshot was recorded on the original server paths; `dataset.yaml` has an absolute `memmap_root` and relative preprocess paths | Edit the dataset section for your installation; run commands from `core/`; use the commands in [REPRODUCTION.md](REPRODUCTION.md). Do not assume the checked-in paths exist locally. |
| `No such file or directory: ..._best_model.pt` | Old checkpoint path form | The saved file is `<work_dir>/_best_model.pt`. Training appends `/` to `--work-dir` and writes that path; the evaluation example must pass the full file path. |
| `... 缺少必需数据 key ...` / shape error in a model | A container contract or config was changed | Read the error's available-keys list. Shared containers exchange fields through the data dictionary; an optional module should add a field, not remove or rename an existing one. Check the network's `model_args` and the dataset it is pointed at. |
| `权重与模型结构不匹配,拒绝加载` | SlowFast FUSE variant mismatch or SEN temporal-conv variant mismatch | Use the config matching the checkpoint: the default SlowFast config is `SLOWFAST_64x2_R101_50_50.yaml` (FuseFastToSlow); historical FuseBiAdd weights need `SLOWFAST_64x2_R101_50_50_FuseBiAdd.yaml`. For SEN, choose the upstream maxpool variant (default) or the historical `temporal_conv: liftpool` variant. Do not bypass the key-compatibility check. |
| `invalid` result / WER looks too good | More than 5% of samples were skipped or failed | Inspect `sample_statistics_dev.json` / `sample_statistics_test.json`; skipped and failed samples are not counted in WER. Fix data paths and rerun. Compare sample manifests across methods. |
| HST model cannot open `l1.pt`, `l2.pt`, `up_matrix.pt`, `ls_matrix.pt`, `ls_l2_matrix.pt`, or `manifest.json` | HST resources are external and not in this repository | Build them with `script/build_hst_resources.py` (see [hst/README.md](hst/README.md)) or provide compatible files under `core/resources/hst/...`. A fallback-template manifest is for smoke tests only and must not be reported as a paper number. |
| CUDA out of memory while training HST-CorNet | The correlation module with batch 2 and long clips can exhaust 24 GB | The recorded runs used `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128` and selected GPUs deliberately. Do not silently change batch size/settings and mix the result with the paper's single-seed record. |
| Weights & Biases login prompt or offline failure | `_common_experiment` has W&B enabled by default | Export `WANDB_MODE=disabled` for local/offline runs, or configure a project/account. |
| `bash: scripts/verify_installation.sh: No such file` | Old README had the wrong directory | Run `bash script/verify_installation.sh` from the repository root. |
| `conda env create` fails on a newer machine | `environment.yml` targets the historical Python 3.7 / CUDA 10.2 base environment; a clean install was not verified for this snapshot | Use an environment that matches the file, or recreate the recorded packages separately. Do not claim full training-environment verification from the lightweight CPU tests. |
| All CPU tests pass but training fails | The CPU tests use lightweight modules/stubs; they do not validate full GPU training or resource contents | Check the recorded environment, paths, dataset and HST resources; see [TESTS.md](TESTS.md) for the exact scope. |

## Reading the result files

For an evaluation, the work directory contains `experiment_result_dev.json`,
`experiment_result_test.json`, and (for an authoritative test run)
`experiment_result.json`. The `sample_statistics_{dev,test}.json` files contain
the per-sample success/skip/failure details. Use these fields, not just the
printed WER line. A run is valid only when `unprocessed_rate <= 0.05`; see
[PROTOCOLS.md](PROTOCOLS.md).

When asking for help, include the commit hash, exact command, interpreter and
torch versions, dataset section, the error traceback, and the result/statistics
JSON files with any private paths redacted.
