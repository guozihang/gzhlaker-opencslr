# Reproducing and auditing the paper snapshot

This document is the ordered checklist for the WWW 2026 paper snapshot. It
separates what was actually verified from what remains an unverified step. The
reported runs were produced at commit `173e4ec` on branch `feat/hst-cslr`; the
branch also carries later documentation-only commits. Use `git rev-parse HEAD`
to record the exact checkout.

## 1. Get the code

```bash
git clone --branch feat/hst-cslr \
    https://github.com/guozihang/gzhlaker-opencslr.git OpenCSLR
cd OpenCSLR
```

The snapshot is not the upstream development repository. See
<https://github.com/immc-lab/OpenCSLR> for the historical project and its
released five-method checkpoint links.

## 2. Environments: three different things

Do not merge the following environments into one claim. A clean installation of
the full GPU training environment was **not** verified for this snapshot.

| Purpose | Interpreter / packages | Status |
|---|---|---|
| Base environment recorded in `environment.yml` / `requirements.txt` | Python 3.7, PyTorch ≥1.8, torchvision ≥0.9, CUDA 10.2 | Provided, but a clean install of the full training environment is unverified |
| Recorded HST training runs (historical server) | Python 3.8.0, PyTorch 1.12.1+cu116, torchvision 0.13.1, CUDA 11.6, 6×RTX 3090 | Recorded inventory only; not a complete portable lock file |
| Fresh lightweight CPU tests | Python 3.12.4, torch 2.16.0 (CPU), torchvision 0.29.2, NumPy 2.5.5, opencv-python-headless 5.1.0.95, PyYAML 6.0.5 | Eight test scripts passed; not a training-environment verification |

```bash
conda env create -f environment.yml
conda activate openslr
bash script/verify_installation.sh
```

`script/verify_installation.sh` checks the installed interpreter, dependencies,
configuration files, and imports. It was **not** part of the fresh CPU test run.
The exact test evidence is in [TESTS.md](TESTS.md).

## 3. Data and paths

Datasets are not distributed with the repository. Obtain each dataset from its
provider under the provider's terms. Counts in this snapshot are:

| Config name (`--dataset`) | Glosses | Classes incl. CTC blank | Train / Dev / Test |
|---|---:|---:|---:|
| `phoenix2014` | 1,295 | 1,296 | 5,671 / 540 / 629 |
| `phoenix2014-T` | 1,115 | 1,116 | 7,096 / 519 / 642 |
| `CSL-Daily` | 2,000 | 2,001 | 18,401 / 1,077 / 1,176 |

The names are case-sensitive. The glosses column excludes the CTC blank.
For PHOENIX-2014T, 1,115 glosses + one blank = 1,116 classes (not 1,066).

The preprocessing entry point is `core/preprocess/dataset_preprocess.py`:

```bash
cd core/preprocess

python dataset_preprocess.py --dataset phoenix2014 \
    --dataset-root /path/to/phoenix-2014-multisigner --process-image

python dataset_preprocess.py --dataset phoenix2014-T \
    --dataset-root /path/to/PHOENIX-2014-T --process-image

python dataset_preprocess.py --dataset CSL-Daily \
    --dataset-root /path/to/frames --target-path /path/to/target --process-image
```

Then edit the relevant section of `core/configs/dataset.yaml`. It contains:
`dataset_root`, `dict_path`, `preprocess_root`, `memmap_root`, `memmap_layout`,
`memmap_frame_shape`, `evaluation_dir`, and `evaluation_prefix`. Several paths
are relative to `core/`; `memmap_root` is a site-specific absolute path and must
be changed for a local installation.

**Unverified data path.** The shared feeder configuration uses
`datatype: memmap` and the experiment configs set `preopen_memmap: true`. The
shipped `core/preprocess/generate_memmap.py` provides three subcommands
(`ph`, `pht`, `csldaily`) but still contains the original server paths and an
OSS credential/upload step. It was not run as part of this verification. Treat
memmap creation, dictionary generation, and the exact ground-truth STM layout as
unverified local setup steps, and adjust the script for your paths before use.
A clean from-scratch data pipeline has not been demonstrated.

## 4. Checkpoints and an evaluation example

The five historical methods' public checkpoint links are tabulated in the
[root README](../README.md#released-checkpoint-links-for-the-five-earlier-methods).
They are external links copied from the upstream project; this snapshot did not
re-download each file, verify availability, or match each file's hash to a
former run. There is no released HST-CSLR checkpoint here.

The best checkpoint written by training is:

```text
<work_dir>/_best_model.pt
```

`--work-dir` is a directory for logs and result files; its trailing path prefix
is also used for the checkpoint filename. Do not use the old
`<work_dir>_best_model.pt` form.

Run this CorrNet / PHOENIX-2014 example from `core/`:

```bash
cd core
mkdir -p ./work_dir/corrnet_phoenix2014_eval
python main.py \
    --config configs/exp.yaml \
    --exp corrnet \
    --dataset phoenix2014 \
    --phase test \
    --load-weights /absolute/path/to/corrnet_phoenix2014.pt \
    --device 0 \
    --work-dir ./work_dir/corrnet_phoenix2014_eval
```

The test phase evaluates dev and test and writes these files under the work
directory:

- `experiment_result_dev.json`, `experiment_result_test.json`
- `experiment_result.json` (authoritative test result)
- `sample_statistics_dev.json`, `sample_statistics_test.json`

The paper's OpenCSLR CorrNet PHOENIX-2014 result is **19.5 / 19.4** dev/test.
A locally archived checkpoint from an earlier audit was re-evaluated to
**19.51 / 19.39** with the same scorer and complete sample coverage. We have not
confirmed that archived file is identical to any public upstream download, so
the latter is a historical local record, not proof of a public-weight
reproduction. The snapshot also does not retain a complete per-run
configuration and sample manifest for each of the five historical rows.
Changing `--dataset` without a per-run config is not a substitute for that
missing record.

For the exact config entries used for each model, the six-method table, sample
coverage, and qualifications, see the [root README](../README.md) and
[PROTOCOLS.md](PROTOCOLS.md).

## 5. HST-CSLR result record

The four final HST-CSLR runs are listed below (develop/test WER in %, one seed
per dataset). "Raw" uses the original logits for decoding; "masked" is the
paper-semantics variant with attention-masked BERT text features.

| Dataset | Configuration | `--exp` | Best epoch | Dev / Test |
|---|---|---|---:|---:|
| PHOENIX-2014 | Raw | `hst_phoenix2014` | 40 | 19.39 / 19.94 |
| PHOENIX-2014T | Raw | `hst_base_phoenix2014t` | 79 | 18.89 / 20.38 |
| CSL-Daily | Raw | `hst_base_csldaily` | 74 | 26.81 / 26.19 |
| PHOENIX-2014 | Masked | `hst_paper_masked_phoenix2014` | 72 | 20.87 / 21.34 |

Sample coverage: 540/629 (PHOENIX-2014), 519/642 (PHOENIX-2014T), and
1,077/1,176 (CSL-Daily), with zero skipped and zero failed samples on both
splits. The signed gaps vs. the cited references are respectively
+1.49 / +1.74, +1.49 / +1.28, −0.69 / −1.21, and +2.97 / +3.14 (dev/test).

HST resources are **not** in the repository. The required files (`l1.pt`,
`l2.pt`, `up_matrix.pt`, `ls_matrix.pt`, `ls_l2_matrix.pt`, `manifest.json`)
must be built with `script/build_hst_resources.py` or obtained separately. The
resource description CSV, BERT weights, and rule details are discussed in
[docs/hst/README.md](hst/README.md) and
[docs/hst/source_manifest.md](hst/source_manifest.md).

## 6. Training and evaluation recipes

Run from `core/`. The following shows the shape of the commands; use the exact
experiment section for the dataset:

```bash
export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
python main.py --config configs/exp.yaml --exp hst_phoenix2014 \
    --device 0 --random-seed 0 --work-dir ./work_dir/hst_phoenix2014

python main.py --config configs/exp.yaml --exp hst_phoenix2014 --phase test \
    --load-weights ./work_dir/hst_phoenix2014/_best_model.pt \
    --device 0 --work-dir ./work_dir/hst_phoenix2014_eval
```

Partial recipes (resource construction, forward-pass checks, historical
ablations) are in `docs/hst/README.md` and the supplement. The paper's commands
are a record of the successful runs, not evidence that the full training was
re-run in this environment.

## 7. What to report for a run

Use the result JSON and sample-statistics JSON files rather than copying only a
WER number. They record the dataset/split, seed, decoder, total/successful/
skipped/failed sample counts, and the `valid`/`invalid` status. A run with an
unprocessed rate above 5% is marked invalid. Check that the compared models used
the same sample manifest before interpreting WER differences.

## Limitations and evidence gaps

- The paper's six-method table combines historical OpenCSLR records (five
  methods; incomplete per-run config/sample records) with four HST-CSLR runs.
  It is not a controlled re-run of all methods.
- All results are single-seed. No between-seed variance estimate was computed;
  seeds are set after model construction, so they do not fully specify
  initialization.
- HST's external resources, the reconstructed node tensors, and the BERT
  encoder are not in the repository. The upstream description CSV has unclear
  licensing and remains a publication/availability constraint.
- The full HST training environment and a clean install from `environment.yml`
  are unverified; the fresh CPU tests only exercise lightweight code paths.
- No new efficiency/latency/memory measurement or transfer experiment was run
  for this revision. Backbone differences, efficiency, and transfer remain
  future work.
- Checkpoint links are external and were not exhaustively re-downloaded or
  matched to historical run records.
