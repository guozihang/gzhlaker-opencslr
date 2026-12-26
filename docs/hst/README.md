# HST-CSLR integration (OpenCSLR extension)

This directory records the independent implementation of **Hierarchical
Sub-action Tree (HST-CSLR)** on the OpenCSLR CorrNet backbone, the differences
from the upstream paper/code, and the final run record.

- **Implementation:** independent reimplementation; the upstream repository has
  no license, so no upstream code, resource, or weight is copied into this
  repository.
- **Backbone:** OpenCSLR CorrNet (ResNet18 + temporal convolution + BiLSTM +
  CTC/distillation).
- **Status:** implementation, configs, resource builder, and tests are present.
  Four final training runs were recorded (table below). The code here is the
  one used for those runs; the later edits in this snapshot are documentation
  corrections only.

## 1. Code locations

| File | Purpose |
|---|---|
| `core/models/hst.py` | HST model: resource bank, tree search, hierarchy update, CAE loss, decoding choice |
| `core/utils/hst_resources.py` | Resource shape/vocabulary hash checks and loading |
| `script/build_hst_resources.py` | Resource builder (TF-IDF + KMeans + offline BERT) |
| `core/configs/network.yaml` | HST network sections |
| `core/configs/exp.yaml` | HST experiment sections |
| `core/tests/test_hst.py` | Resource/update/CAE/padding/save-restore/inference tests |
| `docs/hst/source_manifest.md` | Historical source/environment and resource inventory (dated Phase 0 record) |
| `docs/hst/upstream_analysis.md` | Paper/upstream implementation differences and design |
| `docs/hst/execution_log.md` | Dated chronological run/decision record |

## 2. Resources

Training and inference read the following files from the resource directory:
`l1.pt`, `l2.pt`, `up_matrix.pt`, `ls_matrix.pt`, `ls_l2_matrix.pt`, and
`manifest.json`. They are **not committed**. The resources used for the
reported runs were built on the original server from the upstream description
CSV (local use only; licensing is unresolved — see §5).

Description input supports JSONL or CSV:

```jsonl
{"gloss": "A", "sentences": ["Point to the side with your index finger.", "..."]}
{"gloss": "AACHEN", "sentences": ["..."]}
```

```csv
sentence,word_index
"Point to the side with your index finger.",0
```

`word_index` is the 0-based gloss index (the CTC blank is not in the
description; matrices add it automatically). Without `--allow-missing`, every
gloss must have a description. `--fallback` builds a template description for
smoke tests only; its manifest marks it as non-semantic and its WER must not be
reported as a paper result.

```bash
python script/build_hst_resources.py \
  --dataset phoenix2014 \
  --descriptions path/to/descriptions.jsonl \
  --output-dir core/resources/hst/phoenix2014
```

The text encoder is the paper's `bert-base-uncased` (77 tokens, 768 dims), read
from the local cache for these runs; the upstream implementation uses CLIP.
See `docs/hst/source_manifest.md` for the resource paths and terms; that file
is a historical inventory, not a driver script.

## 3. Final runs and results

The four final runs below use one seed per dataset. `--exp` values come from
`core/configs/exp.yaml`.

| Dataset | Configuration | `--exp` | Network | Best epoch | Dev / Test WER |
|---|---|---|---|---:|---:|
| PHOENIX-2014 | Raw logits | `hst_phoenix2014` | `hst` | 40 | 19.39 / 19.94 |
| PHOENIX-2014T | Raw logits | `hst_base_phoenix2014t` | `hst_phoenix2014t` | 79 | 18.89 / 20.38 |
| CSL-Daily | Raw logits | `hst_base_csldaily` | `hst_csldaily` | 74 | 26.81 / 26.19 |
| PHOENIX-2014 | Masked | `hst_paper_masked_phoenix2014` | `hst_paper_masked_phoenix2014` | 72 | 20.87 / 21.34 |

Sample coverage for the raw runs was 540/629 (PHOENIX-2014), 519/642
(PHOENIX-2014T), and 1,077/1,176 (CSL-Daily) on dev/test with zero skipped and
zero failed samples. The signed test gaps versus the cited references are
+1.74, +1.28, −1.21, and +3.14 respectively. The full historical table with
dev and test gaps and run records is in the supplement.

Reported commands (use the matching `--exp` and output directory for each row):

```bash
cd core
export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

python main.py --config configs/exp.yaml --exp hst_phoenix2014 \
    --device 0 --random-seed 0 --work-dir ./work_dir/hst_phoenix2014

python main.py --config configs/exp.yaml --exp hst_phoenix2014 --phase test \
    --load-weights ./work_dir/hst_phoenix2014/_best_model.pt \
    --device 0 --work-dir ./work_dir/hst_phoenix2014_eval
```

For evaluation on the other datasets use their own section
(`hst_base_phoenix2014t`, `hst_base_csldaily`), dataset, checkpoint, and work
directory. The other `hst_*` sections in `exp.yaml` are development
explorations and are not part of the paper's final table. See
[../REPRODUCTION.md](../REPRODUCTION.md) for the general evaluation path.

## 4. Configuration and differences from the upstream implementation

The main model flags (in `model_args`) are:

| Flag | Meaning / final setting |
|---|---|
| `hst_alpha` | Hierarchy update coefficient; must agree with the resource manifest (1.5) |
| `hst_max_text_len`, `hst_text_dim` | Text feature shape (77 / 768) |
| `hst_cae_mode` | `l1` (default, upstream behaviour) or `paper` / `l1_l2` |
| `hst_mask_padded_l2` | Mask padded level-2 nodes (true) |
| `hst_decode_updated_logits` | Decode with updated logits; `false` for the three raw runs, `true` for the masked PHOENIX-2014 run |
| `hst_ctc_on_updated` | Use updated logits for SeqCTC; same split as above |
| `hst_update_mode` | `mul` (default, logits × W) or `add` (diagnostic) |
| `hst_update_scale` | Inference update strength; 0 = original logits |
| `hst_l2_projection_chunk` | Level-2 text projection chunk size (16) |

The CAE loss weight in the final configurations is 0.0005. The three raw runs
use the original logits for both CTC and decoding. The masked PHOENIX-2014
configuration turns on both updated-logit flags and uses the attention-masked,
rebuilt text features.

Key differences from the upstream paper/code (complete list in
`upstream_analysis.md`):

- Upstream evaluation uses the original logits: the tree update is computed
  during training but does not enter its loss or decoding. The default here is
  the same. The `hst_paper_masked_phoenix2014` configuration is the
  paper-semantics variant; it was run only on PHOENIX-2014 and is worse than
  the raw baseline there.
- Upstream uses CLIP; this implementation uses BERT, the paper's stated text
  encoder.
- Upstream CAE operates only at the first level; this implementation defaults
  to `l1` and can optionally compare levels. It does not add upstream's
  LiftPool regularizer (OpenCSLR CorrNet uses MaxPool).
- The spatial/temporal network reuses OpenCSLR CorrNet and differs from the
  upstream HST-CSLR network; upstream checkpoints therefore cannot be converted
  and there is no official-weight consistency claim.

The earlier update-strength sweep on the epoch-40 PHOENIX-2014 checkpoint
(found no positive gain from stronger additive/multiplicative tree priors) and
the scoring-replay results are in the paper supplement, not in the main paper.
They are diagnostics for this checkpoint and should not be generalized to all
training configurations.

## 5. Verification, limits, and historical notes

Tests: run `PYTHONPATH=. python tests/test_hst.py` from `core/`, plus the other
scripts in [../TESTS.md](../TESTS.md). The CPU tests check resource/update/CAE
contracts and lightweight paths; they do not substitute for a GPU training run
or prove the HST resource contents.

Limitations:

- The resource descriptions came from the upstream description CSV (local use
  only; permission/licensing must be resolved before redistribution). One
  CSL-Daily gloss has no description (upstream coverage 1999/2000), so its
  tree membership is zero.
- The four results are one seed each; no multi-seed variance is available.
- There is no official HST-CSLR checkpoint in this snapshot and the upstream
  Google Drive resources were unreachable. Official-checkpoint controls were
  not run.
- The full training environment is not completely locked, and a clean install
  of the HST environment was not verified. The base `environment.yml` targets
  Python 3.7 / CUDA 10.2; the recorded HST runs used Python 3.8.0 / PyTorch
  1.12.1+cu116 / CUDA 11.6.
- On 24 GB cards, batch 2 plus long clips can OOM in the CorrNet correlation
  module; the recorded runs used `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`
  and selected GPUs deliberately.
- The masked PHOENIX-2014 result (20.87 / 21.34) did not beat the raw HST-CSLR
  baseline (19.39 / 19.94); no masked result was run on the other two datasets.

For the dated history of the work (including the old pre-final statuses that
are superseded by this page), see `execution_log.md`. The dated
`source_manifest.md` is the source for environment/resource inventory numbers;
the paper supplement is the authoritative current description of the final
runs, their coverage, and the controlled comparisons.
