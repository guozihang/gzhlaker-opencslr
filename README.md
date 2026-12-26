# OpenCSLR: An Open-Source Toolbox for Continuous Sign Language Recognition

> **WWW 2026 paper snapshot.** This branch (`feat/hst-cslr`) is the code and
> experiment record for the manuscript *OpenCSLR: An Open-Source Toolbox for
> Continuous Sign Language Recognition*. The manuscript links to this
> repository; check out the `feat/hst-cslr` branch for the paper snapshot, whose
> reported runs were produced at commit `173e4ec`. It is not the upstream
> OpenCSLR development branch.
>
> - **This paper snapshot (code, configs, records):**
>   <https://github.com/guozihang/gzhlaker-opencslr>
> - **Historical OpenCSLR project and released checkpoints:**
>   <https://github.com/immc-lab/OpenCSLR>
> - **How to reproduce / what is verified:** [docs/REPRODUCTION.md](docs/REPRODUCTION.md)

## What this snapshot contains

A shared dictionary and training/evaluation pipeline, six CSLR recognizers, and
two worked extensions: an HST-CSLR temporal module (CorrNet backbone) and a
dataset adapter from PHOENIX-2014 to PHOENIX-2014T. The measured code is the
version used for the paper's results; this documentation revision adds only a
weight-free interface example (`core/example_temporal.py`) and clarifications
in this README and under `docs/`.

**Verified on this snapshot:** eight lightweight CPU test scripts pass in a
fresh Python 3.12 environment (see [docs/TESTS.md](docs/TESTS.md)). The four
paper-reported HST-CSLR runs and the historical five-method results are
single-seed records, not a new multi-seed study.

**Not verified:** a clean installation of the full GPU training environment, a
GPU re-run of the paper configurations, weight re-downloads from every external
link, and the HST resource build in this checkout. HST weights, derived node
tensors, datasets, and the BERT weights needed to rebuild the tree are external
to this snapshot. See [Limitations and evidence gaps](docs/REPRODUCTION.md#limitations-and-evidence-gaps).

## Shortest path to an evaluation

```bash
# 1. Get the paper snapshot
git clone --branch feat/hst-cslr \
    https://github.com/guozihang/gzhlaker-opencslr.git OpenCSLR
cd OpenCSLR

# 2. Environment (the file records the Python 3.7 / CUDA 10.2 base environment;
#    the paper's HST runs used a separate Python 3.8 environment)
conda env create -f environment.yml
conda activate openslr
bash script/verify_installation.sh

# 3. Data and paths: obtain a dataset, run its preprocessing, and edit the paths
#    in core/configs/dataset.yaml (dataset_root, dict_path, memmap_root).
cd core/preprocess
python dataset_preprocess.py --dataset phoenix2014 \
    --dataset-root /path/to/phoenix-2014-multisigner --process-image
cd ..

# 4. Evaluate one released checkpoint (swap method/config/weight as needed).
#    The five earlier methods' upstream checkpoint links are below.
python main.py --config configs/exp.yaml --exp corrnet --phase test \
    --load-weights /path/to/corrnet_phoenix2014.pt \
    --device 0 --work-dir ./work_dir/corrnet_phoenix2014_eval

# 5. Train from scratch with the same entry point (one GPU shown).
#    This is a command recipe, not a newly recorded paper run.
python main.py --config configs/exp.yaml --exp corrnet --dataset phoenix2014 \
    --phase train --device 0 --random-seed 0 \
    --work-dir ./work_dir/corrnet_phoenix2014_train

# 6. Read the result files in the work directory:
#    experiment_result.json, experiment_result_{dev,test}.json,
#    sample_statistics_{dev,test}.json
```

The evaluation path uses `datatype: memmap`. The shipped
`core/preprocess/generate_memmap.py` still contains experiment-server paths and
an OSS upload step; adapting and running it is an unverified step. The exact
preprocessing/memmap routes, vocabulary counts, checkpoint notes, and expected
numbers are in [docs/REPRODUCTION.md](docs/REPRODUCTION.md).

- `--exp` chooses a section of `core/configs/exp.yaml`; that section's
  `network:` selects a section of `network.yaml`, and its `dataset:` selects a
  section of `dataset.yaml` (the `--dataset` option overrides that choice).
- `--work-dir` is the directory for logs and result files, **and** its trailing
  path prefix is used for checkpoints: the best checkpoint is
  `<work_dir>/_best_model.pt` (the code appends the separator to `--work-dir`).
- `--device none` is available for CPU runs, but the paper's training and
  evaluation measurements used GPUs.

## Reported results

Development / test WER in %, lower is better. This is the complete paper table.
Rows for the five earlier methods are historical OpenCSLR records; the
HST-CSLR rows are **Raw**-logit single runs from this snapshot. A dash means the
cited work reports no reference number; it is not filled from another source.

| Method | PHOENIX-2014 ref | OpenCSLR | PHOENIX-2014T ref | OpenCSLR | CSL-Daily ref | OpenCSLR |
|---|---:|---:|---:|---:|---:|---:|
| VAC+SMKD | 19.8 / 20.5 | 19.2 / 20.3 | — | 19.9 / 20.7 | — | 27.6 / 27.6 |
| TLP | 19.7 / 20.8 | 20.4 / 20.8 | 19.4 / 21.2 | 19.5 / 21.4 | — | 33.0 / 31.9 |
| SEN | 19.5 / 21.0 | 20.6 / 20.6 | 19.3 / 20.7 | 19.9 / 20.6 | 31.1 / 30.7 | 32.2 / 30.9 |
| CorrNet | 18.8 / 19.4 | 19.5 / 19.4 | 18.9 / 20.5 | 18.9 / 19.9 | 30.6 / 30.1 | 27.6 / 26.4 |
| SlowFast | 18.0 / 18.3 | 18.5 / 18.7 | 17.7 / 18.7 | 18.7 / 19.7 | 25.5 / 24.9 | 25.7 / 25.1 |
| HST-CSLR | 17.9 / 18.2 | 19.39 / 19.94 | 17.4 / 19.1 | 18.89 / 20.38 | 27.5 / 27.4 | 26.81 / 26.19 |

Notes and source details:

- The VAC+SMKD PHOENIX-2014 reference comes from the authors' combined
  configuration. Reference values are as cited in the manuscript and were not
  re-produced here.
- The snapshot does not preserve a complete per-run configuration and sample
  manifest for each of the five historical rows, so they are used as historical
  comparisons rather than as a claim that every original protocol was audited.
- The HST-CSLR rows use the raw logits for decoding. The paper also reports one
  **masked** PHOENIX-2014 variant (dev 20.87 / test 21.34, epoch 72). On the raw
  HST runs, dev/test sample coverage was 540/629, 519/642, and 1,077/1,176 with
  zero skipped or failed samples.
- These are single-seed results. The recorded runs use one seed and do not
  estimate between-seed variability.
- The table is transcribed from the manuscript. The authoritative description
  of protocols, historical qualifications, and the HST runs is in
  [docs/PROTOCOLS.md](docs/PROTOCOLS.md) and
  [docs/hst/README.md](docs/hst/README.md).

### Model Zoo: config entries for the six models

Method labels follow the manuscript. VAC+SMKD is the combined configuration
of VAC (Visual Alignment Constraint) and SMKD (Self-Mutual Distillation
Learning), whose `--exp` entry is `vac`; it is not a result for VAC alone. The
other full names are TLP (Temporal Lift Pooling), SEN (Self-Emphasizing
Network), CorrNet (Continuous Sign Language Recognition with Correlation
Network), SlowFast (Slowfast Network for Continuous Sign Language
Recognition), and HST-CSLR (Hierarchical Sub-action Tree for Continuous Sign
Language Recognition).

| Method | Experiment section (`--exp`) | Default dataset in `exp.yaml` | Weight status |
|---|---|---|---|
| SlowFast | `baseline` | PHOENIX-2014 (its feeder skips one dev and one test clip by default) | upstream links below (3) |
| TLP | `tlp` | CSL-Daily | upstream links below (3) |
| VAC+SMKD | `vac` | PHOENIX-2014 | upstream links below (3) |
| SEN | `sen` | PHOENIX-2014 | upstream links below (3) |
| CorrNet | `corrnet` | PHOENIX-2014 | upstream links below (3) |
| HST-CSLR (Raw) | `hst_phoenix2014`, `hst_base_phoenix2014t`, `hst_base_csldaily` | PHOENIX-2014, PHOENIX-2014T, CSL-Daily respectively | no released checkpoint; resources must be rebuilt |
| HST-CSLR (Masked) | `hst_paper_masked_phoenix2014` | PHOENIX-2014 | no released checkpoint; resources must be rebuilt |

Other `hst_*` experiment sections are development ablations, not part of the
paper's reported table. For the historical methods the snapshot does not retain
a complete per-run configuration for every dataset; in particular, changing
`--dataset` alone is not guaranteed to reproduce a historical number.

### Datasets

| Dataset | Glosses (without blank) | Classes incl. CTC blank | Train / Dev / Test |
|---|---:|---:|---:|
| PHOENIX-2014 | 1,295 | 1,296 | 5,671 / 540 / 629 |
| PHOENIX-2014T | 1,115 | 1,116 | 7,096 / 519 / 642 |
| CSL-Daily | 2,000 | 2,001 | 18,401 / 1,077 / 1,176 |

The dataset names accepted by the configs are case-sensitive:
`phoenix2014`, `phoenix2014-T`, `CSL-Daily` (the code also has a `CSL` section,
but it is not one of the three benchmarks). `DatasetManager` reads the gloss
dictionary and sets `num_classes = len(gloss_dict) + 1`; the `num_classes` in a
network section is only a fallback and should not be treated as authoritative.
Datasets are not redistributed here.

### Released checkpoint links for the five earlier methods

The following are the upstream OpenCSLR project's links to the released best
weights (15 links: five methods × three datasets), copied from
[the upstream README `Pretrained Model Weights` section](https://github.com/immc-lab/OpenCSLR#pretrained-model-weights).
They are **external**, were not re-downloaded or re-verified for this snapshot,
and may require a Baidu account. Check that a checkpoint's architecture corresponds
to the config and dataset you evaluate.

| Method | PHOENIX-2014 | PHOENIX-2014T | CSL-Daily |
|---|---|---|---|
| VAC+SMKD | [download](https://pan.baidu.com/s/1XVDlqIVebkLniN6ZvF3xsw?pwd=ytip) | [download](https://pan.baidu.com/s/1A0N8sNUyPeZNqQ2S93jqlQ?pwd=1ryb) | [download](https://pan.baidu.com/s/1hR_JzI7F_7zxtVFR6j-Aag?pwd=e1t6) |
| TLP | [download](https://pan.baidu.com/s/1rxW0Bfp3q_o3ypxZMaVqSA?pwd=53gc) | [download](https://pan.baidu.com/s/1xbgIbLTMNqWrLyhvUaJi_Q?pwd=jdhu) | [download](https://pan.baidu.com/s/1T0ugjdP3AKMEHQkFp__GmQ?pwd=5z53) |
| SEN | [download](https://pan.baidu.com/s/1tFelts-E7XEuibjJMz88Uw?pwd=gt98) | [download](https://pan.baidu.com/s/1KtK5EhUmlRkL8WEKjjMOBg?pwd=qehs) | [download](https://pan.baidu.com/s/1zmQMFCes_Hh0sTEjc6ITKA?pwd=53tu) |
| CorrNet | [download](https://pan.baidu.com/s/1bu0hJaMfDBoCShB5USuKfw?pwd=diwp) | [download](https://pan.baidu.com/s/1wMtZV6XQCDrqNKtF6A1Qpg?pwd=v4si) | [download](https://pan.baidu.com/s/16tD4ZOZ1KTgUBPJGwrYKHA?pwd=cue3) |
| SlowFast | [download](https://pan.baidu.com/s/1c0h4dU30NZd4XytUDrGaBw?pwd=j7er) | [download](https://pan.baidu.com/s/1tRxC06MdtOPer0YQBy6IdA?pwd=meqd) | [download](https://pan.baidu.com/s/1DTdIQY8zTitAoBG5KpwJ9w?pwd=ke7j) |

There is **no released HST-CSLR checkpoint** in this snapshot. Its resources must
be built separately; see [docs/hst/README.md](docs/hst/README.md).

## Extending the framework

- **[Extension guide](docs/EXTENDING.md)** — registering a model, adding a
  dataset adapter, and where the HST-CSLR / PHOENIX-2014T examples live.
- **[Protocols](docs/PROTOCOLS.md)** — shared data conventions, decoding, WER,
  and sample-validity accounting.
- **[HST-CSLR integration](docs/hst/README.md)** — final runs, configs,
  resource construction, and the differences from the upstream paper/implementation.
- **[Tests](docs/TESTS.md)** — what the CPU tests cover and what they do not.
- **[Troubleshooting](docs/TROUBLESHOOTING.md)** — common path, config, and
  checkpoint issues.
- [MCP experiment-management server](mcp_server/README.md) — developer tooling
  present in this branch; it is not part of the paper's quantitative evaluation.

## At a glance: what is new in this snapshot

- The HST-CSLR implementation and resource builder, the documented differences
  from the upstream implementation, and the recorded HST runs.
- A dataset adapter example from PHOENIX-2014 to PHOENIX-2014T.
- Result and sample-statistics JSON output, with invalid-run marking when the
  unprocessed rate exceeds 5%.

## Citation

If you use this snapshot, please cite the manuscript:

```bibtex
@misc{guo2026opencslr,
  title  = {OpenCSLR: An Open-Source Toolbox for Continuous Sign Language Recognition},
  author = {Guo, Zihang and Ren, Jiawei and Zhang, Hongwei and Du, Yiming and Zhang, Huaiwen},
  year   = {2026},
  note   = {WWW 2026 manuscript}
}
```

## License and contact

This project is distributed under the MIT License; see [LICENSE](LICENSE).
The original OpenCSLR project is at <https://github.com/immc-lab/OpenCSLR>.
Please use the [issue tracker](https://github.com/guozihang/gzhlaker-opencslr/issues)
for problems specific to this paper snapshot.

## Corrections to the previous README

This revision fixes statements that did not match the paper or the code:
the clone URL and verification-script path (`script/verify_installation.sh`),
the dataset vocabulary/sample counts, the best-checkpoint path (now
`<work_dir>/_best_model.pt`), and the standalone PHOENIX-2014 performance table
(now replaced by the six-method table above). The previous standalone table's
CorrNet 20.2 / 20.6 entry is not tied to a retained run record and has been
removed; the paper reports 19.5 / 19.4. Dataset paths in `dataset.yaml` are
site-specific and must be edited for a local installation.
