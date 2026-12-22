# HST-CSLR 集成（OpenCSLR 扩展）

本目录记录在 OpenCSLR 中集成 ICME 2025 **Hierarchical Sub-action Tree (HST-CSLR)**
的实现、来源核查与复现状态。

- **实现方式**：独立实现（上游仓库无许可，未复制任何上游代码/资源/权重）。
- **基线**：OpenCSLR CorrNet（ResNet18 + 时序卷积 + BiLSTM + CTC/蒸馏）。
- **当前状态**：代码、配置、资源构建器与测试完成；用 fallback 描述跑通了
  1-epoch 训练/评估/保存/加载冒烟。**尚未产出论文级 WER**（见“限制”）。

## 1. 代码位置

| 文件 | 作用 |
|---|---|
| `core/models/hst.py` | HST 模型：资源 bank、树搜索、层次更新、CAE 损失、解码选择 |
| `core/utils/hst_resources.py` | 资源形状/词表 hash 校验与加载 |
| `script/build_hst_resources.py` | 独立资源构建器（TF-IDF + KMeans + 离线 BERT） |
| `core/configs/network.yaml` | `hst` 网络节 |
| `core/configs/exp.yaml` | `hst_phoenix2014` 实验节 |
| `core/tests/test_hst.py` | 资源/更新/CAE/padding/保存恢复/推理无标签依赖测试 |
| `docs/hst/source_manifest.md` | 版本、环境、许可与资源清单 |
| `docs/hst/upstream_analysis.md` | 论文/上游实现差异与设计 |

## 2. 构建资源

训练/推理只读资源文件，不联网。资源目录需包含 `l1.pt`、`l2.pt`、
`up_matrix.pt`、`ls_matrix.pt`、`ls_l2_matrix.pt`、`manifest.json`。

### 2.1 用自有描述（正式实验）

描述文件支持 JSONL（推荐）或 CSV：

```jsonl
{"gloss": "A", "sentences": ["Point to the side with your index finger.", "..."]}
{"gloss": "AACHEN", "sentences": ["..."]}
```

```csv
sentence,word_index
"Point to the side with your index finger.",0
```

`word_index` 为 0-based gloss 序号（blank 不在描述中；矩阵构建时自动 +1）。
所有 gloss 都必须有描述，否则构建失败（`--allow-missing` 仅用于冒烟）。

```bash
python script/build_hst_resources.py \
  --dataset phoenix2014 \
  --descriptions path/to/descriptions.jsonl \
  --output-dir core/resources/hst/phoenix2014
```

文本编码器默认使用本地缓存的 `bert-base-uncased`（离线，77 token，768 维），
与论文一致；上游实现实际用 CLIP（本机权重缺失，不使用）。

### 2.2 fallback（仅冒烟/单测）

```bash
python script/build_hst_resources.py --dataset phoenix2014 --fallback \
  --max-l2-clusters 8 \
  --output-dir work_dir/hst_resources/phoenix2014_fallback
```

manifest 会标记 `description_source=fallback-template`，模型加载时会发出警告；
**不得用于论文指标**。

## 3. 训练 / 测试

三个数据集都已配置：

| 实验名 | 数据集 | 资源目录（相对 `core/`） |
|---|---|---|
| `hst_phoenix2014` | PHOENIX-2014 | `./resources/hst/phoenix2014` |
| `hst_phoenix2014t` | PHOENIX-2014T | `./resources/hst/phoenix2014-T` |
| `hst_csldaily` | CSL-Daily | `./resources/hst/CSL-Daily` |

```bash
cd core
python main.py --config configs/exp.yaml --exp hst_phoenix2014 --phase train
python main.py --config configs/exp.yaml --exp hst_phoenix2014t --phase train
python main.py --config configs/exp.yaml --exp hst_csldaily --phase train

python main.py --config configs/exp.yaml --exp hst_phoenix2014 --phase test \
    --load-weights <checkpoint>
```

批量 2 + 长序列在 24GB 卡上需要设置：

```bash
PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
```

否则 CorrNet 相关性模块可能因显存碎片 OOM。

资源目录都相对 `core/`；也可用 `--model-args` 覆盖。

### 3.1 关键配置

| 配置 | 含义 |
|---|---|
| `hst_alpha` | 层次更新系数；资源 manifest 内也记录，二者必须一致 |
| `hst_max_text_len` / `hst_text_dim` | 文本特征形状，默认 77 / 768 |
| `hst_cae_mode` | `l1`（上游公开实现行为，默认）/ `paper` 或 `l1_l2`（逐层对比） |
| `hst_mask_padded_l2` | 对补零二级节点做掩码（默认 true；更符合论文语义） |
| `hst_decode_updated_logits` | 推理是否用更新后的 logits（默认 false，上游评估语义；见下方实测） |
| `hst_ctc_on_updated` | SeqCTC 是否用更新后的 logits（默认 false，上游训练语义） |
| `hst_update_mode` | `mul`（论文/上游 logits×W，默认）/ `add`（logits+scale×logW，诊断用） |
| `hst_update_scale` | 推理端层次更新强度：1.0=α/α² 全量，0=原始 logits；仅在 decode updated 时生效 |
| `hst_l2_projection_chunk` | 二级文本投影分块大小，控制显存 |

`loss_weights` 中 `CAE` 对应跨模态对比损失（默认 0.0005，与上游配置一致）。

## 4. 与论文/上游实现的差异（完整列表见 `upstream_analysis.md`）

- 上游评估使用原始 logits，层次更新只在训练时计算且不进入损失/解码。
  本实现默认同样使用原始 logits：PHOENIX-2014 epoch21 同一 checkpoint 的
  dev 实测为原始 logits **22.27%**、树更新后 logits **32.45%**。原因是 CTC
  只在原始 logits 上训练，直接乘树系数会破坏分类器校准。若要按论文用
  更新后的 logits，需同时设置 `hst_ctc_on_updated: true` 和
  `hst_decode_updated_logits: true`（该组合尚未在本机验证）。
- 推理端更新强度 `hst_update_scale` 在 epoch40 best checkpoint 上扫描
  （dev）：0 → **19.39%**，0.05 → 19.55%，0.1 → 19.66%，0.2 → 20.13%，
  1.0 → 27.31%。没有任何正收益，因此最终配置不做树更新推理；该结果也说明
  当前资源的树搜索/文本对齐信号不足以直接作为 logits 先验。
- 上游用 CLIP；本实现用论文指定的 BERT（本地离线缓存）。
- 上游 CAE 实际只在一级节点做对比；本实现默认 `l1`，可选逐层。
- 上游 CAE 额外加 LiftPool 正则；本实现不加（OpenCSLR CorrNet 用 MaxPool）。
- 空间/时序网络复用 OpenCSLR CorrNet，与上游 CorrNet 结构不同；因此
  **不支持上游 checkpoint 转换**，也不做官方权重一致性声明。

## 5. 验证

```bash
cd core
python tests/test_hst.py
# 既有回归
python tests/test_checkpoint_compat.py
python tests/test_decoder.py
python tests/test_minimal_cpu.py
python tests/test_stats_integration.py
python tests/test_upstream_structure_alignment.py
python tests/test_runtime_control.py
python tests/test_training_control_integration.py
```

冒烟结果（fallback 描述、随机初始化、1 epoch、limit_len=32）：
loss 有限、CAE 有限、checkpoint 保存/加载成功、推理不依赖标签；
dev/test WER 为随机模型水平（100%），不作指标。

## 6. 当前训练任务（先在 PHOENIX-2014 上调通）

| 数据集 | 状态 | GPU | PID（主进程） | 日志 |
|---|---|---|---|---|
| PHOENIX-2014（论文配方 + 修正文本特征） | 已完成 80 epoch，best epoch72 | — | — | `/sda/data/guozihang/work_dir/hst_paper_masked_phoenix2014/train_resume.log` |
| PHOENIX-2014（论文语义 + lr1e-4） | 已暂停（epoch0 对照，checkpoint 保留） | — | — | `/sda/data/guozihang/work_dir/hst_paper_lr1e4_phoenix2014/train.log` |
| PHOENIX-2014（旧论文配方） | 已停止（epoch67），best epoch60 | — | — | `/sda/data/guozihang/work_dir/hst_paper_phoenix2014/train.log` |
| PHOENIX-2014（强初始化微调） | 已完成（20 epoch），best epoch18 | — | — | `/sda/data/guozihang/work_dir/hst_ft_phoenix2014/train.log` |
| PHOENIX-2014（原始 logits 基线） | 已停止（epoch55），best epoch40 | — | — | `/sda/data/guozihang/work_dir/hst_phoenix2014/train_resume.log` |
| PHOENIX-2014T（基线原始 logits） | 已完成 80 epoch，best epoch79 | — | — | `/sda/data/guozihang/work_dir/hst_base_phoenix2014t/train.log` |
| CSL-Daily（基线原始 logits） | 已完成 80 epoch，best epoch74 | — | — | `/sda/data/guozihang/work_dir/hst_base_csldaily/train.log` |

**最终结果（best dev checkpoint）**

| 数据集 | 配置 | dev WER | test WER | 最优 epoch |
|---|---|---:|---:|---:|
| PHOENIX-2014 | 原始 logits 基线 | **19.39** | **19.94** | 40 |
| PHOENIX-2014T | 原始 logits 基线 | **18.89** | **20.38** | 79 |
| CSL-Daily | 原始 logits 基线 | **26.81** | **26.19** | 74 |
| PHOENIX-2014 | 论文 masked 配方 | 20.87 | 21.34 | 72 |

样本覆盖：PH 540/629、PHT 519/642、CD 1077/1176（dev/test），0 skip / 0 fail。

- **调整后的策略**：PHOENIX-2014 论文配方已完整跑完 80 epoch（复现对照）；
  论文语义在 PH 上 best 为 dev 20.87 / test 21.34（epoch72），仍低于原始
  logits 基线的 19.39/19.94，因此后续 PHOENIX-2014T / CSL-Daily 使用
  已验证的原始 logits 配置。基线队列 PID 2052021。
- **PHOENIX-2014T 完成**：best dev **18.89%**（epoch79）/ test **20.38%**；
  总耗时 56h47m；无 NaN/OOM。
- **CSL-Daily 完成**：best dev **26.81%**（epoch74）/ test **26.19%**；
  总耗时 149h55m；仅 1 次单 batch NaN 跳过。基线队列于 2026-12-20
  14:32:59 全部结束。
- **当前最好结果（原始 logits 基线）**：dev **19.39%**（epoch40）/
  test **19.94%**。
- **CLIP 备选**：本机 CLIP ViT-L/14-336 的 `pytorch_model.bin` 是损坏/未完成
  的 zip，无法加载；其它用户目录下的 CLIP 权重未获授权/不可验证，不使用。
- **文本特征修正**：原资源把 BERT padding 位置也平均进节点文本，削弱树
  搜索；已改为按 attention_mask 逐位置平均，重建
  `core/resources/hst/phoenix2014_masked`（形状/词表 hash 校验通过）。
- **论文语义训练轨迹**：修正 padding 后 epoch1 dev 从旧特征 84.71% 降到
  74.66%；继续到 epoch5/10/11/12 后已开始反超基线（46.23/38.05/37.09/
  37.22 vs 基线 44.55/41.41/39.62/37.53）。中途曾按“首 epoch 偏高”暂停，
  复查轨迹后已从 epoch11 best 续训，不再仅凭首个 epoch 停止。
- **当前结论**：旧论文变体 best 仍低于原始 logits 基线
  （21.30 / 21.59 vs **19.39**）；masked 版本的早期轨迹更好，需继续到
  epoch40/60/80 判断。若最终仍低于 19.39，再考虑 CLIP 文本特征或三级
  leaf/α³。
- **历史对照**：旧论文配方（未修 padding）best dev 21.30 / test 21.62；
  强初始化微调 best dev 21.59 / test 21.56；均未超过原始 logits 基线。
- **树先验消融（baseline checkpoint，仅 dev）**：乘性 scale
  0/0.05/0.1/0.2/1.0 = 19.39/19.55/19.66/20.13/27.31%；加性 log-prior
  scale 1.0/2.0 = 19.57/20.05%。当前树先验没有正收益。
- **为什么顺序执行**：共享机械盘 `/dev/sdb` 上三个 memmap 训练并行时，
  顺序读基准只有 9.1 MB/s，磁盘 io_ticks 接近 100%，GPU 利用率约 0%。
  单训练时磁盘读约 78 MB/s、GPU 利用率约 90%，稳态约 41 min/epoch。
- GPU0 已被其他用户 VLLM 占用，训练使用 GPU3；PHT / CSL-Daily 将沿用
  最终选定的配置。
- 资源是用上游描述 CSV 在本机离线构建的（见 §7 限制），未提交。

## 7. 限制与待办

- **描述来源**：实验用资源来自上游 description CSV（本机使用，未提交）。
  正式发表前需确认许可或替换为自有描述；fallback 不具语义质量。
- **CSL-Daily 1 个 gloss 无描述**（上游覆盖 1999/2000），其树隶属度为 0。
- **训练显存**：CorrNet 相关性模块在 batch 2 + 长序列下会 OOM（24GB）；
  需用 batch 1，或先实现长度上限/梯度检查点后再按论文 batch 2 训练。
- **官方资源/权重**：上游 Google Drive 不可达且无许可，E0/E1（官方 checkpoint
  对照）按计划标记为阻塞。
- **PHOENIX-2014T / CSL-Daily**：资源与实验尚未构建（P1）。
- **正式训练与 WER 表**：待用户确认描述来源与算力后执行。
