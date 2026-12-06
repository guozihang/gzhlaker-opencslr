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

默认配置：

```bash
cd core
python main.py --config configs/exp.yaml --exp hst_phoenix2014 --phase train
python main.py --config configs/exp.yaml --exp hst_phoenix2014 --phase test \
    --load-weights <checkpoint>
```

`network.yaml` 的 `hst_resource_dir` 默认 `./resources/hst/phoenix2014`
（相对 `core/`）。也可用 `--model-args` 覆盖资源目录。

### 3.1 关键配置

| 配置 | 含义 |
|---|---|
| `hst_alpha` | 层次更新系数；资源 manifest 内也记录，二者必须一致 |
| `hst_max_text_len` / `hst_text_dim` | 文本特征形状，默认 77 / 768 |
| `hst_cae_mode` | `l1`（上游公开实现行为，默认）/ `paper` 或 `l1_l2`（逐层对比） |
| `hst_mask_padded_l2` | 对补零二级节点做掩码（默认 true；更符合论文语义） |
| `hst_decode_updated_logits` | 推理是否用更新后的 logits（默认 true，论文语义） |
| `hst_ctc_on_updated` | SeqCTC 是否用更新后的 logits（默认 false，上游行为） |
| `hst_l2_projection_chunk` | 二级文本投影分块大小，控制显存 |

`loss_weights` 中 `CAE` 对应跨模态对比损失（默认 0.0005，与上游配置一致）。

## 4. 与论文/上游实现的差异（完整列表见 `upstream_analysis.md`）

- 上游评估使用原始 logits，层次更新只在训练时计算且不进入损失/解码；
  本实现默认按论文用更新后的 logits 解码，并保留开关对照。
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

## 6. 限制与待办

- **描述来源未定**：正式 PHOENIX-2014 训练需要许可明确的描述或 LLM API；
  fallback 不具语义质量。
- **训练显存**：CorrNet 相关性模块在 batch 2 + 长序列下会 OOM（24GB）；
  需用 batch 1，或先实现长度上限/梯度检查点后再按论文 batch 2 训练。
- **官方资源/权重**：上游 Google Drive 不可达且无许可，E0/E1（官方 checkpoint
  对照）按计划标记为阻塞。
- **PHOENIX-2014T / CSL-Daily**：资源与实验尚未构建（P1）。
- **正式训练与 WER 表**：待用户确认描述来源与算力后执行。
