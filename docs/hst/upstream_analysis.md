# HST-CSLR 上游分析与集成方案（Phase 1）

> **Historical design record (2026-12-05).** This is the Phase 1 analysis and
> implementation plan, not a report of final runs. See [README.md](README.md)
> for the final configurations, results, and limitations.

**分析对象**：HST-SLR @ `c753d25f100df7835c75f5dbee871b6b819fa48e` + 论文 arXiv:2506.20947v1
**目标仓库**：OpenCSLR @ `5535e2d`（分支 `feat/hst-cslr`）
**日期**：2026-12-05
**约束**：上游无许可，以下仅为行为分析，不复制上游代码；实现须独立完成。

---

## 1. 论文方法（数据流）

```
视频帧 ──空间网络(CorrNet ResNet18)──> 帧级特征
      ──时序卷积 + BiLSTM──────────────> 视觉特征 V ∈ R^{T×1024}
      ──分类器──────────────────────────> 原始 logits l_origin ∈ R^{T×N}

离线（每个数据集一次）：
gloss 列表 ──LLM(每个 gloss 4~5 条子动作描述)──> 子动作描述
描述 ──TF-IDF + 两层 KMeans──> 三层 HST：根 → 100 个一级节点 → 二级节点 → 叶子
描述 ──文本编码器──> 节点文本特征 t
gloss 索引 + 树标签 ──> 更新矩阵 W、对比/查询矩阵

在线：
V ──与各层节点文本特征余弦相似度──> 最优路径 p（逐层取 max）
p 上的节点激活 → 对应 gloss 的 logits 乘以 α 的幂次 ──> l_updated
l_updated ──CTC 解码──> 转写结果
训练：L = L_base(SeqCTC + ConvCTC + Dist) + L_c(跨模态对比)
```

论文设置（Table I/II、§IV-A）：
- 基线 CorrNet，ResNet-18，BERT 文本编码器；
- 80 epoch，Adam，lr 1e-3，weight decay 1e-3，batch 2，第 40/60 epoch lr ÷5；
- 层次更新系数 α=1.5（论文 §IV-C 消融选 1.5）；
- 结果：PHOENIX-2014 17.9/18.2，PHOENIX-2014T 17.4/19.1，CSL-Daily 27.5/27.4（dev/test，WER%）。

## 2. 上游实现地图（只读分析）

| 文件 | 作用 | 关键观察 |
|---|---|---|
| `tree_network.py` | 模型：CorrNet 基线 + HST 搜索/更新/CAE | 资源在 `__init__` 用 `torch.load().cuda()` 直接读入；`vf/tf` 投影；`up_outputs` 只在 `training` 时计算 |
| `seq_scripts.py` | 训练/评估循环 | 训练 loss 由 `criterion_calculation` 汇总；评估只解码 `outputs`（原始 logits） |
| `main.py` | 入口/权重加载/保存 | `strict=False` 加载；`model_state_dict` 保存 |
| `prototype_set.py` | 生成 `l1_*.pt` / `l2_*.pt` | 实际用 **CLIP**（非 BERT）；描述按节点取均值，77×768 展平 |
| `cluster.py` | 生成 `description_*.csv` | TF-IDF + KMeans：一级 100 类；二级类数 = 节点句数 // 10 + 1 |
| `update_matrix.py` | 生成 `up_matrix_*.pt` | `[l1, l2_max, num_classes]`；l1 内词为 α，l2 内词为 α²，其余 1 |
| `search_matrix.py` | 生成 `ls_matrix_*.pt` | `[num_classes, l1]`，按每个 gloss 所属一级节点数归一化 |
| `hst_build/generation/*` | GPT-4o 描述生成 | prompt 为英文；每个 gloss 生成 4~5 条动作短语 |
| `modules/resnet.py` | CorrNet 空间网络 | 3D ResNet + `corr2/3/4` + `temporal_weight2/3/4`，与 OpenCSLR CorrNet 不同 |
| `modules/tconv.py` | 时序卷积 | LiftPool 版 TemporalConv，额外返回 `sum_up = LiftPool u + p` |
| `modules/criterions.py` | SeqKD | 与 OpenCSLR 的 SeqKD 语义一致（KLDiv, T=8） |
| `utils/decode.py` | 解码 | C++ ctcdecode + groupby，与 OpenCSLR 修复后的语义一致 |

## 3. 模块与张量契约

### 3.1 离线资源（上游格式）

| 资源 | 形状 / dtype | 说明 |
|---|---|---|
| `l1_{target}.pt` | `[100, 77*768]` float16 | 一级节点文本特征（CLIP 77 token 展平；同节点多条描述先取均值） |
| `l2_{target}.pt` | `[100, l2_max, 77*768]` float16 | 二级节点文本特征，不足 `l2_max` 补零 |
| `up_matrix_{target}.pt` | `[100, l2_max, N]` float32 | 更新系数矩阵；N = 词表 + blank |
| `ls_matrix_{target}.pt` | `[N, 100]` float32 | gloss → 一级节点归一化隶属度，用于 CAE 正样本掩码 |
| 描述 CSV | 行：`sentence, word_index, sentence_index, l1_label, l2_label` | `word_index` 为 0-based gloss 索引；blank 偏移在矩阵构建时 +1 |

本机复算的 PHOENIX-2014 资源规模（基于上游 CSV，仅统计，不复制数据）：
- 5376 条描述，100 个一级节点，`l2_max=22`，覆盖全部 1295 个 gloss（每词 1~9 条）；
- `l2` 张量约 100×22×59136×2 B ≈ 260 MB；
- 其他数据集：PHOENIX-2014T 4939 条 / l2_max 24 / 1115 词；CSL-Daily 7604 条 / l2_max 40 / 1999 词（`l2` 约 470 MB）。

### 3.2 在线模块（上游 `tree_network.py`）

| 模块 | 输入 → 输出 | 说明 |
|---|---|---|
| `vf` | `[T,B,1024]` → `[T*B,768]` | 视觉特征投影 |
| `tf` | `[...,77*768]` → `[...,768]` | 节点文本特征投影 |
| `HDT_search` | 视觉特征 → `up_row [T*B,N]`、`l1_similarity [T*B,100]` | 归一化点积；逐层取 argmax |
| `Hierarchical_updating` | `(l1_idx, l2_idx)` → `[T*B,N]` | 取 `up[l1_idx, l2_idx, :]` |
| `CAE` | 原始 logits、相似度、`sum_up` → 标量 | 伪标签 `argmax(l_origin)`；`ls` 归一化后作为一级节点正样本；`log_softmax` 取负和，再加 LiftPool 正则 |
| 分类头 | 1024 → N，NormLinear，可共享 | 与 CorrNet/SMKD 一致 |

### 3.3 训练/推理实际行为（重要发现）

1. **推理不使用更新后的 logits**：上游 `forward` 中 `up_outputs` 仅在 `self.training` 时计算；评估时 `pred = decoder.decode(outputs)`（原始 logits）。论文 §III-E/Table IV 则明确要求用 `l_updated` 解码。
2. **训练损失也不使用 `up_outputs`**：`criterion_calculation` 只使用 `sequence_logits`、`conv_logits`、`feat_len` 与 `loss_CAE`；层次更新结果被计算后丢弃。
3. **CAE 实际只在一级节点上做对比**：`ls_matrix` 形状为 `[N, l1]`，`CAE` 只对一级相似度做 masked log-softmax；论文描述的是逐层对比。
4. **`sum_up` 来自 LiftPool**：`loss_CAE = 对比项 + (LiftPool u + LiftPool p)`，不是树结构量。
5. **更新系数**：代码为 l1 节点内 α、l2 节点内 α²；论文描述叶子节点经三次更新为 α³（实现只用了两级）。
6. **文本编码器**：上游实际用 CLIP ViT-L/14（77×768），论文写 BERT。

结论：上游公开代码与论文在推理/损失语义上存在实质差异。直接复制既不可行（许可）也不足以复现论文。集成时需要**显式配置**选择语义，并如实记录。

## 4. 上游 CorrNet vs OpenCSLR CorrNet

| 项 | 上游 `tree_network.SLRModel` | OpenCSLR `core/models/corrnet.py` | 影响 |
|---|---|---|---|
| 空间网络 | `modules.resnet`：3D ResNet，`corr2/3/4` + `temporal_weight2/3/4`，`alpha[3]`，AvgPool2d | `corrnet_resnet18`：3D ResNet，`corr1/2/3`，无 temporal_weight，AdaptiveAvgPool3d | 参数集合不同，上游 checkpoint 无法直接装入 |
| BN 处理 | 直接 `conv2d(x.permute(...))`，无 masked BN | 同样直接前向（当前实现无 masked_bn） | 一致 |
| 时序卷积 | LiftPool 版 `TemporalConv`（返回 `sum_up`） | `CorrNet_TemporalConv`：MaxPool 版 | 结构/参数不同 |
| 分类头 | NormLinear，conv1d.fc 共享 | 同 | 一致 |
| 损失 | SeqCTC + ConvCTC + Dist + CAE | SeqCTC + ConvCTC + Dist（无 CAE） | HST 增加 CAE |
| 输入/解码 | JPEG video，C++ ctcdecode + groupby | memmap + 纯 Python ctcdecode + groupby | 解码语义已验证一致 |
| 评价 | dev/test + conv 支路，WER 取 sequence 支路 | dev/test，WER 取 sequence 支路 | 一致 |

## 5. 独立实现设计（Phase 2–4 方案）

### 5.1 模型与数据流

新建 `core/models/hst.py`，`@register_model("hst")`，builder 签名与现有模型一致：`build_hst(args, gloss_dict, loss_weights)`。

组装（尽量复用现有积木）：

```
spatial_module_container   = [corrnet_resnet18(args)]              # 复用 CorrNet 空间网络
temporal_module_container  = [CorrNeT_TemporalConv1D(args),        # 复用 CorrNet 时序卷积
                              BiLSTM(args),
                              Classifier(args),
                              HSTAlignment(args, ...)]             # HST 专属：搜索/更新/CAE
loss_module_container      = [HSTLoss(loss_weights, caE_weight)]   # CTC + 蒸馏 + CAE
decoder                    = Decoder(args, gloss_dict)             # 复用
```

`HSTAlignment` 需要同时拿到 BiLSTM 输出 `PREDICTIONS`、原始 `SEQUENCE_LOGITS`（分类器输出）以及有效长度 `FEAT_LEN`。容器按顺序执行，因此 `HSTAlignment` 放在 `Classifier` 之后，把以下内容写回 data：

- `Keys.HST_UPDATED_LOGITS`：`[T,B,N]`（`l_origin ⊙ W`；按配置决定是否曝光给解码器）
- `Keys.HST_CAE_LOSS`：标量（对比项 + 可选 LiftPool 正则）
- `Keys.HST_PATH_INDEX`：`[T*B]` 或 `[B,T]`，便于测试/调试（可选）

`HSTLoss` 在 CTC/蒸馏之外加入 `CAE` 权重项。解码器按配置选择 `HST_UPDATED_LOGITS` 或原始 `SEQUENCE_LOGITS`：
- `hst_decode_updated_logits: true`（默认，遵循论文推理）；
- `false`（复现上游公开代码行为，用于对照）。

### 5.2 资源加载

- 新建 `HSTResourceBank`（`nn.Module`），从 `args["hst_resource_dir"]` 读取 `l1/l2/up/ls` 与 `manifest.json`；
- 用 `register_buffer(..., persistent=False)` 注册：随 `.to(device)` / AMP dtype 迁移，但不写入 checkpoint，避免权重体积膨胀；
- 启动时校验：
  - `ls.shape == [num_classes, l1]`、`up.shape == [l1, l2_max, num_classes]`，`num_classes == len(gloss_dict)+1`；
  - 资源 manifest 中的词表 hash 与当前 `gloss_dict` 一致；
  - 缺失/形状不符/词表 hash 不符直接报错，禁止静默降级。

### 5.3 资源构建器（独立实现）

`script/build_hst_resources.py`：
- 输入描述文件（我们的 JSONL/CSV schema；可选 LLM 生成器生成）：
  - 字段：`gloss`、`word_index`、`sentences[]`（4~5 条动作短语）；
  - 校验：`word_index ∈ [0, len(gloss)-1]`，无重复索引、无空描述、覆盖全部词表；
- 聚类：TF-IDF + KMeans（`n_clusters=100` 一级；二级 `max(1, 句数//10)`），固定 `random_state=42`（与上游一致性）；
- 文本编码：本地 BERT（`bert-base-uncased`，离线缓存；77 token，last_hidden_state 均值合并多句，展平为 77×768）；**不依赖网络**；
- 输出：`l1.pt`、`l2.pt`、`up_matrix.pt`、`ls_matrix.pt`、`manifest.json`（形状、dtype、词表 hash、α、聚类参数、来源说明）；
- 描述来源策略（三选一，由用户确认）：
  1. 用户提供有许可的描述文件；
  2. 用户提供 LLM API key，脚本独立生成（不内置密钥，不联网于训练时）；
  3. 无外部来源时，仅做 smoke test 的确定性模板 fallback（明确标注不可用于论文指标）。

### 5.4 配置与 schema

- `core/configs/network.yaml` 新增 `hst` 网络节：`model: hst`、`decode_mode: beam`、`model_args`（`num_classes`、`c2d_type`、`conv_type`、`kernel_size`、`use_bn`、`share_classifier`、`weight_norm`、`hst_resource_dir`、`hst_alpha`、`hst_max_text_len`、`hst_decode_updated_logits`、`hst_cae_mode`），`loss_weights`（SeqCTC/ConvCTC/Dist/CAE）。
- `core/configs/exp.yaml` 新增 `hst_phoenix2014`：80 epoch、batch 2、Adam、lr 1e-4、wd 1e-4、step [40,60]、`device: 0`、seed 0、memmap。
- 扩展 `core/manager/config_manager.py` 的 `KNOWN_NESTED_KEYS["model_args"]` 与类型规则，保持未知键校验。

### 5.5 Checkpoint 转换

- 上游 HST checkpoint（若未来获得许可）的键为 `conv2d.* / conv1d.* / temporal_model.* / classifier.* / vf.* / tf.*`，且空间/时序结构与 OpenCSLR CorrNet 不同（§4）。
- 因此**不实现上游 checkpoint 转换**，不做“官方权重一致性”声明；E0/E1 标记为许可/资源阻塞。
- OpenCSLR HST 采用独立训练（E3）；如用户后续取得上游许可，可另开任务实现上游结构兼容层并做逐张量对齐。

## 6. 最小改动清单与验收

| 文件 | 改动 |
|---|---|
| `core/models/hst.py` | 新增 HST 模型、资源 bank、搜索/更新/CAE |
| `core/models/__init__.py` | 导入 `hst` 触发注册 |
| `core/configs/network.yaml` / `exp.yaml` | 新增 `hst` / `hst_phoenix2014` |
| `core/manager/config_manager.py` | 扩展 `model_args` schema |
| `script/build_hst_resources.py` | 独立资源构建器（BERT + TF-IDF/KMeans） |
| `core/tests/test_hst.py` | 资源映射、搜索/更新、CAE、padding、保存/加载、推理无标签依赖、既有模型回归 |
| `docs/hst/` | 来源清单、上游分析、执行日志、复现说明 |

验收（Phase 4 建议阈值，测试前固化，不得事后放宽）：
- 资源：词表全覆盖、错误配置显式失败；CPU/GPU 结果一致；
- forward/backward：形状正确、loss 有限、`vf/tf` 与主干参数有梯度；
- padding：`FEAT_LEN` 之外的帧不参与 CAE；
- 推理：不读取 `LABEL`，同一权重同输入结果稳定；
- save/load：非持久资源 buffer 不进入 state_dict，恢复后固定输入结果一致；
- 回归：现有 5 模型构建与既有测试通过。

## 7. 实验路线与成本（预排）

| 阶段 | 内容 | 前置条件 |
|---|---|---|
| smoke | 10–100 step，显存/吞吐/梯度/保存恢复 | 资源可用（描述来源确定） |
| E2 | 同协议 CorrNet 基线（已有 19.51/19.39 可作起点；如需完全同条件可重训） | 训练配置冻结 |
| E3 | HST 完整训练 80 epoch（PHOENIX-2014） | GPU 预算批准 |
| E4 | 关闭更新/对比的消融 | E3 完成 |
| E5 | PHOENIX-2014T / CSL-Daily | P1，按 E3 结果决定 |
| E6 | 多种子重复 | P1 |

初步估计：PHOENIX-2014 单卡 80 epoch 约 15–20 GPU·hours（与 TLP/CorrNet 同量级，需 smoke 实测确认）；实现与测试约 2–3 人日。

## 8. 阻塞项与需要确认的决策

1. **描述数据来源**（阻塞资源构建与正式训练）：
   - 方案 A：用户提供许可明确的描述文件；
   - 方案 B：用户提供 LLM API key（如 DeepSeek/OpenAI），脚本独立生成；
   - 方案 C：授权仅在本机使用上游 `description_*.csv`（不提交、不再分发），并在报告中注明许可风险；
   - 方案 D：确定性 fallback，仅用于 smoke/单元测试，不作为论文结果。
2. **正式训练算力**：E3 的 15–20 GPU·hours 需确认；未确认前只做 smoke。
3. **上游许可**：若用户能确认上游许可或取得作者授权，可另开分支实现上游结构兼容与 checkpoint 转换；否则维持独立实现、不做官方一致性声明。
