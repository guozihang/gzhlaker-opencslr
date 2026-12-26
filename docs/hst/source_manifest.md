# HST-CSLR 集成：来源与许可清单（Phase 0）

> **Historical record (2026-12-05, Phase 0).** Resource inventories and
> environment observations below are dated. They are not the current run
> status; the final runs and their results are in
> [README.md](README.md), whose section 3.1 lists the final Raw/Masked
> recipes. The paper supplement is authoritative for reported numbers and
> coverage.

**核查日期**：2026-12-05
**任务**：KR1.1 集成 Hierarchical Sub-action Tree (HST-CSLR)
**执行分支**：`feat/hst-cslr`
**基线 commit**：`5535e2dc1c1cc0e3d34e053f5a505941140585c2`（main，PR #5 合并后）

---

## 1. 版本固定

| 项目 | 版本 / 地址 | 证据 |
|---|---|---|
| OpenCSLR 仓库 | https://github.com/guozihang/gzhlaker-opencslr | — |
| OpenCSLR 基线 | `5535e2d`（2026-12-05 拉取） | `git rev-parse HEAD` |
| 上游 HST-SLR | https://github.com/idejie/HST-SLR | — |
| 上游 commit | `c753d25f100df7835c75f5dbee871b6b819fa48e`（2025-06-26，master 浅克隆） | `git log -1`，本地副本 `/sda/data/guozihang/upstream/HST-SLR` |
| 论文 | arXiv:2506.20947v1（ICME 2025） | https://arxiv.org/abs/2506.20947 |
| 论文 PDF | 800,584 bytes，SHA256 `80857fa2762ff7a28d675dd13123c221a2ab90df20cfee1c69dc58d8edde9590` | `/sda/data/guozihang/upstream/HST-SLR/paper_2506.20947.pdf` |

## 2. 运行环境

| 项目 | 本机（OpenCSLR） | 上游 README 要求 | 备注 |
|---|---|---|---|
| Python | 3.8.0 | 3.7 | 不同；上游脚本按 3.7 编写，未保证 3.8 兼容 |
| PyTorch | 1.12.1+cu116 | 1.13.1+cu117 | 上游注明 ctcdecode 需 ≥1.13；本机 1.12.1 下 `import ctcdecode` 可用，但运行上游代码未验证 |
| torchvision | 0.13.1 | 0.14.1 | 不同 |
| CUDA runtime | 11.6 | 11.7 | 不同 |
| 驱动 | 595.71.05 | — | 6 × RTX 3090 24 GB，均可使用 |
| ctcdecode | 已安装 C++ 扩展（site-packages/ctcdecode） | ctcdecode 0.4 | 上游训练/解码依赖 |
| transformers | 4.18.0 | 未列（上游实际用 CLIP） | 见 §4 文本编码器 |
| scikit-learn | 1.5.1 | 1.0.2 | 用于 TF-IDF + KMeans 聚类 |
| safetensors | 已安装 | — | 用于离线加载 BERT 权重 |
| 磁盘 | `/sda/data` 剩余 1.2 TB | — | 数据集与实验产物充足 |
| LLM API | 未配置 `DEEPSEEK_API_KEY` / `OPENAI_API_KEY` | 上游用 GPT-4o 生成描述 | 见 §5 阻塞 |

## 3. 数据集与词表（本机）

| 数据集 | 词表 | 词表 md5（与上游一致性） | train/dev/test 有效样本 | 数据位置 |
|---|---|---:|---:|---|
| PHOENIX-2014 | 1295 | `366466a798aa7336000684ff97b189e2`（与上游相同） | 5671 / 540 / 629 | memmap: `/sda/data/guozihang/sign_dataset/ph_bigarray`（177 GB） |
| PHOENIX-2014T | 1115 | `36d279b3fc391decccacddc2943178f7`（与上游相同） | 7096 / 519 / 642 | memmap: `/sda/data/guozihang/sign_dataset/pht_bigarray`（174 GB） |
| CSL-Daily | 2000 | `e652c38d581f83c89c90f94973042040`（与上游相同） | 18401 / 1077 / 1176 | memmap: `/sda/data/guozihang/sign_dataset/csldaily_bigarray`（452 GB） |

说明：
- `preprocess/<dataset>/{mode}_info.npy` 的第 0 项是特征目录字符串，不计入样本；上表为通过 `VideoDataset.is_sample_item` 过滤后的有效样本数。
- PHOENIX-2014 的 `dev_info.npy` / `test_info.npy` 与上游仓库的文件 md5 完全一致，评价样本集合可直接对齐。
- 词表与上游三个数据集的 `gloss_dict.npy` md5 完全一致；集成时仍会做显式逐项映射校验，不以大小相同代替顺序校验。

## 4. 许可核查

### 4.1 上游 HST-SLR（结论：许可不明，禁止搬运）

- 仓库根目录**没有** `LICENSE` / `COPYING` 文件，README 未声明任何许可。
- 仅 `modules/sync_batchnorm/*` 文件头标注 MIT（来自第三方 vendored 代码），不能代表整个仓库。
- 依据默认版权规则：无许可即保留所有权利。**不得复制、修改后发布或再分发上游代码**。
- 行动：采用**基于论文的独立实现**，不导入、不粘贴上游代码；在 `upstream_analysis.md` 中记录与上游的实现差异。

### 4.2 上游资源与权重

- 上游 README 的 `HDT_prototype` 资源包与三个数据集 checkpoint 均放在 Google Drive；本机访问 `drive.google.com` 超时/被拒绝，未下载。
- 即便可下载，上游未声明资源的许可，**不纳入仓库、不再分发**。
- 本机 `/sda/data/guozihang/pretrained_model/ckpt/*.pt` 经检查为 **SlowFast** 权重（`conv2d.s1.pathway...`），不是 HST 权重；不能作为 HST 官方 checkpoint 参照。

### 4.3 上游描述文本（`hst_build/description_*.csv`）

- 由 GPT-4o 生成、人工筛选后的子动作描述，连同 gloss 索引和树标签一起存放在上游仓库。
- 上游未声明许可；**不复制进本仓库**。
- 2026-12-06 按用户指示，**仅在本机**用这些 CSV 构建 HST 资源用于训练实验；
  资源生成在 `core/resources/`（已 gitignore），不提交、不再分发。
  正式发表前需取得上游/作者授权，或替换为自有/有许可的描述后重建资源。
- CSL-Daily 的描述覆盖 1999/2000 个 gloss（上游本身缺 1 个），构建时使用
  `--allow-missing`；缺失 gloss 的隶属度为 0，不参与树更新/对比。

### 4.4 文本编码器

- 论文写 BERT；上游实现实际使用 **CLIP ViT-L/14**（`openai/clip-vit-large-patch14`，77×768 文本特征）。
- 本机 `~/.cache/huggingface/hub/models--openai--clip-vit-large-patch14` 只有 config/tokenizer，**缺权重**；`huggingface.co` 网络被拒绝，无法下载。CLIP 路线当前阻塞。
- 本机 `~/.cache/huggingface/hub/models--bert-base-uncased` 完整（config/tokenizer/model.safetensors，440 MB），离线加载已验证（需把 `bert.` 前缀和 `gamma/beta` 键转换为 `weight/bias`）。BERT 许可为 Apache-2.0。
- 决策：独立实现使用 **bert-base-uncased**（与论文一致），离线缓存路径可复现；按 77 token、768 维输出组织树特征，保持与上游 77×768 契约形状一致。该选择会在文档中标注与上游 CLIP 实现的差异。

### 4.5 数据集

- PHOENIX-2014 / PHOENIX-2014T / CSL-Daily 均按各自官网条款在本地使用，不随仓库分发。
- 训练/评估产物仅本地保存；提交仓库的只有配置、代码、测试与文档，不包含数据、权重、描述文本或派生大张量。

## 5. 现有基线（OpenCSLR 统一协议）

CorrNet 在 PHOENIX-2014 上的现有权重，用 `5535e2d` 代码重测：

| 模型 | dev WER | test WER | 样本覆盖 | 出处 |
|---|---:|---:|---|---|
| CorrNet / PHOENIX-2014 | 19.51 | 19.39 | dev 540/540，test 629/629；0 skip / 0 fail | `work_dir/hst_baseline_corrnet_ph/experiment_result_{dev,test}.json` |

已有权重（后续可作对照/回归）：`/sda/data/guozihang/weights/{TLP,SEN,VAC,CorrNet,SlowFast}/{PH,PHT,CD}/best_model.pt`，15 份，合并后代码已验证与模型 0 key 差异。

## 6. 资源可用性汇总

| 资源 | 状态 | 用途 / 处理 |
|---|---|---|
| 上游 HST 代码 | 可读取，许可不明 | 仅分析，不复制 |
| 上游 HDT 资源包 | 不可访问、许可不明 | 不使用；独立构建 |
| 上游 HST checkpoint | 不可访问、许可不明 | E0/E1 阻塞；只做独立训练 E3 |
| 上游描述 CSV | 仓库内可得，许可不明 | 不复制；本地使用需用户授权 |
| BERT base uncased | 本地缓存完整 | 资源构建文本编码器 |
| CLIP ViT-L/14 | 本地仅 config/tokenizer | 不可用 |
| LLM API（GPT-4o 等） | 无 API key | 描述生成阻塞；需用户提供或授权替代来源 |
| 数据集与 memmap | 完整 | 可用 |
| GPU / 磁盘 | 6×3090 / 1.2 TB | 可用 |

## 7. 风险清单

| ID | 风险 | 影响 | 缓解 |
|---|---|---|---|
| R1 | 上游无许可 | 无法复制代码/资源/权重，也无法声称官方权重一致性 | 独立实现；E0/E1 标记阻塞；E3 独立训练 |
| R2 | 上游资源/权重在 Google Drive 不可达 | 缺官方参照与预生成资源 | 独立构建资源；记录阻塞 |
| R3 | 无 LLM API，且上游描述文本不可分发 | 无法直接生成高质量子动作描述 | 资源构建器支持多种描述来源；需用户提供 API 或授权本地使用上游 CSV |
| R4 | 论文与上游实现不一致（见 `upstream_analysis.md`） | 方法语义需要取舍 | 以论文为主、提供与上游行为对齐的配置开关；逐项记录 |
| R5 | OpenCSLR CorrNet 与上游 CorrNet 结构不同 | 权重/中间张量无法一一对应 | 复用 OpenCSLR CorrNet 作为基线，不做官方 checkpoint 转换 |
| R6 | 本机 torch 1.12.1 / Python 3.8 与上游 1.13.1 / 3.7 不同 | 上游代码/权重参照无法直接运行 | 不依赖上游运行；独立实现 + 本机环境验证 |
| R7 | 资源张量较大（PH: l2 约 260 MB fp16；CD 约 470 MB） | 显存/checkpoint 体积 | 使用非持久 buffer（随 `.to()` 移动但不写入 state_dict），按需加载 |
| R8 | 训练成本 | PH 完整 80 epoch 预计十余 GPU·小时 | 先短跑 smoke 与吞吐测量，再申请正式训练 |
| R9 | 评测覆盖 | 需 100% 有效样本，不能沿用允许 5% 跳过的容错结果 | 正式实验开启严格覆盖检查；记录有效样本数与 skip/fail |
| R10 | 测试集使用 | 用 test 调参会造成泄漏 | 只用 dev 选 checkpoint，test 只在最终配置运行一次 |

## 8. Phase 0 结论

- 版本、环境、数据集、词表、现有基线已固定并记录。
- 上游代码/资源/权重许可不明且资源不可访问 → **走独立实现路线**；不导入上游代码，不复制描述文本/权重/资源。
- 文本编码器改用本地可用的 BERT（论文指定），CLIP 路线不可用。
- 继续 Phase 1：完成方法/模块契约分析与最小改动方案；Phase 2 起需要用户对描述数据来源（LLM API 或本地使用上游 CSV）和训练算力作出决定。
