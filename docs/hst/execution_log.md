# HST-CSLR 集成执行日志

## 2026-12-22（三个数据集基线全部完成）

- **状态**：基线顺序队列于 2026-12-20 14:32:59 正常结束；当前无训练进程
- **最终结果（best dev checkpoint，全量样本，0 skip / 0 fail）**：

  | 数据集 | 配置 | best epoch | dev WER | test WER | 训练耗时 |
  |---|---|---:|---:|---:|---:|
  | PHOENIX-2014 | 原始 logits 基线 | 40 | **19.39** | **19.94** | 55 epoch 后停止 |
  | PHOENIX-2014T | 原始 logits 基线 | 79 | **18.89** | **20.38** | 56h47m |
  | CSL-Daily | 原始 logits 基线 | 74 | **26.81** | **26.19** | 149h55m |
  | PHOENIX-2014 | 论文 masked 配方 | 72 | 20.87 | 21.34 | 25h09m |
- **样本覆盖**：PH 540/629、PHT 519/642、CD 1077/1176（dev/test），
  全部为 0 skip / 0 fail
- **CSL-Daily 最终 log**：epoch74 dev 26.81 / test 26.19；
  epoch79 dev 27.00 / test 26.24；总耗时 149h55m；仅 1 次单 batch NaN 跳过
- **注意**：`experiment_result_{dev,test}.json` 保存的是最后一个 epoch 的结果，
  best checkpoint 的 WER 以 `_best_model.pt` 对应 epoch（上表）为准

## 2026-12-18（CSL-Daily 基线训练中）

- **CSL-Daily 基线**：PID 3121826，GPU3，epoch 50/80（训练中）
  - best dev **27.64%**（epoch49），对应 test **26.66%**
  - epoch45 26.78、epoch47 26.91、epoch48 27.08（test）
  - 每 epoch 约 110–112 分钟；按当前速度预计还需约 2.5 天
  - 无新增 NaN/OOM
- **PHOENIX-2014T 最终**：best dev 18.89 / test 20.38
- **PHOENIX-2014 基线**：dev 19.39 / test 19.94；论文 masked 20.87/21.34

## 2026-12-17（CSL-Daily 基线训练中）

- **CSL-Daily 基线**：PID 3121826，GPU3，epoch 33/80（训练中）
  - best dev **29.46%**（epoch30）/ test **28.83%**
  - epoch31：dev 29.51 / test 28.55；epoch32：dev 29.82 / test 29.35
  - 每 epoch 约 109–120 分钟；按当前速度预计还需约 3.5 天
  - 仅 1 次单 batch NaN（12-15 01:55）已跳过，之后无异常
- **PHOENIX-2014T 最终**：best dev 18.89 / test 20.38（epoch79）
- **PHOENIX-2014 基线**：dev 19.39 / test 19.94；论文 masked 最终 20.87/21.34
- **队列**：PID 2052021 正常，CSL-Daily 为队列最后一个实验

## 2026-12-15（CSL-Daily 基线训练中）

- **CSL-Daily 基线**：PID 3121826，GPU3，epoch 11/80（dev 评估中）
  - best dev **32.93%**（epoch10）/ test **32.69%**（epoch10）
  - 每 epoch 约 110–114 分钟；约 1 次单 batch NaN 已跳过
  - 按当前速度预计还需约 5–6 天
- **PHOENIX-2014T 最终**：best dev 18.89 / test 20.38（epoch79）
- **PHOENIX-2014 基线**：dev 19.39 / test 19.94；论文 masked 最终 20.87/21.34
- **队列**：PID 2052021 正常，CSL-Daily 训练中
- **证据路径**：`.../hst_base_csldaily/train.log`、
  `.../hst_base_csldaily/log_20261214_083706.log`

## 2026-12-14（PHOENIX-2014T 完成，CSL-Daily 启动）

- **PHOENIX-2014T 基线完成 80 epoch**：
  - best dev **18.89%**（epoch79）/ test **20.38%**
  - epoch79 最后一次评估刷新 best；总耗时 56h47m；无 NaN/OOM
  - checkpoint：`.../hst_base_phoenix2014t/_best_model.pt`
- **CSL-Daily 基线**：队列 PID 2052021 于 2026-12-14 08:36:51 自动启动
  `hst_base_csldaily`，主进程 PID 3121826，GPU3；当前 epoch0
- **PHOENIX-2014 对照**：原始 logits 基线 dev 19.39 / test 19.94；
  论文 masked 最终 dev 20.87 / test 21.34
- **当前状态**：GPU3 训练 CD；按 CD 数据量预计需要数天
- **证据路径**：`.../hst_base_phoenix2014t/train.log`、
  `.../hst_base_csldaily/train.log`、`.../hst_base_sequential_queue.log`

## 2026-12-13（PHOENIX-2014T 基线训练中）

- **PHOENIX-2014T 基线（原始 logits）**：PID 2333459，GPU3，
  epoch 56/80；best dev **19.02%**（epoch47），对应 test **20.59%**；
  epoch55 dev 19.98 / test 20.54；无 NaN
- **PHOENIX-2014 论文最终**：80 epoch 完成，best dev 20.87 / test 21.34
  （epoch72）；仍低于原始 logits 基线 19.39/19.94
- **CSL-Daily**：等待 PHT 结束后由队列 PID 2052021 自动启动
- **当前状态**：GPU3 训练中；按约 43 min/epoch 预计 PHT 还需约 17 小时
- **证据路径**：`.../hst_base_phoenix2014t/train.log`、
  `.../hst_base_sequential_queue.log`

## 2026-12-12（PHOENIX-2014 论文实验完成，PHT 基线训练中）

- **PHOENIX-2014 论文 masked 实验完成 80 epoch**：
  - best dev **20.87%** / test **21.34%**（epoch72）
  - 最终 epoch79：dev 21.08 / test 22.17；总耗时 25h09m
  - 未超过原始 logits 基线 19.39/19.94；共 6 次单 batch NaN，均跳过
  - checkpoint：`/sda/data/guozihang/work_dir/hst_paper_masked_phoenix2014/_best_model.pt`
- **基线队列**：PID 2052021 于 2026-12-11 23:48:59 检测到 PH 论文实验结束，
  自动启动 `hst_base_phoenix2014t`（原始 logits 配置）
  - 当前 epoch 15/80；best dev **21.69%**（epoch14）/ test 23.01%
  - 无 NaN；GPU3 利用率约 80%
- **CSL-Daily**：等待 PHT 结束后由同一队列启动
- **当前 PHOENIX-2014 最优仍是原始 logits 基线**：dev 19.39 / test 19.94
- **证据路径**：
  - PH 论文最终日志：`.../hst_paper_masked_phoenix2014/train_resume.log`
  - PHT 基线日志：`.../hst_base_phoenix2014t/train.log`
  - 基线队列日志：`.../hst_base_sequential_queue.log`

## 2026-12-11（论文配方训练中）

- **当前训练**：`hst_paper_masked_phoenix2014`，PID 1689199，GPU3，
  epoch 54/80；按用户要求不中途停止
- **当前结果（论文语义）**：
  - best dev **21.59%**（epoch52），对应 test **22.40%**
  - epoch53：dev 22.42% / test 22.29%
  - 仍高于原始 logits 基线的 19.39/19.94；学习率当前 2e-4，
    epoch60 会再降到 4e-5
- **调整后的后续队列**：按“指标最优”调整，停止原论文队列（PID 1692260，
  只停队列，不影响当前训练）；新增基线队列
  `script/run_hst_base_sequential.sh` PID 2052021，等 PHOENIX-2014 论文实验
  结束后依次运行 `hst_base_phoenix2014t`、`hst_base_csldaily`，使用已验证的
  原始 logits 配置（lr 1e-4、decode false）。论文 masked 的 PHT/CD 配置与
  masked 资源仍保留作复现对照，但不自动启动。
- **CLIP 备选**：本机 `clip-vit-large-patch14-336/pytorch_model.bin` 是损坏/
  未完成的 zip，无法加载；其它用户目录权重未获授权，不采用。
- **异常**：训练中出现少量单 batch `loss is nan`，均跳过，进程正常

## 2026-12-10（修正 BERT 文本特征后按论文配方重训）

- **当前 Phase**：Phase 5（正式实验）按论文配方重训 PHOENIX-2014
- **发现的问题**：`script/build_hst_resources.py` 原先把 BERT 的
  `hidden.mean(0)` 直接用于节点文本，padding 位置的输出也被平均进特征，
  会削弱视觉-文本树搜索。已改为按 `attention_mask` 对有效 token 做逐位置
  平均，保持 77×768 展平契约；重建了 `core/resources/hst/phoenix2014_masked`
  （l1/l2 形状、gloss hash 校验通过）。
- **重训配置**（严格按论文正文）：
  - 80 epoch、Adam、lr **0.001**、weight decay **0.001**、40/60 epoch 除以 5、
    batch 2、α=1.5
  - SeqCTC 与 CTC 解码都使用树更新后的 logits
  - CAE 逐层（`paper` 模式）
  - 资源：`./resources/hst/phoenix2014_masked`
  - 实验名 `hst_paper_masked_phoenix2014`
- **第一次训练（lr=1e-3）**：PID 1382254，GPU3，2026-12-10 10:02 启动；
  日志 `/sda/data/guozihang/work_dir/hst_paper_masked_phoenix2014/train.log`
  - epoch0 dev 89.03 / test 88.58；epoch1 dev 74.66%（旧特征 84.71%）
  - 中途曾按“首 epoch 偏高”暂停；复查 epoch5/10/11/12 轨迹后发现已开始
    反超基线：epoch5 46.23 vs 基线 44.55，epoch10 38.05 vs 41.41，
    epoch11 37.09 vs 39.62，epoch12 37.22 vs 37.53
  - 已从 epoch11 best（含 optimizer/scheduler）续训，新进程 PID **1689199**，
    GPU3，启动于 2026-12-10 22:38，日志
    `/sda/data/guozihang/work_dir/hst_paper_masked_phoenix2014/train_resume.log`
- **lr 对照（已暂停）**：作者公开配置 lr=1e-4、wd=1e-4 的 epoch0 为
  85.72/85.39，优于 lr=1e-3 的 89.03/88.58；checkpoint 保留在
  `/sda/data/guozihang/work_dir/hst_paper_lr1e4_phoenix2014/`，后续可作对照。
- **后续数据集准备**：已用修正后的 BERT 编码构建
  `core/resources/hst/phoenix2014-T_masked`（l2_max=18）与
  `core/resources/hst/CSL-Daily_masked`（l2_max=31，1 个缺失 gloss 用
  `--allow-missing`），并新增
  `hst_paper_masked_phoenix2014t` / `hst_paper_masked_csldaily` 配置。
  顺序队列 PID 1692260 已启动，等待 PHOENIX-2014 结束后依次运行。
- **选定方案**：论文配方 + 修正 BERT padding + lr=1e-3；这是当前最接近
  论文正文、且早期轨迹已反超基线的方案。
- **保留对照**：
  - 原始 logits 基线：best dev 19.39 / test 19.94（epoch40）
  - 旧论文配方（未修 padding）：best dev 21.30 / test 21.62（epoch60）
  - 旧论文语义强初始化微调：best dev 21.59 / test 21.56（epoch18）
- **下一项最小可执行任务**：
  - 继续 masked 论文配方到 epoch40/60/80，重点看学习率下降点
  - 不要仅凭首个 epoch 判断；至少观察到 epoch30–40 再决定是否停止
  - 若 80 epoch 后仍低于 19.39，再考虑 CLIP 文本特征或三级 leaf/α³
- **主动开发时间 / GPU 运行时间**：约 0.5 小时；GPU3 持续训练

## 2026-12-09（论文配方结果与强初始化微调）

- **当前 Phase**：Phase 5（正式实验）PHOENIX-2014 调参中；PHT / CSL-Daily 暂停
- **论文配方结果（`hst_paper_phoenix2014`）**：
  - 训练到 epoch 67 后停止；best dev **21.30%**（epoch60），对应 test **21.62%**
  - epoch61–66 dev 在 21.3–22.0% 波动，已基本收敛，未超过原始 logits
    基线的 19.39/19.94
  - 原因判断：更新后 logits 参与 CTC 后，当前树搜索/文本对齐的先验质量不足，
    即使训练也无法把 WER 压到基线以下
  - 保留 `hst_paper_phoenix2014/_best_model.pt`（epoch60）供对照
- **推理端树先验补充实验（baseline epoch40 checkpoint，仅 dev）**：
  - 乘性 scale：0/0.05/0.1/0.2/1.0 = 19.39/19.55/19.66/20.13/27.31%
  - 加性 log-prior scale：1.0/2.0 = 19.57/20.05%
  - 结论：当前树先验没有正收益，不能靠推理端校准超过 19.39%
- **新实验：强初始化微调**：
  - 实验名 `hst_ft_phoenix2014`；从原始 logits 基线 best（dev 19.39）加载权重
  - 使用论文语义：updated-CTC + updated 解码 + 逐层 CAE
  - lr 降到 **1e-4**、weight decay 1e-4、20 epoch、batch 2
  - 进程 PID **792405**，GPU3，日志
    `/sda/data/guozihang/work_dir/hst_ft_phoenix2014/train.log`
  - 启动后 batch0 loss 36.13（已加载基线权重），无 NaN/OOM，约 1.2–1.7 it/s
  - 微调 epoch0 dev WER **23.59%**（同一权重切换 updated 解码的起点约
    27.31%），已开始下降，但仍高于基线 19.39%；继续观察 epoch5/10
- **修改文件 / commit**：`core/configs/exp.yaml`（新增 `hst_ft_phoenix2014`）、
  `core/configs/network.yaml`、`core/manager/config_manager.py`、
  `core/tests/test_hst.py`、`docs/hst/*`（未提交）
- **下一项最小可执行任务**：
  - 观察微调 epoch0–5 的 dev WER；若不能低于 19.39%，停止微调，
    回退到原始 logits 基线并冻结该配置
  - 若微调有效，继续到 20 epoch 并确认 test，然后启动 PHT / CSL-Daily
- **主动开发时间 / GPU 运行时间**：约 0.5 小时；GPU3 持续微调

## 2026-12-08（按论文配方重训 PHOENIX-2014）

- **当前 Phase**：Phase 5（正式实验）论文语义训练中；PHT / CSL-Daily 暂停
- **触发原因**：用户要求完全按原论文训练方式，把 HST 的贡献都打开，不再使用
  “训练/推理只用原始 logits”的上游代码折中。
- **论文配置（已核对 PDF §IV-A、Table IV）**：
  - 80 epoch，Adam，初始 lr **0.001**，weight decay **0.001**，batch 2，
    第 40/60 epoch 除以 5，α=1.5
  - `hst_ctc_on_updated: true`：SeqCTC 使用树更新后的 logits
  - `hst_decode_updated_logits: true`：推理使用更新后的 logits
  - `hst_cae_mode: paper`：一级 + 二级节点逐层对比损失
  - `hst_update_scale: 1.0`：α/α² 全量更新
- **新增配置**：
  - `core/configs/network.yaml`：`hst_paper_phoenix2014` /
    `hst_paper_phoenix2014t` / `hst_paper_csldaily`
  - `core/configs/exp.yaml`：`_hst_paper_optimizer_args` 与三个论文实验
- **训练**：
  - 进程 PID **404040**，GPU3，启动于 2026-12-08 10:11
  - 日志：`/sda/data/guozihang/work_dir/hst_paper_phoenix2014/train.log`
  - 早期稳定性：batch0 SeqCTC 350.1 / ConvCTC 335.0 / Dist 9.9 /
    CAE 0.261；batch400 时 SeqCTC 60.2 / ConvCTC 61.8 / Dist 5.2 /
    CAE 0.0043；暂无 NaN/OOM，约 2.2–2.7 it/s
  - epoch 0：dev 88.74 / test 88.04；epoch 1：dev 84.71 / test 84.62；
    epoch 2：dev 72.08 / test 71.36；逐 epoch 明显下降
  - 用 epoch2 best checkpoint 改回原始 logits 解码，dev 72.00，与 updated
    的 72.08 基本一致 → 当前落后是收敛速度问题，不是训练/推理语义不一致
- **保留的基线结果**：之前的原始 logits 训练停在 epoch55，best dev 19.39%
  （epoch40）/ test 19.94%；checkpoint `_best_model.pt` 与 epoch55 checkpoint
  均保留，用于和论文语义结果对照。
- **已知差异 / 待确认**：
  - 离线资源树沿用上游实现的 l1/l2 两层（`up_matrix` 为 α/α²）；论文正文
    描述三级树、叶子节点 α³，本机尚未新增第三层 leaf 特征。若论文语义要求
    严格 α³，需要扩展资源构建器后重建资源。
  - 论文正文 lr=1e-3，上游公开配置为 1e-4；本轮按论文正文执行。
- **下一项最小可执行任务**：
  - 观察 epoch 0–10 的 dev/test WER 与 loss/NaN；若稳定且优于基线，
    继续训练到 80 epoch
  - 结果稳定后决定是否扩展到 PHOENIX-2014T / CSL-Daily
- **证据路径**：`/sda/data/guozihang/work_dir/hst_paper_phoenix2014/train.log`
  及同目录 `log_*.log`
- **主动开发时间 / GPU 运行时间**：约 0.3 小时；GPU3 持续训练

## 2026-12-08（PHOENIX-2014 调参状态）

- **当前 Phase**：Phase 5（正式实验）PHOENIX-2014 调参中；PHT / CSL-Daily 暂停
- **当前进度**：epoch 55/80，稳态约 41 min/epoch，预计约 16–17 小时后完成
- **当前结果（原始 logits，dev 540/540，test 629/629，0 skip / 0 fail）**：
  - best dev **19.39%**（epoch40），对应 test **19.94%**
  - epoch54：dev 19.75%，test 20.08%
  - epoch40 之后 dev 在 19.4–20.1% 波动，基本收敛；epoch40 学习率从
    1e-4 降到 2e-5，epoch60 还会再降一次
- **新增代码/配置**：
  - `core/models/hst.py` 增加 `hst_update_scale`：在推理端从 1 向 α/α²
    插值，0=原始 logits，默认 1.0（不改变原行为）
  - `core/manager/config_manager.py`、`core/configs/network.yaml` 增加对应
    配置键（默认 1.0）
  - `core/tests/test_hst.py` 增加 scale 插值/负值报错测试；HST 测试与
    上游结构对齐测试均通过
- **树更新强度消融（epoch40 best checkpoint，仅 dev，不用 test 调参）**：
  - scale 0：**19.39%**
  - scale 0.05：19.55%
  - scale 0.1：19.66%
  - scale 0.2：20.13%
  - scale 1.0：27.31%
  - 结论：当前资源/文本对齐得到的树先验没有正收益，最终配置保持
    `hst_decode_updated_logits: false`；论文语义需训练时同时开启
    `hst_ctc_on_updated: true`，本轮未验证
- **异常记录**：续训期间出现 2 次单 batch `loss is nan`
  （2026-12-07 13:12、2026-12-08 08:15），已跳过该 batch；进程与后续
  epoch 正常，无 OOM
- **证据路径**：
  - 训练日志：`/sda/data/guozihang/work_dir/hst_phoenix2014/train_resume.log`
  - 结构化日志：`/sda/data/guozihang/work_dir/hst_phoenix2014/log_20261207_104033.log`
  - 原始 logits 消融：`/sda/data/guozihang/work_dir/hst_ablate_origlogits/experiment_result_dev.json`
  - 更新后 logits（epoch40）：`/sda/data/guozihang/work_dir/hst_ablate_updated_ep40/experiment_result_dev.json`
  - scale 扫描：`/sda/data/guozihang/work_dir/hst_scale_0.05|0.1|0.2/experiment_result_dev.json`
- **下一项最小可执行任务**：
  - 等 PHOENIX-2014 到 80 epoch，确认最终 dev/test（预计 best 仍在 19.4%
    附近）；若接受该水平，则启动 PHT / CSL-Daily
  - 若要追求 HST 论文的树更新收益，需另做 `hst_ctc_on_updated=true` 的训练
    对照后再决定是否采用
- **主动开发时间 / GPU 运行时间**：约 0.5 小时；GPU1/2 约 10 分钟（消融），
  GPU3 持续训练

## 2026-12-07（修改策略：先在 PHOENIX-2014 上调通）

- **当前 Phase**：Phase 5（正式实验）调参中；PHT / CSL-Daily 暂停
- **触发原因**：PHOENIX-2014 训练到 epoch 23 时 best dev 32.45%，明显高于
  CorrNet 最终 19.51%；用户要求先在一个数据集上调到位，再继续后面的数据集。
- **完成任务**：
  - 停止自动接力队列（PID 3230192），PHT / CSL-Daily 不再自动启动
  - 保留 PHOENIX-2014 训练（原 PID 3073535，GPU0），继续到 80 epoch
  - 用 epoch21 的 `_best_model.pt` 做评估语义消融：同一 checkpoint 在 dev
    上对比原始 logits 与树更新后 logits
  - 修正 HST 默认评估语义为原始 logits（与上游公开代码一致）
  - 用 epoch21 checkpoint（含 optimizer/scheduler）从 epoch22 断点续训，
    使后续 dev 评估和 best checkpoint 选择都使用修正后的语义
- **修改文件 / commit**：`core/configs/network.yaml`、`docs/hst/README.md`、
  `docs/hst/execution_log.md`（未提交）
- **执行命令（关键）**：
  - `python main.py --config configs/exp.yaml --exp hst_phoenix2014 --phase test --device 3 --load-weights .../_best_model.pt --model-args '<完整 model_args，hst_decode_updated_logits=false>'`
  - `python main.py --config configs/exp.yaml --exp hst_phoenix2014 --phase train --device 3 --work-dir .../hst_phoenix2014 --load-checkpoints .../hst_phoenix2014/_epoch21_resume_backup.pt`
- **实验结果及证据路径**：
  - 同一 epoch21 checkpoint，dev 540/540、0 skip / 0 fail：
    - 原始 logits：**22.27%**
    - 树更新后 logits：**32.45%**
  - 结果文件：`/sda/data/guozihang/work_dir/hst_ablate_origlogits/experiment_result_dev.json`
  - 消融日志：`/sda/data/guozihang/work_dir/hst_ablate_origlogits/eval.log`
  - 仅使用 dev 做该决策；test 阶段在 dev 结果产出后即停止，未用于调参
  - PHOENIX-2014 续训进程：PID 3383300，GPU3，从 epoch22 开始；
    日志 `/sda/data/guozihang/work_dir/hst_phoenix2014/train_resume.log`
  - 续训启动日志确认 `hst_decode_updated_logits=False`，并打印
    `Resuming from checkpoint: epoch 22`
- **发现的问题 / 修复**：
  - `hst_decode_updated_logits=true` 与 `hst_ctc_on_updated=false` 组合不一致：
    训练从未在树更新后的 logits 上计算 CTC，推理直接乘 α/α² 会破坏分类器
    校准，dev 掉约 10 个点
  - `core/configs/network.yaml` 已改为 `hst_decode_updated_logits: false`；
    论文语义需同时开启 `hst_ctc_on_updated: true`，该组合尚未验证
  - 当前 PHOENIX-2014 进程已从 epoch21 checkpoint 断点续训（GPU3），
    新进程使用 `hst_decode_updated_logits: false`，后续 dev 日志和 best
    checkpoint 选择即为原始 logits 语义；epoch21 之前的旧日志仍为旧语义
  - GPU0 已被其他用户 VLLM 占用，因此续训使用空闲的 GPU3
- **未解决阻塞 / 风险**：
  - 当前训练从 epoch21 权重续训（optimizer/scheduler 恢复），80 epoch 的
    最终 WER 仍需等待；目标至少接近 CorrNet 的 19.51%，理想情况下接近
    HST 论文的 17.9/18.2
  - 若要启用论文的树更新推理，需要重训并验证 `hst_ctc_on_updated=true`
  - 描述资源许可、长时间训练稳定性同前
- **下一项最小可执行任务**：
  - 监控 PHOENIX-2014 到 40/60 epoch（学习率下降点）与 80 epoch
  - 训练结束后用原始 logits 评估 dev 上所有已保存 checkpoint，选最优后再跑
    一次完整 test；确认结果可接受后，再启动 PHOENIX-2014T、CSL-Daily
- **主动开发时间 / GPU 运行时间**：约 0.5 小时；GPU3 约 4 分钟（dev 消融），
  之后 GPU3 继续训练

## 2026-12-06（晚间，改为顺序执行）

- **当前 Phase**：Phase 5（正式实验）进行中
- **触发原因**：三个 memmap 训练并行时共享机械盘随机读被打满，GPU 长时间空转。
  实测 `/dev/sdb` io_ticks 约 100%，三训练并行时顺序读基准仅 9.1 MB/s；
  GPU0/GPU3 利用率约 0%。用户要求先跑完一个实验再跑下一个，避免 IO 卡死。
- **完成任务**：
  - 停止 PHOENIX-2014T（进程组 3074995）与 CSL-Daily（进程组 3094347），
    仅保留 PHOENIX-2014（PID 3073535，GPU0）
  - 新增顺序队列 `script/run_hst_sequential.sh`：等 PHOENIX-2014 的 Python
    训练进程退出后，依次启动 PHOENIX-2014T、CSL-Daily；启动前自动把旧的
    未完成 work_dir 归档为 `*.partial.<时间戳>`
  - 修复队列的进程检测：不能匹配 bash 启动包装进程（其命令行也含
    `main.py ... --exp ...` 且不会随训练退出），改为只匹配 comm 为 python
    的进程
- **修改文件 / commit**：`script/run_hst_sequential.sh`（新增）、
  `docs/hst/README.md`、`docs/hst/execution_log.md`
- **执行命令**：
  - `kill -TERM -- -3074995; kill -TERM -- -3094347`
  - `PYTHON=/sda/home/guozihang/anaconda3/envs/gzh_vac_standard_2/bin/python setsid nohup bash script/run_hst_sequential.sh > /sda/data/guozihang/work_dir/hst_sequential_queue.out 2>&1 < /dev/null &`
- **实验结果及证据路径**：
  - 停止两个训练后 PHOENIX-2014 稳定约 1.38 it/s（60 s 采样 1259→1342 it），
    GPU0 利用率约 89–91%，`/dev/sdb` 读约 78 MB/s（此前并行时 39–78 MB/s 且
    GPU 空转）
  - PHOENIX-2014 epoch 0：dev 75.38 / test 74.57，耗时 230 min（并行阶段）
  - 日志：`/sda/data/guozihang/work_dir/hst_phoenix2014/train.log`
  - 队列：PID 3230192，日志
    `/sda/data/guozihang/work_dir/hst_sequential_queue.log`
- **发现的问题 / 修复**：
  - 队列最初用 `pgrep -f "main.py .*--exp ..."` 检测，会命中残留 bash 包装进程，
    导致 PH 结束后队列永久等待；改为 `ps -eo comm=,args=` 只匹配 python 进程，
    并实测确认 PHOENIX-2014 运行时能命中、其余两个实验不命中
  - 队列首次启动时从非交互 shell 继承了 base 环境（Python 3.12），与训练环境
    （Python 3.8 + torch 1.12.1）不符；脚本默认解释器已固定为
    `gzh_vac_standard_2/bin/python`，并显式传入 `PYTHON` 后重启队列
- **未解决阻塞 / 风险**：
  - 顺序执行总时长仍受单盘随机读限制；CSL-Daily 数据量最大，预计最久
  - 描述资源许可、长时间训练稳定性同前
- **下一项最小可执行任务**：
  - 监控 PHOENIX-2014 单训练稳态 epoch 时间与 dev/test WER；PH 结束后确认队列
    自动启动 PHOENIX-2014T，再汇总三个数据集结果与训练成本
- **主动开发时间 / GPU 运行时间**：约 0.3 小时；GPU0 单卡继续运行

## 2026-12-06（下午，Phase 5 启动）

- **当前 Phase**：Phase 5（正式实验）进行中
- **完成任务**：
  - 用上游描述 CSV 在本机离线构建三个数据集的资源（未提交，`core/resources/` 已 gitignore）
  - 新增三个实验配置：`hst_phoenix2014` / `hst_phoenix2014t` / `hst_csldaily`
  - 验证 batch 2 + `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128` 可避免此前的显存碎片 OOM
  - 启动三个数据集 80-epoch 训练（后台、单卡并行）
- **修改文件 / commit**：`configs/exp.yaml`、`configs/network.yaml`、`.gitignore`、`docs/hst/*`
- **执行命令**：
  - `python script/build_hst_resources.py --dataset {phoenix2014|phoenix2014-T|CSL-Daily} --descriptions <upstream csv> --output-dir core/resources/hst/<dataset>`
  - `setsid env WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 python main.py --exp hst_* --phase train --device {0,3,4} --work-dir /sda/data/guozihang/work_dir/hst_*`
- **实验结果及证据路径**：
  - 三个训练均已进入 epoch 0，loss / CAE 有限，无 NaN/OOM
  - 日志：
    - `/sda/data/guozihang/work_dir/hst_phoenix2014/train.log`
    - `/sda/data/guozihang/work_dir/hst_phoenix2014t/train.log`
    - `/sda/data/guozihang/work_dir/hst_csldaily/train.log`
  - PID（主进程）：PH 3073535；PHT 3074992；CD 3076431
- **发现的问题**：
  - CSL-Daily 上游描述缺 1 个 gloss（1999/2000），用 `--allow-missing` 构建；
    该词隶属度为 0
  - 训练速度：PH/PHT 约 1–2 it/s，CD 约 1 it/s（IO/数据量更大），80 epoch
    预计数十小时到数天
- **未解决阻塞 / 风险**：
  - 描述资源许可（本机使用上游 CSV，未提交；发表前需授权或替换）
  - 长时间训练稳定性（OOM/NaN）需持续观察
- **下一项最小可执行任务**：
  - 监控三个训练的首个 dev/test WER；异常时保存日志并排查
  - 完成后汇总 HST 与 CorrNet 的 dev/test WER、样本覆盖率与训练成本
- **主动开发时间 / GPU 运行时间**：约 1.5 小时；GPU 三卡并行运行中
- **补充（同日）**：
  - 三训练并行时 CSL-Daily 被 IO 拖慢到 ~4.5 h/epoch，已重启为 32 workers +
    prefetch 4 + eval workers 8（主进程 PID 3094344），观测约 1.1 it/s。
  - 测试了 cuDNN 开关：默认关闭 / `OPENCSLR_CUDNN=1` 在当前数据管线下吞吐
    基本相同（约 1.1 it/s），因此默认仍关闭以保持历史确定性行为。
  - 启动脚本：`script/run_hst_experiments.sh`；当前 ETA 数天（受共享盘 IO 与
    单卡 3D CorrNet 计算限制）。

## 2026-12-06

- **当前 Phase**：Phase 2（资源适配）＋ Phase 3（模型实现）＋ Phase 4（配置/功能验证）完成
- **完成任务**：
  - 独立实现 `core/models/hst.py`（HSTResourceBank / HSTAlignment / HSTLoss / HSTDecoder）
  - 资源校验与加载 `core/utils/hst_resources.py`（词表 hash、形状、l2_counts）
  - 资源构建器 `script/build_hst_resources.py`（JSONL/CSV/fallback，TF-IDF+KMeans，离线 BERT）
  - `network.yaml` / `exp.yaml` 增加 HST 配置；`ConfigManager` schema 扩展
  - 单元测试 `core/tests/test_hst.py` 8 项；更新上游结构对齐测试以登记 HST 扩展
  - fallback 资源（PHOENIX-2014）与 1-epoch 训练/评估/保存/加载冒烟
  - 写入 `docs/hst/README.md`
- **修改文件 / commit**：`feat/hst-cslr`（Phase 2–4 提交）。相对基线 `5535e2d`：
  13 files changed, +1840 / -3；其中核心代码约 1009 行、测试 289 行、文档 543 行；
  未修改训练/评估 pipeline（仅扩展配置 schema 与模型注册）
- **执行命令（关键）**：
  - `python script/build_hst_resources.py --dataset phoenix2014 --fallback --output-dir work_dir/hst_resources/phoenix2014_fallback --max-l2-clusters 8`
  - `python main.py --config configs/exp.yaml --exp hst_phoenix2014 --phase train --device 0 --num-epoch 1 --batch-size 1 --feeder-args '...limit_len=32...' --model-args '...hst_resource_dir=...'`
  - `python main.py ... --phase test --load-weights /tmp/hst_smoke6/dev_100.00_epoch0_model.pt ...`
  - `python tests/test_hst.py` 及其余 7 个既有测试
- **实验结果及证据路径**：
  - 训练 32 个 step：loss 有限；SeqCTC/ConvCTC/Dist/CAE 分项有限
  - checkpoint：`/tmp/hst_smoke6/dev_100.00_epoch0_model.pt`（resources 不进入 state_dict）
  - 重载评估成功（WER 100%，随机初始化，仅验证通路）
  - 日志：`/tmp/hst_smoke6.log`、`/tmp/hst_reload.log`
- **发现的问题 / 修复**：
  - CAE 在二级节点补零时 `0 × (-inf)` 产生 NaN → 先对无效位置置 0 再乘隶属度，并加回归测试
  - batch 2 + 长序列训练在 24GB 3090 上 OOM（CorrNet 相关性模块）→ 冒烟用 batch 1；正式训练需长度上限或梯度检查点方案
  - 上游结构对齐测试因新增 HST key/model 失败 → 登记为受控扩展 `HST_*` / `hst`
- **未解决阻塞**：
  - 正式训练用的描述来源（许可/LLM API）
  - 论文 batch 2 的显存方案与正式训练算力批准
  - 官方 checkpoint/资源（上游许可不明）
- **下一项最小可执行任务**：
  - 用户确认描述来源后重建正式资源，跑 10–100 step 吞吐/显存基准
  - 若 batch 2 仍 OOM，实现训练长度上限或对相关性模块做梯度检查点
- **主动开发时间 / GPU 运行时间**：约 2.5 小时（实现+调试+测试）；GPU 约 6 分钟

## 2026-12-05

- **当前 Phase**：Phase 0（冻结基线/许可/环境）与 Phase 1（上游分析）完成
- **完成任务**：
  - 从 `main@5535e2d` 创建分支 `feat/hst-cslr`
  - 固定 OpenCSLR / 上游 HST-SLR / 论文版本与 SHA
  - 核查上游许可、资源、文本编码器、数据集、GPU、磁盘
  - 在合并后的 OpenCSLR 代码上用现有 CorrNet 权重重测 PHOENIX-2014
  - 下载论文并阅读 §III–§IV；分析上游模型、训练/评估、资源构建脚本
  - 建立 HST 资源/模型张量契约，列出论文与上游实现的差异
  - 产出 `source_manifest.md`、`upstream_analysis.md`
- **修改文件 / commit**：`docs/hst/source_manifest.md`、`docs/hst/upstream_analysis.md`、`docs/hst/execution_log.md`（待提交）
- **执行命令（关键）**：
  - `git checkout -b feat/hst-cslr`（基线 `5535e2d`）
  - `git clone --depth 1 https://github.com/idejie/HST-SLR.git`（`c753d25`）
  - `curl -L https://arxiv.org/pdf/2506.20947`（PDF SHA256 `80857fa2…`）
  - `python main.py --config configs/exp.yaml --exp corrnet --phase test --dataset phoenix2014 --device 0 --load-weights /sda/data/guozihang/weights/CorrNet/PH/best_model.pt --work-dir work_dir/hst_baseline_corrnet_ph`
- **实验结果及证据路径**：
  - CorrNet / PHOENIX-2014：dev 19.51，test 19.39；540/629 有效样本，0 skip / 0 fail
  - `work_dir/hst_baseline_corrnet_ph/experiment_result_dev.json`
  - `work_dir/hst_baseline_corrnet_ph/experiment_result_test.json`
- **发现的问题**：
  - 上游仓库无顶层 LICENSE；资源/权重/描述文本许可不明 → 只能独立实现
  - 上游资源包/权重 Google Drive 不可达；本机 `pretrained_model/ckpt/*.pt` 为 SlowFast，不是 HST
  - 上游代码实际用 CLIP；本机 CLIP 权重缺失且 HF 网络被拒绝
  - 本机 BERT base uncased 缓存完整，离线加载可用（需 safetensors 键转换）
  - 上游推理与论文不一致：评估用原始 logits，层次更新只在训练时计算且不进入损失/解码
  - 上游 CorrNet 空间/时序结构与 OpenCSLR CorrNet 不同（corr/temporal_weight、LiftPool vs MaxPool）
- **已尝试的解决方案**：
  - BERT 离线加载：`BertModel(AutoConfig)` + `safetensors.torch.load_file`，转换 `bert.` 前缀与 `gamma/beta`，仅缺 `position_ids` buffer
  - 数据/词表对齐：三数据集 `gloss_dict.npy` 与上游 md5 一致；PHOENIX-2014 dev/test info md5 一致
- **未解决阻塞**：
  - 描述数据来源（无 LLM API；上游描述 CSV 许可不明）
  - 正式训练算力批准（PH 80 epoch 约 15–20 GPU·hours，待 smoke 实测）
  - 上游许可（决定能否做官方 checkpoint 对照/转换）
- **下一项最小可执行任务**：
  - 用户确认描述来源后，实现 `script/build_hst_resources.py`（BERT + TF-IDF/KMeans + 校验）与合成描述的单元测试
  - 实现 `core/models/hst.py` 骨架与资源 bank（非持久 buffer），跑 CPU/单卡 forward/backward smoke
- **主动开发时间 / GPU 运行时间**：约 1.5 小时（人工 + AI 辅助合计）；GPU 约 3 分钟（CorrNet 基线复测）
