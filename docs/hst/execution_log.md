# HST-CSLR 集成执行日志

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
