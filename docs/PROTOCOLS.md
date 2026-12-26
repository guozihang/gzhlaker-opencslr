# 实验约定 (Experimental Conventions)

本文记录 OpenCSLR 中**实际生效**的实验约定,用于保证跨模型结果可比。

**没有 protocol 开关。** 配置中不存在 `protocol` 字段,也没有 `official` /
`unified` 两套模式——统一性是默认且唯一的行为。复现论文原始设置时,在同一套
约定下按需调整该实验节的 `feeder_args` / `model_args`,并在结果表中注明差异。

## 1. 随机种子

- **配置项**:`random_seed`(默认 `0`),可用 `--random-seed` 覆盖
- **实现**:`utils/seed_utils.py` 的 `set_seed(seed, rank=0, deterministic=True)`,
  统一设置 Python `random`、NumPy、PyTorch CPU 与 CUDA 的随机状态
- **DDP**:按 `seed + rank` 派生各进程种子,保证不同进程不同但确定的随机序列
- **cuDNN**:`deterministic=True` 时启用确定性模式并关闭 benchmark
- **DataLoader**:worker 通过 `seed_worker` 获得确定性种子
- **断点续训**:RNG 状态随 checkpoint 一起保存/恢复
- **调用时序（快照的实际行为）**:`main.py` 先调用
  `ModuleManager.init()`，之后才在 `ExperimentManager.init()` 里
  `init_seed()`。因此同一个 `random_seed` 不能保证模型初始权重相同；
  快照中的单种子结果也不构成种子间可重复性的证据。

> 单种子结果用于**确定性复现**与**系统对比**,不用于估计方差、统计显著性
> 或置信区间。

## 2. 视频与预处理

- **数据形态**:由 `feeder_args.datatype` 选择 `video`(逐帧 jpg)、`lmdb`、
  `memmap` 或预抽取特征
- **memmap 帧尺寸**:`memmap_frame_shape: [256, 256, 3]`,由 `dataset.yaml` 指定
- **裁剪**:训练用 `video_augmentation.RandomCrop(224)`,评测用
  `CenterCrop(224)`(`dataset/dataloader_video.py`)
- **评测期确定性**:评测路径不含随机增强
- **可用键**:`feeder_args` 允许的键由 `ConfigManager.KNOWN_NESTED_KEYS` 界定,
  写错键会在启动前报错。常用键包括 `datatype`、`mode`、`frame_interval`、
  `image_scale`、`drop_ratio`、`cache_file_lists`、`gpu_augment`、`skip_fileids`

## 3. 词表与标签

- **来源**:每个数据集一份 `gloss_dict.npy`,路径由 `dataset.yaml` 的
  `dict_path` 指定(如 `./preprocess/phoenix2014/gloss_dict.npy`)
- **特殊符号**:CTC blank 为 index `0`
- **类别数**:`DatasetManager` 读入 `gloss_dict` 后把 `model_args.num_classes`
  设为 `len(gloss_dict) + 1`。数据集节里的占位值不决定最终类别数。
- **可比性**:同一数据集下所有模型必须使用同一份 `gloss_dict.npy`,换词表
  即作废跨模型对比

## 4. 解码

- **配置项**:`decode_mode`,写在 `configs/network.yaml` 的网络节里
  (`greedy` 或 `beam`);本快照随附的网络节都写为 `beam`
- **greedy**:逐步 argmax 后按 CTC 规则合并重复与 blank
- **beam**:CTC prefix beam search,beam 宽度由解码器自身参数决定
- **结果标注**:解码设置会写进 `decoder` 字段,必须随结果一起报告

## 5. WER 计算

- **实现**:`libs/pysclite`(纯 Python 的 sclite 移植),无外部二进制依赖
- **流程**:`EvaluationManager` 将预测写成 CTM、与 groundtruth STM 做 DP 对齐,
  统计替换/插入/删除
- **语料来源**:`dataset.yaml` 的 `evaluation_dir` 与 `evaluation_prefix`
  指向的 groundtruth STM(如 `./libs/slr_eval` + `phoenix2014-groundtruth`)
- **口径**:所有实验走同一个 `EvaluationManager` 与同一份 groundtruth STM

### 5.1 参考词数

STM 每行前五个字段是句 ID、频道、说话人、起始时间和结束时间；第六个字段
起才是参考转写。N 只统计这段转写，`1.79769e+308` 是结束时间，不是参考词。
在 `core/libs/slr_eval/groundtruth/` 的六个评测划分上逐词计数为：

| `--dataset` | split | utterances | N（reference glosses） | 含 `poss-` | 等于 `HABEN2` |
|---|---|---:|---:|---:|---:|
| `phoenix2014` | dev | 540 | 5,540 | 0 | 0 |
| `phoenix2014` | test | 629 | 6,504 | 0 | 0 |
| `phoenix2014-T` | dev | 519 | 3,748 | 11 | 2 |
| `phoenix2014-T` | test | 642 | 4,264 | 7 | 2 |
| `CSL-Daily` | dev | 1,077 | 8,173 | 0 | 0 |
| `CSL-Daily` | test | 1,176 | 9,002 | 0 | 0 |

### 5.2 默认评分与诊断评分

**默认（归档）评分路径。** `EvaluationManager.preprocess_hyp` 在写出评分输入
前执行一组固定的历史归一化规则。与本论文表 3 直接相关的两条是：假设词
去掉 `poss-` 前缀（例如 `poss-EUCH` 变成 `EUCH`），以及把 `HABEN2` 映射为
`HABEN`；参考转写保留这些区别。代码还做其他前缀清理、合并重复词等处理，
以 `core/manager/evaluation_manager.py` 为准。已报告模型分数都使用这一默认
路径，不能把参考转写回放得到的替换率直接当成模型 WER。

**诊断评分。** 把 PHOENIX-2014T 参考转写本身作为假设，只关闭 `poss-` 去前缀
和 `HABEN2` 映射这两条，并保持同一 CTM 写出器和评分配置，可作为归一化影响
的对照：两条都开时 Dev/Test 为 0.35%/0.21%，都关时为 0；只关 `poss-` 为
0.05%/0.05%，只关 `HABEN2` 映射为 0.29%/0.16%。该快照**没有**独立的
diagnostic CLI 开关，这些数来自固定代码版本上的对照回放，不得混入模型结果
表。

### 5.3 模型分数的选择

- 按最低 **Dev** WER 选择 checkpoint，报告同一权重在 Test 上的 WER；不要取
  last-epoch 的 `experiment_result.json` 代替最佳权重结果。
- 历史 HST Raw 三行在 seqCTC 和解码中都读取 original logits
  (`hst_ctc_on_updated: false`, `hst_decode_updated_logits: false`)；Masked
  PHOENIX-2014 行两者均为 `true`。两种配置的 `hst_mask_padded_l2` 都是
  `true`，`hst_update_mode: mul`、`hst_update_scale: 1.0`。
- 结果需同时记录所选 checkpoint 的 epoch、seed、评分模式与样本覆盖率。

## 6. 样本有效性

每次评测记录总样本数、成功数、跳过数(数据缺失等)与失败数。

- **阈值**:`unprocessed_rate = (skipped + failed) / total`。这个合计比例
  超过 5% 时,实验标记为 `invalid`
- **理由**:否则 WER 会因为少算了一批难样本而虚高

跳过率只在同一份样本集内可比,因此跨模型比较时应确认各实验的
`skipped_samples` / `failed_samples` 明细一致。

### 6.1 每个划分的样本清单

`<dataset>/{split}_info.npy` 里，PHOENIX 数据集的字典还带一个 `prefix`
元数据键，它不是样本。以下为索引条目数 → 通过 loader 过滤后的样本数：

| `--dataset` | split | 索引条目 → loader 有效样本 |
|---|---|---:|
| `phoenix2014` | train / dev / test | 5,672→5,671 / 541→540 / 630→629 |
| `phoenix2014-T` | train / dev / test | 7,097→7,096 / 520→519 / 643→642 |
| `CSL-Daily` | train / dev / test | 18,401→18,401 / 1,077→1,077 / 1,176→1,176 |

**预设跳过。** `core/configs/exp.yaml` 的 `baseline`（SlowFast）在
`feeder_args.skip_fileids` 预设排除 PHOENIX-2014 Dev 的
`S004264_P0007_T00` 和 Test 的 `S002001_P0007_T00`。这是 feeder 的预设过滤，
不是运行时失败。其他论文实验节没有这一预设；历史五行当时实际跳过的 ID 集
没有完整留存，不能从当前配置倒推。

**评测覆盖。** 四个最终 HST-CSLR 记录在三个数据集 Dev/Test 上均为零
skipped、零 failed：PHOENIX-2014 540/629、PHOENIX-2014T 519/642、
CSL-Daily 1,077/1,176。实际送评 ID 以 `sample_statistics_{split}.json` 的
`successful_samples` 为准，应与 STM 中的句 ID 集合逐一核对；历史方法没有
完整的逐样本统计。5% 的 `unprocessed_rate` 阈值只是框架的 invalid 容错线，
**不是论文的完整覆盖标准**。论文的 HST 结果要求该划分的全部参考样本均成功
评分（零 skip、零 fail）；未达到时必须标为不完整，不能拿 5% 阈值把缺失
样本说成通过。

## 7. 结果落盘

评测结束时,每个分割都在 `work_dir` 写入
`experiment_result_{split}.json`(dev 为 `experiment_result_dev.json`)。当
test 分割的评估带有 `authoritative=True`(权威结果与留存的 best 权重对应)
时,还会额外写一份 `experiment_result.json`。

这些结果文件由 `utils/experiment_result.py` 的 `ExperimentResult` 序列化:

```json
{
  "experiment_name": "...",
  "seed": 0,
  "dataset": "phoenix2014",
  "split": "test",
  "model": "slowfast",
  "decoder": "beam",
  "wer": 21.5,
  "total_samples": 629,
  "successful_samples": 598,
  "skipped_samples": 28,
  "failed_samples": 3,
  "skip_rate": 0.0445,
  "status": "valid",
  "timestamp": "...",
  "work_dir": "...",
  "config_path": "..."
}
```

**`sample_statistics_{dev,test}.json`** ——由 `SampleStatistics.save()` 写出,
含摘要与逐样本明细:

```json
{
  "experiment": "...",
  "total_samples": 629,
  "successful": 598,
  "skipped": 28,
  "failed": 3,
  "skip_rate": 0.0445,
  "failure_rate": 0.0048,
  "unprocessed_rate": 0.0493,
  "status": "valid",
  "skip_reasons": {"missing_file": 28},
  "successful_samples": ["..."],
  "skipped_samples": ["..."],
  "failed_samples": ["..."],
  "skip_reasons_detail": {"missing_file": ["..."]},
  "errors": [{"sample": "...", "error": "...", "traceback": "..."}]
}
```

**有效性判定**:
- `unprocessed_rate = (skipped + failed) / total ≤ 0.05`(5%):实验标记为 `valid`
- `unprocessed_rate > 0.05`:实验标记为 `invalid`,不计入主结果

失败样本与跳过样本一样不进入 WER 统计,且失败常与模型相关(OOM、算子支持等),
因此与跳过共用同一个 5% 预算。

## 8. 结果报告要求

每条结果必须注明:

- **Seed**:`random_seed` 取值
- **Dataset**:数据集与划分(如 `phoenix2014/test`)
- **Model**:网络节名与关键 `model_args`
- **Decoder**:`decode_mode` 取值
- **Sample statistics**:total / successful / skipped / failed,以及
  `skip_rate` 与 `status`

**不要**在同一张表里混用不同网络配置或解码设置的结果,否则对比无意义。

## 9. 复现

要复现某个结果,需同时满足:

1. 相同的 `random_seed`
2. 相同的代码版本(git commit)
3. 相同的数据集与预处理产物
4. 相同的实验节(exp + network + dataset 三份配置)
5. 尽量相同的 PyTorch / CUDA / cuDNN 版本

即使固定了种子,不同 CUDA / cuDNN 版本与不同型号 GPU 仍可能带来微小差异。

## 10. 联系方式

- 问题反馈:https://github.com/immc-lab/OpenCSLR/issues
- 标签:`reproducibility`
