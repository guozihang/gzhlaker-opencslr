# -*- coding: utf-8 -*-
"""HST (Hierarchical Sub-action Tree) 模型。

独立实现(不依赖上游代码),在 OpenCSLR CorrNet 基线上加入:

1. 离线 HST 资源:一级/二级节点文本特征、层次更新矩阵、gloss 隶属度矩阵
   (由 ``script/build_hst_resources.py`` 生成,训练/推理时不再联网);
2. 在线树搜索:视觉特征与节点文本特征逐层余弦匹配,得到最优路径;
3. 层次更新:按路径对原始 logits 乘以更新系数(论文 §III-E);
4. 跨模态对比损失(CAE):用原始 logits 的伪标签对齐视觉与树节点特征。

设计说明:
- 资源张量注册为非持久 buffer(persistent=False):随 ``.to(device)`` 迁移,
  但不写入 state_dict,避免 checkpoint 膨胀。
- 默认推理使用更新后的 logits(论文语义);``hst_decode_updated_logits: false``
  可复现上游公开代码“评估时只用原始 logits”的行为。
- 与上游实现的差异(文本编码器、CAE 层数、LiftPool 正则等)见
  ``docs/hst/upstream_analysis.md``。
"""

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import Container, Keys, SignLanguageModel, register_model, require
from modules import (BiLSTM, CTCLoss, Classifier, CorrNeT_TemporalConv1D,
                     Decoder, NormLinear, SeqKD, corrnet_resnet18)
from utils.hst_resources import compute_gloss_hash, load_hst_resources


class HSTResourceBank(nn.Module):
    """HST 离线资源容器。

    资源只读、随模型迁移设备,但不进入 state_dict;启动时校验词表 hash 与形状,
    不兼容直接报错。

    Args:
        args: 模型配置(读取 ``hst_resource_dir`` / ``num_classes`` 等)。
        gloss_dict: 当前词表,用于计算 hash 并与 manifest 比对。
        cae_mode: ``l1`` 或 ``l1_l2``/``paper``(后者需要 ls_l2 资源)。
    """

    def __init__(self, args, gloss_dict, cae_mode="l1"):
        super().__init__()
        resource_dir = args.get("hst_resource_dir")
        if not resource_dir:
            raise ValueError(
                "HST 需要配置 model_args.hst_resource_dir(由 "
                "script/build_hst_resources.py 生成)")
        max_text_len = int(args.get("hst_max_text_len", 77))
        text_dim = int(args.get("hst_text_dim", 768))
        num_classes = int(args["num_classes"])
        require_l2 = cae_mode in ("paper", "l1_l2")

        resources = load_hst_resources(
            resource_dir=resource_dir,
            num_classes=num_classes,
            max_text_len=max_text_len,
            text_dim=text_dim,
            gloss_hash=compute_gloss_hash(gloss_dict),
            require_l2_loss=require_l2,
        )
        self.manifest = resources["manifest"]
        if "fallback" in str(self.manifest.get("description_source", "")):
            warnings.warn(
                "HST 资源使用 fallback 模板描述,仅用于 smoke/单元测试,"
                "不得用于论文指标。请用 --descriptions 提供有许可的描述后重建资源。")
        self.l1_nodes = resources["l1"].shape[0]
        self.l2_max = resources["l2"].shape[1]
        self.num_classes = num_classes
        self.max_text_len = max_text_len
        self.text_dim = text_dim

        manifest_alpha = self.manifest.get("alpha")
        configured_alpha = args.get("hst_alpha")
        if manifest_alpha is not None and configured_alpha is not None:
            if abs(float(manifest_alpha) - float(configured_alpha)) > 1e-6:
                raise ValueError(
                    "HST 资源 alpha={} 与配置 hst_alpha={} 不一致;"
                    "请重新生成资源或修正配置"
                    .format(manifest_alpha, configured_alpha))

        # 非持久 buffer:随 .to(device) 迁移,不进 state_dict
        self.register_buffer("l1", resources["l1"], persistent=False)
        self.register_buffer("l2", resources["l2"], persistent=False)
        self.register_buffer("up", resources["up"].float(), persistent=False)
        self.register_buffer("ls", resources["ls"].float(), persistent=False)
        if resources["ls_l2"] is not None:
            self.register_buffer("ls_l2", resources["ls_l2"].float(), persistent=False)
        else:
            self.ls_l2 = None
        self.register_buffer("l2_counts", resources["l2_counts"], persistent=False)


class HSTAlignment(nn.Module):
    """HST 在线对齐模块:树搜索 + 层次更新 + 对比损失。

    放在 Container 中 Classifier 之后,读取 ``PREDICTIONS``(BiLSTM 输出)、
    ``SEQUENCE_LOGITS``(分类器输出)与 ``FEAT_LEN``,写回:

        HST_ORIGINAL_LOGITS / HST_UPDATED_LOGITS / HST_CAE_LOSS
        HST_L1_SIMILARITY / HST_L1_INDEX

    Args:
        args: 模型配置。
        gloss_dict: 词表,用于资源 hash 校验。
    """

    def __init__(self, args, gloss_dict):
        super().__init__()
        hidden_size = int(args.get("hidden_size", 1024))
        self.text_dim = int(args.get("hst_text_dim", 768))
        self.max_text_len = int(args.get("hst_max_text_len", 77))
        self.cae_mode = str(args.get("hst_cae_mode", "l1"))
        self.mask_padded_l2 = bool(args.get("hst_mask_padded_l2", True))
        self.l2_projection_chunk = int(args.get("hst_l2_projection_chunk", 16))
        # 层次更新方式/强度:mul 为论文/上游的 logits×W;add 为
        # logits + scale×log(W)(更稳的概率先验形式);scale=0 均退化为原始 logits。
        self.update_mode = str(args.get("hst_update_mode", "mul"))
        self.update_scale = float(args.get("hst_update_scale", 1.0))
        if self.update_mode not in ("mul", "add"):
            raise ValueError(
                "hst_update_mode 只支持 mul / add,收到 {!r}".format(self.update_mode))
        if self.update_scale < 0:
            raise ValueError(
                "hst_update_scale 必须 >= 0,收到 {!r}".format(self.update_scale))
        if self.cae_mode not in ("l1", "paper", "l1_l2"):
            raise ValueError(
                "hst_cae_mode 只支持 l1 / paper / l1_l2,收到 {!r}".format(self.cae_mode))

        self.resources = HSTResourceBank(args, gloss_dict, cae_mode=self.cae_mode)
        self.vf = nn.Linear(hidden_size, self.text_dim)
        self.tf = nn.Linear(self.max_text_len * self.text_dim, self.text_dim)

    # ------------------------------------------------------------------
    # 文本/视觉投影
    # ------------------------------------------------------------------
    def _project_l1(self, dtype):
        return self.tf(self.resources.l1.to(dtype))

    def _project_l2(self, node_indices, dtype):
        """只投影本 batch 选中过的一级节点,分块控制显存。"""
        outputs = []
        chunk = max(1, self.l2_projection_chunk)
        for start in range(0, node_indices.numel(), chunk):
            chunk_idx = node_indices[start:start + chunk]
            features = self.resources.l2.index_select(0, chunk_idx).to(dtype)
            outputs.append(self.tf(features))
        return torch.cat(outputs, dim=0)

    # ------------------------------------------------------------------
    # 树搜索
    # ------------------------------------------------------------------
    def _search(self, visual_flat, dtype):
        """返回 (sim1, l1_idx, sim2, l2_idx, selected_l1)。

        与上游相同:视觉特征与节点文本特征做余弦相似度,逐层取 max;
        不同点:对补零的二级节点按 manifest.l2_counts 做掩码。
        """
        vf = F.normalize(self.vf(visual_flat), dim=-1)
        l1_features = F.normalize(self._project_l1(dtype).to(dtype), dim=-1)
        sim1 = torch.matmul(vf, l1_features.transpose(0, 1))
        l1_idx = torch.argmax(sim1, dim=-1)

        unique_l1, inverse = torch.unique(l1_idx, sorted=True, return_inverse=True)
        l2_features = self._project_l2(unique_l1, dtype)
        l2_features = F.normalize(l2_features.to(dtype), dim=-1)
        l2_features = l2_features.index_select(0, inverse)  # [TB, L2max, D]
        sim2 = torch.einsum("tld,td->tl", l2_features, vf)

        if self.mask_padded_l2:
            counts = self.resources.l2_counts.index_select(0, l1_idx)
            positions = torch.arange(sim2.shape[1], device=sim2.device)
            valid = positions.unsqueeze(0) < counts.unsqueeze(1)
            sim2 = sim2.masked_fill(~valid, float("-inf"))
        l2_idx = torch.argmax(sim2, dim=-1)
        return sim1, l1_idx, sim2, l2_idx

    # ------------------------------------------------------------------
    # 对比损失
    # ------------------------------------------------------------------
    @staticmethod
    def _frame_mask(feat_len, temp, batch, device):
        """有效帧 mask,形状 (T*B,),与 logits 的 T*B 展平顺序一致。"""
        if feat_len is None:
            return torch.ones(temp * batch, dtype=torch.bool, device=device)
        lengths = feat_len.to(device).long().clamp(min=0, max=temp)
        mask = torch.arange(temp, device=device).unsqueeze(1) < lengths.unsqueeze(0)
        return mask.reshape(-1)

    def _contrastive_loss(self, logits, sim1, sim2, l1_idx, feat_len):
        """跨模态对比损失。

        l1 项与上游公开代码一致:伪标签取原始 logits 的 argmax,正样本来自
        ls_matrix,对 log_softmax(sim1) 求和。``paper``/``l1_l2`` 模式额外加入
        选中一级节点下的二级对比项(论文的逐层对比)。按有效帧求和,与上游
        的 reduction 一致;padding 帧不参与。
        """
        temp, batch, _ = logits.shape
        flat_logits = logits.reshape(temp * batch, -1)
        pseudo = torch.argmax(flat_logits, dim=-1)
        frame_mask = self._frame_mask(feat_len, temp, batch, logits.device)

        l1_pos = self.resources.ls.index_select(0, pseudo)
        logp1 = F.log_softmax(sim1.float(), dim=-1)
        loss = -(logp1 * l1_pos * frame_mask.unsqueeze(1)).sum()

        if self.cae_mode in ("paper", "l1_l2") and self.resources.ls_l2 is not None:
            l2_pos = self.resources.ls_l2[pseudo, l1_idx]  # [TB, L2max]
            logp2 = F.log_softmax(sim2.float(), dim=-1)
            counts = self.resources.l2_counts.index_select(0, l1_idx)
            positions = torch.arange(l2_pos.shape[1], device=logits.device)
            valid = positions.unsqueeze(0) < counts.unsqueeze(1)
            # padding 位置的 sim2 是 -inf,log_softmax 后仍是 -inf;
            # 若先与 0 相乘会得到 NaN,所以先把无效位置置 0 再乘隶属度。
            logp2 = logp2.masked_fill(~valid, 0.0)
            loss = loss - (logp2 * l2_pos * frame_mask.unsqueeze(1)).sum()

        return loss

    def forward(self, data):
        require(data, Keys.PREDICTIONS, Keys.SEQUENCE_LOGITS, Keys.FEAT_LEN,
                who="HSTAlignment")
        visual = data[Keys.PREDICTIONS]
        logits = data[Keys.SEQUENCE_LOGITS]
        feat_len = data[Keys.FEAT_LEN]
        if visual.dim() != 3 or logits.dim() != 3:
            raise ValueError(
                "HSTAlignment 需要 (T,B,C) 的 PREDICTIONS 与 (T,B,N) 的 "
                "SEQUENCE_LOGITS,收到 {} / {}".format(
                    tuple(visual.shape), tuple(logits.shape)))
        temp, batch, _ = visual.shape
        if logits.shape[0] != temp or logits.shape[1] != batch:
            raise ValueError(
                "PREDICTIONS {} 与 SEQUENCE_LOGITS {} 的 T/B 不一致"
                .format(tuple(visual.shape), tuple(logits.shape)))

        dtype = visual.dtype
        visual_flat = visual.reshape(temp * batch, visual.shape[-1])
        sim1, l1_idx, sim2, l2_idx = self._search(visual_flat, dtype)

        up_row = self.resources.up[l1_idx, l2_idx].to(dtype)  # [TB, N]
        flat_logits = logits.reshape(temp * batch, -1)
        if self.update_mode == "mul":
            if self.update_scale != 1.0:
                # 从 1 向 α/α² 插值;scale=0 时恒等为原始 logits。
                up_row = 1.0 + self.update_scale * (up_row - 1.0)
            updated = (flat_logits * up_row).reshape(temp, batch, -1)
        else:
            # 概率乘 W 等价于 logits 加 log(W);非成员 log(1)=0。
            bias = self.update_scale * torch.log(up_row)
            updated = (flat_logits + bias).reshape(temp, batch, -1)

        data[Keys.HST_ORIGINAL_LOGITS] = logits
        data[Keys.HST_UPDATED_LOGITS] = updated
        data[Keys.HST_L1_SIMILARITY] = sim1
        data[Keys.HST_L1_INDEX] = l1_idx
        data[Keys.HST_CAE_LOSS] = self._contrastive_loss(
            logits, sim1, sim2, l1_idx, feat_len)
        return {
            Keys.HST_ORIGINAL_LOGITS: logits,
            Keys.HST_UPDATED_LOGITS: updated,
            Keys.HST_L1_SIMILARITY: sim1,
            Keys.HST_L1_INDEX: l1_idx,
            Keys.HST_CAE_LOSS: data[Keys.HST_CAE_LOSS],
        }


class HSTLoss(nn.Module):
    """HST 损失:ConvCTC + SeqCTC + 序列蒸馏 + CAE。

    Args:
        loss_weights: 损失权重字典。
        use_updated_ctc: SeqCTC 是否使用树更新后的 logits(论文 Table IV 的
            “l_updated as CTC input”);默认 False,与上游公开代码一致。
    """

    def __init__(self, loss_weights, use_updated_ctc=False):
        super().__init__()
        self.loss_weights = loss_weights
        self.use_updated_ctc = bool(use_updated_ctc)
        self.ctc = CTCLoss()
        self.kd = SeqKD(T=8)

    def forward(self, data):
        required = [Keys.CONV_LOGITS, Keys.SEQUENCE_LOGITS, Keys.LABEL,
                    Keys.FEAT_LEN, Keys.LABEL_LGT]
        if "CAE" in self.loss_weights:
            required.append(Keys.HST_CAE_LOSS)
        require(data, *required, who="HSTLoss")

        seq_logits = data[Keys.SEQUENCE_LOGITS]
        if self.use_updated_ctc and Keys.HST_UPDATED_LOGITS in data:
            seq_logits = data[Keys.HST_UPDATED_LOGITS]

        loss = 0
        total_loss = {}
        for key, weight in self.loss_weights.items():
            if key == "ConvCTC":
                total_loss["ConvCTC"] = weight * self.ctc(data[Keys.CONV_LOGITS], data)
                loss += total_loss["ConvCTC"]
            elif key == "SeqCTC":
                total_loss["SeqCTC"] = weight * self.ctc(seq_logits, data)
                loss += total_loss["SeqCTC"]
            elif key == "Dist":
                total_loss["Dist"] = weight * self.kd(
                    data[Keys.CONV_LOGITS], data[Keys.SEQUENCE_LOGITS].detach(),
                    use_blank=False)
                loss += total_loss["Dist"]
            elif key == "CAE":
                total_loss["CAE"] = weight * data[Keys.HST_CAE_LOSS]
                loss += total_loss["CAE"]
        return {Keys.LOSS: loss, Keys.TOTAL_LOSS: total_loss}


class HSTDecoder(Decoder):
    """HST 解码器:按配置选择更新后的 logits 或原始 logits。"""

    def __init__(self, args, gloss_dict):
        super().__init__(args, gloss_dict)
        self.use_updated = bool(args.get("hst_decode_updated_logits", True))

    def __call__(self, data):
        require(data, Keys.SEQUENCE_LOGITS, Keys.FEAT_LEN, who="HSTDecoder")
        key = Keys.SEQUENCE_LOGITS
        if self.use_updated and Keys.HST_UPDATED_LOGITS in data:
            key = Keys.HST_UPDATED_LOGITS
        pred = self.decode(data[key], data[Keys.FEAT_LEN],
                           batch_first=False, probs=False)
        return {Keys.RECOGNIZED_SENTS: pred}


@register_model("hst")
def build_hst(args, gloss_dict, loss_weights):
    """构建 HST 模型。

    组装:CorrNet 空间/时序/分类积木 + HSTAlignment + HSTLoss + HSTDecoder。

    Args:
        args: 模型配置。
        gloss_dict: 词表。
        loss_weights: 损失权重(可含 CAE)。

    Returns:
        SignLanguageModel: HST 模型实例。
    """
    conv1d = CorrNeT_TemporalConv1D(args)
    classifier = Classifier(args)
    hidden_size = args.get("hidden_size", 1024)
    num_classes = args["num_classes"]

    if args.get("weight_norm", True):
        classifier.classifier = NormLinear(hidden_size, num_classes)
        conv1d.conv1d.fc = NormLinear(hidden_size, num_classes)
    else:
        classifier.classifier = nn.Linear(hidden_size, num_classes)
        conv1d.conv1d.fc = nn.Linear(hidden_size, num_classes)
    if args.get("share_classifier", True):
        conv1d.conv1d.fc = classifier.classifier

    return SignLanguageModel(
        spatial_module_container=Container([
            corrnet_resnet18(args)
        ]),
        temporal_module_container=Container([
            conv1d,
            BiLSTM(args),
            classifier,
            HSTAlignment(args, gloss_dict),
        ]),
        loss_module_container=Container([
            HSTLoss(loss_weights,
                    use_updated_ctc=args.get("hst_ctc_on_updated", False))
        ]),
        decoder=HSTDecoder(args, gloss_dict),
    )
