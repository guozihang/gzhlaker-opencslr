# -*- encoding: utf-8 -*-
"""HST 离线资源的校验与加载。

资源由 ``script/build_hst_resources.py`` 独立生成,包含:

    l1.pt          [L1, T*D]  一级节点文本特征
    l2.pt          [L1, L2max, T*D] 二级节点文本特征(不足 L2max 补零)
    up_matrix.pt   [L1, L2max, N] 层次更新系数矩阵(blank 行保持 1)
    ls_matrix.pt   [N, L1]  gloss → 一级节点隶属度(按词归一化)
    ls_l2_matrix.pt[N, L1, L2max] gloss → 二级节点隶属度(按 (词, 一级节点) 归一化)
    manifest.json  形状/dtype/词表 hash/聚类参数/来源说明

本模块只做纯数据校验,不依赖模型,供模型与资源构建脚本共用。
"""

import hashlib
import json
import os

import torch


def compute_gloss_hash(gloss_dict):
    """计算词表的稳定哈希(按 gloss 索引排序,忽略词频)。

    Args:
        gloss_dict: OpenCSLR 的 gloss 字典 ``{gloss: [index, ...]}``。

    Returns:
        str: 64 位十六进制 SHA256。
    """
    pairs = sorted((int(value[0]), str(gloss)) for gloss, value in gloss_dict.items())
    payload = json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_hst_resources(resource_dir, num_classes, max_text_len, text_dim,
                       gloss_hash=None, require_l2_loss=False):
    """加载并校验 HST 资源。

    Args:
        resource_dir: 资源目录(含 manifest.json 与各 .pt 文件)。
        num_classes: 当前模型类别数(词表大小 + blank)。
        max_text_len: 文本 token 数(与模型配置一致)。
        text_dim: 文本特征维度(与模型配置一致)。
        gloss_hash: 可选词表哈希;提供时与 manifest 比对。
        require_l2_loss: 是否要求 ``ls_l2_matrix.pt`` 存在(逐层对比损失需要)。

    Returns:
        dict: ``{"manifest": dict, "l1": Tensor, "l2": Tensor,
        "up": Tensor, "ls": Tensor, "ls_l2": Tensor 或 None}``。

    Raises:
        FileNotFoundError: 资源缺失。
        ValueError: 形状/dtype/词表 hash 不兼容。
    """
    resource_dir = os.fspath(resource_dir)
    manifest_path = os.path.join(resource_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(
            "HST 资源清单不存在: {}。请先运行 script/build_hst_resources.py。"
            .format(manifest_path))
    with open(manifest_path, "r", encoding="utf-8") as reader:
        manifest = json.load(reader)

    def _load(name, required=True):
        path = os.path.join(resource_dir, name)
        if not os.path.isfile(path):
            if required:
                raise FileNotFoundError("HST 资源缺失: {}".format(path))
            return None
        tensor = torch.load(path, map_location="cpu")
        if not torch.is_tensor(tensor):
            raise ValueError("HST 资源 {} 不是 Tensor: {}".format(name, type(tensor)))
        return tensor

    l1 = _load("l1.pt")
    l2 = _load("l2.pt")
    up = _load("up_matrix.pt")
    ls = _load("ls_matrix.pt")
    ls_l2 = _load("ls_l2_matrix.pt", required=require_l2_loss)

    feature_dim = int(max_text_len) * int(text_dim)
    l1_nodes = l1.shape[0]
    l2_max = l2.shape[1]

    checks = [
        ("l1", l1, (l1_nodes, feature_dim)),
        ("l2", l2, (l1_nodes, l2_max, feature_dim)),
        ("up_matrix", up, (l1_nodes, l2_max, num_classes)),
        ("ls_matrix", ls, (num_classes, l1_nodes)),
    ]
    if ls_l2 is not None:
        checks.append(("ls_l2_matrix", ls_l2, (num_classes, l1_nodes, l2_max)))
    for name, tensor, expected in checks:
        if tuple(tensor.shape) != tuple(expected):
            raise ValueError(
                "HST 资源 {} 形状不匹配: 期望 {}, 实际 {}"
                .format(name, tuple(expected), tuple(tensor.shape)))

    manifest_classes = manifest.get("num_classes")
    if manifest_classes is not None and int(manifest_classes) != int(num_classes):
        raise ValueError(
            "HST 资源与当前词表类别数不一致: manifest={}, 模型={}"
            .format(manifest_classes, num_classes))
    if gloss_hash is not None:
        manifest_hash = manifest.get("gloss_hash")
        if manifest_hash and manifest_hash != gloss_hash:
            raise ValueError(
                "HST 资源与当前 gloss_dict 不匹配: manifest_hash={}, 当前={}。"
                "请用当前词表重新生成资源。".format(manifest_hash, gloss_hash))
    if int(manifest.get("max_text_len", max_text_len)) != int(max_text_len):
        raise ValueError(
            "HST 资源 max_text_len={} 与模型配置 {} 不一致"
            .format(manifest.get("max_text_len"), max_text_len))
    if int(manifest.get("text_dim", text_dim)) != int(text_dim):
        raise ValueError(
            "HST 资源 text_dim={} 与模型配置 {} 不一致"
            .format(manifest.get("text_dim"), text_dim))

    l2_counts = manifest.get("l2_counts")
    if l2_counts is None:
        l2_counts = [l2_max] * l1_nodes
    if len(l2_counts) != l1_nodes:
        raise ValueError("HST 资源 manifest.l2_counts 长度与 l1 节点数不一致")
    if any(int(count) <= 0 for count in l2_counts):
        raise ValueError(
            "HST 资源 manifest.l2_counts 必须全部 >=1,否则该一级节点的"
            "二级相似度全为 -inf")

    return {
        "manifest": manifest,
        "l1": l1,
        "l2": l2,
        "up": up,
        "ls": ls,
        "ls_l2": ls_l2,
        "l2_counts": torch.tensor(l2_counts, dtype=torch.long),
    }
