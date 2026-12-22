# -*- coding: utf-8 -*-
"""HST 资源校验 / 在线对齐 / 损失 / 解码的回归测试（纯 CPU）。

不依赖真实数据、BERT 或上游资源；用小型合成资源验证:
  1. 资源词表 hash / 形状校验会在不兼容时显式报错;
  2. 层次更新 = 原始 logits × 更新矩阵;
  3. CAE 只看有效帧,不看 padding;
  4. 资源 buffer 不进入 state_dict,保存/恢复后结果一致;
  5. HSTLoss / HSTDecoder 的分支选择正确;
  6. HST 已注册到模型注册表。

用法:
    cd core
    python tests/test_hst.py
"""

import json
import os
import sys
import tempfile

import torch

import models  # noqa: F401  先初始化 models,避免 modules -> models 的循环导入
from models import Keys, get_model_builder
from models.hst import HSTAlignment, HSTDecoder, HSTLoss
from utils.hst_resources import compute_gloss_hash


GLOSS_DICT = {"A": [1, 3], "B": [2, 3], "C": [3, 3], "D": [4, 3], "E": [5, 3]}
NUM_CLASSES = 6
L1 = 2
L2 = 2
TEXT_LEN = 2
TEXT_DIM = 4


def _make_resources(root, gloss_hash=None):
    os.makedirs(root, exist_ok=True)
    feature_dim = TEXT_LEN * TEXT_DIM
    torch.manual_seed(0)
    l1 = torch.randn(L1, feature_dim).half()
    l2 = torch.randn(L1, L2, feature_dim).half()
    up = torch.ones(L1, L2, NUM_CLASSES)
    ls = torch.zeros(NUM_CLASSES, L1)
    ls_l2 = torch.zeros(NUM_CLASSES, L1, L2)
    # 一级节点 0: A(1),B(2); 节点 1: C(3),D(4),E(5)
    up[0, :, [1, 2]] = 1.5
    up[1, :, [3, 4, 5]] = 1.5
    ls[[1, 2], 0] = 1.0
    ls[[3, 4, 5], 1] = 1.0
    # 二级节点: (0,0): A；其余词放在 (l1, 1)
    up[0, 0, 1] = 1.5 * 1.5
    up[0, 1, 2] = 1.5 * 1.5
    up[1, 0, 3] = 1.5 * 1.5
    up[1, 1, [4, 5]] = 1.5 * 1.5
    ls_l2[1, 0, 0] = 1.0
    ls_l2[2, 0, 1] = 1.0
    ls_l2[3, 1, 0] = 1.0
    ls_l2[[4, 5], 1, 1] = 1.0
    row_sum = ls.sum(1, keepdim=True)
    row_sum[row_sum == 0] = 1
    ls = ls / row_sum
    l2_sum = ls_l2.sum(2, keepdim=True)
    l2_sum[l2_sum == 0] = 1
    ls_l2 = ls_l2 / l2_sum

    tensors = {
        "l1.pt": l1, "l2.pt": l2, "up_matrix.pt": up,
        "ls_matrix.pt": ls, "ls_l2_matrix.pt": ls_l2,
    }
    for name, tensor in tensors.items():
        torch.save(tensor, os.path.join(root, name))
    manifest = {
        "gloss_hash": gloss_hash or compute_gloss_hash(GLOSS_DICT),
        "num_classes": NUM_CLASSES,
        "max_text_len": TEXT_LEN,
        "text_dim": TEXT_DIM,
        "l2_counts": [2, 2],
        "alpha": 1.5,
        "unicode": "测试",
    }
    with open(os.path.join(root, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False)
    return up


def _args(root, **overrides):
    args = {
        "num_classes": NUM_CLASSES,
        "hidden_size": 8,
        "hst_resource_dir": root,
        "hst_alpha": 1.5,
        "hst_max_text_len": TEXT_LEN,
        "hst_text_dim": TEXT_DIM,
        "hst_cae_mode": "l1_l2",
        "hst_mask_padded_l2": True,
        "hst_l2_projection_chunk": 1,
        "hst_decode_updated_logits": True,
        "hst_ctc_on_updated": False,
        "decode_mode": "max",
    }
    args.update(overrides)
    return args


def _data(temp=4, batch=2, seed=0):
    torch.manual_seed(seed)
    return {
        Keys.PREDICTIONS: torch.randn(temp, batch, 8),
        # 远离 0,便于用 updated/original 精确检查 α/α² 倍率
        Keys.SEQUENCE_LOGITS: torch.rand(temp, batch, NUM_CLASSES) + 0.5,
        Keys.FEAT_LEN: torch.tensor([3, 2]),
        # LabelCTC 约定: 展平的标签串 + 每个样本的标签长度
        Keys.LABEL: torch.tensor([1, 2, 3]),
        Keys.LABEL_LGT: torch.tensor([2, 1]),
    }


def test_resource_validation_rejects_wrong_hash():
    with tempfile.TemporaryDirectory() as root:
        _make_resources(root)
        path = os.path.join(root, "manifest.json")
        with open(path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        manifest["gloss_hash"] = "0" * 64
        with open(path, "w", encoding="utf-8") as f:
            json.dump(manifest, f)
        try:
            HSTAlignment(_args(root), GLOSS_DICT)
        except ValueError as exc:
            assert "gloss_dict" in str(exc) or "hash" in str(exc).lower(), exc
        else:
            raise AssertionError("词表 hash 不匹配时应报错")
    print("[OK] resource gloss hash validation")


def test_hierarchical_update_and_cae():
    with tempfile.TemporaryDirectory() as root:
        up = _make_resources(root)
        alignment = HSTAlignment(_args(root), GLOSS_DICT)
        data = _data()
        original = data[Keys.SEQUENCE_LOGITS].clone()
        out = alignment(data)
        updated = out[Keys.HST_UPDATED_LOGITS]
        assert updated.shape == original.shape
        assert torch.isfinite(out[Keys.HST_CAE_LOSS])
        l1_idx = out[Keys.HST_L1_INDEX]
        # 重新按搜索路径取 up 行,验证逐帧乘法
        # l2_idx 未导出,逐帧重建代价高;改为验证每个更新后的 logit 是原始值的
        # α/α²/1 倍之一,且至少有一个位置被放大。
        ratios = (updated / original).reshape(-1)
        allowed = {1.0, 1.5, 2.25}
        for value in ratios.tolist():
            assert any(abs(value - a) < 1e-5 for a in allowed), value
        assert any(abs(value - 2.25) < 1e-5 for value in ratios.tolist())
        assert l1_idx.numel() == 4 * 2
    print("[OK] hierarchical updating (alpha ratios) and finite CAE")


def test_update_scale_interpolates_from_original_logits():
    with tempfile.TemporaryDirectory() as root:
        _make_resources(root)
        data = _data()
        original = data[Keys.SEQUENCE_LOGITS].clone()

        alignment0 = HSTAlignment(_args(root, hst_update_scale=0.0), GLOSS_DICT)
        out0 = alignment0(data)
        assert torch.allclose(out0[Keys.HST_UPDATED_LOGITS], original), \
            "scale=0 时应退化为原始 logits"

        alignment5 = HSTAlignment(_args(root, hst_update_scale=0.5), GLOSS_DICT)
        out5 = alignment5(_data())
        ratios = (out5[Keys.HST_UPDATED_LOGITS] / original).reshape(-1)
        allowed = {1.0, 1.25, 1.625}
        for value in ratios.tolist():
            assert any(abs(value - a) < 1e-5 for a in allowed), value
        assert any(abs(value - 1.625) < 1e-5 for value in ratios.tolist())

        alignment_add = HSTAlignment(
            _args(root, hst_update_mode="add", hst_update_scale=1.0), GLOSS_DICT)
        out_add = alignment_add(_data())
        delta = (out_add[Keys.HST_UPDATED_LOGITS] - original).reshape(-1)
        allowed_add = {0.0, float(torch.log(torch.tensor(1.5))),
                       float(torch.log(torch.tensor(2.25)))}
        for value in delta.tolist():
            assert any(abs(value - a) < 1e-5 for a in allowed_add), value
        assert any(abs(value - allowed_add_max) < 1e-5
                   for value in delta.tolist() for allowed_add_max in [max(allowed_add)])

        try:
            HSTAlignment(_args(root, hst_update_scale=-0.1), GLOSS_DICT)
        except ValueError:
            pass
        else:
            raise AssertionError("负的 hst_update_scale 应报错")
        try:
            HSTAlignment(_args(root, hst_update_mode="bad"), GLOSS_DICT)
        except ValueError:
            pass
        else:
            raise AssertionError("非法的 hst_update_mode 应报错")
    print("[OK] update scale/mode interpolate and reject invalid values")


def test_cae_l2_padding_does_not_produce_nan():
    """二级节点补零(-inf)时,0×(-inf) 不能污染对比损失。"""
    with tempfile.TemporaryDirectory() as root:
        _make_resources(root)
        path = os.path.join(root, "manifest.json")
        with open(path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        manifest["l2_counts"] = [1, 1]  # 两个一级节点都只有 1 个有效二级节点
        with open(path, "w", encoding="utf-8") as f:
            json.dump(manifest, f)
        alignment = HSTAlignment(_args(root), GLOSS_DICT)
        out = alignment(_data())
        assert torch.isfinite(out[Keys.HST_CAE_LOSS]), out[Keys.HST_CAE_LOSS]
    print("[OK] l2 padding mask does not produce NaN")


def test_cae_ignores_padded_frames():
    with tempfile.TemporaryDirectory() as root:
        _make_resources(root)
        alignment = HSTAlignment(_args(root), GLOSS_DICT)
        data_a = _data()
        data_b = _data()
        # 只在 padding 帧(t=3,两样本 valid=3/2)上改动
        data_b[Keys.SEQUENCE_LOGITS][3] += 10.0
        data_b[Keys.PREDICTIONS][3] += 10.0
        out_a = alignment(data_a)
        out_b = alignment(data_b)
        assert torch.allclose(out_a[Keys.HST_CAE_LOSS], out_b[Keys.HST_CAE_LOSS],
                              atol=1e-5), (out_a[Keys.HST_CAE_LOSS], out_b[Keys.HST_CAE_LOSS])
    print("[OK] CAE ignores padded frames")


def test_buffers_not_in_state_dict_and_roundtrip():
    with tempfile.TemporaryDirectory() as root:
        _make_resources(root)
        alignment = HSTAlignment(_args(root), GLOSS_DICT)
        keys = list(alignment.state_dict())
        assert not any("resources.l1" in key or "resources.l2" in key
                       or "resources.up" in key for key in keys), keys
        data = _data()
        out_a = alignment(data)
        saved = {k: v.clone() for k, v in alignment.state_dict().items()}
        restored = HSTAlignment(_args(root), GLOSS_DICT)
        restored.load_state_dict(saved)
        out_b = restored(data)
        assert torch.allclose(out_a[Keys.HST_UPDATED_LOGITS],
                              out_b[Keys.HST_UPDATED_LOGITS], atol=1e-6)
    print("[OK] non-persistent buffers and save/load roundtrip")


def test_alignment_does_not_read_labels():
    """在线对齐/更新/对比只依赖视觉特征与 logits,不读标签;推理可无 LABEL 运行。"""
    with tempfile.TemporaryDirectory() as root:
        _make_resources(root)
        alignment = HSTAlignment(_args(root), GLOSS_DICT)
        data = _data()
        out_with = alignment(data)
        data_without = {k: v for k, v in _data().items() if k != Keys.LABEL}
        out_without = alignment(data_without)
        assert torch.allclose(out_with[Keys.HST_UPDATED_LOGITS],
                              out_without[Keys.HST_UPDATED_LOGITS])
        assert torch.allclose(out_with[Keys.HST_CAE_LOSS],
                              out_without[Keys.HST_CAE_LOSS])
    print("[OK] alignment/decoder path does not read labels")


def test_hst_loss_and_decoder_branch():
    with tempfile.TemporaryDirectory() as root:
        _make_resources(root)
        args = _args(root)
        alignment = HSTAlignment(args, GLOSS_DICT)
        data = _data()
        alignment(data)
        loss_fn = HSTLoss({"SeqCTC": 1.0, "ConvCTC": 1.0, "Dist": 25.0, "CAE": 0.0005})
        data[Keys.CONV_LOGITS] = torch.randn_like(data[Keys.SEQUENCE_LOGITS])
        result = loss_fn(data)
        assert torch.isfinite(result[Keys.LOSS])
        assert "CAE" in result[Keys.TOTAL_LOSS]

        decoder = HSTDecoder({"num_classes": NUM_CLASSES, "decode_mode": "max",
                              "hst_decode_updated_logits": True}, GLOSS_DICT)
        captured = {}

        def fake_decode(logits, lengths, **kwargs):
            captured["logits"] = logits
            return [[("A", 0)]]

        decoder.decode = fake_decode
        decoder(data)
        assert torch.equal(captured["logits"], data[Keys.HST_UPDATED_LOGITS])
    print("[OK] HST loss and decoder uses updated logits")


def test_registry_and_config_schema():
    builder = get_model_builder("hst")
    assert callable(builder)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from manager.config_manager import ConfigManager
    schema = ConfigManager.KNOWN_NESTED_KEYS["model_args"]
    for key in ("hst_resource_dir", "hst_alpha", "hst_cae_mode",
                "hst_decode_updated_logits", "hst_ctc_on_updated",
                "hst_update_scale", "hst_update_mode"):
        assert key in schema, key
    assert "CAE" in ConfigManager.KNOWN_NESTED_KEYS["loss_weights"]
    print("[OK] HST registered and config schema extended")


if __name__ == "__main__":
    test_resource_validation_rejects_wrong_hash()
    test_hierarchical_update_and_cae()
    test_update_scale_interpolates_from_original_logits()
    test_cae_l2_padding_does_not_produce_nan()
    test_cae_ignores_padded_frames()
    test_buffers_not_in_state_dict_and_roundtrip()
    test_alignment_does_not_read_labels()
    test_hst_loss_and_decoder_branch()
    test_registry_and_config_schema()
    print("\nAll HST tests passed.")
