# -*- coding: utf-8 -*-
"""解码器回归测试。

重点覆盖 CTC 折叠语义:连续相同 gloss 之间若隔有 blank,折叠后必须保留两个,
不能再做一次 groupby(会把重复 gloss 合并成一个,直接虚高 WER)。

用法(在有 torch 的环境):
    cd core
    python tests/test_decoder.py
"""
import torch

from models.modules.decoder import Decode

# blank=0, A=1, B=2
GLOSS_DICT = {"A": [1, 10], "B": [2, 5]}
NUM_CLASSES = 3


def _make_logits(indices, num_classes=NUM_CLASSES, boost=10.0):
    """按给定的类别索引序列构造 one-hot(logit 形式)logits,形状 (1, T, N)。"""
    logits = torch.zeros(1, len(indices), num_classes)
    for t, idx in enumerate(indices):
        logits[0, t, idx] = boost
    return logits


def test_max_decode_keeps_repeated_gloss():
    """MAX 解码 [A, blank, A] 应得到 [A, A],而不是被二次折叠成 [A]。"""
    decode = Decode(GLOSS_DICT, NUM_CLASSES, "max")
    logits = _make_logits([1, 0, 1])
    result = decode.MaxDecode(logits, torch.tensor([3]))
    assert [word for word, _ in result[0]] == ["A", "A"], result[0]
    print(f"[OK] MaxDecode repeated gloss: {[w for w, _ in result[0]]}")


def test_max_decode_collapses_adjacent_duplicates_and_blanks():
    """相邻重复 token 在折叠阶段合并,blank 被剔除,长度裁剪生效。"""
    decode = Decode(GLOSS_DICT, NUM_CLASSES, "max")
    # 有效长度 5:[A, A, B, B, A];第 6 帧的 B 在有效长度外,应被忽略
    logits = _make_logits([1, 1, 2, 2, 1, 2])
    result = decode.MaxDecode(logits, torch.tensor([5]))
    assert [word for word, _ in result[0]] == ["A", "B", "A"], result[0]
    print(f"[OK] MaxDecode collapse/trim: {[w for w, _ in result[0]]}")


def test_max_decode_all_blank():
    """全 blank 序列解码为空,不抛异常。"""
    decode = Decode(GLOSS_DICT, NUM_CLASSES, "max")
    result = decode.MaxDecode(_make_logits([0, 0, 0]), torch.tensor([3]))
    assert result[0] == [], result[0]
    print("[OK] MaxDecode all blank -> empty")


def test_beam_search_keeps_repeated_gloss():
    """BEAM 解码同样不能让 [A, blank, A] 塌缩成 [A]。"""
    decode = Decode(GLOSS_DICT, NUM_CLASSES, "beam")
    logits = torch.full((1, 3, NUM_CLASSES), -10.0)
    logits[0, 0, 1] = 10.0   # A
    logits[0, 1, 0] = 10.0   # blank
    logits[0, 2, 1] = 10.0   # A
    result = decode.BeamSearch(logits, torch.tensor([3]), probs=False)
    assert [word for word, _ in result[0]] == ["A", "A"], result[0]
    print(f"[OK] BeamSearch repeated gloss: {[w for w, _ in result[0]]}")


def test_decode_batch_first_false():
    """decode(batch_first=False) 接受 (T, B, N) 布局。"""
    decode = Decode(GLOSS_DICT, NUM_CLASSES, "max")
    logits = _make_logits([1, 0, 2]).permute(1, 0, 2)  # (T, B, N)
    result = decode.decode(logits, torch.tensor([3]), batch_first=False)
    assert [word for word, _ in result[0]] == ["A", "B"], result[0]
    print(f"[OK] decode batch_first=False: {[w for w, _ in result[0]]}")


if __name__ == "__main__":
    test_max_decode_keeps_repeated_gloss()
    test_max_decode_collapses_adjacent_duplicates_and_blanks()
    test_max_decode_all_blank()
    test_beam_search_keeps_repeated_gloss()
    test_decode_batch_first_false()
    print("\nAll decoder tests passed.")
