# -*- coding: utf-8 -*-
"""解码器回归测试。

重点覆盖 CTC 折叠语义：历史评估管线(C++ ctcdecode)在 beam/max 解码后都会做一次
groupby 折叠,把被 blank 隔开的相同 gloss(A blank A)也合并为单个 A。当前内置的
纯 Python ctcdecode 移植版输出路径本身可能保留这类重复 token,因此解码器必须保留
同样的 groupby 折叠,否则解码结果会多出大量重复 gloss(insertion),WER 明显偏高
(Phoenix2014 TLP 实测 dev 20.4 -> 25.3)。

用法(在有 torch 的环境):
    cd core
    python tests/test_decoder.py
"""
import torch

import models  # noqa: F401  先初始化 models,避免 modules -> models 的循环导入
from modules.decoders.decoder import Decoder

# blank=0, A=1, B=2
GLOSS_DICT = {"A": [1, 10], "B": [2, 5]}
NUM_CLASSES = 3


def _decoder(mode):
    return Decoder({"num_classes": NUM_CLASSES, "decode_mode": mode}, GLOSS_DICT)


def _make_logits(indices, num_classes=NUM_CLASSES, boost=10.0):
    """按给定的类别索引序列构造 one-hot(logit 形式)logits,形状 (1, T, N)。"""
    logits = torch.zeros(1, len(indices), num_classes)
    for t, idx in enumerate(indices):
        logits[0, t, idx] = boost
    return logits


def _words(result):
    return [word for word, _ in result[0]]


def _assert_no_adjacent_duplicates(words):
    assert all(a != b for a, b in zip(words, words[1:])), words


def test_max_decode_collapses_blank_separated_duplicates():
    """MAX 解码 [A, blank, A] 折叠为 [A](与历史评估管线一致)。"""
    decode = _decoder("max")
    logits = _make_logits([1, 0, 1])
    result = decode.MaxDecode(logits, torch.tensor([3]))
    assert _words(result) == ["A"], result[0]
    print(f"[OK] MaxDecode blank-separated collapse: {_words(result)}")


def test_max_decode_collapses_adjacent_duplicates_and_blanks():
    """相邻重复 token 在折叠阶段合并,blank 被剔除,长度裁剪生效。"""
    decode = _decoder("max")
    # 有效长度 5:[A, A, B, B, A];第 6 帧的 B 在有效长度外,应被忽略
    logits = _make_logits([1, 1, 2, 2, 1, 2])
    result = decode.MaxDecode(logits, torch.tensor([5]))
    assert _words(result) == ["A", "B", "A"], result[0]
    print(f"[OK] MaxDecode collapse/trim: {_words(result)}")


def test_max_decode_all_blank():
    """全 blank 序列解码为空,不抛异常。"""
    decode = _decoder("max")
    result = decode.MaxDecode(_make_logits([0, 0, 0]), torch.tensor([3]))
    assert result[0] == [], result[0]
    print("[OK] MaxDecode all blank -> empty")


def test_beam_search_no_adjacent_duplicates():
    """BEAM 解码结果不得包含相邻重复 gloss,否则会产生大量多余 insertion。"""
    decode = _decoder("beam")
    logits = torch.full((1, 3, NUM_CLASSES), -10.0)
    logits[0, 0, 1] = 10.0   # A
    logits[0, 1, 0] = 10.0   # blank
    logits[0, 2, 1] = 10.0   # A
    result = decode.BeamSearch(logits, torch.tensor([3]), probs=False)
    _assert_no_adjacent_duplicates(_words(result))
    print(f"[OK] BeamSearch collapse: {_words(result)}")


def test_beam_search_unique_labels_preserved():
    """不同 gloss 的序列(A, B)不会被折叠。"""
    decode = _decoder("beam")
    result = decode.BeamSearch(_make_logits([1, 0, 2]), torch.tensor([3]), probs=False)
    assert _words(result) == ["A", "B"], result[0]
    print(f"[OK] BeamSearch distinct labels: {_words(result)}")


def test_decode_batch_first_false():
    """decode(batch_first=False) 接受 (T, B, N) 布局。"""
    decode = _decoder("max")
    logits = _make_logits([1, 0, 2]).permute(1, 0, 2)  # (T, B, N)
    result = decode.decode(logits, torch.tensor([3]), batch_first=False)
    assert _words(result) == ["A", "B"], result[0]
    print(f"[OK] decode batch_first=False: {_words(result)}")


if __name__ == "__main__":
    test_max_decode_collapses_blank_separated_duplicates()
    test_max_decode_collapses_adjacent_duplicates_and_blanks()
    test_max_decode_all_blank()
    test_beam_search_no_adjacent_duplicates()
    test_beam_search_unique_labels_preserved()
    test_decode_batch_first_false()
    print("\nAll decoder tests passed.")
