#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""构建 HST 离线资源（独立实现，不复制上游代码）。

输入：
  - OpenCSLR 的 gloss_dict.npy；
  - 每个 gloss 的 4~5 条子动作描述（JSONL/CSV），或 ``--fallback`` 生成
    仅用于 smoke/单元测试的确定性模板描述。

输出（``--output-dir``）：
  l1.pt / l2.pt / up_matrix.pt / ls_matrix.pt / ls_l2_matrix.pt / manifest.json

流程：TF-IDF + 两层 KMeans 建树 → BERT 离线编码节点文本 → 生成更新/隶属度矩阵。
训练与推理阶段只读这些文件，不再联网、不调用 LLM。

示例：
  # 自有描述（推荐，JSONL，每行一个 gloss）
  python script/build_hst_resources.py --dataset phoenix2014 \
      --descriptions path/to/descriptions.jsonl \
      --output-dir core/resources/hst/phoenix2014

  # 仅用于 smoke/单测的确定性 fallback（不可用于论文指标）
  python script/build_hst_resources.py --dataset phoenix2014 --fallback \
      --output-dir work_dir/hst_resources/phoenix2014_fallback
"""

import argparse
import csv
import glob
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORE_ROOT = os.path.join(REPO_ROOT, "core")
if CORE_ROOT not in sys.path:
    sys.path.insert(0, CORE_ROOT)

from utils.hst_resources import compute_gloss_hash  # noqa: E402


# ---------------------------------------------------------------------------
# 词表与描述
# ---------------------------------------------------------------------------
def load_gloss_dict(args):
    if args.gloss_dict:
        path = args.gloss_dict
    else:
        path = os.path.join(CORE_ROOT, "preprocess", args.dataset, "gloss_dict.npy")
    if not os.path.isfile(path):
        raise FileNotFoundError("gloss_dict 不存在: {}".format(path))
    gloss_dict = np.load(path, allow_pickle=True).item()
    # gloss_dict 的 value[0] 是 1-based 标签索引(0=blank);HST 资源统一使用
    # 0-based 的 gloss 序号(word_index),矩阵列 = 序号 + 1。
    index_to_gloss = {}
    for gloss, value in gloss_dict.items():
        ordinal = int(value[0]) - 1
        if ordinal < 0:
            raise ValueError("gloss 标签索引非法: {} -> {}".format(gloss, value[0]))
        index_to_gloss[ordinal] = str(gloss)
    expected = set(range(len(gloss_dict)))
    if set(index_to_gloss) != expected:
        raise ValueError(
            "gloss_dict 索引不是连续的 0..N-1: 缺少 {}".format(
                sorted(expected - set(index_to_gloss))[:10]))
    return path, gloss_dict, index_to_gloss


def _fallback_sentences(gloss):
    return [
        "Move the hand to form the sign for {}.".format(gloss),
        "Hold the hand shape that represents {}.".format(gloss),
        "Complete the motion for {} with the dominant hand.".format(gloss),
        "Return the hand to the rest position after {}.".format(gloss),
    ]


def load_descriptions(args, index_to_gloss):
    """返回 {word_index: [sentence, ...]} 与来源标记。"""
    if args.fallback:
        descriptions = {
            index: _fallback_sentences(gloss)
            for index, gloss in index_to_gloss.items()
        }
        return descriptions, "fallback-template", (
            "确定性模板描述,仅用于 smoke/单元测试,不得用于论文指标")

    path = args.descriptions
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(
            "需要 --descriptions 或 --fallback;描述文件不存在: {}".format(path))

    descriptions = {}
    if path.lower().endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as reader:
            for line_no, line in enumerate(reader, 1):
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if "sentences" in item:
                    sentences = [str(s).strip() for s in item["sentences"] if str(s).strip()]
                else:
                    sentence = str(item.get("sentence", "")).strip()
                    sentences = [sentence] if sentence else []
                if not sentences:
                    continue
                if "word_index" in item and item["word_index"] is not None:
                    index = int(item["word_index"])
                else:
                    gloss = str(item["gloss"])
                    index = _gloss_to_index(gloss, index_to_gloss)
                descriptions.setdefault(index, []).extend(sentences)
    elif path.lower().endswith(".csv"):
        with open(path, "r", encoding="utf-8-sig", newline="") as reader:
            for row in csv.DictReader(reader):
                sentence = (row.get("sentence") or "").strip()
                if not sentence:
                    continue
                if row.get("word_index") not in (None, ""):
                    index = int(row["word_index"])
                elif row.get("gloss"):
                    index = _gloss_to_index(row["gloss"].strip(), index_to_gloss)
                else:
                    raise ValueError("CSV 需要 word_index 或 gloss 列")
                descriptions.setdefault(index, []).append(sentence)
    else:
        raise ValueError("描述文件只支持 .jsonl / .csv: {}".format(path))
    return descriptions, path, ""


def _gloss_to_index(gloss, index_to_gloss):
    for index, name in index_to_gloss.items():
        if name == gloss:
            return index
    raise ValueError("描述中的 gloss 不在词表中: {!r}".format(gloss))


def validate_descriptions(descriptions, index_to_gloss, allow_missing):
    missing = sorted(set(index_to_gloss) - set(descriptions))
    extra = sorted(set(descriptions) - set(index_to_gloss))
    if extra:
        raise ValueError("描述包含词表外索引: {}".format(extra[:10]))
    if missing:
        if not allow_missing:
            raise ValueError(
                "以下 gloss 缺少描述（{} 个，前 10 个: {}）。"
                "补全描述或加 --allow-missing 仅做冒烟。"
                .format(len(missing), [index_to_gloss[i] for i in missing[:10]]))
        print("警告: {} 个 gloss 缺少描述,对应节点/矩阵行为空".format(len(missing)))
    for index in index_to_gloss:
        sentences = descriptions.get(index, [])
        descriptions[index] = sentences


# ---------------------------------------------------------------------------
# 聚类
# ---------------------------------------------------------------------------
def build_tree(descriptions, index_to_gloss, args):
    entries = []  # (sentence, word_index)
    for index in sorted(descriptions):
        for sentence in descriptions[index]:
            entries.append((sentence, index))
    if not entries:
        raise ValueError("没有可用描述")
    sentences = [item[0] for item in entries]

    l1_k = min(int(args.l1_clusters), len(sentences))
    vectorizer = TfidfVectorizer(analyzer=args.tfidf_analyzer)
    matrix = vectorizer.fit_transform(sentences)
    l1_model = KMeans(n_clusters=l1_k, random_state=args.seed, n_init=10)
    l1_labels = l1_model.fit_predict(matrix)

    l1_to_indices = {}
    for entry_idx, label in enumerate(l1_labels):
        l1_to_indices.setdefault(int(label), []).append(entry_idx)

    l2_labels = np.zeros(len(entries), dtype=np.int64)
    l2_counts = []
    for l1_idx in range(l1_k):
        member_idx = l1_to_indices.get(l1_idx, [])
        if not member_idx:
            l2_counts.append(0)
            continue
        sub_sentences = [sentences[i] for i in member_idx]
        n_l2 = min(max(1, len(sub_sentences) // 10 + 1), len(sub_sentences))
        if args.max_l2_clusters and args.max_l2_clusters > 0:
            n_l2 = min(n_l2, int(args.max_l2_clusters))
        sub_vectorizer = TfidfVectorizer(analyzer=args.tfidf_analyzer)
        sub_matrix = sub_vectorizer.fit_transform(sub_sentences)
        sub_model = KMeans(n_clusters=n_l2, random_state=args.seed, n_init=10)
        sub_labels = sub_model.fit_predict(sub_matrix)
        for local_pos, entry_idx in enumerate(member_idx):
            l2_labels[entry_idx] = int(sub_labels[local_pos])
        l2_counts.append(int(n_l2))

    l2_max = max(l2_counts) if l2_counts else 1
    return {
        "entries": entries,
        "l1_labels": l1_labels,
        "l2_labels": l2_labels,
        "l2_counts": l2_counts,
        "l2_max": l2_max,
        "l1_k": l1_k,
    }


# ---------------------------------------------------------------------------
# BERT 离线编码
# ---------------------------------------------------------------------------
def resolve_text_encoder(name_or_path, max_text_len):
    """返回 (tokenizer, model, hidden_size, 说明)。仅使用本地缓存,不联网。"""
    from transformers import AutoConfig, AutoTokenizer, BertModel

    path = name_or_path
    if not os.path.isdir(path):
        cache_root = os.path.expanduser("~/.cache/huggingface/hub")
        cache_name = "models--" + name_or_path.replace("/", "--")
        candidates = sorted(glob.glob(os.path.join(
            cache_root, cache_name, "snapshots", "*")))
        if not candidates:
            raise FileNotFoundError(
                "找不到本地文本编码器 {}；请用 --text-encoder 指定包含 "
                "config.json/tokenizer 的本地目录（当前环境不联网）".format(name_or_path))
        path = candidates[-1]

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    model = BertModel(config)
    safetensors_path = os.path.join(path, "model.safetensors")
    pytorch_path = os.path.join(path, "pytorch_model.bin")
    if os.path.isfile(pytorch_path):
        from transformers import BertModel as _BertModel
        model = _BertModel.from_pretrained(path, local_files_only=True)
    elif os.path.isfile(safetensors_path):
        from safetensors.torch import load_file
        raw = load_file(safetensors_path)
        converted = {}
        for key, value in raw.items():
            if not key.startswith("bert."):
                continue
            new_key = key[len("bert."):].replace(".gamma", ".weight").replace(".beta", ".bias")
            converted[new_key] = value
        missing, unexpected = model.load_state_dict(converted, strict=False)
        fatal_missing = [k for k in missing if k != "embeddings.position_ids"]
        if fatal_missing or unexpected:
            raise RuntimeError(
                "BERT 权重加载不完整: missing={}, unexpected={}"
                .format(fatal_missing[:5], list(unexpected)[:5]))
    else:
        raise FileNotFoundError("本地文本编码器缺少 model.safetensors / pytorch_model.bin: {}".format(path))

    model.eval()
    hidden = int(config.hidden_size)
    if hidden != 768:
        raise ValueError("当前实现假定 BERT hidden=768,实际 {}".format(hidden))
    return tokenizer, model, hidden, path


@torch.no_grad()
def encode_node_texts(tokenizer, model, sentences_list, max_text_len, device, batch_size):
    """每个节点: 对有效 token 做逐位置 attention-mask 平均,保持 77×768 契约。

    BERT 在 padding 位置的输出不是 0,直接 ``hidden.mean(0)`` 会把 padding
    混进节点文本特征。这里按 attention_mask 只累加有效 token,再除以每个
    位置的句子计数;某个位置在所有句子里都无效时输出 0。
    """
    outputs = []
    for sentences in sentences_list:
        if not sentences:
            outputs.append(torch.zeros(max_text_len * model.config.hidden_size, dtype=torch.half))
            continue
        summed = None
        counts = None
        for start in range(0, len(sentences), batch_size):
            batch = sentences[start:start + batch_size]
            tokens = tokenizer(
                batch, padding="max_length", max_length=max_text_len,
                truncation=True, return_tensors="pt").to(device)
            hidden = model(tokens.input_ids, attention_mask=tokens.attention_mask)[0]
            mask = tokens.attention_mask.unsqueeze(-1).to(hidden.dtype)
            if summed is None:
                summed = torch.zeros(max_text_len, hidden.shape[-1],
                                     dtype=hidden.dtype, device=hidden.device)
                counts = torch.zeros(max_text_len, 1, dtype=hidden.dtype,
                                     device=hidden.device)
            summed = summed + (hidden * mask).sum(dim=0)        # [T, D]
            counts = counts + mask.sum(dim=0)                   # [T, 1]
        node_feature = summed / counts.clamp(min=1.0)           # [T, D]
        outputs.append(node_feature.reshape(-1).half().cpu())
    return outputs


# ---------------------------------------------------------------------------
# 矩阵
# ---------------------------------------------------------------------------
def build_matrices(tree, index_to_gloss, num_classes, alpha):
    entries = tree["entries"]
    l1_labels = tree["l1_labels"]
    l2_labels = tree["l2_labels"]
    l2_counts = tree["l2_counts"]
    l1_k = tree["l1_k"]
    l2_max = tree["l2_max"]

    up = torch.ones(l1_k, l2_max, num_classes, dtype=torch.float32)
    ls = torch.zeros(num_classes, l1_k, dtype=torch.float32)
    ls_l2 = torch.zeros(num_classes, l1_k, l2_max, dtype=torch.float32)

    # 收集每个节点包含的 gloss 索引
    l1_words = [set() for _ in range(l1_k)]
    l2_words = [[set() for _ in range(l2_max)] for _ in range(l1_k)]
    for entry_idx, (_, word_index) in enumerate(entries):
        l1_idx = int(l1_labels[entry_idx])
        l2_idx = int(l2_labels[entry_idx])
        l1_words[l1_idx].add(word_index)
        l2_words[l1_idx][l2_idx].add(word_index)

    for l1_idx in range(l1_k):
        for word_index in l1_words[l1_idx]:
            up[l1_idx, :, word_index + 1] = alpha
            ls[word_index + 1, l1_idx] = 1.0
        for l2_idx in range(l2_counts[l1_idx]):
            for word_index in l2_words[l1_idx][l2_idx]:
                up[l1_idx, l2_idx, word_index + 1] = alpha * alpha
                ls_l2[word_index + 1, l1_idx, l2_idx] = 1.0

    # ls: 每个 gloss 在所属一级节点间归一化;blank 行保持 0
    row_sum = ls.sum(dim=1, keepdim=True)
    row_sum[row_sum == 0] = 1.0
    ls = ls / row_sum

    # ls_l2: 每个 (gloss, 一级节点) 在二级节点间归一化
    l2_sum = ls_l2.sum(dim=2, keepdim=True)
    l2_sum[l2_sum == 0] = 1.0
    ls_l2 = ls_l2 / l2_sum
    return up, ls, ls_l2


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as reader:
        for chunk in iter(lambda: reader.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Build HST offline resources")
    parser.add_argument("--dataset", default="phoenix2014",
                        help="phoenix2014 / phoenix2014-T / CSL-Daily")
    parser.add_argument("--gloss-dict", default=None, help="覆盖 gloss_dict.npy 路径")
    parser.add_argument("--descriptions", default=None, help="描述文件 .jsonl/.csv")
    parser.add_argument("--fallback", action="store_true",
                        help="生成确定性模板描述（仅 smoke/测试）")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--l1-clusters", type=int, default=100)
    parser.add_argument("--max-l2-clusters", type=int, default=0,
                        help="单一一级节点下二级节点数上限;0=不限(上游行为)")
    parser.add_argument("--alpha", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-text-len", type=int, default=77)
    parser.add_argument("--text-encoder", default="bert-base-uncased")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--encode-batch-size", type=int, default=32)
    parser.add_argument("--tfidf-analyzer", default="word",
                        choices=["word", "char", "char_wb"])
    parser.add_argument("--allow-missing", action="store_true",
                        help="允许部分 gloss 无描述（仅冒烟）")
    args = parser.parse_args()

    gloss_path, gloss_dict, index_to_gloss = load_gloss_dict(args)
    descriptions, source, warning = load_descriptions(args, index_to_gloss)
    validate_descriptions(descriptions, index_to_gloss, args.allow_missing)

    tree = build_tree(descriptions, index_to_gloss, args)
    print("树: l1={} l2_max={} 描述={}".format(
        tree["l1_k"], tree["l2_max"], len(tree["entries"])))

    tokenizer, model, hidden, encoder_path = resolve_text_encoder(
        args.text_encoder, args.max_text_len)
    device = torch.device(args.device)
    model.to(device)

    entries = tree["entries"]
    l1_sentences = [[] for _ in range(tree["l1_k"])]
    l2_sentences = [[[] for _ in range(tree["l2_max"])] for _ in range(tree["l1_k"])]
    for entry_idx, (sentence, _) in enumerate(entries):
        l1_idx = int(tree["l1_labels"][entry_idx])
        l2_idx = int(tree["l2_labels"][entry_idx])
        l1_sentences[l1_idx].append(sentence)
        l2_sentences[l1_idx][l2_idx].append(sentence)

    print("编码一级节点文本...")
    l1_features = encode_node_texts(
        tokenizer, model, l1_sentences, args.max_text_len, device,
        args.encode_batch_size)
    l1_tensor = torch.stack(l1_features, dim=0)  # [L1, T*D]

    print("编码二级节点文本...")
    l2_tensor = torch.zeros(
        tree["l1_k"], tree["l2_max"], l1_tensor.shape[1], dtype=torch.half)
    for l1_idx in range(tree["l1_k"]):
        valid = tree["l2_counts"][l1_idx]
        if valid == 0:
            continue
        features = encode_node_texts(
            tokenizer, model, l2_sentences[l1_idx][:valid], args.max_text_len,
            device, args.encode_batch_size)
        l2_tensor[l1_idx, :valid] = torch.stack(features, dim=0)

    num_classes = len(gloss_dict) + 1
    up, ls, ls_l2 = build_matrices(tree, index_to_gloss, num_classes, args.alpha)

    os.makedirs(args.output_dir, exist_ok=True)
    files = {
        "l1.pt": l1_tensor,
        "l2.pt": l2_tensor,
        "up_matrix.pt": up,
        "ls_matrix.pt": ls,
        "ls_l2_matrix.pt": ls_l2,
    }
    for name, tensor in files.items():
        torch.save(tensor, os.path.join(args.output_dir, name))

    manifest = {
        "dataset": args.dataset,
        "gloss_dict": os.path.abspath(gloss_path),
        "gloss_hash": compute_gloss_hash(gloss_dict),
        "num_classes": num_classes,
        "l1_nodes": int(tree["l1_k"]),
        "l2_max": int(tree["l2_max"]),
        "l2_counts": [int(v) for v in tree["l2_counts"]],
        "max_text_len": int(args.max_text_len),
        "text_dim": int(hidden),
        "text_encoder": "bert-base-uncased",
        "text_encoder_path": encoder_path,
        "description_source": source,
        "description_warning": warning,
        "alpha": float(args.alpha),
        "seed": int(args.seed),
        "l1_clusters": int(args.l1_clusters),
        "tfidf_analyzer": args.tfidf_analyzer,
        "clustering": "tfidf_kmeans_l1_100_l2_size_div10_plus1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "shapes": {name: list(tensor.shape) for name, tensor in files.items()},
        "dtypes": {name: str(tensor.dtype) for name, tensor in files.items()},
        "files": {name: sha256_file(os.path.join(args.output_dir, name))
                  for name in files},
    }
    with open(os.path.join(args.output_dir, "manifest.json"), "w", encoding="utf-8") as writer:
        json.dump(manifest, writer, indent=2, ensure_ascii=False)
    print("资源已写入: {}".format(args.output_dir))
    print(json.dumps({k: manifest[k] for k in
                      ("dataset", "l1_nodes", "l2_max", "num_classes",
                       "description_source", "gloss_hash")}, indent=2))


if __name__ == "__main__":
    main()
