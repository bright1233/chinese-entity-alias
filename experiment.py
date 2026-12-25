"""Chinese entity-alias resolution: which similarity merges the same entity?

316 mentions of 52 fictional entities. All mention pairs are scored by
each method; a pair is positive iff both mentions belong to the same
entity. Sweep thresholds, report pairwise precision/recall/F1.

Methods:
  exact     normalized string equality (strip space/punctuation)
  edit      Levenshtein similarity  1 - dist/max_len
  bigram    character-bigram Jaccard
  pinyin    pinyin similarity (full pinyin edit sim, initials match)
  vector    bge-small-zh-v1.5 cosine on raw mention (fastembed, ONNX CPU)
  strip_exact  equality after affix stripping (city prefix, suffix)
  combo     affix stripping, then IDF-weighted bigram Jaccard
            (downweights generic morphemes like 智能/科技/大学) + pinyin,
            plus abbreviation-containment signal
  combo_vec   combo + bge vector on stripped text (ablation)
  combo_nopinyin  combo without pinyin (ablation)
"""
import json
import math
import os
import re
from collections import Counter
from itertools import combinations

import numpy as np
from pypinyin import lazy_pinyin

SUFFIXES = ["科技有限公司", "有限公司", "科技", "集团", "公司", "教授", "博士", "老师"]
CITIES = ["深圳", "北京", "上海", "杭州", "南京", "苏州", "成都", "武汉",
          "西安", "广州", "天津", "厦门", "宁波", "长沙", "重庆", "合肥", "济南", "福州"]


def normalize(s: str) -> str:
    return re.sub(r"[\s·・\-_（）()\[\],，。]", "", s).lower()


def strip_affixes(s: str) -> str:
    s = normalize(s)
    for c in CITIES:
        if s.startswith(c) and len(s) > len(c) + 1:
            s = s[len(c):]
            break
    changed = True
    while changed:
        changed = False
        for suf in SUFFIXES:
            if s.endswith(suf) and len(s) > len(suf) + 1:
                s = s[:-len(suf)]
                changed = True
    return s


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def edit_sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return 1 - levenshtein(a, b) / max(len(a), len(b))


def bigrams(s: str) -> set:
    return {s[i:i + 2] for i in range(len(s) - 1)} or {s}


def jaccard(A: set, B: set) -> float:
    return len(A & B) / len(A | B)


def weighted_jaccard(A: set, B: set, w: dict) -> float:
    inter = sum(w.get(x, 1.0) for x in A & B)
    union = sum(w.get(x, 1.0) for x in A | B)
    return inter / union if union else 0.0


def to_pinyin(s: str) -> str:
    return s if s.isascii() else "".join(lazy_pinyin(s))


def to_initials(s: str) -> str:
    if s.isascii():
        parts = s.split()
        # spaced full pinyin "li jianguo" -> initials "ljg" pattern per syllable
        return "".join(p[0] for p in parts) if len(parts) > 1 else s
    return "".join(p[0] for p in lazy_pinyin(s))


def pinyin_sim(pa, pb, ia, ib) -> float:
    sim = edit_sim(pa, pb)
    if ia == ib and len(ia) >= 2:
        sim = max(sim, 0.92)  # initials match: strong but not conclusive
    return sim


def containment(a: str, b: str) -> float:
    """Abbreviation signal: short form's chars appear in order in long form."""
    if not a or not b or a.isascii() or b.isascii():
        return 0.0
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    if len(short) < 2:
        return 0.0
    it = iter(long)
    if all(ch in it for ch in short):  # subsequence
        return len(short) / len(long) if short != long else 1.0
    return 0.0


def main():
    data = json.load(open("dataset.json"))
    mentions = data["mentions"]
    texts = [m["text"] for m in mentions]
    norm = [normalize(t) for t in texts]
    stripped = [strip_affixes(t) for t in texts]
    py = [to_pinyin(s) for s in norm]
    ini = [to_initials(t.lower()) if t.isascii() else to_initials(s) for t, s in zip(texts, norm)]
    py_s = [to_pinyin(s) for s in stripped]
    ini_s = [to_initials(t.lower()) if t.isascii() else to_initials(s) for t, s in zip(texts, stripped)]
    bg = [bigrams(s) for s in norm]
    bg_s = [bigrams(s) for s in stripped]

    # IDF over stripped-mention bigrams: generic morphemes get low weight
    df = Counter()
    for s in bg_s:
        df.update(s)
    n = len(texts)
    idf = {g: math.log(1 + n / (1 + c)) for g, c in df.items()}

    from fastembed import TextEmbedding
    cache = os.environ.get("FASTEMBED_CACHE_PATH")
    model = TextEmbedding("BAAI/bge-small-zh-v1.5", cache_dir=cache) if cache \
        else TextEmbedding("BAAI/bge-small-zh-v1.5")
    emb = np.array(list(model.embed(texts + stripped)), dtype=np.float64)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    cos_raw = emb[:n] @ emb[:n].T
    cos_stripped = emb[n:] @ emb[n:].T

    pairs = list(combinations(range(n), 2))
    labels = np.array([mentions[i]["entity"] == mentions[j]["entity"] for i, j in pairs])
    print(f"{n} mentions, {len(pairs)} pairs, {labels.sum()} positive ({labels.mean():.2%})")

    scores = {k: np.zeros(len(pairs)) for k in
              ["exact", "edit", "bigram", "pinyin", "vector", "combo", "combo_vec", "combo_nopinyin", "strip_exact"]}
    for idx, (i, j) in enumerate(pairs):
        scores["exact"][idx] = 1.0 if norm[i] == norm[j] else 0.0
        scores["edit"][idx] = edit_sim(norm[i], norm[j])
        scores["bigram"][idx] = jaccard(bg[i], bg[j])
        scores["pinyin"][idx] = pinyin_sim(py[i], py[j], ini[i], ini[j])
        scores["vector"][idx] = cos_raw[i, j]
        sa, sb = stripped[i], stripped[j]
        wj = weighted_jaccard(bg_s[i], bg_s[j], idf)
        ps = pinyin_sim(py_s[i], py_s[j], ini_s[i], ini_s[j])
        cont = 0.85 * containment(sa, sb) + 0.15 * ps
        scores["strip_exact"][idx] = 1.0 if sa == sb and len(sa) >= 2 else 0.0
        if sa == sb and len(sa) >= 2:
            scores["combo"][idx] = scores["combo_vec"][idx] = \
                scores["combo_nopinyin"][idx] = 0.99
        else:
            scores["combo_vec"][idx] = max(
                0.40 * wj + 0.30 * ps + 0.30 * max(cos_stripped[i, j], 0.0), cont)
            scores["combo"][idx] = max(0.55 * wj + 0.45 * ps, cont)
            scores["combo_nopinyin"][idx] = max(
                0.55 * wj + 0.45 * max(cos_stripped[i, j], 0.0), cont)

    thresholds = [round(0.10 + 0.05 * k, 2) for k in range(19)]  # 0.10..1.00
    results = {}
    for name, sc in scores.items():
        sweep = []
        for t in thresholds:
            pred = sc >= t
            tp = int((pred & labels).sum())
            fp = int((pred & ~labels).sum())
            fn = int((~pred & labels).sum())
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * p * r / (p + r) if p + r else 0.0
            sweep.append({"threshold": t, "precision": round(p, 4),
                          "recall": round(r, 4), "f1": round(f1, 4),
                          "tp": tp, "fp": fp, "fn": fn})
        best = max(sweep, key=lambda x: x["f1"])
        results[name] = {"best": best, "sweep": sweep}
        print(f"{name:7s} best F1={best['f1']:.3f} @t={best['threshold']:.2f} "
              f"P={best['precision']:.3f} R={best['recall']:.3f} "
              f"(tp={best['tp']} fp={best['fp']} fn={best['fn']})")

    breakdown = {}
    for name in ["bigram", "pinyin", "vector", "combo"]:
        t = results[name]["best"]["threshold"]
        per = {}
        for idx, (i, j) in enumerate(pairs):
            if not labels[idx]:
                continue
            key = "-".join(sorted([mentions[i]["variant"], mentions[j]["variant"]]))
            hit, tot = per.get(key, (0, 0))
            per[key] = (hit + int(scores[name][idx] >= t), tot + 1)
        breakdown[name] = {k: {"recall": round(h / m, 3), "n": m}
                           for k, (h, m) in sorted(per.items())}

    t = results["combo"]["best"]["threshold"]
    fp_examples, fn_examples = [], []
    for idx, (i, j) in enumerate(pairs):
        if scores["combo"][idx] >= t and not labels[idx] and len(fp_examples) < 8:
            fp_examples.append([texts[i], texts[j], round(float(scores["combo"][idx]), 3)])
        if scores["combo"][idx] < t and labels[idx] and len(fn_examples) < 8:
            fn_examples.append([texts[i], texts[j], round(float(scores["combo"][idx]), 3)])

    json.dump({"pairs": len(pairs), "positives": int(labels.sum()),
               "results": results, "variant_breakdown": breakdown,
               "combo_fp_examples": fp_examples, "combo_fn_examples": fn_examples},
              open("results.json", "w"), ensure_ascii=False, indent=1)
    print("\ncombo FP examples:", fp_examples[:5])
    print("combo FN examples:", fn_examples[:5])


if __name__ == "__main__":
    main()
