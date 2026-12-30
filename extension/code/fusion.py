"""五维分数的逐图融合。无文件名、类别先验、来源号、人工画面分类或跨测试图统计量。"""

import re
import numpy as np
from soil_io import normalize, centered, margin


def sigmoid(x):
    return 1 / (1 + np.exp(np.clip(-x, -80, 80)))


def softmax(a):
    u = np.exp(a - a.max(axis=1, keepdims=True))
    return u / u.sum(axis=1, keepdims=True)


def text_hits(text):
    patterns = [
        r"\b(?:chernozem|black (?:cotton )?(?:soil|earth)|tanah hitam)\b",
        r"\b(?:scoria|(?:volcanic )?cinders?|abu vulkanik)\b",
        r"\blaterit(?:e|es|ic|ik|is)?\b",
        r"\b(?:peat(?:land|lands|moss)?|(?:lahan|tanah|di|ditanah)?gambut)\b",
        r"\b(?:loess|yellow soil|tanah kuning)\b",
    ]
    return np.array([len(re.findall(p, text.lower())) for p in patterns])


def keyword_vote(hits):
    positive = hits > 0
    # No override from a list mentioning several categories.
    return 1.4 * positive * (positive.sum(axis=1, keepdims=True) == 1)


def category_similarity(vision, bank, key):
    return centered(vision @ normalize(bank[key].mean(axis=0)).T)


def topic_similarity(vision, bank):
    prompts = np.concatenate(
        [bank[k] for k in ("names", "terms", "landuse", "indtopic", "environ")]
    )
    return centered(
        np.einsum("nd,pcd->npc", vision, prompts, optimize=True).max(axis=1)
    )


def evidence(vision, bank):
    # Each prompt describes a broad type of image. Only pixels drive this gate.
    x = normalize(vision)
    m = x @ bank["types"].T
    a, b, c = [
        0.5 * (m[:, i : i + 4].max(axis=1) + m[:, 20 + i : 24 + i].max(axis=1))
        for i in (0, 4, 8)
    ]
    far = sigmoid((np.maximum(b, c) - a + 0.05) / 0.008)[:, None]
    document = sigmoid((c - np.maximum(a, b)) / 0.006)[:, None]
    return dict(
        far=far,
        document=document,
        texture=category_similarity(x, bank, "detail"),
        nouns=category_similarity(x, bank, "names"),
        topic=topic_similarity(x, bank),
    )


def assemble(v3, similarity, aux, ev):
    local = 0.8 * normalize(v3) + 0.2 * ev["texture"]
    # One half reflects visual layout, the other reflects distance to course examples.
    w = 0.5 * (ev["far"] + sigmoid((0.91 - similarity) / 0.01)[:, None])
    context = 0.6 * ev["topic"] + 0.24 * ev["nouns"] + 0.16 * aux
    no_aux = 0.6 * ev["topic"] + 0.4 * ev["nouns"]
    raw = (1 - w) * local + w * context
    return dict(
        near=local,
        context=context,
        weight=w,
        raw=raw,
        no_aux=(1 - w) * local + w * no_aux,
    )


def document_weight(raw, ev):
    # Skip the expensive model when its coefficient would be smaller than 0.1.
    coef = 0.65 * ev["document"] * sigmoid((0.35 - margin(raw)[:, None]) / 0.08)
    return np.where(coef >= 0.1, coef, 0.0)


def combine(raw, ocr, lm, amount):
    return (1 - amount) * (raw + ocr) + amount * centered(softmax(lm / 3))


def score(pack, bank=None):
    """课堂包保留逐图相似度和画面系数，可跳过大模型的视觉编码。"""
    ev = (
        evidence(pack["vision"], bank)
        if bank is not None
        else {
            key: pack[key] for key in ("far", "document", "texture", "nouns", "topic")
        }
    )
    base = assemble(pack["v3"], pack["similarity"], pack["aux"], ev)
    vote = keyword_vote(pack["hits"])
    amount = document_weight(base["raw"], ev)
    lm = pack["vl"]
    scores = {
        "V3": pack["v3"],
        "close": base["near"],
        "no_aux": base["no_aux"],
        "visual": base["raw"],
        "compact": base["raw"] + vote,
        "no_ocr": combine(base["raw"], 0.0, lm, amount),
        "V4": combine(base["raw"], vote, lm, amount),
    }
    details = dict(
        context_weight=base["weight"].ravel(),
        doc_weight=amount.ravel(),
        ocr_match=(vote > 0).any(axis=1).astype(int),
    )
    return scores, details
