"""从冻结的像素特征拟合分类器。该模块不依赖 torch，样本 ID 仅用于核对行序。"""

import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "protocol"
CACHE = ROOT / "cache"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
NAMES = ["Black Soil", "Cinder Soil", "Laterite Soil", "Peat Soil", "Yellow Soil"]
ZH = ["黑土", "煤渣土", "红土", "泥炭土", "黄土"]
SHORT = "BCLPY"
# DINOv3 ViT 的 forward_head(..., pre_logits=True) 与末层空间均值相同，计两份权重。
GROUPS = {
    "color": {"hist": 1.0},
    "sig": {"css_emb": 1 / 3, "css_m83mean": 1 / 3, "css_lastmean": 1 / 3},
    "vit": {"sd3_m83mean": 1 / 3, "sd3_lastmean": 2 / 3},
    "conv": {"dinocn_emb": 1.0},
}
BLOCKS = tuple(key for parts in GROUPS.values() for key in parts)
PAIRS = list(combinations(range(5), 2))
SIGN = np.eye(5)[[a for a, b in PAIRS]] - np.eye(5)[[b for a, b in PAIRS]]
DEFAULT = (0.5, 3.0, 0.55)


def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    data = list(data)
    if not data:
        raise ValueError(f"empty table {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def dump(path, data):
    Path(path).write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1.0e-12)


def select(feats, idx):
    return {k: v[idx] for k, v in feats.items()}


def load_features(cache, manifest):
    with np.load(cache, allow_pickle=False) as a:
        if a["ids"].tolist() != [r["id"] for r in manifest]:
            raise ValueError(f"{cache} 与清单次序不符")
        feats = {key: a[key].astype(np.float64) for key in a.files if key != "ids"}
    check(feats)
    return feats


def check(feats):
    for k in BLOCKS:
        x = feats[k]
        if x.ndim != 2 or x.shape[0] != len(feats["hist"]) or not np.isfinite(x).all():
            raise ValueError(k)


def factors(color=0.5, branches=("sig", "vit", "conv")):
    if not (0 <= color <= 1) or (not branches and color != 1):
        raise ValueError("weight")
    mix = {"color": color}
    for branch in branches:
        mix[branch] = (1 - color) / len(branches)
    weights = {k: mix.get(g, 0) * s for g, d in GROUPS.items() for k, s in d.items()}
    return np.sqrt([weights[k] for k in BLOCKS])


def design(feats, means, coefficients):
    """先按训练均值逐块中心化，再缩放为给定的内积权重。"""
    parts = []
    for k, c in zip(BLOCKS, coefficients):
        u = feats[k] - means[k]
        parts.append(c * u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1.0e-5))
    return np.concatenate(parts, axis=1)


def lang_score(feats, text):
    # 行均值和 L2 归一化消去 SigLIP 公共偏置和正温度。
    q = feats["css_emb"] @ text.T
    return unit(q - q.mean(axis=1, keepdims=True))


def pack(svc, x):
    """将线性核的对偶解还原为 10 个超平面，部署时无需训练图或 pickle。"""
    spans = np.cumsum(np.r_[0, svc.n_support_])
    sv = x[svc.support_]
    result = []
    for i, j in PAIRS:
        a = slice(spans[i], spans[i + 1])
        b = slice(spans[j], spans[j + 1])
        result.append(svc.dual_coef_[j - 1, a] @ sv[a] + svc.dual_coef_[i, b] @ sv[b])
    return np.stack(result)


def fit(feats, y, text, params=DEFAULT, branches=("sig", "vit", "conv")):
    color, C, alpha = params
    if set(y.tolist()) != set(range(5)):
        raise ValueError("训练折要包含全部五个类别")
    means = {k: feats[k].mean(0) for k in BLOCKS}
    fac = factors(color, branches)
    x = design(feats, means, fac)
    gram = x @ x.T
    svc = SVC(C=C, kernel="precomputed", decision_function_shape="ovo").fit(gram, y)
    W = pack(svc, x)
    b = svc.intercept_.copy()
    np.testing.assert_allclose(x @ W.T + b, svc.decision_function(gram), atol=1.0e-9, rtol=1.0e-10)
    return dict(
        **means,
        W=W,
        b=b,
        scale=fac,
        alpha=np.array(alpha),
        text=text,
        n_support=svc.n_support_,
        n=np.array(len(y)),
    )


def predict(model, feats, parts=False):
    # 只读取 BLOCKS 中的数值，不读图名、文件大小或标签。
    x = design(feats, model, model["scale"])
    margins = x @ model["W"].T + model["b"]
    u = unit(np.tanh(3 * margins) @ SIGN)
    t = lang_score(feats, model["text"])
    z = u + model["alpha"] * t
    if parts:
        return z, u, t, margins
    return z


def load_model(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def predict_rows(meta, z, folds=None):
    """分数是相对证据，未经概率校准。"""
    out = []
    for j, (r, s) in enumerate(zip(meta, z, strict=True)):
        a, b = np.argsort(-s, kind="stable")[:2]
        true = NAMES.index(r["category"])
        o = {
            "id": r["id"],
            "true": ZH[true],
            "predicted": ZH[a],
            "correct": int(a == true),
            "runner_up": ZH[b],
            "gap": float(s[a] - s[b]),
            **{"score_" + k: float(v) for k, v in zip(SHORT, s)},
        }
        if folds is not None:
            o.update(fold=int(folds[j]))
        if "scored" in r:
            o.update(scored=int(r["scored"]), group=r["group"])
        out.append(o)
    return out
