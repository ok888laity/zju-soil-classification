"""两套视图共用的分类器。兼容离线 NumPy 特征，只从输入照片的向量给出分数。"""

from itertools import product
import numpy as np
from scipy.special import expit
from sklearn.svm import SVC
from layout import MODELS3
from soil_model import BLOCKS, SIGN, factors, pack, unit, lang_score

KEYS = BLOCKS[:-1]  # 颜色、SigLIP 2 和 DINOv3 ViT。丢弃 ConvNeXt。
BRANCHES = ("sig", "vit")
LIGHT = ("dark", "bright", "warm", "cool")
TRAIN = ("original",) + LIGHT + ("gray",)
DEFAULT3 = (6.0, 0.70, 0.75, 0.50)
CANDIDATES = [
    (tau, a, t, h)
    for tau, a in product((3.0, 6.0), (0.55, 0.70))
    for t, h in ((None, 0.0), (0.5, 0.0), (0.5, 0.5), (0.75, 0.0), (0.75, 0.5))
]


def concat(values, keys=KEYS):
    fs = list(values)
    return {k: np.concatenate([f[k] for f in fs], axis=0) for k in keys}


def take(x, ix):
    return {k: x[k][ix] for k in KEYS}


def matrix(x, model, prefix):
    """每个数值块按该头自己训练图的均值中心化，不拟合测试图统计量。"""
    cols = []
    for name, c in zip(KEYS, model[prefix + "scale"], strict=True):
        d = x[name] - model[prefix + name]
        cols.append(c * d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-5))
    return np.hstack(cols)


def head(x, labels, color, prefix, model):
    for k in KEYS:
        model[prefix + k] = x[k].mean(0)
    model[prefix + "scale"] = factors(color, BRANCHES)[:-1]
    u = matrix(x, model, prefix)
    gram = u @ u.T
    clf = SVC(kernel="precomputed", C=3.0, decision_function_shape="ovo").fit(
        gram, labels
    )
    model[prefix + "W"] = pack(clf, u)
    model[prefix + "b"] = clf.intercept_.copy()
    model[prefix + "support"] = clf.n_support_
    np.testing.assert_allclose(
        u @ model[prefix + "W"].T + model[prefix + "b"],
        clf.decision_function(gram),
        atol=1e-9,
    )
    return u


def fit3(bank, y, tr, text):
    """所有原图及变体均用相同 tr 取行。二元调节器的目标仅为是否经过增益变换。"""
    tr = np.asarray(tr, dtype=int)
    if tr.ndim != 1 or np.any(tr < 0) or np.any(tr >= len(y)):
        raise ValueError("训练折包含无效的样本索引")
    if len(np.unique(tr)) != len(tr) or set(y[tr]) != set(range(5)):
        raise ValueError("训练折须覆盖五类且原图索引不得重复")
    m = dict(
        n=np.array(len(tr)),
        text=np.array(text),
        config=np.array(DEFAULT3),
        version=np.array(3),
    )
    one = take(bank["original"], tr)
    mix = concat([one] + [take(bank[k], tr) for k in LIGHT])
    head(one, y[tr], 0.50, "normal_", m)
    u = head(mix, np.tile(y[tr], 1 + len(LIGHT)), 0.50, "mixed_", m)
    head(take(bank["gray"], tr), y[tr], 0.15, "gray_", m)
    h = one["hist"].shape[1]
    v = u[:, h:] * np.sqrt(2.0)
    targets = np.repeat([0] + [1] * len(LIGHT), len(tr))
    kernel = v @ v.T
    gate = SVC(C=3.0, kernel="precomputed", class_weight="balanced").fit(
        kernel, targets
    )
    m["gate_W"] = (gate.dual_coef_ @ v[gate.support_])[0]
    m["gate_b"] = gate.intercept_[0]
    np.testing.assert_allclose(
        v @ m["gate_W"] + m["gate_b"], gate.decision_function(kernel), atol=1e-9
    )
    return m


def load3(path=None):
    with np.load(path or (MODELS3 / "all.npz"), allow_pickle=False) as z:
        m = {k: z[k] for k in z.files}
    if int(m["version"]) != 3 or not all(np.isfinite(v).all() for v in m.values()):
        raise ValueError("分类器文件有误")
    return m


def margins3(m, x):
    """连续输出。灰度支路的触发只看当前照片全图饱和度直方图的首桶。"""
    n = len(x["hist"])
    for k in KEYS:
        if x[k].shape != (n, len(m["normal_" + k])) or not np.isfinite(x[k]).all():
            raise ValueError(f"特征无效 {k}")
    a = matrix(x, m, "normal_")
    b = matrix(x, m, "mixed_")
    c = matrix(x, m, "gray_")
    return dict(
        raw=a @ m["normal_W"].T + m["normal_b"],
        alt=b @ m["mixed_W"].T + m["mixed_b"],
        mono=c @ m["gray_W"].T + m["gray_b"],
        shift=b[:, x["hist"].shape[1] :] * np.sqrt(2.0) @ m["gate_W"] + m["gate_b"],
        lang=lang_score(x, m["text"]),
        gray=(x["hist"][:, 4 * 24] >= 1.0 - 1.0e-12),
    )


def gap(z):
    v = np.sort(z, axis=1)
    return v[:, -1] - v[:, -2]


def combine(raw, config=DEFAULT3, parts=False):
    tau, alpha, center, adjust = config

    def score(key, k, p):
        return unit(np.tanh(k * raw[key]) @ SIGN) + p * raw["lang"]

    normal = score("raw", tau, alpha)
    mixed = score("alt", tau, alpha)
    mono = score("mono", 3.0, 0.25)
    w = (
        np.zeros(len(normal))
        if center is None
        else expit(2 * (raw["shift"] - center + adjust * (gap(mixed) - gap(normal))))
    )
    z_color = normal + w[:, None] * (mixed - normal)
    z = np.where(raw["gray"][:, None], mono, z_color)
    if not np.isfinite(z).all():
        raise ValueError("输出含非有限数值")
    if parts:
        return dict(
            z=z,
            a=normal,
            b=mixed,
            g=mono,
            w=w,
            gray=raw["gray"],
            r=raw["shift"],
            color=z_color,
        )
    return z


def predict3(m, x, parts=False):
    return combine(margins3(m, x), tuple(m["config"]), parts)


def reference_bank(features):
    """离线照片相似度提醒。仅使用训练图，不参与预测，不拦截任何照片。"""
    u = unit(features["css_emb"])
    sim = u @ u.T
    np.fill_diagonal(sim, -np.inf)
    threshold = float(np.quantile(sim.max(1), 0.05))
    return dict(references=u, cutoff=np.array(threshold))


def similarity(bank, features):
    q = unit(features["css_emb"]) @ bank["references"].T
    mx = q.max(1)
    return mx, mx < bank["cutoff"]
