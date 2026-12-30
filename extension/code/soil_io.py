"""V4 的目录与表格读写。分类器仅接收像素产生的数组。"""

from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
PROTOCOL = ROOT / "protocol"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
NAMES = ["黑土", "煤渣土", "红土", "泥炭土", "黄土"]
CODES = "BCLPY"
DEV = ("course", "external", "fresh", "proxy", "unseen")


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, records, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = list(records)
    if not records and not fields:
        raise ValueError(f"空表应指定列名 {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or records[0].keys())
        w.writeheader()
        w.writerows(records)


def data(path, ids=None):
    with np.load(path, allow_pickle=False) as f:
        a = {k: f[k] for k in f.files}
    if ids is not None:
        np.testing.assert_array_equal(a.pop("ids"), ids)
    for k, v in a.items():
        if np.issubdtype(v.dtype, np.number) and not np.all(np.isfinite(v)):
            raise ValueError(f"{path} 的 {k} 有无效数值")
    return a


def normalize(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def centered(x):
    return normalize(x - x.mean(axis=1, keepdims=True))


def margin(x):
    t = np.sort(centered(x), axis=1)
    return t[:, -1] - t[:, -2]


def labels(records):
    return np.array([CODES.index(q["code"]) for q in records], dtype=int)
