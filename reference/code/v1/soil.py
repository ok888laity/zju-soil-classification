"""土壤分类共用函数。编号沿用 Kaggle 文件名，卷积通道从 0 开始编号。"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import subprocess
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
NAMES = ["Black Soil", "Cinder Soil", "Laterite Soil", "Peat Soil", "Yellow Soil"]
CN = ["黑土", "煤渣土", "红土", "泥炭土", "黄土"]
SHORT = ["B", "C", "L", "P", "Y"]
SIZE, SEED, K = 96, 42, 5
ARCHIVE = ROOT / "data" / "soil-types.zip"
DATA_URL = "https://api.kaggle.com/v1/datasets/download/prasanshasatpathy/soil-types?datasetVersionNumber=1"
SHA256 = "c57ed2e898449cbd5bf13659f9a84abb4ea6e972ba236686c84673698c0c1139"
# 先核对文件摘要和 SIFT 几何匹配，再目检。每组按原文件数字较小者计分。
# 键=附加图片编号，值=代表图编号。完整名单见 protocol/manifest.csv。
ALIASES = {
    "L06": "L02",
    "L10": "L08",
    "L11": "L09",
    "L20": "L07",
    "L24": "L01",
    "Y09": "Y08",
    "Y18": "Y13",
}


def write_rows(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def download(url, dest, digest):
    """只接受指定版本的文件。支持提前将原压缩包放在指定位置。"""
    dest = Path(dest)
    if dest.exists():
        if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{dest} 校验失败。请换成项目说明中指定的原文件。")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print("下载", url, flush=True)
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
    except OSError:
        # 个别系统 Python 的证书路径与操作系统不同，可交给 curl 使用系统证书。
        data = subprocess.check_output(["curl", "-fsSL", "--max-time", "180", url])
    if hashlib.sha256(data).hexdigest() != digest:
        raise RuntimeError(f"文件摘要与实验版本不符。请按 README 手动下载至 {dest}。")
    dest.write_bytes(data)
    return dest


def read_data(archive=ARCHIVE):
    """在内存中读取压缩包，返回图像清单和 RGB 原图。"""
    manifest, images = [], []
    with zipfile.ZipFile(download(DATA_URL, archive, SHA256)) as zf:
        for name in sorted(zf.namelist(), key=lambda s: (s.split("/")[-2], int(Path(s).stem))):
            category = name.split("/")[-2]
            c = NAMES.index(category)
            key = f"{SHORT[c]}{int(Path(name).stem):02d}"
            content = zf.read(name)
            image = ImageOps.exif_transpose(Image.open(io.BytesIO(content))).convert("RGB")
            images.append(image)
            manifest.append(
                dict(
                    id=key,
                    path=name,
                    category=category,
                    label=CN[c],
                    target=c,
                    width=image.width,
                    height=image.height,
                    sha256=hashlib.sha256(content).hexdigest(),
                    group=ALIASES.get(key, key),
                    scored=int(key not in ALIASES),
                )
            )
    assert len(manifest) == 156 and len({r["id"] for r in manifest}) == 156
    return manifest, images


def split_data(rows, seed=SEED):
    """先对代表图分层五折，再在每折开发集内部划 20% 验证。附加图只在本组测试时预测。"""
    y = np.array([r["target"] for r in rows])
    primary = np.array([i for i, r in enumerate(rows) if r["scored"]])
    cv = StratifiedKFold(n_splits=K, shuffle=True, random_state=seed)
    splits = []
    for fold, (dev, test) in enumerate(cv.split(primary, y[primary]), start=1):
        fit, val = train_test_split(
            primary[dev], test_size=0.2, random_state=seed + fold, stratify=y[primary[dev]]
        )
        test = primary[test]
        seen = {rows[i]["id"] for i in test}
        all_test = np.array([i for i, r in enumerate(rows) if r["group"] in seen])
        for i in all_test:
            rows[i]["test_fold"] = fold
        for i, row in enumerate(rows):
            row[f"fold_{fold}"] = (
                "train"
                if i in fit
                else "val"
                if i in val
                else "test"
                if i in test
                else "extra"
                if i in all_test
                else "unused"
            )
        groups = [{rows[i]["group"] for i in part} for part in (fit, val, all_test)]
        assert sum(map(len, groups)) == len(set.union(*groups)) == 149
        splits.append((np.sort(fit), np.sort(val), test, all_test))
    assert sorted(np.concatenate([s[3] for s in splits]).tolist()) == list(range(len(rows)))
    assert len({(r["sha256"], r["test_fold"]) for r in rows}) == len({r["sha256"] for r in rows})
    return splits


def pil_array(im, size=SIZE):
    im = ImageOps.exif_transpose(im).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def tensorize(ims):
    """HWC 像素 0..255 转为 NCHW，固定缩放，不估计任何测试统计量。"""
    return (torch.from_numpy(np.stack(ims)).float().permute(0, 3, 1, 2) / 255.0 - 0.5) / 0.25


def setup(seed=SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    return np.random.default_rng(seed)


class SoilCNN(nn.Module):
    """三次卷积，无预训练。保留池化前特征图，便于逐层解释和计算 CAM。"""

    def __init__(self):
        super().__init__()

        def block(m, n, k):
            return nn.Sequential(
                nn.Conv2d(m, n, k, padding=k // 2, bias=False), nn.BatchNorm2d(n), nn.ReLU()
            )

        self.conv1 = block(3, 16, 5)
        self.conv2 = block(16, 32, 3)
        self.conv3 = block(32, 64, 3)
        self.pool = nn.MaxPool2d(2)
        self.drop = nn.Dropout(0.15)
        self.fc = nn.Linear(64, 5)

    def forward(self, x, details=False):
        a1 = self.conv1(x)
        a2 = self.conv2(self.pool(a1))
        a3 = self.conv3(self.pool(a2))
        h = a3.mean(dim=(2, 3))  # 全局平均池化
        z = self.fc(self.drop(h))
        if details:
            return z, h, (a1, a2, a3)
        return z


def load_net(path):
    net = SoilCNN().to(memory_format=torch.channels_last)
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert state["classes"] == NAMES and state["size"] == SIZE
    net.load_state_dict(state["weights"])
    return net.eval()


def scores(y, pred):
    labels = np.arange(5)
    prec, rec, f, cnt = precision_recall_fscore_support(
        y, pred, labels=labels, average=None, zero_division=0
    )
    return {
        "n": int(len(y)),
        "correct": int(np.sum(y == pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "macro_recall": float(rec.mean()),
        "macro_precision": float(prec.mean()),
        "matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        "per_class": [
            dict(
                label=CN[j],
                precision=float(prec[j]),
                recall=float(rec[j]),
                f1=float(f[j]),
                support=int(cnt[j]),
            )
            for j in labels
        ],
    }


if __name__ == "__main__":
    rows, _ = read_data()
    for i, (tr, va, te, full) in enumerate(split_data(rows), 1):
        print(i, len(tr), len(va), len(te), len(full), " ".join(rows[j]["id"] for j in te))
