"""只读取图像，不运行分类器。核对外部图库与训练图之间及库内的重复关系。"""

import csv
import hashlib
import io
import re
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

CATEGORIES = ["Black Soil", "Cinder Soil", "Laterite Soil", "Peat Soil", "Yellow Soil"]
SHORT = "BCLPY"
EXTERNAL_SHA = "a4ae6ce5f918128104d79ccfbf12ec93e670fa6aa4617eb788df3e4dda08d97e"
SOURCE_SHA = "c57ed2e898449cbd5bf13659f9a84abb4ea6e972ba236686c84673698c0c1139"


def original_images(source, comp):
    for kind, path in [("source", source), ("comp", comp)]:
        with open(path, "rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == (
                SOURCE_SHA if kind == "source" else EXTERNAL_SHA
            )
        with zipfile.ZipFile(path) as zf:
            for name in sorted(
                zf.namelist(),
                key=lambda s: (
                    str(Path(s).parent),
                    int(Path(s).stem) if Path(s).stem.isdigit() else -1,
                ),
            ):
                if kind == "comp" and not name.startswith("Orignal-Dataset/"):
                    continue
                tag = Path(name).parent.name.replace("_", " ")
                if tag not in CATEGORIES or Path(name).suffix.lower() not in [
                    ".jpg",
                    ".jpeg",
                    ".png",
                ]:
                    continue
                data = zf.read(name)
                img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
                key = SHORT[CATEGORIES.index(tag)]
                idx, suffix = re.match(r"(\d+)(.*)", Path(name).stem).groups()
                label = (
                    key + str(idx).zfill(2)
                    if kind == "source"
                    else "E" + key + str(idx).zfill(3) + suffix
                )
                yield (
                    dict(
                        id=label,
                        dataset=kind,
                        path=name,
                        category=tag,
                        sha256=hashlib.sha256(data).hexdigest(),
                    ),
                    img,
                )


def describe(im):
    g = np.asarray(ImageOps.contain(im, (310, 310)).convert("L"))
    sift = cv2.SIFT_create(nfeatures=235, contrastThreshold=0.02)
    kp, d = sift.detectAndCompute(g, None)
    x = np.float32([p.pt for p in kp])
    d = d.astype(np.uint8) if d is not None else np.empty((0, 128), np.uint8)
    thumb = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    thumb = thumb - thumb.mean()
    thumb = thumb / (np.linalg.norm(thumb) + 1e-12)
    copies = [np.rot90(z, turn) for z in (thumb, np.fliplr(thumb)) for turn in range(4)]
    return x, d, np.stack(copies).reshape(8, -1)


def screen(items, threads=4):
    cv2.setNumThreads(1)
    keys = [r["id"] for r, im in items]
    digests = [r["sha256"] for r, im in items]
    with ThreadPoolExecutor(threads) as pool:
        ds = list(pool.map(describe, [im for r, im in items]))
    thumbs = np.stack([row[-1] for row in ds])
    aa = thumbs[:, 0, :]
    sim = np.maximum.reduce([aa @ z.T for z in thumbs.transpose(1, 0, 2)])

    def run(i):
        a, d, _ = ds[i]
        out = []
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        for j, (b, e, _) in enumerate(ds[:i]):
            same = int(digests[i] == digests[j])
            good = []
            nin = 0
            area = 0.0
            scale = 0.0
            if len(d) >= 2 and len(e) >= 2:
                good = [m for m, r in matcher.knnMatch(d, e, k=2) if m.distance < 0.76 * r.distance]
            if len(good) >= 6:
                x = np.float32([a[m.queryIdx] for m in good])
                y = np.float32([b[m.trainIdx] for m in good])
                aff, mask = cv2.estimateAffinePartial2D(x, y, ransacReprojThreshold=3.0)
                if aff is not None:
                    nin = int(mask.sum())
                    scale = float(np.linalg.norm(aff[:, 0]))
                    area = float(cv2.contourArea(cv2.convexHull(x[mask[:, 0] > 0])))
            if same or nin >= 6 or sim[i, j] > 0.82:
                out.append(
                    dict(
                        first=keys[j],
                        second=keys[i],
                        same_bytes=same,
                        ncc=round(float(sim[i, j]), 5),
                        knn=len(good),
                        inliers=nin,
                        area=round(area, 2),
                        scale=round(scale, 5),
                    )
                )
        return out

    seq = sorted(range(len(items)), key=lambda i: -i)
    with ThreadPoolExecutor(threads) as pool:
        result = []
        for k, out in enumerate(pool.map(run, seq)):
            result.extend(out)
            if (k + 1) % 100 == 0:
                print("Processed", k + 1, "of", len(items), "candidates", len(result), flush=True)
    return result


def write(p, rows):
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    t = time.monotonic()
    src, ext, where = sys.argv[1:4]
    where = Path(where)
    where.mkdir(exist_ok=True, parents=True)
    pairs = list(original_images(src, ext))
    print(len(pairs), Counter((r["dataset"], r["category"]) for r, im in pairs), flush=True)
    write(where / "inventory.csv", [r for r, _ in pairs])
    res = screen(pairs)
    write(where / "candidates.csv", res)
    print(len(res), "candidate pairs", round(time.monotonic() - t, 2), "seconds")
