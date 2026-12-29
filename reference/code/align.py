"""复核补充图库中可疑重复。只比较对应的照片内容，避免白底、水印和商品边框造成的假匹配。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from fresh_scan import collect, desc
from PIL import ImageOps
from soil_model import rows, table


def corr(a, b):
    if a.size < 160:
        return 0.0
    a = a.ravel().astype("float32")
    b = b.ravel().astype("float32")
    a -= a.mean()
    b -= b.mean()
    return round(float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b) + 1e-12)), 4)


def match(a, b, x, y):
    (ka, da, _), (kb, db, _) = x, y
    if len(da) < 2 or len(db) < 2:
        return (0, 0.0, 0.0, 0.0)
    ok = [
        m
        for m, n in cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
        if m.distance < 0.785 * n.distance
    ]
    if len(ok) < 5:
        return (0, 0.0, 0.0, 0.0)
    q = np.float32([ka[m.queryIdx] for m in ok])
    v = np.float32([kb[m.trainIdx] for m in ok])
    mat, keep = cv2.estimateAffinePartial2D(q, v, ransacReprojThreshold=3.3)
    if mat is None or keep.sum() < 5 or not 0.14 < np.linalg.norm(mat[:, 0]) < 7:
        return (0, 0.0, 0.0, 0.0)

    def roi(pic):
        z = np.zeros_like(pic, dtype=np.uint8)
        h, w = z.shape
        z[round(0.06 * h) : round(0.86 * h), round(0.05 * w) : round(0.95 * w)] = 1
        return z

    dims = (b.shape[1], b.shape[0])
    mask = (cv2.warpAffine(roi(a), mat, dims, flags=cv2.INTER_NEAREST) & roi(b)) > 0
    if mask.sum() < 350:
        return (int(keep.sum()), 0.0, 0.0, 0.0)
    ax = cv2.warpAffine(a, mat, dims, flags=cv2.INTER_LINEAR)
    ay = b

    def hi(w):
        t = cv2.GaussianBlur(w.astype("float32"), (0, 0), 1.7)
        return t - cv2.GaussianBlur(t, (0, 0), 4.0)

    s = corr(ax[mask], ay[mask])
    r = corr(hi(ax)[mask], hi(ay)[mask])
    return (int(keep.sum()), round(float(mask.mean()), 4), s, r)


def run(folder):
    cv2.setNumThreads(1)
    ds, _, _ = collect()
    pics = dict(ds)
    pairs = rows(folder / "matches.csv")
    need = {r[k] for r in pairs for k in ["a", "b"]}

    def prep(k):
        im = pics[k]
        return k, (
            np.array(im.convert("L")),
            desc(im),
            desc(ImageOps.mirror(im)) if k.startswith("U") else None,
        )

    with ThreadPoolExecutor(3) as ex:
        values = dict(ex.map(prep, sorted(need)))

    def job(r):
        x, xx, xf = values[r["a"]]
        y, yy, _ = values[r["b"]]
        flip = int(r["inlier1"]) > int(r["inlier0"])
        a = np.ascontiguousarray(x[:, ::-1]) if flip else x
        n, coverage, cc, hp = match(a, y, xf if flip else xx, yy)
        u, v = [
            cv2.resize(z, (128, 128), interpolation=cv2.INTER_AREA)[20:-20, 20:-20] for z in (x, y)
        ]
        thumb = max(corr(np.rot90(q, k), v) for k in range(4) for q in [u, u[:, ::-1]])
        return dict(
            a=r["a"], b=r["b"], inliers=n, coverage=coverage, corr=cc, texture=hp, center=thumb
        )

    with ThreadPoolExecutor(3) as ex:
        out = list(ex.map(job, pairs))
    table(folder / "aligned.csv", out)
    print("已复核", len(out), "个候选")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, required=True)
    run(p.parse_args().dir)
