"""第二轮补充照片的查重。全体先按文件摘要折叠，剩余图片用缩略图、局部描述子检索和几何验证。"""

import argparse
import hashlib
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from soil_model import DATA, PROTOCOL, read_json, rows, sha, table

EXTRA = PROTOCOL / "extra"


def fresh_images(meta):
    spec = read_json(EXTRA / "assets.json")
    opened = {}
    try:
        for r in meta:
            key = r["dataset"]
            a = spec[key]
            if key not in opened:
                p = DATA / "extra" / (key + ".zip")
                if sha(p) != a["sha256"]:
                    raise ValueError(p)
                opened[key] = zipfile.ZipFile(p)
            b = opened[key].read(r["path"])
            if hashlib.sha256(b).hexdigest() != r["sha256"]:
                raise ValueError(r["id"])
            with Image.open(io.BytesIO(b)) as im:
                yield ImageOps.exif_transpose(im).convert("RGB")
    finally:
        for z in opened.values():
            z.close()


def collect():
    from scan_pairs import original_images

    inv = rows(PROTOCOL / "audit/inventory.csv")
    web = rows(PROTOCOL / "audit/proxy_candidates.csv")
    extra = rows(EXTRA / "inventory.csv")
    ds = []
    refs = {}
    dup = []

    def add(r, im):
        k = r["sha256"]
        if k in refs:
            if r["id"].startswith("U"):
                dup.append({"a": r["id"], "b": refs[k], "reason": "sha256"})
        else:
            refs[k] = r["id"]
            ds.append((r["id"], ImageOps.contain(im, (420, 420))))

    for r, im in original_images(DATA / "soil-types.zip", DATA / "comp.zip"):
        add(r, im)
    for r in web:
        p = DATA / "proxy" / (r["id"] + ".raw")
        if sha(p) != r["sha256"]:
            raise ValueError(p)
        with Image.open(p) as im:
            add(r, ImageOps.exif_transpose(im).convert("RGB"))
    count = len(ds)
    for r, im in zip(extra, fresh_images(extra)):
        add(r, im)
    assert len(inv) == 699
    return ds, count, dup


def desc(photo):
    g = np.asarray(photo.convert("L"))
    sift = cv2.SIFT_create(nfeatures=320, contrastThreshold=0.018)
    pts, des = sift.detectAndCompute(g, None)
    kp = np.float32([p.pt for p in pts])
    if des is None:
        des = np.empty((0, 128), np.float32)
    thumb = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype("float32")
    thumb -= thumb.mean()
    thumb /= np.linalg.norm(thumb) + 1.0e-12
    return (
        kp,
        des,
        np.stack([np.rot90(a, i) for i in range(4) for a in (thumb, np.fliplr(thumb))]).reshape(
            8, -1
        ),
    )


def geometry(x, y):
    pa, da, _ = x
    pb, db, _ = y
    if len(da) < 2 or len(db) < 2:
        return 0, 0, 0.0
    good = [
        m
        for m, n in cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
        if m.distance < 0.785 * n.distance
    ]
    if len(good) < 5:
        return len(good), 0, 0.0
    a = np.float32([pa[m.queryIdx] for m in good])
    b = np.float32([pb[m.trainIdx] for m in good])
    model, mask = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=3.3)
    if model is None:
        return len(good), 0, 0.0
    scale = float(np.linalg.norm(model[:, 0]))
    area = float(cv2.contourArea(cv2.convexHull(a[mask[:, 0] > 0])))
    return len(good), int(mask.sum()) if 0.14 < scale < 7 and area > 50 else 0, scale


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(4242)
    start = time.perf_counter()
    ds, n, dups = collect()
    table(out / "exact.csv", dups)
    print("new, ref, exact", len(ds) - n, n, len(dups), flush=True)
    keys, photos = zip(*ds)
    with ThreadPoolExecutor(3) as ex:
        features = list(ex.map(desc, photos))
        mirror = list(ex.map(desc, [ImageOps.mirror(x) for x in photos[n:]]))
    thumbs = np.stack([v[2] for v in features])
    score = np.maximum.reduce([thumbs[n:, 0] @ w.T for w in thumbs.transpose(1, 0, 2)])
    database = np.concatenate([v[1] for v in features])
    which = np.repeat(np.arange(len(ds)), [len(v[1]) for v in features])
    flann = cv2.flann_Index(database, dict(algorithm=1, trees=4))
    print("Flann", database.shape, round(time.perf_counter() - start, 1), flush=True)
    candidates = set()
    for i in range(n, len(ds)):
        row = score[i - n].copy()
        row[i] = -3
        top = set(np.argsort(-row)[:9]) | set(np.flatnonzero(row > 0.72))
        for kp, d, th in [features[i], mirror[i - n]]:
            if not len(d):
                continue
            ix, dist = flann.knnSearch(d, 6, params={"checks": 40})
            vals = which[ix]
            sim = np.bincount(vals.ravel(), minlength=len(ds))
            sim[i] = 0
            selected = np.flatnonzero((dist < 180**2) & (vals != i))
            strong = np.bincount(vals.ravel()[selected], minlength=len(ds))
            top.update(np.flatnonzero((strong >= 3) | (sim >= 12)))
            top.update(np.argsort(-sim)[:12])
        for j in top:
            if i != j:
                candidates.add((max(i, j), min(i, j)))
        if (i - n + 1) % 60 == 0:
            print(i - n + 1, len(candidates), round(time.perf_counter() - start, 1), flush=True)

    def job(p):
        i, j = p
        a = features[i]
        b = features[j]
        na, ca, sa = geometry(a, b)
        nb, cb, sb = geometry(mirror[i - n], b)
        ncc = float(score[i - n, j])
        if max(ca, cb) >= 5 or ncc > 0.79:
            return dict(
                a=keys[i],
                b=keys[j],
                ncc=round(ncc, 5),
                n0=na,
                inlier0=ca,
                scale0=round(sa, 4),
                n1=nb,
                inlier1=cb,
                scale1=round(sb, 4),
            )

    print("precise", len(candidates), flush=True)
    with ThreadPoolExecutor(3) as ex:
        results = [r for r in ex.map(job, sorted(candidates)) if r]
    table(out / "matches.csv", results)
    print("candidates", len(results), round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
