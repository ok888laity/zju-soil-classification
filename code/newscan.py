"""用 V2 相同的缩略图和局部特征查重。按新图查询全部原图、旧候选和本批其他图片。"""

import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time
import cv2
import numpy as np
from PIL import ImageOps
import layout  # noqa: F401  先设置只读参考代码的导入路径。
from newdata import generate
from soil_model import PROTOCOL, rows, table
from fresh_scan import collect as prior, desc, geometry
from align import match, corr


def collect(out):
    known = (
        rows(PROTOCOL / "audit/inventory.csv")
        + rows(PROTOCOL / "audit/proxy_candidates.csv")
        + rows(PROTOCOL / "extra/inventory.csv")
    )
    ds, _, _ = prior()
    n = len(ds)
    refs = {r["id"]: r["sha256"] for r in known}
    by_digest = {refs[k]: k for k, im in ds}
    assert len(by_digest) == n
    dup = []
    inv = []
    for r, im in generate():
        inv.append(r)
        if im is None:
            continue
        digest = r["sha256"]
        if digest in by_digest:
            dup.append(dict(a=r["id"], b=by_digest[digest], reason="sha256"))
        else:
            by_digest[digest] = r["id"]
            ds.append((r["id"], ImageOps.contain(im, (420, 420))))
    table(out / "inventory.csv", inv)
    return ds, n, dup


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(4242)
    start = time.perf_counter()
    ds, n, dups = collect(out)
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

    align_pairs(out, ds)


def align_pairs(folder, ds):
    cv2.setNumThreads(1)

    pics = dict(ds)
    pairs = rows(folder / "matches.csv")
    need = {r[k] for r in pairs for k in ["a", "b"]}

    def prep(k):
        im = pics[k]
        return k, (
            np.array(im.convert("L")),
            desc(im),
            desc(ImageOps.mirror(im)) if k.startswith("N") else None,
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
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
