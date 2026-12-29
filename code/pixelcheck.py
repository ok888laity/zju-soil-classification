"""用原图重算 V3 的 149 个折外结果，并实际遮挡 9 张图片的局部区域，检查输出变化。"""

import argparse
from pathlib import Path
import numpy as np
from layout import MODELS3, RESULTS3
from robust import KEYS, take, load3, predict3
from soil_model import SHORT, ZH, rows, dump, table
from predict import Encoder
from encode import images
from evaluate import data
from threadpoolctl import threadpool_limits

EXAMPLES = ["B18", "C13", "L14", "P16", "Y22", "B32", "C20", "P05", "P07"]


def mask(im, i, j):
    """只替换其中 1/16 的内容。以当前图片平均 RGB 填充，保留原尺寸。"""
    rgb = np.asarray(im)
    h, w = rgb.shape[:2]
    color = tuple(int(x) for x in np.rint(rgb.mean((0, 1))))
    cp = im.copy()
    cp.paste(color, (w * j // 4, h * i // 4, w * (j + 1) // 4, h * (i + 1) // 4))
    return cp


def lead(z, c):
    return z[..., c] - np.delete(z, c, axis=-1).max(-1)


def run(out, device=None):
    out.mkdir(exist_ok=True, parents=True)
    _, _, _, meta, x, y, text = data()
    ref = rows(RESULTS3 / "predictions.csv")
    assert [r["id"] for r in ref] == [r["id"] for r in meta]
    gold = np.array([[float(r["score_" + k]) for k in SHORT] for r in ref])
    folds = np.array([int(r["test_fold"]) for r in meta])
    ims = list(images("course", meta))
    enc = Encoder(device)
    features = enc(ims)
    max_diff = {k: float(np.max(abs(x[k] - features[k]))) for k in KEYS}
    ms = {k: load3(MODELS3 / f"fold_{k}.npz") for k in range(1, 6)}
    actual = np.zeros_like(gold)
    for k, m in ms.items():
        pos = folds == k
        actual[pos] = predict3(m, take(features, pos))
    summary = dict(
        device=enc.device,
        n=len(ims),
        same_class=int((actual.argmax(1) == gold.argmax(1)).sum()),
        correct=int((actual.argmax(1) == y).sum()),
        feature_max_abs=max_diff,
        score_max_abs=float(np.max(np.abs(actual - gold))),
    )
    print(summary, flush=True)
    dump(out / "from_pixels.json", summary)
    if summary["same_class"] != len(ims):
        raise ValueError("新算的特征导致类别变化，请核对依赖、原图和权重版本")
    loc = [next(i for i, r in enumerate(meta) if r["id"] == k) for k in EXAMPLES]
    occluded = [mask(ims[k], i, j) for k in loc for i in range(4) for j in range(4)]
    ff = enc(occluded)
    traces = []
    details = []
    for pos, k in enumerate(loc):
        gt = int(y[k])
        a = int(actual[k].argmax())
        z = predict3(ms[folds[k]], take(ff, slice(pos * 16, (pos + 1) * 16)))
        dist = lead(actual[k], a) - lead(z, a)
        for index, score in enumerate(z):
            traces.append(
                dict(
                    id=meta[k]["id"],
                    fold=int(folds[k]),
                    true=ZH[gt],
                    predicted=ZH[a],
                    row=index // 4 + 1,
                    column=index % 4 + 1,
                    base_margin=float(lead(actual[k], a)),
                    masked=ZH[score.argmax()],
                    drop=float(dist[index]),
                    true_drop=float(lead(actual[k], gt) - lead(score, gt)),
                    **{"score_" + key: float(s) for key, s in zip(SHORT, score)},
                )
            )
        details.append(
            dict(
                id=meta[k]["id"],
                true=ZH[gt],
                predicted=ZH[a],
                peak=float(dist.max()),
                row=int(dist.argmax() // 4 + 1),
                column=int(dist.argmax() % 4 + 1),
                switches=int((z.argmax(1) != a).sum()),
                correct_after=int((z.argmax(1) == gt).sum()),
            )
        )
    table(out / "occlusion.csv", traces)
    table(out / "mask_summary.csv", details)
    print("Occlusion complete", len(traces), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device")
    args = p.parse_args()
    with threadpool_limits(1):
        run(args.out, args.device)
