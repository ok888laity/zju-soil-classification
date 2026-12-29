"""预先指定的训练折光照增强对照，独立于主模型。参见 protocol/lighting.md。"""

import argparse
from pathlib import Path

import numpy as np
from evaluate import CHECK, Group, data, describe, kfold, metrics, paired, summary
from generalize import TAGS, external_meta
from soil_model import (
    BLOCKS,
    CACHE,
    MODELS,
    NAMES,
    RESULTS,
    dump,
    fit,
    load_features,
    load_model,
    predict,
    predict_rows,
    select,
    table,
)
from threadpoolctl import threadpool_limits

TRAIN_VARIANTS = ["dark", "bright", "warm", "cool"]
NOVEL = ["gamma075", "gamma135", "dim_warm", "light_cool"]


def alter(im, tag):
    from PIL import Image

    pixel = np.asarray(im, dtype=np.float64) / 255.0
    if tag.startswith("gamma"):
        pixel = pixel ** (int(tag[-3:]) / 100.0)
    elif tag == "dim_warm":
        pixel = pixel * [0.92, 0.82, 0.72]
    elif tag == "light_cool":
        pixel = pixel * [1.02, 1.12, 1.22]
    else:
        raise ValueError(tag)
    return Image.fromarray(np.clip(np.rint(pixel * 255.0), 0, 255).astype("uint8"))


def encode_more(cache, device):
    from encode import DEVICE, extract, images, save_features, source

    meta = [r for r in source("course") if int(r["scored"])]
    original = list(images("course", meta))
    for tag in NOVEL:
        print("新扰动", tag, flush=True)
        ff = extract([alter(im, tag) for im in original], device=device or DEVICE)
        save_features(cache / f"stress_{tag}.npz", meta, ff)


def train_with_light(training, y, tr, text):
    # 本折训练行外的任何原图或扰动均不进入拟合。原图权重为每一种变体的两倍。
    keys = ["original", "original"] + TRAIN_VARIANTS
    xx = {k: np.concatenate([training[v][k][tr] for v in keys], axis=0) for k in BLOCKS}
    labels = np.tile(y[tr], len(keys))
    return fit(xx, labels, text)


def loop(training, y, text, sp, store=None):
    z = np.zeros((len(y), 5))
    folds = np.zeros(len(y), int)
    for i, (tr, te) in enumerate(sp, 1):
        assert not np.intersect1d(tr, te).size and not folds[te].any()
        model = train_with_light(training, y, tr, text)
        z[te] = predict(model, select(training["original"], te))
        folds[te] = i
        if store:
            np.savez_compressed(store / f"light_fold_{i}.npz", **model)
    assert np.all(folds > 0)
    return z, folds


def train(cache, res, models):
    _, _, _, meta, x, y, text = data(cache)
    training = {
        "original": x,
        **{tag: load_features(cache / f"stress_{tag}.npz", meta) for tag in TRAIN_VARIANTS},
    }
    z, f = loop(training, y, text, kfold(y, 42), models)
    table(res / "light_predictions.csv", predict_rows(meta, z, f))
    print("augmentation", summary("original", y, z), flush=True)
    summaries = []
    individual = []
    for tag in CHECK + ["group_65"]:
        sp = kfold(y, tag) if type(tag) is int else Group(y, x["d2_emb"], 65)[1]
        v, m = loop(training, y, text, sp)
        summaries.append(summary(tag, y, v))
        individual.extend([dict(test=tag, **r) for r in predict_rows(meta, v, m)])
        print(tag, summaries[-1]["correct"], flush=True)
    table(res / "light_repeat.csv", summaries)
    table(res / "light_repeat_predictions.csv", individual)
    dump(
        res / "light_metrics.json",
        {
            "main": metrics(y, z.argmax(1)),
            "check": describe([r["accuracy"] for r in summaries[:-1]]),
            "group_65": summaries[-1],
        },
    )
    m = train_with_light(training, y, np.arange(len(y)), text)
    np.savez_compressed(models / "light_all.npz", **m)


def tests(cache, res, models):
    _, _, _, meta, x, y, _ = data(cache)
    z0 = np.zeros((len(y), 5))
    fold = np.array([int(r["test_fold"]) for r in meta])
    tab = []
    preds = []
    allinfo = {}
    for method, prefix in [("main", ""), ("augmented", "light_")]:
        hits = {}
        for tag in ["original"] + list(TAGS) + NOVEL:
            ff = x if tag == "original" else load_features(cache / f"stress_{tag}.npz", meta)
            z = np.zeros_like(z0)
            for i in range(1, 6):
                ix = np.flatnonzero(fold == i)
                m = load_model(models / f"{prefix}fold_{i}.npz")
                z[ix] = predict(m, select(ff, ix))
            if tag == "original":
                z0 = z.copy()
            r = summary(tag, y, z)
            r.update(changed=int((z.argmax(1) != z0.argmax(1)).sum()))
            tab.append(dict(method=method, **r))
            hits[tag] = z.argmax(1) == y
            preds.extend(
                [dict(method=method, test=tag, **rec) for rec in predict_rows(meta, z, fold)]
            )
        allinfo[method] = {}
        for k, keys in [
            ("matched", TRAIN_VARIANTS),
            ("novel", NOVEL),
            ("all_light", ["original"] + TRAIN_VARIANTS + NOVEL),
        ]:
            a = np.stack([hits[key] for key in keys])
            allinfo[method][k] = dict(
                n_conditions=len(keys),
                mean_accuracy=float(a.mean()),
                correct_in_all=int(a.all(0).sum()),
                worst=float(a.mean(1).min()),
            )
    table(res / "lighting.csv", tab)
    table(res / "lighting_predictions.csv", preds)
    dump(res / "lighting.json", allinfo)
    print(allinfo, flush=True)


def outside(cache, res, models):
    info = {}
    for name in ["external", "proxy"]:
        meta = external_meta(name)
        ff = load_features(cache / (name + ".npz"), meta)
        z = predict(load_model(models / "light_all.npz"), ff)
        base = predict(load_model(models / "all.npz"), ff)
        y = np.array([NAMES.index(r["category"]) for r in meta])
        table(res / f"light_{name}.csv", predict_rows(meta, z))
        info[name] = {
            "scores": metrics(y, z.argmax(1)),
            "change": paired(y, base.argmax(1), z.argmax(1)),
        }
        print(name, info[name]["scores"]["accuracy"])
    dump(res / "light_external_metrics.json", info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="+", choices=["encode", "train", "tests", "outside"])
    parser.add_argument("--device")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    with threadpool_limits(1):
        for name in args.parts:
            if name == "encode":
                encode_more(args.cache, args.device)
            else:
                {"train": train, "tests": tests, "outside": outside}[name](
                    args.cache, args.results, args.models
                )
