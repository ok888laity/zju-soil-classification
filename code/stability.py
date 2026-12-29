"""重复五折、相似簇隔离与外折内参数选择。所有模型只拟合相应训练行。"""

import argparse
import time
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
import layout  # noqa: F401  先设置只读参考代码的导入路径。
from robust import fit3, take, TRAIN, CANDIDATES, concat, margins3, combine
from soil_model import CACHE, ZH, fit, predict, select, table, dump
from evaluate import kfold, Group, describe
from study import HIST, NEW, course, compare, condensed


def choose(bank, y, t, tr, seed):
    """在本次外折训练图中，选择原图与四项光照等权平均准确率最高者。"""
    p = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    hit = np.zeros((len(CANDIDATES), 5), int)
    count = 0
    for a, b in p.split(tr, y[tr]):
        it, iv = tr[a], tr[b]
        assert not np.intersect1d(it, iv).size
        model = fit3(bank, y, it, t)
        test = concat(take(bank[k], iv) for k in TRAIN[:5])
        raw = margins3(model, test)
        for i, params in enumerate(CANDIDATES):
            pred = combine(raw, params).argmax(1).reshape(5, -1)
            hit[i] += (pred == y[iv]).sum(1)
        count += len(iv)
    assert count == len(tr)
    values = 4 * hit[:, 0] + hit[:, 1:].sum(1)
    choice = max(range(len(CANDIDATES)), key=lambda i: (values[i], hit[i, 0], -i))
    return choice, hit


def evaluate_one(bank, y, t, splits, seed, nested=False):
    x = bank["original"]
    n = len(y)
    logits = np.zeros((3, n, 5))
    folds = np.zeros(n, int)
    selection = []
    scores = []
    for f, (tr, te) in enumerate(splits, 1):
        assert (folds[te] == 0).all() and not np.intersect1d(tr, te).size
        assert len(np.union1d(tr, te)) == len(y)
        folds[te] = f
        m = fit3(bank, y, tr, t)
        base = fit(select(x, tr), y[tr], t)
        logits[0, te] = predict(base, select(x, te))
        raw = margins3(m, take(x, te))
        logits[1, te] = combine(raw)
        if nested:
            choice, counts = choose(bank, y, t, tr, 100 * seed + f)
            logits[2, te] = combine(raw, CANDIDATES[choice])
            for ix, vals in enumerate(counts):
                tau, alpha, center, h = CANDIDATES[ix]
                r = dict(
                    seed=seed,
                    fold=f,
                    train=len(tr),
                    param=ix,
                    slope=tau,
                    alpha=alpha,
                    center=center if center is not None else "off",
                    adjust=h,
                    clean=int(vals[0]),
                    light=int(vals[1:].sum()),
                    objective=(4 * int(vals[0]) + int(vals[1:].sum())) / (8 * len(tr)),
                    selected=int(choice == ix),
                )
                scores.append(r)
                if r["selected"]:
                    selection.append(r)
    assert np.all(folds)
    return logits, folds, selection, scores


def stability(res, cache=CACHE, nested=True):
    res.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    _, _, meta, y, t, bank = course(cache)
    comparison = []
    individual = []
    inside = []
    selection = []
    scores = []
    clusters = []
    for i, seed in enumerate([*HIST, *NEW, "group_40", "group_65", "group_90"]):
        do_nested = nested and seed in NEW[:10]
        if isinstance(seed, str):
            g, sp = Group(y, bank["original"]["d2_emb"], int(seed.split("_")[1]))
            label = "similar"
            for f, (tr, te) in enumerate(sp, 1):
                assert not set(g[tr]) & set(g[te])
                clusters.extend(
                    dict(test=seed, id=meta[j]["id"], cluster=int(g[j]), fold=f) for j in te
                )
        else:
            sp = kfold(y, seed)
            label = "historical" if seed in HIST else "new"
        z, folds, ch, all_scores = evaluate_one(bank, y, t, sp, seed, do_nested)
        comparison.append(dict(kind=label, **condensed(seed, compare(y, z[0], z[1]))))
        if do_nested:
            selection.extend(ch)
            scores.extend(all_scores)
            d = condensed(seed, compare(y, z[1], z[2]))
            inside.append(
                dict(
                    seed=seed,
                    n=len(y),
                    fixed=d["v2_count"],
                    nested=d["v3_count"],
                    fixed_accuracy=d["v2"],
                    nested_accuracy=d["v3"],
                    nested_macro_f1=d["v3_macro_f1"],
                )
            )
        p = z.argmax(2)
        individual.extend(
            dict(
                kind=label,
                test=seed,
                id=r["id"],
                fold=int(folds[j]),
                true=ZH[y[j]],
                v2=ZH[p[0, j]],
                v3=ZH[p[1, j]],
                reselected=ZH[p[2, j]] if do_nested else "",
            )
            for j, r in enumerate(meta)
        )
        if (i + 1) % 10 == 0 or label == "similar":
            print(seed, i + 1, "/ 83", round(time.monotonic() - start, 1), "s", flush=True)
    table(res / "splits.csv", comparison)
    table(res / "split_predictions.csv", individual)
    table(res / "clusters.csv", clusters)
    summ = {}
    for key in ("historical", "new"):
        data = [r for r in comparison if r["kind"] == key]
        deltas = np.array([r["delta_pp"] for r in data])
        summ[key] = {m: describe([r[m] for r in data]) for m in ["v2", "v3"]}
        summ[key]["comparison"] = dict(
            better=int((deltas > 0).sum()),
            tied=int((deltas == 0).sum()),
            worse=int((deltas < 0).sum()),
        )
        print(key, "means", summ[key]["v2"]["mean"], summ[key]["v3"]["mean"], flush=True)
    if nested:
        table(res / "nested.csv", inside)
        table(res / "nested_grid.csv", scores)
        table(res / "nested_choices.csv", selection)
        summ["nested"] = {
            "selected": describe([r["nested_accuracy"] for r in inside]),
            "fixed": describe([r["fixed_accuracy"] for r in inside]),
        }
        print("Foldwise selection mean", summ["nested"]["selected"]["mean"], flush=True)
    dump(res / "stability.json", summ)
    return summ


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--skip-nested", action="store_true")
    args = p.parse_args()
    with threadpool_limits(1):
        stability(args.out, nested=not args.skip_nested)
