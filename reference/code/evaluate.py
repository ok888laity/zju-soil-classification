"""用冻结像素特征重训 SVM 并生成逐图折外预测、误差和全部划分记录。"""

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import LeaveOneOut, StratifiedGroupKFold, StratifiedKFold
from soil_model import (
    CACHE,
    DEFAULT,
    MODELS,
    PROTOCOL,
    RESULTS,
    SHORT,
    ZH,
    dump,
    fit,
    lang_score,
    load_features,
    load_model,
    predict,
    predict_rows,
    rows,
    select,
    table,
    unit,
)
from threadpoolctl import threadpool_limits

DEV = [42, 7, 123, 314, 2026]
CHECK = list(range(20270101, 20270111))


def wilson(c, n):
    z = 1.95996398454
    p = c / n
    m = p + z * z / (2 * n)
    r = z * np.sqrt(p * (1 - p) / n + 0.25 * z * z / n**2)
    return [(m - r) / (1 + z * z / n), (m + r) / (1 + z * z / n)]


def metrics(y, p):
    lab = np.arange(5)
    mat = confusion_matrix(y, p, labels=lab)
    pr, re, f1, n = precision_recall_fscore_support(y, p, labels=lab, average=None, zero_division=0)
    ok = int(np.sum(y == p))
    k = len(y)
    return dict(
        n=k,
        correct=ok,
        accuracy=ok / k,
        wilson95=wilson(ok, k),
        macro_recall=float(re[n > 0].mean()),
        macro_f1=float(f1[n > 0].mean()),
        matrix=mat.tolist(),
        by_class=[
            dict(
                label=ZH[j],
                n=int(n[j]),
                correct=int(mat[j, j]),
                precision=float(pr[j]),
                recall=float(re[j]),
                f1=float(f1[j]),
            )
            for j in range(5)
            if n[j] > 0
        ],
    )


def summary(tag, y, z):
    pred = z.argmax(1) if z.ndim == 2 else z
    r = metrics(y, pred)
    return dict(
        test=tag,
        n=len(y),
        correct=r["correct"],
        accuracy=r["accuracy"],
        macro_recall=r["macro_recall"],
        macro_f1=r["macro_f1"],
        **{
            "recall_" + SHORT[j]: float((pred[y == j] == j).mean()) if (y == j).any() else ""
            for j in range(5)
        },
    )


def paired(y, p0, p1):
    left = y == p0
    right = y == p1
    a = int((~left & right).sum())
    b = int((left & ~right).sum())
    return dict(
        both_right=int((left & right).sum()),
        corrected=a,
        lost=b,
        both_wrong=int((~left & ~right).sum()),
        pp_difference=(a - b) * 100 / len(y),
        mcnemar_exact_p=binomtest(a, a + b, p=0.5).pvalue if a + b else 1.0,
    )


def describe(a):
    a = np.array(a, float)
    return dict(
        count=len(a),
        mean=float(a.mean()),
        std=float(a.std(ddof=1)),
        min=float(a.min()),
        max=float(a.max()),
        over_95=int((a > 0.95).sum()),
    )


def kfold(y, seed):
    return list(StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y))


def Group(y, d2, k):
    x = unit(d2 - d2.mean(0))
    g = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(x)
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(y, y, g))
    for tr, te in folds:
        assert not set(g[tr]) & set(g[te])
    return g, folds


def out_of_fold(ff, y, text, splits, params=DEFAULT, branches=("sig", "vit", "conv"), store=None):
    z = np.empty((len(y), 5))
    folds = np.zeros(len(y), int)
    logs = []
    for i, (tr, te) in enumerate(splits, 1):
        assert not np.intersect1d(tr, te).size and not np.any(folds[te])
        m = fit(select(ff, tr), y[tr], text, params, branches)
        z[te] = predict(m, select(ff, te))
        folds[te] = i
        if store:
            np.savez_compressed(store / f"fold_{i}.npz", **m)
            learn = predict(m, select(ff, tr))
            logs.append(
                dict(
                    fold=i,
                    n_train=len(tr),
                    n_support=int(m["n_support"].sum()),
                    train_accuracy=float(np.mean(learn.argmax(1) == y[tr])),
                    n_test=len(te),
                    correct=int(np.sum(z[te].argmax(1) == y[te])),
                    accuracy=float(np.mean(z[te].argmax(1) == y[te])),
                )
            )
    assert (folds > 0).all() and np.isfinite(z).all()
    return z, folds, logs


def data(cache=CACHE):
    full = rows(PROTOCOL / "manifest.csv")
    ids = [r["id"] for r in full]
    assert len(set(ids)) == len(ids) == 156
    keep = np.array([i for i, r in enumerate(full) if int(r["scored"])])
    meta = [full[i] for i in keep]
    assert len({r["group"] for r in full}) == len(meta) == 149
    by_group = {r["group"]: r for r in meta}
    for r in full:
        ref = by_group[r["group"]]
        assert r["category"] == ref["category"] and r["test_fold"] == ref["test_fold"]
    y = np.array([int(r["target"]) for r in meta])
    ff = load_features(cache / "course.npz", full)
    text = np.load(cache / "text.npz", allow_pickle=False)["text"]
    return full, ff, keep, meta, select(ff, keep), y, text


def learning(ff, y, text, fold0):
    result = []
    for ratio in [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]:
        for seed in range(10):
            # 每折每类固定一次随机顺序，各档训练子集嵌套。
            tr_info = []
            z = np.empty((len(y), 5))
            learn = []
            for fold, (tr, te) in enumerate(fold0, 1):
                rng = np.random.default_rng(917 + 10000 * seed + fold)
                take = []
                for j in range(5):
                    cur = rng.permutation(tr[y[tr] == j])
                    take.extend(cur[: max(1, round(len(cur) * ratio))])
                take = np.sort(take)
                m = fit(select(ff, take), y[take], text)
                tr_info.append(len(take))
                z[te] = predict(m, select(ff, te))
                learn.extend(predict(m, select(ff, take)).argmax(1) == y[take])
            result.append(
                dict(
                    ratio=ratio,
                    repeat=seed + 1,
                    mean_n=float(np.mean(tr_info)),
                    train_acc=float(np.mean(learn)),
                    test_correct=int((z.argmax(1) == y).sum()),
                    test_acc=float((z.argmax(1) == y).mean()),
                )
            )
    return result


def main(cache=CACHE, res=RESULTS, models=MODELS):
    res.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    full, allf, keep, meta, ff, y, text = data(cache)
    old = rows(PROTOCOL / "v1.csv")
    assert [r["id"] for r in full] == [r["id"] for r in old]
    pred0 = np.array([ZH.index(old[i]["predicted"]) for i in keep])
    source_splits = kfold(y, 42)
    z, folds, log = out_of_fold(ff, y, text, source_splits, store=models)
    np.testing.assert_array_equal(folds, [int(r["test_fold"]) for r in meta])
    report = {
        "baseline": metrics(y, pred0),
        "main": metrics(y, z.argmax(1)),
        "paired": paired(y, pred0, z.argmax(1)),
    }
    table(res / "folds.csv", log)
    table(res / "class_metrics.csv", report["main"]["by_class"])
    # 7 张附图也沿用同源组的测试折，只计 149 张代表图。
    rawfold = np.array([int(r["test_fold"]) for r in full])
    a = np.zeros((3, len(full), 5))
    margins = np.zeros((len(full), 10))
    for i in range(1, 6):
        ix = np.flatnonzero(rawfold == i)
        parts = predict(load_model(models / f"fold_{i}.npz"), select(allf, ix), True)
        a[:, ix, :] = np.stack(parts[:3])
        margins[ix] = parts[3]
    np.testing.assert_allclose(z, a[0, keep], atol=1e-8)
    out = predict_rows(full, a[0], rawfold)
    for i, r in enumerate(out):
        r.update(
            v1_predicted=old[i]["predicted"], svm=ZH[a[1, i].argmax()], text=ZH[a[2, i].argmax()]
        )
    table(res / "predictions.csv", out)
    table(res / "errors.csv", [r for r in out if r["scored"] and not r["correct"]])
    np.savez_compressed(
        res / "score_parts.npz",
        ids=[r["id"] for r in full],
        total=a[0],
        supervised=a[1],
        language=a[2],
        margins=margins,
    )
    table(
        res / "confusion.csv",
        [dict(true=ZH[i], **dict(zip(ZH, r))) for i, r in enumerate(report["main"]["matrix"])],
    )
    print("main", summary("main", y, z), flush=True)
    # 旧版在每一折先留出验证集选训练轮次。此项只用与旧版 train 一致的图训练。
    small = [
        (np.array([i for i, r in enumerate(meta) if r["fold_" + str(j)] == "train"]), te)
        for j, (_, te) in enumerate(source_splits, 1)
    ]
    zsub, _, _ = out_of_fold(ff, y, text, small)
    report["same_train"] = metrics(y, zsub.argmax(1))
    table(res / "same_train.csv", predict_rows(meta, zsub, folds))
    clean = [
        summary("v1_cnn", y, pred0),
        summary("v2_same_train", y, zsub),
        summary("text_only", y, lang_score(ff, text)),
    ]
    for tag, color, branches, alpha in [
        ("color_only", 1, (), 0),
        ("conv_only", 0, ("conv",), 0),
        ("sig_only", 0, ("sig",), 0),
        ("vit_only", 0, ("vit",), 0),
        ("deep_only", 0, ("sig", "vit", "conv"), 0),
        ("no_color", 0, ("sig", "vit", "conv"), 0.55),
        ("no_text", 0.5, ("sig", "vit", "conv"), 0),
        ("no_conv", 0.5, ("sig", "vit"), 0.55),
        ("no_vit", 0.5, ("sig", "conv"), 0.55),
        ("no_sig_or_text", 0.5, ("vit", "conv"), 0),
    ]:
        v, _, _ = out_of_fold(ff, y, text, source_splits, (color, 3.0, alpha), branches)
        clean.append(summary(tag, y, v))
    clean.append(summary("v2_full", y, z))
    table(res / "ablation.csv", clean)
    b = rows(PROTOCOL / "v1_repeat.csv")
    trials = []
    trial_rows = []
    trial_correct = []
    for s in DEV + CHECK:
        v, f, _ = out_of_fold(ff, y, text, kfold(y, s))
        phase = "explore" if s in DEV else "check"
        v1 = [r for r in b if int(r["seed"]) == s]
        if s in DEV:
            assert [r["id"] for r in v1] == [r["id"] for r in meta]
            np.testing.assert_array_equal(f, [int(r["fold"]) for r in v1])
        else:
            trial_correct.append(v.argmax(1) == y)
        trials.append(
            dict(
                stage=phase,
                seed=s,
                v1_correct=sum(int(r["correct"]) for r in v1) if v1 else "",
                **summary("stratified", y, v),
            )
        )
        trial_rows.extend([dict(seed=s, stage=phase, **r) for r in predict_rows(meta, v, f)])
    table(res / "split_summary.csv", trials)
    table(res / "split_predictions.csv", trial_rows)
    for phase in ["explore", "check"]:
        report[phase] = describe([d["accuracy"] for d in trials if d["stage"] == phase])
    report["v1_explore"] = describe(
        [d["v1_correct"] / len(y) for d in trials if d["stage"] == "explore"]
    )
    stable = np.array(trial_correct).sum(axis=0)
    table(
        res / "stability.csv",
        [
            dict(
                id=r["id"],
                true=ZH[y[i]],
                correct_10=int(stable[i]),
                same_error_all=int(stable[i] == 0),
            )
            for i, r in enumerate(meta)
        ],
    )
    report["stable_10"] = int((stable == 10).sum())
    report["wrong_10"] = int((stable == 0).sum())
    group_rows = []
    stress = []
    for k in (65, 40, 90):
        groups, split = Group(y, ff["d2_emb"], k)
        v, f, _ = out_of_fold(ff, y, text, split)
        report["group_" + str(k)] = metrics(y, v.argmax(1))
        sizes = np.bincount(groups)
        stress.append(
            dict(
                n_groups=k,
                max_size=int(sizes.max()),
                singleton=int((sizes == 1).sum()),
                fivefold_sizes=" ".join([str(len(te)) for tr, te in split]),
                **summary("group", y, v),
            )
        )
        group_rows.extend(
            [
                dict(n_groups=k, cluster=int(groups[i]), **r)
                for i, r in enumerate(predict_rows(meta, v, f))
            ]
        )
    table(res / "group_summary.csv", stress)
    table(res / "group_predictions.csv", group_rows)
    v, f, _ = out_of_fold(ff, y, text, LeaveOneOut().split(y))
    report["loo"] = metrics(y, v.argmax(1))
    table(res / "leave_one_out.csv", predict_rows(meta, v, f))
    print(
        "check",
        report["check"],
        "grouped",
        report["group_65"]["correct"],
        "loo",
        report["loo"]["correct"],
        flush=True,
    )
    all_model = fit(ff, y, text)
    np.savez_compressed(models / "all.npz", **all_model)
    dump(res / "metrics.json", report)
    table(res / "learning.csv", learning(ff, y, text, source_splits))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--models", type=Path, default=MODELS)
    args = p.parse_args()
    t = time.perf_counter()
    with threadpool_limits(1):
        main(args.cache, args.results, args.models)
    print("完成", round(time.perf_counter() - t, 2), "s")
