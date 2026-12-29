"""附加的多来源学习试验。在来源内分折，独立留出后，逐档加入已标注样本。"""

import argparse
from pathlib import Path

import numpy as np
from evaluate import data, describe, kfold, metrics, summary
from generalize import external_meta
from soil_model import (
    BLOCKS,
    CACHE,
    MODELS,
    NAMES,
    PROTOCOL,
    RESULTS,
    SHORT,
    ZH,
    dump,
    fit,
    load_features,
    load_model,
    predict,
    predict_rows,
    rows,
    table,
)
from threadpoolctl import threadpool_limits

STEPS = ["0", "5", "10", "20", "all"]


def both(cache):
    _, _, _, a, fa, ya, t = data(cache)
    b = external_meta("external")
    fb = load_features(cache / "external.npz", b)
    yb = np.array([NAMES.index(r["category"]) for r in b])
    f = {k: np.concatenate((fa[k], fb[k])) for k in BLOCKS}
    assert {r["id"] for r in a}.isdisjoint({r["id"] for r in b})
    return a + b, f, np.r_[ya, yb], len(a), t


def take(ff, ix):
    return {k: ff[k][ix] for k in BLOCKS}


def joint(cache, res, models):
    models.mkdir(exist_ok=True, parents=True)
    meta, ff, y, n, text = both(cache)
    tests = []
    picked = []
    out = []
    predictions = []
    from evaluate import CHECK

    for seed in [42] + CHECK:
        za = np.zeros((len(STEPS), len(y), 5))
        fo = np.zeros(len(y), int)
        logs = []
        a = kfold(y[:n], seed)
        b = kfold(y[n:], seed)
        for fold, ((tr1, te1), (tr2, te2)) in enumerate(zip(a, b), 1):
            tr2 = tr2 + n
            test = np.r_[te1, te2 + n]
            assert not np.any(fo[test])
            fo[test] = fold
            rng = np.random.default_rng(seed * 10 + fold)
            order = [rng.permutation(tr2[y[tr2] == j]) for j in [0, 2, 4]]
            for step, budget in enumerate(STEPS):
                chosen = np.sort(
                    np.concatenate([v if budget == "all" else v[: int(budget)] for v in order])
                )
                train = np.r_[tr1, chosen]
                assert not np.intersect1d(test, train).size
                m = fit(take(ff, train), y[train], text)
                za[step, test] = predict(m, take(ff, test))
                logs.append(
                    dict(
                        seed=seed,
                        fold=fold,
                        budget=budget,
                        n_course=len(tr1),
                        n_added=len(chosen),
                        selected=" ".join(meta[j]["id"] for j in chosen),
                    )
                )
        assert np.all(fo > 0)
        picked.extend(logs)
        for j, z in enumerate(za):
            o = {"seed": seed, "budget": STEPS[j]}
            for part, sl in [
                ("course", slice(None, n)),
                ("added", slice(n, None)),
                ("all", slice(None)),
            ]:
                out.append(dict(**o, **summary(part, y[sl], z[sl])))
            if seed == 42:
                predictions.extend(
                    [
                        dict(**o, **r)
                        for r in predict_rows(
                            [{key: r[key] for key in ("id", "category")} for r in meta], z, fo
                        )
                    ]
                )
                print(
                    "budget",
                    STEPS[j],
                    "course,added,total",
                    [d["correct"] for d in out[-3:]],
                    flush=True,
                )
            tests.extend(
                [
                    dict(
                        seed=seed,
                        budget=STEPS[j],
                        id=r["id"],
                        fold=int(fo[i]),
                        true=ZH[y[i]],
                        predicted=ZH[z[i].argmax()],
                        correct=int(z[i].argmax() == y[i]),
                    )
                    for i, r in enumerate(meta)
                ]
            )
        print(seed, int((za[-1].argmax(1) == y).sum()), flush=True)
    table(res / "joint_by_split.csv", out)
    table(res / "joint_training_ids.csv", picked)
    table(res / "joint_predictions.csv", predictions)
    table(res / "joint_all_predictions.csv", tests)
    stats = []
    for cost in STEPS:
        for tag in ["course", "added", "all"]:
            records = [r for r in out if r["budget"] == cost and r["test"] == tag]
            v = records[0]
            checks = records[1:]
            stats.append(
                dict(
                    budget=cost,
                    test=tag,
                    n=v["n"],
                    correct_42=v["correct"],
                    accuracy_42=v["accuracy"],
                    macro_recall_42=v["macro_recall"],
                    **describe([r["accuracy"] for r in checks]),
                    **{
                        f"mean_recall_{k}": float(np.mean([r[f"recall_{k}"] for r in checks]))
                        if v[f"recall_{k}"] != ""
                        else ""
                        for k in SHORT
                    },
                )
            )
    table(res / "joint_summary.csv", stats)
    model = fit(ff, y, text)
    np.savez_compressed(models / "joint_440.npz", **model)
    proxy = external_meta("proxy")
    z = predict(model, load_features(cache / "proxy.npz", proxy))
    table(res / "joint_proxy.csv", predict_rows(proxy, z))
    print("proxy", sum(r["correct"] for r in predict_rows(proxy, z)), flush=True)


def extra_meta():
    return [r for r in rows(PROTOCOL / "extra/groups.csv") if r["status"] == "kept"]


def encode_extra(cache, device):
    from encode import DEVICE, extract, save_features
    from fresh_scan import fresh_images

    meta = extra_meta()
    save_features(
        cache / "fresh.npz", meta, extract(list(fresh_images(meta)), device=device or DEVICE)
    )


def run_extra(cache, res, models):
    meta = extra_meta()
    f = load_features(cache / "fresh.npz", meta)
    y = np.array([NAMES.index(r["category"]) for r in meta])
    outcomes = []
    allpred = []
    info = {}
    for key, fn in [("main", "all"), ("augmented", "light_all"), ("joint", "joint_440")]:
        z = predict(load_model(models / (fn + ".npz")), f)
        info[key] = metrics(y, z.argmax(1))
        for lab in ["all"] + sorted(set(r["dataset"] for r in meta)):
            take = np.array([lab == "all" or r["dataset"] == lab for r in meta])
            if not np.any(take):
                continue
            outcomes.append(dict(model=key, **summary(lab, y[take], z[take])))
        allpred.extend(
            [
                dict(model=key, dataset=meta[i]["dataset"], **r)
                for i, r in enumerate(predict_rows(meta, z))
            ]
        )
        print(key, len(meta), info[key]["correct"], info[key]["matrix"], flush=True)
    table(res / "fresh_scores.csv", outcomes)
    table(res / "fresh_predictions.csv", allpred)
    dump(res / "fresh.json", info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parts", nargs="+", choices=["train", "encode", "test"])
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--models", type=Path, default=MODELS)
    p.add_argument("--device")
    args = p.parse_args()
    with threadpool_limits(1):
        for name in args.parts:
            if name == "encode":
                encode_extra(args.cache, args.device)
            else:
                {"train": joint, "test": run_extra}[name](args.cache, args.results, args.models)
