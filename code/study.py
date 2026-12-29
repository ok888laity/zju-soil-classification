"""配对重训与推理。原图及其变换永远共用照片的测试折。"""

import argparse
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from layout import CACHE3, AUDIT
from robust import TRAIN, concat, fit3, predict3, reference_bank, similarity, take
from soil_model import (
    BLOCKS,
    CACHE,
    NAMES,
    ZH,
    dump,
    fit,
    load_features,
    predict,
    predict_rows,
    read_json,
    rows,
    select,
    sha,
    table,
)
from evaluate import data, kfold, metrics, paired, CHECK
from generalize import TAGS, external_meta
from transfer import extra_meta
from lighting import NOVEL
from challenge import CHALLENGE
from newdata import kept
from newaudit import replay

HIST = CHECK + list(range(20270201, 20270221))
NEW = list(range(37001, 37051))
STRESS = list(TAGS) + list(NOVEL)
SCENES = ["近景", "场景", "图文"]


def course(cache=CACHE):
    full, features, keep, meta, x, y, text = data(cache)
    bank = {"original": x}
    for tag in TRAIN[1:]:
        bank[tag] = load_features(cache / f"stress_{tag}.npz", meta)
    return full, features, meta, y, text, bank


def transformations(bank, meta, cache=CACHE, cache3=CACHE3):
    for tag in STRESS:
        if tag not in bank:
            bank[tag] = load_features(cache / f"stress_{tag}.npz", meta)
    for tag in CHALLENGE:
        bank[tag] = load_features(cache3 / f"challenge_{tag}.npz", meta)
    return bank


def compare(y, base, best):
    p = base.argmax(1)
    q = best.argmax(1)
    return dict(base=metrics(y, p), v3=metrics(y, q), change=paired(y, p, q))


def condensed(tag, c):
    return dict(
        test=tag,
        n=c["base"]["n"],
        v2_count=c["base"]["correct"],
        v3_count=c["v3"]["correct"],
        v2=c["base"]["accuracy"],
        v3=c["v3"]["accuracy"],
        delta_pp=c["change"]["pp_difference"],
        fixed=c["change"]["corrected"],
        lost=c["change"]["lost"],
        p_exact=c["change"]["mcnemar_exact_p"],
        v2_macro_f1=c["base"]["macro_f1"],
        v3_macro_f1=c["v3"]["macro_f1"],
    )


def observations(test, meta, base, z, aux, folds=None):
    output = []
    for j, r in enumerate(predict_rows(meta, z, folds)):
        mono = bool(aux["gray"][j])
        source = meta[j].get("dataset", meta[j].get("domain", "course"))
        output.append(
            dict(
                test=test,
                source=source,
                **r,
                previous=ZH[base[j].argmax()],
                previous_ok=int(base[j].argmax() == NAMES.index(meta[j]["category"])),
                head_A=ZH[aux["a"][j].argmax()],
                head_B=ZH[aux["b"][j].argmax()],
                gray_route=int(mono),
                mixture="" if mono else float(aux["w"][j]),
                max_cosine=float(aux["sim"][j]),
                atypical=int(aux["warn"][j]),
            )
        )
    return output


def evaluate3(m0, m, ref, x):
    old = predict(m0, x)
    v = predict3(m, x, True)
    v["sim"], v["warn"] = similarity(ref, x)
    return old, v


def bootstrap(y, b0, b1, seed=326, draws=10000):
    """以照片为抽样单位。不同变化条件下同一张照片的对错随同抽取。"""
    ok0 = b0.argmax(-1) == y
    ok1 = b1.argmax(-1) == y
    z = np.array([ok0.mean(0), ok1.mean(0)])
    rng = np.random.default_rng(seed)
    ii = rng.integers(0, len(y), size=(draws, len(y)))
    diff = (z[1] - z[0])[ii].mean(1) * 100
    return dict(
        n_originals=len(y),
        variants=len(b1),
        v2=float(ok0.mean()),
        v3=float(ok1.mean()),
        delta=float((ok1.mean() - ok0.mean()) * 100),
        boot95_pp=np.quantile(diff, [0.025, 0.975]).tolist(),
        always_v2=int(ok0.all(0).sum()),
        always_v3=int(ok1.all(0).sum()),
        resamples=draws,
    )


def main_folds(bank, y, text, meta, full, features, res, models, all_tests=True):
    variants = ["original"] + (STRESS + CHALLENGE if all_tests else [])
    splits = kfold(y, 42)
    old = np.zeros((len(variants), len(y), 5))
    z = np.zeros_like(old)
    stats = {}
    folds = np.zeros(len(y), int)
    allpred = np.zeros((len(full), 5))
    allfolds = np.array([int(r["test_fold"]) for r in full])
    training = []
    for fi, (tr, te) in enumerate(splits, 1):
        assert not np.intersect1d(tr, te).size and not folds[te].any()
        assert {int(meta[i]["test_fold"]) for i in te} == {fi}
        assert not {meta[k]["group"] for k in tr} & {
            full[j]["group"] for j in np.where(allfolds == fi)[0]
        }
        folds[te] = fi
        m0 = fit(select(bank["original"], tr), y[tr], text)
        m = fit3(bank, y, tr, text)
        ref = reference_bank(take(bank["original"], tr))
        np.savez_compressed(models / f"fold_{fi}.npz", **m)
        allpred[allfolds == fi] = predict3(m, take(features, allfolds == fi))
        batch = concat([select(bank[k], te) for k in variants], BLOCKS)
        b, parts = evaluate3(m0, m, ref, batch)
        old[:, te] = b.reshape(len(variants), len(te), 5)
        z[:, te] = parts["z"].reshape(len(variants), len(te), 5)
        for k, values in parts.items():
            if k not in stats:
                stats[k] = np.zeros((len(variants), len(y)) + values.shape[1:], values.dtype)
            stats[k][:, te] = values.reshape((len(variants), len(te)) + values.shape[1:])
        learn = predict3(m, take(bank["original"], tr))
        training.append(
            dict(
                fold=fi,
                train=len(tr),
                test=len(te),
                train_right=int((learn.argmax(1) == y[tr]).sum()),
                v2_right=int((old[0, te].argmax(1) == y[te]).sum()),
                v3_right=int((z[0, te].argmax(1) == y[te]).sum()),
                sv_normal=int(m["normal_support"].sum()),
                sv_augmented=int(m["mixed_support"].sum()),
                sv_gray=int(m["gray_support"].sum()),
            )
        )
    assert (folds > 0).all()
    np.testing.assert_allclose(allpred[[int(r["scored"]) == 1 for r in full]], z[0], atol=1e-8)
    table(res / "training.csv", training)
    table(res / "predictions_156.csv", predict_rows(full, allpred, allfolds))
    cases = []
    info = {}
    for i, tag in enumerate(variants):
        p = observations(tag, meta, old[i], z[i], {k: a[i] for k, a in stats.items()}, folds)
        if i == 0:
            table(res / "predictions.csv", p)
            table(res / "errors.csv", [r for r in p if not r["correct"]])
        else:
            cases.extend(p)
        info[tag] = compare(y, old[i], z[i])
    table(res / "conditions.csv", [condensed(tag, c) for tag, c in info.items()])
    table(res / "by_class.csv", info["original"]["v3"]["by_class"])
    table(
        res / "confusion.csv",
        [
            dict(true=ZH[i], **dict(zip(ZH, r)))
            for i, r in enumerate(info["original"]["v3"]["matrix"])
        ],
    )
    dump(res / "conditions.json", info)
    if all_tests:
        table(res / "stress_predictions.csv", cases)
        byset = {}
        subsets = {
            "training_light": TRAIN[1:5],
            "extra_light": NOVEL,
            "gray": ["gray"],
            "other": ["blur", "rot90", "jpeg"],
            "twelve": STRESS,
            "new6": CHALLENGE,
            "new6_with_original": ["original"] + CHALLENGE,
        }
        for name, tags in subsets.items():
            ids = [variants.index(k) for k in tags]
            byset[name] = bootstrap(y, old[ids], z[ids])
        dump(res / "pooled.json", byset)
        ablate = []
        for key, v in [
            ("V2", old),
            ("A", stats["a"]),
            ("B", stats["b"]),
            ("fusion", stats["color"]),
            ("V3", z),
        ]:
            correct = v.argmax(-1) == y
            ablate.append(
                dict(
                    model=key,
                    original=int(correct[0].sum()),
                    train_light=float(correct[1:5].mean()),
                    mono=int(correct[variants.index("gray")].sum()),
                    new6=float(correct[-6:].mean()),
                )
            )
        table(res / "ablation.csv", ablate)
    print("Main folds", condensed("original", info["original"]), flush=True)
    return info, old, z


def fulltrain(bank, y, text, models):
    m = fit3(bank, y, np.arange(len(y)), text)
    ref = reference_bank(bank["original"])
    np.savez_compressed(models / "all.npz", **m)
    np.savez_compressed(models / "reference.npz", **ref)
    return fit(bank["original"], y, text), m, ref


def outside(trained, res, cache=CACHE, cache3=CACHE3):
    for k, h in read_json(AUDIT / "locked.json").items():
        if sha(AUDIT / k) != h:
            raise ValueError(k)
    testmeta = replay()[0]
    assert testmeta == kept()
    aux = rows(AUDIT / "strata.csv")
    assert [(r["id"], r["category"]) for r in aux] == [(r["id"], r["category"]) for r in testmeta]
    subsets = {
        "external": external_meta("external"),
        "fresh": extra_meta(),
        "proxy": external_meta("proxy"),
        "unseen": testmeta,
    }
    info = {}
    cases = []
    checks = []
    for name, meta in subsets.items():
        x = load_features((cache3 if name == "unseen" else cache) / (name + ".npz"), meta)
        y = np.array([NAMES.index(r["category"]) for r in meta])
        old, parts = evaluate3(*trained, x)
        z = parts["z"]
        obs = observations(name, meta, old, z, parts)
        info[name] = compare(y, old, z)
        for j, r in enumerate(obs):
            r["scene"] = aux[j]["scene"] if name == "unseen" else ""
        cases.extend(obs)
        masks = {name: np.ones(len(y), bool)}
        if name == "unseen":
            for tag in SCENES:
                ix = np.array([r["scene"] == tag for r in obs])
                info[tag] = compare(y[ix], old[ix], z[ix])
                masks[tag] = ix
        for tag, ix in masks.items():
            warn = parts["warn"] & ix
            checks.append(
                dict(
                    test=tag,
                    n=int(ix.sum()),
                    warned=int(warn.sum()),
                    correct_all=int((z[ix].argmax(1) == y[ix]).sum()),
                    correct_warned=int((z[warn].argmax(1) == y[warn]).sum()),
                )
            )
        print(
            "Outside",
            name,
            info[name]["base"]["correct"],
            info[name]["v3"]["correct"],
            len(y),
            flush=True,
        )
    table(res / "external_predictions.csv", cases)
    table(res / "external.csv", [condensed(tag, c) for tag, c in info.items()])
    table(res / "similarity.csv", checks)
    table(
        res / "external_classes.csv",
        [
            dict(test=tag, model=m, **r)
            for tag, c in info.items()
            for m in ["base", "v3"]
            for r in c[m]["by_class"]
        ],
    )
    dump(res / "external.json", info)
    return info


def make_basic(res, models, all_tests, cache=CACHE, cache3=CACHE3):
    res.mkdir(exist_ok=True, parents=True)
    models.mkdir(exist_ok=True, parents=True)
    full, f, meta, y, t, bank = course(cache)
    if all_tests:
        transformations(bank, meta, cache, cache3)
    info, old, z = main_folds(bank, y, t, meta, full, f, res, models, all_tests)
    trained = fulltrain(bank, y, t, models)
    if all_tests:
        outside(trained, res, cache, cache3)
    return bank, y, t, meta, old, z


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    with threadpool_limits(1):
        make_basic(args.out / "results", args.out / "models", args.full)
