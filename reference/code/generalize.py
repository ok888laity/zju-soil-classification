"""对冻结模型做跨图库或受控扰动检验，禁止用外部标签训练或按分数选择图片。"""

import argparse
from pathlib import Path

import numpy as np
from evaluate import data, metrics, paired, summary
from soil_model import (
    CACHE,
    MODELS,
    NAMES,
    PROTOCOL,
    RESULTS,
    ZH,
    dump,
    load_features,
    load_model,
    predict,
    predict_rows,
    rows,
    select,
    table,
)
from threadpoolctl import threadpool_limits

TAGS = ("dark", "bright", "warm", "cool", "blur", "gray", "rot90", "jpeg")


def external_meta(name):
    if name == "external":
        return [r for r in rows(PROTOCOL / "external.csv") if r["status"] == "kept"]
    if name == "proxy":
        return rows(PROTOCOL / "proxy.csv")
    raise KeyError(name)


def external(name, cache=CACHE, res=RESULTS, models=MODELS):
    model = load_model(models / "all.npz")
    assert int(model["n"]) == 149
    meta = external_meta(name)
    # 固定的五列始终全部参与排序。真实类别只用于计分。
    ff = load_features(cache / (name + ".npz"), meta)
    z, u, t, _ = predict(model, ff, True)
    y = np.array([NAMES.index(r["category"]) for r in meta])
    yp = z.argmax(1)
    comp = rows(PROTOCOL / ("v1_" + name + ".csv"))
    assert [r["id"] for r in comp] == [r["id"] for r in meta]
    y0 = np.array([ZH.index(r["v1_predicted"]) for r in comp])
    result = predict_rows(meta, z)
    for i, r in enumerate(result):
        r.update(
            svm=ZH[u[i].argmax()],
            text=ZH[t[i].argmax()],
            v1_predicted=ZH[y0[i]],
            source=meta[i].get("domain", "ai4a-lab"),
        )
    table(res / (name + "_predictions.csv"), result)
    info = {"v2": metrics(y, yp), "v1": metrics(y, y0), "paired": paired(y, y0, yp)}
    # 类别缺失时仅按实际出现的真值类别汇总，不把缺失类别当作 0。
    table(res / (name + "_class.csv"), info["v2"]["by_class"])
    table(
        res / (name + "_confusion.csv"),
        [
            dict(true=ZH[j], **dict(zip(ZH, values)))
            for j, values in enumerate(info["v2"]["matrix"])
            if sum(values) > 0
        ],
    )
    if name == "proxy":
        domains = np.array([r["domain"] for r in meta])
        by_site = [
            dict(
                domain=d,
                label=ZH[y[domains == d][0]],
                n=int((domains == d).sum()),
                correct=int(np.sum(yp[domains == d] == y[domains == d])),
                accuracy=float(np.mean(yp[domains == d] == y[domains == d])),
            )
            for d in sorted(set(domains))
        ]
        table(res / "proxy_sites.csv", by_site)
        info["site_count"] = len(by_site)
        info["mean_site_accuracy"] = float(np.mean([r["accuracy"] for r in by_site]))
    dump(res / (name + "_metrics.json"), info)
    print(
        name,
        len(y),
        "baseline",
        info["v1"]["correct"],
        "new",
        info["v2"]["correct"],
        info["v2"]["matrix"],
        flush=True,
    )


def stress(cache=CACHE, res=RESULTS, models=MODELS):
    _, _, _, meta, x, y, _ = data(cache)
    fold = np.array([int(r["test_fold"]) for r in meta])
    stats = []
    texts = []
    base = None
    for tag in ("original",) + TAGS:
        aa = load_features(cache / f"stress_{tag}.npz", meta) if tag != "original" else x
        z = np.zeros((len(meta), 5))
        for i in range(1, 6):
            ix = np.flatnonzero(fold == i)
            net = load_model(models / f"fold_{i}.npz")
            z[ix] = predict(net, select(aa, ix))
        if tag == "original":
            base = z.argmax(1)
        stats.append(
            dict(
                **summary(tag, y, z),
                changed=int((z.argmax(1) != base).sum()),
                **paired(y, base, z.argmax(1)),
            )
        )
        texts.extend(dict(test=tag, **r) for r in predict_rows(meta, z, fold))
        print(tag, stats[-1]["correct"])
    table(res / "stress.csv", stats)
    table(res / "stress_predictions.csv", texts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tests", nargs="+", choices=("external", "proxy", "stress"))
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--models", type=Path, default=MODELS)
    args = parser.parse_args()
    with threadpool_limits(1):
        for name in args.tests:
            if name == "stress":
                stress(args.cache, args.results, args.models)
            else:
                external(name, args.cache, args.results, args.models)
