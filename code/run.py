"""从缓存重训，输出到新目录并逐图核对。默认执行课程五折、全量拟合、学习曲线和 t-SNE。"""

import argparse
from datetime import datetime
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
from layout import ROOT, CACHE3, PROTOCOL3, AUDIT, RESULTS3, MODELS3
from soil_model import CACHE, SHORT, ZH, PROTOCOL, rows, read_json, sha, dump
from challenge import CHALLENGE
from study import make_basic, STRESS, NEW
from robust import load3, predict3, take, DEFAULT3, CANDIDATES
from stability import stability
from interpreting import embedding, learncurve
from newaudit import replay


def require(ok, message):
    if not ok:
        raise ValueError(message)


def preflight():
    for line in (PROTOCOL3 / "locked.sha256").read_text().splitlines():
        h, name = line.split(maxsplit=1)
        require(sha(PROTOCOL3 / name) == h, name)
    for name, h in read_json(AUDIT / "locked.json").items():
        require(sha(AUDIT / name) == h, name)
    k, counts = replay()
    require(len(k) == 152 and {r["dataset"] for r in k} == {"ls"}, "第三批图组")
    manifest = rows(PROTOCOL / "manifest.csv")
    by = defaultdict(set)
    for r in manifest:
        by[r["group"]].add(r["test_fold"])
    require(
        len(manifest) == 156 and len(by) == 149 and all(len(v) == 1 for v in by.values()),
        "课程划分",
    )
    require(sum(int(r["scored"]) for r in manifest) == 149, "课程计数")
    require(
        not {r["sha256"] for r in k} & {r["sha256"] for r in manifest}, "课程和第三批存在精确重复"
    )


def match_files(res, full=False, repeats=False, tolerance=1e-6):
    files = ["predictions", "predictions_156", "training", "learning"]
    if full:
        files += ["stress_predictions", "external_predictions", "ablation", "similarity"]
    if repeats:
        files += [
            "split_predictions",
            "splits",
            "clusters",
            "nested_choices",
            "nested_grid",
            "nested",
        ]
    totals = {}
    for name in files:
        a = rows(RESULTS3 / (name + ".csv"))
        b = rows(res / (name + ".csv"))
        require(len(a) == len(b) and len(a) > 0, name)
        require(a[0].keys() == b[0].keys(), name + " 表头")
        for j, (r, s) in enumerate(zip(a, b, strict=True)):
            for k, v in r.items():
                if v == s[k]:
                    continue
                try:
                    va, vb = float(v), float(s[k])
                except ValueError:
                    raise ValueError(f"{name} 第 {j + 1} 行的 {k} 不同") from None
                require(abs(va - vb) <= tolerance, f"{name} 第 {j + 1} 行的 {k} 有变化")
        totals[name] = len(a)
    return totals


def counts(res, full, repeats):
    report = {}
    for fname in ["predictions"] + (["stress_predictions", "external_predictions"] if full else []):
        records = rows(res / (fname + ".csv"))
        groups = defaultdict(list)
        for r in records:
            v = [float(r["score_" + k]) for k in SHORT]
            require(
                len(v) == 5 and np.isfinite(v).all() and ZH[np.argmax(v)] == r["predicted"], r["id"]
            )
            require(int(r["correct"]) == int(r["true"] == r["predicted"]), r["id"])
            groups[r["test"]].append(r)
        for name, rs in groups.items():
            require(len(rs) == len({r["id"] for r in rs}), name)
            if fname == "stress_predictions":
                require(len(rs) == 149 and name in STRESS + CHALLENGE, name)
            report[name] = [sum(int(r["correct"]) for r in rs), len(rs)]
    require(report["original"] == [145, 149], "主五折")
    if full:
        require(
            report["external"] == [264, 291]
            and report["fresh"] == [120, 133]
            and report["proxy"] == [26, 30]
            and report["unseen"] == [49, 152],
            "跨图库",
        )
        require(len(report) == 23, "测试条件数")
    if repeats:
        sp = rows(res / "split_predictions.csv")
        require(
            len(sp) == 83 * 149 and len({(r["test"], r["id"]) for r in sp}) == 83 * 149,
            "重复验证记录",
        )
        sums = defaultdict(Counter)
        for r in sp:
            if r["reselected"]:
                require(int(r["test"]) in NEW[:10], "外折选参")
            for k in ("v2", "v3", "reselected"):
                sums[r["test"]][k] += int(r["true"] == r[k])
        for r in rows(res / "splits.csv"):
            for k in ("v2", "v3"):
                require(sums[r["test"]][k] == int(r[k + "_count"]), r["test"])
        for r in rows(res / "nested.csv"):
            require(sums[r["seed"]]["reselected"] == int(r["nested"]), r["seed"])
        require(len(rows(res / "nested_grid.csv")) == len(CANDIDATES) * 10 * 5, "候选参数记录")
    return report


def run(args):
    if not __debug__:
        raise RuntimeError("核验需保留断言，请勿使用 Python -O")
    preflight()
    repeats = args.full or args.repeat
    base = args.out or ROOT / "work" / datetime.now().strftime("run-%Y%m%d-%H%M%S-%f")
    base.mkdir(parents=True, exist_ok=False)
    res, models = base / "results", base / "models"
    bank, y, t, meta, old, z = make_basic(res, models, args.full, args.cache, args.cache3)
    learncurve(res, args.cache)
    embedding(res)
    if repeats:
        stability(res, args.cache)
    report = counts(res, args.full, repeats)
    check = match_files(res, args.full, repeats, args.atol)
    maxerr = 0.0
    for f in range(1, 6):
        name = f"fold_{f}.npz"
        prev = load3(MODELS3 / name) if (MODELS3 / name).exists() else None
        got = load3(models / name)
        pos = np.array([int(r["test_fold"]) == f for r in meta])
        require(int(got["n"]) == int((~pos).sum()), name)
        vv = predict3(got, take(bank["original"], pos))
        np.testing.assert_allclose(vv, z[0, pos], atol=1e-8)
        if prev is not None:
            v = predict3(prev, take(bank["original"], pos))
            maxerr = max(maxerr, float(np.max(np.abs(v - vv))))
            np.testing.assert_allclose(v, vv, atol=args.atol)
    full = load3(MODELS3 / "all.npz")
    require(int(full["n"]) == 149, "部署训练数")
    np.testing.assert_allclose(full["config"], DEFAULT3)
    np.testing.assert_allclose(
        predict3(full, bank["original"]),
        predict3(load3(models / "all.npz"), bank["original"]),
        atol=args.atol,
    )
    result = dict(
        scope="full" if args.full else "repeat" if repeats else "main",
        datasets=report,
        checked_rows=check,
        max_fold_score_difference=maxerr,
        fit_count=149,
    )
    if repeats:
        result["repetition"] = read_json(res / "stability.json")
    dump(base / "verified.json", result)
    print("核验通过。主五折", report["original"], "结果文件", base / "verified.json")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true", help="另做换划分、扰动及外测，需要完整缓存")
    p.add_argument("--repeat", action="store_true", help="另做 83 组对照和 10 次外折内选参")
    p.add_argument("--cache", type=Path, default=CACHE, help="原有图像及光照特征")
    p.add_argument("--cache3", type=Path, default=CACHE3, help="本次新增的照片特征")
    p.add_argument("--out", type=Path, help="必须是新建目录")
    p.add_argument("--atol", type=float, default=1e-6)
    with threadpool_limits(1):
        run(p.parse_args())
