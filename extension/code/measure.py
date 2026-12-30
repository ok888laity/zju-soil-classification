"""分来源统计全量命中率、均衡召回率、置信筛选覆盖率及配对变化。"""

from math import sqrt
import numpy as np
from soil_io import CODES, NAMES, margin, labels, write, DEV


def wilson(k, n):
    if not n:
        return ("", "")
    z = 1.959963984540054
    p = k / n
    c = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / c
    delta = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / c
    return max(0.0, mid - delta), min(1.0, mid + delta)


def thresholds(scores, y):
    gap = margin(scores)
    correct = scores.argmax(axis=1) == y
    result = {}
    for t in (95, 97, 99):
        result[str(t)] = None
        for level in np.unique(gap):
            retained = gap >= level
            k = int(np.sum(retained))
            if k < 30:
                break
            if int(np.sum(correct & retained)) * 100 >= t * k:
                result[str(t)] = float(level)
                break
    return result


def describe(meta, results, cutoffs):
    y = labels(meta)
    lib = np.array([r["library"] for r in meta])
    shot = np.array([r.get("scene", "") for r in meta])
    groups = {k: lib == k for k in dict.fromkeys(lib.tolist())}
    if "course" in groups:
        groups["earlier"] = np.isin(lib, DEV[1:4])
        groups["dev_external"] = np.isin(lib, DEV[1:])
        for t in ["近景", "场景", "图文"]:
            groups[t] = (lib == "unseen") & (shot == t)
    base = results["V3"].argmax(axis=1) == y
    tables = {k: [] for k in ["metrics", "classes", "confusion", "selective"]}
    for method, s in results.items():
        if s.shape != (len(meta), 5) or not np.isfinite(s).all():
            raise ValueError(method)
        pred = s.argmax(axis=1)
        ok = pred == y
        gap = margin(s)
        for k, ix in groups.items():
            n = int(ix.sum())
            if not n:
                continue
            df = dict(library=k, version=method)
            tp = int(ok[ix].sum())
            lo, hi = wilson(tp, n)
            top2 = int(
                np.sum(
                    (
                        np.argsort(-s[ix], axis=1, kind="stable")[:, :2] == y[ix, None]
                    ).any(1)
                )
            )
            recalls = []
            for j, c in enumerate(CODES):
                sub = ix & (y == j)
                nj = int(sub.sum())
                kp = int((ok & sub).sum())
                npred = int((ix & (pred == j)).sum())
                cl, ch = wilson(kp, nj)
                r = kp / nj if nj else ""
                if nj:
                    recalls.append(r)
                tables["classes"].append(
                    dict(
                        **df,
                        code=c,
                        label=NAMES[j],
                        n=nj,
                        hits=kp,
                        predictions=npred,
                        recall=r,
                        lo=cl,
                        hi=ch,
                        precision=kp / npred if npred else "",
                    )
                )
                tables["confusion"].append(
                    dict(
                        **df,
                        truth=c,
                        **{
                            key: int(np.sum(sub & (pred == i)))
                            for i, key in enumerate(CODES)
                        },
                    )
                )
            tables["metrics"].append(
                dict(
                    **df,
                    n=n,
                    hits=tp,
                    accuracy=tp / n,
                    lo=lo,
                    hi=hi,
                    observed_classes=len(recalls),
                    mean_recall=np.mean(recalls),
                    top2=top2,
                    corrected=int(np.sum(ix & ok & ~base)),
                    new_errors=int(np.sum(ix & base & ~ok)),
                )
            )
            if method not in cutoffs:
                continue
            for tag, level in cutoffs[method].items():
                chosen = (
                    (ix & (gap >= level)) if level is not None else np.zeros_like(ix)
                )
                nk = int(chosen.sum())
                h = int(np.sum(ok & chosen))
                cl, ch = wilson(h, nk)
                tables["selective"].append(
                    dict(
                        **df,
                        target_percent=tag,
                        threshold=level if level is not None else "",
                        n=n,
                        accepted=nk,
                        review=n - nk,
                        coverage=nk / n,
                        hits=h,
                        errors=nk - h,
                        accuracy=h / nk if nk else "",
                        lo=cl,
                        hi=ch,
                    )
                )
    return tables


def decisions(meta, results, cutoffs):
    y = labels(meta)
    base = results["V3"].argmax(1)
    out = []
    for i, row in enumerate(meta):
        d = dict(**row, truth=NAMES[y[i]])
        for method, v in results.items():
            score = v[i]
            order = np.argsort(-score, kind="stable")
            winner = int(order[0])
            gap = float(margin(v[i : i + 1])[0])
            d[method] = NAMES[winner]
            d[method + "_ok"] = int(winner == y[i])
            d[method + "_gap"] = gap
            if method == "V4":
                d["runner_up"] = NAMES[int(order[1])]
                d["change"] = (
                    "仍正确"
                    if winner == y[i] and base[i] == y[i]
                    else "纠正"
                    if winner == y[i]
                    else "新增错误"
                    if base[i] == y[i]
                    else "仍误判"
                )
                for key, h in cutoffs[method].items():
                    d["accept_" + key] = int(h is not None and gap >= h)
                for k, x in zip(CODES, score, strict=True):
                    d["score_" + k] = float(x)
        out.append(d)
    return out


def export(path, meta, results, cutoffs):
    rows = decisions(meta, results, cutoffs)
    write(path / "predictions.csv", rows)
    wrong = [q for q in rows if not q["V4_ok"]]
    write(path / "errors.csv", wrong, fields=rows[0].keys())
    stats = describe(meta, results, cutoffs)
    for file, table in stats.items():
        write(path / (file + ".csv"), table)
    return stats
