"""由文件摘要、特征匹配和人工复核记录重建新增图库。不会载入预测或训练模型。"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from layout import AUDIT
from soil_model import PROTOCOL, rows, table


def accept(r):
    return (
        int(r["inliers"]) >= 7 and (float(r["texture"]) >= 0.28 or float(r["corr"]) >= 0.69)
    ) or float(r["center"]) >= 0.93


def replay(evidence=AUDIT, output=None, compare=True):
    prior = (
        rows(PROTOCOL / "audit/inventory.csv")
        + rows(PROTOCOL / "audit/proxy_candidates.csv")
        + rows(PROTOCOL / "extra/inventory.csv")
    )
    new = rows(evidence / "inventory.csv")
    inv = {r["id"]: r for r in prior + new}
    assert len(inv) == len(prior) + len(new)
    parent = {k: k for k in inv}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    links = []

    def merge(r, reason):
        a, b = r["a"], r["b"]
        if find(a) != find(b):
            parent[find(a)] = find(b)
            links.append(dict(a=a, b=b, reason=reason))

    for r in rows(evidence / "exact.csv"):
        assert inv[r["a"]]["sha256"] == inv[r["b"]]["sha256"]
        merge(r, "identical")
    review = rows(AUDIT / "manual.csv") if (AUDIT / "manual.csv").exists() else []
    reject = {(r["a"], r["b"]) for r in review if r["action"] == "separate"}
    for r in rows(evidence / "aligned.csv"):
        if accept(r) and (r["a"], r["b"]) not in reject:
            merge(r, "similarity")
    for r in review:
        if r["action"] == "merge":
            merge(r, r["reason"])
    groups = defaultdict(list)
    counts = Counter()
    for k in inv:
        groups[find(k)].append(k)
    info = {}
    for ids in groups.values():
        old = [k for k in ids if not k.startswith("N")]
        batch = [k for k in ids if k.startswith("N")]
        conflict = len({inv[k]["category"] for k in batch}) > 1
        for k in batch:
            status = (
                "unreadable"
                if int(inv[k]["readable"]) == 0
                else "overlap"
                if old
                else "conflict"
                if conflict
                else "kept"
                if k == batch[0]
                else "redundant"
            )
            info[k] = dict(
                status=status,
                lead=(old or batch)[0],
                aliases=" ".join(batch),
                reference=" ".join(old),
            )
            counts[(inv[k]["dataset"], inv[k]["category"], status)] += 1
    result = [dict(**r, **info[r["id"]]) for r in new]
    kept = [r for r in result if r["status"] == "kept"]
    assert len(kept) == len({r["sha256"] for r in kept})
    assert not {r["sha256"] for r in kept} & {r["sha256"] for r in prior}
    if output:
        if output.resolve() == AUDIT.resolve():
            raise ValueError("请另存到工作目录")
        table(output / "groups.csv", result)
        table(output / "links.csv", links)
    if compare:
        assert result == rows(AUDIT / "groups.csv") and links == rows(AUDIT / "links.csv")
    print(
        "候选",
        len(new),
        "保留",
        len(kept),
        dict(Counter(r["status"] for r in result)),
        dict(Counter(r["category"] for r in kept)),
    )
    return kept, counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", type=Path, default=AUDIT)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    _, t = replay(args.evidence, args.out)
    for k, v in sorted(t.items()):
        print(*k, v)
