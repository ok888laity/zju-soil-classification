"""不使用预测，重建五个附加图库的同源图组与评分清单。"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from soil_model import PROTOCOL, rows, table

SUP = PROTOCOL / "extra"
# 人工核对判为误配的 6 个候选。UM232 与 EB176 仅明暗布局相似，余下仅水印/白底部分吻合。
REJECT = {
    ("UM232", "EB176"),
    ("UF108", "EB200"),
    ("UF141", "Y07"),
    ("UF141", "UF107"),
    ("UF141", "UF108"),
    ("UF141", "UF122"),
}


def aligned(record):
    ok = int(record["inliers"]) >= 7 and (
        float(record["texture"]) >= 0.28 or float(record["corr"]) >= 0.69
    )
    return (ok or float(record["center"]) >= 0.93) and (record["a"], record["b"]) not in REJECT


def replay(evidence=SUP, output=None):
    extra = rows(SUP / "inventory.csv")
    known = rows(PROTOCOL / "audit/inventory.csv") + rows(PROTOCOL / "audit/proxy_candidates.csv")
    inv = {r["id"]: r for r in extra + known}
    assert len(extra) == 629 and len(inv) == len(extra) + len(known)
    parent = {k: k for k in inv}
    links = []

    def find(k):
        while k != parent[k]:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def merge(record, reason):
        a, b = record["a"], record["b"]
        if find(a) == find(b):
            return
        links.append(dict(a=a, b=b, reason=reason))
        parent[find(a)] = find(b)

    for r in rows(evidence / "exact.csv"):
        assert inv[r["a"]]["sha256"] == inv[r["b"]]["sha256"]
        merge(r, "exact")
    for r in rows(evidence / "aligned.csv"):
        if aligned(r):
            merge(r, "aligned")
    for r in rows(SUP / "manual.csv"):
        merge(r, r["reason"])
    groups = defaultdict(list)
    for key in inv:
        groups[find(key)].append(key)
    info = {}
    for ids in groups.values():
        prior = [k for k in ids if not k.startswith("U")]
        new = [k for k in ids if k.startswith("U")]
        conflict = len({inv[k]["category"] for k in new}) > 1
        for k in new:
            status = (
                "overlap"
                if prior
                else "conflict"
                if conflict
                else "kept"
                if k == new[0]
                else "redundant"
            )
            info[k] = dict(
                status=status,
                lead=(prior or new)[0],
                aliases=" ".join(new),
                reference=" ".join(prior),
            )
    result = [{**r, **info[r["id"]]} for r in extra]
    kept = [r for r in result if r["status"] == "kept"]
    assert len(set(r["sha256"] for r in kept)) == len(kept)
    assert not {r["sha256"] for r in kept} & {r["sha256"] for r in known}
    if output:
        if output.resolve() == SUP.resolve():
            raise ValueError("请使用新的输出路径，避免覆盖冻结清单。")
        table(output / "groups.csv", result)
        table(output / "links.csv", links)
    assert links == rows(SUP / "links.csv") and result == rows(SUP / "groups.csv"), (
        "与固定查重记录不同，请检查候选和版本。"
    )
    print(
        "第二批",
        dict(Counter(r["status"] for r in result)),
        dict(Counter(r["category"] for r in kept)),
    )
    return kept


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--evidence", type=Path, default=SUP, help="含 exact.csv、aligned.csv 的查重目录"
    )
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    replay(args.evidence, args.output)
