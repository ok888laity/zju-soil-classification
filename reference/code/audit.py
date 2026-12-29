"""复核课程库与外部图库同源关系。只读取清单和照片匹配，不读取分类结果。"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from soil_model import DATA, PROTOCOL, rows, sha, table

AUDIT = PROTOCOL / "audit"


def replay():
    inv = rows(AUDIT / "inventory.csv")
    parent = {r["id"]: r["id"] for r in inv}

    def find(k):
        while k != parent[k]:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    # 连接记录含字节相同、几何匹配、派生图文件族及人工确认场景。闭包同时排除间接同源图。
    for e in rows(AUDIT / "links.csv"):
        first, second = e["a"], e["b"]
        parent[find(first)] = find(second)
    groups = defaultdict(list)
    for k in parent:
        groups[find(k)].append(k)
    course = rows(PROTOCOL / "manifest.csv")
    meta = {r["id"]: r for r in inv}
    assert len(meta) == 699 and len(course) == 156
    for r in course:
        assert meta[r["id"]]["sha256"] == r["sha256"]
    status = {}
    for comp in groups.values():
        course_ids = sorted(i for i in comp if not i.startswith("E"))
        added = sorted(i for i in comp if i.startswith("E"))
        if not added:
            continue
        conflict = len({meta[i]["category"] for i in added}) > 1
        for k in added:
            state = (
                "overlap"
                if course_ids
                else "conflict"
                if conflict
                else "kept"
                if k == added[0]
                else "redundant"
            )
            status[k] = dict(
                id=k,
                lead=(course_ids or added)[0],
                status=state,
                original=" ".join(course_ids),
                members=" ".join(added),
            )
    grouped = [{**r, **status[r["id"]]} for r in inv if r["dataset"] == "comp"]
    if grouped != rows(PROTOCOL / "external.csv"):
        raise ValueError("外部入选清单与连接记录不一致")
    keep = [r for r in grouped if r["status"] == "kept"]
    proxy = rows(PROTOCOL / "proxy.csv")
    digests = [r["sha256"] for r in keep + proxy]
    assert len(digests) == len(set(digests))
    assert not set(digests) & {r["sha256"] for r in course}
    assert not any(r["path"].split("/")[0] != "Orignal-Dataset" for r in grouped)
    print("按状态", dict(Counter(r["status"] for r in grouped)))
    print("保留图", dict(Counter(r["category"] for r in keep)))
    print("补充图", dict(Counter(r["category"] for r in proxy)))
    return grouped


def scan(out, extended):
    from scan_pairs import original_images, screen

    out.mkdir(parents=True, exist_ok=True)
    items = list(original_images(DATA / "soil-types.zip", DATA / "comp.zip"))
    if [r for r, im in items] != rows(AUDIT / "inventory.csv"):
        raise ValueError("原始数据已变化")
    table(out / "inventory.csv", [r for r, _ in items])
    if extended:
        from mirror import extended_pairs
        from PIL import Image, ImageOps

        for r in rows(AUDIT / "proxy_candidates.csv"):
            p = DATA / "proxy" / (r["id"] + ".raw")
            if sha(p) != r["sha256"]:
                raise ValueError(p)
            with Image.open(p) as im:
                items.append((r, ImageOps.exif_transpose(im).convert("RGB")))
        pairs = extended_pairs(items, AUDIT)
        if pairs:
            table(out / "extended.csv", pairs)
    else:
        table(out / "candidates.csv", screen(items))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rescan", type=Path, help="可选。重新计算原图匹配并另存到指定目录。")
    p.add_argument(
        "--mirror", action="store_true", help="配合 --rescan 使用，重算镜像和补充图的匹配。"
    )
    opt = p.parse_args()
    replay()
    if opt.rescan:
        scan(opt.rescan, opt.mirror)
