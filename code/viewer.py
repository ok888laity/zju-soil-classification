"""用已有折外分数生成离线结果浏览页，只需 Python 标准库。"""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOILS = ["黑土", "煤渣土", "红土", "泥炭土", "黄土"]
NAMES = {
    "original": "课程原图",
    "gray": "灰度",
    "dark": "暗光",
    "bright": "强光",
    "warm": "偏暖",
    "cool": "偏冷",
    "blur": "模糊",
    "rot90": "旋转 90°",
    "jpeg": "JPEG 压缩",
    "gamma075": "亮度幂 0.75",
    "gamma135": "亮度幂 1.35",
    "dim_warm": "暗暖光",
    "light_cool": "亮冷光",
    "shadow": "局部阴影",
    "green": "偏绿光照",
    "veil": "逆光雾化",
    "phone": "缩图压缩",
    "corner": "局部裁剪",
    "night": "冷色暗光",
    "external": "历史图库一",
    "fresh": "历史图库二",
    "proxy": "园艺材料",
    "unseen": "新增图库",
}


def rows(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def pack(folder):
    predictions = defaultdict(list)
    for file in ["predictions", "stress_predictions", "external_predictions"]:
        for r in rows(folder, file):
            if not re.fullmatch(r"[A-Za-z0-9_-]+", r["id"]):
                raise ValueError("编号包含不支持的字符")
            v = [float(r["score_" + k]) for k in "BCLPY"]
            rank = sorted(range(5), key=lambda i: -v[i])
            assert SOILS[rank[0]] == r["predicted"] and SOILS[rank[1]] == r["runner_up"]
            predictions[r["test"]].append(
                [
                    r["id"],
                    SOILS.index(r["true"]),
                    rank[0],
                    SOILS.index(r["previous"]),
                    int(r.get("fold", 0)),
                    [round(s, 7) for s in v],
                    r.get("scene", ""),
                    int(r["gray_route"]),
                    round(float(r["gap"]), 6),
                    int(r["atypical"]),
                    round(float(r["mixture"]), 5) if r["mixture"] else None,
                ]
            )
    assert set(NAMES) == set(predictions)
    for file in ("conditions", "external"):
        for r in rows(folder, file):
            tag = r["test"]
            group = predictions.get(tag) or [
                a for a in predictions["unseen"] if a[6] == tag
            ]
            assert len(group) == int(r["n"])
            assert int(r["v2_count"]) == sum(a[1] == a[3] for a in group)
            assert int(r["v3_count"]) == sum(a[1] == a[2] for a in group)
            assert len({a[0] for a in group}) == len(group)
    repeats = defaultdict(list)
    for r in rows(folder, "split_predictions"):
        if r["kind"] == "new":
            repeats[r["id"]].append(r["true"] == r["v3"])
    coords = {}
    for r in rows(folder, "tsne"):
        key = r["id"]
        assert len(repeats[key]) == 50
        coords[key] = [
            round(float(r[name]), 5) for name in ("x10", "y10", "x30", "y30")
        ] + [sum(repeats[key])]
    assert len(coords) == 149
    return dict(soils=SOILS, names=NAMES, rows=dict(predictions), projection=coords)


def build(folder, out):
    raw = json.dumps(
        pack(folder), ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    html = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    assert html.count("__DATA__") == 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        html.replace("__DATA__", raw.replace("<", r"\u003c")), encoding="utf-8"
    )
    print("已写入", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--out", type=Path, default=ROOT / "work" / "index.html")
    args = p.parse_args()
    build(args.results, args.out)
