"""复算附录的分数与统计表。只用已保存的逐图分支输出，不联网、不重新选参。"""

import math
import numpy as np
from fusion import score
from measure import describe, decisions
from soil_io import ROOT, RESULTS, PROTOCOL, CODES, data, read


def verify_table(name, computed):
    """逐行核对字段和数值，兼容浮点运算的末位偏差。"""
    saved = read(RESULTS / (name + ".csv"))
    if len(saved) != len(computed):
        raise ValueError(f"{name} 行数不同")
    for i, (row, check) in enumerate(zip(saved, computed, strict=True), start=2):
        if set(row) != set(check):
            raise ValueError(f"{name} 第 {i} 行字段不同")
        for key, value in check.items():
            if isinstance(value, (float, np.floating)):
                equal = math.isclose(float(row[key]), value, abs_tol=1e-9, rel_tol=1e-9)
            else:
                equal = row[key] == str(value)
            if not equal:
                raise ValueError(f"{name} 第 {i} 行 {key} 不符")


def main():
    pack = data(ROOT / "branches.npz")
    # 先得到每组五个分数。图组号只负责对齐，标签和场景只在下面评估时读取。
    scores, info = score(pack)
    meta = read(PROTOCOL / "development.csv")
    np.testing.assert_array_equal(pack["ids"], [row["id"] for row in meta])
    original = ROOT.parent / "results"
    v3_rows = read(original / "predictions.csv") + read(
        original / "external_predictions.csv"
    )
    np.testing.assert_array_equal(pack["ids"], [row["id"] for row in v3_rows])
    np.testing.assert_allclose(
        pack["v3"],
        [[float(row["score_" + c]) for c in CODES] for row in v3_rows],
        atol=1e-10,
        rtol=1e-10,
    )
    # 分差筛选只作附加核验，直接沿用存档阈值。全量命中率保留每个预测。
    cutoffs = {}
    for row in read(RESULTS / "selective.csv"):
        if row["library"] == "course":
            threshold = row["threshold"]
            cutoffs.setdefault(row["version"], {})[row["target_percent"]] = (
                float(threshold) if threshold else None
            )
    rows = decisions(meta, scores, cutoffs)
    verify_table("predictions", rows)
    verify_table("errors", [row for row in rows if not row["V4_ok"]])
    tables = describe(meta, scores, cutoffs)
    for name, records in tables.items():
        verify_table(name, records)
    print(
        f"{len(rows)} 组逐图结果及 6 张表均与存档相符。图文模型参与 {np.count_nonzero(info['doc_weight'])} 组。"
    )
    for lib, title in [
        ("course", "课程五折"),
        ("earlier", "原有三库"),
        ("unseen", "新增图库"),
    ]:
        parts = [
            f"{r['version']} {r['hits']}/{r['n']}（{r['accuracy']:.2%}）"
            for r in tables["metrics"]
            if r["library"] == lib and r["version"] in ("V3", "V4")
        ]
        print(title, " → ".join(parts))
    print("V4 使用已分析的图库复测，无法据此确认独立跨图库准确率。")


if __name__ == "__main__":
    main()
