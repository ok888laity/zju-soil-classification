"""按逐图和逐折记录重绘插图。图片原件按清单从课程 ZIP 中读取。"""

import argparse
from pathlib import Path
from io import BytesIO
import zipfile
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import Rectangle
from PIL import Image, ImageOps
from layout import RESULTS3
from soil_model import DATA, PROTOCOL, SHORT, ZH, rows, read_json
from figures import theme, TEAL, INK, PAL, HEAT, DIV, RUST, EDGE
from challenge import CHALLENGE, LABELS
from interpreting import EXAMPLES

OLD = "#7d8d9b"
PAPER = "#f0f5f4"


def load_images():
    photos = {}
    with zipfile.ZipFile(DATA / "soil-types.zip") as f:
        for r in rows(PROTOCOL / "manifest.csv"):
            if int(r["scored"]):
                with Image.open(BytesIO(f.read(r["path"]))) as im:
                    photos[r["id"]] = ImageOps.exif_transpose(im).convert("RGB")
    return photos


def save(fig, name, out):
    fig.savefig(
        out / (name + ".png"),
        dpi=205,
        bbox_inches="tight",
        pad_inches=0.07,
        facecolor="white",
    )
    plt.close(fig)


def clean(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=EDGE, linewidth=0.7)
    ax.tick_params(length=0, pad=6)
    for s in ax.spines.values():
        s.set_visible(False)


def layer_title(ax, s):
    ax.set_title(s, loc="left", fontsize=14, fontweight="bold", color=INK, pad=10)


def photo(ax, im, stretch=False):
    if stretch:
        im = im.resize((256, 256), Image.Resampling.BICUBIC)
    ax.imshow(im, aspect="auto")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def profile(ax, im):
    """按全图亮度分为八个等频组。柱高表示平均亮度，填充为该组 RGB 均值。"""
    rgb = np.asarray(im.resize((224, 224), Image.Resampling.BILINEAR), dtype=float)
    rgb = rgb.reshape(-1, 3) / 255
    weight = np.array([0.299, 0.587, 0.114])
    avg = rgb[np.argsort(rgb @ weight, kind="stable")].reshape(8, -1, 3).mean(1)
    ax.bar(np.arange(8), avg @ weight, color=avg, width=0.92)
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.55, 7.55)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("#F0F3F4")
    for spine in ax.spines.values():
        spine.set_visible(False)


def course_panels(out, res, pics, stats):
    pred = {r["id"]: r for r in rows(res / "predictions.csv")}
    fig, axes = plt.subplots(
        2, 5, figsize=(10.2, 3.4), gridspec_kw={"wspace": 0.065, "hspace": 0.24}
    )
    ids = EXAMPLES[:5] + ["B25", "C20", "L26", "P05", "Y05"]
    for ax, k in zip(axes.flat, ids):
        if stats:
            profile(ax, pics[k])
        else:
            photo(ax, ImageOps.fit(pics[k], (306, 222)))
        ax.set_title(pred[k]["true"] + "  " + k, fontsize=12, pad=4, color=INK)
    save(fig, "samples", out)
    fig, axes = plt.subplots(1, 4, figsize=(10.0, 2.16), gridspec_kw={"wspace": 0.08})
    for ax, r in zip(axes, rows(res / "errors.csv")):
        k = r["id"]
        if stats:
            profile(ax, pics[k])
        else:
            photo(ax, ImageOps.fit(pics[k], (300, 250)))
        ax.set_title(f"{k}   {r['true']} → {r['predicted']}", fontsize=12, pad=6)
    save(fig, "mistakes", out)


def train_panels(out, res):
    rows0 = rows(res / "learning.csv")
    ps = [20, 40, 60, 80, 100]
    fig, (ax, mx) = plt.subplots(
        1,
        2,
        figsize=(10.4, 3.58),
        gridspec_kw={"wspace": 0.32, "width_ratios": [1.08, 1]},
    )
    for col, lab, color, style in [
        ("train", "训练图", OLD, "--"),
        ("test", "留出图", TEAL, "-"),
    ]:
        ys = []
        rgs = []
        for p in ps:
            obs = [q for q in rows0 if int(q["percent"]) == p]
            reps = sorted(set(q["repetition"] for q in obs))
            v = []
            for rep in reps:
                arr = [q for q in obs if q["repetition"] == rep]
                v.append(
                    sum(int(q[col + "_right"]) for q in arr)
                    / sum(int(q[col]) for q in arr)
                )
            ys.append(np.mean(v))
            rgs.append([min(v), max(v)])
        ax.plot(ps, ys, marker="o", color=color, ls=style, lw=2, ms=6, label=lab)
        if col == "test":
            ax.fill_between(ps, *np.array(rgs).T, color=TEAL, alpha=0.1, lw=0)
            for p, v in zip(ps, ys):
                ax.annotate(
                    f"{v:.1%}",
                    (p, v),
                    xytext=(0, -18),
                    textcoords="offset points",
                    ha="center",
                    color=TEAL,
                    fontsize=10,
                )
    clean(ax)
    ax.set_xticks(ps, [str(p) + "%" for p in ps])
    ax.set_ylim(0.844, 1.02)
    ax.set_yticks([0.85, 0.9, 0.95, 1.0])
    ax.set_xlim(14, 108)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("每个训练折的取样比例", labelpad=8)
    ax.legend(frameon=False, ncol=2, loc="lower right", fontsize=10)
    layer_title(ax, "增加训练图后的准确率")
    mat = np.array(read_json(res / "conditions.json")["original"]["v3"]["matrix"])
    mx.imshow(mat, cmap=HEAT, vmin=0, vmax=36, aspect="auto")
    mx.set_xticks(range(5), ZH, fontsize=10.6)
    mx.set_yticks(range(5), ZH, fontsize=10.6)
    mx.tick_params(length=0, pad=6)
    for s in mx.spines.values():
        s.set_visible(False)
    for (i, j), n in np.ndenumerate(mat):
        if i != j and n:
            mx.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, color="#fae2d5"))
        mx.text(
            j,
            i,
            str(n),
            ha="center",
            va="center",
            color="white" if n >= 22 else RUST if n else "#9aabab",
            weight="bold" if n else "normal",
        )
    mx.set_xlabel("预测类别", labelpad=8)
    mx.set_ylabel("真实类别")
    layer_title(mx, "五折混淆矩阵")
    save(fig, "learning", out)


def repetitions(out, res):
    records = [r for r in rows(res / "splits.csv") if r["kind"] == "new"]
    fig, ax = plt.subplots(figsize=(10.4, 3.05))
    xx = np.arange(1, 51)
    a, b = [np.array([int(r[k + "_count"]) for r in records]) for k in ("v2", "v3")]
    clean(ax)
    ax.axhline(149 * 0.95, c=RUST, linestyle="--", lw=1.25)
    ax.text(51, 149 * 0.95, "95%", va="center", ha="left", fontsize=10, color=RUST)
    ax.vlines(xx, np.minimum(a, b), np.maximum(a, b), lw=1.5, color="#9babaf")
    ax.scatter(
        xx,
        a,
        marker="o",
        facecolors="white",
        edgecolors=OLD,
        linewidths=1.4,
        s=47,
        zorder=3,
        label="原版",
    )
    ax.scatter(xx, b, marker="D", color=TEAL, s=20, zorder=4, label="优化版")
    ax.set_xlim(0, 53)
    ax.set_ylim(137.4, 146.2)
    ax.set_yticks([138, 140, 142, 144, 145])
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50])
    ax.set_xlabel("新增划分编号", labelpad=7)
    ax.set_ylabel("判对张数  /  149")
    ax.legend(frameon=False, bbox_to_anchor=(1, 1.17), ncol=2, loc="upper right")
    save(fig, "repeated", out)


def variation(out, res, pics, stats):
    from challenge import transform
    from encode import change

    tag_labels = [
        "暗光",
        "强光",
        "偏暖",
        "偏冷",
        "模糊",
        "灰度",
        "旋转",
        "JPEG",
        "亮度幂 0.75",
        "亮度幂 1.35",
        "暗暖光",
        "亮冷光",
    ]
    rec = rows(res / "conditions.csv")
    fig, (ax, bx) = plt.subplots(
        1,
        2,
        figsize=(10.15, 4.06),
        gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.44},
    )
    for a, rs, names, start, heading in [
        (ax, rec[1:13], tag_labels, 40, "原有 12 项变化"),
        (bx, rec[13:], LABELS, 84, "新增 6 项变化"),
    ]:
        y = np.arange(len(rs))
        clean(a, "x")
        vals = np.array([[float(r[k]) * 100 for r in rs] for k in ("v2", "v3")])
        a.hlines(y, np.min(vals, axis=0), np.max(vals, axis=0), color="#adbfbe", lw=2)
        a.scatter(
            vals[0],
            y,
            label="原版",
            s=45,
            facecolors="white",
            edgecolors=OLD,
            lw=1.5,
            zorder=3,
        )
        a.scatter(vals[1], y, label="优化版", s=23, marker="D", c=TEAL, zorder=4)
        a.set_yticks(y, names, fontsize=11)
        a.set_xlim(start, 101)
        a.set_xticks([40, 60, 80, 100] if start == 40 else [84, 88, 92, 96, 100])
        a.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        a.set_ylim(len(rs) - 0.45, -0.6)
        layer_title(a, heading)
        if start == 84:
            a.legend(
                loc="upper right",
                bbox_to_anchor=(1.08, 1.15),
                frameon=False,
                ncol=2,
                fontsize=10,
                handletextpad=0.1,
                columnspacing=0.35,
            )
    save(fig, "conditions", out)
    fig, axes = plt.subplots(1, 6, figsize=(10.2, 1.32), gridspec_kw={"wspace": 0.07})
    for ax, tag, title in zip(axes, CHALLENGE, LABELS):
        if stats:
            profile(ax, transform(pics["C13"], tag))
        else:
            photo(ax, ImageOps.fit(transform(pics["C13"], tag), (198, 152)))
        ax.set_title(title, fontsize=11, pad=5)
    save(fig, "changes", out)
    grey = [q for q in rows(res / "stress_predictions.csv") if q["test"] == "gray"]
    ids = []
    for name in ZH:
        opts = [
            q
            for q in grey
            if q["true"] == name and q["correct"] == "1" and q["previous_ok"] == "0"
        ]
        if opts:
            ids.append(opts[0])
    if len(ids) > 0:
        fig, axes = plt.subplots(
            1, len(ids), figsize=(2.25 * len(ids), 1.7), squeeze=False
        )
        for ax, q in zip(axes.flat, ids):
            if stats:
                profile(ax, change(pics[q["id"]], "gray"))
            else:
                photo(ax, change(pics[q["id"]], "gray"))
            ax.set_title(q["id"] + "  " + q["true"], fontsize=12)
            ax.set_xlabel(q["previous"] + " → " + q["predicted"], fontsize=11)
        save(fig, "gray_examples", out)


def outputs(out, res, pics, stats):
    z = np.load(res / "activations.npz", allow_pickle=False)
    c = rows(res / "channels.csv")
    ids = z["id"].tolist()
    weights = z["w1"]
    fig = plt.figure(figsize=(10.3, 5.6))
    gs = fig.add_gridspec(
        3,
        2,
        height_ratios=[1.15, 0.58, 0.58],
        width_ratios=[1, 1.04],
        wspace=0.23,
        hspace=0.57,
    )
    left = gs[0, 0].subgridspec(1, 3, wspace=0.12)
    for i, w in enumerate(weights):
        ax = fig.add_subplot(left[0, i])
        patch = w.transpose(1, 2, 0)
        patch = np.clip(0.5 + 0.5 * patch / np.max(np.abs(patch)), 0, 1)
        ax.imshow(patch, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"通道 {c[i]['channel']}", fontsize=11, pad=5)
        ax.set_xlabel(c[i]["reference"], fontsize=10)
    ax = fig.add_subplot(gs[0, 1])
    x = np.arange(len(z["w2"]))
    clean(ax)
    ax.plot(x, z["w2"], lw=0.65, color=TEAL, label="缩放 γ")
    ax.plot(x, z["b2"], lw=0.65, color=RUST, label="偏置 β")
    ax.set_xlim(-5, 775)
    ax.set_xticks([0, 256, 512, 767])
    ax.set_xlabel("通道编号", fontsize=10, labelpad=1)
    ax.tick_params(labelsize=9, pad=2)
    ax.legend(
        frameon=False,
        loc="upper right",
        fontsize=10,
        ncol=2,
        bbox_to_anchor=(1.0, 1.22),
    )
    a = fig.add_subplot(gs[1:, :])
    w = z["w3"]
    norm = np.max(np.abs(w))
    image = a.imshow(
        w, aspect="auto", interpolation="nearest", cmap=DIV, vmin=-norm, vmax=norm
    )
    a.set_yticks(
        range(3), [r["role"] + "  " + r["channel"] for r in c[-3:]], fontsize=11
    )
    a.set_xticks([0, 128, 256, 384, 512, 640, 767])
    a.set_xlabel("输入通道编号", labelpad=6)
    a.tick_params(length=0, labelsize=10, pad=4)
    layer_title(a, "第三层投影矩阵中的三行权重")
    cb = fig.colorbar(image, ax=a, fraction=0.02, pad=0.025, aspect=14)
    cb.ax.tick_params(labelsize=9)
    fig.text(
        0.13, 0.963, "第一层   RGB 卷积核", fontsize=14, fontweight="bold", color=INK
    )
    fig.text(
        0.55, 0.963, "第二层   归一化参数", fontsize=14, fontweight="bold", color=INK
    )
    save(fig, "weights", out)
    examples = EXAMPLES[:5]
    fig, axes = plt.subplots(
        4, 5, figsize=(10.4, 7.5), gridspec_kw={"wspace": 0.07, "hspace": 0.07}
    )
    for j, name in enumerate(examples):
        if stats:
            a = axes[0, j]
            a.imshow(
                z["references"][ids.index(name), 0],
                cmap="cividis",
                vmin=0,
                vmax=1,
                interpolation="nearest",
                aspect="auto",
            )
            a.set_xticks([])
            a.set_yticks([])
            for spine in a.spines.values():
                spine.set_visible(False)
        else:
            photo(axes[0, j], pics[name], True)
        axes[0, j].set_title(ZH[j] + "  " + name, pad=7, fontsize=12)
    axes[0, 0].set_ylabel("分块亮度" if stats else "输入图像", fontsize=12, labelpad=10)
    positions = [0, 1, 2]
    for i, num in enumerate(positions):
        a = z[f"output{i + 1}"][:, num]
        label = (
            "第"
            + str(i + 1)
            + "层  "
            + c[i * 3 + num]["reference"]
            + "\n通道 "
            + c[i * 3 + num]["channel"]
        )
        for j, k in enumerate(examples):
            v = a[ids.index(k)]
            lo, hi = np.quantile(v, [0.02, 0.98])
            ax = axes[i + 1, j]
            ax.imshow(
                v,
                extent=(0, 1, 0, 1),
                aspect="auto",
                cmap="magma",
                vmin=lo,
                vmax=hi,
                interpolation="nearest",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if j == 0:
                ax.set_ylabel(label, fontsize=11.5, labelpad=8)
    save(fig, "activation", out)
    fig, axes = plt.subplots(
        3, 3, figsize=(7.2, 6.1), gridspec_kw={"wspace": 0.05, "hspace": 0.18}
    )
    for i in range(3):
        for j in range(3):
            ax = axes[i, j]
            val = z[f"output{i + 1}"][ids.index("C20"), j]
            ax.imshow(val, aspect="auto", cmap="magma", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(f"第 {i + 1} 层", fontsize=12)
            if i == 0:
                ax.set_title(c[j]["reference"])
    save(fig, "activation_C20", out)


def last(out, res, pics, stats):
    data = rows(res / "tsne.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.95), gridspec_kw={"wspace": 0.1})
    for ax, k in zip(axes, ["10", "30"]):
        x = np.array([float(r["x" + k]) for r in data])
        y = np.array([float(r["y" + k]) for r in data])
        for c, color in zip(ZH, PAL):
            ix = [j for j, r in enumerate(data) if r["true"] == c]
            ax.scatter(
                x[ix],
                y[ix],
                c=color,
                alpha=0.86,
                s=36,
                label=c,
                linewidth=0.48,
                edgecolors="white",
            )
        ax.margins(x=0.22, y=0.19)
        for j, r in enumerate(data):
            if not int(r["correct"]):
                ax.scatter(
                    [x[j]],
                    [y[j]],
                    s=88,
                    marker="o",
                    lw=1.2,
                    facecolors="none",
                    edgecolors="black",
                )
                ax.annotate(
                    r["id"],
                    (x[j], y[j]),
                    xytext={
                        "B32": (-16, 13),
                        "P05": (7, -13),
                        "C20": (0, -18),
                        "P07": (6, 8),
                    }[r["id"]],
                    textcoords="offset points",
                    fontsize=9.5,
                    color=INK,
                    weight="bold",
                    bbox=dict(
                        boxstyle="round,pad=.1",
                        facecolor="white",
                        alpha=0.85,
                        edgecolor="none",
                    ),
                )
        ax.set_facecolor("#f5f8f7")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title("困惑度 " + k, fontsize=13, color=INK)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.065),
        ncol=5,
        frameon=False,
        columnspacing=1.6,
        handletextpad=0.4,
    )
    save(fig, "tsne", out)
    picks = ["B18", "C13", "L14", "P16", "Y22", "B32", "C20", "P05", "P07"]
    rec = {q["id"]: q for q in rows(res / "predictions.csv")}
    scores = np.array([[float(rec[p]["score_" + k]) for k in SHORT] for p in picks])
    fig, ax = plt.subplots(figsize=(8.6, 4.18))
    ax.imshow(scores, cmap=DIV, vmin=-1.35, vmax=1.35, aspect="auto")
    for (i, j), s in np.ndenumerate(scores):
        ax.text(
            j,
            i,
            f"{s:+.2f}",
            ha="center",
            va="center",
            fontsize=11.2,
            color="white" if abs(s) > 0.85 else INK,
            fontweight="bold" if j == scores[i].argmax() else "normal",
        )
    ax.axhline(4.5, color="white", lw=3)
    ax.set_xticks(range(5), ZH)
    ax.xaxis.tick_top()
    ax.set_yticks(
        range(len(picks)), [q + "  " + rec[q]["true"] for q in picks], fontsize=11.5
    )
    ax.tick_params(length=0, pad=5)
    save(fig, "logits", out)
    q = rows(res / "occlusion.csv")
    ids = ["B18", "C13", "P16", "C20", "P05"]
    fig, axes = plt.subplots(
        2, len(ids), figsize=(10.1, 3.38), gridspec_kw={"hspace": 0.09, "wspace": 0.06}
    )
    lim = max(abs(float(p["drop"])) for p in q if p["id"] in ids)
    for j, k in enumerate(ids):
        ax = axes[0, j]
        im = pics[k]
        if stats:
            a = np.asarray(im.convert("L").resize((4, 4), Image.Resampling.BOX))
            ax.imshow(
                a,
                cmap="cividis",
                interpolation="nearest",
                vmin=0,
                vmax=255,
                aspect="auto",
                extent=(-0.5, im.width - 0.5, im.height - 0.5, -0.5),
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        else:
            photo(ax, im)
        ax.set_title(k + "  " + rec[k]["true"], fontsize=11.5)
        d = np.array([float(p["drop"]) for p in q if p["id"] == k]).reshape(4, 4)
        ii, jj = np.unravel_index(d.argmax(), d.shape)
        ax.add_patch(
            Rectangle(
                (jj * im.width / 4 - 0.5, ii * im.height / 4 - 0.5),
                im.width / 4,
                im.height / 4,
                fill=False,
                edgecolor="#fff26b",
                linewidth=1.8,
            )
        )
        a = axes[1, j]
        v = a.imshow(
            d, cmap=DIV, aspect="auto", vmin=-lim, vmax=lim, interpolation="nearest"
        )
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
        a.add_patch(
            Rectangle((jj - 0.5, ii - 0.5), 1, 1, edgecolor=INK, fill=False, lw=1.2)
        )
        a.set_xlabel(f"差值 {d.max():+.2f}", fontsize=10.5, labelpad=5)
    fig.colorbar(v, ax=axes, fraction=0.016, pad=0.02, aspect=18)
    save(fig, "occlusion", out)


def main(out, res, stats=False, layers=None):
    theme()
    out.mkdir(exist_ok=True, parents=True)
    pics = load_images()
    course_panels(out, res, pics, stats)
    train_panels(out, res)
    repetitions(out, res)
    variation(out, res, pics, stats)
    outputs(out, layers or res, pics, stats)
    last(out, res, pics, stats)
    (out / "format.txt").write_text(
        "statistics\n" if stats else "photos\n", encoding="utf-8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--results", type=Path, default=RESULTS3)
    p.add_argument(
        "--statistics",
        action="store_true",
        help="使用亮度与颜色统计代替照片，生成公开版插图",
    )
    p.add_argument(
        "--layers", type=Path, help="含 activations.npz 和 channels.csv 的层分析目录"
    )
    args = p.parse_args()
    main(args.out, args.results, args.statistics, args.layers)
