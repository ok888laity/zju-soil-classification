import argparse
import io
import logging
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageOps

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
from soil_model import DATA, PROTOCOL, RESULTS, ROOT, SHORT, ZH, read_json, rows

INK, SUB = "#172E3A", "#425B66"
TEAL, RUST, DUSK, GOLD = "#00786F", "#BE5029", "#38648A", "#D39421"
PAL = ["#263441", "#357FBB", "#C75232", "#298568", "#EDAB25"]
EDGE = "#D8E3E4"
DIV = LinearSegmentedColormap.from_list(
    "div", ["#134A75", "#4C97B8", "#F7F7F1", "#F39C63", "#B92E17"]
)
HEAT = LinearSegmentedColormap.from_list("earth", ["#F3F7F6", "#B6D8D6", "#4B9790", "#08605D"])
ACT = "magma"


def theme():
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    candidates = [
        "Hiragino Sans GB",
        "PingFang SC",
        "Microsoft YaHei",
        "SimHei",
        "Source Han Sans SC",
        "Noto Sans CJK SC",
        "WenQuanYi Zen Hei",
        "Arial Unicode MS",
    ]
    # 无中文字体时也允许在 code/ 下放置 .otf 或 .ttf 字体文件。
    for file in Path(__file__).parent.iterdir():
        if file.suffix.lower() in (".ttf", ".otf"):
            font_manager.fontManager.addfont(file)
            name = font_manager.FontProperties(fname=file).get_name()
            fonts.add(name)
            candidates.insert(0, name)
    cn = next((f for f in candidates if f in fonts), None)
    if cn is None:
        raise RuntimeError("绘制中文图表需要中文字体。请按 README 安装字体后重试。")
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", cn],
            "font.size": 12,
            "axes.unicode_minus": False,
            "text.color": INK,
            "axes.labelcolor": SUB,
            "xtick.color": SUB,
            "ytick.color": SUB,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": EDGE,
            "axes.titlesize": 13,
            "axes.titlepad": 9,
            "axes.titlecolor": INK,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "axes.grid": False,
            "savefig.facecolor": "white",
        }
    )


def save(fig, path, dpi=175, pad=0.065):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=pad)
    plt.close(fig)


FIGS = ROOT / "figures"


def read_ims():
    meta = rows(PROTOCOL / "manifest.csv")
    with zipfile.ZipFile(DATA / "soil-types.zip") as z:
        return {
            r["id"]: ImageOps.exif_transpose(Image.open(io.BytesIO(z.read(r["path"])))).convert(
                "RGB"
            )
            for r in meta
        }


def pane(ax, data, **kw):
    ax.imshow(data, **kw)
    ax.set_xticks([])
    ax.set_yticks([])
    for v in ax.spines.values():
        v.set_visible(False)


def guides(ax, axis="y"):
    ax.grid(axis=axis, color="#DCE4E6", linewidth=0.8, zorder=-1)
    ax.set_axisbelow(True)


def photopanel(out, ims):
    fig, axs = plt.subplots(2, 5, figsize=(10, 3.25), gridspec_kw={"wspace": 0.065, "hspace": 0.16})
    for r, tags in enumerate(
        [["B18", "C13", "L14", "P16", "Y22"], ["B28", "C03", "L02", "P27", "Y27"]]
    ):
        for j, key in enumerate(tags):
            ax = axs[r, j]
            pane(ax, ims[key], aspect="auto")
            if r == 0:
                ax.set_title(ZH[j], fontsize=15, pad=7)
            ax.text(
                0.025,
                0.045,
                key,
                ha="left",
                va="bottom",
                transform=ax.transAxes,
                fontsize=10.5,
                color="white",
                bbox={"facecolor": "#11222D", "alpha": 0.80, "edgecolor": "none", "pad": 2},
            )
    save(fig, out / "01_samples.png", 195)


def learning(out, res):
    d = rows(res / "learning.csv")
    ff = rows(res / "folds.csv")
    fig, ax = plt.subplots(
        1, 2, figsize=(11.1, 3.66), gridspec_kw={"width_ratios": [1.46, 1], "wspace": 0.23}
    )
    vals = [
        np.array(
            [
                [float(r[k]) for k in ("mean_n", "train_acc", "test_acc")]
                for r in d
                if float(r["ratio"]) == ratio
            ]
        )
        for ratio in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
    ]
    grid = np.stack(vals)
    x = grid[:, :, 0].mean(1)
    a = ax[0]
    for k, c, txt, mk in [(1, DUSK, "训练集", "s"), (2, TEAL, "折外测试", "o")]:
        a.plot(x, grid[:, :, k].mean(1), marker=mk, color=c, lw=2.2, label=txt, zorder=3)
        a.fill_between(x, grid[:, :, k].min(1), grid[:, :, k].max(1), color=c, alpha=0.12, lw=0)
    a.axhline(0.95, color=RUST, lw=1, ls="--", label="95%")
    a.set_ylim(0.785, 1.024)
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    a.set_xticks(x, [f"{q:g}" for q in x], fontsize=11)
    a.set_xlabel("每折平均训练图数", labelpad=7)
    guides(a)
    a.set_title("训练样本量与准确率", loc="left", fontsize=15)
    a.legend(
        loc="lower right",
        fontsize=11,
        ncol=3,
        columnspacing=1,
        handlelength=1.4,
        handletextpad=0.4,
        borderpad=0.2,
    )
    for i in [0, 5]:
        a.annotate(
            f"{grid[i, :, 2].mean():.2%}",
            (x[i], grid[i, :, 2].mean()),
            xytext=((18, -18) if i == 0 else (-18, -32)),
            textcoords="offset points",
            ha="center",
            fontsize=11.7,
            color=TEAL,
        )
    a = ax[1]
    a.set_title("五个测试折的判对张数", loc="left", fontsize=15)
    for j, r in enumerate(ff):
        total, correct = int(r["n_test"]), int(r["correct"])
        y = 4 - j
        a.barh(y, correct, height=0.56, color=TEAL)
        a.barh(y, total - correct, left=correct, height=0.56, color=RUST)
        a.text(30.6, y, f"{correct}/{total}", va="center", fontsize=12)
    a.set_yticks(np.arange(5), ["第" + str(i) + "折" for i in range(5, 0, -1)])
    a.set_xlim(0, 36)
    a.set_xticks([0, 10, 20, 30])
    guides(a, "x")
    a.set_xlabel("绿色为正确，橙色为误判", labelpad=7)
    save(fig, out / "02_learning.png", 195)


def matrices(out, res):
    d = read_json(res / "metrics.json")
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.02), gridspec_kw={"wspace": 0.25})
    for a, key, lab in zip(ax, ("baseline", "main"), ("三层卷积网络", "融合模型")):
        c = np.array(d[key]["matrix"])
        a.set_title(f"{lab}    {d[key]['correct']}/149", fontsize=15, pad=12)
        pane(a, c / c.sum(1)[:, None], vmin=0, vmax=1, cmap=HEAT, aspect="auto")
        a.set_xticks(range(5), ZH)
        a.set_yticks(range(5), ZH)
        a.tick_params(axis="both", labelsize=12.5, pad=7)
        for i, j in np.ndindex(5, 5):
            col = "white" if i == j else RUST if c[i, j] else "#91A1AA"
            a.text(
                j,
                i,
                str(c[i, j]),
                ha="center",
                va="center",
                c=col,
                fontsize=16 if c[i, j] else 11,
                fontweight="bold" if c[i, j] else "normal",
            )
        for i in np.arange(0.5, 4.9, 1):
            a.axhline(i, lw=1, c="white")
            a.axvline(i, lw=1, c="white")
    save(fig, out / "03_confusion.png", 200)


def mistakes(out, res, ims):
    d = rows(res / "errors.csv")
    fig, ax = plt.subplots(
        2,
        len(d),
        figsize=(10.8, 3.8),
        gridspec_kw={"height_ratios": [1.4, 1], "wspace": 0.15, "hspace": 0.14},
    )
    for j, r in enumerate(d):
        a = ax[0, j]
        im = ims[r["id"]]
        pane(a, im, aspect="auto")
        a.set_title(f"{r['id']}   {r['true']} → {r['predicted']}", fontsize=12.6, pad=7)
        a = ax[1, j]
        ss = np.array([float(r["score_" + t]) for t in SHORT])
        a.axhline(0, color="#9AACB3", lw=0.9)
        a.bar(
            range(5),
            ss,
            color=[
                TEAL if t == r["true"] else RUST if t == r["predicted"] else "#AEBEC6" for t in ZH
            ],
            width=0.72,
        )
        a.set_xticks(range(5), ["黑", "渣", "红", "泥", "黄"], fontsize=11.5)
        a.set_ylim(-1.22, 1.23)
        a.set_yticks([-1, 0, 1] if j == 0 else [])
        a.tick_params(labelsize=11)
        for sp in a.spines.values():
            sp.set_visible(False)
    save(fig, out / "04_errors.png", 205)


def repeat(out, res):
    fig, ax = plt.subplots(figsize=(10.9, 3.7))
    a = ax
    vals = []
    for i, (src, lab, color, mk) in enumerate(
        [("split_summary.csv", "固定模型", TEAL, "o"), ("nested.csv", "内层重选组合", DUSK, "s")]
    ):
        d = [r for r in rows(res / src) if r["stage"] == "check"]
        x = np.arange(1, len(d) + 1)
        y = np.array([int(r["correct"]) for r in d])
        vals.append(y)
        a.plot(
            x, y, marker=mk, ms=7, lw=2.3, c=color, label=lab + f"   均值 {np.mean(y) / 149:.2%}"
        )
        for u, z in zip(x, y):
            a.text(
                u,
                z + (0.31 if not i else -0.36),
                str(z),
                va="bottom" if not i else "top",
                ha="center",
                fontsize=11.3,
                c=color,
                zorder=5,
                bbox=dict(pad=0.6, facecolor="white", edgecolor="none"),
            )
    a.axhline(149 * 0.95, color=RUST, lw=1.3, ls="--", label="95% 门槛")
    a.set_xlim(0.55, 10.45)
    a.set_ylim(137.75, 146.2)
    a.set_xticks(range(1, 11), [f"{i:02d}" for i in range(1, 11)])
    a.set_yticks([138, 140, 142, 144, 146])
    a.set_ylabel("判对张数（满分 149）", fontsize=12)
    guides(a)
    a.set_xlabel("划分编号（种子 20270101 至 20270110）", labelpad=6)
    a.legend(ncol=3, bbox_to_anchor=(0.5, 1.01), loc="lower center", fontsize=12)
    save(fig, out / "05_repeated.png", 200)


def tsne(out, res):
    data = rows(res / "tsne.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10.9, 4.55), gridspec_kw={"wspace": 0.065})
    handles = []
    lab = np.array([r["true"] for r in data])
    wrong = np.array([int(r["correct"]) == 0 for r in data])
    for ax, p in zip(axs, (10, 30)):
        x, y = np.array([[float(r["x" + str(p)]), float(r["y" + str(p)])] for r in data]).T
        for j, k in enumerate(ZH):
            use = lab == k
            h = ax.scatter(
                x[use],
                y[use],
                color=PAL[j],
                edgecolor="white",
                s=44,
                lw=0.55,
                label=k,
                zorder=2,
                marker=["o", "s", "^", "D", "v"][j],
            )
            if p == 10:
                handles.append(h)
        h = ax.scatter(
            x[wrong],
            y[wrong],
            facecolors="none",
            edgecolors="#AA1756",
            s=123,
            lw=1.6,
            label="误判",
            zorder=3,
        )
        if p == 10:
            handles.append(h)
        ax.margins(0.17, 0.14)
        for k in np.flatnonzero(wrong):
            key = data[k]["id"]
            dx, dy = (
                {"B32": (-39, 12), "C20": (19, 28), "P05": (29, -15), "P07": (-12, 24)}
                if p == 10
                else {"B32": (-27, -18), "C20": (31, -18), "P05": (29, -18), "P07": (-32, -17)}
            )[key]
            ax.annotate(
                key,
                (x[k], y[k]),
                xytext=(dx, dy),
                textcoords="offset points",
                color="#8E174D",
                fontsize=11.5,
                fontweight="bold",
                ha="center",
                va="center",
                bbox=dict(facecolor="white", alpha=0.90, pad=0.8, edgecolor="none"),
                arrowprops=dict(arrowstyle="-", lw=0.9, color="#AA1756", shrinkB=6),
                zorder=5,
            )
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_facecolor("#F3F6F7")
        ax.set_title("困惑度   " + str(p), fontsize=14.5)
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=6,
        bbox_to_anchor=(0.5, -0.049),
        fontsize=12,
        handletextpad=0.35,
        columnspacing=1.1,
    )
    save(fig, out / "09_tsne.png", 210)


def draw_core(out, res):
    ims = read_ims()
    photopanel(out, ims)
    learning(out, res)
    matrices(out, res)
    mistakes(out, res, ims)
    repeat(out, res)
    tsne(out, res)


def layer_plots(out, res):
    z = np.load(res / "layers.npz")
    ims = read_ims()
    fig = plt.figure(figsize=(11.3, 4.25))
    grid = fig.add_gridspec(1, 3, width_ratios=(1.08, 1.22, 1), wspace=0.36)
    left = grid[0].subgridspec(3, 3, hspace=0.12, wspace=0.1)
    center = grid[1].subgridspec(2, 1, hspace=0.39)
    right = grid[2].subgridspec(3, 3, wspace=0.18, hspace=0.18)
    c = z["L1_channels"]
    w = z["L1_weight"][c]
    m = np.abs(w).max()
    for i, j in np.ndindex(3, 3):
        ax = fig.add_subplot(left[i, j])
        pane(ax, w[i, j], cmap=DIV, vmin=-m, vmax=m, interpolation="nearest", aspect="auto")
        if not i:
            ax.set_title(["R", "G", "B"][j], fontsize=11, pad=4)
        if not j:
            ax.set_ylabel("通道 " + str(c[i]), fontsize=11, labelpad=5)
    for i, tag in enumerate(["weight", "bias"]):
        ax = fig.add_subplot(center[i])
        p = z["L2_" + tag]
        sel = z["L2_channels"]
        guides(ax)
        ax.axhline(0, c="#B2C4CC", lw=0.9)
        ax.plot(np.arange(len(p)), p, c=DUSK, lw=1.1)
        ax.scatter(sel, p[sel], s=27, c=RUST, zorder=3)
        ax.set_title(["缩放参数 γ", "偏置参数 β"][i], fontsize=11.5, pad=4)
        ax.set_xlim(-3, 130)
        ax.tick_params(labelsize=10)
        ax.set_xticks([0, 32, 64, 96, 127] if i else [])
        if i:
            ax.set_xlabel("通道序号", fontsize=11)
    for i in range(3):
        ch = z["L3_channels"][i]
        f = z["L3_weight"][ch, 0]
        m = np.abs(f).max()
        a = fig.add_subplot(right[i, 0])
        pane(a, f, cmap=DIV, vmin=-m, vmax=m, interpolation="nearest", aspect="auto")
        b = fig.add_subplot(right[i, 1:])
        b.axis("off")
        b.text(0, 0.65, "通道 " + str(ch), fontsize=12.5, color=INK)
        b.text(0, 0.31, f"最大绝对值 {m:.3f}", fontsize=10.5, color=SUB)
    for j, s in enumerate(["第 1 层   RGB 卷积", "第 2 层   层归一化", "第 3 层   逐通道卷积"]):
        q = grid[j].get_position(fig)
        fig.text((q.x0 + q.x1) / 2, 0.996, s, ha="center", fontsize=14.7)
    save(fig, out / "07_parameters.png", 205)
    fig = plt.figure(figsize=(10.8, 2.41))
    grid = fig.add_gridspec(1, 2, width_ratios=(1.25, 1), wspace=0.18)
    a = fig.add_subplot(grid[0])
    u = z["L4_channels"]
    a.set_title("逐点线性层的 128 个输入系数", fontsize=13, pad=10)
    w = z["L4_weight"][u]
    for i, cc in enumerate(u):
        a.plot(w[i] / (np.abs(w).max() * 0.82) + 3 * (2 - i), lw=1, color=[DUSK, RUST, TEAL][i])
        a.axhline(3 * (2 - i), c=EDGE, lw=0.75, zorder=-1)
    a.set_xlim(-1, 128)
    a.set_yticks([0, 3, 6], [str(c) for c in u[::-1]], fontsize=11)
    a.tick_params(labelsize=10)
    a.set_xticks([0, 32, 64, 96, 127])
    a.set_ylabel("输出通道", fontsize=11)
    g2 = grid[1].subgridspec(1, 3, wspace=0.1)
    for j, c in enumerate(z["L5_channels"]):
        a = fig.add_subplot(g2[0, j])
        v = z["L5_weight"][c, 0]
        m = np.abs(v).max()
        pane(a, v, cmap=DIV, vmin=-m, vmax=m, interpolation="nearest")
        if j == 1:
            a.set_title("第三个空间卷积的 7 × 7 核", fontsize=13, pad=20)
        a.set_xlabel("通道 " + str(c), fontsize=11)
    save(fig, out / "07b_extra.png", 210)
    descriptions = {1: "输入卷积", 2: "层归一化", 3: "逐通道卷积", 4: "逐点线性", 5: "下一块卷积"}

    def panel(keys, pairs, path):
        sel = [z["ids"].tolist().index(key) for key in keys]
        fig, axs = plt.subplots(
            len(pairs) + 1,
            len(keys),
            figsize=(1.9 * len(keys), 1.55 * (len(pairs) + 1)),
            gridspec_kw={"wspace": 0.035, "hspace": 0.05},
        )
        for j, key in enumerate(keys):
            pane(axs[0, j], ims[key], aspect="auto")
            axs[0, j].set_title(key + "   " + ZH[SHORT.index(key[0])], fontsize=14, pad=8)
        axs[0, 0].set_ylabel(
            "输入图像", rotation=0, ha="right", va="center", fontsize=12.8, labelpad=10
        )
        for i, (k, p) in enumerate(pairs, 1):
            ch = int(z[f"L{k}_channels"][p])
            v = z[f"L{k}_output"][sel, p]
            low, high = np.percentile(v, [1, 99])
            for j, im in enumerate(v):
                ax = axs[i, j]
                pane(ax, im, cmap="magma", vmin=low, vmax=high, aspect="auto")
                if j == 0:
                    ax.set_ylabel(
                        descriptions[k] + "\n通道 " + str(ch),
                        rotation=0,
                        ha="right",
                        va="center",
                        fontsize=12.1,
                        labelpad=10,
                        linespacing=1.55,
                    )
        save(fig, out / path, 182)

    panel(
        ["B18", "C13", "L14", "P16", "Y22"], [(1, 0), (2, 1), (3, 2), (4, 2), (5, 2)], "08_maps.png"
    )
    for layer in range(1, 6):
        panel(z["ids"].tolist(), [(layer, j) for j in range(3)], f"layer_{layer}_outputs.png")
    # 把三个空间卷积层的全部 128 个核另存，通道从左至右、从上至下对应 0 到 127。
    for k in (1, 3, 5):
        w = z[f"L{k}_weight"]
        fig, axes = plt.subplots(
            8, 16, figsize=(20, 10.1), gridspec_kw={"hspace": 0.41, "wspace": 0.10}
        )
        for j, ax in enumerate(axes.ravel()):
            v = np.hstack(list(w[j]))
            m = np.abs(v).max()
            pane(ax, v, cmap=DIV, vmin=-m, vmax=m, interpolation="nearest", aspect="auto")
            ax.set_title(str(j), fontsize=10.3, pad=2)
        save(fig, out / f"layer_{k}_filters.png", 128)
    z.close()


def occlusion(out, res):
    ims = read_ims()
    records = rows(res / "occlusion.csv")
    tags = ["B18", "C20", "P07", "P16"]
    fig, axs = plt.subplots(
        2,
        4,
        figsize=(10.7, 4.91),
        gridspec_kw={"hspace": 0.13, "wspace": 0.085, "height_ratios": [0.86, 1]},
    )
    cmap = DIV
    lim = 0.24
    for j, k in enumerate(tags):
        entries = [r for r in records if r["id"] == k]
        a = axs[0, j]
        pane(a, ims[k].resize((256, 256), Image.Resampling.BICUBIC), aspect="auto")
        a.set_title(
            k + "   " + entries[0]["true"] + " → " + entries[0]["predicted"], fontsize=12.5, pad=6
        )
        for q in [63.5, 127.5, 191.5]:
            a.axvline(q, c="white", alpha=0.8, lw=0.75)
            a.axhline(q, c="white", alpha=0.8, lw=0.75)
        b = axs[1, j]
        u = np.array([float(r["drop"]) for r in entries]).reshape(4, 4)
        pane(b, u, aspect="auto", cmap=cmap, vmin=-lim, vmax=lim, interpolation="nearest")
        for i, f in np.ndindex(4, 4):
            drop = u[i, f]
            s = f"{drop:+.2f}" if abs(drop) > 0.004999 else "0"
            b.text(
                f,
                i,
                s,
                ha="center",
                va="center",
                color="white" if abs(drop) > 0.125 else INK,
                fontsize=10.5,
            )
            r = entries[i * 4 + f]
            if r["predicted"] != r["after_class"]:
                b.add_patch(
                    Rectangle((f - 0.48, i - 0.48), 0.96, 0.96, fill=False, lw=2.1, color="#3D236D")
                )
                a.add_patch(
                    Rectangle(
                        (f * 64 + 0.9, i * 64 + 0.9),
                        61.4,
                        61.4,
                        fill=False,
                        lw=2.5,
                        color="#E5FF62",
                    )
                )
        for i in [0.5, 1.5, 2.5]:
            b.axvline(i, c="white", lw=1)
            b.axhline(i, c="white", lw=1)
    save(fig, out / "10_mask.png", 198)


def lighting(out, res):
    d = rows(res / "lighting.csv")
    keys = [
        "original",
        "dark",
        "bright",
        "warm",
        "cool",
        "gamma075",
        "gamma135",
        "dim_warm",
        "light_cool",
        "blur",
        "gray",
        "rot90",
        "jpeg",
    ]
    names = [
        "原图",
        "变暗",
        "变亮",
        "偏暖",
        "偏冷",
        "幂 0.75",
        "幂 1.35",
        "暗暖",
        "亮冷",
        "模糊",
        "灰度",
        "旋转",
        "压缩",
    ]
    fig, ax = plt.subplots(figsize=(11.1, 4.15))
    x = np.arange(len(keys))
    ax.axvspan(4.52, 8.48, color="#EAF0F7", zorder=-2)
    for j, (method, lab, c) in enumerate(
        [("main", "固定模型", TEAL), ("augmented", "光照增强对照", DUSK)]
    ):
        values = {r["test"]: int(r["correct"]) for r in d if r["method"] == method}
        y = [values[k] for k in keys]
        xp = x + (j - 0.5) * 0.378
        ax.bar(xp, y, width=0.349, color=c, label=lab)
        for xx, yy in zip(xp, y):
            ax.text(
                xx, yy - 5, str(yy), fontsize=9, rotation=90, va="top", ha="center", color="white"
            )
    ax.axhline(141.55, color=RUST, lw=1.4, ls="--", label="95% 门槛")
    ax.set_xticks(x, names, fontsize=10.5)
    ax.set_ylim(0, 155)
    ax.set_xlim(-0.6, 12.6)
    ax.set_ylabel("判对张数（共 149 张）")
    ax.set_yticks([0, 30, 60, 90, 120, 149])
    guides(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, fontsize=12)
    save(fig, out / "06_light.png", 200)


def external_graph(out, res):
    ext = read_json(res / "external_metrics.json")
    light = read_json(res / "light_external_metrics.json")["external"]["scores"]
    fig, ax = plt.subplots(
        1, 2, figsize=(11.1, 3.82), gridspec_kw={"wspace": 0.30, "width_ratios": (1.15, 1.20)}
    )
    ref = ext["v2"]
    y = np.array([3, 2, 1, 0])
    a = ax[0]
    for j, (v, c, desc) in enumerate(
        [(ext["v1"], "#97A9B3", "第一版"), (ref, TEAL, "固定模型"), (light, DUSK, "增强对照")]
    ):
        s = [r["recall"] for r in v["by_class"]] + [v["accuracy"]]
        a.barh(y + (0.225 * (1 - j)), s, height=0.197, color=c, label=desc)
    a.set_xticks([0, 0.25, 0.5, 0.75, 1])
    a.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    a.set_yticks(y, ["黑土", "红土", "黄土", "总体"])
    a.set_xlim(0, 1.04)
    a.set_ylim(-0.51, 3.53)
    guides(a, "x")
    a.tick_params(labelsize=11.5)
    a.legend(
        loc="lower left",
        ncol=3,
        bbox_to_anchor=(-0.03, 0.999),
        fontsize=10.8,
        columnspacing=1.05,
        handlelength=1,
        handletextpad=0.4,
    )
    a = ax[1]
    m = np.array(ref["matrix"])[[0, 2, 4]]
    pane(a, m / m.sum(1, keepdims=True), cmap=HEAT, vmin=0, vmax=1, aspect="auto")
    a.set_title("固定模型的五类预测去向", fontsize=14)
    a.set_yticks(range(3), [ZH[k] for k in [0, 2, 4]])
    a.set_xticks(range(5), ZH)
    a.tick_params(labelsize=11.6, pad=5)
    for i, j in np.ndindex(m.shape):
        s = m[i, j]
        a.text(
            j,
            i,
            str(s),
            ha="center",
            va="center",
            fontsize=15 if s else 11,
            color="white" if j == [0, 2, 4][i] else RUST if s else "#91A1AA",
            fontweight="bold" if s else "normal",
        )
    for coord in [0.5, 1.5, 2.5, 3.5]:
        a.axvline(coord, c="white")
    for coord in [0.5, 1.5]:
        a.axhline(coord, c="white")
    save(fig, out / "05_external.png", 200)


def joint_graph(out, res):
    d = rows(res / "joint_summary.csv")
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.7), gridspec_kw={"wspace": 0.26})
    a = axs[0]
    x = np.arange(5)
    for key, desc, c, mk in [
        ("course", "课程库", TEAL, "o"),
        ("added", "新增库", DUSK, "s"),
        ("all", "两库合计", RUST, "^"),
    ]:
        a.plot(
            x,
            [float(r["mean"]) for r in d if r["test"] == key],
            lw=2.15,
            color=c,
            label=desc,
            marker=mk,
            markersize=6.5,
        )
    a.set_title("两种来源的折外准确率", fontsize=14)
    a.set_ylim(0.84, 1.004)
    a.set_yticks([0.85, 0.90, 0.95, 1.0])
    guides(a)
    b = axs[1]
    dd = [r for r in d if r["test"] == "course"]
    for k, c, mk in [("C", "#296FA3", "o"), ("P", "#28896A", "D")]:
        b.plot(
            x,
            [float(r["mean_recall_" + k]) for r in dd],
            lw=2.15,
            color=c,
            label=ZH[SHORT.index(k)],
            marker=mk,
            markersize=6,
        )
    b.set_title("课程库中两个少数类的召回率", fontsize=14)
    b.set_ylim(0.78, 1.004)
    b.set_yticks([0.8, 0.85, 0.90, 0.95, 1])
    guides(b)
    for q in [a, b]:
        q.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        q.tick_params(labelsize=11.8)
        q.set_xticks(x, ["0", "5", "10", "20", "全部"])
        q.set_xlim(-0.18, 4.18)
        q.legend(
            ncol=3,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.097),
            fontsize=11.2,
            columnspacing=1.15,
            handlelength=1.7,
            handletextpad=0.42,
        )
    save(fig, out / "11_joint.png", 200)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="根据实验表格重绘报告插图。")
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--out", type=Path, default=FIGS)
    args = p.parse_args()
    theme()
    for step in [draw_core, layer_plots, occlusion, external_graph, joint_graph, lighting]:
        step(args.out, args.results)
