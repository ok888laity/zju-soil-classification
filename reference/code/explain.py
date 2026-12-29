"""读取真实 ConvNeXt 中间层，计算空间相关、五维分类分数 t-SNE 和局部遮挡。"""

import argparse
from pathlib import Path

import numpy as np
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import pairwise_distances
from soil_model import (
    MODELS,
    RESULTS,
    SHORT,
    ZH,
    dump,
    load_model,
    predict,
    rows,
    select,
    table,
)
from threadpoolctl import threadpool_limits

LAYER_PATHS = [
    "stem.0",
    "stem.1",
    "stages.0.blocks.0.conv_dw",
    "stages.0.blocks.0.mlp.fc1",
    "stages.0.blocks.1.conv_dw",
]
REFERENCES = ["luminance", "red_green", "contrast"]
EXAMPLES = ["B18", "C13", "L14", "P16", "Y22", "C20"]
MASKED = ["B18", "C13", "L14", "P16", "Y22", "B32", "C20", "P05", "P07"]


def embedding(out):
    data = [r for r in rows(out / "predictions.csv") if int(r["scored"])]
    z = np.array([[float(r["score_" + k]) for k in SHORT] for r in data])
    y = np.array([ZH.index(r["true"]) for r in data])

    def purity(x, k=5):
        d = pairwise_distances(x)
        np.fill_diagonal(d, np.inf)
        adj = np.argsort(d, axis=1)[:, :k]
        return (y[adj] == y[:, None]).mean(1)

    info = {"n": len(y), "dimension": z.shape[1], "knn_purity_5": float(purity(z).mean())}
    rec = [
        dict(
            id=r["id"],
            true=r["true"],
            predicted=r["predicted"],
            correct=r["correct"],
            gap=r["gap"],
            purity5=float(p),
        )
        for r, p in zip(data, purity(z))
    ]
    for per in [10, 30]:
        net = TSNE(
            n_components=2,
            perplexity=per,
            random_state=42,
            init="pca",
            learning_rate="auto",
            max_iter=1500,
        )
        loc = net.fit_transform(z)
        for i, p in enumerate(rec):
            p["x" + str(per)] = float(loc[i, 0])
            p["y" + str(per)] = float(loc[i, 1])
        info[str(per)] = {
            "kl": float(net.kl_divergence_),
            "trustworthiness5": float(trustworthiness(z, loc, n_neighbors=5)),
            "knn_purity_5": float(purity(loc).mean()),
        }
    table(out / "tsne.csv", rec)
    dump(out / "tsne_metrics.json", info)
    print("t-SNE", info, flush=True)


def layer_analysis(out, device):
    import torch
    import torch.nn.functional as fn
    from encode import images, load_branch, source, tensor, view

    device = device or "cpu"
    meta = [r for r in source("course") if int(r["scored"])]
    ims = list(images("course", meta))
    tr = np.array([r["test_fold"] != "1" for r in meta])
    te = ~tr
    ids = [r["id"] for r in meta]
    sel = [ids.index(k) for k in EXAMPLES]
    assert te[sel].all()
    net, mean, std = load_branch("dinocn", device)
    modules = dict(net.named_modules())
    hooks = []
    cache = {}

    def remember(key):
        def hook(m, inp, output):
            cache[key] = output

        return hook

    weights = {}
    for j, name in enumerate(LAYER_PATHS):
        module = modules[name]
        hooks.append(module.register_forward_hook(remember(j)))
        for p in ("weight", "bias"):
            weights[f"L{j + 1}_{p}"] = getattr(module, p).detach().cpu().numpy()

    def outputs(batch):
        cache.clear()
        inp = tensor(batch, 384, "full", mean, std)
        # 只需执行到第二个块。钩子读取的是下一个非线性/归一化之前的真实输出。
        st = net.stem(inp)
        for block in net.stages[0].blocks[:2]:
            st = block(st)
        return [
            cache[j].permute(0, 3, 1, 2) if j == 3 else cache[j] for j in range(len(LAYER_PATHS))
        ]

    def norm(x):
        # 平均到 8×8 输入像素对应的 48×48 网格并去掉外围一圈，减小边界影响。
        x = x[:, :, 1:-1, 1:-1].flatten(2)
        return fn.normalize(x - x.mean(dim=-1, keepdim=True), p=2, dim=2, eps=1.0e-6)

    corr = [[] for _ in LAYER_PATHS]
    with torch.inference_mode():
        for s in range(0, len(meta), 4):
            batch = ims[s : s + 4]
            a = outputs(batch)
            rgb = (
                torch.tensor(
                    np.stack([view(im, 384, "full") for im in batch]),
                    device=device,
                    dtype=torch.float32,
                ).permute(0, 3, 1, 2)
                / 255
            )
            r, g, b = rgb.unbind(1)
            bright = 0.299 * r + 0.587 * g + 0.114 * b
            patch = fn.avg_pool2d(torch.stack([bright, r - g, bright**2], dim=1), 8)
            texture = (patch[:, 2] - patch[:, 0] ** 2).clamp_min(0).sqrt()
            ref = norm(torch.stack([patch[:, 0], patch[:, 1], texture], dim=1))
            for j, x in enumerate(a):
                score = norm(fn.avg_pool2d(x, 2)) @ ref.transpose(1, 2)
                corr[j].append(score.cpu().numpy())
        chosen = []
        stats = []
        activation = {}
        cards = []
        for j, name in enumerate(LAYER_PATHS):
            mat = np.concatenate(corr[j]).astype(np.float64)
            # 先按图计算空间相关，逐图等权。每层按三种参照各选一个训练集绝对均值最大的未用通道。
            train = mat[tr].mean(0)
            test = mat[te].mean(0)
            channels = []
            for q, feature in enumerate(REFERENCES):
                ch = next(int(i) for i in np.argsort(-np.abs(train[:, q])) if i not in channels)
                channels.append(ch)
                chosen.append(
                    dict(
                        layer=j + 1,
                        path=name,
                        reference=feature,
                        channel=ch,
                        train=float(train[ch, q]),
                        holdout=float(test[ch, q]),
                        holdout_median=float(np.median(mat[te, ch, q])),
                        n_train=int(tr.sum()),
                        n_hold=int(te.sum()),
                    )
                )
            for c in range(train.shape[0]):
                for q, feature in enumerate(REFERENCES):
                    stats.append(
                        dict(
                            layer=j + 1,
                            path=name,
                            channel=c,
                            reference=feature,
                            train=float(train[c, q]),
                            holdout=float(test[c, q]),
                        )
                    )
            cards.append(
                dict(
                    layer=j + 1,
                    path=name,
                    weight_shape=list(weights[f"L{j + 1}_weight"].shape),
                    output_shape=[int(train.shape[0]), 96, 96],
                    channels=channels,
                )
            )
            activation[f"L{j + 1}_channels"] = np.asarray(channels)
        for j in range(len(LAYER_PATHS)):
            activation[f"L{j + 1}_output"] = []
        for i in sel:
            a = outputs([ims[i]])
            for j, x in enumerate(a):
                channels = cards[j]["channels"]
                activation[f"L{j + 1}_output"].append(x[0, channels].cpu().numpy())
        for j in range(len(LAYER_PATHS)):
            activation[f"L{j + 1}_output"] = np.stack(activation[f"L{j + 1}_output"])
    for h in hooks:
        h.remove()
    np.savez_compressed(out / "layers.npz", ids=EXAMPLES, **activation, **weights)
    dump(out / "layers.json", cards)
    table(out / "chosen_channels.csv", chosen)
    table(out / "channels.csv", stats)
    print("layers", cards, flush=True)


def occlusion(out, models, device):
    from encode import DEVICE, extract, images, source
    from PIL import Image

    data = [r for r in rows(out / "predictions.csv") if r["id"] in MASKED]
    meta = {r["id"]: r for r in source("course")}
    original = list(images("course", [meta[r["id"]] for r in data]))
    new = []
    for im in original:
        w, h = im.size
        y, x = np.rint(np.linspace(0, h, 5)).astype(int), np.rint(np.linspace(0, w, 5)).astype(int)
        pixels = np.asarray(im)
        avg = np.rint(pixels.mean((0, 1))).astype(np.uint8)
        new.append(im)
        for i in range(4):
            for j in range(4):
                a = pixels.copy()
                a[y[i] : y[i + 1], x[j] : x[j + 1]] = avg
                new.append(Image.fromarray(a))
    feat = extract(new, device=device or DEVICE)
    detail = []
    for i, r in enumerate(data):
        m = load_model(models / ("fold_" + r["fold"] + ".npz"))
        p = ZH.index(r["predicted"])
        s = predict(m, select(feat, slice(i * 17, i * 17 + 17)))
        assert s[0].argmax() == p
        np.testing.assert_allclose(s[0], [float(r["score_" + k]) for k in SHORT], atol=0.004)
        # 正值表示遮挡后，原预测类相对于当时最强竞争者的优势下降。
        margin = s[:, p] - np.delete(s, p, axis=1).max(axis=1)
        for k in range(16):
            detail.append(
                dict(
                    id=r["id"],
                    true=r["true"],
                    predicted=r["predicted"],
                    fold=int(r["fold"]),
                    row=k // 4 + 1,
                    col=k % 4 + 1,
                    before=float(margin[0]),
                    after=float(margin[k + 1]),
                    drop=float(margin[0] - margin[k + 1]),
                    after_class=ZH[s[k + 1].argmax()],
                )
            )
    table(out / "occlusion.csv", detail)
    print("occlusion", len(detail), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="+", choices=["layers", "tsne", "mask"])
    parser.add_argument("--device")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--models", type=Path, default=MODELS)
    args = parser.parse_args()
    with threadpool_limits(1):
        for name in args.parts:
            if name == "layers":
                layer_analysis(args.results, args.device)
            if name == "tsne":
                embedding(args.results)
            if name == "mask":
                occlusion(args.results, args.models, args.device)
