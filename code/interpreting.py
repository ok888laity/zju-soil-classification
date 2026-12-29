"""分析实际参与 V3 推理的 SigLIP 2 前三层，并从五维折外输出计算 t-SNE。"""

import argparse
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import layout  # noqa: F401  先设置只读参考代码的导入路径。
from soil_model import table, dump
from explain import embedding

PATHS = ["patch_embed.proj", "blocks.0.norm1", "blocks.0.attn.qkv"]
REFS = ["亮度", "红绿差", "局部反差"]
EXAMPLES = ["B18", "C13", "L14", "P16", "Y22", "C20"]


def make_ref(image):
    from encode import view

    p = view(image, 256, "full").astype("float32") / 255.0
    rgb = p.reshape(16, 16, 16, 16, 3).transpose(0, 2, 1, 3, 4).reshape(256, 256, 3)
    g = rgb @ np.float32([0.299, 0.587, 0.114])
    rg = rgb[:, :, 0] - rgb[:, :, 1]
    return np.stack([g.mean(1), rg.mean(1), g.std(1)], axis=0)


def channels(out, device="cpu"):
    from encode import source, images, load_branch, tensor
    import torch
    from torch.nn import functional as F

    meta = [r for r in source("course") if int(r["scored"])]
    ids = [r["id"] for r in meta]
    tr = np.array([r["test_fold"] != "1" for r in meta])
    assert not any(tr[ids.index(k)] for k in EXAMPLES)
    pics = list(images("course", meta))
    refs = np.stack([make_ref(im) for im in pics])
    net, mu, sigma = load_branch("css", device)
    modules = [net.get_submodule(k) for k in PATHS]
    assert net.num_prefix_tokens == 0
    shape = [list(layer.weight.shape) for layer in modules]
    assert shape == [[768, 3, 16, 16], [768], [2304, 768]]

    def project(part, check=False):
        inp = tensor(part, 256, "full", mu, sigma)
        a = net.patch_embed.proj(inp)
        tokens = net.patch_embed.norm(a.flatten(2).transpose(1, 2))
        t = net.norm_pre(net.patch_drop(net._pos_embed(tokens)))
        b = net.blocks[0].norm1(t)
        c = net.blocks[0].attn.qkv(b)
        if check:
            seen = {}

            def watch(idx):
                def hook(m, input, result):
                    seen[idx] = result.detach().clone()

                return hook

            handles = [m.register_forward_hook(watch(i)) for i, m in enumerate(modules)]
            try:
                net.forward_features(inp)
            finally:
                for h in handles:
                    h.remove()
            for i, x in enumerate((a, b, c)):
                torch.testing.assert_close(x, seen[i], atol=1.0e-5, rtol=1.0e-5)
        return [a.flatten(2), b.transpose(1, 2), c.transpose(1, 2)]

    with torch.inference_mode():
        corr = [[] for _ in PATHS]
        for lo in range(0, len(ids), 10):
            maps = project(pics[lo : lo + 10], check=not lo)
            ref = torch.from_numpy(refs[lo : lo + 10]).to(device)
            ref = F.normalize(ref - ref.mean(2, keepdim=True), dim=2)
            for i, feat in enumerate(maps):
                x = F.normalize(feat - feat.mean(2, keepdim=True), dim=2)
                corr[i].append((x @ ref.transpose(1, 2)).cpu().numpy())
        data = {
            "id": np.array(ids),
            "example": np.array(EXAMPLES),
            "references": refs.reshape(-1, 3, 16, 16),
        }
        records = []
        desc = []
        selected = []
        for i, m in enumerate(modules):
            scores = np.concatenate(corr[i])
            avg = scores[tr].mean(0)
            sel = [int(np.argmax(avg[:, j])) for j in range(3)]
            selected.append(sel)
            desc.append(
                dict(
                    layer=i + 1,
                    path=PATHS[i],
                    weight=shape[i],
                    output=[[768, 16, 16], [256, 768], [256, 2304]][i],
                    channels=sel,
                )
            )
            for j, ch in enumerate(sel):
                records.append(
                    dict(
                        layer=i + 1,
                        module=PATHS[i],
                        reference=REFS[j],
                        channel=ch,
                        role=("Q", "K", "V")[ch // 768] if i == 2 else "",
                        train_r=float(scores[tr, ch, j].mean()),
                        test_r=float(scores[~tr, ch, j].mean()),
                        n_train=int(tr.sum()),
                        n_test=int((~tr).sum()),
                    )
                )
            data[f"correlation{i + 1}"] = scores
            pick = slice(None) if i == 1 else sel
            data[f"w{i + 1}"] = m.weight[pick].detach().cpu().numpy()
            data[f"b{i + 1}"] = m.bias[pick].detach().cpu().numpy()
        act = [[] for _ in PATHS]
        for lo in range(0, len(ids), 10):
            for i, x in enumerate(project(pics[lo : lo + 10])):
                act[i].append(x[:, selected[i]].cpu().numpy().reshape(-1, 3, 16, 16))
        for i in range(3):
            data[f"output{i + 1}"] = np.concatenate(act[i])
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out / "activations.npz", **data)
    table(out / "channels.csv", records)
    dump(out / "layers.json", desc)
    print("Layer outputs verified", selected, flush=True)


def learncurve(out, cache=None):
    from evaluate import kfold
    from study import course
    from robust import fit3, predict3, take

    _, _, meta, y, t, bank = course(*([cache] if cache else []))
    results = []
    for rep in range(5):
        for f, (tr, te) in enumerate(kfold(y, 42), 1):
            rng = np.random.default_rng(917 + f * 10000 + rep)
            pools = [rng.permutation(tr[y[tr] == c]) for c in range(5)]
            for pct in [20, 40, 60, 80, 100]:
                if pct == 100 and rep != 0:
                    continue
                sub = np.sort(
                    np.concatenate([q[: max(1, round(len(q) * pct / 100))] for q in pools])
                )
                assert not np.intersect1d(sub, te).size
                m = fit3(bank, y, sub, t)
                p = predict3(m, take(bank["original"], te)).argmax(1)
                r = predict3(m, take(bank["original"], sub)).argmax(1)
                results.append(
                    dict(
                        percent=pct,
                        repetition=rep + 1,
                        fold=f,
                        train=len(sub),
                        test=len(te),
                        train_right=int((r == y[sub]).sum()),
                        test_right=int((p == y[te]).sum()),
                    )
                )
    table(out / "learning.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("actions", nargs="+", choices=["layers", "tsne", "curve"])
    args = p.parse_args()
    with threadpool_limits(1):
        for act in args.actions:
            if act == "tsne":
                embedding(args.out)
            elif act == "layers":
                channels(args.out, args.device)
            elif act == "curve":
                learncurve(args.out)
