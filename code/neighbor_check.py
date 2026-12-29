"""用冻结 DINOv2 单视图检索遗漏候选，供人工核对。与分类器无参数共享。"""

import argparse
from pathlib import Path
import numpy as np
from newscan import collect
from soil_model import table


def candidates(folder):
    from encode import DEVICE, load_branch, tensor, forward, SIDE
    from soil_model import unit
    import torch

    folder.mkdir(exist_ok=True, parents=True)
    ds, n, _ = collect(folder)
    keys, pics = zip(*ds)
    vec = []
    net, mean, std = load_branch("d2", DEVICE)
    with torch.inference_mode():
        for i in range(0, len(keys), 16):
            batch = pics[i : i + 16]
            inp = tensor(batch, SIDE["d2"], "full", mean, std)
            vec.append(forward("d2", net, inp)["d2_emb"].cpu().numpy())
            if i % 256 == 0:
                print("DINOv2", i, len(keys), flush=True)
    u = unit(np.vstack(vec).astype("float64"))
    sim = u[n:] @ u.T
    candidates = []
    for k, row in enumerate(sim, n):
        for branch, inds in [("known", np.arange(n)), ("new", np.arange(n, len(keys)))]:
            ix = inds[inds != k]
            best = ix[np.argsort(-row[ix])[:6]]
            for j in best:
                candidates.append(
                    dict(a=keys[k], b=keys[j], pool=branch, cosine=round(float(row[j]), 6))
                )
    table(folder / "neighbors.csv", candidates)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    candidates(args.out)
