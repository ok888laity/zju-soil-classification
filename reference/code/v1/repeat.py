"""用四个附加种子重复相同的五折流程，检查成绩是否依赖一次划分。主结果始终取 seed=42。"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from soil import (
    CN,
    ROOT,
    SEED,
    load_net,
    pil_array,
    read_data,
    read_rows,
    scores,
    split_data,
    tensorize,
    write_rows,
)
from train import EPOCHS, infer, train_model

EXTRA_SEEDS = [7, 123, 314, 2026]


def main(out):
    rows, imgs = read_data()
    ims = [Image.fromarray(pil_array(im)) for im in imgs]
    x = tensorize([np.asarray(im) for im in ims])
    y = torch.tensor([r["target"] for r in rows], dtype=torch.long)
    keep = np.where([r["scored"] for r in rows])[0]
    primary = read_rows(out / "predictions.csv")
    assert [r["id"] for r in primary] == [r["id"] for r in rows]
    summaries, records, fold_stats = [], [], []
    for seed in [SEED] + EXTRA_SEEDS:
        pred = np.full(len(rows), -1)
        splits = split_data(rows, seed=seed)
        with tempfile.TemporaryDirectory() as temp:
            for f, (tr, va, te, _) in enumerate(splits, 1):
                if seed == SEED:
                    pred[te] = [CN.index(primary[i]["predicted"]) for i in te]
                    epoch = int(read_rows(out / "folds.csv")[f - 1]["best_epoch"])
                else:
                    path = Path(temp) / f"{f}.pt"
                    _, epoch = train_model(seed + f, ims, x, y, tr, va, path, f, EPOCHS)
                    pred[te] = infer(load_net(path), x[te]).argmax(1).numpy()
                fold_stats.append(
                    dict(
                        seed=seed,
                        fold=f,
                        epoch=epoch,
                        test_n=len(te),
                        correct=int((pred[te] == y[te].numpy()).sum()),
                    )
                )
                print(
                    f"seed={seed} fold={f} best={epoch} correct={fold_stats[-1]['correct']}/{len(te)}",
                    flush=True,
                )
        m = scores(y[keep].numpy(), pred[keep])
        assert (pred[keep] >= 0).all()
        summaries.append(
            dict(
                seed=seed,
                n=m["n"],
                correct=m["correct"],
                accuracy=m["accuracy"],
                macro_f1=m["macro_f1"],
                **{CN[i]: m["matrix"][i][i] for i in range(5)},
            )
        )
        records.extend(
            dict(
                seed=seed,
                id=rows[i]["id"],
                fold=rows[i]["test_fold"],
                true=CN[y[i]],
                prediction=CN[pred[i]],
                correct=int(pred[i] == y[i]),
            )
            for i in keep
        )
        write_rows(out / "robustness.csv", summaries)
        write_rows(out / "robustness_folds.csv", fold_stats)
        write_rows(out / "robustness_predictions.csv", records)
        print(summaries[-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "work" / "v1")
    main(p.parse_args().out)
