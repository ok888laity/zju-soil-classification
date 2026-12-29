"""训练五个外折模型及一个用于新照片的全量模型，保存逐轮记录和折外预测。"""

import argparse
import copy
import platform
import time
from pathlib import Path

import numpy as np
import PIL
import sklearn
import torch
from PIL import Image, ImageFilter, ImageOps
from soil import (
    CN,
    NAMES,
    ROOT,
    SEED,
    SHORT,
    SIZE,
    SoilCNN,
    load_net,
    pil_array,
    read_data,
    save_json,
    scores,
    setup,
    split_data,
    tensorize,
    write_rows,
)
from torch.nn import functional as F

EPOCHS, BATCH = 50, 16
LR, DECAY, MIN_LR = 0.003, 0.01, 0.0001


def augment(image, rng):
    """只在训练集调用。随机取正方形画面的 75% 至 100% 边长，翻转，轻调明暗。"""
    s = int(rng.integers(3 * SIZE // 4, SIZE + 1))
    a, b = rng.integers(0, SIZE + 1 - s, 2)
    im = image.crop((a, b, a + s, b + s)).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    if rng.random() < 0.5:
        im = ImageOps.mirror(im)
    if rng.random() < 0.5:
        im = ImageOps.flip(im)
    px = np.asarray(im).astype(np.float32)
    return np.clip(px * float(rng.uniform(0.90, 1.10)), 0, 255).astype(np.uint8)


@torch.no_grad()
def infer(net, x):
    net.eval()
    return torch.cat([net(b) for b in x.split(32)])


def train_model(seed, images, x, y, ix, val, path, fold, steps):
    rng = setup(seed)
    net = SoilCNN().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=MIN_LR)
    best_loss, state, log = float("inf"), None, []
    for ep in range(1, steps + 1):
        net.train()
        lr = optimizer.param_groups[0]["lr"]
        draws = rng.permutation(np.repeat(ix, 2))  # 每张训练图每轮产生两个独立视图
        for idx in np.array_split(draws, int(np.ceil(len(draws) / BATCH))):
            batch = tensorize([augment(images[i], rng) for i in idx])
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(batch), y[idx])
            loss.backward()
            optimizer.step()
        schedule.step()
        # 训练和验证曲线均用当轮结束时的模型、未增强图像，口径一致。
        net.eval()
        tr = infer(net, x[ix])
        row = dict(
            fold=fold,
            epoch=ep,
            lr=lr,
            train_loss=F.cross_entropy(tr, y[ix]).item(),
            train_acc=(tr.argmax(1) == y[ix]).double().mean().item(),
        )
        if val is not None:
            v = infer(net, x[val])
            row.update(
                val_loss=F.cross_entropy(v, y[val]).item(),
                val_acc=(v.argmax(1) == y[val]).double().mean().item(),
            )
            update = row["val_loss"] < best_loss
            if update:
                best_loss = row["val_loss"]
        else:
            update = ep == steps
        if update:
            state = dict(
                weights=copy.deepcopy(net.state_dict()),
                classes=NAMES,
                size=SIZE,
                epoch=ep,
                seed=seed,
                fold=fold,
            )
        log.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    return log, state["epoch"]


def intervention_images(resized):
    return {
        "original": tensorize([np.asarray(x) for x in resized]),
        "gray": tensorize([np.asarray(x.convert("L").convert("RGB")) for x in resized]),
        "blur": tensorize(
            [np.asarray(x.filter(ImageFilter.GaussianBlur(radius=2))) for x in resized]
        ),
    }


def main(out):
    t0 = time.monotonic()
    rows, original = read_data()
    splits = split_data(rows)
    # 每行字段顺序固定，便于表格软件直接打开
    fields = [k for k in rows[0] if not k.startswith("fold_") and k != "test_fold"]
    fields += ["test_fold"] + [f"fold_{i}" for i in range(1, 6)]
    rows = [{k: r[k] for k in fields} for r in rows]
    write_rows(out / "manifest.csv", rows)
    resized = [Image.fromarray(pil_array(im)) for im in original]
    conditions = intervention_images(resized)
    x = conditions["original"]
    y = torch.tensor([r["target"] for r in rows], dtype=torch.long)
    keep = np.where([r["scored"] for r in rows])[0]
    logits = {k: torch.full((len(rows), 5), float("nan")) for k in conditions}
    curve, folds = [], []
    for fold, (tr, va, test, extra) in enumerate(splits, start=1):
        path = out / "models" / f"fold_{fold}.pt"
        log, best = train_model(SEED + fold, resized, x, y, tr, va, path, fold, EPOCHS)
        curve.extend(log)
        net = load_net(path)
        # 到此才对当前折留出的测试图像推断。测试不参与选轮或任何梯度更新。
        for k in conditions:
            logits[k][extra] = infer(net, conditions[k][extra])
        pred = logits["original"][test].argmax(1).numpy()
        m = scores(y[test].numpy(), pred)
        chosen = log[best - 1]
        folds.append(
            dict(
                fold=fold,
                n_train=len(tr),
                n_val=len(va),
                n_test=len(test),
                best_epoch=best,
                train_loss=chosen["train_loss"],
                train_acc=chosen["train_acc"],
                val_loss=chosen["val_loss"],
                val_acc=chosen["val_acc"],
                test_correct=m["correct"],
                test_acc=m["accuracy"],
                test_macro_f1=m["macro_f1"],
            )
        )
        print(
            f"fold {fold}: epoch {best}, {m['correct']}/{len(test)} correct, macro-F1 {m['macro_f1']:.4f}",
            flush=True,
        )
        write_rows(out / "history.csv", curve)
        write_rows(out / "folds.csv", folds)
    assert all(t.isfinite().all() for t in logits.values())
    probs = {k: t.softmax(dim=1).numpy() for k, t in logits.items()}
    z = logits["original"].numpy()
    records = []
    for i, r in enumerate(rows):
        p = probs["original"][i]
        a, b = np.argsort(-p)[:2]
        line = dict(
            id=r["id"],
            path=r["path"],
            group=r["group"],
            scored=r["scored"],
            fold=r["test_fold"],
            true=r["label"],
            predicted=CN[a],
            correct=int(a == r["target"]),
            top1_p=float(p[a]),
            runner_up=CN[b],
            top2_p=float(p[b]),
            gap=float(p[a] - p[b]),
        )
        for j, label in enumerate(SHORT):
            line[f"p_{label}"] = float(p[j])
            line[f"logit_{label}"] = float(z[i, j])
        for k in ["gray", "blur"]:
            line[f"{k}_pred"] = CN[probs[k][i].argmax()]
            line[f"{k}_true_p"] = float(probs[k][i, r["target"]])
        records.append(line)
    write_rows(out / "predictions.csv", records)
    errors = [r for r in records if r["scored"] and not r["correct"]]
    write_rows(out / "errors.csv", errors, fields=list(records[0]))
    stats = {k: scores(y[keep].numpy(), pr[keep].argmax(1)) for k, pr in probs.items()}
    stats["all_files"] = scores(y.numpy(), probs["original"].argmax(1))
    stats["n_parameters"] = sum(p.numel() for p in net.parameters())
    stats["fold_accuracy_sd"] = float(np.std([r["test_acc"] for r in folds], ddof=1))
    stats["fold_accuracy_mean"] = float(np.mean([r["test_acc"] for r in folds]))
    save_json(out / "metrics.json", stats)
    write_rows(out / "class_metrics.csv", stats["original"]["per_class"])
    print("OOF", stats["original"], flush=True)
    # 仅供没有标签的新图预测。沿用同一学习率日程，按各折最优轮数的中位数停止。
    median = int(np.median([r["best_epoch"] for r in folds]))
    log, _ = train_model(
        SEED + 100, resized, x, y, keep, None, out / "models" / "all.pt", 0, median
    )
    write_rows(out / "refit_history.csv", log)
    save_json(
        out / "settings.json",
        dict(
            seed=SEED,
            max_epochs=EPOCHS,
            batch_cap=BATCH,
            learning_rate=LR,
            min_learning_rate=MIN_LR,
            weight_decay=DECAY,
            views_per_epoch=2,
            refit_epochs=median,
            size=SIZE,
            classes=NAMES,
            device="CPU",
            threads=torch.get_num_threads(),
            python=platform.python_version(),
            torch=str(torch.__version__),
            numpy=np.__version__,
            scikit_learn=sklearn.__version__,
            pillow=PIL.__version__,
            elapsed_seconds=round(time.monotonic() - t0, 2),
        ),
    )
    print(f"全量重训 {median} 轮。总用时 {time.monotonic() - t0:.1f} 秒。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "work" / "v1")
    main(parser.parse_args().out)
