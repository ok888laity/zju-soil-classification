"""从文件或目录预测土壤照片。两个图像骨干各校验并加载一次，后续批次复用。"""

import argparse
from pathlib import Path
import sys
import numpy as np
from layout import MODELS3
from robust import load3, predict3, similarity
from soil_model import NAMES, SHORT, ZH, load_model, table, unit

IMAGE_SUFFIX = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


class Encoder:
    def __init__(self, device=None):
        from encode import DEVICE, load_branch

        self.device = device or DEVICE
        self.nets = {k: load_branch(k, self.device) for k in ("css", "sd3")}

    def __call__(self, images, batch_size=12):
        from encode import SIDE, VIEWS, color_histogram, tensor, forward
        import torch

        if not images or batch_size < 1:
            raise ValueError("请至少提供一幅图，批量大小须为正")
        features = {"hist": np.stack([color_histogram(im) for im in images])}
        with torch.inference_mode():
            for k, (net, mean, std) in self.nets.items():
                merged = {}
                for kind in VIEWS:
                    parts = {}
                    for lo in range(0, len(images), batch_size):
                        rgb = tensor(images[lo : lo + batch_size], SIDE[k], kind, mean, std)
                        d = forward(k, net, rgb)
                        for name, t in d.items():
                            parts.setdefault(name, []).append(t.cpu().numpy())
                    for name, chunks in parts.items():
                        merged.setdefault(name, []).append(np.concatenate(chunks))
                for name, views in merged.items():
                    features[name] = unit(np.stack(views, axis=1).astype("float64").mean(1))
        return features


def files(inputs):
    paths = []
    for path in inputs:
        if path.is_file():
            paths.append(path)
        elif path.is_dir():
            paths.extend(
                f
                for f in sorted(path.rglob("*"))
                if f.is_file() and f.suffix.lower() in IMAGE_SUFFIX
            )
        else:
            raise FileNotFoundError(path)
    if not paths:
        raise ValueError("找不到图像")
    return list(dict.fromkeys(paths))


def advice_text(warn, mono):
    hints = []
    if warn:
        hints.append("与课程图差异较大，建议补拍土样近景")
    if mono:
        hints.append("颜色信息不足，建议补拍彩色照片")
    return "。".join(hints)


def score_files(paths, device=None, bs=12):
    from encode import decode

    model = load3()
    ref = load_model(MODELS3 / "reference.npz")
    enc = Encoder(device)
    print("设备", enc.device)
    errors = []
    out = []
    for lo in range(0, len(paths), 96):
        good, ims = [], []
        for f in paths[lo : lo + 96]:
            try:
                im = decode(f.read_bytes())
            except (OSError, ValueError) as exc:
                print("无法读取", f, exc, file=sys.stderr)
                errors.append(f)
                continue
            good.append(f)
            ims.append(im)
        if not good:
            continue
        x = enc(ims, bs)
        parts = predict3(model, x, parts=True)
        sim, warn = similarity(ref, x)
        for j, (f, v) in enumerate(zip(good, parts["z"], strict=True)):
            a, b = np.argsort(-v, kind="stable")[:2]
            mono = bool(parts["gray"][j])
            note = advice_text(warn[j], mono)
            print(f"{f.name}  {ZH[a]} ({NAMES[a]})  次选 {ZH[b]}  分差 {v[a] - v[b]:.4f}  {note}")
            out.append(
                dict(
                    file=str(f.resolve()),
                    predicted=ZH[a],
                    runner_up=ZH[b],
                    gap=float(v[a] - v[b]),
                    **{"score_" + s: float(val) for s, val in zip(SHORT, v)},
                    gray_route=int(mono),
                    mixture="" if mono else float(parts["w"][j]),
                    max_cosine=float(sim[j]),
                    atypical=int(warn[j]),
                    note=note,
                )
            )
    return out, errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="*", type=Path)
    p.add_argument("--save", type=Path)
    p.add_argument("--device", choices=["mps", "cuda", "cpu"])
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--fetch", action="store_true", help="从原发布地址下载两组视觉权重并核对摘要")
    args = p.parse_args()
    if args.fetch:
        from assets import fetch_weight

        for k in ["css", "sd3"]:
            fetch_weight(k)
        if not args.inputs:
            return
    if not args.inputs or args.batch_size < 1:
        p.error("请传入图像文件或目录，批量大小必须为正数")
    try:
        paths = files(args.inputs)
        if args.save and any(args.save.resolve() == q.resolve() for q in paths):
            p.error("不能覆盖输入照片")
        out, errors = score_files(paths, args.device, args.batch_size)
    except (FileNotFoundError, ValueError) as exc:
        p.error(str(exc))
    if not out:
        p.error("没有可用的图片")
    if args.save:
        table(args.save, out)
    print(
        f"共 {len(out)} 张成功，{len(errors)} 张读取失败。分数只比较同一张图中的备选类别，不是概率。"
    )
    if errors:
        sys.exit(2)


if __name__ == "__main__":
    main()
