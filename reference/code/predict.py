"""预测文件或文件夹。不联网，不使用标签。输出最大分数对应类别和次选类别。"""

import argparse
from pathlib import Path

import numpy as np
from encode import DEVICE, decode, extract
from soil_model import MODELS, NAMES, SHORT, ZH, load_model, predict, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--model", type=Path, default=MODELS / "all.npz")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--device", default=DEVICE)
    args = parser.parse_args()
    files = []
    for source in args.inputs:
        if source.is_file():
            files.append(source)
        elif source.is_dir():
            files.extend(
                f
                for f in sorted(source.rglob("*"))
                if f.is_file()
                and f.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
            )
        else:
            parser.error(f"路径不存在 {source}")
    if not files:
        parser.error("找不到图像")
    model = load_model(args.model)
    out = []
    for lo in range(0, len(files), 96):
        paths = files[lo : lo + 96]
        ims = [decode(f.read_bytes()) for f in paths]
        feat = extract(ims, device=args.device)
        z = predict(model, feat)
        for f, s in zip(paths, z):
            a, b = np.argsort(-s, kind="stable")[:2]
            print(f"{f.name}  {ZH[a]} ({NAMES[a]})    次选 {ZH[b]}    分差 {s[a] - s[b]:.4f}")
            out.append(
                dict(
                    file=str(f),
                    predicted=ZH[a],
                    runner_up=ZH[b],
                    gap=float(s[a] - s[b]),
                    **{"score_" + k: float(v) for k, v in zip(SHORT, s)},
                )
            )
    if args.save:
        table(args.save, out)
    print("分数仅用于同一张图的类别排序，不代表概率。")


if __name__ == "__main__":
    main()
