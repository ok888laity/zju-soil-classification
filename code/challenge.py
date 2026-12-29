"""六种新图像变化，仅用于固定方案后的预测。"""

from io import BytesIO
from pathlib import Path
import layout  # noqa: F401  先设置只读参考代码的导入路径。
import numpy as np

CHALLENGE = ["shadow", "green", "veil", "phone", "corner", "night"]
LABELS = ["局部阴影", "偏绿光照", "逆光雾化", "压缩缩图", "局部裁剪", "冷色暗光"]


def transform(im, tag):
    from PIL import Image

    w, h = im.size
    if tag == "corner":
        return im.crop((round(w * 0.25), round(h * 0.25), w, h))
    if tag == "phone":
        r = min(1.0, 96 / min(w, h))
        im = im.resize((round(w * r), round(h * r)), Image.Resampling.LANCZOS)
        buf = BytesIO()
        im.save(buf, format="JPEG", quality=35, subsampling=2)
        with Image.open(BytesIO(buf.getvalue())) as compressed:
            return compressed.convert("RGB")
    p = np.asarray(im, dtype=np.float64) / 255
    if tag == "shadow":
        x = np.linspace(0, 1, w)
        p *= (0.45 + 0.60 * (3 * x * x - 2 * x * x * x))[None, :, None]
    elif tag == "green":
        p *= [0.94, 1.07, 0.96]
    elif tag == "veil":
        p = 0.82 * p + 0.18 * np.array([1.0, 0.97, 0.93])
    elif tag == "night":
        p = p**1.25 * [0.81, 0.90, 1.04]
    else:
        raise ValueError(tag)
    return Image.fromarray(np.clip(np.rint(p * 255), 0, 255).astype("uint8"))


def build(out, device=None):
    from encode import DEVICE, images, source, extract, save_features

    meta = [r for r in source("course") if int(r["scored"])]
    original = list(images("course", meta))
    for tag in CHALLENGE:
        print("Test variant", tag, flush=True)
        ff = extract([transform(im, tag) for im in original], device=device or DEVICE)
        save_features(out / f"challenge_{tag}.npz", meta, ff)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    build(args.out, args.device)
