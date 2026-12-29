"""使用真实图片构建可复用的特征缓存。新图推理同样调用 extract。"""

import argparse
import gc
import hashlib
import time
import zipfile
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from assets import CARDS, COURSE_SHA, EXTERNAL_SHA, WEIGHTS
from PIL import Image, ImageFilter, ImageOps
from safetensors.torch import load_file
from soil_model import CACHE, DATA, PROTOCOL, check, read_json, rows, sha, unit

torch.set_num_threads(4)
cv2.setNumThreads(1)
DEVICE = (
    "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
)
SIDE = {"css": 256, "sd3": 256, "dinocn": 384, "d2": 224, "PEB": 224}
VIEWS = ("full", "flip", "central")
STRESS = ("dark", "bright", "warm", "cool", "blur", "gray", "rot90", "jpeg")


def decode(blob):
    with Image.open(BytesIO(blob)) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def source(name):
    if name == "proxy":
        return rows(PROTOCOL / "proxy.csv")
    if name == "external":
        return [r for r in rows(PROTOCOL / "external.csv") if r["status"] == "kept"]
    if name == "course":
        return rows(PROTOCOL / "manifest.csv")
    raise ValueError(name)


def images(name, meta):
    if name == "proxy":
        for r in meta:
            p = DATA / "proxy" / (r["id"] + ".raw")
            if sha(p) != r["sha256"]:
                raise ValueError(p)
            yield decode(p.read_bytes())
        return
    path, digest = (
        (DATA / "soil-types.zip", COURSE_SHA)
        if name == "course"
        else (DATA / "comp.zip", EXTERNAL_SHA)
    )
    if sha(path) != digest:
        raise ValueError(f"压缩包版本有误 {path}")
    with zipfile.ZipFile(path) as z:
        for r in meta:
            blob = z.read(r["path"])
            if hashlib.sha256(blob).hexdigest() != r["sha256"]:
                raise ValueError(r["path"])
            yield decode(blob)


def color_histogram(im, side=224):
    """3 区域 × 7 通道 × 24 桶。分母是区域像素数，超出给定区间的值不进入桶中。"""
    rgb = np.asarray(im.resize((side, side), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    r, g, b = rgb.transpose(2, 0, 1)
    h, s, v = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).transpose(2, 0, 1)
    light, a, bb = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).transpose(2, 0, 1)
    yy, xx = np.indices(light.shape)
    core = (abs(xx - side / 2) < side * 0.3) & (abs(yy - side / 2) < side * 0.3)
    mask = ((v < 0.93) | (s > 0.22)) & ((h < 80) | (h > 335) | (s < 0.16))
    full = np.ones_like(light, dtype=bool)
    channels = [
        (light, (0, 100)),
        (a, (-25, 50)),
        (bb, (-15, 70)),
        ((h + 40) % 360 - 40, (-30, 90)),
        (s, (0, 1)),
        (r - g, (-0.1, 0.45)),
        (g - b, (-0.1, 0.45)),
    ]
    hist = []
    for region in (full, core, mask):
        if region.mean() < 0.05:
            region = full
        for pixel, limits in channels:
            hist.append(np.histogram(pixel[region], bins=24, range=limits)[0] / region.sum())
    return np.sqrt(np.concatenate(hist))


def view(im, side, kind):
    if kind == "central":
        w, h = im.size
        a = (1 - 0.70) / 2
        im = im.crop((round(w * a), round(h * a), round(w * (a + 0.70)), round(h * (a + 0.70))))
    im = im.resize((side, side), Image.Resampling.BICUBIC)
    if kind == "flip":
        im = ImageOps.mirror(im)
    return np.asarray(im)


def load_branch(key, device=DEVICE):
    spec = CARDS[key]
    path = WEIGHTS / (key + ".safetensors")
    if not path.exists():
        raise FileNotFoundError(f"{path} 缺失，请按 README 下载图像编码器")
    if sha(path) != spec["sha256"]:
        raise ValueError(f"权重版本有误 {path}")
    name = spec["id"].split("/")[-1]
    cfg = timm.models.get_pretrained_cfg(name)
    net = timm.create_model(name, pretrained=False)
    net.load_state_dict(load_file(path), strict=True)
    if key in ("sd3", "d2"):
        net.set_input_size(img_size=SIDE[key])
    net = net.eval().requires_grad_(False).to(device)
    mean, std = [torch.tensor(v, device=device).reshape(1, 3, 1, 1) for v in (cfg.mean, cfg.std)]
    return net, mean, std


def tensor(ims, side, kind, mean, std):
    batch = np.stack([view(im, side, kind) for im in ims])
    return (
        torch.from_numpy(batch).to(mean.device).permute(0, 3, 1, 2).float() / 255.0 - mean
    ) / std


def forward(key, net, x):
    middle = []
    h = None
    if key in ("css", "sd3", "PEB"):
        h = net.blocks[round(len(net.blocks) * 0.83) - 1].register_forward_hook(
            lambda m, args, y: middle.append(y)
        )
    try:
        last = net.forward_features(x)
        pool = net.forward_head(last, pre_logits=True)
    finally:
        if h is not None:
            h.remove()
    out = {}
    if key != "sd3":
        out[key + "_emb"] = pool
    if middle:
        skip = net.num_prefix_tokens
        out[key + "_m83mean"] = middle[0][:, skip:].mean(dim=1)
        out[key + "_lastmean"] = last[:, skip:].mean(dim=1)
        if key == "sd3":
            torch.testing.assert_close(pool, out[key + "_lastmean"], rtol=1e-5, atol=1e-5)
    return out


@torch.inference_mode()
def extract(ims, include_split=False, device=DEVICE, bs=12, branches=None):
    """每幅图的编码过程独立。只有分组检查才需要 DINOv2。"""
    if len(ims) == 0:
        raise ValueError("没有图片")
    start = time.monotonic()
    feat = {}
    if branches is None:
        branches = ["css", "sd3", "dinocn"] + (["d2"] if include_split else [])
        feat["hist"] = np.stack([color_histogram(im) for im in ims])
    for key in branches:
        net, mean, std = load_branch(key, device)
        batch = min(bs, 6) if SIDE[key] > 336 else bs
        all_views = []
        for kind in VIEWS:
            parts = []
            for lo in range(0, len(ims), batch):
                x = tensor(ims[lo : lo + batch], SIDE[key], kind, mean, std)
                out = forward(key, net, x)
                parts.append({k: v.cpu().numpy() for k, v in out.items()})
            all_views.append({k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
            print(
                f"{device} | {key} | {kind} | {len(ims)} images | {time.monotonic() - start:.1f}s",
                flush=True,
            )
        for k in all_views[0]:
            feat[k] = unit(
                np.stack([v[k] for v in all_views], axis=1).astype("float64").mean(axis=1)
            )
        del net, out
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        if device == "cuda":
            torch.cuda.empty_cache()
    if "hist" in feat:
        check(feat)
    return feat


def change(im, tag):
    gains = {"dark": 0.7, "bright": 1.25, "warm": [1.12, 1, 0.88], "cool": [0.88, 1, 1.12]}
    if tag in gains:
        a = np.asarray(im, dtype=np.float64) * gains[tag]
        return Image.fromarray(np.clip(np.rint(a), 0, 255).astype("uint8"))
    if tag == "blur":
        return im.filter(ImageFilter.GaussianBlur(radius=2 * im.width / 256))
    if tag == "gray":
        return im.convert("L").convert("RGB")
    if tag == "rot90":
        return im.transpose(Image.Transpose.ROTATE_90)
    if tag == "jpeg":
        buf = BytesIO()
        im.save(buf, format="JPEG", quality=25)
        return decode(buf.getvalue())
    raise KeyError(tag)


@torch.inference_mode()
def make_text(definition):
    from transformers import AutoTokenizer, SiglipModel

    folder = WEIGHTS / "text"
    if sha(folder / "model.safetensors") != CARDS["sgtog"]["sha256"]:
        raise ValueError("text model")
    for name, digest in read_json(PROTOCOL / "tokenizer.json").items():
        if sha(folder / name) != digest:
            raise ValueError(name)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    net = SiglipModel.from_pretrained(folder, local_files_only=True).eval().requires_grad_(False)
    terms, formats = definition["terms"], definition["templates"]
    seq = [fmt.format(t).lower() for group in terms for fmt in formats for t in group]
    ids = tok(
        seq, padding="max_length", truncation=True, max_length=64, return_tensors="pt"
    ).input_ids
    vectors = []
    for part in ids.split(32):
        embed = net.text_model(input_ids=part, attention_mask=None).pooler_output
        vectors.append(torch.nn.functional.normalize(embed, dim=1).cpu().numpy())
    return np.concatenate(vectors).reshape(len(terms), len(formats), 5, -1)


def save_features(path, meta, feats):
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path, ids=[r["id"] for r in meta], **feats)


def run(name, out, device, bs):
    out.mkdir(exist_ok=True, parents=True)
    if name == "text":
        txt = make_text(read_json(PROTOCOL / "prompts.json"))
        np.savez_compressed(out / "text.npz", text=unit(txt.mean((0, 1))))
    elif name in ("stress", "search"):
        meta = source("course")
        if name == "stress":
            meta = [r for r in meta if int(r["scored"])]
        ims = list(images("course", meta))
        if name == "search":
            save_features(
                out / "search.npz", meta, extract(ims, device=device, bs=bs, branches=["PEB"])
            )
            np.savez_compressed(
                out / "phrases.npz", txt=make_text(read_json(PROTOCOL / "search_prompts.json"))
            )
        else:
            for tag in STRESS:
                print("扰动", tag, flush=True)
                a = extract([change(im, tag) for im in ims], device=device, bs=bs)
                save_features(out / ("stress_" + tag + ".npz"), meta, a)
    else:
        meta = source(name)
        feats = extract(list(images(name, meta)), name == "course", device, bs)
        save_features(out / (name + ".npz"), meta, feats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "names", nargs="+", choices=["course", "external", "proxy", "text", "stress", "search"]
    )
    p.add_argument("--out", type=Path, default=CACHE)
    p.add_argument("--device", default=DEVICE)
    p.add_argument("--batch", type=int, default=12)
    opt = p.parse_args()
    for name in opt.names:
        run(name, opt.out, opt.device, opt.batch)
