"""取得新图库，按预先规定的目录逐图记录。这里只处理图像和标签，不作预测。"""

import argparse
import hashlib
import io
import zipfile
from pathlib import Path
from layout import DATA3, AUDIT
from soil_model import rows, read_json, sha, table

MAPPING = {
    "ls": {"Tanah Gambut": "Peat Soil", "Tanah Laterit": "Laterite Soil"},
    "jh": {"Black Soil": "Black Soil"},
    "sim": {"Black Soil": "Black Soil", "Laterite Soil": "Laterite Soil"},
}


def download(folder=DATA3):
    from assets import obtain

    for key, val in read_json(AUDIT / "assets.json").items():
        file = folder / (key + ".zip")
        obtain(val["download"], file, val["sha256"])


def generate(paths=DATA3):
    from PIL import Image, ImageOps

    sources = read_json(AUDIT / "assets.json")
    for key, labels in MAPPING.items():
        p = paths / (key + ".zip")
        if sha(p) != sources[key]["sha256"]:
            raise ValueError(p)
        with zipfile.ZipFile(p) as f:
            n = 0
            for file in sorted(f.namelist()):
                tag = Path(file).parent.name
                if tag not in labels or Path(file).suffix.lower() not in [
                    ".jpg",
                    ".jpeg",
                    ".webp",
                    ".png",
                    ".bmp",
                    ".tif",
                    ".tiff",
                ]:
                    continue
                n += 1
                raw = f.read(file)
                r = dict(
                    id=f"N{key.upper()}{n:04d}",
                    dataset=key,
                    path=file,
                    category=labels[tag],
                    sha256=hashlib.sha256(raw).hexdigest(),
                )
                try:
                    with Image.open(io.BytesIO(raw)) as im:
                        image = ImageOps.exif_transpose(im).convert("RGB")
                except OSError as exc:
                    print("无法解码", r["id"], file, str(exc), flush=True)
                    yield dict(**r, readable=0), None
                    continue
                yield dict(**r, readable=1), image


def kept():
    return [r for r in rows(AUDIT / "groups.csv") if r["status"] == "kept"]


def photos(meta, folder=DATA3):
    from PIL import Image, ImageOps
    from contextlib import ExitStack

    sources = read_json(AUDIT / "assets.json")
    zips = {}
    with ExitStack() as stack:
        for r in meta:
            k = r["dataset"]
            if k not in zips:
                p = folder / (k + ".zip")
                if sha(p) != sources[k]["sha256"]:
                    raise ValueError(p)
                zips[k] = stack.enter_context(zipfile.ZipFile(p))
            raw = zips[k].read(r["path"])
            if hashlib.sha256(raw).hexdigest() != r["sha256"]:
                raise ValueError(r["id"])
            with Image.open(io.BytesIO(raw)) as im:
                yield ImageOps.exif_transpose(im).convert("RGB")


def extract_new(out, device=None):
    from encode import DEVICE, extract, save_features

    meta = kept()
    f = extract(list(photos(meta)), device=device or DEVICE)
    save_features(out / "unseen.npz", meta, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["download", "list", "encode"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device")
    args = parser.parse_args()
    if args.action == "download":
        download()
    elif args.action == "list":
        path = args.out or Path("work/audit")
        table(path / "inventory.csv", [r for r, im in generate()])
    else:
        extract_new(args.out or Path("work/cache"), args.device)
