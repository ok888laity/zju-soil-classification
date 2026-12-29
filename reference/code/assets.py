"""按需获取原图或冻结权重。只写 data/，下载后校验 SHA-256。"""

import argparse
import subprocess
from pathlib import Path

from soil_model import DATA, PROTOCOL, read_json, rows, sha

COURSE_SHA = "c57ed2e898449cbd5bf13659f9a84abb4ea6e972ba236686c84673698c0c1139"
EXTERNAL_SHA = "a4ae6ce5f918128104d79ccfbf12ec93e670fa6aa4617eb788df3e4dda08d97e"
KAGGLE = "https://api.kaggle.com/v1/datasets/download/"
WEIGHTS = DATA / "weights"
CARDS = read_json(PROTOCOL / "weights.json")


def obtain(url, path, digest, size=None):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if sha(path) == digest:
            return path
        raise ValueError(f"已有文件校验不符，请核对文件版本 {path}")
    part = path.with_suffix(path.suffix + ".part")
    cmd = [
        "curl",
        "--http1.1",
        "--fail",
        "--location",
        "--silent",
        "--show-error",
        "--retry",
        "4",
        "--connect-timeout",
        "30",
        "--max-time",
        "900",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
    ]
    print(f"正在获取 {path.name}", flush=True)
    if size and size > 80000000:
        # 以小段下载，便于断线后从上次进度继续。
        piece = part.with_suffix(".piece")
        start = part.stat().st_size if part.exists() else 0
        while start < size:
            end = min(size - 1, start + 19999999)
            subprocess.run(cmd + ["--range", f"{start}-{end}", url, "-o", str(piece)], check=True)
            if piece.stat().st_size == size:
                piece.replace(part)
                break
            if piece.stat().st_size != end - start + 1:
                raise IOError(f"返回长度异常 {url}")
            with part.open("ab") as out:
                out.write(piece.read_bytes())
            piece.unlink()
            start = end + 1
    else:
        subprocess.run(cmd + [url, "-o", str(part)], check=True)
    if sha(part) != digest:
        raise ValueError(f"校验失败，停止使用文件 {part}，请核对当前来源是否仍提供所列版本")
    part.replace(path)
    return path


def fetch_weight(k):
    cfg = CARDS[k]
    base = f"https://huggingface.co/{cfg['id']}/resolve/{cfg['revision']}/"
    target = WEIGHTS / (k + ".safetensors")
    if k == "sgtog":
        target = WEIGHTS / "text" / "model.safetensors"
        for name, h in read_json(PROTOCOL / "tokenizer.json").items():
            obtain(base + name, target.parent / name, h)
    return obtain(base + "model.safetensors", target, cfg["sha256"], cfg["size"])


def fetch(group):
    if group == "course":
        obtain(
            KAGGLE + "prasanshasatpathy/soil-types?datasetVersionNumber=1",
            DATA / "soil-types.zip",
            COURSE_SHA,
        )
    elif group == "external":
        obtain(
            KAGGLE + "ai4a-lab/comprehensive-soil-classification-datasets?datasetVersionNumber=1",
            DATA / "comp.zip",
            EXTERNAL_SHA,
            514189522,
        )
    elif group == "extra":
        for key, cfg in read_json(PROTOCOL / "extra/assets.json").items():
            url = KAGGLE + cfg["dataset"] + "?datasetVersionNumber=" + str(cfg["version"])
            obtain(url, DATA / "extra" / (key + ".zip"), cfg["sha256"], cfg["size"])
    elif group == "proxy":
        for r in rows(PROTOCOL / "audit/proxy_candidates.csv"):
            obtain(r["image_url"], DATA / "proxy" / (r["id"] + ".raw"), r["sha256"])
    else:
        for key in {
            "images": ["css", "sd3", "dinocn"],
            "split": ["d2"],
            "text": ["sgtog"],
            "search": ["PEB"],
        }[group]:
            fetch_weight(key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "groups",
        nargs="+",
        choices=["course", "external", "extra", "proxy", "images", "split", "text", "search"],
    )
    for group in parser.parse_args().groups:
        fetch(group)
