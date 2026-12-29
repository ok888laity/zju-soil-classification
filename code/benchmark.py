"""同一批 24 张照片，交替启动两版，每版三轮。统计导入后到输出的墙钟时间。"""

import argparse
import contextlib
import io
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
import zipfile
import numpy as np
from layout import MODELS3
from soil_model import DATA, MODELS, PROTOCOL, load_model, table, predict, read_json, dump
from robust import load3, predict3, similarity
from predict import Encoder
from evaluate import data


def worker(version, device):
    import torch
    from encode import extract, DEVICE, decode

    dev = device or DEVICE
    _, _, _, meta, bank, _, _ = data()
    ix = np.linspace(0, len(meta) - 1, 24, dtype=int)
    with zipfile.ZipFile(DATA / "soil-types.zip") as f:
        blobs = [f.read(meta[i]["path"]) for i in ix]
    subset = {k: v[ix] for k, v in bank.items()}
    if version == "v2":
        m = load_model(MODELS / "all.npz")
        gold = predict(m, subset)
    else:
        m = load3()
        gold = predict3(m, subset)
        ref = load_model(MODELS3 / "reference.npz")

    def sync():
        if dev == "cuda":
            torch.cuda.synchronize()
        if dev == "mps":
            torch.mps.synchronize()

    sync()
    start = time.perf_counter()
    ims = [decode(b) for b in blobs]
    if version == "v2":
        with contextlib.redirect_stdout(io.StringIO()):
            ff = extract(ims, device=dev)
        v = predict(m, ff)
    else:
        enc = Encoder(dev)
        ff = enc(ims)
        v = predict3(m, ff)
        similarity(ref, ff)
    sync()
    elapsed = time.perf_counter() - start
    count = int((v.argmax(1) == gold.argmax(1)).sum())
    print(
        json.dumps(
            dict(
                version=version,
                device=dev,
                n=len(ix),
                seconds=elapsed,
                items_per_second=len(ix) / elapsed,
                matched=count,
                max_score_delta=float(np.max(np.abs(v - gold))),
            )
        ),
        flush=True,
    )


def measure(out, device=None):
    import platform

    out.mkdir(exist_ok=True, parents=True)
    raw = []
    for repeat in range(3):
        order = ["v2", "v3"] if repeat != 1 else ["v3", "v2"]
        for name in order:
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", name]
            if device:
                cmd += ["--device", device]
            start = time.perf_counter()
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stderr[-1600:])
            entire = time.perf_counter() - start
            r = json.loads(result.stdout.splitlines()[-1])
            print(repeat + 1, name, round(r["seconds"], 2), r["matched"], flush=True)
            raw.append(dict(repeat=repeat + 1, **r, process_seconds=entire))
            table(out / "benchmark.csv", raw)
    med = {
        v: statistics.median(r["seconds"] for r in raw if r["version"] == v) for v in ("v2", "v3")
    }
    size = read_json(PROTOCOL / "weights.json")
    two = size["css"]["size"] + size["sd3"]["size"]
    three = two + size["dinocn"]["size"]
    device_name = platform.machine()
    if sys.platform == "darwin":
        device_name = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    summ = dict(
        machine=device_name,
        device=raw[0]["device"],
        sample_size=24,
        median_seconds=med,
        speedup=med["v2"] / med["v3"],
        time_saved=1 - med["v3"] / med["v2"],
        weight_bytes_v2=three,
        weight_bytes_v3=two,
        relative_saving=1 - two / three,
        head_bytes_v2=(MODELS / "all.npz").stat().st_size,
        head_bytes_v3=(MODELS3 / "all.npz").stat().st_size,
        hint_bank_bytes=(MODELS3 / "reference.npz").stat().st_size,
    )
    dump(out / "benchmark.json", summ)
    print(summ)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("work/bench"))
    p.add_argument("--worker", choices=["v2", "v3"])
    p.add_argument("--device")
    a = p.parse_args()
    if a.worker:
        worker(a.worker, a.device)
    else:
        measure(a.out, a.device)
