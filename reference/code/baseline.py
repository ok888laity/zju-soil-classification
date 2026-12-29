"""仅在外部照片上调用第一版全量三层 CNN，对照 V2 的跨库表现。"""

import argparse
from pathlib import Path

import numpy as np
import torch
from encode import images, source
from PIL import Image
from soil_model import MODELS, NAMES, ROOT, ZH, table
from torch import nn


class SoilCNN(nn.Module):
    def __init__(self):
        super().__init__()

        def block(m, n, k):
            return nn.Sequential(
                nn.Conv2d(m, n, k, padding=k // 2, bias=False),
                nn.BatchNorm2d(n),
                nn.ReLU(),
            )

        self.conv1 = block(3, 16, 5)
        self.conv2 = block(16, 32, 3)
        self.conv3 = block(32, 64, 3)
        self.pool = nn.MaxPool2d(2)
        self.drop = nn.Dropout(0.15)
        self.fc = nn.Linear(64, 5)

    def forward(self, x):
        a1 = self.conv1(x)
        a2 = self.conv2(self.pool(a1))
        a3 = self.conv3(self.pool(a2))
        return self.fc(self.drop(a3.mean((2, 3))))


@torch.no_grad()
def run(name, output, model_path=None):
    net = SoilCNN().to(memory_format=torch.channels_last)
    if model_path is None:
        model_path = ROOT / "work" / "v1" / "models" / "all.pt"
        if not model_path.is_file():
            model_path = MODELS / "v1_all.pt"
    if not model_path.is_file():
        raise FileNotFoundError(
            "请先执行 python reference/code/v1/train.py，或通过 --model 传入该脚本生成的全量分类器"
        )
    saved = torch.load(model_path, map_location="cpu", weights_only=True)
    assert saved["size"] == 96 and saved["classes"] == NAMES
    net.load_state_dict(saved["weights"])
    net.eval()
    meta = source(name)
    px = np.stack(
        [
            np.asarray(im.resize((96, 96), Image.Resampling.BILINEAR))
            for im in images(name, meta)
        ]
    )
    x = (torch.from_numpy(px).float().permute(0, 3, 1, 2) / 255.0 - 0.5) / 0.25
    p = torch.cat([net(v) for v in x.split(32)]).argmax(1).numpy()
    table(
        output / f"v1_{name}.csv",
        [dict(id=r["id"], v1_predicted=ZH[j]) for r, j in zip(meta, p)],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "work" / "v1")
    parser.add_argument("--model", type=Path, help="三层 CNN 训练输出的 models/all.pt")
    opt = parser.parse_args()
    for key in ("external", "proxy"):
        run(key, opt.out, opt.model)
