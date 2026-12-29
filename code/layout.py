"""V3 独立工作目录。V2 只读保留，复用其特征格式和审计代码。"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference"
SRC = REF / "code"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(ROOT / "code"))
PROTOCOL3 = ROOT / "protocol"
DATA3 = ROOT / "data"
CACHE3 = ROOT / "cache"
MODELS3 = ROOT / "models"
RESULTS3 = ROOT / "results"
AUDIT = PROTOCOL3 / "audit"
FIGURES = ROOT / "figures"
