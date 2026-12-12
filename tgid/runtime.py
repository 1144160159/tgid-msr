"""Load registered model weights and configure deterministic evaluation."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from tgid._backend import activate
from tgid._resources import CONFIG

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "2"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ASSETS = activate(ROOT)


def set_evaluation_seed(seed=42):
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def read(path):
    return Path(path).read_text(encoding="utf-8")


def registry():
    return json.loads(read(CONFIG / "release.json"))


def checked_checkpoint(item):
    path = ROOT / item["checkpoint"]
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def save_result(name, result):
    folder = ROOT / "reports"
    if "checkpoint" in result and "draws" in result:
        folder = folder / "receipts"
        folder.mkdir(exist_ok=True)
    path = folder / f"{name}.json"
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(path)
