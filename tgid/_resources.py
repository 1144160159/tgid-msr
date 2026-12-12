"""Load dataset metadata and the shared statistical reference configuration."""

from functools import lru_cache
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"


@lru_cache(maxsize=5)
def active_dataset(name):
    item = json.loads((ROOT / "data/datasets.json").read_text())[name]
    data = ROOT / "data"
    return dict(
        rows=item["active_rows"],
        classes=item["classes"],
        class_count=len(item["classes"]),
        inputs_sha256=item.get("split_sha256"),
        pt=str(data / item["files"]["pt"]),
        csv=str(data / item["files"]["csv"]),
        inputs=str(data / item["files"]["split"]),
    )


@lru_cache(maxsize=1)
def verify_sources():
    return None


@lru_cache(maxsize=1)
def reference_settings():
    config = json.loads((CONFIG / "statistical_reference.json").read_text())
    weight = ROOT / config["file"]
    return config["parameters"], weight, None
