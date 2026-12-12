"""Make the model's numerical packages available before restoring PyTorch objects."""

import os
from pathlib import Path
import sys


def activate(project):
    os.environ.setdefault("TGID_MSR_DETERMINISTIC_SCATTER", "1")
    numerical = project / "tgid/networks"
    dependency = os.environ.get("TGID_CATBOOST_PATH")
    if dependency:
        sys.path.insert(0, str(Path(dependency).resolve()))
    return numerical
