"""Settings: configs/default.yaml, with values chosen on validation laid over the top."""

from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = ROOT / "configs" / "default.yaml"
TUNED = ROOT / "configs" / "tuned.yaml"
ARTIFACTS = ROOT / "artifacts"
DEMO = ROOT / "demo"          # the compact model, kept in the repository
REPORTS = ROOT / "reports" / "benchmark"


def merge(base: dict, extra: dict) -> dict:
    out = deepcopy(base)
    for key, value in extra.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def load(tuned: bool = True) -> dict:
    cfg = yaml.safe_load(DEFAULT.read_text())
    if tuned and TUNED.exists():
        cfg = merge(cfg, yaml.safe_load(TUNED.read_text())["params"])
    return cfg
