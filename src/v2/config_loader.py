"""Centralized configuration, paths, hashing, and git commit helpers for CSE NewsPredict v2."""

from __future__ import annotations
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Dict
import yaml

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_STOCK_DIR = WORKSPACE_DIR / "stock-data"
RAW_EVENTS_DIR = WORKSPACE_DIR / "events-data"
DATA_V2_DIR = WORKSPACE_DIR / "data" / "v2"
INTERIM_V2_DIR = WORKSPACE_DIR / "data" / "interim" / "v2"
RESULTS_DIR = WORKSPACE_DIR / "results"
REPORTS_DIR = WORKSPACE_DIR / "reports"
GATES_DIR = REPORTS_DIR / "gates"
FIGURES_DIR = REPORTS_DIR / "figures_v2"
MODELS_V2_DIR = WORKSPACE_DIR / "models" / "v2"
CONFIG_DIR = WORKSPACE_DIR / "config"

for d in [DATA_V2_DIR, INTERIM_V2_DIR, RESULTS_DIR, REPORTS_DIR, GATES_DIR, FIGURES_DIR, MODELS_V2_DIR, CONFIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEED = 42


def load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def compute_config_hash(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def get_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=WORKSPACE_DIR,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "uncommitted"
