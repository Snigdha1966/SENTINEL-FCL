"""Run-logging utilities that mirror the Update Logging Convention (Section 5).

Produces timestamped, module-tagged run directories so results/checkpoints can be
read module-by-module and chronologically. Never logs secrets.
"""
from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Exact module tags from Section 5.1 — do not deviate.
MODULE_TAGS = {
    "M0_infra",
    "M1_drift_sentinel",
    "M2_online_learner",
    "M3_prototype_memory",
    "M4_aggregation",
    "M5_explainability",
    "M6_anomaly_head",
    "eval",
}


def run_timestamp() -> str:
    """Folder/file timestamp: YYYYMMDD-HHMMSS (local time)."""
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def iso_timestamp() -> str:
    """Log-entry timestamp: ISO 8601 with timezone."""
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def git_short_hash() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"])
            .decode()
            .strip()
        )
    except Exception:
        return "no-git"


def get_logger(name: str = "sentinel") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


@dataclass
class RunPaths:
    """Resolves the per-module, per-timestamp checkpoint/result folders (Section 5.5)."""

    module: str
    run_id: str = field(default_factory=run_timestamp)
    root: Path = field(default_factory=lambda: Path("."))

    def __post_init__(self) -> None:
        if self.module not in MODULE_TAGS:
            raise ValueError(f"Unknown module tag '{self.module}'. Use one of {sorted(MODULE_TAGS)}")

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints" / self.module / self.run_id

    @property
    def results(self) -> Path:
        return self.root / "results" / self.module / self.run_id

    @property
    def logs(self) -> Path:
        return self.root / "logs" / self.module

    def make(self) -> "RunPaths":
        for p in (self.checkpoints, self.results, self.logs):
            p.mkdir(parents=True, exist_ok=True)
        return self

    def write_metrics(self, metrics: dict[str, Any]) -> Path:
        self.results.mkdir(parents=True, exist_ok=True)
        out = self.results / "metrics.json"
        out.write_text(json.dumps(metrics, indent=2))
        return out
