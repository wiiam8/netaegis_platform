"""Chargement de configs/experiments.yaml (chemins résolus)."""

from pathlib import Path
from typing import Any

import yaml

from src.utils.m3_config import PROJECT_ROOT


def load_exp_config(path: str | Path | None = None, **overrides: Any) -> dict[str, Any]:
    """Charge la config ; `overrides` accepte des clés « graph.window_s=60 » via dict plat."""
    config_path = Path(path) if path else PROJECT_ROOT / "configs" / "experiments.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    for dotted, value in overrides.items():
        node = config
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node[key]
        node[leaf] = value
    config["paths"] = {k: (PROJECT_ROOT / v).resolve() for k, v in config["paths"].items()}
    return config


def predictions_dir(config: dict) -> Path:
    if config["data_source"] == "real":
        return config["paths"]["predictions"]
    return config["paths"]["fake_predictions"].parent / f"{config['data_source']}_predictions"
