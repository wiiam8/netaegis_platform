"""Chargement de configs/m3.yaml et résolution des chemins."""

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_m3_config(path: str | Path | None = None) -> dict[str, Any]:
    """Charge configs/m3.yaml ; les chemins de `paths` deviennent absolus."""
    config_path = Path(path) if path else PROJECT_ROOT / "configs" / "m3.yaml"
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict) or not isinstance(config.get("paths"), dict):
        raise ValueError(f"Configuration M3 invalide : {config_path}")
    config["paths"] = {
        name: (Path(value) if Path(value).is_absolute() else PROJECT_ROOT / value).resolve()
        for name, value in config["paths"].items()
    }
    zeek = config.get("zeek", {})
    if isinstance(zeek.get("pcap"), str):
        pcap = Path(zeek["pcap"])
        zeek["pcap"] = (pcap if pcap.is_absolute() else PROJECT_ROOT / pcap).resolve()
    return config
