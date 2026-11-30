"""Fausses prédictions au format commun, pour développer le dashboard avant les vrais résultats.

    python -m src.models.fake_predictions     # -> data/interim/fake_predictions/<modèle>_test.parquet
"""

import zlib

import numpy as np
import pandas as pd

from src.models.flows import load_flows
from src.utils.m3_config import load_m3_config
from src.utils.predictions import make_predictions, write_predictions

_MODELS = {"rf": 0.9, "e_graphsage": 1.2, "ssl_mae_fake": 0.6}  # séparation des scores benign/attaque


def generate(seeds=(42, 43, 44)) -> list:
    config = load_m3_config()
    out_dir = config["paths"]["fake_predictions"]
    test = load_flows("test", "fake")
    y = test["label_bin"].to_numpy()
    paths = []
    for name, sep in _MODELS.items():
        parts = []
        for seed in seeds:
            rng = np.random.default_rng(seed + zlib.crc32(name.encode()) % 1000)
            raw = rng.normal(0, 1, len(y)) + sep * 2 * y
            score = 1 / (1 + np.exp(-raw))
            recon = (np.abs(rng.normal(0.5, 0.2, len(y))) + 0.8 * y) if name.startswith("ssl") else None
            parts.append(make_predictions(test["flow_id"], y, score, recon_error=recon, threshold=0.5, seed=seed))
        paths.append(write_predictions(pd.concat(parts, ignore_index=True), out_dir / f"{name}_test.parquet"))
    return paths


if __name__ == "__main__":
    for p in generate():
        print(p)
