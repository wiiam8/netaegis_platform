"""Plis de généralisation (E5) : leave-one-day-out via les plis P2 de M4 (réel) ou construits ici (synthétique).

Un pli = {"train": DataFrame, "val": DataFrame, "test": DataFrame} au schéma commun (flux déjà normalisés).
Réel : `load_p2("day_Tuesday")` (scaler du pli ajusté sur son train, purge temporelle et classes rares déjà gérées par M4).
Les lignes de rôle `purged` et `excluded` ne sont jamais utilisées. Le contexte des graphes est donc limité aux flux du pli.
"""

import numpy as np
import pandas as pd

from src.data.synthetic import UNSEEN_AT_TRAIN


def fold_ids(source: str, kind: str = "day") -> list[str]:
    if source == "real":
        import pyarrow.dataset as ds

        from src.utils.config import load_config

        path = load_config()["paths"]["processed"] / "p2_folds.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} absent : lancer `python -m src.data.p2` (M4).")
        names = ds.dataset(path, format="parquet").to_table(columns=["pli"]).column("pli").unique().to_pylist()
        return sorted(n for n in names if n.startswith(f"{kind}_"))
    if kind != "day":
        raise ValueError("Seuls les plis par jour existent hors données réelles.")
    return [f"day_{d}" for d in ("Tuesday", "Wednesday", "Thursday", "Friday")]


def load_fold(source: str, pli: str) -> dict[str, pd.DataFrame]:
    if source == "real":
        from src.data.p2 import load_p2

        frame = load_p2(pli)
        return {name: frame[frame["role"].astype(str) == name].reset_index(drop=True) for name in ("train", "val", "test")}
    from src.models.flows import load_flows

    frame = pd.concat([load_flows(s, source) for s in ("train", "val", "test")], ignore_index=True)
    held = pli.removeprefix("day_")
    frame = frame[~frame["label_multi"].isin(UNSEEN_AT_TRAIN)]
    test = frame[frame["day"] == held]
    rest = frame[frame["day"] != held].sort_values(["day", "ts_end"], kind="stable")
    key = rest.groupby(["day", "label_multi"]).cumcount() / rest.groupby(["day", "label_multi"])["ts_end"].transform("size")
    train, val = rest[key < 0.8], rest[key >= 0.8]
    return {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True), "test": test.reset_index(drop=True)}
