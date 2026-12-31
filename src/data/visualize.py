"""Visualisation des données finales (lecture seule). Sorties : reports/figures/*.png"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT, OUT = Path("data/processed"), Path("reports/figures")
OUT.mkdir(parents=True, exist_ok=True)
SPLITS = ("train", "val", "test")
COL = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#2ca02c"}

meta = pd.concat(
    [pd.read_parquet(ROOT / f"{s}.parquet", columns=["day", "ts_end", "label_multi", "label_bin", "split"])
     for s in SPLITS], ignore_index=True)
meta["split"] = meta["split"].astype(str)

# 1. Classes x split (échelle log : les classes rares restent visibles)
ct = pd.crosstab(meta["label_multi"], meta["split"]).reindex(columns=list(SPLITS), fill_value=0)
ax = ct.plot(kind="barh", figsize=(10, 7), color=[COL[s] for s in SPLITS], logx=True)
ax.set_title("Flux par classe et par split (échelle log)")
plt.tight_layout(); plt.savefig(OUT / "1_classes_par_split.png", dpi=130); plt.close()

# 2. Chronologie des attaques par jour (flux par tranche de 5 min, coloré par split)
atk = meta[meta["label_multi"] != "BENIGN"]
days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
fig, axes = plt.subplots(len(days), 1, figsize=(12, 11))
for ax, d in zip(axes, days):
    g = atk[atk["day"].astype(str) == d]
    ax.set_title(d, loc="left", fontsize=10)
    if g.empty:
        ax.text(0.5, 0.5, "aucune attaque", ha="center", transform=ax.transAxes); continue
    t = pd.to_datetime(g["ts_end"], unit="s")
    for s in SPLITS:
        c = t[g["split"] == s].dt.floor("5min").value_counts().sort_index()
        if len(c):
            ax.bar(c.index, c.values, width=5 / 1440, align="edge", color=COL[s], label=s)
    ax.set_yscale("log")
axes[0].legend(ncol=3, loc="upper right")
plt.tight_layout(); plt.savefig(OUT / "2_attaques_dans_le_temps.png", dpi=130); plt.close()

# 3. Les 6 features dont la moyenne diffère le plus entre train et test
feats = json.loads(Path("models/features.json").read_text(encoding="utf-8"))
if isinstance(feats, dict):
    feats = feats.get("features", list(feats))
samp = {}
for s in SPLITS:
    df = pd.read_parquet(ROOT / f"{s}.parquet", columns=feats)
    samp[s] = df.sample(min(100_000, len(df)), random_state=0)
    del df
top = (samp["test"].mean() - samp["train"].mean()).abs().sort_values(ascending=False).index[:6]
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, f in zip(axes.ravel(), top):
    lo, hi = np.percentile(samp["train"][f], [1, 99])
    for s in SPLITS:
        ax.hist(samp[s][f].clip(lo, hi), bins=60, histtype="step", density=True, color=COL[s], label=s)
    ax.set_title(str(f)[:32], fontsize=9)
axes[0, 0].legend()
plt.tight_layout(); plt.savefig(OUT / "3_features_derive.png", dpi=130); plt.close()

print(ct.to_string())
print("\nTaux d'attaque par split :")
print(meta.groupby("split")["label_bin"].mean().round(4).to_string())
print("\nFigures écrites dans", OUT.resolve())