"""Paquet de transmission des prédictions M2 vers M3 (dashboard).

`predictions/` est ignoré par Git : les fichiers doivent donc être transmis à part (zip).
Le paquet contient les fichiers Parquet, un MANIFEST.csv (même esprit que celui de M1) et
un LISEZMOI_M2.md. Avant d'écrire le zip, la fonction contrôle que tous les fichiers ont
les colonnes du format commun, les mêmes flux de test (empreinte des flow_id), le bon
nombre de lignes et le bon taux d'attaques.
"""
from __future__ import annotations

import hashlib
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SEED_RE = re.compile(r"_?seed(\d+)")
REQUIRED = ["flow_id", "y_true", "y_pred", "score", "recon_error", "seed"]
ROLES = {
    "sage": "gnn_comparatif_graphsage",
    "gat": "gnn_comparatif_gat",
    "gcn": "gnn_comparatif_gcn",
}
SPLIT_VERSION = "V3"

README = """# Prédictions M2 : GraphSAGE, GAT, GCN (pour le dashboard de M3)

Contenu : {n_files} fichiers Parquet ({models}), graines {seeds}, plus MANIFEST.csv.

## Format (contrat commun du projet)
Colonnes : `flow_id` (chaîne, celle de M4), `y_true` (0 bénin, 1 attaque), `y_pred`
(décision binaire), `score` (probabilité du modèle entre 0 et 1), `recon_error`
(vide : réservé au MAE de M3, non applicable à ces modèles supervisés), `seed`.
Chaque fichier couvre **le jeu de test V3 complet** : {n_rows} flux, dont {attack_rate:.2%} d'attaques.
Les `flow_id` sont les mêmes dans tous les fichiers (empreinte `flow_ids_sha16` du manifeste),
et les mêmes que dans les fichiers de M1 et M4 : la jointure par `flow_id` est directe.

## À savoir avant d'afficher ces résultats
- `y_pred` utilise un seuil choisi sur la validation, **propre à chaque graine** : ne compare
  pas des modèles avec le rappel ou le FPR bruts. Utilise plutôt `score` (classement).
- Les 5 graines sont 5 entraînements du même modèle : affiche une graine précise ou la
  moyenne des scores, et dis laquelle.
- Les modèles ne sont pas meilleurs que XGBoost ni le Random Forest sur ce jeu (voir
  `reports/m2_section_resultats.md`). Ne pas les présenter comme tels.
- Ne présente pas le dashboard comme du temps réel ni comme une validation en conditions
  réelles : ce sont des prédictions sur un jeu de test de CIC-IDS2017, calculées hors ligne.
- Le graphe utilisé est celui des hôtes (représentation A), avec des fenêtres causales de 60 s.
  Les « hôtes suspects » restent un indicateur (part de flux prédits malveillants), pas une
  vérité terrain.

## Choix à faire côté dashboard
Modèle affiché par défaut : à décider avec l'équipe (GCN est le plus régulier des trois
GNN sur le PR-AUC, XGBoost reste le meilleur modèle global).

Questions : M2.
"""


def _tag(path: Path) -> str:
    return SEED_RE.sub("", path.stem).strip("_-")


def _file_sha16(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _flow_fingerprint(flow_ids: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update("\n".join(sorted(map(str, flow_ids))).encode("utf-8"))
    return h.hexdigest()[:16]


def build_package(
    pred_dir,
    model_dir: str,
    out_zip,
    seeds: list[int] | None = None,
    tag_contains: str = "det_v3",
    exclude: tuple = ("w300", "w15"),
    expected_rows: int | None = None,
    expected_attack_rate: float | None = None,
    reader=pd.read_parquet,
) -> pd.DataFrame:
    """Contrôle les fichiers de `pred_dir/model_dir`, écrit le zip, renvoie le manifeste."""
    files = [
        f for f in sorted((Path(pred_dir) / model_dir).glob("*.parquet"))
        if tag_contains in _tag(f) and not any(x in _tag(f) for x in exclude)
    ]
    items, ref_fp = [], None
    for f in files:
        df = reader(f)
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            raise ValueError(f"{f.name} : colonnes manquantes {missing}")
        vals = df["seed"].dropna().unique()
        m = SEED_RE.search(f.stem)
        seed = int(vals[0]) if len(vals) == 1 else (int(m.group(1)) if m else -1)
        if seeds is not None and seed not in seeds:
            continue
        if df["flow_id"].duplicated().any():
            raise ValueError(f"{f.name} : flow_id en double")
        if set(pd.unique(df["y_true"])) - {0, 1} or set(pd.unique(df["y_pred"])) - {0, 1}:
            raise ValueError(f"{f.name} : y_true ou y_pred non binaire")
        if expected_rows is not None and len(df) != expected_rows:
            raise ValueError(f"{f.name} : {len(df)} lignes au lieu de {expected_rows}")
        rate = float(df["y_true"].mean())
        if expected_attack_rate is not None and abs(rate - expected_attack_rate) > 1e-12:
            raise ValueError(f"{f.name} : taux d'attaques {rate!r} au lieu de {expected_attack_rate!r}")
        fp = _flow_fingerprint(df["flow_id"].to_numpy())
        if ref_fp is None:
            ref_fp = fp
        elif fp != ref_fp:
            raise ValueError(f"{f.name} : les flow_id diffèrent de ceux des autres fichiers")
        tag = _tag(f)
        items.append(
            {
                "tag": tag,
                "seed": seed,
                "file": f.name,
                "n_rows": len(df),
                "attack_rate": rate,
                "flow_ids_sha16": fp,
                "split_version": SPLIT_VERSION,
                "role": ROLES.get(tag.split("_")[0], "a_qualifier"),
                "sha256_16": _file_sha16(f),
                "_path": f,
            }
        )
    if not items:
        raise FileNotFoundError(f"Aucun fichier retenu dans {Path(pred_dir) / model_dir}")

    manifest = pd.DataFrame(items).sort_values(["tag", "seed"]).reset_index(drop=True)
    paths = manifest["_path"].tolist()
    manifest = manifest.drop(columns="_path")

    out_zip = Path(out_zip)
    root = out_zip.stem
    readme = README.format(
        n_files=len(manifest),
        models=", ".join(sorted(manifest["tag"].unique())),
        seeds=", ".join(map(str, sorted(manifest["seed"].unique()))),
        n_rows=int(manifest["n_rows"].iloc[0]),
        attack_rate=float(manifest["attack_rate"].iloc[0]),
    )
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, arcname=f"{root}/{p.name}")
        z.writestr(f"{root}/MANIFEST.csv", manifest.to_csv(index=False))
        z.writestr(f"{root}/LISEZMOI_M2.md", readme)
    return manifest
