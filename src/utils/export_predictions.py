"""M1 -> M2 : range, vérifie et emballe les prédictions E-GraphSAGE dans predictions/e_graphsage/.

    python -m src.utils.export_predictions                 # copie tout ce qui est dans data/predictions/
    python -m src.utils.export_predictions --tags mlp_feat_v3 mlp_only_long_v3 e6_B1_v3 --zip

Pour chaque fichier {tag}_seed{N}.parquet : contrôle du format commun (colonnes, flow_id uniques, y_true binaire,
score fini dans [0,1], graine = nom du fichier), copie (sans jamais écraser un fichier différent sans --force),
puis écrit MANIFEST.csv. predictions/ est ignoré par Git : la livraison se fait par le zip (--zip).

Les colonnes `split_version` et `role` du manifeste sont DÉDUITES du nom du tag (convention du projet :
suffixe _v3 = split V3, sinon V2) : à faire confirmer par M1 avant que M2 s'en serve.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from src.data.schema import PREDICTION_COLUMNS
except ImportError:  # repli hors dépôt
    PREDICTION_COLUMNS = ["flow_id", "y_true", "y_pred", "score", "recon_error", "seed"]

FILE_RE = re.compile(r"^(?P<tag>.+)_seed(?P<seed>\d+)\.parquet$")

ROLES = {  # déduit des commandes d'entraînement de M1 : à confirmer
    "mlp_feat_v3": "principal : graphe A (hôtes, remap 0) + features du flux",
    "mlp_only_long_v3": "référence SANS graphe (MLP sur les features du flux)",
    "e6_B1_v3": "ablation E6 : graphe B (IP+port, remap 0)",
    "e6_A2_v3": "contrôle remappage : graphe A sans remappage",
    "e6_A1_r1_v3": "contrôle remappage : graphe A, remappage seed 1",
    "e6_repro_v3": "contrôle de reproductibilité (graine 43)",
}


def role_of(tag: str) -> str:
    if tag in ROLES:
        return ROLES[tag]
    return "V2 (ancien split)" if not tag.endswith("_v3") else "à qualifier"


def validate(path: Path, seed: int) -> tuple[dict, str | None]:
    """Retourne (statistiques, message d'erreur ou None)."""
    df = pd.read_parquet(path)
    if list(df.columns) != PREDICTION_COLUMNS:
        return {}, f"colonnes {list(df.columns)} != {PREDICTION_COLUMNS}"
    if not df["flow_id"].is_unique:
        return {}, "flow_id non uniques"
    if not set(df["y_true"].unique()) <= {0, 1}:
        return {}, "y_true non binaire"
    s = df["score"].to_numpy(dtype=np.float64)
    if not np.isfinite(s).all() or s.min() < 0 or s.max() > 1:
        return {}, "score non fini ou hors [0,1]"
    if set(df["seed"].unique()) != {seed}:
        return {}, f"colonne seed {sorted(df['seed'].unique())} != {seed} (nom du fichier)"
    fp = int(pd.util.hash_pandas_object(df["flow_id"].astype(str), index=False).sum())
    return {"n_rows": len(df), "attack_rate": float(df["y_true"].mean()), "flow_fingerprint": fp}, None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/predictions")
    ap.add_argument("--dst", default="predictions/e_graphsage")
    ap.add_argument("--tags", nargs="+", help="tags à exporter (défaut : tous)")
    ap.add_argument("--force", action="store_true", help="écrase un fichier de destination différent")
    ap.add_argument("--zip", action="store_true", help="crée aussi <dst>.zip")
    args = ap.parse_args(argv)

    src, dst = Path(args.src), Path(args.dst)
    found = []
    for p in sorted(src.glob("*_seed*.parquet")):
        m = FILE_RE.match(p.name)
        if m and (args.tags is None or m["tag"] in args.tags):
            found.append((m["tag"], int(m["seed"]), p))
    if not found:
        print(f"aucun fichier {{tag}}_seed{{N}}.parquet dans {src} (tags demandés : {args.tags})")
        return 1
    missing = set(args.tags or []) - {t for t, _, _ in found}
    if missing:
        print("tags introuvables :", sorted(missing))
        return 1

    dst.mkdir(parents=True, exist_ok=True)
    rows, errors = [], []
    for tag, seed, path in found:
        stats, err = validate(path, seed)
        if err:
            errors.append(f"{path.name} : {err}")
            continue
        target = dst / path.name
        if target.exists() and sha256(target) != sha256(path) and not args.force:
            errors.append(f"{target} existe et diffère (utiliser --force)")
            continue
        if not target.exists() or args.force:
            shutil.copy2(path, target)
        rows.append({"tag": tag, "seed": seed, "file": path.name, **stats,
                     "split_version": "V3" if tag.endswith("_v3") else "V2 (déduit)",
                     "role": role_of(tag), "sha256_16": sha256(target)})
    manifest = pd.DataFrame(rows)
    if len(manifest):
        manifest.to_csv(dst / "MANIFEST.csv", index=False)
        print(manifest.drop(columns=["flow_fingerprint", "file"]).to_string(index=False))
        for ver, g in manifest.groupby("split_version"):
            if g["flow_fingerprint"].nunique() > 1:
                print(f"ATTENTION : les fichiers {ver} ne portent pas sur le même ensemble de flux de test")
    for e in errors:
        print("ERREUR :", e)
    if args.zip and len(manifest):
        zpath = dst.with_suffix(".zip")
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(dst.glob("*")):
                z.write(f, f"{dst.name}/{f.name}")
        print(f"zip : {zpath} ({zpath.stat().st_size / 1e6:.0f} Mo)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
