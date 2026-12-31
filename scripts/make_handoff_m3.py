"""Crée le zip de prédictions M2 à transmettre à M3.

  $env:PYTHONPATH = "."
  .\\.venv\\Scripts\\python.exe .\\scripts\\make_handoff_m3.py                 # paquet complet
  .\\.venv\\Scripts\\python.exe .\\scripts\\make_handoff_m3.py --seeds 42      # paquet léger (1 graine)

Le zip est écrit à la racine du projet (handoff_m2_det.zip). NE PAS le commiter.
Les contrôles échouent bruyamment (nombre de lignes, taux d'attaques, flow_id communs).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.eval.handoff import build_package


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--pred-dir", default="predictions")
    ap.add_argument("--model-dir", default="sage_gat_gcn")
    ap.add_argument("--out", default="handoff_m2_det.zip")
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="par défaut : toutes")
    ap.add_argument("--expected-rows", type=int, default=631557)
    ap.add_argument(
        "--expected-attack-rate", type=float, default=0.0826528721873085,
        help="valeur du manifeste de M1 (même jeu de test)",
    )
    args = ap.parse_args()

    manifest = build_package(
        args.pred_dir, args.model_dir, args.out, seeds=args.seeds,
        expected_rows=args.expected_rows, expected_attack_rate=args.expected_attack_rate,
    )
    print(manifest[["tag", "seed", "file", "n_rows", "attack_rate", "role"]].to_string(index=False))
    size = Path(args.out).stat().st_size / 1e6
    print(f"\nContrôles réussis. {len(manifest)} fichiers -> {args.out} ({size:.0f} Mo)")


if __name__ == "__main__":
    main()
