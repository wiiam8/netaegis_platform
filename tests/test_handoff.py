import zipfile

import numpy as np
import pandas as pd
import pytest

from src.eval.handoff import build_package


def _write(dirpath, name, seed, n=50, ids=None, rate_flip=False):
    rng = np.random.default_rng(seed)
    y = (np.arange(n) % 5 == 0).astype(int)  # 20 % d'attaques, identique pour tous
    if rate_flip:
        y[1] = 1
    df = pd.DataFrame(
        {
            "flow_id": ids if ids is not None else [f"f{i}" for i in range(n)],
            "y_true": y,
            "y_pred": (rng.random(n) > 0.5).astype(int),
            "score": rng.random(n),
            "recon_error": np.nan,
            "seed": seed,
        }
    )
    dirpath.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dirpath / name, index=False)


def test_paquet_complet(tmp_path):
    d = tmp_path / "predictions" / "sage_gat_gcn"
    for seed in (42, 43):
        _write(d, f"gcn_det_v3_seed{seed}.parquet", seed)
        _write(d, f"gat_det_v3_seed{seed}.parquet", seed)
    _write(d, "gcn_v3_seed42.parquet", 42)  # ancienne version non déterministe : ignorée
    _write(d, "gcn_w300_det_v3_seed42.parquet", 42)  # essai fenêtre 5 min (E4) : exclu du paquet
    out = tmp_path / "handoff_test.zip"
    m = build_package(tmp_path / "predictions", "sage_gat_gcn", out,
                      expected_rows=50, expected_attack_rate=0.2)
    assert len(m) == 4 and set(m["tag"]) == {"gcn_det_v3", "gat_det_v3"}
    assert set(m["role"]) == {"gnn_comparatif_gcn", "gnn_comparatif_gat"}
    assert m["flow_ids_sha16"].nunique() == 1
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
    assert "handoff_test/MANIFEST.csv" in names and "handoff_test/LISEZMOI_M2.md" in names
    assert "handoff_test/gcn_det_v3_seed42.parquet" in names
    assert "handoff_test/gcn_v3_seed42.parquet" not in names
    assert "handoff_test/gcn_w300_det_v3_seed42.parquet" not in names


def test_filtre_graines(tmp_path):
    d = tmp_path / "predictions" / "sage_gat_gcn"
    for seed in (42, 43):
        _write(d, f"gcn_det_v3_seed{seed}.parquet", seed)
    m = build_package(tmp_path / "predictions", "sage_gat_gcn", tmp_path / "h.zip", seeds=[42])
    assert m["seed"].tolist() == [42]


def test_flow_id_differents_refuses(tmp_path):
    d = tmp_path / "predictions" / "sage_gat_gcn"
    _write(d, "gcn_det_v3_seed42.parquet", 42)
    _write(d, "gat_det_v3_seed42.parquet", 42, ids=[f"autre{i}" for i in range(50)])
    with pytest.raises(ValueError, match="flow_id"):
        build_package(tmp_path / "predictions", "sage_gat_gcn", tmp_path / "h.zip")


def test_mauvais_nombre_de_lignes_ou_taux_refuse(tmp_path):
    d = tmp_path / "predictions" / "sage_gat_gcn"
    _write(d, "gcn_det_v3_seed42.parquet", 42)
    with pytest.raises(ValueError, match="lignes"):
        build_package(tmp_path / "predictions", "sage_gat_gcn", tmp_path / "h.zip", expected_rows=51)
    with pytest.raises(ValueError, match="taux"):
        build_package(tmp_path / "predictions", "sage_gat_gcn", tmp_path / "h.zip",
                      expected_rows=50, expected_attack_rate=0.5)
