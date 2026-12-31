"""Le dashboard lit le rangement de l'équipe : predictions/<dossier>/<tag>_seed<N>.parquet."""
import numpy as np

from app import data_access as da
from src.utils.predictions import make_predictions


def _write(dirpath, tag, seed):
    dirpath.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    score = rng.random(20)
    frame = make_predictions([f"f{i}" for i in range(20)], (score > 0.5).astype(int), score, threshold=0.5, seed=seed)
    frame.to_parquet(dirpath / f"{tag}_seed{seed}.parquet", index=False)


def test_discover_and_concat_seeds(tmp_path):
    root = tmp_path / "predictions"
    for seed in (42, 43):
        _write(root / "sage_gat_gcn", "gcn_det_v3", seed)
        _write(root / "e_graphsage", "mlp_feat_det_v3", seed)
    (root / "e_graphsage" / "MANIFEST.csv").write_text("tag\n", encoding="utf-8")
    found = da.discover_team_predictions(root)
    assert sorted(found) == ["e_graphsage/mlp_feat_det_v3", "sage_gat_gcn/gcn_det_v3"]
    frame = da.load_model_predictions(found["sage_gat_gcn/gcn_det_v3"])
    assert len(frame) == 40 and sorted(frame["seed"].unique()) == [42, 43]


def test_real_source_lists_team_models(tmp_path):
    root = tmp_path / "predictions"
    _write(root / "sage_gat_gcn", "sage_det_v3", 42)
    cfg = {"paths": {"predictions": tmp_path / "old", "fake_predictions": tmp_path / "x" / "fp", "team_predictions": root}}
    assert "sage_gat_gcn/sage_det_v3" in da.discover("Réel (test)", cfg).predictions
