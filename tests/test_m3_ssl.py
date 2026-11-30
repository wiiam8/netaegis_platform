import numpy as np
import pandas as pd
import pytest
import torch

from src.models.ssl_mae import MaskedFlowAutoencoder, make_chunks, random_mask, score_chunks
from src.models.ssl_metrics import choose_threshold, detection_metrics, fpr_at_tpr, tpr_at_fpr
from src.utils.predictions import make_predictions, read_predictions, write_predictions


def test_make_chunks_ne_franchit_pas_les_jours_et_couvre_tout():
    n = 23
    day = np.array(["a"] * 10 + ["b"] * 13)
    emb = np.arange(n * 3, dtype=np.float32).reshape(n, 3)
    chunks = make_chunks(emb, day, chunk_len=4)
    rows = chunks.rows[chunks.valid].numpy()
    assert sorted(rows.tolist()) == list(range(n))  # chaque flux exactement une fois
    for chunk_rows, valid in zip(chunks.rows, chunks.valid):
        days = set(day[chunk_rows[valid].numpy()])
        assert len(days) == 1
    assert torch.equal(chunks.x[chunks.valid], torch.from_numpy(emb)[chunks.rows[chunks.valid]])


def test_random_mask_au_moins_un_masque_et_pas_de_padding():
    valid = torch.zeros(5, 8, dtype=torch.bool)
    valid[:, :3] = True
    mask = random_mask(valid, 0.0)
    assert mask.sum(1).min() >= 1 and not (mask & ~valid).any()


def test_score_chunks_masque_chaque_flux_une_fois_et_est_causal():
    torch.manual_seed(0)
    model = MaskedFlowAutoencoder(emb_dim=4, chunk_len=8, d_model=16, n_heads=2, n_layers=1, causal=True)
    emb = np.random.default_rng(0).normal(size=(19, 4)).astype(np.float32)
    day = np.array(["d"] * 19)
    scores = score_chunks(model, make_chunks(emb, day, 8), stride=4)
    assert scores.shape == (19,) and np.isfinite(scores).all()
    # causalité : modifier un flux FUTUR de la séquence ne change pas le score des flux antérieurs
    emb2 = emb.copy()
    emb2[6] += 10.0
    scores2 = score_chunks(model, make_chunks(emb2, day, 8), stride=4)
    assert np.allclose(scores[:6], scores2[:6], atol=1e-5)
    assert not np.allclose(scores[6], scores2[6])


def test_metriques_et_seuil():
    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(900), np.ones(100)].astype(int)
    s = np.r_[rng.normal(0, 1, 900), rng.normal(3, 1, 100)]
    thr = choose_threshold(y, s, "benign_quantile", 0.99)
    m = detection_metrics(y, s, thr)
    assert m["roc_auc"] > 0.95 and m["fpr"] < 0.03
    assert 0 <= fpr_at_tpr(y, s, 0.95) <= 1 and 0 <= tpr_at_fpr(y, s, 0.01) <= 1
    assert np.isnan(detection_metrics(np.zeros(10, int), np.arange(10.0), 5)["pr_auc"])


def test_predictions_roundtrip_et_validation(tmp_path):
    frame = make_predictions(["a", "b", "c"], [0, 1, -1], [0.1, 0.9, 0.4], threshold=0.5, seed=3)
    path = write_predictions(frame, tmp_path / "p.parquet")
    back = read_predictions(path)
    assert back["y_pred"].tolist() == [0, 1, 0] and back["recon_error"].isna().all()
    with pytest.raises(ValueError):
        make_predictions(["a", "a"], [0, 1], [0.1, 0.2], threshold=0.5, seed=1).pipe(
            lambda f: pd.concat([f, f]).pipe(write_predictions, tmp_path / "x.parquet")
        )
