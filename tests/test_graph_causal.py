"""Garde-fous du guide (5.2 / 5.3, checklist anti-fuite) : causalité, hiérarchie des splits, couverture, remappage."""

import numpy as np
import pytest

from src.data.synthetic import generate
from src.graph.build import SPLIT_CODE, build_edge_table, make_snapshot, resolve_step, snapshot_specs


@pytest.fixture(scope="module")
def table():
    frame = generate(benign_per_day=600, seed=1)
    features = [c for c in frame.columns if c.startswith(("Flow", "Total", "Fwd", "Bwd", "Pack", "Init"))][:10] or list(frame.columns[6:16])
    frames = {s: frame[frame["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    classes = ["BENIGN", "DDoS", "PortScan"]
    return build_edge_table(frames, features, classes, "A")


@pytest.mark.parametrize("window", [0.0, 60.0, 300.0])
@pytest.mark.parametrize("target", ["train", "val", "test"])
def test_aucune_arete_vers_le_futur(table, window, target):
    P = resolve_step(window, None)
    for spec in snapshot_specs(table, target, window, None, 2000):
        g = make_snapshot(table, spec, target)
        ts, day = table.ts[g.edge_global.numpy()], table.day[g.edge_global.numpy()]
        pred = g.pred_mask.numpy()
        assert pred.any()
        step_end = (np.floor(ts[pred][0] / P) + 1) * P
        assert (ts < step_end).all(), "un flux du contexte se termine après la fin du pas"
        assert len(set(day)) == 1, "le contexte franchit un jour"
        assert (ts[pred] >= step_end - P).all() and (ts[pred].max() - ts[pred].min() < P)
        if window:
            assert (ts >= step_end - window).all(), "contexte plus ancien que W"
        assert ts.max() - ts[pred].min() < P, "un flux voit plus de P secondes dans le futur"


def test_les_poids_ne_voient_jamais_val_ni_test_a_l_entrainement(table):
    for target, allowed in (("train", {0}), ("val", {0, 1}), ("test", {0, 1, 2})):
        for spec in snapshot_specs(table, target, 300.0, None, 2000)[:80]:
            g = make_snapshot(table, spec, target)
            assert set(np.unique(table.split[g.edge_global.numpy()])) <= allowed
            assert (table.split[g.edge_global.numpy()][g.pred_mask.numpy()] == SPLIT_CODE[target]).all()


@pytest.mark.parametrize("window", [0.0, 60.0, 300.0])
def test_chaque_flux_cible_est_predit_une_seule_fois(table, window):
    seen = []
    for spec in snapshot_specs(table, "test", window, None, 2000):
        g = make_snapshot(table, spec, "test")
        seen.append(g.edge_global.numpy()[g.pred_mask.numpy()])
    seen = np.concatenate(seen)
    assert len(seen) == len(set(seen)) == int((table.split == SPLIT_CODE["test"]).sum())


def test_ip_remappees_et_absentes_des_features(table):
    assert table.src.max() < table.n_nodes and table.dst.max() < table.n_nodes
    assert not any("ip" in f.lower() or "port" in f.lower() or "ts_end" in f.lower() for f in table.features)
    frame = generate(benign_per_day=100, seed=1)
    other = build_edge_table({"train": frame}, table.features, ["BENIGN"], "A", seed=1)
    third = build_edge_table({"train": frame}, table.features, ["BENIGN"], "A", seed=2)
    assert (other.src != third.src).any()  # le remappage dépend de la graine, pas de l'adresse


def test_representation_b_a_plus_de_noeuds(table):
    frame = generate(benign_per_day=300, seed=1)
    a = build_edge_table({"train": frame}, table.features, ["BENIGN"], "A")
    b = build_edge_table({"train": frame}, table.features, ["BENIGN"], "B")
    assert b.n_nodes > a.n_nodes
