import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from src.graph.adapter_m2 import collect
from src.graph.build import SPLIT_IDS, assert_causal as m1_assert_causal
from src.models.sage_gat_gcn import assert_causal as m2_assert_causal, run_one

STEP, WINDOW = 30.0, 60.0


def _fake_graph(n_train=360, n_val=90, n_test=150, n_nodes=25, f=5, seed=0) -> Data:
    """Graphe global au format de build_graph (trié par ts, split_id, row_id, flow_ids)."""
    rng = np.random.default_rng(seed)
    n = n_train + n_val + n_test
    ts = np.sort(rng.uniform(0, 600, n))
    split = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
    y = (rng.random(n) < 0.2).astype(np.int64)
    feats = rng.normal(size=(n, f)).astype(np.float32)
    feats[:, 0] += 2.0 * y
    g = Data(
        edge_index=torch.from_numpy(rng.integers(0, n_nodes, (2, n)).astype(np.int64)),
        edge_attr=torch.from_numpy(feats),
        y=torch.from_numpy(y),
        ts=torch.from_numpy(ts),
        split_id=torch.tensor([SPLIT_IDS[s] for s in split]),
        row_id=torch.arange(n),
        num_nodes=n_nodes,
    )
    g.flow_ids = np.array([f"flow-{i}" for i in range(n)])
    g.num_edge_features = f
    return g


def test_collect_predit_chaque_flux_une_fois_et_reste_causal():
    g = _fake_graph()
    snaps = collect(g, "val", STEP, WINDOW)
    ids = torch.cat([s.flow_id[s.pred_mask] for s in snaps]).numpy()
    assert len(ids) == 90 and len(np.unique(ids)) == 90
    for s in snaps:
        m2_assert_causal(s)
        m1_assert_causal(s, step=STEP)


def test_keep_prob_interdit_hors_train():
    g = _fake_graph()
    with pytest.raises(ValueError):
        collect(g, "val", STEP, WINDOW, keep_prob=0.5)
    assert len(collect(g, "train", STEP, WINDOW, keep_prob=0.5, seed=1)) > 0


@pytest.mark.parametrize("conv", ["sage", "gat", "gcn"])
def test_bout_en_bout_et_retour_aux_flow_id_chaines(conv):
    g = _fake_graph()
    train = collect(g, "train", STEP, WINDOW)
    val = collect(g, "val", STEP, WINDOW)
    test = collect(g, "test", STEP, WINDOW)
    pred = run_one(conv, 42, train, val, test, epochs=2, patience=2, model_kwargs={"hidden": 32})
    assert len(pred) == 150
    flow_ids = g.flow_ids[pred["flow_id"].to_numpy()]
    assert all(str(x).startswith("flow-") for x in flow_ids)
    assert len(set(flow_ids)) == 150
