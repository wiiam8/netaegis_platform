import pytest
import torch
from torch_geometric.data import Data

from src.models.sage_gat_gcn import CONVS, assert_causal, run_one

F_DIM = 6


def _snap(seed: int, id_offset: int, n_nodes: int = 30, n_edges: int = 200) -> Data:
    g = torch.Generator().manual_seed(seed)
    ei = torch.randint(0, n_nodes, (2, n_edges), generator=g)
    y = (torch.rand(n_edges, generator=g) < 0.2).float()
    ea = torch.randn(n_edges, F_DIM, generator=g)
    ea[:, 0] += 2.0 * y  # signal simple à apprendre
    ts = torch.sort(torch.rand(n_edges, generator=g) * 60.0).values
    mask = torch.zeros(n_edges, dtype=torch.bool)
    mask[n_edges // 2 :] = True  # première moitié = contexte, seconde = à prédire
    return Data(
        edge_index=ei,
        edge_attr=ea,
        y=y,
        ts_end=ts,
        flow_id=torch.arange(n_edges) + id_offset,
        pred_mask=mask,
        t=float(ts.max()),
        step=float(ts[-1] - ts[n_edges // 2]) + 1e-6,
        num_nodes=n_nodes,
    )


def _split(n: int, start: int, base_seed: int):
    return [_snap(base_seed + i, id_offset=(start + i) * 1000) for i in range(n)]


@pytest.mark.parametrize("conv", CONVS)
def test_run_one_format_commun(conv, tmp_path):
    train, val, test = _split(4, 0, 0), _split(2, 100, 50), _split(2, 200, 90)
    out = tmp_path / f"{conv}.parquet"
    df = run_one(conv, 42, train, val, test, out_path=out, epochs=2, patience=2,
                 model_kwargs={"hidden": 32})
    assert list(df.columns) == [
        "flow_id", "y_true", "y_pred", "score", "recon_error", "seed"
    ]
    assert df["recon_error"].isna().all()
    assert out.exists()
    assert df["flow_id"].is_unique
    assert df["score"].between(0, 1).all()
    assert set(df["y_pred"].unique()) <= {0, 1}
    assert len(df) == sum(int(s.pred_mask.sum()) for s in test)


def test_assert_causal_detecte_le_futur():
    s = _snap(0, 0)
    assert_causal(s)  # ok
    s.t = float(s.ts_end.max()) - 5.0  # t antérieur à des flux du snapshot
    with pytest.raises(AssertionError):
        assert_causal(s)


def test_assert_causal_refuse_snapshot_sans_t():
    s = _snap(0, 0)
    del s.t
    with pytest.raises(AssertionError):
        assert_causal(s)


def test_assert_causal_refuse_flux_hors_dernier_pas():
    s = _snap(0, 0)
    s.step = 1.0  # le dernier pas ne couvre plus toute la moitié "à prédire"
    with pytest.raises(AssertionError):
        assert_causal(s)
