import torch

from src.explain.egraphsage_explainer import MaskedRunner, khop_subgraph
from src.graph.build import build_graph, causal_snapshots
from src.models.e_graphsage import EGraphSAGE
from test_graph_causal import FEATS, fake_df


def setup():
    torch.manual_seed(0)
    model = EGraphSAGE(edge_dim=len(FEATS), hidden=16, head="mlp_feat").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    g = build_graph(fake_df(), FEATS)
    snap = list(causal_snapshots(g, "test", step=60.0))[-1]
    return model, snap


def test_subgraph_is_faithful_to_snapshot():
    model, snap = setup()
    runner = MaskedRunner(model)
    with torch.no_grad():
        full = model(snap)
    for t in torch.nonzero(snap.target_mask).squeeze(1)[:5].tolist():
        sub, pos, _, _ = khop_subgraph(snap, t)
        out = runner.logits(sub, pos, None, None)[pos]
        assert torch.allclose(out, full[t], atol=1e-4)


def test_unit_masks_change_nothing_and_zero_mask_does():
    model, snap = setup()
    runner = MaskedRunner(model)
    t = int(torch.nonzero(snap.target_mask)[0])
    sub, pos, _, _ = khop_subgraph(snap, t)
    E, Fd = sub.edge_attr.size(0), sub.edge_attr.size(1)
    base = runner.logits(sub, pos, None, None)[pos]
    ones = runner.logits(sub, pos, torch.ones(E), torch.ones(Fd))[pos]
    assert torch.allclose(base, ones, atol=1e-5)
    zero_f = runner.logits(sub, pos, None, torch.zeros(Fd))[pos]
    assert not torch.allclose(base, zero_f, atol=1e-6)
