"""M1 (tâche 9) : GNNExplainer adapté à E-GraphSAGE, avec validation par retrait.

Explique la décision du modèle pour UN FLUX (une arête), pas pour un nœud :
  - masque d'arêtes : un seul poids par flux du voisinage (le modèle duplique chaque flux dans les
    deux sens en interne ; on applique le même poids aux deux copies) ;
  - masque de features : un poids par feature du flux expliqué (les nœuds n'ont pas de features
    utiles, x est constant : ce sont les features des flux qu'on explique).
Le flux expliqué garde un poids de 1 (son propre message n'est pas masqué).

Le sous-graphe est réduit aux arêtes à 2 sauts du flux (K=2 couches) : la sortie du modèle pour ce
flux est identique à celle du snapshot complet (vérifié à chaque flux, sinon erreur).

Validation : on retire les k arêtes / features jugées les plus importantes et on mesure la baisse de
la probabilité de la classe expliquée ; on compare à un retrait de k éléments aléatoires.
Retirer une feature = la mettre à 0 (features normalisées sur le train : 0 ~ valeur moyenne).

Usage (depuis la racine du dépôt) :
    python -m src.explain.egraphsage_explainer --tag mlp_feat_det_v3 --seed 42 \
        --classes Bot PortScan "DoS Hulk" --n 10
Les flux expliqués sont des flux détectés (score >= seuil FPR 1 % calculé sur le test : diagnostic).
Classe "BENIGN" = témoin (flux bénins non alertés).

Limites à écrire dans le rapport : explication locale et approchée (masques doux optimisés) ;
résultat dépendant de la graine du modèle ; le retrait de features à 0 sort un peu de la
distribution ; l'adaptation de GNNExplainer aux arêtes demande de la prudence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_curve
from torch_geometric.data import Data

from src.graph.build import build_graph, causal_snapshots, target_flow_ids
from src.models.e_graphsage import EGraphSAGE
from src.models.train_egraphsage import load_all


class MaskedRunner:
    """Applique un poids par flux sur les messages des deux couches (via un hook PyG)."""

    def __init__(self, model: EGraphSAGE):
        self.model, self.w = model, None
        for conv in (model.conv1, model.conv2):
            if not hasattr(conv, "register_message_forward_hook"):
                raise RuntimeError("Cette version de PyG n'a pas register_message_forward_hook : "
                                   "envoie-moi la sortie de `pip show torch_geometric`.")
            conv.register_message_forward_hook(self._hook)

    def _hook(self, module, inputs, out):
        if self.w is None:
            return None
        return out * self.w[:, None]

    def logits(self, sub: Data, t: int, m: torch.Tensor | None, f: torch.Tensor | None) -> torch.Tensor:
        ea = sub.edge_attr
        if f is not None:
            ea = torch.cat([ea[:t], (ea[t] * f)[None], ea[t + 1:]], dim=0)
        data = Data(x=sub.x, edge_index=sub.edge_index, edge_attr=ea)
        self.w = None if m is None else torch.cat([m, m])  # mêmes poids pour les 2 sens
        try:
            return self.model(data)
        finally:
            self.w = None

    @torch.no_grad()
    def prob(self, sub, t, cls, m=None, f=None) -> float:
        return F.softmax(self.logits(sub, t, m, f)[t], dim=-1)[cls].item()


def khop_subgraph(snap: Data, t: int):
    """Arêtes à 2 sauts du flux t. Retourne (Data, position de t dans le sous-graphe)."""
    ei, n = snap.edge_index, snap.x.size(0)
    s, d = int(ei[0, t]), int(ei[1, t])
    nodes = torch.zeros(n, dtype=torch.bool)
    nodes[[s, d]] = True
    touch = nodes[ei[0]] | nodes[ei[1]]
    n1 = nodes.clone()
    n1[ei[0][touch]] = True
    n1[ei[1][touch]] = True
    sel = n1[ei[0]] | n1[ei[1]]
    pos = int(sel[:t].sum())
    sub = Data(x=snap.x, edge_index=ei[:, sel], edge_attr=snap.edge_attr[sel], y=snap.y[sel],
               ts=snap.ts[sel], row_id=snap.row_id[sel])
    return sub, pos, s, d


def explain_flow(runner, sub, t, cls, args, seed):
    E, Fd = sub.edge_attr.size(0), sub.edge_attr.size(1)
    gen = torch.Generator().manual_seed(seed)
    ep = torch.nn.Parameter(1.0 + 0.1 * torch.randn(E, generator=gen))
    fp = torch.nn.Parameter(1.0 + 0.1 * torch.randn(Fd, generator=gen))
    opt = torch.optim.Adam([ep, fp], lr=args.lr)
    is_t = torch.zeros(E, dtype=torch.bool)
    is_t[t] = True
    target = torch.tensor([cls])
    for _ in range(args.epochs):
        opt.zero_grad()
        m = torch.where(is_t, torch.ones(E), torch.sigmoid(ep))
        f = torch.sigmoid(fp)
        loss = F.cross_entropy(runner.logits(sub, t, m, f)[t][None], target)
        mo = m[~is_t].clamp(1e-6, 1 - 1e-6)
        fo = f.clamp(1e-6, 1 - 1e-6)
        ent = lambda p: -(p * p.log() + (1 - p) * (1 - p).log()).mean()  # noqa: E731
        loss = (loss + args.edge_size * mo.sum() + args.edge_ent * (ent(mo) if mo.numel() else 0)
                + args.feat_size * fo.mean() + args.feat_ent * ent(fo))
        loss.backward()
        opt.step()
    with torch.no_grad():
        m = torch.where(is_t, torch.ones(E), torch.sigmoid(ep))
        return m, torch.sigmoid(fp)


def removal_test(runner, sub, t, cls, m, f, ks_edge, ks_feat, n_rand, rng):
    E, Fd = sub.edge_attr.size(0), sub.edge_attr.size(1)
    base = runner.prob(sub, t, cls)
    others = np.array([i for i in range(E) if i != t])
    order_e = others[np.argsort(-m[others].numpy(), kind="stable")]
    order_f = np.argsort(-f.numpy(), kind="stable")
    res = {"p_base": base, "p_expl": runner.prob(sub, t, cls, m, f)}
    for k in ks_edge:
        k = min(k, len(others))
        if k == 0:
            continue
        mm = torch.ones(E)
        mm[order_e[:k]] = 0
        top = runner.prob(sub, t, cls, mm)
        rnd = []
        for _ in range(n_rand):
            mm = torch.ones(E)
            mm[rng.choice(others, k, replace=False)] = 0
            rnd.append(runner.prob(sub, t, cls, mm))
        res[f"edge_k{k}"] = {"p_top": top, "p_rand": float(np.mean(rnd)),
                             "drop_top": base - top, "drop_rand": base - float(np.mean(rnd))}
    for k in ks_feat:
        k = min(k, Fd)
        ff = torch.ones(Fd)
        ff[order_f[:k]] = 0
        top = runner.prob(sub, t, cls, None, ff)
        rnd = []
        for _ in range(n_rand):
            ff = torch.ones(Fd)
            ff[rng.choice(Fd, k, replace=False)] = 0
            rnd.append(runner.prob(sub, t, cls, None, ff))
        res[f"feat_k{k}"] = {"p_top": top, "p_rand": float(np.mean(rnd)),
                             "drop_top": base - top, "drop_rand": base - float(np.mean(rnd))}
    return res, order_e, order_f


def pick_flows(tag, seed, classes, n, rng):
    from src.data.access import load_split
    d = pd.read_parquet(f"data/predictions/{tag}_seed{seed}.parquet")
    fpr, _, th = roc_curve(d.y_true, d.score)
    thr = float(th[fpr <= 0.01][-1])
    lab = load_split("test", columns=["flow_id", "label_multi"], variant="v3").astype(str)
    lab = lab.set_index("flow_id").label_multi
    d["flow_id"] = d.flow_id.astype(str)
    d["label"] = d.flow_id.map(lab)
    wanted = {}
    for c in classes:
        pool = d[(d.label == "BENIGN") & (d.score < thr)] if c == "BENIGN" else d[(d.label == c) & (d.score >= thr)]
        ids = pool.flow_id.to_numpy()
        print(f"{c}: {len(ids)} flux disponibles (seuil {thr:.4f}), {min(n, len(ids))} expliqués")
        for fid in rng.choice(ids, min(n, len(ids)), replace=False):
            wanted[fid] = (c, 0 if c == "BENIGN" else 1)
    return wanted, thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="mlp_feat_det_v3")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--classes", nargs="+", default=["Bot", "PortScan", "DoS Hulk"])
    ap.add_argument("--n", type=int, default=10, help="flux expliqués par classe")
    ap.add_argument("--window", type=float, default=60.0)
    ap.add_argument("--step", type=float, default=15.0)
    ap.add_argument("--head", default="mlp_feat")
    ap.add_argument("--node-mode", default="host")
    ap.add_argument("--remap-seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--edge-size", type=float, default=0.005)
    ap.add_argument("--edge-ent", type=float, default=1.0)
    ap.add_argument("--feat-size", type=float, default=1.0)
    ap.add_argument("--feat-ent", type=float, default=0.1)
    ap.add_argument("--n-rand", type=int, default=20)
    ap.add_argument("--out", default="reports/gnnexplainer_egraphsage_v3.json")
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(args.seed)

    wanted, thr = pick_flows(args.tag, args.seed, args.classes, args.n, rng)
    df, feats = load_all("real", "v3")
    g = build_graph(df, feats, node_mode=args.node_mode,
                    remap_seed=None if args.remap_seed < 0 else args.remap_seed)
    del df
    model = EGraphSAGE(edge_dim=g.num_edge_features, n_classes=2, mode="node_edge", head=args.head)
    model.load_state_dict(torch.load(f"models/{args.tag}_seed{args.seed}.pt"))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    runner = MaskedRunner(model)

    wanted_ids = np.array(list(wanted))
    results, todo = [], set(wanted)
    for snap in causal_snapshots(g, "test", args.step, args.window):
        ids = target_flow_ids(g, snap)
        hit = np.flatnonzero(np.isin(ids, wanted_ids))
        if hit.size == 0:
            continue
        tpos_all = torch.nonzero(snap.target_mask).squeeze(1)
        with torch.no_grad():
            full = model(snap)
        for h in hit:
            fid = str(ids[h])
            if fid not in todo:
                continue
            c, cls = wanted[fid]
            tt = int(tpos_all[h])
            sub, t, s, d = khop_subgraph(snap, tt)
            with torch.no_grad():
                if not torch.allclose(runner.logits(sub, t, None, None)[t], full[tt], atol=1e-4):
                    raise RuntimeError(f"sous-graphe non fidèle au snapshot pour {fid}")
            m, f = explain_flow(runner, sub, t, cls, args, args.seed)
            rem, order_e, order_f = removal_test(runner, sub, t, cls, m, f, (5, 10), (3, 5), args.n_rand, rng)
            ei = sub.edge_index
            top_edges = [{
                "flow_id": str(g.flow_ids[int(sub.row_id[i])]), "poids": round(float(m[i]), 3),
                "label_bin": int(sub.y[i]), "dt_s": round(float(sub.ts[t] - sub.ts[i]), 1),
                "touche_src_ou_dst": bool(int(ei[0, i]) in (s, d) or int(ei[1, i]) in (s, d)),
            } for i in order_e[:5]]
            top_feats = [{"feature": feats[j], "poids": round(float(f[j]), 3)} for j in order_f[:5]]
            results.append({"flow_id": fid, "classe": c, "n_aretes_sous_graphe": int(sub.edge_attr.size(0)),
                            "validation": rem, "top_aretes": top_edges, "top_features": top_feats})
            todo.discard(fid)
            print(f"[{len(results)}/{len(wanted)}] {c} {fid}: p {rem['p_base']:.3f}, "
                  f"{sub.edge_attr.size(0)} arêtes", flush=True)
        if not todo:
            break

    summary = {}
    for c in args.classes:
        rs = [r for r in results if r["classe"] == c]
        if not rs:
            continue
        row = {"n": len(rs), "p_base_moy": float(np.mean([r["validation"]["p_base"] for r in rs]))}
        for key in ("edge_k5", "edge_k10", "feat_k3", "feat_k5"):
            v = [r["validation"][key] for r in rs if key in r["validation"]]
            if v:
                row[key] = {"baisse_top": float(np.mean([x["drop_top"] for x in v])),
                            "baisse_alea": float(np.mean([x["drop_rand"] for x in v])),
                            "part_top_mieux_que_alea": float(np.mean([x["drop_top"] > x["drop_rand"] for x in v]))}
        summary[c] = row
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"tag": args.tag, "seed": args.seed, "seuil_fpr1pct_test": thr,
                               "params": vars(args), "resume": summary, "flux": results},
                              indent=1, ensure_ascii=False))
    print("\n== RÉSUMÉ (baisse de la probabilité de la classe expliquée ; plus c'est haut, mieux c'est)")
    for c, row in summary.items():
        print(c, json.dumps(row, ensure_ascii=False))
    print("écrit :", out)


if __name__ == "__main__":
    main()
