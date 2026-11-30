"""Vues du dashboard. Chaque fonction reçoit un contexte `ctx` (voir streamlit_app.py)."""

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from app import data_access as da
from app import theme as T
from src.utils.m3_config import load_m3_config

_SAMPLE = 150_000


def _kind(y_true: pd.Series) -> pd.Series:
    return pd.Series(np.where(y_true < 0, "inconnu", np.where(y_true == 1, "attaque", "bénin")), index=y_true.index)


def _labelled(data: pd.DataFrame) -> pd.DataFrame:
    return data[data["y_true"] >= 0]


def _confusion(y: np.ndarray, p: np.ndarray) -> dict:
    tp, fp = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum())
    fn, tn = int(((p == 0) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1,
            "fpr": fp / (fp + tn) if fp + tn else float("nan")}


def _pct(x: float) -> str:
    return "n/a" if x != x else f"{x:.1%}"


# ------------------------------------------------------------------ vue d'ensemble
def overview(ctx: dict) -> None:
    data = ctx["data"]
    T.page_header("Vue d'ensemble", f"Modèle « {ctx['model']} » · graine {ctx['seed']} · source {ctx['source_name']}")
    alerts = data[data["y_pred"] == 1]
    T.kpi_row([
        ("Flux analysés", f"{len(data):,}", f"{data['day'].nunique()} jour(s)", "accent"),
        ("Alertes", f"{len(alerts):,}", "flux prédits malveillants", "danger"),
        ("Taux d'alerte", f"{len(alerts) / max(len(data), 1):.2%}", "alertes / flux", "warn"),
        ("Hôtes sources", f"{data['src_ip'].nunique():,}", f"{alerts['src_ip'].nunique():,} avec alerte", "ok"),
    ])
    known = _labelled(data)
    if len(known) and known["y_true"].nunique() == 2:
        c = _confusion(known["y_true"].to_numpy(), known["y_pred"].to_numpy())
        st.write("")
        T.kpi_row([
            ("Précision", _pct(c["precision"]), "alertes justifiées", "accent"),
            ("Rappel", _pct(c["recall"]), "attaques détectées", "accent"),
            ("F1", _pct(c["f1"]), "au seuil du modèle", "accent"),
            ("Faux positifs", _pct(c["fpr"]), "part du bénin alerté", "warn"),
        ])
    else:
        st.write("")
        T.callout("Pas de labels pour ces flux : les métriques de détection sont masquées (affichage des alertes uniquement).", "muted")

    T.section("Activité dans le temps", "Flux et alertes par tranche de temps")
    bins = st.slider("Tranches de temps", 10, 200, 60, key="bins")
    cut = pd.cut(data["time"], bins=bins)
    tl = data.assign(b=cut).groupby("b", observed=True).agg(flux=("flow_id", "size"), alertes=("y_pred", "sum"))
    if len(known):
        tl["attaques_reelles"] = known.assign(b=pd.cut(known["time"], bins=cut.cat.categories)).groupby("b", observed=True)["y_true"].sum()
    tl.index = tl.index.map(lambda i: i.mid)
    fig = go.Figure()
    fig.add_scatter(x=tl.index, y=tl["flux"], name="Flux", mode="lines", fill="tozeroy", line=dict(color=T.C["benign"], width=1.5))
    fig.add_scatter(x=tl.index, y=tl["alertes"], name="Alertes", mode="lines", line=dict(color=T.C["danger"], width=2))
    if "attaques_reelles" in tl:
        fig.add_scatter(x=tl.index, y=tl["attaques_reelles"], name="Attaques réelles", mode="lines", line=dict(color=T.C["warn"], width=1.5, dash="dot"))
    fig.update_yaxes(title="flux par tranche")
    if st.toggle("Échelle logarithmique", value=False, key="tl_log"):
        fig.update_yaxes(type="log", dtick=1)
    T.show(fig, 340)

    T.section("Répartition par classe", "Nombre de flux et d'alertes par label")
    by = data.groupby("label_multi").agg(flux=("flow_id", "size"), alertes=("y_pred", "sum")).reset_index().sort_values("flux")
    fig = go.Figure()
    fig.add_bar(y=by["label_multi"], x=by["flux"], name="Flux", orientation="h", marker_color=T.C["benign"])
    fig.add_bar(y=by["label_multi"], x=by["alertes"], name="Alertes", orientation="h", marker_color=T.C["danger"])
    fig.update_layout(barmode="group")
    fig.update_xaxes(type="log", dtick=1, title="flux (échelle log)")
    T.show(fig, max(300, 34 * len(by) + 120))


# ------------------------------------------------------------------ flux suspects
def suspect_flows(ctx: dict) -> None:
    data = ctx["data"]
    T.page_header("Flux suspects", "Classés par score décroissant")
    c1, c2, c3, c4 = st.columns([1, 1, 2, 1])
    top_n = c1.number_input("Lignes", 10, 5000, 200, step=50)
    only = c2.toggle("Alertes seulement", value=True)
    classes = c3.multiselect("Classes (label)", sorted(data["label_multi"].unique()))
    lo = float(data["score"].min())
    hi = float(data["score"].max())
    min_score = c4.slider("Score min.", lo, hi, lo) if hi > lo else lo
    view = data[data["score"] >= min_score]
    if only:
        view = view[view["y_pred"] == 1]
    if classes:
        view = view[view["label_multi"].isin(classes)]
    view = view.sort_values("score", ascending=False).head(int(top_n))
    table = pd.DataFrame({
        "Heure": view["time"], "Source": view["src_ip"] + ":" + view["src_port"].astype(str),
        "Destination": view["dst_ip"] + ":" + view["dst_port"].astype(str), "Label": view["label_multi"],
        "Alerte": np.where(view["y_pred"] == 1, "⚠ alerte", "·"), "Score": view["score"], "flow_id": view["flow_id"],
    })
    st.caption(f"{len(table):,} flux affichés")
    st.dataframe(table, hide_index=True, width="stretch", height=520, column_config={
        "Heure": st.column_config.DatetimeColumn(format="DD/MM HH:mm:ss"),
        "Score": st.column_config.ProgressColumn(min_value=lo, max_value=hi, format="%.3f"),
    })
    st.download_button("Exporter en CSV", table.to_csv(index=False).encode("utf-8"), "flux_suspects.csv", "text/csv")


# ------------------------------------------------------------------ hôtes suspects
def hosts(ctx: dict) -> None:
    data = ctx["data"]
    T.page_header("Hôtes suspects", "Indicateur : part de flux prédits malveillants, pas une vérité terrain")
    c1, c2 = st.columns([1, 2])
    side = c1.radio("Hôte vu comme", ["Source", "Destination"], horizontal=True)
    min_flows = c2.slider("Flux minimum par hôte", 1, 500, 10)
    key = "src_ip" if side == "Source" else "dst_ip"
    h = data.groupby(key).agg(flux=("flow_id", "size"), alertes=("y_pred", "sum"), score_moyen=("score", "mean")).reset_index()
    h["part"] = h["alertes"] / h["flux"]
    h = h[h["flux"] >= min_flows].sort_values(["part", "alertes"], ascending=False)
    if h.empty:
        T.callout("Aucun hôte ne dépasse ce nombre minimal de flux.", "muted")
        return
    top = h.head(15).iloc[::-1]
    fig = go.Figure(go.Bar(y=top[key], x=top["part"], orientation="h", marker_color=T.C["danger"],
                           text=[f"{p:.0%} · {a:,} alertes" for p, a in zip(top["part"], top["alertes"])], textposition="auto"))
    fig.update_xaxes(range=[0, 1], tickformat=".0%", title="part de flux en alerte")
    T.show(fig, max(320, 28 * len(top) + 100))
    st.dataframe(h.head(300).rename(columns={key: "Hôte", "flux": "Flux", "alertes": "Alertes", "score_moyen": "Score moyen", "part": "Part d'alertes"}),
                 hide_index=True, width="stretch", height=380, column_config={
                     "Part d'alertes": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="percent"),
                     "Score moyen": st.column_config.NumberColumn(format="%.3f")})


# ------------------------------------------------------------------ graphe
def graph(ctx: dict) -> None:
    data = ctx["data"]
    T.page_header("Graphe des flux", "Hôtes (nœuds) et flux (arêtes) les plus suspects")
    c1, c2 = st.columns([2, 1])
    n_edges = c1.slider("Arêtes maximum", 20, 1000, 300)
    only = c2.toggle("Alertes seulement", value=True, key="g_only")
    view = (data[data["y_pred"] == 1] if only else data).sort_values("score", ascending=False).head(n_edges)
    if view.empty:
        T.callout("Aucun flux à afficher avec ces filtres.", "muted")
        return
    g = nx.DiGraph()
    for r in view.itertuples():
        w = g.get_edge_data(r.src_ip, r.dst_ip, {"n": 0, "s": 0.0})
        g.add_edge(r.src_ip, r.dst_ip, n=w["n"] + 1, s=max(w["s"], r.score))
    pos = nx.spring_layout(g, seed=7, k=1.2 / np.sqrt(max(len(g), 1)))
    xs, ys = [], []
    for u, v in g.edges:
        xs += [pos[u][0], pos[v][0], None]
        ys += [pos[u][1], pos[v][1], None]
    out_deg, in_deg = dict(g.out_degree), dict(g.in_degree)
    fig = go.Figure([
        go.Scatter(x=xs, y=ys, mode="lines", line=dict(width=0.8, color="#3A4C73"), hoverinfo="skip"),
        go.Scatter(x=[pos[n][0] for n in g], y=[pos[n][1] for n in g], mode="markers", hoverinfo="text",
                   text=[f"{n}<br>sortants : {out_deg[n]} · entrants : {in_deg[n]}" for n in g],
                   marker=dict(size=[9 + 4 * np.sqrt(g.degree(n)) for n in g], color=[out_deg[n] for n in g], colorscale=[[0, T.C["benign"]], [1, T.C["danger"]]],
                               showscale=True, colorbar=dict(title="flux sortants", thickness=10), line=dict(width=1, color=T.C["bg"]))),
    ])
    fig.update_layout(showlegend=False, xaxis=dict(visible=False), yaxis=dict(visible=False))
    T.show(fig, 640)
    st.caption(f"{g.number_of_nodes()} hôtes · {g.number_of_edges()} liens distincts · taille = degré, couleur = flux sortants.")


# ------------------------------------------------------------------ résultats des modèles
def models(ctx: dict) -> None:
    T.page_header("Résultats des modèles", "Moyenne ± écart-type sur les graines, flux labellisés uniquement")
    flows, source = ctx["flows"], ctx["source"]
    rows, raw = [], {}
    for name, path in source.predictions.items():
        m = da.model_metrics(ctx["load_preds"](str(path)), flows)
        if m.empty:
            continue
        raw[name] = m
        mean, std = m.drop(columns="seed").mean(), m.drop(columns="seed").std(ddof=1)
        rows.append({"Modèle": name, "Graines": len(m), **{k: (f"{mean[k]:.4f} ± {std[k]:.4f}" if len(m) > 1 else f"{mean[k]:.4f}") for k in mean.index}})
    if not rows:
        T.callout("Aucun flux labellisé : métriques indisponibles (démo sans labels).", "muted")
        return
    labels = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "fpr_at_tpr95": "FPR@TPR95", "precision": "Précision", "recall": "Rappel", "f1": "F1", "fpr": "FPR"}
    st.dataframe(pd.DataFrame(rows).rename(columns=labels), hide_index=True, width="stretch")

    T.section("Comparaison", "PR-AUC et ROC-AUC (barres d'erreur = écart-type entre graines)")
    fig = go.Figure()
    for metric, color in (("pr_auc", T.C["accent"]), ("roc_auc", T.C["violet"])):
        fig.add_bar(name=labels[metric], x=list(raw), y=[m[metric].mean() for m in raw.values()], marker_color=color,
                    error_y=dict(type="data", array=[m[metric].std(ddof=1) if len(m) > 1 else 0 for m in raw.values()], color=T.C["muted"]))
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1.02])
    T.show(fig, 340)

    T.section("Rappel par type d'attaque", "Part de chaque classe d'attaque détectée (graine sélectionnée)")
    recall = pd.DataFrame({n: da.per_class_recall(ctx["load_preds"](str(p)), flows, ctx["seed"]) for n, p in source.predictions.items()})
    if recall.empty:
        T.callout("Aucune attaque labellisée.", "muted")
    else:
        fig = px.imshow(recall.sort_index(), text_auto=".2f", aspect="auto", zmin=0, zmax=1,
                        color_continuous_scale=[[0, T.C["panel2"]], [1, "#0E7490"]])
        fig.update_traces(textfont=dict(color="#FFFFFF", size=13))
        fig.update_layout(coloraxis_colorbar=dict(title="rappel", thickness=10))
        T.show(fig, max(280, 34 * len(recall) + 100))


# ------------------------------------------------------------------ scores et seuil
def scores(ctx: dict) -> None:
    data = ctx["data"]
    is_recon = not data["recon_error"].isna().all()
    T.page_header("Scores et seuil", "Erreur de reconstruction (modèle auto-supervisé)" if is_recon else "Distribution des scores du modèle")
    known = _labelled(data)
    if known.empty or known["y_true"].nunique() < 2:
        T.callout("Il faut des flux bénins et des attaques labellisés pour étudier le seuil.", "muted")
        return
    y, s = known["y_true"].to_numpy(), known["score"].to_numpy()
    positives = data.loc[data["y_pred"] == 1, "score"]
    default = float(positives.min()) if len(positives) else float(np.median(s))
    lo, hi = float(np.quantile(s, 0.001)), float(np.quantile(s, 0.999))
    default = min(max(default, lo), hi)
    thr = st.slider("Seuil de décision (simulation)", lo, hi, default, step=(hi - lo) / 500 or 0.001, format="%.4f")
    c = _confusion(y, (s >= thr).astype(int))
    T.kpi_row([("Précision", _pct(c["precision"]), "", "accent"), ("Rappel", _pct(c["recall"]), "", "accent"),
               ("F1", _pct(c["f1"]), "", "accent"), ("Faux positifs", _pct(c["fpr"]), "part du bénin alerté", "warn")])

    sample = known.sample(min(len(known), _SAMPLE), random_state=0) if len(known) > _SAMPLE else known
    left, right = st.columns([3, 2])
    with left:
        T.section("Distribution des scores")
        fig = px.histogram(sample.assign(type=_kind(sample["y_true"])), x="score", color="type", nbins=80, barmode="overlay",
                           opacity=0.65, color_discrete_map=T.TYPE_COLORS, labels={"score": "score"})
        fig.update_yaxes(type="log", dtick=1, title="flux (log)")
        fig.update_layout(legend_title_text="")
        fig.add_vline(x=thr, line_dash="dash", line_color=T.C["warn"], annotation_text="seuil")
        fig.update_xaxes(range=[sample["score"].min(), float(np.quantile(sample["score"], 0.999))])
        T.show(fig, 360)
    with right:
        T.section("Matrice de confusion")
        z = [[c["tn"], c["fp"]], [c["fn"], c["tp"]]]
        fig = go.Figure(go.Heatmap(z=z, x=["prédit bénin", "prédit attaque"], y=["réel bénin", "réel attaque"], text=[[f"{v:,}" for v in r] for r in z],
                                   texttemplate="%{text}", textfont=dict(size=18, color="#FFFFFF"),
                                   colorscale=[[0, T.C["panel2"]], [1, "#0E7490"]], showscale=False, xgap=3, ygap=3))
        fig.update_yaxes(autorange="reversed")
        T.show(fig, 360)

    c1, c2 = st.columns(2)
    fpr, tpr, _ = roc_curve(y, s)
    keep = np.unique(np.linspace(0, len(fpr) - 1, 500).astype(int))
    fig = go.Figure(go.Scatter(x=fpr[keep], y=tpr[keep], line=dict(color=T.C["accent"], width=2), name="ROC"))
    fig.add_scatter(x=[0, 1], y=[0, 1], line=dict(color=T.C["border"], dash="dot"), name="hasard")
    fig.update_layout(xaxis_title="FPR", yaxis_title="TPR", showlegend=False)
    with c1:
        T.section("Courbe ROC")
        T.show(fig, 320)
    p, r, _ = precision_recall_curve(y, s)
    keep = np.unique(np.linspace(0, len(p) - 1, 500).astype(int))
    fig = go.Figure(go.Scatter(x=r[keep], y=p[keep], line=dict(color=T.C["violet"], width=2)))
    fig.update_layout(xaxis_title="rappel", yaxis_title="précision", showlegend=False)
    with c2:
        T.section("Courbe précision-rappel")
        T.show(fig, 320)


# ------------------------------------------------------------------ explications
def explanations(ctx: dict) -> None:
    data = ctx["data"]
    T.page_header("Explications", "Pourquoi un flux est-il suspect ?")
    flow_id = st.selectbox("Flux (200 scores les plus élevés)", data.sort_values("score", ascending=False)["flow_id"].head(200))
    path = load_m3_config()["paths"]["explanations"]
    if path.exists():
        for item in json.loads(path.read_text(encoding="utf-8")):
            if item.get("flow_id") == flow_id:
                top = pd.DataFrame(item["top_features"]).sort_values("importance")
                fig = go.Figure(go.Bar(x=top["importance"], y=top["feature"], orientation="h", marker_color=T.C["accent"]))
                T.section(item.get("method", "Explication"), "Fournie par src/explain (explanations.json)")
                T.show(fig, max(300, 26 * len(top) + 80))
                edges = item.get("top_edges")
                if edges:
                    T.section("Flux voisins les plus influents", "Importance du masque d'arêtes (GNNExplainer adapté)")
                    st.dataframe(pd.DataFrame(edges), hide_index=True, width="stretch")
                if "fidelity" in item:
                    T.callout(f"Validation par retrait : retirer les arêtes jugées importantes fait baisser la probabilité de {item['fidelity']['drop_important']:.3f} "
                              f"contre {item['fidelity']['drop_random']:.3f} pour des arêtes aléatoires.", "ok")
                return
    features = da.flow_features(ctx["source"], flow_id)
    if features is None:
        T.callout("Pas d'explication disponible pour cette source.", "muted")
        return
    T.callout("Explication indicative : écart de chaque feature (valeurs normalisées) aux flux bénins. Ce n'est ni GNNExplainer ni SHAP. "
              "Déposer `data/processed/explanations.json` pour afficher les vraies explications.", "warn")
    top = features.abs().sort_values(ascending=False).head(15).index
    vals = features[top].iloc[::-1]
    fig = go.Figure(go.Bar(x=vals.values, y=vals.index, orientation="h", marker_color=[T.C["danger"] if v > 0 else T.C["benign"] for v in vals.values]))
    fig.update_xaxes(title="valeur normalisée (écarts-types)")
    T.show(fig, 460)


# ------------------------------------------------------------------ démo Zeek
def zeek(ctx: dict) -> None:
    T.page_header("Démo Zeek", "Batch sur un jour de PCAP : conn.log → labels transférés → prédictions")
    T.callout("Démonstration batch sur un jour : ni temps réel, ni validation en conditions réelles. L'appariement CIC/Zeek est imparfait par construction.", "warn")
    demo = load_m3_config()["paths"]["zeek"] / "demo"
    report = demo / "label_transfer.json"
    if not report.exists():
        T.callout("Aucun résultat de démo. Lancer : python -m src.zeek.demo_batch --conn-log data/zeek/<jour>/conn.log", "muted")
        return
    rep = json.loads(report.read_text(encoding="utf-8"))
    rate = rep["zeek_status_rate"]
    T.kpi_row([("Flux Zeek", f"{rep['n_zeek']:,}", "", "accent"), ("Appariés", _pct(rate.get("matched", 0)), "label transféré", "ok"),
               ("Incertains", _pct(rate.get("uncertain", 0)), "labels contradictoires", "warn"), ("Non appariés", _pct(rate.get("unmatched", 0)), "aucun flux CIC", "danger")])
    T.section("Couverture par classe CIC", "Part des flux CIC retrouvés par au moins un flux Zeek")
    cov = pd.DataFrame(rep["cic_coverage_by_class"]).T.sort_values("coverage")
    fig = go.Figure(go.Bar(y=cov.index, x=cov["coverage"], orientation="h", marker_color=T.C["accent"],
                           text=[f"{c:.0%} ({int(n):,} flux)" for c, n in zip(cov["coverage"], cov["n_cic"])], textposition="auto"))
    fig.update_xaxes(range=[0, 1], tickformat=".0%")
    T.show(fig, max(280, 30 * len(cov) + 100))
