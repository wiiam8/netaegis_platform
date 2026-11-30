"""Dashboard Streamlit (M3) : lit des fichiers (flux + prédictions au format commun).

    python -m streamlit run app/streamlit_app.py

Sources : « Factice » (développement), « Réel (test) » (vraies prédictions), « Démo Zeek » (batch sur un jour).
Les « hôtes suspects » sont un INDICATEUR (part de flux prédits malveillants), pas une vérité terrain.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "app"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import pandas as pd
import streamlit as st

from app import data_access as da
from app import theme as T
from app import views

st.set_page_config(page_title="GNN · IDS", page_icon="🛡️", layout="wide")
T.inject()


@st.cache_data(show_spinner="Chargement des flux…")
def load_flows_cached(source_name: str) -> pd.DataFrame:
    flows = da.load_flow_table(da.discover(source_name))
    flows["time"] = pd.to_datetime(flows["ts_end"], unit="s")
    return flows


@st.cache_data(show_spinner="Chargement des prédictions…")
def load_preds_cached(path: str) -> pd.DataFrame:
    return da.load_model_predictions(Path(path))


@st.cache_data(show_spinner=False)
def join_cached(source_name: str, path: str, seed: int) -> pd.DataFrame:
    return load_flows_cached(source_name).merge(load_preds_cached(path).query("seed == @seed"), on="flow_id", how="inner")


PAGES = {
    "Vue d'ensemble": views.overview,
    "Flux suspects": views.suspect_flows,
    "Hôtes suspects": views.hosts,
    "Graphe": views.graph,
    "Résultats des modèles": views.models,
    "Scores et seuil": views.scores,
    "Explications": views.explanations,
    "Démo Zeek": views.zeek,
}

with st.sidebar:
    T.brand()
    T.side_label("Source")
    source_name = st.selectbox("Source", da.SOURCES, label_visibility="collapsed")
    source = da.discover(source_name)
    if source.predictions:
        T.side_label("Modèle")
        model = st.selectbox("Modèle", list(source.predictions), label_visibility="collapsed")
        seeds = sorted(load_preds_cached(str(source.predictions[model]))["seed"].unique().tolist())
        seed = st.selectbox("Graine", seeds)
    T.side_label("Navigation")
    page = st.radio("Navigation", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("Données lues depuis des fichiers (format commun des prédictions). Résultats de développement tant que l'encodeur de M1 n'est pas branché.")

if not source.predictions:
    T.page_header("Aucune prédiction", f"Source « {source_name} »")
    T.callout("Rien à afficher pour cette source. Factice : python -m src.models.fake_predictions · "
              "Réel : python -m src.models.check_real --run · Zeek : python -m src.zeek.demo_batch", "warn")
    st.stop()

try:
    flows = load_flows_cached(source_name)
except FileNotFoundError as error:
    T.page_header("Données introuvables", source_name)
    T.callout(str(error), "danger")
    st.stop()

data = join_cached(source_name, str(source.predictions[model]), seed)
if data.empty:
    T.callout("Les prédictions ne correspondent à aucun flux de cette source (flow_id différents). Vérifier la source et le modèle.", "danger")
    st.stop()

dev = source_name in ("Factice", "Synthétique") or "dummy" in model or "fake" in model
badge = T.badge("DONNÉES FACTICES" if source_name in ("Factice", "Synthétique") else "ENCODEUR FACTICE" if dev else source_name.upper(), "warn" if dev else "ok")
st.markdown(badge, unsafe_allow_html=True)
if dev:
    T.callout("Résultats de développement : ils ne doivent pas être publiés (règle R1 : embeddings ou données factices).", "warn")

ctx = {"source": source, "source_name": source_name, "model": model, "seed": seed, "flows": flows, "data": data, "load_preds": load_preds_cached}
PAGES[page](ctx)
