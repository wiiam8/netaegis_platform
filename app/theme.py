"""Thème du dashboard : palette, CSS, gabarit Plotly et petits composants (cartes KPI, badges)."""

from html import escape

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

C = {
    "bg": "#0B1220", "panel": "#111A2E", "panel2": "#16213A", "border": "#22304D",
    "text": "#E6EDF7", "muted": "#8DA0BF", "accent": "#22D3EE",
    "danger": "#F43F5E", "warn": "#F59E0B", "ok": "#34D399", "benign": "#60A5FA", "violet": "#A78BFA",
}
TONES = {"accent": C["accent"], "danger": C["danger"], "warn": C["warn"], "ok": C["ok"], "muted": C["muted"]}
COLORWAY = [C["accent"], C["danger"], C["warn"], C["ok"], C["violet"], C["benign"]]
TYPE_COLORS = {"bénin": C["benign"], "attaque": C["danger"], "inconnu": C["muted"]}

pio.templates["ids"] = go.layout.Template(
    layout=dict(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=COLORWAY,
        font=dict(family="Inter, 'Segoe UI', system-ui, sans-serif", color=C["text"], size=13),
        xaxis=dict(gridcolor=C["border"], linecolor=C["border"], zerolinecolor=C["border"], minor=dict(showgrid=False)),
        yaxis=dict(gridcolor=C["border"], linecolor=C["border"], zerolinecolor=C["border"], minor=dict(showgrid=False)),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.12, x=0, title=dict(text="")),
        margin=dict(l=10, r=10, t=30, b=10),
        hoverlabel=dict(bgcolor=C["panel2"], bordercolor=C["border"], font=dict(color=C["text"])),
    )
)
pio.templates.default = "ids"

_CSS = f"""
<style>
html, body, [class*="st-"] {{ font-family: Inter, 'Segoe UI', system-ui, sans-serif; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px; }}
#MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: {C['panel']}; border-right: 1px solid {C['border']}; }}
[data-testid="stSidebar"] .block-container {{ padding-top: 1.2rem; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
.brand {{ display:flex; align-items:center; gap:.7rem; margin-bottom:.2rem; }}
.brand .logo {{ width:34px; height:34px; border-radius:9px; display:grid; place-items:center; font-weight:700;
  color:{C['bg']}; background:linear-gradient(135deg,{C['accent']},{C['violet']}); }}
.brand .name {{ font-weight:700; font-size:1.05rem; line-height:1.1; }}
.brand .sub {{ color:{C['muted']}; font-size:.72rem; letter-spacing:.06em; text-transform:uppercase; }}
.side-label {{ color:{C['muted']}; font-size:.7rem; letter-spacing:.08em; text-transform:uppercase; margin:1rem 0 .2rem; }}
.page-title {{ font-size:1.7rem; font-weight:700; margin:0 0 .1rem; }}
.page-sub {{ color:{C['muted']}; margin:0 0 1.2rem; font-size:.95rem; }}
.kpi {{ background:{C['panel']}; border:1px solid {C['border']}; border-radius:14px; padding:1rem 1.15rem; height:100%;
  border-top:3px solid var(--tone); }}
.kpi .l {{ color:{C['muted']}; font-size:.72rem; letter-spacing:.07em; text-transform:uppercase; }}
.kpi .v {{ font-size:1.85rem; font-weight:700; line-height:1.25; margin-top:.1rem; }}
.kpi .s {{ color:{C['muted']}; font-size:.8rem; }}
.badge {{ display:inline-block; padding:.12rem .6rem; border-radius:999px; font-size:.72rem; font-weight:600;
  letter-spacing:.03em; color:var(--tone); border:1px solid var(--tone); background:color-mix(in srgb, var(--tone) 12%, transparent); }}
.callout {{ border-left:3px solid var(--tone); background:{C['panel']}; border-radius:8px; padding:.7rem 1rem;
  margin:.4rem 0 1rem; color:{C['text']}; font-size:.9rem; }}
.card {{ background:{C['panel']}; border:1px solid {C['border']}; border-radius:14px; padding:1rem 1.2rem; }}
.section {{ font-weight:600; font-size:1.05rem; margin:1.4rem 0 .15rem; }}
.section-cap {{ color:{C['muted']}; font-size:.85rem; margin-bottom:.5rem; }}
[data-testid="stDataFrame"] {{ border:1px solid {C['border']}; border-radius:12px; overflow:hidden; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{ padding:.35rem .6rem; border-radius:8px; margin-bottom:2px; }}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background:{C['panel2']}; }}
hr {{ border-color:{C['border']}; }}
</style>
"""


def inject() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def brand() -> None:
    st.markdown('<div class="brand"><div class="logo">G</div><div><div class="name">GNN · IDS</div>'
                '<div class="sub">Détection d\'intrusions</div></div></div>', unsafe_allow_html=True)


def side_label(text: str) -> None:
    st.markdown(f'<div class="side-label">{escape(text)}</div>', unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="page-title">{escape(title)}</div><div class="page-sub">{escape(subtitle)}</div>', unsafe_allow_html=True)


def section(title: str, caption: str = "") -> None:
    st.markdown(f'<div class="section">{escape(title)}</div>' + (f'<div class="section-cap">{escape(caption)}</div>' if caption else ""),
                unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "", tone: str = "accent") -> None:
    st.markdown(f'<div class="kpi" style="--tone:{TONES[tone]}"><div class="l">{escape(label)}</div>'
                f'<div class="v">{escape(value)}</div><div class="s">{escape(sub) or "&nbsp;"}</div></div>', unsafe_allow_html=True)


def kpi_row(items: list[tuple]) -> None:
    for column, item in zip(st.columns(len(items)), items):
        with column:
            kpi(*item)


def badge(text: str, tone: str = "accent") -> str:
    return f'<span class="badge" style="--tone:{TONES[tone]}">{escape(text)}</span>'


def callout(text: str, tone: str = "warn") -> None:
    st.markdown(f'<div class="callout" style="--tone:{TONES[tone]}">{escape(text)}</div>', unsafe_allow_html=True)


def style(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(height=height, template="ids")
    return fig


def show(fig: go.Figure, height: int = 360) -> None:
    st.plotly_chart(style(fig, height), width="stretch", config={"displayModeBar": False})
