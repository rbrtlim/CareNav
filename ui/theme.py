"""Gaya visual: CSS, kartu KPI, banner, dan skala warna."""
from __future__ import annotations

import html

import numpy as np
import streamlit as st

# Palet: satu aksen biru, skala akses merah (buruk) -> kuning -> hijau (baik)
ACCENT = "#3b82f6"
ACCENT_2 = "#22d3ee"
GOOD = "#3fb950"
BAD = "#f85149"
MUTED = "#8b949e"
PANEL = "#161b22"
BORDER = "#30363d"
ACCESS_STOPS = [(0.0, (215, 48, 39)), (0.25, (244, 109, 67)), (0.5, (254, 224, 139)),
                (0.75, (145, 207, 96)), (1.0, (26, 152, 80))]
CLUSTER_COLORS = {  # urutan dari akses terbaik ke terburuk
    3: ["#1a9850", "#fee08b", "#d73027"],
    4: ["#1a9850", "#a6d96a", "#fdae61", "#d73027"],
    5: ["#1a9850", "#a6d96a", "#fee08b", "#fdae61", "#d73027"],
    6: ["#1a9850", "#a6d96a", "#d9ef8b", "#fee08b", "#fdae61", "#d73027"],
}

CSS = """
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.ak-title {font-size: 2.1rem; font-weight: 700; margin: 0 0 .15rem 0; line-height: 1.2;}
.ak-sub {color: #8b949e; font-size: .92rem; margin-bottom: 1.1rem;}
.ak-section {font-size: 1.25rem; font-weight: 650; margin: 1.4rem 0 .6rem 0;}
.ak-panel-title {font-size: 1.12rem; font-weight: 650; margin: .2rem 0 .7rem 0; display:flex; gap:.5rem; align-items:center;}
.ak-dot {width:.65rem; height:.65rem; border-radius:50%; display:inline-block;}
.ak-kpi {background:#161b22; border:1px solid #30363d; border-radius:12px; padding:.85rem 1rem; min-height:118px;}
.ak-kpi-label {color:#8b949e; font-size:.8rem; margin-bottom:.25rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.ak-kpi-value {font-size:1.65rem; font-weight:650; line-height:1.15; color:#e6edf3;}
.ak-kpi-unit {font-size:.9rem; color:#8b949e; font-weight:500; margin-left:.2rem;}
.ak-badge {display:inline-block; margin-top:.45rem; padding:.12rem .5rem; border-radius:999px; font-size:.75rem; font-weight:600;}
.ak-badge.good {background:rgba(63,185,80,.15); color:#3fb950;}
.ak-badge.bad {background:rgba(248,81,73,.15); color:#f85149;}
.ak-badge.neutral {background:rgba(139,148,158,.15); color:#8b949e;}
.ak-info {background:rgba(59,130,246,.12); border:1px solid rgba(59,130,246,.35); color:#9ecbff;
          border-radius:10px; padding:.7rem 1rem; font-size:.86rem;}
.ak-info b {color:#cfe3ff;}
.ak-warn {background:rgba(210,153,34,.13); border:1px solid rgba(210,153,34,.45); color:#f2cc60;
          border-radius:10px; padding:.65rem 1rem; font-size:.86rem; margin-bottom:1rem;}
.ak-placeholder {border:1px dashed #30363d; border-radius:12px; padding:2.2rem 1.4rem; text-align:center;
                 color:#8b949e; background:rgba(22,27,34,.5);}
.ak-placeholder b {color:#e6edf3;}
.ak-insight {border-left:3px solid #3b82f6; background:#161b22; padding:.6rem .9rem; border-radius:0 8px 8px 0;
             margin-bottom:.5rem; font-size:.9rem;}
.ak-card {background:#161b22; border:1px solid #30363d; border-radius:12px; padding:.9rem 1rem; height:100%;}
.ak-card h4 {margin:0 0 .3rem 0; font-size:1rem;}
.ak-card p {color:#8b949e; font-size:.84rem; margin:.2rem 0 0 0;}
.ak-legend {display:flex; gap:.9rem; flex-wrap:wrap; font-size:.78rem; color:#8b949e; margin-top:.4rem;}
.ak-legend span {display:flex; align-items:center; gap:.35rem;}
.ak-swatch {width:.8rem; height:.8rem; border-radius:3px; display:inline-block;}
.ak-gradient {height:.55rem; border-radius:4px; width:220px;
              background:linear-gradient(90deg, #d73027, #f46d43, #fee08b, #91cf60, #1a9850);}
.ak-status {font-weight:600;}
.ak-status.pass {color:#3fb950;} .ak-status.fail {color:#f85149;} .ak-status.pending {color:#d29922;}
div[data-testid="stSidebarNav"] a span {font-size:.93rem;}
div[data-testid="stMetric"] {background:#161b22; border:1px solid #30363d; border-radius:12px; padding:.7rem 1rem;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="ak-title">{html.escape(title)}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="ak-sub">{subtitle}</div>', unsafe_allow_html=True)


def section(title: str) -> None:
    st.markdown(f'<div class="ak-section">{html.escape(title)}</div>', unsafe_allow_html=True)


def panel_title(title: str, color: str = ACCENT) -> None:
    st.markdown(f'<div class="ak-panel-title"><span class="ak-dot" style="background:{color}"></span>'
                f'{html.escape(title)}</div>', unsafe_allow_html=True)


def kpi(label: str, value: str, unit: str = "", badge: str | None = None, tone: str = "neutral") -> str:
    b = f'<div class="ak-badge {tone}">{html.escape(badge)}</div>' if badge else ""
    u = f'<span class="ak-kpi-unit">{html.escape(unit)}</span>' if unit else ""
    return (f'<div class="ak-kpi"><div class="ak-kpi-label">{html.escape(label)}</div>'
            f'<div class="ak-kpi-value">{html.escape(value)}{u}</div>{b}</div>')


def kpi_row(cards: list[str]) -> None:
    cols = st.columns(len(cards))
    for c, card in zip(cols, cards):
        c.markdown(card, unsafe_allow_html=True)


def info(text_html: str) -> None:
    st.markdown(f'<div class="ak-info">{text_html}</div>', unsafe_allow_html=True)


def warn(text_html: str) -> None:
    st.markdown(f'<div class="ak-warn">{text_html}</div>', unsafe_allow_html=True)


def placeholder(text_html: str) -> None:
    st.markdown(f'<div class="ak-placeholder">{text_html}</div>', unsafe_allow_html=True)


def insights(lines: list[str]) -> None:
    for line in lines:
        st.markdown(f'<div class="ak-insight">{html.escape(line)}</div>', unsafe_allow_html=True)


def sample_banner(ds) -> None:
    if ds.is_sample:
        warn("<b>Mode data contoh.</b> Peta dan angka di bawah berasal dari data sintetis untuk pengujian, "
             "bukan data Tangerang Selatan. Jalankan pipeline data OpenStreetMap untuk memakai data asli "
             "(lihat halaman Metodologi atau README).")


def delta_badge(before: float, after: float, higher_is_better: bool, fmt_fn, suffix: str = "") -> tuple[str, str]:
    d = after - before
    if abs(d) < 1e-9:
        return "tidak berubah", "neutral"
    good = (d > 0) == higher_is_better
    sign = "▲" if d > 0 else "▼"
    return f"{sign} {fmt_fn(abs(d))}{suffix}", ("good" if good else "bad")


# --- Warna ----------------------------------------------------------------------------------------
def access_rgb(values, vmin: float, vmax: float, reverse: bool = False, alpha: int = 185) -> list[list[int]]:
    v = np.asarray(values, dtype=float)
    t = np.clip((v - vmin) / (vmax - vmin), 0, 1) if vmax > vmin else np.full_like(v, 0.5)
    if reverse:
        t = 1 - t
    xs = [s[0] for s in ACCESS_STOPS]
    out = []
    for ti in t:
        rgb = [int(np.interp(ti, xs, [s[1][k] for s in ACCESS_STOPS])) for k in range(3)]
        out.append(rgb + [alpha])
    return out


def hex_to_rgb(h: str, alpha: int = 200) -> list[int]:
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [alpha]


def gradient_legend(low: str, high: str, title: str = "") -> None:
    st.markdown(f'<div class="ak-legend"><span>{html.escape(title)}</span><span>{html.escape(low)}</span>'
                f'<span class="ak-gradient"></span><span>{html.escape(high)}</span></div>',
                unsafe_allow_html=True)


def category_legend(items: list[tuple[str, str]]) -> None:
    parts = "".join(f'<span><i class="ak-swatch" style="background:{c}"></i>{html.escape(t)}</span>'
                    for t, c in items)
    st.markdown(f'<div class="ak-legend">{parts}</div>', unsafe_allow_html=True)


PLOT_LAYOUT = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                   font=dict(color="#c9d1d9", size=12), margin=dict(l=10, r=10, t=40, b=10),
                   hoverlabel=dict(bgcolor="#161b22"),
                   # grafik bersifat statis: seret mouse tidak memperbesar grafik secara tidak sengaja
                   dragmode=False)
