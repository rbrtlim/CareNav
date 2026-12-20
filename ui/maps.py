"""Peta interaktif dengan pydeck (peta dasar CARTO gelap, tanpa token)."""
from __future__ import annotations

import copy
import html
import re

import numpy as np
import pandas as pd
import pydeck as pdk

from core.fmt import num, pct

from .theme import access_rgb, hex_to_rgb

# Streamlit meng-escape isi kolom yang disisipkan ke tooltip, jadi tag HTML tidak boleh ada di data.
# Struktur (judul tebal, baris baru) ada di templat; data hanya berisi teks biasa.
TOOLTIP = {"html": "<b>{tip_title}</b><br/><span style='white-space: pre-line'>{tip_body}</span>",
           "style": {"backgroundColor": "#161b22", "color": "#e6edf3", "fontSize": "12px", "lineHeight": "1.45",
                     "border": "1px solid #30363d", "borderRadius": "6px", "padding": "8px 10px",
                     "maxWidth": "280px", "whiteSpace": "normal"}}


def split_tip(text: str) -> tuple[str, str]:
    """Ubah teks tooltip berformat '<b>Judul</b><br/>baris<br/>baris' menjadi (judul, isi) berupa teks biasa."""
    m = re.match(r"\s*<b>(.*?)</b>(?:<br\s*/?>)?(.*)", text, flags=re.S)
    title, body = (m.group(1), m.group(2)) if m else (text, "")
    body = re.sub(r"<br\s*/?>", "\n", body)
    clean = lambda t: html.unescape(re.sub(r"<[^>]+>", "", t)).strip()
    return clean(title), clean(body)


def add_tips(data: pd.DataFrame, tips: list[str]) -> None:
    parts = [split_tip(t) for t in tips]
    data["tip_title"] = [a for a, _ in parts]
    data["tip_body"] = [b for _, b in parts]


def view_state(cells: pd.DataFrame, width_px: int = 560, height_px: int = 430) -> pdk.ViewState:
    """Pusat dan zoom dihitung agar seluruh wilayah data pas di dalam peta."""
    lon0, lon1 = float(cells["lon"].min()), float(cells["lon"].max())
    lat0, lat1 = float(cells["lat"].min()), float(cells["lat"].max())
    span_lon = max(lon1 - lon0, 0.005)
    span_lat = max(lat1 - lat0, 0.005) / np.cos(np.radians((lat0 + lat1) / 2))
    z_w = np.log2(360 * width_px * 0.9 / (span_lon * 512))
    z_h = np.log2(360 * height_px * 0.9 / (span_lat * 512))
    return pdk.ViewState(latitude=(lat0 + lat1) / 2, longitude=(lon0 + lon1) / 2,
                         zoom=float(min(z_w, z_h, 15)), pitch=0)


def cell_tip(df: pd.DataFrame) -> list[str]:
    return [f"<b>{k}</b><br/>{kc}<br/>Penduduk: {num(p)} jiwa<br/>Skor akses: {num(s, 2)}<br/>"
            f"Ke puskesmas terdekat: {num(t, 1)} menit"
            for k, kc, p, s, t in zip(df.kelurahan, df.kecamatan, df["pop"], df.score, df.nearest_min)]


def grid_layer(df: pd.DataFrame, colors: list, layer_id: str = "grid") -> pdk.Layer:
    data = df[["polygon"]].copy()
    data["color"] = colors
    add_tips(data, cell_tip(df))
    return pdk.Layer("PolygonLayer", data, id=layer_id, get_polygon="polygon", get_fill_color="color",
                     get_line_color=[13, 17, 23, 90], line_width_min_pixels=0.5, stroked=True, filled=True,
                     pickable=True, auto_highlight=True, highlight_color=[255, 255, 255, 70])


def kelurahan_layer(geo: dict, color_map: dict[str, list[int]], tip_map: dict[str, str],
                    layer_id: str = "kel", line_only: bool = False) -> pdk.Layer:
    g = copy.deepcopy(geo)
    for f in g["features"]:
        name = f["properties"]["name"]
        f["properties"]["color"] = color_map.get(name, [60, 60, 60, 60])
        f["properties"]["tip_title"], f["properties"]["tip_body"] = split_tip(tip_map.get(name, f"<b>{name}</b>"))
    return pdk.Layer("GeoJsonLayer", g, id=layer_id, filled=not line_only, stroked=True,
                     get_fill_color="properties.color", get_line_color=[230, 237, 243, 120 if line_only else 160],
                     line_width_min_pixels=1 if line_only else 1.2, pickable=not line_only, auto_highlight=True,
                     highlight_color=[255, 255, 255, 60])


def puskesmas_layer(pkm: pd.DataFrame) -> list[pdk.Layer]:
    data = pkm.copy()
    add_tips(data, [f"<b>{n}</b><br/>{'Di dalam kota' if c else 'Kota tetangga (dekat batas)'}"
                    for n, c in zip(data["name"], data["in_city"])])
    data["fill"] = [[255, 255, 255, 235] if c else [160, 160, 160, 200] for c in data["in_city"]]
    return [pdk.Layer("ScatterplotLayer", data, id="pkm", get_position=["lon", "lat"], get_fill_color="fill",
                      get_line_color=[13, 17, 23, 255], line_width_min_pixels=1.5, stroked=True,
                      get_radius=110, radius_min_pixels=4, radius_max_pixels=9, pickable=True)]


def new_sites_layer(sites: pd.DataFrame) -> list[pdk.Layer]:
    data = sites.copy()
    add_tips(data, [f"<b>Lokasi usulan #{n}</b><br/>{k}, {kc}<br/>Penduduk baru terjangkau: {num(g)} jiwa"
                    for n, k, kc, g in zip(data["no"], data["kelurahan"], data["kecamatan"],
                                           data["penduduk_baru_terlayani"])])
    data["label"] = data["no"].astype(str)
    halo = pdk.Layer("ScatterplotLayer", data, id="site_halo", get_position=["lon", "lat"],
                     get_fill_color=[34, 211, 238, 60], get_radius=600, stroked=False, pickable=False)
    dot = pdk.Layer("ScatterplotLayer", data, id="site", get_position=["lon", "lat"],
                    get_fill_color=[34, 211, 238, 255], get_line_color=[13, 17, 23, 255], stroked=True,
                    line_width_min_pixels=2, get_radius=170, radius_min_pixels=8, radius_max_pixels=14,
                    pickable=True)
    text = pdk.Layer("TextLayer", data, id="site_label", get_position=["lon", "lat"], get_text="label",
                     get_size=12, get_color=[13, 17, 23, 255], get_alignment_baseline="'center'",
                     font_weight=700, pickable=False)
    return [halo, dot, text]


def deck(layers: list, cells: pd.DataFrame, height: int = 460, width_px: int = 560) -> pdk.Deck:
    return pdk.Deck(layers=layers, initial_view_state=view_state(cells, width_px, height), tooltip=TOOLTIP,
                    map_provider="carto", map_style=pdk.map_styles.CARTO_DARK, height=height)


def score_colors(values, vmin=None, vmax=None) -> list:
    v = np.asarray(values, dtype=float)
    lo = np.nanpercentile(v, 5) if vmin is None else vmin
    hi = np.nanpercentile(v, 95) if vmax is None else vmax
    return access_rgb(v, lo, hi)


def time_colors(values, vmax: float = 30) -> list:
    return access_rgb(values, 0, vmax, reverse=True)
