"""Cache data dan hasil perhitungan, serta pengaturan global yang dipakai semua halaman."""
from __future__ import annotations

import streamlit as st

from core import config
from core.access import AccessResult, compute_access
from core.clustering import ClusterResult, run_kmeans, stability
from core.data import Dataset, active_data_dir, load_dataset
from core.fmt import num

T0_OPTIONS = [15, 20, 30]
COVER_OPTIONS = [10, 15, 20]


@st.cache_resource(show_spinner="Memuat data…")
def get_dataset(path: str | None = None) -> Dataset:
    return load_dataset(path or active_data_dir())


@st.cache_resource(show_spinner="Menghitung skor akses E2SFCA…")
def get_access(t0: int, cover: int) -> AccessResult:
    return compute_access(get_dataset(), t0=t0, cover_min=cover)


@st.cache_resource(show_spinner="Menjalankan K-Means…")
def get_clusters(t0: int, cover: int, k: int | None = None) -> ClusterResult:
    return run_kmeans(get_access(t0, cover).kelurahan, k=k)


@st.cache_resource(show_spinner="Membandingkan algoritma genetika dengan solusi eksak…")
def get_ga_exact(t0: int, cover: int):
    """Uji mutu optimasi (p = 1–5). Cepat (di bawah 1 detik pada data asli), jadi dijalankan otomatis."""
    from core.evaluation import ga_vs_exact
    from core.optimizer import build_problem
    return ga_vs_exact(build_problem(get_dataset(), cover_min=cover, t0=t0), ps=(1, 2, 3, 4, 5))


def reference_travel_times():
    """File waktu tempuh rujukan (hasil pengukuran Google Maps) yang disimpan di folder data, bila ada."""
    import pandas as pd
    path = active_data_dir() / "uji_waktu_tempuh.csv"
    return pd.read_csv(path) if path.exists() else None


@st.cache_resource(show_spinner="Menguji kestabilan klaster…")
def get_stability(t0: int, cover: int, k: int) -> dict:
    return stability(get_access(t0, cover).kelurahan, k)


def settings() -> tuple[int, int]:
    """Pengaturan analisis di sidebar. Mengubahnya memperbarui semua halaman."""
    ss = st.session_state
    ss.setdefault("t0", config.CATCHMENT_MIN)
    ss.setdefault("cover", config.COVER_MIN)
    with st.sidebar:
        st.markdown("##### Pengaturan analisis")
        st.selectbox("Batas tangkapan E2SFCA", T0_OPTIONS, key="t0", format_func=lambda v: f"{v} menit",
                     help="Waktu tempuh maksimum yang masih dihitung sebagai akses. Proposal memakai 30 menit.")
        st.selectbox("Ambang 'terlayani'", COVER_OPTIONS, key="cover", format_func=lambda v: f"≤ {v} menit",
                     help="Penduduk dianggap terlayani bila puskesmas terdekat dapat dicapai dalam waktu ini. "
                          "Proposal memakai 15 menit.")
        ds = get_dataset()
        src = "Data contoh (sintetis)" if ds.is_sample else "OpenStreetMap + estimasi penduduk"
        st.caption(f"Sumber data: {src}  \n{num(ds.n_cells)} sel grid · {len(ds.puskesmas)} puskesmas · "
                   f"{ds.cells['kelurahan'].nunique()} kelurahan")
    return int(ss["t0"]), int(ss["cover"])


def current_scenario(t0: int, cover: int):
    """Skenario terakhir, dibuang bila pengaturan analisis sudah berubah."""
    sc = st.session_state.get("scenario")
    if sc is not None and (sc.t0 != t0 or sc.cover_min != cover):
        st.session_state.pop("scenario", None)
        st.session_state.pop("exact", None)
        return None
    return sc
