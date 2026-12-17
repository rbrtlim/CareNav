"""Beranda: kondisi saat ini berdampingan dengan hasil rekomendasi AI."""
import plotly.graph_objects as go
import streamlit as st

from core import config
from core.fmt import num, pct
from core.insights import baseline_insights
from core.scenario import run_scenario
from ui import maps, theme
from ui.state import current_scenario, get_access, get_clusters, get_dataset

ds = get_dataset()
t0, cover = st.session_state["t0"], st.session_state["cover"]
before = get_access(t0, cover)
clusters = get_clusters(t0, cover)

theme.page_header(
    "Akses Puskesmas: Kondisi Saat Ini vs Rekomendasi AI",
    "Sistem pendukung keputusan untuk pemerataan akses puskesmas di Kota Tangerang Selatan · "
    "AOL Artificial Intelligence · LH01 · Robert Abraham Lim · Binus University")
theme.sample_banner(ds)

# --- Bar kontrol ---------------------------------------------------------------------------------
kec_options = sorted(ds.cells["kecamatan"].unique())
c1, c2, c3, c4 = st.columns([1.0, 1.6, 1.1, 0.8], vertical_alignment="bottom")
p = c1.number_input("Jumlah lokasi layanan baru", min_value=1, max_value=10, value=3, step=1, key="home_p")
kec = c2.multiselect("Cari lokasi hanya di kecamatan", kec_options, key="home_kec",
                     placeholder="Semua kecamatan")
run = c3.button("▶  Jalankan Rekomendasi AI", type="primary", width="stretch")
reset = c4.button("↺  Reset", width="stretch")

if reset:
    st.session_state.pop("scenario", None)
    st.session_state.pop("exact", None)
    st.rerun()

if run:
    bar = st.progress(0.0, text="Algoritma genetika sedang mencari kombinasi lokasi terbaik…")

    def _progress(gen, total, best):
        bar.progress(min(gen / total, 1.0), text=f"Generasi {gen}/{total} · kebugaran terbaik {best:.4f}")

    try:
        st.session_state["scenario"] = run_scenario(ds, p=int(p), cover_min=cover, t0=t0, kecamatan=kec or None,
                                                    before=before, progress=_progress)
        st.session_state.pop("exact", None)
    except ValueError as e:
        st.error(str(e))
    bar.empty()

sc = current_scenario(t0, cover)
s0 = before.summary
theme.info(
    f"<b>{num(s0['pop_total'])}</b> penduduk · <b>{len(ds.puskesmas)}</b> puskesmas "
    f"({int(ds.puskesmas['in_city'].sum())} di dalam kota) · grid {config.CELL_SIZE_M} m · "
    f"terlayani bila ≤ <b>{cover} menit</b> · tangkapan E2SFCA <b>{t0} menit</b>"
    + (f" · skenario: <b>{sc.p} lokasi baru</b>, {sc.ga.generations_run} generasi, "
       f"{num(sc.ga.evaluations)} kombinasi dievaluasi" if sc else ""))

st.write("")
vmin = float(before.cells["score"].quantile(0.05))
vmax = float(before.cells["score"].quantile(0.95))
left, right = st.columns(2, gap="large")

with left:
    theme.panel_title("Kondisi Saat Ini", theme.MUTED)
    theme.kpi_row([
        theme.kpi("Penduduk terlayani", pct(s0["pct_covered"]), badge=f"≤ {cover} menit", tone="neutral"),
        theme.kpi("Waktu tempuh", num(s0["mean_nearest_min"], 1), "menit", badge="rata-rata"),
        theme.kpi("Koefisien Gini", num(s0["gini"], 3), badge="0 = merata", tone="neutral"),
    ])
    st.write("")
    layers = [maps.grid_layer(before.cells, maps.score_colors(before.cells["score"], vmin, vmax), "grid_before")]
    layers += maps.puskesmas_layer(ds.puskesmas)
    st.pydeck_chart(maps.deck(layers, ds.cells, height=430), width="stretch")

with right:
    theme.panel_title("Dengan Rekomendasi AI (Algoritma Genetika)", theme.ACCENT_2)
    if sc is None:
        theme.kpi_row([theme.kpi("Penduduk terlayani", "–"), theme.kpi("Waktu tempuh", "–", "menit"),
                       theme.kpi("Koefisien Gini", "–")])
        st.write("")
        theme.placeholder("<b>Belum ada rekomendasi.</b><br/>Tentukan jumlah lokasi layanan baru, lalu tekan "
                          "<b>Jalankan Rekomendasi AI</b>. Algoritma genetika akan mencari kombinasi lokasi "
                          "yang paling menambah penduduk terlayani sekaligus menjaga pemerataan.")
    else:
        s1 = sc.after.summary
        b1 = theme.delta_badge(s0["pct_covered"], s1["pct_covered"], True, lambda v: num(v, 1), " poin")
        b2 = theme.delta_badge(s0["mean_nearest_min"], s1["mean_nearest_min"], False, lambda v: num(v, 1),
                               " menit")
        b3 = theme.delta_badge(s0["gini"], s1["gini"], False, lambda v: num(v, 3))
        theme.kpi_row([
            theme.kpi("Penduduk terlayani", pct(s1["pct_covered"]), badge=b1[0], tone=b1[1]),
            theme.kpi("Waktu tempuh", num(s1["mean_nearest_min"], 1), "menit", badge=b2[0], tone=b2[1]),
            theme.kpi("Koefisien Gini", num(s1["gini"], 3), badge=b3[0], tone=b3[1]),
        ])
        st.write("")
        layers = [maps.grid_layer(sc.after.cells, maps.score_colors(sc.after.cells["score"], vmin, vmax),
                                  "grid_after")]
        layers += maps.puskesmas_layer(ds.puskesmas) + maps.new_sites_layer(sc.sites)
        st.pydeck_chart(maps.deck(layers, ds.cells, height=430), width="stretch")

lg1, lg2 = st.columns([1, 1])
with lg1:
    theme.gradient_legend("rendah", "tinggi", "Skor akses")
with lg2:
    theme.category_legend([("Puskesmas", "#ffffff"), ("Puskesmas kota tetangga", "#a0a0a0"),
                           ("Lokasi usulan AI", theme.ACCENT_2)])

# --- Panel bawah ---------------------------------------------------------------------------------
st.write("")
b1c, b2c, b3c = st.columns([1.4, 1, 1], gap="large")

with b1c:
    theme.section("10 Kelurahan Prioritas")
    top = before.kelurahan.head(10).merge(clusters.table[["kelurahan", "cluster_name"]], on="kelurahan")
    st.dataframe(
        top[["kelurahan", "score", "nearest_min", "pct_burden"]],
        hide_index=True, width="stretch", height=388,
        column_config={
            "kelurahan": st.column_config.TextColumn("Kelurahan"),
            "score": st.column_config.NumberColumn("Skor", format="%.2f", width="small",
                                                   help="Skor akses per 10.000 penduduk; makin tinggi makin baik"),
            "nearest_min": st.column_config.NumberColumn("Menit", format="%.1f", width="small",
                                                         help="Rata-rata waktu tempuh ke puskesmas terdekat"),
            "pct_burden": st.column_config.NumberColumn(f"> {config.BURDEN_MIN} mnt", format="%.0f%%",
                                                        width="small", help="Persentase penduduk"),
        })
    st.caption("Diurutkan dari skor akses terendah. Klaster dan kecamatan ada di halaman Peta Kesenjangan.")

with b2c:
    theme.section("Sebaran Skor Akses")
    fig = go.Figure()
    fig.add_histogram(x=before.cells["score"], y=before.cells["pop"], histfunc="sum", nbinsx=24,
                      name="Saat ini", marker_color="#6e7681", opacity=0.85)
    if sc is not None:
        fig.add_histogram(x=sc.after.cells["score"], y=sc.after.cells["pop"], histfunc="sum", nbinsx=24,
                          name="Dengan rekomendasi", marker_color=theme.ACCENT_2, opacity=0.65)
    layout = {k: v for k, v in theme.PLOT_LAYOUT.items() if k != "margin"}
    fig.update_layout(**layout, barmode="overlay", height=388, bargap=0.05,
                      xaxis_title="Skor akses (per 10.000 penduduk)", yaxis_title="Jumlah penduduk",
                      legend=dict(orientation="h", y=1.14, x=0), margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

with b3c:
    theme.section("Insight Otomatis")
    lines = sc.insights if sc is not None else baseline_insights(s0, before.kelurahan, clusters)
    theme.insights(lines)
    if sc is not None:
        st.page_link("views/simulation.py", label="Lihat rincian lokasi usulan →", icon=":material/arrow_forward:")
