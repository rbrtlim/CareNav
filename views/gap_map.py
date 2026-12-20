"""Peta Kesenjangan: skor akses per sel grid atau per kelurahan, dengan detail wilayah."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import config
from core.access import lorenz_curve
from core.fmt import num, pct
from ui import maps, theme
from ui.state import get_access, get_clusters, get_dataset

ds = get_dataset()
t0, cover = st.session_state["t0"], st.session_state["cover"]
acc = get_access(t0, cover)
clusters = get_clusters(t0, cover)
cells, kel = acc.cells, acc.kelurahan

theme.page_header("Peta Kesenjangan Akses",
                  "Skor akses E2SFCA menggabungkan waktu tempuh lewat jaringan jalan dan jumlah penduduk yang "
                  "berbagi puskesmas yang sama. Makin tinggi skornya, makin mudah akses penduduk di wilayah itu.")
theme.sample_banner(ds)

s = acc.summary
theme.kpi_row([
    theme.kpi("Penduduk terlayani", pct(s["pct_covered"]), badge=f"≤ {cover} menit"),
    theme.kpi("Waktu tempuh", num(s["mean_nearest_min"], 1), "menit", badge="rata-rata"),
    theme.kpi(f"Penduduk > {config.BURDEN_MIN} menit", pct(s["pct_burden"]), badge="beban perjalanan"),
    theme.kpi("Koefisien Gini", num(s["gini"], 3), badge="0 = merata, 1 = timpang"),
])
st.write("")

INDICATORS = {
    "Skor akses": ("score", False),
    "Waktu tempuh ke puskesmas terdekat": ("nearest_min", True),
    f"Penduduk > {config.BURDEN_MIN} menit (%)": ("pct_burden", True),
    "Jumlah penduduk": ("pop", None),
}
c1, c2, c3, c4 = st.columns([1, 1.5, 1.5, 0.9], vertical_alignment="bottom")
level = c1.segmented_control("Tampilan", ["Per sel grid", "Per kelurahan"], default="Per sel grid",
                             key="gap_level")
level = level or "Per sel grid"
ind_names = [k for k in INDICATORS if not (level == "Per sel grid" and INDICATORS[k][0] == "pct_burden")]
indicator = c2.selectbox("Indikator", ind_names, key="gap_ind")
kec_sel = c3.multiselect("Fokus kecamatan", sorted(cells["kecamatan"].unique()), key="gap_kec",
                         placeholder="Semua kecamatan")
show_pkm = c4.toggle("Tampilkan puskesmas", value=True, key="gap_pkm")

col, bad_high = INDICATORS[indicator]
view_cells = cells[cells["kecamatan"].isin(kec_sel)] if kec_sel else cells
view_kel = kel[kel["kecamatan"].isin(kec_sel)] if kec_sel else kel


def colors_for(values):
    if col == "score":
        return maps.score_colors(values, cells["score"].quantile(.05), cells["score"].quantile(.95))
    if col in ("nearest_min",):
        return maps.time_colors(values, vmax=max(30, cover * 2))
    if col == "pct_burden":
        return theme.access_rgb(values, 0, 100, reverse=True)
    v = np.asarray(values, dtype=float)
    return theme.access_rgb(v, 0, np.nanpercentile(cells["pop"], 95))


map_col, detail_col = st.columns([1.65, 1], gap="large")
with map_col:
    if level == "Per sel grid":
        layers = [maps.grid_layer(view_cells, colors_for(view_cells[col]))]
    else:
        cmap = dict(zip(view_kel["kelurahan"], colors_for(view_kel[col])))
        tips = {r.kelurahan: (f"<b>{r.kelurahan}</b><br/>{r.kecamatan}<br/>Penduduk: {num(r.pop)} jiwa<br/>"
                              f"Skor akses: {num(r.score, 2)}<br/>Waktu tempuh rata-rata: {num(r.nearest_min, 1)} "
                              f"menit<br/>&gt; {config.BURDEN_MIN} menit: {pct(r.pct_burden)}")
                for r in view_kel.itertuples()}
        geo = {"type": "FeatureCollection",
               "features": [f for f in ds.kelurahan_geo["features"] if f["properties"]["name"] in cmap]}
        layers = [maps.kelurahan_layer(geo, cmap, tips)]
    if show_pkm:
        layers += maps.puskesmas_layer(ds.puskesmas)
    st.pydeck_chart(maps.deck(layers, view_cells, height=540, width_px=760),
                    width="stretch")
    if col == "score":
        theme.gradient_legend("rendah", "tinggi", "Skor akses")
    elif col == "pop":
        theme.gradient_legend("sedikit", "banyak", "Penduduk")
    else:
        theme.gradient_legend("lama / tinggi", "cepat / rendah", indicator)

with detail_col:
    theme.section("Detail Kelurahan")
    ordered = view_kel.sort_values("score")["kelurahan"].tolist()
    chosen = st.selectbox("Pilih kelurahan", ordered, key="gap_detail",
                          help="Diurutkan dari skor akses terendah")
    r = kel.set_index("kelurahan").loc[chosen]
    rank = int(kel.reset_index(drop=True).index[kel["kelurahan"] == chosen][0]) + 1
    cl = clusters.table.set_index("kelurahan").loc[chosen, "cluster_name"]
    st.markdown(f"**{chosen}** · {r.kecamatan}  \nPeringkat akses **{rank} terendah dari {len(kel)}** · "
                f"klaster **{cl}**")
    m1, m2 = st.columns(2)
    m1.metric("Skor akses", num(r.score, 2), delta=f"{num(r.score - s['mean_score'], 2)} vs kota",
              delta_color="normal")
    m2.metric("Waktu tempuh", f"{num(r.nearest_min, 1)} mnt",
              delta=f"{num(r.nearest_min - s['mean_nearest_min'], 1)} vs kota", delta_color="inverse")
    m3, m4 = st.columns(2)
    m3.metric("Penduduk", num(r["pop"]))
    m4.metric(f"> {config.BURDEN_MIN} menit", pct(r.pct_burden))

    # puskesmas terdekat dari kelurahan ini (rata-rata waktu tempuh berbobot penduduk)
    idx = np.flatnonzero(ds.cells["kelurahan"].to_numpy() == chosen)
    w = ds.cells["pop"].to_numpy()[idx]
    tt = ds.tt_pkm[idx]
    avg = np.array([np.average(np.where(np.isfinite(tt[:, j]), tt[:, j], config.TT_CUTOFF_MIN), weights=w)
                    for j in range(tt.shape[1])])
    near = np.argsort(avg)[:3]
    st.markdown("**Puskesmas terdekat**")
    for j in near:
        st.markdown(f"- {ds.puskesmas.iloc[j]['name']} · {num(avg[j], 1)} menit")

st.write("")
t1, t2 = st.columns([1.4, 1], gap="large")
with t1:
    theme.section("Seluruh Kelurahan")
    show = view_kel.merge(clusters.table[["kelurahan", "cluster_name"]], on="kelurahan")
    show = show[["kelurahan", "kecamatan", "pop", "score", "nearest_min", "pct_burden", "pct_covered",
                 "density", "cluster_name"]]
    st.dataframe(show, hide_index=True, width="stretch", height=400, column_config={
        "kelurahan": "Kelurahan", "kecamatan": "Kecamatan",
        "pop": st.column_config.NumberColumn("Penduduk", format="%d"),
        "score": st.column_config.NumberColumn("Skor akses", format="%.2f"),
        "nearest_min": st.column_config.NumberColumn("Waktu (mnt)", format="%.1f"),
        "pct_burden": st.column_config.NumberColumn(f"> {config.BURDEN_MIN} mnt (%)", format="%.1f"),
        "pct_covered": st.column_config.NumberColumn("Terlayani (%)", format="%.1f"),
        "density": st.column_config.NumberColumn("Kepadatan (jiwa/km²)", format="%d"),
        "cluster_name": "Klaster"})
    st.download_button("⬇  Unduh tabel (CSV)", show.to_csv(index=False).encode("utf-8"),
                       file_name="akses_per_kelurahan.csv", mime="text/csv")
with t2:
    theme.section("Kurva Lorenz Skor Akses")
    x, y = lorenz_curve(cells["score"].to_numpy(), cells["pop"].to_numpy())
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Merata sempurna",
                    line=dict(color="#8b949e", dash="dash", width=1.5), hoverinfo="skip")
    fig.add_scatter(x=x, y=y, mode="lines", name=f"Tangsel (Gini {num(s['gini'], 3)})", fill="tonexty",
                    fillcolor="rgba(59,130,246,.15)", line=dict(color=theme.ACCENT, width=2.5),
                    hovertemplate="%{x:.0%} penduduk dengan akses terendah<br>memperoleh %{y:.0%} dari total akses"
                                  "<extra></extra>")
    axis = dict(range=[0, 1], dtick=0.2, tickformat=".0%", fixedrange=True, showgrid=True,
                gridcolor="rgba(255,255,255,.08)", zeroline=False)
    fig.update_layout(**theme.PLOT_LAYOUT, height=420, xaxis_title="Proporsi kumulatif penduduk (akses terendah → tertinggi)",
                      yaxis_title="Proporsi kumulatif skor akses", legend=dict(orientation="h", y=1.08, x=0),
                      xaxis=axis, yaxis=axis)
    fig.update_layout(margin=dict(l=10, r=30, t=40, b=10))  # ruang untuk label 100% di ujung kanan
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "scrollZoom": False})
    st.caption(f"Cara membaca: garis putus-putus berarti setiap penduduk mendapat akses yang sama. Makin jauh "
               f"kurva biru di bawah garis itu, makin timpang pembagian akses. Koefisien Gini {num(s['gini'], 3)} "
               f"(0 = merata sempurna, 1 = sangat timpang). Arahkan kursor ke kurva untuk membaca angkanya.")
