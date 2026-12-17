"""Klaster Wilayah: pengelompokan kelurahan dengan K-Means."""
import plotly.graph_objects as go
import streamlit as st

from core import config
from core.clustering import FEATURES, describe_cluster
from core.fmt import num, pct
from ui import maps, theme
from ui.state import get_access, get_clusters, get_dataset, get_stability

ds = get_dataset()
t0, cover = st.session_state["t0"], st.session_state["cover"]

theme.page_header("Klaster Wilayah (K-Means)",
                  "Kelurahan dikelompokkan otomatis berdasarkan empat fitur: skor akses, persentase penduduk "
                  f"yang menempuh lebih dari {config.BURDEN_MIN} menit, waktu tempuh rata-rata, dan kepadatan "
                  "penduduk. Klaster diurutkan dari akses terbaik sampai prioritas tertinggi.")
theme.sample_banner(ds)

with st.form("cluster_form", border=False):
    c1, c2, c3 = st.columns([1.3, 1.3, 0.8], vertical_alignment="bottom")
    mode = c1.radio("Penentuan jumlah klaster", ["Otomatis (silhouette tertinggi)", "Manual"],
                    horizontal=True, key="cl_mode")
    k_manual = c2.slider("Jumlah klaster (mode manual)", config.K_RANGE[0], config.K_RANGE[1], 4, key="cl_k")
    c3.form_submit_button("Terapkan", type="primary", width="stretch")

k_req = None if mode.startswith("Otomatis") else int(k_manual)
cr = get_clusters(t0, cover, k_req)
stab = get_stability(t0, cover, cr.k)
colors = theme.CLUSTER_COLORS[cr.k]

worst = cr.profile.iloc[-1]
theme.kpi_row([
    theme.kpi("Jumlah klaster", str(cr.k), badge="dipilih otomatis" if cr.auto_k else "ditentukan manual"),
    theme.kpi("Silhouette", num(cr.silhouette, 3), badge="> 0,25 = struktur cukup jelas",
              tone="good" if cr.silhouette > 0.25 else "bad"),
    theme.kpi("Kestabilan klaster", pct(stab["mean_agreement_pct"]),
              badge=f"{stab['n_seeds']} seed acak", tone="good" if stab["mean_agreement_pct"] >= 90 else "bad"),
    theme.kpi("Kelurahan prioritas", str(int(worst["n_kelurahan"])), badge=f"klaster \"{worst['cluster_name']}\"",
              tone="bad"),
])
st.write("")

m_col, c_col = st.columns([1.5, 1], gap="large")
with m_col:
    cmap = {r.kelurahan: theme.hex_to_rgb(colors[r.cluster], 190) for r in cr.table.itertuples()}
    tips = {r.kelurahan: (f"<b>{r.kelurahan}</b><br/>{r.kecamatan}<br/>Klaster: {r.cluster_name}<br/>"
                          f"Skor akses: {num(r.score, 2)}<br/>Waktu tempuh: {num(r.nearest_min, 1)} menit")
            for r in cr.table.itertuples()}
    layers = [maps.kelurahan_layer(ds.kelurahan_geo, cmap, tips)] + maps.puskesmas_layer(ds.puskesmas)
    st.pydeck_chart(maps.deck(layers, ds.cells, height=520, width_px=700), width="stretch")
    theme.category_legend([(n, colors[i]) for i, n in enumerate(cr.names)])

with c_col:
    theme.section("Profil Klaster")
    for r in cr.profile.itertuples():
        st.markdown(
            f'<div class="ak-card" style="border-left:4px solid {colors[r.cluster]}; margin-bottom:.6rem">'
            f"<h4>{r.cluster_name}</h4><p><b style='color:#e6edf3'>{int(r.n_kelurahan)} kelurahan</b> · "
            f"{num(r.pop)} penduduk</p><p>{describe_cluster(cr.profile.iloc[r.Index])}</p></div>",
            unsafe_allow_html=True)

st.write("")
g1, g2 = st.columns([1.4, 1], gap="large")
with g1:
    theme.section("Sebaran Kelurahan per Klaster")
    fig = go.Figure()
    for i, name in enumerate(cr.names):
        d = cr.table[cr.table["cluster"] == i]
        fig.add_scatter(x=d["nearest_min"], y=d["score"], mode="markers", name=name,
                        marker=dict(size=(d["pop"] / cr.table["pop"].max() * 28 + 7), color=colors[i],
                                    line=dict(color="#0d1117", width=1), opacity=0.9),
                        text=d["kelurahan"], customdata=d[["pct_burden", "pop"]],
                        hovertemplate="<b>%{text}</b><br>Waktu tempuh %{x:.1f} menit<br>Skor %{y:.2f}"
                                      "<br>> 20 menit %{customdata[0]:.1f}%<br>Penduduk %{customdata[1]:,.0f}"
                                      "<extra></extra>")
    fig.update_layout(**theme.PLOT_LAYOUT, height=420, xaxis_title="Waktu tempuh rata-rata (menit)",
                      yaxis_title="Skor akses (per 10.000 penduduk)", legend=dict(orientation="h", y=1.1, x=0))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption("Ukuran titik sebanding dengan jumlah penduduk kelurahan.")
with g2:
    theme.section("Pemilihan Jumlah Klaster")
    ks = list(cr.silhouettes)
    vals = [cr.silhouettes[k] for k in ks]
    fig = go.Figure(go.Bar(x=[str(k) for k in ks], y=vals,
                           marker_color=[theme.ACCENT if k == cr.k else "#3d444d" for k in ks],
                           text=[num(v, 3) for v in vals], textposition="outside"))
    fig.update_layout(**theme.PLOT_LAYOUT, height=420, xaxis_title="Jumlah klaster (k)",
                      yaxis_title="Nilai silhouette", yaxis=dict(range=[0, max(vals) * 1.25]))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption("Mode otomatis memilih k dengan silhouette tertinggi (batang biru).")

theme.section("Tabel Klaster per Kelurahan")
tbl = cr.table.sort_values(["cluster", "score"])[["kelurahan", "kecamatan", "cluster_name"] + list(FEATURES) + ["pop"]]
st.dataframe(tbl, hide_index=True, width="stretch", height=360, column_config={
    "kelurahan": "Kelurahan", "kecamatan": "Kecamatan", "cluster_name": "Klaster",
    "score": st.column_config.NumberColumn("Skor akses", format="%.2f"),
    "pct_burden": st.column_config.NumberColumn(f"> {config.BURDEN_MIN} mnt (%)", format="%.1f"),
    "nearest_min": st.column_config.NumberColumn("Waktu (mnt)", format="%.1f"),
    "density": st.column_config.NumberColumn("Kepadatan", format="%d"),
    "pop": st.column_config.NumberColumn("Penduduk", format="%d")})
st.download_button("⬇  Unduh hasil klaster (CSV)", tbl.to_csv(index=False).encode("utf-8"),
                   file_name="klaster_kelurahan.csv", mime="text/csv")
