"""Simulasi Lokasi: algoritma genetika dengan parameter lengkap, serta pembanding solusi eksak."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import config
from core.exact import solve_mclp
from core.fmt import num, pct
from core.scenario import run_scenario
from ui import maps, theme
from ui.state import current_scenario, get_access, get_dataset

ds = get_dataset()
t0, cover = st.session_state["t0"], st.session_state["cover"]
before = get_access(t0, cover)

theme.page_header("Simulasi Lokasi Layanan Baru",
                  "Algoritma genetika mencari kombinasi lokasi yang paling menambah penduduk terlayani. "
                  f"Kandidat lokasi adalah sel berpenduduk yang berjarak minimal {num(config.EXCLUDE_RADIUS_KM)} km "
                  "dari puskesmas yang sudah ada.")
theme.sample_banner(ds)

D = config.GA_DEFAULTS
with st.form("sim_form"):
    st.markdown("**Skenario**")
    c1, c2, c3 = st.columns([1, 1.6, 1.2])
    p = c1.slider("Jumlah lokasi baru", 1, 10, 3, key="sim_p")
    kec = c2.multiselect("Batasi kandidat ke kecamatan", sorted(ds.cells["kecamatan"].unique()),
                         key="sim_kec", placeholder="Semua kecamatan")
    use_gini = c3.toggle("Pertimbangkan pemerataan (penalti Gini)", value=True, key="sim_gini",
                         help="Bila aktif, kenaikan koefisien Gini mengurangi nilai kebugaran solusi.")
    with st.expander("Parameter algoritma genetika"):
        g1, g2, g3, g4, g5 = st.columns(5)
        pop_size = g1.number_input("Ukuran populasi", 10, 300, D["pop_size"], step=10, key="sim_pop")
        gens = g2.number_input("Generasi maksimum", 10, 1000, D["generations"], step=10, key="sim_gen")
        mut = g3.slider("Peluang mutasi", 0.0, 1.0, D["mutation_rate"], 0.05, key="sim_mut")
        lam = g4.slider("Bobot penalti Gini (λ)", 0.0, 2.0, D["gini_penalty"], 0.1, key="sim_lam")
        seed = g5.number_input("Seed acak", 0, 10_000, D["seed"], key="sim_seed")
    submitted = st.form_submit_button("▶  Jalankan Optimasi", type="primary")

if submitted:
    params = dict(pop_size=int(pop_size), generations=int(gens), mutation_rate=float(mut),
                  gini_penalty=float(lam) if use_gini else 0.0, seed=int(seed))
    bar = st.progress(0.0, text="Menyiapkan kandidat…")

    def _progress(gen, total, best):
        bar.progress(min(gen / total, 1.0), text=f"Generasi {gen}/{total} · kebugaran terbaik {best:.4f}")

    try:
        st.session_state["scenario"] = run_scenario(ds, p=int(p), cover_min=cover, t0=t0, kecamatan=kec or None,
                                                    ga_params=params, before=before, progress=_progress)
        st.session_state.pop("exact", None)
    except ValueError as e:
        st.error(str(e))
    bar.empty()

sc = current_scenario(t0, cover)
if sc is None:
    st.write("")
    theme.placeholder("<b>Belum ada hasil simulasi.</b><br/>Atur skenario di atas, lalu tekan "
                      "<b>Jalankan Optimasi</b>. Hasil dari Beranda juga akan tampil di sini.")
    st.stop()

s0, s1 = sc.before.summary, sc.after.summary
gained_pop = (s1["pct_covered"] - s0["pct_covered"]) / 100 * s0["pop_total"]  # unik, tanpa hitung ganda
b1 = theme.delta_badge(s0["pct_covered"], s1["pct_covered"], True, lambda v: num(v, 1), " poin")
b2 = theme.delta_badge(s0["mean_nearest_min"], s1["mean_nearest_min"], False, lambda v: num(v, 1), " menit")
b3 = theme.delta_badge(s0["gini"], s1["gini"], False, lambda v: num(v, 3))
st.write("")
theme.kpi_row([
    theme.kpi("Penduduk terlayani", pct(s1["pct_covered"]), badge=b1[0], tone=b1[1]),
    theme.kpi("Penduduk baru terlayani", num(gained_pop), "jiwa", badge=f"{sc.p} lokasi baru", tone="good"),
    theme.kpi("Waktu tempuh", num(s1["mean_nearest_min"], 1), "menit", badge=b2[0], tone=b2[1]),
    theme.kpi("Koefisien Gini", num(s1["gini"], 3), badge=b3[0], tone=b3[1]),
])
theme.info(f"Algoritma genetika berjalan <b>{sc.ga.generations_run} generasi</b>, mengevaluasi "
           f"<b>{num(sc.ga.evaluations)}</b> kombinasi dari <b>{num(sc.problem.n_candidates)}</b> kandidat dalam "
           f"<b>{num(sc.ga.runtime_s, 2)} detik</b>. Penalti Gini: "
           f"<b>{'aktif (λ = ' + num(sc.ga.params['gini_penalty'], 1) + ')' if sc.ga.params['gini_penalty'] > 0 else 'tidak aktif'}</b>."
           + (f" Kandidat dibatasi ke: {', '.join(sc.kecamatan)}." if sc.kecamatan else ""))
st.write("")

m_col, r_col = st.columns([1.5, 1], gap="large")
with m_col:
    theme.section("Peta Hasil")
    view = st.segmented_control("Warna sel", ["Status layanan", "Skor akses sesudah"], default="Status layanan",
                                key="sim_view") or "Status layanan"
    cells_after = sc.after.cells
    if view == "Status layanan":
        newly = cells_after["covered"].to_numpy() & ~sc.before.cells["covered"].to_numpy()
        col = np.where(newly, 1, np.where(cells_after["covered"], 0, 2))
        palette = {0: [63, 185, 80, 110], 1: [34, 211, 238, 210], 2: [248, 81, 73, 170]}
        colors = [palette[c] for c in col]
    else:
        colors = maps.score_colors(cells_after["score"], sc.before.cells["score"].quantile(.05),
                                   sc.before.cells["score"].quantile(.95))
    layers = [maps.grid_layer(cells_after, colors, "sim_grid")] + maps.puskesmas_layer(ds.puskesmas)
    layers += maps.new_sites_layer(sc.sites)
    st.pydeck_chart(maps.deck(layers, ds.cells, height=500, width_px=700), width="stretch")
    if view == "Status layanan":
        theme.category_legend([("Sudah terlayani", "#3fb950"), ("Baru terlayani berkat lokasi usulan", "#22d3ee"),
                               (f"Masih > {cover} menit", "#f85149"), ("Lokasi usulan", theme.ACCENT_2)])
    else:
        theme.gradient_legend("rendah", "tinggi", "Skor akses sesudah rekomendasi")

with r_col:
    theme.section("Insight")
    theme.insights(sc.insights)
    theme.section("Kelurahan Paling Diuntungkan")
    g = sc.gained_kelurahan.head(8)
    if g.empty:
        st.caption("Tidak ada kelurahan dengan tambahan penduduk terlayani.")
    else:
        fig = go.Figure(go.Bar(x=g["gain_pop"][::-1], y=g["kelurahan"][::-1], orientation="h",
                               marker_color=theme.ACCENT_2, text=[num(v) for v in g["gain_pop"][::-1]],
                               textposition="outside"))
        fig.update_layout(**theme.PLOT_LAYOUT, height=300, xaxis_title="Penduduk baru terlayani (jiwa)",
                          xaxis=dict(range=[0, g["gain_pop"].max() * 1.3]))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

theme.section("Lokasi Usulan")
st.dataframe(sc.sites, hide_index=True, width="stretch", column_config={
    "no": "No", "cell_id": None, "kelurahan": "Kelurahan", "kecamatan": "Kecamatan",
    "lat": st.column_config.NumberColumn("Lintang", format="%.5f"),
    "lon": st.column_config.NumberColumn("Bujur", format="%.5f"),
    "penduduk_baru_terlayani": st.column_config.NumberColumn(
        "Penduduk baru terjangkau", format="%d",
        help="Penduduk yang sebelumnya belum terlayani dan dapat menjangkau lokasi ini. Jangkauan dua lokasi bisa "
             "tumpang tindih, sehingga jumlah kolom ini dapat melebihi total tambahan penduduk terlayani."),
    "penduduk_dalam_jangkauan": st.column_config.NumberColumn(f"Penduduk dalam {cover} menit", format="%d"),
    "tautan_google_maps": st.column_config.LinkColumn("Lihat di Google Maps", display_text="Buka peta")})
st.download_button("⬇  Unduh lokasi usulan (CSV)", sc.sites.to_csv(index=False).encode("utf-8"),
                   file_name=f"lokasi_usulan_{sc.p}.csv", mime="text/csv")

st.write("")
h_col, e_col = st.columns([1.3, 1], gap="large")
with h_col:
    theme.section("Konvergensi Algoritma Genetika")
    h = pd.DataFrame(sc.ga.history)
    fig = go.Figure()
    fig.add_scatter(x=h["generation"], y=h["mean_fitness"], mode="lines", name="Rata-rata populasi",
                    line=dict(color="#6e7681", width=1.5))
    fig.add_scatter(x=h["generation"], y=h["best_fitness"], mode="lines", name="Individu terbaik",
                    line=dict(color=theme.ACCENT_2, width=2.5))
    fig.update_layout(**theme.PLOT_LAYOUT, height=320, xaxis_title="Generasi", yaxis_title="Nilai kebugaran",
                      legend=dict(orientation="h", y=1.12, x=0))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption("Kebugaran = proporsi penduduk terlayani − λ × (Gini sesudah − Gini sebelum).")

with e_col:
    theme.section("Bandingkan dengan Solusi Optimal")
    st.caption("Masalah yang sama diselesaikan secara eksak (Maximal Covering Location Problem) untuk memeriksa "
               "seberapa dekat hasil algoritma genetika dengan cakupan maksimum yang mungkin.")
    if st.button("Hitung solusi eksak", width="stretch"):
        with st.spinner("Menyelesaikan pemrograman linear bilangan bulat…"):
            st.session_state["exact"] = solve_mclp(sc.problem, sc.p)
    ex = st.session_state.get("exact")
    if ex is not None:
        base = sc.problem.covered_pop([])
        add_ga, add_ex = sc.ga.covered_pop - base, ex.covered_pop - base
        ratio = add_ga / add_ex * 100 if add_ex > 0 else 100.0
        e1, e2 = st.columns(2)
        e1.metric("Cakupan algoritma genetika", pct(sc.ga.covered_pct, 2))
        e2.metric("Cakupan optimal (eksak)", pct(ex.covered_pct, 2))
        if sc.ga.params["gini_penalty"] > 0:
            st.metric("Tambahan cakupan GA dibanding optimal", pct(ratio, 1),
                      delta="bukan perbandingan murni (penalti Gini aktif)", delta_color="off")
        else:
            st.metric("Tambahan cakupan GA dibanding optimal", pct(ratio, 1),
                      delta="memenuhi target ≥ 95%" if ratio >= 95 else "di bawah target 95%",
                      delta_color="normal" if ratio >= 95 else "inverse")
        st.caption(f"Status solver: {ex.status} · {num(ex.runtime_s, 2)} detik."
                   + (" Penalti Gini aktif, sehingga algoritma genetika sengaja mengorbankan sedikit cakupan "
                      "demi pemerataan. Untuk perbandingan murni, matikan penalti Gini."
                      if sc.ga.params["gini_penalty"] > 0 else ""))
