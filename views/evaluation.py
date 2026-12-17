"""Evaluasi Model: pengujian sesuai proposal 3.4."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import config
from core.evaluation import (REF_COL, external_validation, ga_vs_exact, sensitivity, travel_time_accuracy,
                             travel_time_sample)
from core.fmt import num, pct
from core.optimizer import build_problem
from ui import theme
from ui.state import get_access, get_clusters, get_dataset, get_stability

ds = get_dataset()
t0, cover = st.session_state["t0"], st.session_state["cover"]
acc = get_access(t0, cover)
cr = get_clusters(t0, cover)
stab = get_stability(t0, cover, cr.k)
ss = st.session_state

theme.page_header("Evaluasi Model",
                  "Pengujian akurasi dan ketahanan model sesuai rancangan proposal (subbab 3.4). Target adalah "
                  "target rancangan; hasil yang tidak mencapai target tetap dilaporkan apa adanya.")
theme.sample_banner(ds)


# --- Ringkasan status ------------------------------------------------------------------------------
def status(ok):
    if ok is None:
        return '<span class="ak-status pending">Belum diuji</span>'
    return '<span class="ak-status pass">Memenuhi target</span>' if ok else \
        '<span class="ak-status fail">Di bawah target</span>'


tt_res = ss.get("tt_accuracy")
opt_res = ss.get("ga_exact")
opt_key = (t0, cover)
if opt_res is not None and opt_res[0] != opt_key:
    opt_res = None
min_ratio = float(opt_res[1]["ratio_added_pct"].min()) if opt_res is not None else None

rows = [
    ("Waktu tempuh", "Akurasi = 100% − MAPE", "≥ 85%",
     pct(tt_res["accuracy"]) if tt_res else "–", status(tt_res["accuracy"] >= 85 if tt_res else None)),
    ("Optimasi lokasi", "Tambahan cakupan GA ÷ optimal (terendah, p = 1–5)", "≥ 95%",
     pct(min_ratio) if min_ratio is not None else "–", status(min_ratio >= 95 if min_ratio is not None else None)),
    ("Klasterisasi", "Silhouette", "> 0,25", num(cr.silhouette, 3), status(cr.silhouette > 0.25)),
    ("Klasterisasi", "Kestabilan pada 10 seed", "≥ 90%", pct(stab["mean_agreement_pct"]),
     status(stab["mean_agreement_pct"] >= 90)),
]
table_html = ("<table style='width:100%; border-collapse:collapse; font-size:.9rem'>"
              "<tr style='color:#8b949e; text-align:left; border-bottom:1px solid #30363d'>"
              "<th style='padding:.5rem'>Aspek</th><th>Metrik</th><th>Target</th><th>Hasil</th><th>Status</th></tr>")
for a, m, t, h, s in rows:
    table_html += (f"<tr style='border-bottom:1px solid #21262d'><td style='padding:.55rem'>{a}</td><td>{m}</td>"
                   f"<td>{t}</td><td><b>{h}</b></td><td>{s}</td></tr>")
table_html += "</table>"
theme.section("Ringkasan Pengujian")
st.markdown(f'<div class="ak-card">{table_html}</div>', unsafe_allow_html=True)
st.write("")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Akurasi waktu tempuh", "Mutu optimasi", "Klasterisasi",
                                        "Validasi eksternal", "Sensitivitas"])

# --- 1. Waktu tempuh -----------------------------------------------------------------------------------
with tab1:
    st.markdown("Waktu tempuh model dibandingkan dengan waktu tempuh rujukan dari rute nyata pada kondisi lalu "
                "lintas normal. Langkahnya:")
    st.markdown("1. Unduh daftar 30 pasangan lokasi di bawah.\n"
                "2. Buka setiap tautan Google Maps, lalu catat waktu tempuh (menit) di kolom "
                f"`{REF_COL}`.\n3. Unggah kembali file tersebut.")
    sample = travel_time_sample(ds, n=30)
    c1, c2 = st.columns([1, 2], vertical_alignment="bottom")
    c1.download_button("⬇  Unduh 30 pasangan lokasi (CSV)", sample.to_csv(index=False).encode("utf-8"),
                       file_name="uji_waktu_tempuh.csv", mime="text/csv", width="stretch")
    up = c2.file_uploader("Unggah file yang sudah diisi", type=["csv"], key="tt_upload")
    if up is not None:
        try:
            first_time = ss.get("tt_accuracy") is None
            ss["tt_accuracy"] = travel_time_accuracy(pd.read_csv(up))
            if first_time:
                st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(f"File tidak dapat diproses: {e}")
    tt_res = ss.get("tt_accuracy")
    if tt_res is None:
        theme.placeholder("<b>Uji ini belum dijalankan.</b><br/>Hasil akan muncul setelah file berisi waktu tempuh "
                          "rujukan diunggah.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Akurasi (100% − MAPE)", pct(tt_res["accuracy"]),
                  delta="memenuhi target" if tt_res["accuracy"] >= 85 else "di bawah target 85%",
                  delta_color="normal" if tt_res["accuracy"] >= 85 else "inverse")
        k2.metric("MAPE", pct(tt_res["mape"]))
        k3.metric("Rata-rata selisih absolut", f"{num(tt_res['mae'], 1)} menit")
        k4.metric("Bias (model − rujukan)", f"{num(tt_res['bias'], 1)} menit")
        d = tt_res["data"]
        lim = max(d["model_menit"].max(), d[REF_COL].max()) * 1.1
        fig = go.Figure()
        fig.add_scatter(x=[0, lim], y=[0, lim], mode="lines", name="Sama persis",
                        line=dict(color="#6e7681", dash="dash"))
        fig.add_scatter(x=d[REF_COL], y=d["model_menit"], mode="markers", name="Pasangan uji",
                        marker=dict(color=theme.ACCENT, size=9))
        fig.update_layout(**theme.PLOT_LAYOUT, height=380, xaxis_title="Waktu tempuh rujukan (menit)",
                          yaxis_title="Waktu tempuh model (menit)")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        if st.button("Hapus hasil uji waktu tempuh"):
            ss.pop("tt_accuracy", None)
            st.rerun()

# --- 2. Optimasi ---------------------------------------------------------------------------------
with tab2:
    st.markdown("Algoritma genetika (tanpa penalti Gini, agar tujuannya sama) dibandingkan dengan solusi eksak "
                "Maximal Covering Location Problem untuk p = 1 sampai 5 lokasi baru. Rasio dihitung dari "
                "**tambahan** cakupan, sehingga lebih ketat daripada membandingkan cakupan total.")
    if st.button("▶  Jalankan uji optimasi (p = 1–5)", type="primary"):
        bar = st.progress(0.0, text="Menjalankan algoritma genetika dan solver eksak…")
        pb = build_problem(ds, cover_min=cover, t0=t0)
        res = ga_vs_exact(pb, ps=(1, 2, 3, 4, 5),
                          progress=lambda i, n: bar.progress(i / n, text=f"Selesai p = {i} dari {n}"))
        bar.empty()
        ss["ga_exact"] = (opt_key, res)
        st.rerun()
    if opt_res is None:
        theme.placeholder("<b>Uji ini belum dijalankan.</b><br/>Tekan tombol di atas. Prosesnya biasanya selesai "
                          "dalam beberapa detik.")
    else:
        res = opt_res[1]
        fig = go.Figure()
        fig.add_bar(x=res["p"].astype(str), y=res["ga_covered_pct"], name="Algoritma genetika",
                    marker_color=theme.ACCENT_2)
        fig.add_bar(x=res["p"].astype(str), y=res["exact_covered_pct"], name="Optimal (eksak)",
                    marker_color="#6e7681")
        base = res.attrs.get("base_covered_pct", res["ga_covered_pct"].min() - 1)
        fig.add_hline(y=base, line_dash="dot", line_color="#f85149",
                      annotation_text=f"Tanpa lokasi baru: {num(base, 1)}%", annotation_position="bottom right")
        fig.update_layout(**theme.PLOT_LAYOUT, barmode="group", height=360, xaxis_title="Jumlah lokasi baru (p)",
                          yaxis_title="Penduduk terlayani (%)", yaxis=dict(range=[max(base - 2, 0), 100.5]),
                          legend=dict(orientation="h", y=1.12, x=0))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.dataframe(res, hide_index=True, width="stretch", column_config={
            "p": "p",
            "ga_covered_pct": st.column_config.NumberColumn("GA terlayani (%)", format="%.2f"),
            "exact_covered_pct": st.column_config.NumberColumn("Optimal terlayani (%)", format="%.2f"),
            "ratio_total_pct": st.column_config.NumberColumn("Rasio cakupan total (%)", format="%.2f"),
            "ratio_added_pct": st.column_config.NumberColumn("Rasio tambahan cakupan (%)", format="%.2f"),
            "ga_added_pop": st.column_config.NumberColumn("Tambahan GA (jiwa)", format="%d"),
            "exact_added_pop": st.column_config.NumberColumn("Tambahan optimal (jiwa)", format="%d"),
            "ga_runtime_s": st.column_config.NumberColumn("Waktu GA (s)", format="%.2f"),
            "exact_runtime_s": st.column_config.NumberColumn("Waktu eksak (s)", format="%.2f"),
            "ga_generations": "Generasi GA", "exact_status": "Status solver"})

# --- 3. Klasterisasi -------------------------------------------------------------------------------
with tab3:
    k1, k2, k3 = st.columns(3)
    k1.metric("Jumlah klaster terpilih", cr.k)
    k2.metric("Silhouette", num(cr.silhouette, 3))
    k3.metric("Kestabilan rata-rata", pct(stab["mean_agreement_pct"]),
              help="Rata-rata persentase kelurahan yang berada di klaster sama dibanding seed pertama")
    st.caption(f"Kelurahan yang klasternya identik di seluruh {stab['n_seeds']} seed: "
               f"{pct(stab['all_seeds_same_pct'])}. Silhouette mengukur seberapa jelas kelurahan terpisah ke "
               "dalam klasternya (−1 sampai 1).")
    sil = pd.DataFrame({"k": list(cr.silhouettes), "silhouette": list(cr.silhouettes.values())})
    st.dataframe(sil, hide_index=True, column_config={
        "silhouette": st.column_config.NumberColumn("Silhouette", format="%.3f")})

# --- 4. Validasi eksternal ------------------------------------------------------------------------
with tab4:
    st.markdown("Faqih et al. (2026) menemukan empat kelurahan di luar radius layanan ideal puskesmas atau klinik. "
                "Uji ini memeriksa posisi keempatnya dalam hasil sistem.")
    ev = external_validation(acc.kelurahan, cr)
    if not ev["ditemukan"].any():
        theme.placeholder("<b>Nama keempat kelurahan tidak ada di data yang sedang dipakai.</b><br/>"
                          "Uji ini baru bermakna setelah data asli Tangerang Selatan diolah.")
    found = ev[ev["ditemukan"]]
    if not found.empty:
        n_low = int(found["akses_rendah"].sum())
        st.metric("Masuk dua klaster dengan akses terendah", f"{n_low} dari {len(ev)}")
    st.dataframe(ev, hide_index=True, width="stretch", column_config={
        "kelurahan": "Kelurahan", "ditemukan": "Ada di data",
        "peringkat_terburuk": "Peringkat (dari terendah)",
        "skor": st.column_config.NumberColumn("Skor akses", format="%.2f"),
        "pct_burden": st.column_config.NumberColumn(f"> {config.BURDEN_MIN} mnt (%)", format="%.1f"),
        "klaster": "Klaster", "akses_rendah": "Klaster akses rendah"})

# --- 5. Sensitivitas -------------------------------------------------------------------------------
with tab5:
    st.markdown("Batas tangkapan E2SFCA diubah menjadi 15, 20, dan 30 menit untuk melihat apakah urutan "
                "prioritas kelurahan berubah. Pembanding adalah 30 menit sesuai proposal.")
    sens = sensitivity(ds)
    tbl = sens["table"]
    st.dataframe(tbl, hide_index=True, width="stretch", column_config={
        "t0": "Batas tangkapan (menit)",
        "gini": st.column_config.NumberColumn("Gini", format="%.3f"),
        "mean_score": st.column_config.NumberColumn("Skor rata-rata", format="%.3f"),
        "spearman": st.column_config.NumberColumn("Korelasi peringkat (Spearman)", format="%.3f"),
        "top_overlap": "Sama di 10 prioritas teratas", "top_n": None})
    st.markdown("**10 kelurahan prioritas pada tiap batas tangkapan**")
    st.dataframe(sens["priority"], width="stretch")
