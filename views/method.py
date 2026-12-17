"""Metodologi: sumber data, metode, parameter, keterbatasan, dan rujukan."""
import streamlit as st

from core import config
from core.fmt import num
from ui import theme
from ui.state import get_dataset

ds = get_dataset()
meta = ds.meta

theme.page_header("Metodologi", "Ringkasan data, metode, dan asumsi yang dipakai aplikasi, mengikuti Bab 3 proposal.")
theme.sample_banner(ds)

theme.section("Data")
_pk = ds.puskesmas
_n_in = int(_pk["in_city"].sum())
st.dataframe([
    {"Data": "Daftar puskesmas", "Sumber": "Keputusan Wali Kota Tangsel No. 445.4/Kep.287-Huk/2022 (35 puskesmas)",
     "Keterangan": f"{_n_in} puskesmas di dalam kota + {len(_pk) - _n_in} puskesmas kota tetangga di dekat batas"},
    {"Data": "Lokasi puskesmas", "Sumber": "OpenStreetMap; bila tidak ada, pencarian alamat Nominatim (OpenStreetMap)",
     "Keterangan": "Lokasi yang tidak ditemukan diperkirakan di titik tengah kelurahannya (lihat tabel di bawah)"},
    {"Data": "Jaringan jalan dan area permukiman", "Sumber": "OpenStreetMap (diunduh dengan OSMnx)",
     "Keterangan": "Waktu tempuh dihitung dari panjang ruas dan kecepatan per kelas jalan"},
    {"Data": "Penduduk", "Sumber": meta.get("population_method", "-"),
     "Keterangan": f"Total {num(ds.total_pop)} jiwa; total kota mengacu pada data semester I 2025"},
    {"Data": "Batas kelurahan", "Sumber": "OpenStreetMap (batas administrasi)",
     "Keterangan": f"{ds.cells['kelurahan'].nunique()} kelurahan berpenduduk"},
], hide_index=True, width="stretch")
st.caption(f"Data diolah pada {meta.get('created', '-')}. {meta.get('description', '')}")
if "lokasi_sumber" in _pk.columns:
    _est = _pk[_pk["in_city"] & _pk["lokasi_sumber"].astype(str).str.startswith("perkiraan")]
    with st.expander(f"Sumber lokasi tiap puskesmas ({len(_est)} lokasi perkiraan)"):
        st.dataframe(_pk.loc[_pk["in_city"], ["name", "lokasi_sumber", "lat", "lon"]]
                     .rename(columns={"name": "Puskesmas", "lokasi_sumber": "Sumber lokasi"}),
                     hide_index=True, width="stretch")

theme.section("Metode")
st.markdown("**1. Estimasi sebaran penduduk.** Penduduk dibagikan ke sel grid "
            f"{config.CELL_SIZE_M} m × {config.CELL_SIZE_M} m secara proporsional terhadap luas area "
            "permukiman OpenStreetMap (landuse=residential) di setiap sel (pemetaan dasimetrik).")
st.markdown("**2. Waktu tempuh.** Waktu tempuh terpendek dari pusat sel ke setiap puskesmas dan ke setiap sel lain "
            f"dihitung dengan algoritma Dijkstra pada graf jalan. Waktu di atas {config.TT_CUTOFF_MIN} menit "
            "dianggap tidak terjangkau.")
st.markdown("**3. Skor akses E2SFCA.** Rasio layanan tiap puskesmas dan skor akses tiap sel dihitung dengan:")
st.latex(r"R_j=\frac{S_j}{\sum_{k:\,t_{kj}\le t_0}P_k\,W(t_{kj})}\qquad A_i=\sum_{j:\,t_{ij}\le t_0}R_j\,W(t_{ij})")
w = config.ZONE_WEIGHTS
st.markdown(f"S = kapasitas puskesmas (sama untuk semua), P = penduduk sel, t₀ = batas tangkapan "
            f"({config.CATCHMENT_MIN} menit bawaan), W = bobot zona {num(w[0], 2)}, {num(w[1], 2)}, dan "
            f"{num(w[2], 2)} untuk sepertiga pertama, kedua, dan ketiga dari t₀. Skor ditampilkan per "
            f"{num(config.SCORE_UNIT)} penduduk. Ketimpangan diringkas dengan koefisien Gini berbobot penduduk.")
st.markdown("**4. Klasterisasi K-Means.** Empat fitur per kelurahan (skor akses, persentase penduduk "
            f"> {config.BURDEN_MIN} menit, waktu tempuh rata-rata, kepadatan) distandarkan, lalu dikelompokkan. "
            f"Jumlah klaster {config.K_RANGE[0]}–{config.K_RANGE[1]} dipilih dari silhouette tertinggi.")
st.markdown("**5. Optimasi lokasi dengan algoritma genetika.** Kandidat = sel berpenduduk berjarak "
            f"≥ {num(config.EXCLUDE_RADIUS_KM)} km dari puskesmas. Setiap individu adalah satu kombinasi p kandidat. "
            "Operator: seleksi turnamen, crossover gabungan gen induk, mutasi acak atau ke kandidat terdekat, "
            "dan elitisme. Sepertiga populasi awal diambil secara acak berbobot penduduk yang belum terlayani.")
st.latex(r"\text{kebugaran}=\frac{\text{penduduk terlayani}}{\text{total penduduk}}-\lambda\,(G_{\text{sesudah}}-G_{\text{sebelum}})")
st.markdown("**6. Solusi pembanding.** Masalah yang sama diselesaikan secara eksak sebagai Maximal Covering Location "
            "Problem dengan pemrograman linear bilangan bulat (`scipy.optimize.milp`, solver HiGHS).")

theme.section("Parameter Bawaan")
D = config.GA_DEFAULTS
st.dataframe([
    {"Parameter": "Batas tangkapan E2SFCA", "Nilai": f"{config.CATCHMENT_MIN} menit (dapat diubah di sidebar)"},
    {"Parameter": "Ambang terlayani", "Nilai": f"{config.COVER_MIN} menit (dapat diubah di sidebar)"},
    {"Parameter": "Ambang beban perjalanan", "Nilai": f"{config.BURDEN_MIN} menit"},
    {"Parameter": "Ukuran populasi / generasi GA", "Nilai": f"{D['pop_size']} / {D['generations']}"},
    {"Parameter": "Peluang crossover / mutasi", "Nilai": f"{D['crossover_rate']} / {D['mutation_rate']}"},
    {"Parameter": "Berhenti bila tidak membaik", "Nilai": f"{D['patience']} generasi"},
    {"Parameter": "Bobot penalti Gini (λ)", "Nilai": str(D["gini_penalty"])},
], hide_index=True, width="stretch")

theme.section("Keterbatasan")
st.markdown("- Kelengkapan data OpenStreetMap berbeda antarwilayah.\n"
            "- Data penduduk bersifat estimasi; sebaran di dalam kota mengikuti luas area permukiman OSM.\n"
            "- Sebagian lokasi puskesmas masih perkiraan (titik tengah kelurahan) karena belum ada di OSM.\n"
            "- Analisis hanya mencakup puskesmas, belum termasuk klinik swasta dan praktik dokter mandiri.\n"
            "- Waktu tempuh belum memperhitungkan kemacetan pada jam sibuk.\n"
            "- Rekomendasi bersifat pertimbangan awal dan tidak menggantikan ketentuan perizinan dalam "
            "Permenkes Nomor 19 Tahun 2024.")

theme.section("Rujukan Utama")
st.markdown(
    "- Boeing, G. (2017) 'OSMnx: New methods for acquiring, constructing, analyzing, and visualizing complex "
    "street networks', *Computers, Environment and Urban Systems*, 65, pp. 126–139.\n"
    "- Faqih, B. et al. (2026) 'Spatial equity analysis of public facilities in South Tangerang City', "
    "*Jurnal Teknik Sipil dan Lingkungan*, 11(1), pp. 33–42.\n"
    "- McGrail, M.R. (2012) 'Spatial accessibility of primary health care utilising the two step floating "
    "catchment area method: an assessment of recent improvements', *International Journal of Health Geographics*, "
    "11, 50.\n"
    "- Salami, A., Afshar-Nadjafi, B. and Amiri, M. (2023) 'A two-stage optimization approach for healthcare "
    "facility location-allocation problems with service delivering based on genetic algorithm', *International "
    "Journal of Public Health*, 68, 1605015.\n"
    "- Zhang, J. et al. (2021) 'Assessing spatial accessibility to primary health care services in Beijing, China', "
    "*International Journal of Environmental Research and Public Health*, 18(24), 13182.")

st.divider()
st.caption("AksesKota Tangsel · AOL Artificial Intelligence · Kelas LH01 · Robert Abraham Lim (2902570185) · "
           "Binus University")
