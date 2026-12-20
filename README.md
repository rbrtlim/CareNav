# CareNav

Sistem pendukung keputusan berbasis kecerdasan buatan untuk memetakan kesenjangan akses puskesmas dan merekomendasikan lokasi layanan baru di Kota Tangerang Selatan.

Proyek AOL Artificial Intelligence · Kelas LH01 · Robert Abraham Lim (2902570185) · Binus University

---

## 1. Apa yang dilakukan aplikasi ini

1. **Mengukur** akses setiap kotak grid 500 m × 500 m ke puskesmas dengan metode E2SFCA, berdasarkan waktu tempuh lewat jaringan jalan dan jumlah penduduk yang berbagi puskesmas yang sama.
2. **Mengelompokkan** kelurahan menurut profil kesenjangannya dengan **K-Means** (AI pertama).
3. **Merekomendasikan** lokasi layanan baru dengan **algoritma genetika** (AI kedua), lalu memeriksa mutu solusinya terhadap solusi optimal yang dihitung secara eksak.

## 2. Halaman aplikasi

| Halaman | Fungsi |
| --- | --- |
| **Beranda** | Kondisi saat ini berdampingan dengan hasil rekomendasi AI: KPI dengan penanda perubahan, dua peta, 10 kelurahan prioritas, sebaran skor, dan insight otomatis |
| **Peta Kesenjangan** | Peta per sel atau per kelurahan untuk empat indikator, detail kelurahan, tabel lengkap, dan kurva Lorenz |
| **Klaster Wilayah** | Hasil K-Means (otomatis atau manual), profil klaster, grafik sebaran, dan pemilihan k dengan silhouette |
| **Simulasi Lokasi** | Algoritma genetika dengan parameter lengkap, peta hasil, tabel lokasi beserta tautan Google Maps, grafik konvergensi, dan perbandingan dengan solusi eksak |
| **Evaluasi Model** | Pengujian sesuai proposal 3.4: akurasi waktu tempuh, mutu optimasi, klasterisasi, validasi eksternal, dan sensitivitas |
| **Metodologi** | Data, rumus, parameter, keterbatasan, dan rujukan |

Pengaturan di sidebar (**batas tangkapan E2SFCA** dan **ambang terlayani**) berlaku untuk semua halaman.

## 3. Menjalankan di komputer sendiri

Prasyarat: Python 3.10 atau lebih baru.

Masuk ke folder proyek (folder hasil ekstrak zip bernama `carenav`, atau folder hasil clone repositori).

```bash
cd carenav
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`.

> **Data contoh.** Selama folder `data/processed/` belum berisi data asli, aplikasi memakai **data contoh sintetis** dari `data/sample/`. Seluruh halaman menampilkan peringatan kuning selama mode ini aktif. Nama kelurahan dan puskesmasnya sengaja berlabel "Contoh". Angkanya **bukan** data Tangerang Selatan dan tidak boleh dikutip di laporan.

## 4. Mengolah data asli Tangerang Selatan

**Cara termudah (tanpa Python di laptop): GitHub Actions.** Setelah kode diunggah ke GitHub, buka tab **Actions**, pilih **Olah data OSM Tangerang Selatan**, lalu klik **Run workflow**. GitHub akan menjalankan pipeline dan menyimpan hasilnya ke `data/processed/`. Setelah itu Streamlit Community Cloud memasang ulang aplikasi secara otomatis dengan data asli. File workflow-nya ada di `.github/workflows/olah-data.yml`.

**Cara di komputer sendiri:** pipeline mengunduh data dari OpenStreetMap (Overpass API), sehingga komputer harus terhubung ke internet.

```bash
pip install -r requirements-pipeline.txt
python -m pipeline.build_data
```

Prosesnya kira-kira 5 sampai 20 menit, tergantung kecepatan internet. Hasilnya tersimpan di `data/processed/`, dan aplikasi otomatis memakai data asli setelah dijalankan ulang.

**Langkah pipeline:**
1. Batas kota, kecamatan, dan kelurahan (OSM `admin_level` 5, 6, 7)
2. Jaringan jalan dengan penyangga 3 km di sekitar kota, beserta kecepatan efektif per kelas jalan
3. Puskesmas dari OSM, termasuk puskesmas kota tetangga di dekat batas
4. Area permukiman (landuse=residential) untuk membagi penduduk (pemetaan dasimetrik)
5. Grid 500 m, lalu matriks waktu tempuh dengan algoritma Dijkstra

**Data tambahan opsional** (letakkan di `data/raw/`, lalu jalankan ulang pipeline):

| File | Kolom | Kegunaan |
| --- | --- | --- |
| `penduduk_kelurahan.csv` | `kelurahan`, `penduduk` | Mengganti estimasi penduduk dengan data per kelurahan |
| `puskesmas.csv` | `name`, `lat`, `lon`, `in_city` | Melengkapi atau mengganti daftar puskesmas dari OSM (misalnya bila kurang dari 35) |
| `kelurahan.geojson` | properti `name`, `kecamatan` | Mengganti batas kelurahan dari OSM |

Tanpa `penduduk_kelurahan.csv`, total penduduk 1.474.311 jiwa (semester I 2025) dibagi ke grid menurut luas area permukiman OSM.

Data contoh bisa dibuat ulang dengan `python -m pipeline.make_sample`.

## 5. Memasang di Streamlit Community Cloud (gratis)

1. Unggah folder proyek ke repositori GitHub. Sertakan folder `data/processed/` bila data asli sudah diolah.
2. Buka https://share.streamlit.io, pilih **Create app**, lalu pilih repositori tersebut.
3. Isi **Main file path** dengan `app.py`, lalu tekan **Deploy**.

Server hanya membaca data hasil olahan, jadi pipeline tidak perlu dijalankan di sana.

## 6. Panduan penggunaan singkat

1. **Beranda.** Tentukan jumlah lokasi baru, dan bila perlu batasi pencarian ke kecamatan tertentu. Tekan **Jalankan Rekomendasi AI**, lalu bandingkan kedua peta dan KPI-nya. **Reset** menghapus hasil.
2. **Peta Kesenjangan.** Pilih tampilan (sel atau kelurahan) dan indikator. Arahkan kursor ke peta untuk melihat detail. Pilih kelurahan di panel kanan untuk melihat peringkat dan puskesmas terdekatnya. Tabel dapat diunduh sebagai CSV.
3. **Klaster Wilayah.** Mode otomatis memilih jumlah klaster terbaik. Mode manual memungkinkan Anda memilih 3 sampai 6 klaster; tekan **Terapkan** setelah mengubahnya.
4. **Simulasi Lokasi.** Atur skenario dan parameter algoritma genetika di **Parameter algoritma genetika**, lalu tekan **Jalankan Optimasi**. Tekan **Hitung solusi eksak** untuk membandingkan hasilnya dengan solusi optimal. Matikan penalti Gini bila ingin perbandingan cakupan yang murni.
5. **Evaluasi Model.**
   - *Akurasi waktu tempuh:* unduh daftar 30 pasangan lokasi, buka setiap tautan Google Maps, isi kolom `menit_rujukan`, lalu unggah kembali.
   - *Mutu optimasi:* tekan **Jalankan uji optimasi**.
   - Tab lainnya dihitung otomatis.

## 7. Struktur kode

```
app.py                 navigasi dan pengaturan global
views/                 satu file per halaman
ui/                    tema, peta (pydeck), cache dan state
core/                  logika dan AI, tanpa Streamlit
  access.py            E2SFCA, Gini, indikator per sel dan kelurahan
  clustering.py        K-Means, silhouette, kestabilan
  optimizer.py         masalah lokasi dan algoritma genetika
  exact.py             MCLP eksak (scipy.optimize.milp / HiGHS)
  scenario.py          satu skenario sebelum-sesudah
  evaluation.py        pengujian proposal 3.4
  insights.py          kalimat insight dari angka
pipeline/              build_data.py (data OSM asli), make_sample.py (data contoh)
tests/                 uji unit (python -m pytest -q)
```

## 8. Pengujian kode

```bash
pip install pytest
python -m pytest -q
```

Terdapat 24 uji unit. Di antaranya: contoh hitung manual E2SFCA, batas nilai Gini, urutan klaster, solusi eksak dibandingkan brute force pada kasus kecil, algoritma genetika yang tidak pernah melampaui solusi optimal, dan perhitungan waktu tempuh pada graf jalan buatan.

## 9. Keterbatasan

- Kecepatan per kelas jalan adalah asumsi. Kalibrasikan dengan uji akurasi waktu tempuh di halaman Evaluasi Model.
- Penduduk dibagi menurut luas area permukiman OSM, yang kelengkapannya berbeda antarwilayah.
- Daftar puskesmas mengikuti Kepwali Tangsel No. 445.4/Kep.287-Huk/2022 (`data/raw/puskesmas_resmi.csv`); lokasi yang belum ada di OSM diperkirakan di titik tengah kelurahan dan ditandai di kolom `lokasi_sumber`.
- Analisis hanya mencakup puskesmas, dan semua puskesmas dianggap berkapasitas sama.
- Rekomendasi bersifat pertimbangan awal dan tidak menggantikan ketentuan Permenkes Nomor 19 Tahun 2024.
