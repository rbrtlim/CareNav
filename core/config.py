"""Konstanta dan parameter bawaan CareNav.

Semua angka di sini berasal dari proposal (Bab 3.3 dan 3.4) atau merupakan
parameter teknis yang dapat diubah pengguna di aplikasi.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"   # hasil pipeline dari data OpenStreetMap asli
SAMPLE_DIR = DATA_DIR / "sample"         # data contoh sintetis untuk pengembangan

# Penduduk Kota Tangerang Selatan semester I 2025 (Bappelitbangda, dikutip Republika 2026).
# Dipakai sebagai total ketika data penduduk per kelurahan tidak tersedia.
TOTAL_POPULATION = 1_474_311

# Grid analisis (proposal 3.2: grid 500 m x 500 m)
CELL_SIZE_M = 500

# E2SFCA (proposal 3.3c): batas tangkapan 30 menit, tiga zona dengan bobot menurun.
CATCHMENT_MIN = 30
ZONE_WEIGHTS = (1.00, 0.68, 0.22)

# Batas waktu tempuh yang dihitung pipeline. Di atas batas ini dianggap "tidak terjangkau".
TT_CUTOFF_MIN = 45

# Indikator (proposal 3.3d dan 3.3e)
BURDEN_MIN = 20          # beban perjalanan: waktu tempuh ke puskesmas terdekat > 20 menit
COVER_MIN = 15           # terlayani: waktu tempuh ke layanan terdekat <= 15 menit
EXCLUDE_RADIUS_KM = 1.0  # kandidat lokasi baru tidak boleh dalam 1 km dari puskesmas lama

# Klasterisasi (proposal 3.3d)
K_RANGE = (3, 6)
STABILITY_SEEDS = 10

# Algoritma genetika
GA_DEFAULTS = dict(pop_size=60, generations=150, tournament=3, crossover_rate=0.9,
                   mutation_rate=0.3, elite=2, patience=40, gini_penalty=0.5, seed=42)

# Kelurahan temuan Faqih et al. (2026) untuk validasi eksternal (proposal 3.4)
EXTERNAL_KELURAHAN = ["Pakulonan", "Pondok Cabe Udik", "Keranggan", "Pakujaya"]
# Ejaan lain untuk nama yang sama: Faqih et al. menulis "Keranggan", OpenStreetMap menulis "Kranggan".
KELURAHAN_ALIASES = {"keranggan": "kranggan"}

SCORE_UNIT = 10_000  # skor akses dinyatakan per 10.000 penduduk
