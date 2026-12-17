"""Memuat data olahan yang dihasilkan pipeline.

Format folder data (data/processed atau data/sample):
    cells.parquet        satu baris per sel grid berpenduduk
    puskesmas.csv        satu baris per puskesmas (termasuk kota tetangga di dekat batas)
    kelurahan.geojson    batas kelurahan
    travel_times.npz     tt_pkm (sel x puskesmas) dan tt_cell (sel asal x sel tujuan), menit
    meta.json            sumber data, tanggal, dan parameter pipeline
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


@dataclass
class Dataset:
    cells: pd.DataFrame          # cell_id, lon, lat, kelurahan, kecamatan, pop, building_m2, polygon
    puskesmas: pd.DataFrame      # pkm_id, name, lon, lat, capacity, in_city
    kelurahan_geo: dict          # GeoJSON FeatureCollection
    kelurahan: pd.DataFrame      # name, kecamatan, area_km2
    tt_pkm: np.ndarray           # (n_cells, n_pkm) menit, inf bila > cutoff
    tt_cell: np.ndarray          # (n_cells, n_cells) menit dari sel baris ke sel kolom
    meta: dict = field(default_factory=dict)

    @property
    def n_cells(self) -> int:
        return len(self.cells)

    @property
    def is_sample(self) -> bool:
        return self.meta.get("source") == "sample"

    @property
    def total_pop(self) -> float:
        return float(self.cells["pop"].sum())


REQUIRED_FILES = ["cells.parquet", "puskesmas.csv", "kelurahan.geojson", "travel_times.npz", "meta.json"]


def data_dir_ready(path: Path) -> bool:
    return all((path / f).exists() for f in REQUIRED_FILES)


def active_data_dir() -> Path:
    """Data asli dipakai bila tersedia; jika tidak, data contoh."""
    if data_dir_ready(config.PROCESSED_DIR):
        return config.PROCESSED_DIR
    return config.SAMPLE_DIR


def load_dataset(path: Path | None = None) -> Dataset:
    path = Path(path) if path else active_data_dir()
    if not data_dir_ready(path):
        missing = [f for f in REQUIRED_FILES if not (path / f).exists()]
        raise FileNotFoundError(f"Data belum lengkap di {path}: {', '.join(missing)}")

    cells = pd.read_parquet(path / "cells.parquet").reset_index(drop=True)
    cells["polygon"] = cells["polygon"].apply(json.loads)
    pkm = pd.read_csv(path / "puskesmas.csv").reset_index(drop=True)
    with open(path / "kelurahan.geojson", encoding="utf-8") as f:
        geo = json.load(f)
    kel = pd.DataFrame([f["properties"] for f in geo["features"]])
    tt = np.load(path / "travel_times.npz")
    with open(path / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)

    ds = Dataset(cells=cells, puskesmas=pkm, kelurahan_geo=geo, kelurahan=kel,
                 tt_pkm=tt["tt_pkm"].astype(np.float32), tt_cell=tt["tt_cell"].astype(np.float32),
                 meta=meta)
    _validate(ds)
    return ds


def _validate(ds: Dataset) -> None:
    n, m = ds.n_cells, len(ds.puskesmas)
    if ds.tt_pkm.shape != (n, m):
        raise ValueError(f"tt_pkm berukuran {ds.tt_pkm.shape}, seharusnya {(n, m)}")
    if ds.tt_cell.shape != (n, n):
        raise ValueError(f"tt_cell berukuran {ds.tt_cell.shape}, seharusnya {(n, n)}")
    for col in ["cell_id", "lon", "lat", "kelurahan", "kecamatan", "pop", "polygon"]:
        if col not in ds.cells.columns:
            raise ValueError(f"Kolom {col} tidak ada di cells.parquet")
    for col in ["pkm_id", "name", "lon", "lat", "capacity", "in_city"]:
        if col not in ds.puskesmas.columns:
            raise ValueError(f"Kolom {col} tidak ada di puskesmas.csv")


def save_dataset(path: Path, cells: pd.DataFrame, puskesmas: pd.DataFrame, kelurahan_geo: dict,
                 tt_pkm: np.ndarray, tt_cell: np.ndarray, meta: dict) -> None:
    """Dipakai oleh pipeline dan generator data contoh agar formatnya selalu sama."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    out = cells.copy()
    out["polygon"] = out["polygon"].apply(json.dumps)
    out.to_parquet(path / "cells.parquet", index=False)
    puskesmas.to_csv(path / "puskesmas.csv", index=False)
    with open(path / "kelurahan.geojson", "w", encoding="utf-8") as f:
        json.dump(kelurahan_geo, f)
    np.savez_compressed(path / "travel_times.npz", tt_pkm=tt_pkm.astype(np.float32),
                        tt_cell=tt_cell.astype(np.float32))
    with open(path / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def haversine_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))
