"""Membuat DATA CONTOH sintetis untuk pengembangan dan pengujian aplikasi.

Data ini BUKAN data Tangerang Selatan. Nama kelurahan dan puskesmas sengaja dibuat
"Contoh" agar tidak tertukar dengan data asli. Aplikasi menampilkan peringatan
selama data contoh dipakai.

Jalankan:  python -m pipeline.make_sample
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from shapely.geometry import Point, Polygon, box, mapping
from shapely.ops import unary_union
from sklearn.cluster import KMeans

from core import config
from core.data import haversine_km, save_dataset

CENTER = (106.700, -6.295)
SEED = 7


def _city_polygon(rng: np.random.Generator) -> Polygon:
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    radius_km = 6.2 + 1.1 * np.sin(3 * angles) + 0.6 * np.cos(5 * angles + 1) + rng.normal(0, 0.25, 48)
    lat0 = CENTER[1]
    pts = [(CENTER[0] + r * np.cos(a) / (111.32 * np.cos(np.radians(lat0))),
            CENTER[1] + r * np.sin(a) / 110.574) for a, r in zip(angles, radius_km)]
    return Polygon(pts)


def build(out_dir=config.SAMPLE_DIR) -> None:
    rng = np.random.default_rng(SEED)
    city = _city_polygon(rng)
    lat0 = CENTER[1]
    dlat = (config.CELL_SIZE_M / 1000) / 110.574
    dlon = (config.CELL_SIZE_M / 1000) / (111.32 * np.cos(np.radians(lat0)))

    minx, miny, maxx, maxy = city.bounds
    rows = []
    for lon in np.arange(minx + dlon / 2, maxx, dlon):
        for lat in np.arange(miny + dlat / 2, maxy, dlat):
            if city.contains(Point(lon, lat)):
                rows.append((lon, lat))
    cells = pd.DataFrame(rows, columns=["lon", "lat"])

    # Kepadatan bangunan sintetis: beberapa pusat kota + derau; sebagian sel kosong.
    centers = [(106.690, -6.285, 1.0), (106.735, -6.315, 0.8), (106.665, -6.320, 0.55),
               (106.720, -6.255, 0.6)]
    dens = np.zeros(len(cells))
    for cx, cy, wt in centers:
        d = haversine_km(cells.lon.values, cells.lat.values, cx, cy)
        dens += wt * np.exp(-(d / 2.6) ** 2)
    dens = dens + rng.gamma(2.0, 0.06, len(cells))
    dens[rng.random(len(cells)) < 0.07] = 0.0
    cells["building_m2"] = (dens / dens.max() * 90_000).round()
    cells = cells[cells["building_m2"] > 0].reset_index(drop=True)
    cells["pop"] = (cells["building_m2"] / cells["building_m2"].sum() * config.TOTAL_POPULATION).round()

    # Kelurahan (Voronoi atas sel) dan kecamatan (pengelompokan pusat kelurahan)
    n_kel = 40
    seeds_idx = rng.choice(len(cells), n_kel, replace=False)
    seeds = cells.loc[seeds_idx, ["lon", "lat"]].to_numpy()
    d = haversine_km(cells.lon.values[:, None], cells.lat.values[:, None], seeds[None, :, 0], seeds[None, :, 1])
    cells["kel_idx"] = d.argmin(axis=1)
    kec_labels = KMeans(7, n_init=10, random_state=SEED).fit_predict(seeds)
    kec_names = [f"Kecamatan Contoh {chr(65 + i)}" for i in range(7)]
    kel_names = [f"Kelurahan Contoh {i + 1:02d}" for i in range(n_kel)]
    cells["kelurahan"] = [kel_names[i] for i in cells["kel_idx"]]
    cells["kecamatan"] = [kec_names[kec_labels[i]] for i in cells["kel_idx"]]

    cells["polygon"] = [[[lo - dlon / 2, la - dlat / 2], [lo + dlon / 2, la - dlat / 2],
                         [lo + dlon / 2, la + dlat / 2], [lo - dlon / 2, la + dlat / 2]]
                        for lo, la in zip(cells.lon, cells.lat)]
    cells.insert(0, "cell_id", range(len(cells)))

    features = []
    for i, name in enumerate(kel_names):
        sub = cells[cells.kel_idx == i]
        if sub.empty:
            continue
        geom = unary_union([box(lo - dlon / 2, la - dlat / 2, lo + dlon / 2, la + dlat / 2)
                            for lo, la in zip(sub.lon, sub.lat)])
        area_km2 = len(sub) * (config.CELL_SIZE_M / 1000) ** 2
        features.append({"type": "Feature", "geometry": mapping(geom),
                         "properties": {"name": name, "kecamatan": sub.kecamatan.iloc[0],
                                        "area_km2": round(area_km2, 2)}})
    geo = {"type": "FeatureCollection", "features": features}
    cells = cells.drop(columns="kel_idx")

    # Puskesmas: 35 di dalam kota, cenderung di wilayah padat; 4 di kota tetangga dekat batas.
    p = cells["pop"].to_numpy() ** 3.0
    idx = rng.choice(len(cells), 35, replace=False, p=p / p.sum())
    pkm_in = cells.loc[idx, ["lon", "lat"]].to_numpy() + rng.normal(0, 0.0012, (35, 2))
    outside = []
    for a in np.linspace(0.3, 2 * np.pi + 0.3, 4, endpoint=False):
        r = 0.068
        outside.append((CENTER[0] + r * np.cos(a), CENTER[1] + r * 0.95 * np.sin(a)))
    pkm_xy = np.vstack([pkm_in, np.array(outside)])
    pkm = pd.DataFrame({
        "pkm_id": range(len(pkm_xy)),
        "name": [f"Puskesmas Contoh {i + 1:02d}" for i in range(35)] +
                [f"Puskesmas Tetangga Contoh {i + 1}" for i in range(4)],
        "lon": pkm_xy[:, 0].round(6), "lat": pkm_xy[:, 1].round(6),
        "capacity": 1.0, "in_city": [True] * 35 + [False] * 4,
    })

    # Waktu tempuh sintetis: jarak jalan ~1,35 x garis lurus, kecepatan lebih rendah di wilayah padat.
    dens_norm = (cells["building_m2"] / cells["building_m2"].max()).to_numpy()
    speed_cell = 17 - 7 * dens_norm  # km/jam, termasuk kemacetan dan waktu akses

    def travel(lon_o, lat_o, spd_o, lon_d, lat_d, spd_d):
        dist = haversine_km(lon_o, lat_o, lon_d, lat_d) * 1.35
        spd = (spd_o + spd_d) / 2
        return dist / spd * 60 + 4.0

    lon, lat = cells.lon.to_numpy(), cells.lat.to_numpy()
    pkm_near = np.array([speed_cell[np.argmin(haversine_km(lon, lat, x, y))] for x, y in pkm_xy])
    tt_pkm = travel(lon[:, None], lat[:, None], speed_cell[:, None], pkm_xy[None, :, 0], pkm_xy[None, :, 1],
                    pkm_near[None, :])
    tt_pkm *= rng.lognormal(0, 0.08, tt_pkm.shape)
    tt_cell = travel(lon[:, None], lat[:, None], speed_cell[:, None], lon[None, :], lat[None, :],
                     speed_cell[None, :])
    tt_cell *= rng.lognormal(0, 0.08, tt_cell.shape)
    np.fill_diagonal(tt_cell, 2.0)
    tt_pkm[tt_pkm > config.TT_CUTOFF_MIN] = np.inf
    tt_cell[tt_cell > config.TT_CUTOFF_MIN] = np.inf

    meta = {
        "source": "sample",
        "description": "DATA CONTOH sintetis untuk pengembangan. Bukan data Tangerang Selatan.",
        "created": pd.Timestamp.now().strftime("%Y-%m-%d"),
        "cell_size_m": config.CELL_SIZE_M,
        "tt_cutoff_min": config.TT_CUTOFF_MIN,
        "population_method": "Total penduduk dibagi menurut luas bangunan sintetis",
        "n_cells": int(len(cells)), "n_puskesmas": int(len(pkm)),
    }
    save_dataset(out_dir, cells, pkm, geo, tt_pkm, tt_cell, meta)
    print(f"Data contoh tersimpan di {out_dir}: {len(cells)} sel, {len(features)} kelurahan, "
          f"{len(pkm)} puskesmas")


if __name__ == "__main__":
    build()
