"""Pipeline data asli Kota Tangerang Selatan dari OpenStreetMap.

Langkah (proposal 3.2 dan 3.3 a-b):
  1. Batas kota, kecamatan, dan kelurahan (OSM admin_level 5, 6, 7)
  2. Jaringan jalan kendaraan dalam radius penyangga 3 km di sekitar kota
  3. Lokasi puskesmas (fasilitas kesehatan OSM bernama "Puskesmas"), termasuk kota tetangga dekat batas
  4. Jejak bangunan untuk pemetaan dasimetrik penduduk
  5. Grid 500 m, estimasi penduduk per sel
  6. Matriks waktu tempuh sel -> puskesmas dan sel -> sel (Dijkstra)

Jalankan (perlu akses ke overpass-api.de):
    pip install -r requirements-pipeline.txt
    python -m pipeline.build_data

Berkas opsional di data/raw/ untuk mengganti data OSM:
    penduduk_kelurahan.csv   kolom: kelurahan, penduduk
    puskesmas.csv            kolom: name, lat, lon, in_city (true/false)
    kelurahan.geojson        properti: name, kecamatan
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import box, mapping
from shapely.ops import unary_union

from core import config
from core.data import save_dataset

RAW = config.DATA_DIR / "raw"
CITY_NAME = "Tangerang Selatan"
BBOX = (106.60, -6.40, 106.82, -6.19)      # (barat, selatan, timur, utara), sedikit lebih luas dari kota
UTM = "EPSG:32748"                          # UTM zona 48S
BUFFER_M = 3000                             # penyangga untuk jalan dan puskesmas kota tetangga

# Kecepatan efektif per kelas jalan (km/jam). Sengaja lebih rendah dari batas kecepatan resmi
# untuk mencerminkan kondisi lalu lintas perkotaan; dikalibrasi lewat uji waktu tempuh (proposal 3.4).
SPEEDS = {"motorway": 55, "motorway_link": 35, "trunk": 35, "trunk_link": 25, "primary": 28, "primary_link": 22,
          "secondary": 24, "secondary_link": 20, "tertiary": 20, "tertiary_link": 18, "unclassified": 16,
          "residential": 15, "living_street": 10, "service": 10, "road": 15}
DEFAULT_SPEED = 15
CONNECTOR_KPH = 12        # dari titik pusat sel / puskesmas ke simpul jalan terdekat


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# 1. Batas administrasi --------------------------------------------------------------------------------
def load_boundaries() -> tuple[gpd.GeoSeries, gpd.GeoDataFrame]:
    """Mengembalikan (poligon kota dalam UTM, GeoDataFrame kelurahan dalam UTM dengan kolom name, kecamatan)."""
    import osmnx as ox

    adm = ox.features.features_from_bbox(BBOX, tags={"boundary": "administrative", "admin_level": ["5", "6", "7"]})
    adm = adm[adm.geometry.type.isin(["Polygon", "MultiPolygon"])].copy()
    adm["admin_level"] = adm["admin_level"].astype(str)
    city = adm[(adm["admin_level"] == "5") & adm["name"].str.contains(CITY_NAME, case=False, na=False)]
    if city.empty:
        raise RuntimeError("Batas Kota Tangerang Selatan (admin_level 5) tidak ditemukan di OSM.")
    city_geom = gpd.GeoSeries([unary_union(city.geometry)], crs="EPSG:4326").to_crs(UTM)

    if (RAW / "kelurahan.geojson").exists():
        kel = gpd.read_file(RAW / "kelurahan.geojson").to_crs(UTM)
        log(f"Memakai batas kelurahan dari data/raw/kelurahan.geojson ({len(kel)} kelurahan)")
        return city_geom, kel[["name", "kecamatan", "geometry"]]

    adm = adm.to_crs(UTM)
    inside = adm.representative_point().within(city_geom.iloc[0].buffer(50))
    kec = adm[(adm["admin_level"] == "6") & inside][["name", "geometry"]].rename(columns={"name": "kecamatan"})
    kel = adm[(adm["admin_level"] == "7") & inside][["name", "geometry"]].copy()
    if kel.empty:
        raise RuntimeError("Batas kelurahan (admin_level 7) tidak ditemukan. Sediakan data/raw/kelurahan.geojson.")
    pts = kel.copy()
    pts["geometry"] = kel.representative_point()
    joined = gpd.sjoin(pts, kec, how="left", predicate="within")
    kel["kecamatan"] = joined.groupby(level=0)["kecamatan"].first().reindex(kel.index).fillna("Tidak diketahui")
    kel["name"] = kel["name"].str.replace(r"^(Kelurahan|Desa)\s+", "", regex=True).str.strip()
    kel = kel.dissolve(by=["name", "kecamatan"], as_index=False)
    log(f"Batas: 1 kota, {kec.shape[0]} kecamatan, {len(kel)} kelurahan")
    return city_geom, kel[["name", "kecamatan", "geometry"]]


# 2. Jaringan jalan -------------------------------------------------------------------------------------
def set_travel_times(G: nx.MultiDiGraph) -> nx.MultiDiGraph:
    for _, _, d in G.edges(data=True):
        hw = d.get("highway", "road")
        hw = hw[0] if isinstance(hw, list) else hw
        kph = SPEEDS.get(hw, DEFAULT_SPEED)
        d["speed_kph"] = kph
        d["travel_time"] = d["length"] / (kph / 3.6)
    return G


def load_road_graph(city_geom_utm: gpd.GeoSeries) -> nx.MultiDiGraph:
    import osmnx as ox

    area = city_geom_utm.buffer(BUFFER_M).to_crs("EPSG:4326").iloc[0]
    G = ox.graph.graph_from_polygon(area, network_type="drive", simplify=True, truncate_by_edge=True)
    G = ox.truncate.largest_component(G, strongly=True)
    G = ox.projection.project_graph(G, to_crs=UTM)
    G = set_travel_times(G)
    log(f"Graf jalan: {G.number_of_nodes():,} simpul, {G.number_of_edges():,} ruas")
    return G


# 3. Puskesmas ------------------------------------------------------------------------------------------
PKM_RE = re.compile(r"\bpuskesmas\b|\bpkm\b", re.IGNORECASE)


def load_puskesmas(city_geom_utm: gpd.GeoSeries) -> gpd.GeoDataFrame:
    if (RAW / "puskesmas.csv").exists():
        df = pd.read_csv(RAW / "puskesmas.csv")
        g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs="EPSG:4326").to_crs(UTM)
        g["in_city"] = g["in_city"].astype(str).str.lower().isin(["true", "1", "ya", "yes"])
        log(f"Memakai data/raw/puskesmas.csv ({len(g)} puskesmas)")
        return g[["name", "in_city", "geometry"]]

    import osmnx as ox

    area = city_geom_utm.buffer(BUFFER_M).to_crs("EPSG:4326").iloc[0]
    f = ox.features.features_from_polygon(area, tags={"amenity": ["clinic", "doctors", "hospital"],
                                                      "healthcare": ["centre", "clinic", "doctor"]})
    f = f[f["name"].fillna("").str.contains(PKM_RE)].to_crs(UTM).copy()
    f["geometry"] = f.geometry.representative_point()
    f["name"] = f["name"].str.strip()
    # hapus duplikat: nama sama atau titik berjarak < 100 m
    keep, seen = [], []
    for idx, row in f.iterrows():
        if any(row.geometry.distance(p) < 100 for p in seen):
            continue
        seen.append(row.geometry)
        keep.append(idx)
    f = f.loc[keep]
    f["in_city"] = f.geometry.within(city_geom_utm.iloc[0])
    log(f"Puskesmas OSM: {int(f['in_city'].sum())} di dalam kota, {int((~f['in_city']).sum())} di kota tetangga")
    if f["in_city"].sum() < 35:
        log("PERINGATAN: kurang dari 35 puskesmas ditemukan di OSM. Lengkapi lewat data/raw/puskesmas.csv.")
    return gpd.GeoDataFrame(f[["name", "in_city", "geometry"]], crs=UTM)


# 4-5. Bangunan, grid, penduduk ---------------------------------------------------------------------------
def load_buildings(city_geom_utm: gpd.GeoSeries) -> gpd.GeoDataFrame:
    import osmnx as ox

    area = city_geom_utm.to_crs("EPSG:4326").iloc[0]
    b = ox.features.features_from_polygon(area, tags={"building": True})
    b = b[b.geometry.type.isin(["Polygon", "MultiPolygon"])].to_crs(UTM)
    out = gpd.GeoDataFrame({"area_m2": b.geometry.area.values}, geometry=b.geometry.centroid.values, crs=UTM)
    log(f"Bangunan: {len(out):,} jejak, total {out['area_m2'].sum() / 1e6:,.1f} km²")
    return out


def make_grid(city_geom_utm: gpd.GeoSeries, size: float = config.CELL_SIZE_M) -> gpd.GeoDataFrame:
    """Grid persegi; sel dipertahankan bila titik pusatnya berada di dalam kota."""
    minx, miny, maxx, maxy = city_geom_utm.total_bounds
    xs = np.arange(minx, maxx, size)
    ys = np.arange(miny, maxy, size)
    polys = [box(x, y, x + size, y + size) for x in xs for y in ys]
    grid = gpd.GeoDataFrame(geometry=polys, crs=city_geom_utm.crs)
    grid = grid[grid.centroid.within(city_geom_utm.iloc[0])].reset_index(drop=True)
    return grid


def assign_population(grid: gpd.GeoDataFrame, kel: gpd.GeoDataFrame, buildings: gpd.GeoDataFrame,
                      pop_table: pd.DataFrame | None, total_pop: float) -> gpd.GeoDataFrame:
    """Pemetaan dasimetrik: penduduk dibagikan menurut luas bangunan di setiap sel."""
    g = grid.copy()
    cent = g.copy()
    cent["geometry"] = g.centroid
    j = gpd.sjoin(cent, kel[["name", "kecamatan", "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated()]
    missing = j["name"].isna()
    if missing.any():  # sel di tepi: ambil kelurahan terdekat
        near = gpd.sjoin_nearest(cent[missing], kel[["name", "kecamatan", "geometry"]], how="left")
        near = near[~near.index.duplicated()]
        j.loc[missing, ["name", "kecamatan"]] = near[["name", "kecamatan"]].values
    g["kelurahan"], g["kecamatan"] = j["name"].values, j["kecamatan"].values

    bj = gpd.sjoin(buildings, g[["geometry"]], how="inner", predicate="within")
    g["building_m2"] = bj.groupby("index_right")["area_m2"].sum().reindex(g.index).fillna(0).values

    if pop_table is not None:
        pt = pop_table.copy()
        pt["kelurahan"] = pt["kelurahan"].str.strip().str.lower()
        target = dict(zip(pt["kelurahan"], pt["penduduk"].astype(float)))
        g["pop"] = 0.0
        for name, idx in g.groupby("kelurahan").groups.items():
            share = g.loc[idx, "building_m2"]
            tot = target.get(str(name).lower())
            if tot is None or share.sum() == 0:
                continue
            g.loc[idx, "pop"] = share / share.sum() * tot
        unmatched = set(g["kelurahan"].str.lower()) - set(target)
        if unmatched:
            log(f"PERINGATAN: {len(unmatched)} kelurahan tidak ada di penduduk_kelurahan.csv: "
                f"{', '.join(sorted(unmatched)[:8])}…")
    else:
        g["pop"] = g["building_m2"] / g["building_m2"].sum() * total_pop
    g["pop"] = g["pop"].round()
    return g[g["pop"] > 0].reset_index(drop=True)


# 6. Waktu tempuh ----------------------------------------------------------------------------------------
def travel_time_matrices(G: nx.MultiDiGraph, origins_xy: np.ndarray, pkm_xy: np.ndarray,
                         cutoff_min: float = config.TT_CUTOFF_MIN) -> tuple[np.ndarray, np.ndarray]:
    """tt_pkm (n x m) dan tt_cell (n x n) dalam menit; inf bila melebihi batas."""
    import osmnx as ox

    o_nodes, o_dist = ox.distance.nearest_nodes(G, origins_xy[:, 0], origins_xy[:, 1], return_dist=True)
    p_nodes, p_dist = ox.distance.nearest_nodes(G, pkm_xy[:, 0], pkm_xy[:, 1], return_dist=True)
    o_conn = np.asarray(o_dist) / (CONNECTOR_KPH / 3.6) / 60
    p_conn = np.asarray(p_dist) / (CONNECTOR_KPH / 3.6) / 60
    return _matrices_from_nodes(G, np.asarray(o_nodes), o_conn, np.asarray(p_nodes), p_conn, cutoff_min)


def _matrices_from_nodes(G, o_nodes, o_conn, p_nodes, p_conn, cutoff_min):
    n, m = len(o_nodes), len(p_nodes)
    tt_pkm = np.full((n, m), np.inf, dtype=np.float32)
    tt_cell = np.full((n, n), np.inf, dtype=np.float32)
    cache: dict = {}
    t_start = time.time()
    for i, src in enumerate(o_nodes):
        if src not in cache:
            secs = nx.single_source_dijkstra_path_length(G, src, cutoff=cutoff_min * 60, weight="travel_time")
            cache = {src: secs}  # cukup simpan satu; sel yang berurutan sering berbagi simpul
        secs = cache[src]
        base = o_conn[i]
        for j, dst in enumerate(p_nodes):
            s = secs.get(dst)
            if s is not None:
                tt_pkm[i, j] = base + s / 60 + p_conn[j]
        for k, dst in enumerate(o_nodes):
            s = secs.get(dst)
            if s is not None:
                tt_cell[i, k] = base + s / 60 + o_conn[k]
        if (i + 1) % 100 == 0:
            log(f"  waktu tempuh {i + 1}/{n} sel ({time.time() - t_start:.0f} detik)")
    np.fill_diagonal(tt_cell, np.minimum(np.diag(tt_cell), 2 * o_conn + 1))
    tt_pkm[tt_pkm > cutoff_min] = np.inf
    tt_cell[tt_cell > cutoff_min] = np.inf
    return tt_pkm, tt_cell


# Utama --------------------------------------------------------------------------------------------------
def build(out_dir: Path = config.PROCESSED_DIR, total_pop: float = config.TOTAL_POPULATION) -> None:
    t0 = time.time()
    city, kel = load_boundaries()
    G = load_road_graph(city)
    pkm = load_puskesmas(city)
    buildings = load_buildings(city)

    pop_table = None
    if (RAW / "penduduk_kelurahan.csv").exists():
        pop_table = pd.read_csv(RAW / "penduduk_kelurahan.csv")
        total_pop = float(pop_table["penduduk"].sum())
        log(f"Memakai data/raw/penduduk_kelurahan.csv (total {total_pop:,.0f} jiwa)")
    grid = assign_population(make_grid(city), kel, buildings, pop_table, total_pop)
    log(f"Grid: {len(grid)} sel berpenduduk, total {grid['pop'].sum():,.0f} jiwa")

    cxy = np.column_stack([grid.centroid.x, grid.centroid.y])
    pxy = np.column_stack([pkm.geometry.x, pkm.geometry.y])
    log("Menghitung matriks waktu tempuh…")
    tt_pkm, tt_cell = travel_time_matrices(G, cxy, pxy)

    grid_ll = grid.to_crs("EPSG:4326")
    cent_ll = grid.centroid.to_crs("EPSG:4326")
    cells = pd.DataFrame({
        "cell_id": range(len(grid)), "lon": cent_ll.x.round(6), "lat": cent_ll.y.round(6),
        "kelurahan": grid["kelurahan"].values, "kecamatan": grid["kecamatan"].values,
        "pop": grid["pop"].values, "building_m2": grid["building_m2"].round().values,
        "polygon": [[[round(x, 6), round(y, 6)] for x, y in g.exterior.coords] for g in grid_ll.geometry],
    })
    pkm_ll = pkm.to_crs("EPSG:4326")
    puskesmas = pd.DataFrame({"pkm_id": range(len(pkm)), "name": pkm["name"].values,
                              "lon": pkm_ll.geometry.x.round(6).values, "lat": pkm_ll.geometry.y.round(6).values,
                              "capacity": 1.0, "in_city": pkm["in_city"].values})

    kel_ll = kel.to_crs("EPSG:4326")
    kel_area = kel.geometry.area / 1e6
    geo = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": mapping(g.simplify(0.00005)),
         "properties": {"name": n, "kecamatan": k, "area_km2": round(float(a), 3)}}
        for g, n, k, a in zip(kel_ll.geometry, kel_ll["name"], kel_ll["kecamatan"], kel_area)
        if n in set(cells["kelurahan"])]}

    meta = {
        "source": "osm",
        "description": "Data OpenStreetMap Kota Tangerang Selatan; penduduk hasil estimasi dasimetrik.",
        "created": time.strftime("%Y-%m-%d"),
        "cell_size_m": config.CELL_SIZE_M, "tt_cutoff_min": config.TT_CUTOFF_MIN,
        "population_method": ("Data penduduk per kelurahan dibagi menurut luas bangunan" if pop_table is not None
                              else f"Total {total_pop:,.0f} jiwa dibagi menurut luas bangunan OSM"),
        "speeds_kph": SPEEDS, "n_cells": int(len(cells)), "n_puskesmas": int(len(puskesmas)),
        "runtime_s": round(time.time() - t0, 1),
    }
    save_dataset(out_dir, cells, puskesmas, geo, tt_pkm, tt_cell, meta)
    log(f"Selesai dalam {time.time() - t0:.0f} detik. Data tersimpan di {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(config.PROCESSED_DIR), help="Folder keluaran")
    args = ap.parse_args()
    build(Path(args.out))
