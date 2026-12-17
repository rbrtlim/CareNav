"""Pipeline data asli Kota Tangerang Selatan dari OpenStreetMap.

Langkah (proposal 3.2 dan 3.3 a-b):
  1. Batas kota, kecamatan, dan kelurahan (OSM admin_level 5, 6, 7)
  2. Jaringan jalan kendaraan dalam radius penyangga 3 km di sekitar kota
  3. Lokasi puskesmas (fasilitas kesehatan OSM bernama "Puskesmas"), termasuk kota tetangga dekat batas
  4. Area permukiman (landuse=residential) untuk pemetaan dasimetrik penduduk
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

import requests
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
OVERPASS_HEADERS = {"User-Agent": "AksesKota-Tangsel/1.0 (proyek mahasiswa Binus University)", "Accept": "*/*"}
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


OVERPASS_MIRRORS = [
    "https://overpass-api.de/api",
    "https://overpass.private.coffee/api",
    "https://overpass.kumi.systems/api",
    "https://maps.mail.ru/osm/tools/overpass/api",
]
OVERPASS_URL = OVERPASS_MIRRORS[0]


def _use_mirror(url: str) -> None:
    import osmnx as ox

    global OVERPASS_URL
    OVERPASS_URL = url
    ox.settings.overpass_url = url
    # Halaman /status hanya ada di server utama; di server cermin pemeriksaan itu dimatikan.
    ox.settings.overpass_rate_limit = url == OVERPASS_MIRRORS[0]


def configure_osmnx() -> None:
    """Pengaturan Overpass: pilih server Overpass pertama yang menjawab."""
    import osmnx as ox

    # Batas waktu lebih panjang; ukuran kueri tetap bawaan OSMnx agar tidak terpecah menjadi puluhan kueri kecil.
    ox.settings.requests_timeout = 600
    ox.settings.use_cache = True
    ox.settings.log_console = False
    for url in OVERPASS_MIRRORS:
        try:
            r = requests.post(url + "/interpreter", data={"data": "[out:json][timeout:25];node(1);out;"},
                              headers=OVERPASS_HEADERS, timeout=60)
            if r.ok and '"elements"' in r.text:
                _use_mirror(url)
                log(f"Server Overpass: {url}")
                return
            log(f"Server {url} menjawab {r.status_code} tanpa data; coba server lain")
        except requests.RequestException as e:
            log(f"Server {url} tidak dapat dihubungi ({type(e).__name__}); coba server lain")
    _use_mirror(OVERPASS_MIRRORS[0])


def osm_call(fn, *args, **kwargs):
    """Jalankan unduhan OSMnx; bila server gagal, ulangi di server Overpass lain (dua putaran)."""
    from osmnx import _errors as oxe

    retryable = (requests.RequestException, ConnectionError, TimeoutError,
                 oxe.InsufficientResponseError, oxe.ResponseStatusCodeError)
    start = OVERPASS_MIRRORS.index(OVERPASS_URL) if OVERPASS_URL in OVERPASS_MIRRORS else 0
    order = OVERPASS_MIRRORS[start:] + OVERPASS_MIRRORS[:start]
    last = None
    for rnd in range(2):
        for url in order:
            _use_mirror(url)
            try:
                return fn(*args, **kwargs)
            except retryable as e:
                last = e
                log(f"Unduhan di {url} gagal ({type(e).__name__}: {str(e)[:120]}); coba server lain")
                time.sleep(10)
        log("Semua server gagal; tunggu 2 menit lalu coba lagi")
        time.sleep(120)
    raise last


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# 1. Batas administrasi --------------------------------------------------------------------------------
def load_boundaries() -> tuple[gpd.GeoSeries, gpd.GeoDataFrame]:
    """Mengembalikan (poligon kota dalam UTM, GeoDataFrame kelurahan dalam UTM dengan kolom name, kecamatan)."""
    import osmnx as ox

    adm = osm_call(ox.features.features_from_bbox, BBOX, tags={"boundary": "administrative", "admin_level": ["5", "6", "7"]})
    adm = adm[adm.geometry.type.isin(["Polygon", "MultiPolygon"])].copy()
    adm["admin_level"] = adm["admin_level"].astype(str)
    # Hanya relasi batas administrasi; gedung kantor (mis. "Kantor Kelurahan X") kadang ikut bertag admin_level.
    if "element" in adm.index.names:
        adm = adm[adm.index.get_level_values("element").isin(["relation", "way"])]
    if "boundary" in adm.columns:
        adm = adm[adm["boundary"] == "administrative"]
    adm = adm[~adm["name"].fillna("").str.match(r"(?i)^(kantor|kua\b)")]
    # buang poligon kecil (gedung) dan duplikat nama-level: simpan yang terluas
    a_km2 = adm.to_crs(UTM).geometry.area / 1e6
    adm = adm[a_km2 > 0.2].assign(_a=a_km2[a_km2 > 0.2])
    adm = adm.sort_values("_a", ascending=False).drop_duplicates(["name", "admin_level"]).drop(columns="_a")
    city = adm[(adm["admin_level"] == "5") & adm["name"].str.contains(CITY_NAME, case=False, na=False)]
    if city.empty:
        raise RuntimeError("Batas Kota Tangerang Selatan (admin_level 5) tidak ditemukan di OSM.")
    city_geom = gpd.GeoSeries([unary_union(city.geometry)], crs="EPSG:4326").to_crs(UTM)

    if (RAW / "kelurahan.geojson").exists():
        kel = gpd.read_file(RAW / "kelurahan.geojson").to_crs(UTM)
        log(f"Memakai batas kelurahan dari data/raw/kelurahan.geojson ({len(kel)} kelurahan)")
        return city_geom, kel[["name", "kecamatan", "geometry"]]

    adm = adm.to_crs(UTM)
    city_poly = city_geom.iloc[0]
    overlap = adm.geometry.intersection(city_poly).area / adm.geometry.area.clip(lower=1)
    inside = overlap > 0.5
    kec = adm[(adm["admin_level"] == "6") & inside][["name", "geometry"]].rename(columns={"name": "kecamatan"})
    kec = kec.dissolve(by="kecamatan", as_index=False)
    kel = adm[(adm["admin_level"] == "7") & inside][["name", "geometry"]].copy()
    if kel.empty:
        raise RuntimeError("Batas kelurahan (admin_level 7) tidak ditemukan. Sediakan data/raw/kelurahan.geojson.")
    log(f"Kecamatan: {', '.join(sorted(kec['kecamatan']))}")
    # Kecamatan tiap kelurahan: kecamatan dengan tumpang tindih terluas
    # (pilih kecamatan terkecil yang menutupi > 50% kelurahan, agar poligon kecamatan yang rusak/terlalu
    #  besar tidak "menelan" semua kelurahan)
    kec_names = []
    kec_area = kec.geometry.area.values
    for g in kel.geometry:
        ov = kec.geometry.intersection(g).area.values
        share = ov / max(g.area, 1)
        ok = np.flatnonzero(share > 0.5)
        if ok.size:
            kec_names.append(kec["kecamatan"].iloc[int(ok[np.argmin(kec_area[ok])])])
        elif ov.size and ov.max() > 0:
            kec_names.append(kec["kecamatan"].iloc[int(ov.argmax())])
        else:
            kec_names.append("Tidak diketahui")
    kel["kecamatan"] = kec_names
    for r in kec.itertuples():
        log(f"  luas kecamatan {r.kecamatan}: {r.geometry.area / 1e6:,.1f} km²")
    kel["name"] = kel["name"].str.replace(r"^(Kelurahan|Desa)\s+", "", regex=True).str.strip()
    kel = kel.dissolve(by=["name", "kecamatan"], as_index=False)
    log(f"Batas: 1 kota, {kec.shape[0]} kecamatan, {len(kel)} kelurahan")
    for k, g in kel.groupby("kecamatan"):
        log(f"  {k}: {len(g)} kelurahan ({', '.join(sorted(g['name']))})")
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
    G = osm_call(ox.graph.graph_from_polygon, area, network_type="drive", simplify=True, truncate_by_edge=True)
    G = ox.truncate.largest_component(G, strongly=True)
    G = ox.projection.project_graph(G, to_crs=UTM)
    G = set_travel_times(G)
    log(f"Graf jalan: {G.number_of_nodes():,} simpul, {G.number_of_edges():,} ruas")
    return G


# 3. Puskesmas ------------------------------------------------------------------------------------------
PKM_RE = re.compile(r"\bpuskesmas\b|\bpkm\b", re.IGNORECASE)
# Puskesmas pembantu (pustu) adalah jaringan, bukan puskesmas induk; dikecualikan agar sesuai 35 puskesmas resmi.
PUSTU_RE = re.compile(r"pembantu|\bpustu\b|keliling", re.IGNORECASE)


def load_puskesmas(city_geom_utm: gpd.GeoSeries, kel: gpd.GeoDataFrame | None = None) -> gpd.GeoDataFrame:
    if (RAW / "puskesmas.csv").exists():
        df = pd.read_csv(RAW / "puskesmas.csv")
        g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs="EPSG:4326").to_crs(UTM)
        g["in_city"] = g["in_city"].astype(str).str.lower().isin(["true", "1", "ya", "yes"])
        log(f"Memakai data/raw/puskesmas.csv ({len(g)} puskesmas)")
        return g[["name", "in_city", "geometry"]]

    import osmnx as ox

    area = city_geom_utm.buffer(BUFFER_M).to_crs("EPSG:4326").iloc[0]
    f = osm_call(ox.features.features_from_polygon, area, tags={"amenity": ["clinic", "doctors", "hospital"],
                                                      "healthcare": ["centre", "clinic", "doctor"]})
    f = f[["name", "geometry"]].copy() if "name" in f.columns else f.iloc[0:0][["geometry"]].assign(name=None)
    extra = _overpass_named_puskesmas(area)
    if not extra.empty:
        f = pd.concat([f.to_crs("EPSG:4326"), extra], ignore_index=True)
        f = gpd.GeoDataFrame(f, geometry="geometry", crs="EPSG:4326")
    names = f["name"].fillna("")
    f = f[names.str.contains(PKM_RE) & ~names.str.contains(PUSTU_RE)].to_crs(UTM).copy()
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
    f["lokasi_sumber"] = "OpenStreetMap"
    log(f"Puskesmas OSM: {int(f['in_city'].sum())} di dalam kota, {int((~f['in_city']).sum())} di kota tetangga")
    log("  Di dalam kota: " + "; ".join(sorted(f.loc[f['in_city'], 'name'])))
    f = gpd.GeoDataFrame(f[["name", "in_city", "lokasi_sumber", "geometry"]], crs=UTM)
    if (RAW / "puskesmas_resmi.csv").exists() and kel is not None:
        f = reconcile_official(f, pd.read_csv(RAW / "puskesmas_resmi.csv"), city_geom_utm, kel)
    elif f["in_city"].sum() < 35:
        log("PERINGATAN: kurang dari 35 puskesmas ditemukan di OSM. Lengkapi lewat data/raw/puskesmas.csv.")
    return f


def pkm_key(name: str) -> str:
    """Kunci pencocokan nama: 'UPT Puskesmas Kelurahan Jurangmangu TImur' -> 'jurangmangutimur'."""
    t = re.sub(r"[^a-z0-9 ]", " ", str(name).lower())
    drop = {"upt", "uptd", "puskesmas", "pkm", "kelurahan", "kecamatan", "kota", "tangerang", "selatan"}
    roman = {"i": "1", "ii": "2", "iii": "3"}
    toks = [roman.get(w, w) for w in t.split() if w not in drop]
    k = "".join(toks)
    return k.replace("bhakti", "bakti").replace("keranggan", "kranggan").replace("rawabuntu", "rawabuntu")


def _nominatim(query: str, city_ll, need_pkm: bool = True) -> tuple[float, float] | None:
    w, s_, e, n = city_ll.bounds
    try:
        r = requests.get("https://nominatim.openstreetmap.org/search",
                         params={"q": query, "format": "jsonv2", "limit": 5, "countrycodes": "id",
                                 "viewbox": f"{w},{n},{e},{s_}", "bounded": 1},
                         headers=OVERPASS_HEADERS, timeout=60)
        r.raise_for_status()
        from shapely.geometry import Point
        for it in r.json():
            pt = Point(float(it["lon"]), float(it["lat"]))
            if city_ll.contains(pt) and (not need_pkm or PKM_RE.search(it.get("display_name", ""))):
                return pt.x, pt.y
    except Exception as exc:  # noqa: BLE001
        log(f"  Nominatim gagal untuk '{query}': {exc}")
    finally:
        time.sleep(1.1)   # kebijakan pemakaian Nominatim: maks. 1 permintaan/detik
    return None


def reconcile_official(f: gpd.GeoDataFrame, official: pd.DataFrame, city_geom_utm, kel) -> gpd.GeoDataFrame:
    """Daftar 35 puskesmas resmi (Kepwali Tangsel No. 445.4/Kep.287-Huk/2022) sebagai acuan.

    Urutan lokasi: (1) titik OSM yang namanya cocok, (2) geocoding Nominatim (OSM),
    (3) cadangan: titik tengah kelurahan yang ditulis di daftar (ditandai 'perkiraan')."""
    from shapely.geometry import Point

    inside = f[f["in_city"]].copy()
    inside["key"] = inside["name"].map(pkm_key)
    used, rows = set(), []
    city_ll = city_geom_utm.to_crs("EPSG:4326").iloc[0]
    kel_key = {pkm_key(n): g for n, g in zip(kel["name"], kel.geometry)}
    for r in official.itertuples():
        k = pkm_key(r.nama)
        cand = [i for i, kk in inside["key"].items() if i not in used and kk == k]
        if not cand:
            cand = [i for i, kk in inside["key"].items() if i not in used and (kk.startswith(k) or k.startswith(kk))
                    and min(len(kk), len(k)) >= 5]
        name = f"Puskesmas {r.nama}"
        if cand:
            i = cand[0]
            used.add(i)
            rows.append({"name": name, "in_city": True, "lokasi_sumber": "OpenStreetMap",
                         "geometry": inside.loc[i, "geometry"]})
            continue
        ll = _nominatim(f"Puskesmas {r.nama}, Tangerang Selatan", city_ll)
        if ll:
            g = gpd.GeoSeries([Point(*ll)], crs="EPSG:4326").to_crs(UTM).iloc[0]
            rows.append({"name": name, "in_city": True, "lokasi_sumber": "Nominatim (OpenStreetMap)", "geometry": g})
            continue
        kg = kel_key.get(pkm_key(r.kelurahan_cadangan))
        if kg is not None:
            rows.append({"name": name, "in_city": True,
                         "lokasi_sumber": f"perkiraan: titik tengah Kel. {r.kelurahan_cadangan}",
                         "geometry": kg.representative_point()})
            continue
        ll = _nominatim(f"{r.kelurahan_cadangan}, Tangerang Selatan", city_ll, need_pkm=False)
        if ll:
            g = gpd.GeoSeries([Point(*ll)], crs="EPSG:4326").to_crs(UTM).iloc[0]
            rows.append({"name": name, "in_city": True,
                         "lokasi_sumber": f"perkiraan: titik Kel. {r.kelurahan_cadangan} (Nominatim)", "geometry": g})
        else:
            log(f"  PERINGATAN: lokasi {name} tidak ditemukan; dilewati")
    extra = inside.loc[[i for i in inside.index if i not in used], "name"].tolist()
    if extra:
        log("  Titik OSM di dalam kota yang tidak ada di daftar resmi (diabaikan): " + "; ".join(extra))
    res = gpd.GeoDataFrame(rows, geometry="geometry", crs=UTM)
    for src, n in res["lokasi_sumber"].str.replace(r":.*", "", regex=True).value_counts().items():
        log(f"  Lokasi puskesmas resmi dari {src}: {n}")
    for r in res[res["lokasi_sumber"].str.startswith("perkiraan")].itertuples():
        log(f"    {r.name} -> {r.lokasi_sumber}")
    out = pd.concat([res, f[~f["in_city"]]], ignore_index=True)
    log(f"Puskesmas akhir: {len(res)} di dalam kota (daftar resmi), {int((~f['in_city']).sum())} di kota tetangga")
    return gpd.GeoDataFrame(out, geometry="geometry", crs=UTM)


def _overpass_named_puskesmas(area_ll) -> gpd.GeoDataFrame:
    """Semua objek OSM yang namanya memuat 'Puskesmas', apa pun tag-nya (banyak puskesmas tidak bertag klinik)."""
    import requests
    from shapely.geometry import Point

    w, s_, e, n = area_ll.bounds
    q = (f'[out:json][timeout:300];(nwr["name"~"puskesmas",i]({s_},{w},{n},{e}););out center tags;')
    try:
        r = requests.post(OVERPASS_URL + "/interpreter", data={"data": q}, headers=OVERPASS_HEADERS, timeout=600)
        r.raise_for_status()
        els = r.json().get("elements", [])
    except Exception as exc:  # noqa: BLE001
        log(f"PERINGATAN: kueri nama puskesmas gagal ({exc}); hanya memakai tag fasilitas kesehatan.")
        return gpd.GeoDataFrame({"name": [], "geometry": []}, geometry="geometry", crs="EPSG:4326")
    rows = []
    for el in els:
        lat = el.get("lat", el.get("center", {}).get("lat"))
        lon = el.get("lon", el.get("center", {}).get("lon"))
        name = el.get("tags", {}).get("name")
        if lat is None or lon is None or not name:
            continue
        pt = Point(lon, lat)
        if area_ll.contains(pt):
            rows.append({"name": name, "geometry": pt})
    log(f"Objek bernama 'Puskesmas' di OSM (semua tag): {len(rows)}")
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326") if rows else \
        gpd.GeoDataFrame({"name": [], "geometry": []}, geometry="geometry", crs="EPSG:4326")


# 4-5. Bangunan, grid, penduduk ---------------------------------------------------------------------------
def load_buildings(city_geom_utm: gpd.GeoSeries, tile_m: float = 3000) -> gpd.GeoDataFrame:
    """Jejak bangunan per petak 3 km langsung dari Overpass (lebih cepat dan hemat memori daripada OSMnx).

    Hanya luas dan titik tengah tiap bangunan yang disimpan, karena itu yang dibutuhkan pemetaan dasimetrik.
    """
    import requests
    from pyproj import Transformer
    from shapely.geometry import Polygon

    to_utm = Transformer.from_crs("EPSG:4326", UTM, always_xy=True)
    to_ll = Transformer.from_crs(UTM, "EPSG:4326", always_xy=True)
    city = city_geom_utm.iloc[0]
    minx, miny, maxx, maxy = city.bounds
    areas, cx, cy = [], [], []
    tiles = [(x, y) for x in np.arange(minx, maxx, tile_m) for y in np.arange(miny, maxy, tile_m)
             if box(x, y, x + tile_m, y + tile_m).intersects(city)]
    t_start = time.time()
    for i, (x, y) in enumerate(tiles, 1):
        (w, s_), (e, n) = to_ll.transform(x, y), to_ll.transform(x + tile_m, y + tile_m)
        q = f'[out:json][timeout:300];way["building"]({s_},{w},{n},{e});out geom;'
        for attempt in range(4):
            try:
                r = requests.post(OVERPASS_URL + "/interpreter", data={"data": q}, headers=OVERPASS_HEADERS, timeout=400)
                r.raise_for_status()
                els = r.json().get("elements", [])
                break
            except Exception as exc:  # noqa: BLE001
                log(f"  petak {i}: percobaan {attempt + 1} gagal ({exc}); mencoba lagi")
                time.sleep(20 * (attempt + 1))
        else:
            raise RuntimeError(f"Gagal mengunduh bangunan petak {i}")
        for el in els:
            g = el.get("geometry")
            if not g or len(g) < 4:
                continue
            xs, ys = to_utm.transform([p["lon"] for p in g], [p["lat"] for p in g])
            poly = Polygon(zip(xs, ys))
            if not poly.is_valid or poly.area <= 0:
                continue
            c = poly.centroid
            if not (x <= c.x < x + tile_m and y <= c.y < y + tile_m):
                continue  # hindari hitung ganda bangunan di perbatasan petak
            areas.append(poly.area)
            cx.append(c.x)
            cy.append(c.y)
        log(f"  bangunan petak {i}/{len(tiles)}: total {len(areas):,} ({time.time() - t_start:.0f} detik)")
        time.sleep(1)
    out = gpd.GeoDataFrame({"area_m2": areas}, geometry=gpd.points_from_xy(cx, cy), crs=UTM)
    out = out[out.within(city)]
    log(f"Bangunan: {len(out):,} jejak, total {out['area_m2'].sum() / 1e6:,.1f} km²")
    return out


def load_residential(city_geom_utm: gpd.GeoSeries) -> gpd.GeoDataFrame:
    """Area permukiman OSM (landuse=residential) sebagai bobot sebaran penduduk.

    Datanya jauh lebih kecil daripada jejak bangunan, sehingga unduhan tidak terhambat batas kecepatan server.
    """
    import osmnx as ox

    area = city_geom_utm.to_crs("EPSG:4326").iloc[0]
    f = osm_call(ox.features.features_from_polygon, area, tags={"landuse": ["residential"]})
    f = f[f.geometry.type.isin(["Polygon", "MultiPolygon"])].to_crs(UTM)
    f = gpd.GeoDataFrame(geometry=[unary_union(f.geometry).intersection(city_geom_utm.iloc[0])], crs=UTM)
    f = f.explode(index_parts=False).reset_index(drop=True)
    cover = f.area.sum() / city_geom_utm.area.iloc[0] * 100
    log(f"Area permukiman OSM: {f.area.sum() / 1e6:,.1f} km² ({cover:.0f}% luas kota)")
    return f


def make_grid(city_geom_utm: gpd.GeoSeries, size: float = config.CELL_SIZE_M) -> gpd.GeoDataFrame:
    """Grid persegi; sel dipertahankan bila titik pusatnya berada di dalam kota."""
    minx, miny, maxx, maxy = city_geom_utm.total_bounds
    xs = np.arange(minx, maxx, size)
    ys = np.arange(miny, maxy, size)
    polys = [box(x, y, x + size, y + size) for x in xs for y in ys]
    grid = gpd.GeoDataFrame(geometry=polys, crs=city_geom_utm.crs)
    grid = grid[grid.centroid.within(city_geom_utm.iloc[0])].reset_index(drop=True)
    return grid


def assign_population(grid: gpd.GeoDataFrame, kel: gpd.GeoDataFrame, buildings: gpd.GeoDataFrame | None,
                      pop_table: pd.DataFrame | None, total_pop: float,
                      residential: gpd.GeoDataFrame | None = None) -> gpd.GeoDataFrame:
    """Pemetaan dasimetrik: penduduk dibagikan menurut luas area permukiman (atau bangunan) di setiap sel.

    Kolom `building_m2` berisi luas bobot yang dipakai (area permukiman bila `residential` diberikan).
    """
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

    if residential is not None:
        inter = gpd.overlay(g[["geometry"]].reset_index(names="cell"), residential, how="intersection",
                            keep_geom_type=True)
        g["building_m2"] = inter.assign(a=inter.area).groupby("cell")["a"].sum().reindex(g.index).fillna(0).values
    else:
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


def _graph_to_csr(G: nx.MultiDiGraph):
    from scipy import sparse

    nodes = list(G.nodes)
    idx = {n: i for i, n in enumerate(nodes)}
    best: dict[tuple[int, int], float] = {}
    for u, v, d in G.edges(data=True):
        k = (idx[u], idx[v])
        t = d["travel_time"]
        if t < best.get(k, np.inf):
            best[k] = t
    rows = np.fromiter((k[0] for k in best), dtype=np.int64, count=len(best))
    cols = np.fromiter((k[1] for k in best), dtype=np.int64, count=len(best))
    vals = np.fromiter(best.values(), dtype=np.float64, count=len(best))
    vals = np.maximum(vals, 1e-6)  # csgraph menganggap 0 sebagai tidak ada ruas
    n = len(nodes)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n, n)), idx


def _matrices_from_nodes(G, o_nodes, o_conn, p_nodes, p_conn, cutoff_min, chunk: int = 64):
    """Dijkstra dari banyak titik asal sekaligus (scipy, C) dengan batas waktu tempuh."""
    from scipy.sparse.csgraph import dijkstra

    csr, idx = _graph_to_csr(G)
    o_idx = np.array([idx[n] for n in o_nodes])
    p_idx = np.array([idx[n] for n in p_nodes])
    uniq, inv = np.unique(o_idx, return_inverse=True)
    n, m = len(o_nodes), len(p_nodes)
    tt_pkm = np.full((n, m), np.inf, dtype=np.float32)
    tt_cell = np.full((n, n), np.inf, dtype=np.float32)
    t_start = time.time()
    for a in range(0, len(uniq), chunk):
        src = uniq[a:a + chunk]
        dist = dijkstra(csr, directed=True, indices=src, limit=cutoff_min * 60)  # detik
        to_p = dist[:, p_idx] / 60
        to_o = dist[:, o_idx] / 60
        for r, u in enumerate(range(a, a + len(src))):
            rows = np.flatnonzero(inv == u)
            for i in rows:
                tt_pkm[i] = o_conn[i] + to_p[r] + p_conn
                tt_cell[i] = o_conn[i] + to_o[r] + o_conn
        log(f"  waktu tempuh {min(a + chunk, len(uniq))}/{len(uniq)} titik asal ({time.time() - t_start:.0f} detik)")
    np.fill_diagonal(tt_cell, np.minimum(np.diag(tt_cell), 2 * np.asarray(o_conn) + 1))
    tt_pkm[tt_pkm > cutoff_min] = np.inf
    tt_cell[tt_cell > cutoff_min] = np.inf
    return tt_pkm, tt_cell


# Utama --------------------------------------------------------------------------------------------------
def build(out_dir: Path = config.PROCESSED_DIR, total_pop: float = config.TOTAL_POPULATION) -> None:
    t0 = time.time()
    configure_osmnx()
    city, kel = load_boundaries()
    G = load_road_graph(city)
    pkm = load_puskesmas(city, kel)
    residential = load_residential(city)

    pop_table = None
    if (RAW / "penduduk_kelurahan.csv").exists():
        pop_table = pd.read_csv(RAW / "penduduk_kelurahan.csv")
        total_pop = float(pop_table["penduduk"].sum())
        log(f"Memakai data/raw/penduduk_kelurahan.csv (total {total_pop:,.0f} jiwa)")
    grid = assign_population(make_grid(city), kel, None, pop_table, total_pop, residential=residential)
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
                              "capacity": 1.0, "in_city": pkm["in_city"].values,
                              "lokasi_sumber": pkm["lokasi_sumber"].values if "lokasi_sumber" in pkm else "OpenStreetMap"})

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
        "population_method": ("Data penduduk per kelurahan dibagi menurut luas area permukiman OSM" if pop_table is not None
                              else f"Total {total_pop:,.0f} jiwa (Bappelitbangda, semester I 2025) dibagi menurut "
                                   "luas area permukiman OpenStreetMap"),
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
