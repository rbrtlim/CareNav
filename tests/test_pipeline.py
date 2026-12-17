"""Uji fungsi pipeline tanpa koneksi internet (graf dan poligon buatan)."""
import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, box

from pipeline.build_data import _matrices_from_nodes, assign_population, make_grid, set_travel_times

CRS = "EPSG:32748"


def test_make_grid_keeps_cells_inside_city():
    city = gpd.GeoSeries([box(0, 0, 2000, 1000)], crs=CRS)
    g = make_grid(city, 500)
    assert len(g) == 8
    assert np.allclose(g.geometry.area, 250_000)


def test_assign_population_dasymetric():
    city = gpd.GeoSeries([box(0, 0, 1000, 500)], crs=CRS)
    grid = make_grid(city, 500)                       # 2 sel
    kel = gpd.GeoDataFrame({"name": ["A"], "kecamatan": ["K"]}, geometry=[box(0, 0, 1000, 500)], crs=CRS)
    bld = gpd.GeoDataFrame({"area_m2": [300.0, 100.0]}, geometry=[Point(100, 100), Point(700, 100)], crs=CRS)
    out = assign_population(grid, kel, bld, None, 1000)
    assert out["pop"].sum() == pytest.approx(1000)
    assert sorted(out["pop"]) == [250, 750]
    table = pd.DataFrame({"kelurahan": ["A"], "penduduk": [2000]})
    out2 = assign_population(grid, kel, bld, table, 0)
    assert out2["pop"].sum() == pytest.approx(2000)


def test_travel_time_matrices_on_toy_graph():
    G = nx.MultiDiGraph()
    # garis lurus 0-1-2-3, tiap ruas 1000 m jalan residential (15 km/jam = 4 menit)
    for a, b in [(0, 1), (1, 2), (2, 3)]:
        G.add_edge(a, b, length=1000.0, highway="residential")
        G.add_edge(b, a, length=1000.0, highway="residential")
    set_travel_times(G)
    tt_pkm, tt_cell = _matrices_from_nodes(G, np.array([0, 3]), np.zeros(2), np.array([1]), np.zeros(1), 45)
    assert tt_pkm[0, 0] == pytest.approx(4.0)
    assert tt_pkm[1, 0] == pytest.approx(8.0)
    assert tt_cell[0, 1] == pytest.approx(12.0)
    tt_pkm2, _ = _matrices_from_nodes(G, np.array([0]), np.zeros(1), np.array([3]), np.zeros(1), 10)
    assert np.isinf(tt_pkm2[0, 0])  # 12 menit > batas 10


def test_assign_population_by_residential_area():
    city = gpd.GeoSeries([box(0, 0, 1000, 500)], crs=CRS)
    grid = make_grid(city, 500)
    kel = gpd.GeoDataFrame({"name": ["A"], "kecamatan": ["K"]}, geometry=[box(0, 0, 1000, 500)], crs=CRS)
    res = gpd.GeoDataFrame(geometry=[box(0, 0, 300, 500), box(500, 0, 600, 500)], crs=CRS)  # 3:1
    out = assign_population(grid, kel, None, None, 1000, residential=res)
    assert sorted(out["pop"]) == [250, 750]
