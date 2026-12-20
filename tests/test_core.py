"""Uji unit modul inti. Jalankan:  python -m pytest -q"""
import numpy as np
import pandas as pd
import pytest

from core import config
from core.access import compute_access, e2sfca, gini, zone_weights
from core.clustering import match_labels, run_kmeans, stability
from core.data import load_dataset
from core.evaluation import external_validation, ga_vs_exact, sensitivity, travel_time_accuracy, travel_time_sample
from core.exact import solve_mclp
from core.optimizer import GeneticOptimizer, build_problem
from core.scenario import run_scenario


@pytest.fixture(scope="module")
def ds():
    return load_dataset(config.SAMPLE_DIR)


# --- E2SFCA dan Gini -------------------------------------------------------------------------------
def test_zone_weights_follow_three_zones():
    tt = np.array([[5, 10, 10.5, 20, 25, 30, 31, np.inf]])
    w = zone_weights(tt, 30)
    assert w.tolist()[0] == [1.0, 1.0, 0.68, 0.68, 0.22, 0.22, 0.0, 0.0]


def test_e2sfca_hand_example():
    # dua sel, satu fasilitas berkapasitas 1, keduanya di zona 1
    pop = np.array([100.0, 300.0])
    W = np.array([[1.0], [1.0]])
    A, R = e2sfca(pop, W, np.array([1.0]))
    assert R[0] == pytest.approx(1 / 400)
    assert A.tolist() == pytest.approx([1 / 400, 1 / 400])


def test_e2sfca_unreachable_cell_scores_zero():
    pop = np.array([100.0, 100.0])
    W = np.array([[1.0], [0.0]])
    A, _ = e2sfca(pop, W, np.array([1.0]))
    assert A[1] == 0 and A[0] > 0


def test_gini_bounds():
    assert gini(np.ones(10)) == pytest.approx(0.0, abs=1e-12)
    g = gini(np.array([0, 0, 0, 0, 10.0]))
    assert 0.7 < g <= 1.0
    # bobot: nilai berbobot besar mendominasi
    assert gini(np.array([1.0, 1.0]), np.array([1, 1])) == pytest.approx(0)


def test_compute_access_summary(ds):
    r = compute_access(ds)
    s = r.summary
    assert 0 <= s["pct_covered"] <= 100
    assert 0 <= s["gini"] < 1
    assert r.cells["pop"].sum() == pytest.approx(ds.total_pop)
    assert len(r.kelurahan) == ds.cells["kelurahan"].nunique()
    assert r.kelurahan["score"].is_monotonic_increasing


def test_adding_sites_never_reduces_coverage(ds):
    before = compute_access(ds)
    after = compute_access(ds, new_sites=[0, 10, 50])
    assert after.summary["pct_covered"] >= before.summary["pct_covered"] - 1e-9


# --- Klasterisasi ----------------------------------------------------------------------------------
def test_kmeans_selects_k_in_range_and_orders_clusters(ds):
    kel = compute_access(ds).kelurahan
    cr = run_kmeans(kel)
    assert config.K_RANGE[0] <= cr.k <= config.K_RANGE[1]
    assert cr.silhouette == max(cr.silhouettes.values())
    # klaster terakhir = akses terburuk: skor rata-rata tidak lebih baik dari klaster pertama
    assert cr.profile["score"].iloc[-1] <= cr.profile["score"].iloc[0]
    assert set(cr.table["cluster"]) == set(range(cr.k))


def test_kmeans_manual_k(ds):
    cr = run_kmeans(compute_access(ds).kelurahan, k=5)
    assert cr.k == 5 and not cr.auto_k and len(cr.names) == 5


def test_match_labels_permutation():
    ref = np.array([0, 0, 1, 1, 2, 2])
    other = np.array([2, 2, 0, 0, 1, 1])
    assert (match_labels(ref, other, 3) == ref).all()


def test_stability_range(ds):
    kel = compute_access(ds).kelurahan
    s = stability(kel, 3, n_seeds=5)
    assert 0 <= s["mean_agreement_pct"] <= 100


# --- Optimasi --------------------------------------------------------------------------------------
def test_candidates_respect_exclusion_radius(ds):
    from core.data import haversine_km
    pb = build_problem(ds)
    c = ds.cells.iloc[pb.candidates]
    d = haversine_km(c.lon.values[:, None], c.lat.values[:, None],
                     ds.puskesmas.lon.values[None, :], ds.puskesmas.lat.values[None, :])
    assert (d.min(axis=1) >= config.EXCLUDE_RADIUS_KM).all()


def test_kecamatan_filter(ds):
    kec = ds.cells["kecamatan"].iloc[0]
    pb = build_problem(ds, kecamatan=[kec])
    assert (ds.cells.iloc[pb.candidates]["kecamatan"] == kec).all()


def test_ga_returns_unique_sites_and_improves(ds):
    pb = build_problem(ds)
    res = GeneticOptimizer(pb, 3, seed=1).run()
    assert len(res.sites) == 3 == len(set(res.sites))
    assert res.covered_pop >= pb.covered_pop([])
    hist = [h["best_fitness"] for h in res.history]
    assert all(b >= a - 1e-12 for a, b in zip(hist, hist[1:]))  # elitisme: tidak pernah turun


def test_exact_is_upper_bound_for_ga(ds):
    pb = build_problem(ds)
    for p in (1, 3):
        ga = GeneticOptimizer(pb, p, gini_penalty=0, seed=3).run()
        ex = solve_mclp(pb, p)
        assert ex.optimal
        assert ex.covered_pop >= ga.covered_pop - 1e-6
        assert len(ex.sites) <= p


def test_exact_matches_bruteforce_on_small_problem(ds):
    from itertools import combinations
    pb = build_problem(ds)
    # batasi ke 12 kandidat dengan manfaat terbesar agar brute force cepat
    gain = (pb.pop * ~pb.cover0) @ pb.cover_cand
    keep = np.argsort(-gain)[:12]
    pb.candidates, pb.cover_cand = pb.candidates[keep], pb.cover_cand[:, keep]
    best = max(pb.covered_pop(list(c)) for c in combinations(range(12), 2))
    assert solve_mclp(pb, 2).covered_pop == pytest.approx(best)


def test_invalid_p_raises(ds):
    pb = build_problem(ds)
    with pytest.raises(ValueError):
        GeneticOptimizer(pb, 0)


# --- Skenario dan evaluasi -----------------------------------------------------------------------------
def test_run_scenario(ds):
    sc = run_scenario(ds, p=3, ga_params={"generations": 40})
    assert len(sc.sites) == 3
    assert sc.after.summary["pct_covered"] >= sc.before.summary["pct_covered"]
    assert sc.insights and all(isinstance(s, str) for s in sc.insights)


def test_ga_vs_exact_table(ds):
    t = ga_vs_exact(build_problem(ds), ps=(1, 2))
    assert list(t["p"]) == [1, 2]
    assert (t["ratio_total_pct"] <= 100 + 1e-6).all()


def test_travel_time_sample_and_accuracy(ds):
    s = travel_time_sample(ds, n=10)
    assert len(s) == 10 and s["tautan_google_maps"].str.startswith("https://www.google.com/maps").all()
    s["menit_rujukan"] = s["model_menit"] * 1.1
    acc = travel_time_accuracy(s)
    assert acc["mape"] == pytest.approx(100 * (1 - 1 / 1.1), rel=1e-3)
    with pytest.raises(ValueError):
        travel_time_accuracy(s.assign(menit_rujukan=None))


def test_sensitivity(ds):
    out = sensitivity(ds)
    t = out["table"].set_index("t0")
    assert t.loc[30, "spearman"] == pytest.approx(1.0)
    assert t.loc[30, "top_overlap"] == t.loc[30, "top_n"]


def test_external_validation_reports_missing_names(ds):
    r = compute_access(ds)
    ev = external_validation(r.kelurahan, run_kmeans(r.kelurahan))
    assert len(ev) == 4 and not ev["ditemukan"].any()  # data contoh tidak memuat nama asli


def test_external_validation_accepts_spelling_alias(ds):
    r = compute_access(ds)
    kel = r.kelurahan.copy()
    kel.loc[kel.index[0], "kelurahan"] = "Kranggan"
    cr = run_kmeans(kel)
    ev = external_validation(kel, cr, names=["Keranggan"])
    assert bool(ev.loc[0, "ditemukan"]) and ev.loc[0, "kelurahan"] == "Kranggan (Keranggan)"
