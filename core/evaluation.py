"""Pengujian model sesuai proposal 3.4."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import config
from .access import compute_access
from .clustering import ClusterResult
from .exact import solve_mclp
from .optimizer import GeneticOptimizer, LocationProblem

REF_COL = "menit_rujukan"


# 1. Akurasi waktu tempuh ------------------------------------------------------------------------
def travel_time_sample(ds, n: int = 30, seed: int = 2026) -> pd.DataFrame:
    """Sampel acak pasangan sel-puskesmas untuk diukur manual di Google Maps."""
    rng = np.random.default_rng(seed)
    cells, pkm = ds.cells, ds.puskesmas
    in_city = np.flatnonzero(pkm["in_city"].to_numpy())
    eligible = np.flatnonzero(cells["pop"].to_numpy() > 0)
    rows = []
    for ci in rng.choice(eligible, size=min(n * 3, eligible.size), replace=False):
        reach = [j for j in in_city if np.isfinite(ds.tt_pkm[ci, j])]
        if not reach:
            continue
        j = int(rng.choice(reach))
        o, d = cells.iloc[ci], pkm.iloc[j]
        rows.append({
            "no": len(rows) + 1, "cell_id": int(o.cell_id), "kelurahan": o.kelurahan,
            "asal_lat": round(o.lat, 6), "asal_lon": round(o.lon, 6),
            "puskesmas": d["name"], "tujuan_lat": round(d.lat, 6), "tujuan_lon": round(d.lon, 6),
            "model_menit": round(float(ds.tt_pkm[ci, j]), 1),
            "tautan_google_maps": ("https://www.google.com/maps/dir/?api=1"
                                   f"&origin={o.lat:.6f},{o.lon:.6f}&destination={d.lat:.6f},{d.lon:.6f}"
                                   "&travelmode=driving"),
            REF_COL: None,
        })
        if len(rows) == n:
            break
    return pd.DataFrame(rows)


def travel_time_accuracy(df: pd.DataFrame) -> dict:
    if REF_COL not in df.columns or "model_menit" not in df.columns:
        raise ValueError(f"File harus memiliki kolom 'model_menit' dan '{REF_COL}'.")
    d = df[["model_menit", REF_COL]].apply(pd.to_numeric, errors="coerce").dropna()
    d = d[d[REF_COL] > 0]
    if len(d) < 5:
        raise ValueError(f"Minimal 5 baris dengan nilai '{REF_COL}' terisi; baru ada {len(d)}.")
    ape = (d["model_menit"] - d[REF_COL]).abs() / d[REF_COL] * 100
    mape = float(ape.mean())
    return {"n": int(len(d)), "mape": mape, "accuracy": max(0.0, 100 - mape),
            "mae": float((d["model_menit"] - d[REF_COL]).abs().mean()),
            "bias": float((d["model_menit"] - d[REF_COL]).mean()),
            "corr": float(np.corrcoef(d["model_menit"], d[REF_COL])[0, 1]) if len(d) > 2 else float("nan"),
            "data": d.assign(ape=ape)}


# 2. Mutu solusi optimasi ------------------------------------------------------------------------
def ga_vs_exact(pb: LocationProblem, ps=(1, 2, 3, 4, 5), seed: int = 42, progress=None) -> pd.DataFrame:
    """Algoritma genetika (tujuan cakupan murni) dibandingkan dengan solusi eksak MCLP."""
    base = pb.covered_pop([])
    total = pb.pop.sum()
    rows = []
    for k, p in enumerate(ps):
        if p > pb.n_candidates:
            continue
        ga = GeneticOptimizer(pb, p, gini_penalty=0.0, seed=seed).run()
        ex = solve_mclp(pb, p)
        add_ga, add_ex = ga.covered_pop - base, ex.covered_pop - base
        rows.append({
            "p": p,
            "ga_covered_pct": ga.covered_pct, "exact_covered_pct": ex.covered_pct,
            "ratio_total_pct": ga.covered_pop / ex.covered_pop * 100 if ex.covered_pop > 0 else 100.0,
            "ratio_added_pct": add_ga / add_ex * 100 if add_ex > 0 else 100.0,
            "ga_added_pop": add_ga, "exact_added_pop": add_ex,
            "ga_runtime_s": ga.runtime_s, "exact_runtime_s": ex.runtime_s,
            "ga_generations": ga.generations_run, "exact_status": ex.status,
        })
        if progress:
            progress(k + 1, len(ps))
    out = pd.DataFrame(rows)
    out.attrs["base_covered_pct"] = base / total * 100
    return out


# 3. Sensitivitas ambang waktu ------------------------------------------------------------------------
def sensitivity(ds, t0_values=(15, 20, 30), reference: float = config.CATCHMENT_MIN, top_n: int = 10) -> dict:
    ranks, summaries = {}, []
    for t0 in t0_values:
        r = compute_access(ds, t0=t0)
        kel = r.kelurahan.sort_values("score").reset_index(drop=True)
        ranks[t0] = kel["kelurahan"].tolist()
        summaries.append({"t0": t0, "gini": r.summary["gini"], "mean_score": r.summary["mean_score"]})
    ref = ranks[reference]
    ref_pos = {k: i for i, k in enumerate(ref)}
    comp = []
    for t0 in t0_values:
        pos = {k: i for i, k in enumerate(ranks[t0])}
        common = [k for k in ref if k in pos]
        rho = spearmanr([ref_pos[k] for k in common], [pos[k] for k in common]).statistic
        overlap = len(set(ref[:top_n]) & set(ranks[t0][:top_n]))
        comp.append({"t0": t0, "spearman": float(rho), "top_overlap": overlap,
                     "top_n": min(top_n, len(ref))})
    table = pd.DataFrame(summaries).merge(pd.DataFrame(comp), on="t0")
    priority = pd.DataFrame({f"{t0} menit": ranks[t0][:top_n] for t0 in t0_values})
    priority.index = range(1, len(priority) + 1)
    return {"table": table, "priority": priority, "reference": reference}


# 4. Validasi eksternal -------------------------------------------------------------------------
def external_validation(kel_access: pd.DataFrame, clusters: ClusterResult,
                        names=config.EXTERNAL_KELURAHAN) -> pd.DataFrame:
    ranked = kel_access.sort_values("score").reset_index(drop=True)
    n = len(ranked)
    lookup = clusters.table.set_index("kelurahan")
    worst_two = set(range(max(clusters.k - 2, 0), clusters.k))
    rows = []
    for name in names:
        keys = [name.lower()] + ([config.KELURAHAN_ALIASES[name.lower()]]
                                 if name.lower() in config.KELURAHAN_ALIASES else [])
        match = ranked[ranked["kelurahan"].str.lower().isin(keys)]
        if match.empty:
            match = ranked[ranked["kelurahan"].str.lower().str.contains(name.lower(), regex=False)]
        if match.empty:
            rows.append({"kelurahan": name, "ditemukan": False})
            continue
        i = int(match.index[0])
        k = match.iloc[0]["kelurahan"]
        cl = lookup.loc[k]
        label = k if k.lower() == name.lower() else f"{k} ({name})"
        rows.append({"kelurahan": label, "ditemukan": True, "peringkat_terburuk": f"{i + 1} dari {n}",
                     "skor": float(match.iloc[0]["score"]), "pct_burden": float(match.iloc[0]["pct_burden"]),
                     "klaster": cl["cluster_name"], "akses_rendah": int(cl["cluster"]) in worst_two})
    return pd.DataFrame(rows)
