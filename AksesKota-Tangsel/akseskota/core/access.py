"""Pengukuran aksesibilitas: E2SFCA, koefisien Gini, dan indikator turunan (proposal 3.3c)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .data import Dataset


def zone_weights(tt: np.ndarray, t0: float = config.CATCHMENT_MIN,
                 weights: tuple = config.ZONE_WEIGHTS) -> np.ndarray:
    """Bobot E2SFCA: zona 0-t0/3, t0/3-2t0/3, 2t0/3-t0 (untuk t0=30: 0-10, 11-20, 21-30 menit)."""
    w = np.zeros_like(tt, dtype=np.float64)
    edges = (t0 / 3, 2 * t0 / 3, t0)
    lower = -np.inf
    for edge, wt in zip(edges, weights):
        mask = (tt > lower) & (tt <= edge)
        w[mask] = wt
        lower = edge
    return w


def e2sfca(pop: np.ndarray, W: np.ndarray, supply: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mengembalikan (A, R).

    R_j = S_j / sum_k P_k W_kj      rasio layanan fasilitas j
    A_i = sum_j R_j W_ij            skor akses sel i
    """
    demand = pop @ W
    R = np.divide(supply, demand, out=np.zeros_like(supply, dtype=np.float64), where=demand > 0)
    A = W @ R
    return A, R


def gini(values: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Koefisien Gini berbobot (0 = merata sempurna, 1 = timpang total)."""
    v = np.asarray(values, dtype=np.float64)
    w = np.ones_like(v) if weights is None else np.asarray(weights, dtype=np.float64)
    keep = w > 0
    v, w = v[keep], w[keep]
    if v.size == 0 or np.allclose(v.sum(), 0):
        return 0.0
    order = np.argsort(v)
    v, w = v[order], w[order]
    cw = np.cumsum(w)
    cvw = np.cumsum(v * w)
    total_w, total_vw = cw[-1], cvw[-1]
    # luas di bawah kurva Lorenz dengan aturan trapesium
    x = np.concatenate([[0], cw / total_w])
    y = np.concatenate([[0], cvw / total_vw])
    area = np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2)
    return float(1 - 2 * area)


def lorenz_curve(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(values)
    v, w = np.asarray(values)[order], np.asarray(weights)[order]
    x = np.concatenate([[0], np.cumsum(w) / w.sum()])
    y = np.concatenate([[0], np.cumsum(v * w) / max((v * w).sum(), 1e-12)])
    return x, y


@dataclass
class AccessResult:
    cells: pd.DataFrame      # metrik per sel
    kelurahan: pd.DataFrame  # metrik per kelurahan
    summary: dict            # indikator kota
    facility_ratio: np.ndarray


def facility_matrix(ds: Dataset, new_sites: list[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Matriks waktu tempuh sel ke seluruh fasilitas (puskesmas lama + lokasi baru), dan kapasitasnya."""
    tt = ds.tt_pkm
    cap = ds.puskesmas["capacity"].to_numpy(dtype=np.float64)
    if new_sites:
        tt = np.hstack([tt, ds.tt_cell[:, new_sites]])
        cap = np.concatenate([cap, np.ones(len(new_sites))])
    return tt, cap


def compute_access(ds: Dataset, t0: float = config.CATCHMENT_MIN, cover_min: float = config.COVER_MIN,
                   new_sites: list[int] | None = None) -> AccessResult:
    tt, cap = facility_matrix(ds, new_sites)
    pop = ds.cells["pop"].to_numpy(dtype=np.float64)
    W = zone_weights(tt, t0)
    A, R = e2sfca(pop, W, cap)
    nearest = np.min(tt, axis=1)
    nearest_capped = np.where(np.isfinite(nearest), nearest, config.TT_CUTOFF_MIN)

    cells = ds.cells[["cell_id", "lon", "lat", "kelurahan", "kecamatan", "pop", "polygon"]].copy()
    cells["score"] = A * config.SCORE_UNIT
    cells["nearest_min"] = nearest_capped
    cells["reachable"] = np.isfinite(nearest)
    cells["covered"] = nearest <= cover_min
    cells["burden"] = nearest > config.BURDEN_MIN

    kel = kelurahan_metrics(cells, ds.kelurahan)
    total = pop.sum()
    summary = {
        "pop_total": total,
        "pct_covered": float(pop[cells["covered"]].sum() / total * 100),
        "mean_nearest_min": float(np.average(nearest_capped, weights=pop)),
        "pct_burden": float(pop[cells["burden"]].sum() / total * 100),
        "gini": gini(A, pop),
        "mean_score": float(np.average(cells["score"], weights=pop)),
        "n_facilities": int(tt.shape[1]),
        "t0": t0, "cover_min": cover_min,
    }
    return AccessResult(cells=cells, kelurahan=kel, summary=summary, facility_ratio=R)


def kelurahan_metrics(cells: pd.DataFrame, kel_info: pd.DataFrame) -> pd.DataFrame:
    def agg(g: pd.DataFrame) -> pd.Series:
        p = g["pop"].to_numpy()
        tot = p.sum()
        return pd.Series({
            "kecamatan": g["kecamatan"].iloc[0],
            "pop": tot,
            "score": np.average(g["score"], weights=p) if tot > 0 else 0.0,
            "nearest_min": np.average(g["nearest_min"], weights=p) if tot > 0 else 0.0,
            "pct_burden": p[g["burden"].to_numpy()].sum() / tot * 100 if tot > 0 else 0.0,
            "pct_covered": p[g["covered"].to_numpy()].sum() / tot * 100 if tot > 0 else 0.0,
            "n_cells": len(g),
        })

    kel = cells.groupby("kelurahan").apply(agg, include_groups=False).reset_index()
    kel = kel.merge(kel_info[["name", "area_km2"]], left_on="kelurahan", right_on="name", how="left")
    kel = kel.drop(columns="name")
    kel["area_km2"] = kel["area_km2"].fillna(kel["n_cells"] * (config.CELL_SIZE_M / 1000) ** 2)
    kel["density"] = kel["pop"] / kel["area_km2"].clip(lower=0.01)
    return kel.sort_values("score").reset_index(drop=True)
