"""Solusi eksak Maximal Covering Location Problem (MCLP) sebagai pembanding algoritma genetika
(proposal 3.3f).

Diselesaikan dengan pemrograman linear bilangan bulat menggunakan `scipy.optimize.milp`,
yang memakai solver HiGHS bawaan SciPy, sehingga tidak perlu memasang solver tambahan.

    maks   sum_i P_i y_i                       (i = sel yang belum terlayani)
    s.t.   y_i <= sum_{c terjangkau dari i} x_c
           sum_c x_c <= p
           x_c, y_i biner
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from .optimizer import LocationProblem


@dataclass
class ExactResult:
    selection: list[int]      # indeks kandidat
    sites: list[int]          # indeks sel
    covered_pop: float
    covered_pct: float
    status: str
    optimal: bool
    runtime_s: float


def solve_mclp(pb: LocationProblem, p: int, time_limit: float = 60) -> ExactResult:
    t0 = time.perf_counter()
    total = float(pb.pop.sum())
    base = float(pb.pop[pb.cover0].sum())
    unc = np.flatnonzero(~pb.cover0 & (pb.pop > 0))
    if unc.size == 0:
        return ExactResult([], [], base, base / total * 100, "Semua penduduk sudah terlayani", True,
                           time.perf_counter() - t0)

    sub = pb.cover_cand[unc]                    # (u, c)
    useful = np.flatnonzero(sub.any(axis=0))    # kandidat yang menjangkau minimal satu sel belum terlayani
    if useful.size == 0:
        return ExactResult([], [], base, base / total * 100, "Tidak ada kandidat yang menambah cakupan", True,
                           time.perf_counter() - t0)
    a = sparse.csr_matrix(sub[:, useful].astype(np.float64))   # (u, cu)
    nu, nc = a.shape

    # urutan variabel: [x_1..x_nc, y_1..y_nu]
    c_obj = np.concatenate([np.zeros(nc), -pb.pop[unc]])
    A_cov = sparse.hstack([-a, sparse.identity(nu)])            # y_i - sum a_ic x_c <= 0
    A_p = sparse.hstack([sparse.csr_matrix(np.ones((1, nc))), sparse.csr_matrix((1, nu))])
    cons = [LinearConstraint(A_cov, -np.inf, 0), LinearConstraint(A_p, -np.inf, p)]
    res = milp(c_obj, constraints=cons, integrality=np.ones(nc + nu), bounds=Bounds(0, 1),
               options={"time_limit": time_limit, "disp": False})

    if res.x is None:
        return ExactResult([], [], base, base / total * 100, f"Gagal: {res.message}", False,
                           time.perf_counter() - t0)
    chosen = [int(useful[j]) for j in np.flatnonzero(res.x[:nc] > 0.5)]
    covered = pb.covered_pop(chosen)
    optimal = res.status == 0
    status = "Optimal" if optimal else f"Berhenti sebelum optimal ({res.message})"
    return ExactResult(selection=chosen, sites=[int(pb.candidates[c]) for c in chosen], covered_pop=covered,
                       covered_pct=covered / total * 100, status=status, optimal=optimal,
                       runtime_s=time.perf_counter() - t0)
