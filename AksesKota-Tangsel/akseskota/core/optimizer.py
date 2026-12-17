"""Optimasi lokasi layanan puskesmas baru dengan algoritma genetika (proposal 3.3e)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import config
from .access import e2sfca, gini, zone_weights
from .data import Dataset, haversine_km


@dataclass
class LocationProblem:
    pop: np.ndarray            # (n,) penduduk per sel
    candidates: np.ndarray     # (c,) indeks sel kandidat
    cover0: np.ndarray         # (n,) bool, sudah terlayani <= cover_min oleh puskesmas lama
    cover_cand: np.ndarray     # (n, c) bool, sel i terlayani kandidat c
    W_exist: np.ndarray        # (n, m) bobot E2SFCA puskesmas lama
    W_cand: np.ndarray         # (n, c) bobot E2SFCA kandidat
    cap_exist: np.ndarray      # (m,)
    gini0: float
    cover_min: float
    t0: float
    neighbors: np.ndarray      # (c, k) kandidat terdekat untuk mutasi lokal

    @property
    def n_candidates(self) -> int:
        return len(self.candidates)

    def covered_pop(self, sel) -> float:
        cov = self.cover0 | self.cover_cand[:, list(sel)].any(axis=1) if len(sel) else self.cover0
        return float(self.pop[cov].sum())

    def gini_after(self, sel) -> float:
        W = np.hstack([self.W_exist, self.W_cand[:, list(sel)]])
        cap = np.concatenate([self.cap_exist, np.ones(len(sel))])
        A, _ = e2sfca(self.pop, W, cap)
        return gini(A, self.pop)


def build_problem(ds: Dataset, cover_min: float = config.COVER_MIN, t0: float = config.CATCHMENT_MIN,
                  kecamatan: list[str] | None = None, exclude_km: float = config.EXCLUDE_RADIUS_KM,
                  n_neighbors: int = 12) -> LocationProblem:
    cells = ds.cells
    pop = cells["pop"].to_numpy(dtype=np.float64)
    pkm = ds.puskesmas
    d = haversine_km(cells.lon.values[:, None], cells.lat.values[:, None],
                     pkm.lon.values[None, :], pkm.lat.values[None, :])
    ok = (d.min(axis=1) >= exclude_km) & (pop > 0)
    if kecamatan:
        ok &= cells["kecamatan"].isin(kecamatan).to_numpy()
    cand = np.flatnonzero(ok)
    if cand.size == 0:
        raise ValueError("Tidak ada sel kandidat yang memenuhi syarat. Coba perluas pilihan kecamatan.")

    nearest = ds.tt_pkm.min(axis=1)
    cover0 = nearest <= cover_min
    tt_cand = ds.tt_cell[:, cand]
    cover_cand = tt_cand <= cover_min
    W_exist = zone_weights(ds.tt_pkm, t0)
    W_cand = zone_weights(tt_cand, t0)
    cap = pkm["capacity"].to_numpy(dtype=np.float64)
    A0, _ = e2sfca(pop, W_exist, cap)

    k = min(n_neighbors, cand.size - 1) if cand.size > 1 else 1
    tt_cc = ds.tt_cell[np.ix_(cand, cand)].copy()
    np.fill_diagonal(tt_cc, np.inf)
    neighbors = np.argsort(tt_cc, axis=1)[:, :k] if cand.size > 1 else np.zeros((1, 1), dtype=int)

    return LocationProblem(pop=pop, candidates=cand, cover0=cover0, cover_cand=cover_cand,
                           W_exist=W_exist, W_cand=W_cand, cap_exist=cap, gini0=gini(A0, pop),
                           cover_min=cover_min, t0=t0, neighbors=neighbors)


@dataclass
class GAResult:
    selection: list[int]          # indeks kandidat (bukan indeks sel)
    sites: list[int]              # indeks sel
    fitness: float
    covered_pop: float
    covered_pct: float
    gini_after: float
    history: list[dict] = field(default_factory=list)
    evaluations: int = 0
    runtime_s: float = 0.0
    generations_run: int = 0
    params: dict = field(default_factory=dict)


class GeneticOptimizer:
    """Algoritma genetika untuk memilih p lokasi dari kandidat.

    Individu  : himpunan p indeks kandidat yang unik.
    Kebugaran : proporsi penduduk terlayani <= cover_min  -  gini_penalty x (Gini sesudah - Gini sebelum).
    Operator  : seleksi turnamen, crossover gabungan gen induk, mutasi acak atau lokal, elitisme.
    """

    def __init__(self, problem: LocationProblem, p: int, pop_size: int = 60, generations: int = 150,
                 tournament: int = 3, crossover_rate: float = 0.9, mutation_rate: float = 0.3,
                 elite: int = 2, patience: int = 40, gini_penalty: float = 0.5, seed: int = 42):
        if p < 1:
            raise ValueError("Jumlah lokasi baru minimal 1.")
        if p > problem.n_candidates:
            raise ValueError(f"Jumlah lokasi ({p}) melebihi jumlah kandidat ({problem.n_candidates}).")
        self.pb = problem
        self.p = p
        self.pop_size = max(pop_size, 4)
        self.generations = generations
        self.tournament = tournament
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elite = elite
        self.patience = patience
        self.gini_penalty = gini_penalty
        self.rng = np.random.default_rng(seed)
        self.total_pop = problem.pop.sum()
        self._cache: dict[tuple, tuple[float, float, float]] = {}
        self.params = dict(p=p, pop_size=self.pop_size, generations=generations, tournament=tournament,
                           crossover_rate=crossover_rate, mutation_rate=mutation_rate, elite=elite,
                           patience=patience, gini_penalty=gini_penalty, seed=seed)
        # bobot sampling heuristik: penduduk belum terlayani yang dapat dijangkau tiap kandidat
        gain = (problem.pop * ~problem.cover0) @ problem.cover_cand
        self._gain_p = (gain + 1) / (gain + 1).sum()

    def evaluate(self, ind: tuple) -> tuple[float, float, float]:
        key = tuple(sorted(ind))
        if key not in self._cache:
            cov = self.pb.covered_pop(key)
            g = self.pb.gini_after(key) if self.gini_penalty > 0 else float("nan")
            fit = cov / self.total_pop
            if self.gini_penalty > 0:
                fit -= self.gini_penalty * (g - self.pb.gini0)
            self._cache[key] = (fit, cov, g)
        return self._cache[key]

    def _random_ind(self, heuristic: bool = False) -> tuple:
        c = self.pb.n_candidates
        if heuristic:
            return tuple(sorted(self.rng.choice(c, self.p, replace=False, p=self._gain_p)))
        return tuple(sorted(self.rng.choice(c, self.p, replace=False)))

    def _select(self, population: list[tuple]) -> tuple:
        idx = self.rng.choice(len(population), self.tournament, replace=False)
        return max((population[i] for i in idx), key=lambda ind: self.evaluate(ind)[0])

    def _crossover(self, a: tuple, b: tuple) -> tuple:
        if self.rng.random() > self.crossover_rate:
            return a
        pool = np.array(sorted(set(a) | set(b)))
        child = set(self.rng.choice(pool, min(self.p, len(pool)), replace=False).tolist())
        while len(child) < self.p:
            child.add(int(self.rng.integers(self.pb.n_candidates)))
        return tuple(sorted(child))

    def _mutate(self, ind: tuple) -> tuple:
        if self.rng.random() > self.mutation_rate:
            return ind
        genes = list(ind)
        pos = int(self.rng.integers(len(genes)))
        for _ in range(20):
            if self.rng.random() < 0.5:   # mutasi lokal: geser ke kandidat terdekat
                nb = self.pb.neighbors[genes[pos]]
                new = int(nb[self.rng.integers(len(nb))])
            else:                         # mutasi acak
                new = int(self.rng.integers(self.pb.n_candidates))
            if new not in genes:
                genes[pos] = new
                break
        return tuple(sorted(genes))

    def run(self, progress=None) -> GAResult:
        t_start = time.perf_counter()
        n_heur = self.pop_size // 3
        population = [self._random_ind(heuristic=i < n_heur) for i in range(self.pop_size)]
        best, best_fit, stale, history = None, -np.inf, 0, []
        gen = 0
        for gen in range(1, self.generations + 1):
            scored = sorted(population, key=lambda ind: self.evaluate(ind)[0], reverse=True)
            fits = [self.evaluate(ind)[0] for ind in scored]
            if fits[0] > best_fit + 1e-12:
                best, best_fit, stale = scored[0], fits[0], 0
            else:
                stale += 1
            _, cov, _ = self.evaluate(best)
            history.append({"generation": gen, "best_fitness": best_fit, "mean_fitness": float(np.mean(fits)),
                            "best_covered_pct": cov / self.total_pop * 100})
            if progress:
                progress(gen, self.generations, best_fit)
            if stale >= self.patience:
                break
            nxt = scored[: self.elite]
            while len(nxt) < self.pop_size:
                child = self._crossover(self._select(scored), self._select(scored))
                nxt.append(self._mutate(child))
            population = nxt

        fit, cov, g = self.evaluate(best)
        if np.isnan(g):
            g = self.pb.gini_after(best)
        return GAResult(selection=list(best), sites=[int(self.pb.candidates[i]) for i in best], fitness=fit,
                        covered_pop=cov, covered_pct=cov / self.total_pop * 100, gini_after=g,
                        history=history, evaluations=len(self._cache),
                        runtime_s=time.perf_counter() - t_start, generations_run=gen, params=self.params)
