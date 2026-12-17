"""Satu skenario rekomendasi: optimasi lokasi lalu perbandingan sebelum-sesudah."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .access import AccessResult, compute_access
from .insights import scenario_insights
from .optimizer import GAResult, GeneticOptimizer, LocationProblem, build_problem


@dataclass
class ScenarioResult:
    p: int
    cover_min: float
    t0: float
    kecamatan: list[str] | None
    ga: GAResult
    problem: LocationProblem
    before: AccessResult
    after: AccessResult
    sites: pd.DataFrame
    gained_kelurahan: pd.DataFrame
    insights: list[str]


def run_scenario(ds, p: int, cover_min: float = config.COVER_MIN, t0: float = config.CATCHMENT_MIN,
                 kecamatan: list[str] | None = None, ga_params: dict | None = None,
                 before: AccessResult | None = None, progress=None) -> ScenarioResult:
    params = {**config.GA_DEFAULTS, **(ga_params or {})}
    pb = build_problem(ds, cover_min=cover_min, t0=t0, kecamatan=kecamatan or None)
    ga = GeneticOptimizer(pb, p, **params).run(progress=progress)
    before = before or compute_access(ds, t0=t0, cover_min=cover_min)
    after = compute_access(ds, t0=t0, cover_min=cover_min, new_sites=ga.sites)

    cells = ds.cells
    newly = after.cells["covered"].to_numpy() & ~before.cells["covered"].to_numpy()
    rows = []
    for rank, site in enumerate(ga.sites, start=1):
        reach = ds.tt_cell[:, site] <= cover_min
        c = cells.iloc[site]
        rows.append({
            "no": rank, "cell_id": int(c.cell_id), "kelurahan": c.kelurahan, "kecamatan": c.kecamatan,
            "lat": round(float(c.lat), 6), "lon": round(float(c.lon), 6),
            "penduduk_baru_terlayani": float(cells["pop"].to_numpy()[reach & newly].sum()),
            "penduduk_dalam_jangkauan": float(cells["pop"].to_numpy()[reach].sum()),
            "tautan_google_maps": f"https://www.google.com/maps/search/?api=1&query={c.lat:.6f},{c.lon:.6f}",
        })
    sites = pd.DataFrame(rows).sort_values("penduduk_baru_terlayani", ascending=False).reset_index(drop=True)
    sites["no"] = range(1, len(sites) + 1)

    gained = (pd.DataFrame({"kelurahan": cells["kelurahan"], "kecamatan": cells["kecamatan"],
                            "gain_pop": np.where(newly, cells["pop"], 0.0)})
              .groupby(["kelurahan", "kecamatan"], as_index=False)["gain_pop"].sum())
    kb = before.kelurahan.set_index("kelurahan")["score"]
    ka = after.kelurahan.set_index("kelurahan")["score"]
    gained["score_before"] = gained["kelurahan"].map(kb)
    gained["score_after"] = gained["kelurahan"].map(ka)
    gained["score_change"] = gained["score_after"] - gained["score_before"]
    gained = gained[(gained["gain_pop"] > 0) | (gained["score_change"] > 1e-9)]
    gained = gained.sort_values(["gain_pop", "score_change"], ascending=False).reset_index(drop=True)

    ins = scenario_insights(before.summary, after.summary, len(ga.sites), gained[gained["gain_pop"] > 0])
    return ScenarioResult(p=p, cover_min=cover_min, t0=t0, kecamatan=kecamatan, ga=ga, problem=pb,
                          before=before, after=after, sites=sites, gained_kelurahan=gained, insights=ins)
