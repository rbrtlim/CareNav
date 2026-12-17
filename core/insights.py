"""Kalimat insight yang disusun dari angka hasil perhitungan (proposal 3.3g).

Setiap kalimat hanya berisi angka yang dihitung sistem, sehingga dapat ditelusuri ke datanya.
"""
from __future__ import annotations

import pandas as pd

from . import config
from .fmt import num, pct


def baseline_insights(summary: dict, kel: pd.DataFrame, clusters=None) -> list[str]:
    out = []
    out.append(f"{pct(summary['pct_covered'])} penduduk dapat menjangkau puskesmas dalam "
               f"{num(summary['cover_min'])} menit. Sisanya, sekitar "
               f"{num(summary['pop_total'] * (100 - summary['pct_covered']) / 100)} jiwa, menempuh waktu lebih lama.")
    worst = kel.nsmallest(3, "score")
    names = ", ".join(worst["kelurahan"])
    out.append(f"Tiga kelurahan dengan skor akses terendah adalah {names}.")
    if summary["pct_burden"] > 0:
        out.append(f"{pct(summary['pct_burden'])} penduduk menanggung beban perjalanan lebih dari "
                   f"{config.BURDEN_MIN} menit ke puskesmas terdekat.")
    if clusters is not None:
        worst_cl = clusters.profile.iloc[-1]
        out.append(f"Klaster \"{worst_cl['cluster_name']}\" berisi {int(worst_cl['n_kelurahan'])} kelurahan "
                   f"dengan {num(worst_cl['pop'])} penduduk dan perlu diprioritaskan.")
    return out


def scenario_insights(before: dict, after: dict, n_sites: int, gained_kel: pd.DataFrame) -> list[str]:
    gained_pop = (after["pct_covered"] - before["pct_covered"]) / 100 * before["pop_total"]
    out = [f"Dengan {n_sites} lokasi layanan baru, penduduk terlayani dalam {num(before['cover_min'])} menit "
           f"naik dari {pct(before['pct_covered'])} menjadi {pct(after['pct_covered'])}, "
           f"atau bertambah sekitar {num(gained_pop)} jiwa."]
    dg = after["gini"] - before["gini"]
    arah = "turun" if dg < 0 else "naik"
    out.append(f"Koefisien Gini skor akses {arah} dari {num(before['gini'], 3)} menjadi {num(after['gini'], 3)}, "
               f"{'artinya akses menjadi lebih merata' if dg < 0 else 'artinya pemerataan belum membaik'}.")
    out.append(f"Waktu tempuh rata-rata ke layanan terdekat berubah dari {num(before['mean_nearest_min'], 1)} "
               f"menjadi {num(after['mean_nearest_min'], 1)} menit.")
    if not gained_kel.empty:
        top = gained_kel.head(3)
        parts = [f"{r.kelurahan} (+{num(r.gain_pop)} jiwa)" for r in top.itertuples()]
        out.append("Kelurahan yang paling diuntungkan: " + ", ".join(parts) + ".")
    return out
