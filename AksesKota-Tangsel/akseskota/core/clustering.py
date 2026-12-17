"""Klasterisasi kelurahan menurut profil kesenjangan dengan K-Means (proposal 3.3d)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config
from .fmt import num, pct

FEATURES = {
    "score": "Skor akses (per 10.000 penduduk)",
    "pct_burden": "Penduduk > 20 menit (%)",
    "nearest_min": "Waktu tempuh rata-rata (menit)",
    "density": "Kepadatan (jiwa/km²)",
}

# Nama klaster diurutkan dari akses terbaik ke terburuk; dipilih sesuai jumlah klaster.
CLUSTER_NAMES = {
    3: ["Akses Baik", "Akses Sedang", "Prioritas Tinggi"],
    4: ["Akses Baik", "Akses Sedang", "Perlu Perhatian", "Prioritas Tinggi"],
    5: ["Akses Sangat Baik", "Akses Baik", "Akses Sedang", "Perlu Perhatian", "Prioritas Tinggi"],
    6: ["Akses Sangat Baik", "Akses Baik", "Akses Sedang", "Perlu Perhatian", "Kurang Terlayani",
        "Prioritas Tinggi"],
}


@dataclass
class ClusterResult:
    k: int
    labels: np.ndarray            # label terurut: 0 = akses terbaik, k-1 = prioritas tertinggi
    names: list[str]
    silhouettes: dict[int, float]
    silhouette: float
    profile: pd.DataFrame         # rata-rata fitur per klaster
    table: pd.DataFrame           # kelurahan + label + nama klaster
    auto_k: bool


def _access_index(df: pd.DataFrame) -> np.ndarray:
    """Indeks gabungan untuk mengurutkan klaster: makin tinggi makin baik aksesnya."""
    z = (df - df.mean()) / df.std(ddof=0).replace(0, 1)
    return (z["score"] - z["pct_burden"] - z["nearest_min"]).to_numpy()


def run_kmeans(kel: pd.DataFrame, k: int | None = None, seed: int = 42) -> ClusterResult:
    X_raw = kel[list(FEATURES)].astype(float)
    X = StandardScaler().fit_transform(X_raw)
    n = len(kel)
    k_lo, k_hi = config.K_RANGE
    k_hi = min(k_hi, n - 1)
    sils: dict[int, float] = {}
    fits: dict[int, KMeans] = {}
    for kk in range(k_lo, k_hi + 1):
        km = KMeans(n_clusters=kk, n_init=10, random_state=seed).fit(X)
        fits[kk] = km
        sils[kk] = float(silhouette_score(X, km.labels_)) if len(set(km.labels_)) > 1 else -1.0
    auto = k is None
    if auto:
        k = max(sils, key=sils.get)
    km = fits[k]

    # Urutkan klaster dari akses terbaik ke terburuk agar label konsisten dan bermakna.
    prof_raw = X_raw.groupby(km.labels_).mean()
    order = np.argsort(-_access_index(prof_raw))
    remap = {old: new for new, old in enumerate(prof_raw.index[order])}
    labels = np.array([remap[l] for l in km.labels_])
    names = CLUSTER_NAMES[k]

    table = kel.copy()
    table["cluster"] = labels
    table["cluster_name"] = [names[l] for l in labels]
    profile = table.groupby("cluster").agg(
        cluster_name=("cluster_name", "first"), n_kelurahan=("kelurahan", "count"), pop=("pop", "sum"),
        **{f: (f, "mean") for f in FEATURES}).reset_index()
    return ClusterResult(k=k, labels=labels, names=names, silhouettes=sils, silhouette=sils[k],
                         profile=profile, table=table, auto_k=auto)


def match_labels(ref: np.ndarray, other: np.ndarray, k: int) -> np.ndarray:
    """Menyamakan penomoran label `other` dengan `ref` (metode Hungaria)."""
    cont = np.zeros((k, k))
    for a, b in zip(ref, other):
        cont[a, b] += 1
    row, col = linear_sum_assignment(-cont)
    mapping = {c: r for r, c in zip(row, col)}
    return np.array([mapping.get(b, b) for b in other])


def stability(kel: pd.DataFrame, k: int, n_seeds: int = config.STABILITY_SEEDS) -> dict:
    """Persentase kelurahan yang tetap berada di klaster yang sama pada beberapa seed acak."""
    X = StandardScaler().fit_transform(kel[list(FEATURES)].astype(float))
    runs = [KMeans(n_clusters=k, n_init=1, random_state=s).fit_predict(X) for s in range(n_seeds)]
    ref = runs[0]
    agree = [np.mean(match_labels(ref, r, k) == ref) for r in runs[1:]]
    # kelurahan yang labelnya identik di semua seed
    aligned = np.vstack([ref] + [match_labels(ref, r, k) for r in runs[1:]])
    all_same = np.mean((aligned == aligned[0]).all(axis=0))
    return {"mean_agreement_pct": float(np.mean(agree) * 100), "all_seeds_same_pct": float(all_same * 100),
            "n_seeds": n_seeds}


def describe_cluster(row: pd.Series) -> str:
    return (f"Skor akses rata-rata {num(row['score'], 2)} per 10.000 penduduk, waktu tempuh rata-rata "
            f"{num(row['nearest_min'], 1)} menit, {pct(row['pct_burden'])} penduduk menempuh lebih dari "
            f"{config.BURDEN_MIN} menit, kepadatan {num(row['density'])} jiwa/km².")
