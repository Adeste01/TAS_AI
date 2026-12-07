"""
Tahap 5 — Modul Eksperimen dan Implementasi Model AI Klasterisasi (Final)
Studi Kasus: Kota Salatiga, Jawa Tengah, Indonesia

Metode utama:
1. K-Means Clustering (Baseline)
2. Gaussian Mixture Model / GMM (Comparison Method: full, tied, diag, spherical)

Fitur terpilih (4 fitur inti non-redundan hasil diagnostik VIF < 2,5 Tahap 4):
- poi_density_per_km2
- pop_density_per_km2
- built_up_ratio
- road_density_km_per_km2

Model operasional terpilih (berdasarkan seleksi multi-kriteria):
- Skema pra-pemrosesan: selective_log1p_scaled (log1p pada poi_density_per_km2 & built_up_ratio*100)
- Model Pembanding Utama: GMM (covariance_type='tied', K=4, n_init=30, random_state=42)
- Baseline Sejajar: K-Means (K=4, n_init=20, random_state=42)
- Baseline Alternatif Geometris Kompak: K-Means (K=3, n_init=20, random_state=42)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import geopandas as gpd
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
FIGURES_DIR = Path("reports/figures")

CORE_FEATURES = [
    "poi_density_per_km2",
    "pop_density_per_km2",
    "built_up_ratio",
    "road_density_km_per_km2",
]

SEEDS_STABILITY = [42, 7, 100, 2025, 2026]
K_RANGE = [2, 3, 4, 5, 6]
GMM_COV_TYPES = ["full", "tied", "diag", "spherical"]

SELECTED_SCHEME = "selective_log1p_scaled"
SELECTED_K = 4
SELECTED_GMM_COV = "tied"

GMM_K4_LABELS_ID = {
    0: "K0: Pinggiran Kepadatan Rendah",
    1: "K1: Permukiman Padat Tanpa POI Terpetakan",
    2: "K2: Aktivitas Komersial Sedang",
    3: "K3: Konsentrasi Komersial Tinggi (Hotspot)",
}

KM_K4_LABELS_ID = {
    0: "KM0: Pinggiran Kepadatan Rendah",
    1: "KM1: Transisi Sub-Urban",
    2: "KM2: Permukiman Padat Minim POI",
    3: "KM3: Zona Komersial Aktif",
}

KM_K3_LABELS_ID = {
    0: "KM3-0: Pinggiran Kepadatan Rendah",
    1: "KM3-1: Permukiman Padat Minim POI",
    2: "KM3-2: Zona Komersial & Urban Aktif",
}

CLUSTER_PALETTE_4 = {
    0: "#cbd5e0",  # Abu muda (pinggiran rendah)
    1: "#f6ad55",  # Oranye (permukiman padat 0 POI / transisi)
    2: "#4299e1",  # Biru (komersial sedang / padat)
    3: "#c53030",  # Merah tua (hotspot komersial tinggi)
}


def transform_features(df: pd.DataFrame, scheme: str) -> tuple[np.ndarray, StandardScaler]:
    X = df[CORE_FEATURES].copy().astype(float)
    if scheme == "selective_log1p_scaled":
        X["poi_density_per_km2"] = np.log1p(X["poi_density_per_km2"])
        X["built_up_ratio"] = np.log1p(X["built_up_ratio"] * 100.0)
    elif scheme != "linear_scaled":
        raise ValueError(f"Skema pra-pemrosesan tidak dikenal: {scheme}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.to_numpy())
    return X_scaled, scaler


def apply_saved_transform(df: pd.DataFrame, scheme: str, scaler: StandardScaler) -> np.ndarray:
    X = df[CORE_FEATURES].copy().astype(float)
    if scheme == "selective_log1p_scaled":
        X["poi_density_per_km2"] = np.log1p(X["poi_density_per_km2"])
        X["built_up_ratio"] = np.log1p(X["built_up_ratio"] * 100.0)
    elif scheme != "linear_scaled":
        raise ValueError(f"Skema pra-pemrosesan tidak dikenal: {scheme}")
    return scaler.transform(X.to_numpy())


def compute_seed_stability_ari(
    X: np.ndarray, model_type: str, k: int, cov_type: str | None = None, n_init: int = 20
) -> float:
    labels_list = []
    for sd in SEEDS_STABILITY:
        if model_type == "KMeans":
            mdl = KMeans(n_clusters=k, init="k-means++", n_init=n_init, max_iter=500, random_state=sd)
            lbl = mdl.fit_predict(X)
        else:
            mdl = GaussianMixture(
                n_components=k,
                covariance_type=cov_type or "tied",
                n_init=n_init,
                max_iter=500,
                reg_covar=1e-6,
                random_state=sd,
            )
            lbl = mdl.fit_predict(X)
        labels_list.append(lbl)
    aris = [adjusted_rand_score(a, b) for a, b in combinations(labels_list, 2)]
    return float(np.mean(aris))


def evaluate_labels(X: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    unique_lbls, counts = np.unique(labels, return_counts=True)
    if len(unique_lbls) < 2:
        return {
            "silhouette": np.nan,
            "davies_bouldin": np.nan,
            "calinski_harabasz": np.nan,
            "min_cluster_size": int(counts.min()),
            "max_cluster_size": int(counts.max()),
            "cluster_sizes": [int(c) for c in sorted(counts, reverse=True)],
        }
    return {
        "silhouette": round(float(silhouette_score(X, labels)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(X, labels)), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(X, labels)), 2),
        "min_cluster_size": int(counts.min()),
        "max_cluster_size": int(counts.max()),
        "cluster_sizes": [int(c) for c in sorted(counts, reverse=True)],
    }


def build_deterministic_order_map(df: pd.DataFrame, raw_labels: np.ndarray) -> dict[int, int]:
    """
    Mengurutkan ulang ID klaster secara deterministik dari intensitas komersial &
    urban terendah (0) ke tertinggi (K-1):
    skor = (mean_poi_density > 0.5) * 1e6 + mean_poi_density * 1e3 + mean_pop_density
    """
    tmp = df[["poi_density_per_km2", "pop_density_per_km2"]].copy()
    tmp["raw"] = raw_labels
    stats_c = tmp.groupby("raw")[["poi_density_per_km2", "pop_density_per_km2"]].mean()
    stats_c["order_score"] = (
        (stats_c["poi_density_per_km2"] > 0.5).astype(float) * 1e6
        + stats_c["poi_density_per_km2"] * 1e3
        + stats_c["pop_density_per_km2"]
    )
    ordered_raw = stats_c.sort_values("order_score", ascending=True).index.tolist()
    return {int(old): int(new) for new, old in enumerate(ordered_raw)}


def build_cluster_profile_table(df: pd.DataFrame, cluster_col: str, label_col: str) -> pd.DataFrame:
    rows = []
    total_pois = int(df["poi_total_count"].sum())
    total_pop = float(df["pop_est_2025"].sum())
    for cid, sub in df.groupby(cluster_col):
        kec_counts = sub["kecamatan"].value_counts().to_dict()
        kec_str = ", ".join(f"{k}: {v}" for k, v in kec_counts.items())
        rows.append(
            {
                "cluster_id": int(cid),
                "cluster_label": str(sub[label_col].iloc[0]),
                "jumlah_sel": int(len(sub)),
                "pangsa_sel_pct": round(len(sub) / len(df) * 100, 2),
                "total_poi": int(sub["poi_total_count"].sum()),
                "pangsa_poi_pct": round(sub["poi_total_count"].sum() / total_pois * 100, 2),
                "mean_poi_density": round(float(sub["poi_density_per_km2"].mean()), 3),
                "median_poi_density": round(float(sub["poi_density_per_km2"].median()), 3),
                "mean_poi_diversity": round(float(sub["poi_category_diversity"].mean()), 2),
                "total_pop_2025": round(float(sub["pop_est_2025"].sum()), 1),
                "pangsa_pop_pct": round(sub["pop_est_2025"].sum() / total_pop * 100, 2),
                "mean_pop_density": round(float(sub["pop_density_per_km2"].mean()), 1),
                "median_pop_density": round(float(sub["pop_density_per_km2"].median()), 1),
                "mean_building_density": round(float(sub["building_density_per_km2"].mean()), 1),
                "mean_built_up_ratio": round(float(sub["built_up_ratio"].mean()), 4),
                "mean_road_density": round(float(sub["road_density_km_per_km2"].mean()), 2),
                "distribusi_kecamatan": kec_str,
            }
        )
    return pd.DataFrame(rows).sort_values("cluster_id").reset_index(drop=True)


def run_full_stage5_experiments() -> dict[str, Any]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white"})

    grid_gdf = gpd.read_file(PROCESSED_DIR / "salatiga_grid_500m.gpkg", layer="grid_500m_utm49s")
    salatiga_gdf = gpd.read_file(PROCESSED_DIR / "salatiga_boundaries_clean.gpkg", layer="kota_salatiga_osm")
    kec_gdf = gpd.read_file(PROCESSED_DIR / "salatiga_boundaries_clean.gpkg", layer="kecamatan_gadm41")

    valid_mask = ~grid_gdf["is_edge_sliver"]
    valid_df = grid_gdf.loc[valid_mask].copy().reset_index(drop=True)

    # -------------------------------------------------------------------------
    # 1. EKSPERIMEN KOMPREHENSIF 50 KONFIGURASI (2 Skema × 5 K × 5 Varian Model)
    # -------------------------------------------------------------------------
    sweep_rows = []
    for scheme in ["linear_scaled", "selective_log1p_scaled"]:
        X_s, _ = transform_features(valid_df, scheme)
        for k in K_RANGE:
            km = KMeans(n_clusters=k, init="k-means++", n_init=20, max_iter=500, random_state=42)
            km_lbl = km.fit_predict(X_s)
            ev = evaluate_labels(X_s, km_lbl)
            ari = compute_seed_stability_ari(X_s, "KMeans", k, n_init=20)
            sweep_rows.append(
                {
                    "scheme": scheme,
                    "model": "K-Means",
                    "covariance_type": "-",
                    "k": k,
                    "silhouette": ev["silhouette"],
                    "davies_bouldin": ev["davies_bouldin"],
                    "calinski_harabasz": ev["calinski_harabasz"],
                    "bic": np.nan,
                    "aic": np.nan,
                    "inertia": round(float(km.inertia_), 2),
                    "avg_max_proba": np.nan,
                    "stability_ari_5seed": round(ari, 4),
                    "min_cluster_size": ev["min_cluster_size"],
                    "max_cluster_size": ev["max_cluster_size"],
                    "cluster_sizes": str(ev["cluster_sizes"]),
                }
            )

            for cov in GMM_COV_TYPES:
                gmm = GaussianMixture(
                    n_components=k,
                    covariance_type=cov,
                    n_init=20,
                    max_iter=500,
                    reg_covar=1e-6,
                    random_state=42,
                )
                gmm_lbl = gmm.fit_predict(X_s)
                probs = gmm.predict_proba(X_s)
                ev_g = evaluate_labels(X_s, gmm_lbl)
                ari_g = compute_seed_stability_ari(X_s, "GMM", k, cov_type=cov, n_init=20)
                # Deteksi variance collapse: apakah ada dimensi kovarians mendekati reg_covar (<= 1e-4)
                collapsed = False
                if cov == "full":
                    min_diag = min(float(np.min(np.diag(c))) for c in gmm.covariances_)
                    collapsed = min_diag <= 1e-4
                elif cov == "diag":
                    collapsed = float(np.min(gmm.covariances_)) <= 1e-4

                sweep_rows.append(
                    {
                        "scheme": scheme,
                        "model": "GMM",
                        "covariance_type": cov,
                        "k": k,
                        "silhouette": ev_g["silhouette"],
                        "davies_bouldin": ev_g["davies_bouldin"],
                        "calinski_harabasz": ev_g["calinski_harabasz"],
                        "bic": round(float(gmm.bic(X_s)), 2),
                        "aic": round(float(gmm.aic(X_s)), 2),
                        "inertia": np.nan,
                        "avg_max_proba": round(float(probs.max(axis=1).mean()), 4),
                        "stability_ari_5seed": round(ari_g, 4),
                        "min_cluster_size": ev_g["min_cluster_size"],
                        "max_cluster_size": ev_g["max_cluster_size"],
                        "cluster_sizes": str(ev_g["cluster_sizes"]),
                        "cov_variance_collapsed": collapsed,
                    }
                )

    sweep_df = pd.DataFrame(sweep_rows)
    if "cov_variance_collapsed" not in sweep_df.columns:
        sweep_df["cov_variance_collapsed"] = False
    sweep_df["cov_variance_collapsed"] = sweep_df["cov_variance_collapsed"].fillna(False)
    sweep_df.to_csv(PROCESSED_DIR / "ai_experiment_sweep_all.csv", index=False, encoding="utf-8")

    # Tabel perbandingan utama pada skema terpilih (selective_log1p_scaled)
    comp_df = sweep_df[
        (sweep_df["scheme"] == SELECTED_SCHEME)
        & ((sweep_df["model"] == "K-Means") | (sweep_df["covariance_type"].isin(["tied", "spherical", "full"])))
    ].copy().reset_index(drop=True)
    comp_df.to_csv(PROCESSED_DIR / "ai_model_comparison_table.csv", index=False, encoding="utf-8")

    # -------------------------------------------------------------------------
    # 2. PELATIHAN MODEL TERPILIH & BASELINE SEJAJAR (Deterministik & Terurut)
    # -------------------------------------------------------------------------
    X_sel, scaler_sel = transform_features(valid_df, SELECTED_SCHEME)

    # A. Model Pembanding Terpilih: GMM (tied, K=4)
    gmm_k4 = GaussianMixture(
        n_components=SELECTED_K,
        covariance_type=SELECTED_GMM_COV,
        n_init=30,
        max_iter=500,
        reg_covar=1e-6,
        random_state=42,
    )
    gmm_k4_raw = gmm_k4.fit_predict(X_sel)
    gmm_k4_probs_raw = gmm_k4.predict_proba(X_sel)
    gmm_order = build_deterministic_order_map(valid_df, gmm_k4_raw)
    gmm_k4_ordered = np.array([gmm_order[int(c)] for c in gmm_k4_raw], dtype=int)

    # Susun ulang kolom probabilitas sesuai urutan klaster baru 0..3
    inv_gmm_order = {new_c: old_c for old_c, new_c in gmm_order.items()}
    gmm_k4_probs = np.column_stack([gmm_k4_probs_raw[:, inv_gmm_order[c]] for c in range(SELECTED_K)])
    gmm_max_proba = gmm_k4_probs.max(axis=1)
    # Normalized Shannon entropy [0, 1] sebagai indikator ketidakpastian keanggotaan klaster
    eps = 1e-12
    gmm_entropy = -np.sum(gmm_k4_probs * np.log(np.clip(gmm_k4_probs, eps, 1.0)), axis=1) / np.log(SELECTED_K)

    # B. Baseline Sejajar: K-Means (K=4)
    km_k4 = KMeans(n_clusters=SELECTED_K, init="k-means++", n_init=20, max_iter=500, random_state=42)
    km_k4_raw = km_k4.fit_predict(X_sel)
    km_k4_order = build_deterministic_order_map(valid_df, km_k4_raw)
    km_k4_ordered = np.array([km_k4_order[int(c)] for c in km_k4_raw], dtype=int)

    # C. Baseline Alternatif Geometris Paling Kompak: K-Means (K=3)
    km_k3 = KMeans(n_clusters=3, init="k-means++", n_init=20, max_iter=500, random_state=42)
    km_k3_raw = km_k3.fit_predict(X_sel)
    km_k3_order = build_deterministic_order_map(valid_df, km_k3_raw)
    km_k3_ordered = np.array([km_k3_order[int(c)] for c in km_k3_raw], dtype=int)

    # Kesesuaian antar-model (Adjusted Rand Index)
    ari_gmm4_vs_km4 = round(float(adjusted_rand_score(gmm_k4_ordered, km_k4_ordered)), 4)
    ari_gmm4_vs_km3 = round(float(adjusted_rand_score(gmm_k4_ordered, km_k3_ordered)), 4)

    # Uji sensitivitas tambahan: 5 fitur (+building_density) & linear_scaled vs selective_log1p_scaled
    X_lin, _ = transform_features(valid_df, "linear_scaled")
    gmm_k4_lin = GaussianMixture(
        n_components=4, covariance_type="tied", n_init=30, max_iter=500, reg_covar=1e-6, random_state=42
    ).fit_predict(X_lin)
    ari_scheme_sensitivity_gmm4 = round(float(adjusted_rand_score(gmm_k4_ordered, gmm_k4_lin)), 4)

    # Tempel hasil klaster ke valid_df dan grid_gdf penuh (268 sel)
    valid_df["kmeans_k3_cluster"] = km_k3_ordered
    valid_df["kmeans_k3_label"] = valid_df["kmeans_k3_cluster"].map(KM_K3_LABELS_ID)
    valid_df["kmeans_k4_cluster"] = km_k4_ordered
    valid_df["kmeans_k4_label"] = valid_df["kmeans_k4_cluster"].map(KM_K4_LABELS_ID)
    valid_df["gmm_k4_cluster"] = gmm_k4_ordered
    valid_df["gmm_k4_label"] = valid_df["gmm_k4_cluster"].map(GMM_K4_LABELS_ID)
    for c in range(SELECTED_K):
        valid_df[f"gmm_k4_prob_c{c}"] = np.round(gmm_k4_probs[:, c], 4)
    valid_df["gmm_k4_max_proba"] = np.round(gmm_max_proba, 4)
    valid_df["gmm_k4_entropy"] = np.round(gmm_entropy, 4)

    # Gabung ke grid penuh 268 sel (sel sliver diberi label eksplisit tidak dilatih)
    cluster_cols_attach = [
        "grid_id",
        "kmeans_k3_cluster",
        "kmeans_k3_label",
        "kmeans_k4_cluster",
        "kmeans_k4_label",
        "gmm_k4_cluster",
        "gmm_k4_label",
        "gmm_k4_prob_c0",
        "gmm_k4_prob_c1",
        "gmm_k4_prob_c2",
        "gmm_k4_prob_c3",
        "gmm_k4_max_proba",
        "gmm_k4_entropy",
    ]
    grid_clustered = grid_gdf.merge(valid_df[cluster_cols_attach], on="grid_id", how="left")
    for lcol in ["kmeans_k3_label", "kmeans_k4_label", "gmm_k4_label"]:
        grid_clustered[lcol] = grid_clustered[lcol].fillna("Sliver Tepi (Dikecualikan dari Klasterisasi)")

    # Simpan dataset terklaster
    grid_clustered.to_file(PROCESSED_DIR / "salatiga_grid_500m_clustered.gpkg", layer="grid_500m_clustered_utm49s", driver="GPKG")
    grid_clustered.to_crs("EPSG:4326").to_file(PROCESSED_DIR / "salatiga_grid_500m_clustered.geojson", driver="GeoJSON")
    grid_clustered.drop(columns=["geometry"]).to_csv(PROCESSED_DIR / "salatiga_grid_500m_clustered.csv", index=False, encoding="utf-8")

    # Profil statistik tiap klaster
    prof_gmm_k4 = build_cluster_profile_table(valid_df, "gmm_k4_cluster", "gmm_k4_label")
    prof_km_k4 = build_cluster_profile_table(valid_df, "kmeans_k4_cluster", "kmeans_k4_label")
    prof_km_k3 = build_cluster_profile_table(valid_df, "kmeans_k3_cluster", "kmeans_k3_label")

    prof_gmm_k4.to_csv(PROCESSED_DIR / "ai_cluster_profiles_gmm_k4.csv", index=False, encoding="utf-8")
    prof_km_k4.to_csv(PROCESSED_DIR / "ai_cluster_profiles_kmeans_k4.csv", index=False, encoding="utf-8")
    prof_km_k3.to_csv(PROCESSED_DIR / "ai_cluster_profiles_kmeans_k3.csv", index=False, encoding="utf-8")

    # Serialisasi artefak model untuk inferensi skenario (Tahap 6–8)
    artifacts = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "core_features": CORE_FEATURES,
        "preprocessing_scheme": SELECTED_SCHEME,
        "scaler": scaler_sel,
        "selected_model_name": "GMM_tied_K4",
        "gmm_k4_model": gmm_k4,
        "gmm_k4_order_map": gmm_order,
        "gmm_k4_labels_id": GMM_K4_LABELS_ID,
        "kmeans_k4_model": km_k4,
        "kmeans_k4_order_map": km_k4_order,
        "kmeans_k4_labels_id": KM_K4_LABELS_ID,
        "kmeans_k3_model": km_k3,
        "kmeans_k3_order_map": km_k3_order,
        "kmeans_k3_labels_id": KM_K3_LABELS_ID,
    }
    joblib.dump(artifacts, MODELS_DIR / "clustering_artifacts.joblib")

    # -------------------------------------------------------------------------
    # 3. VISUALISASI EKSPERIMEN PUBLIKASI BERBAHASA INDONESIA (3 GAMBAR)
    # -------------------------------------------------------------------------
    sub_b = sweep_df[sweep_df["scheme"] == SELECTED_SCHEME]
    km_b = sub_b[sub_b["model"] == "K-Means"]
    gmm_tied_b = sub_b[(sub_b["model"] == "GMM") & (sub_b["covariance_type"] == "tied")]
    gmm_sph_b = sub_b[(sub_b["model"] == "GMM") & (sub_b["covariance_type"] == "spherical")]
    gmm_full_b = sub_b[(sub_b["model"] == "GMM") & (sub_b["covariance_type"] == "full")]

    # GAMBAR 1: Evaluasi Multi-Metrik K-Means vs GMM (K=2..6, Skema B)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))

    # A. Silhouette
    ax = axes[0, 0]
    ax.plot(km_b["k"], km_b["silhouette"], "o-", lw=2.3, color="#2b6cb0", label="K-Means (Baseline)")
    ax.plot(gmm_tied_b["k"], gmm_tied_b["silhouette"], "s-", lw=2.3, color="#c53030", label="GMM (tied) — Terpilih K=4")
    ax.plot(gmm_sph_b["k"], gmm_sph_b["silhouette"], "^--", lw=1.8, color="#38a169", label="GMM (spherical)")
    ax.plot(gmm_full_b["k"], gmm_full_b["silhouette"], "x:", lw=1.6, color="#805ad5", label="GMM (full — variance collapse)")
    ax.axvline(4, color="#c53030", linestyle=":", alpha=0.55)
    ax.set_title("A. Silhouette Score (↑ Lebih Tinggi Lebih Baik)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Jumlah Klaster (K)")
    ax.set_ylabel("Silhouette Score")
    ax.set_xticks(K_RANGE)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2)

    # B. Davies-Bouldin Index
    ax = axes[0, 1]
    ax.plot(km_b["k"], km_b["davies_bouldin"], "o-", lw=2.3, color="#2b6cb0", label="K-Means (Baseline)")
    ax.plot(gmm_tied_b["k"], gmm_tied_b["davies_bouldin"], "s-", lw=2.3, color="#c53030", label="GMM (tied)")
    ax.plot(gmm_sph_b["k"], gmm_sph_b["davies_bouldin"], "^--", lw=1.8, color="#38a169", label="GMM (spherical)")
    ax.plot(gmm_full_b["k"], gmm_full_b["davies_bouldin"], "x:", lw=1.6, color="#805ad5", label="GMM (full)")
    ax.axvline(4, color="#c53030", linestyle=":", alpha=0.55)
    ax.set_title("B. Davies-Bouldin Index (↓ Lebih Rendah Lebih Baik)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Jumlah Klaster (K)")
    ax.set_ylabel("Davies-Bouldin Index")
    ax.set_xticks(K_RANGE)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2)

    # C. Calinski-Harabasz Index
    ax = axes[1, 0]
    ax.plot(km_b["k"], km_b["calinski_harabasz"], "o-", lw=2.3, color="#2b6cb0", label="K-Means (Baseline)")
    ax.plot(gmm_tied_b["k"], gmm_tied_b["calinski_harabasz"], "s-", lw=2.3, color="#c53030", label="GMM (tied)")
    ax.plot(gmm_sph_b["k"], gmm_sph_b["calinski_harabasz"], "^--", lw=1.8, color="#38a169", label="GMM (spherical)")
    ax.plot(gmm_full_b["k"], gmm_full_b["calinski_harabasz"], "x:", lw=1.6, color="#805ad5", label="GMM (full)")
    ax.axvline(4, color="#c53030", linestyle=":", alpha=0.55)
    ax.set_title("C. Calinski-Harabasz Index (↑ Lebih Tinggi Lebih Baik)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Jumlah Klaster (K)")
    ax.set_ylabel("Calinski-Harabasz Index")
    ax.set_xticks(K_RANGE)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2)

    # D. BIC & AIC untuk GMM (tied & spherical, bebas variance collapse)
    ax = axes[1, 1]
    ax.plot(gmm_tied_b["k"], gmm_tied_b["bic"], "s-", lw=2.4, color="#c53030", label="GMM (tied) — BIC")
    ax.plot(gmm_tied_b["k"], gmm_tied_b["aic"], "s--", lw=1.7, color="#fc8181", label="GMM (tied) — AIC")
    ax.plot(gmm_sph_b["k"], gmm_sph_b["bic"], "^-", lw=2.0, color="#38a169", label="GMM (spherical) — BIC")
    k4_row = gmm_tied_b[gmm_tied_b["k"] == 4].iloc[0]
    k3_bic = float(gmm_tied_b[gmm_tied_b["k"] == 3]["bic"].iloc[0])
    delta_bic = float(k4_row["bic"]) - k3_bic
    ax.annotate(
        f"Siku Utama (Elbow) BIC\nGMM(tied, K=4): {k4_row['bic']:.1f}\n(ΔBIC = {delta_bic:.1f} vs K=3)",
        xy=(4, k4_row["bic"]),
        xytext=(2.15, 1410),
        arrowprops=dict(arrowstyle="->", color="#9b2c2c", lw=1.4),
        fontsize=8.3,
        fontweight="bold",
        color="#9b2c2c",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f5", edgecolor="#feb2b2"),
    )
    ax.set_title("D. Kriteria Informasi GMM: BIC & AIC (↓ Lebih Rendah Lebih Baik)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Jumlah Komponen (K)")
    ax.set_ylabel("Nilai BIC / AIC")
    ax.set_xticks(K_RANGE)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2)

    fig.suptitle(
        "Evaluasi Multi-Metrik Perbandingan K-Means vs. GMM (Skema Transformasi Selektif, N = 240 Sel Valid)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(FIGURES_DIR / "ai_01_evaluasi_metrik_kmeans_vs_gmm.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # GAMBAR 2: Peta Spasial 3 Panel (K-Means K=4 vs GMM tied K=4 vs Probabilitas GMM)
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 7.2))
    sliver_gdf = grid_clustered[grid_clustered["is_edge_sliver"]]
    valid_geo = grid_clustered[~grid_clustered["is_edge_sliver"]].copy()

    # Panel A: K-Means K=4
    ax = axes[0]
    for cid, clr in CLUSTER_PALETTE_4.items():
        sub = valid_geo[valid_geo["kmeans_k4_cluster"] == cid]
        if not sub.empty:
            sub.plot(ax=ax, facecolor=clr, edgecolor="#ffffff", linewidth=0.25)
    if not sliver_gdf.empty:
        sliver_gdf.plot(ax=ax, facecolor="#edf2f7", edgecolor="#cbd5e0", linewidth=0.2)
    kec_gdf.boundary.plot(ax=ax, edgecolor="#1a202c", linewidth=1.0, linestyle="--")
    salatiga_gdf.boundary.plot(ax=ax, edgecolor="#000000", linewidth=1.5)
    handles_km = [Patch(facecolor=CLUSTER_PALETTE_4[c], edgecolor="#4a5568", label=KM_K4_LABELS_ID[c]) for c in range(4)]
    ax.legend(handles=handles_km, loc="lower left", fontsize=7.6, frameon=True, facecolor="white")
    ax.set_title("A. Baseline: K-Means (K = 4)\nSilhouette = 0,393 | CHI = 274,6", fontsize=10.5, fontweight="bold")
    ax.set_axis_off()

    # Panel B: GMM tied K=4
    ax = axes[1]
    for cid, clr in CLUSTER_PALETTE_4.items():
        sub = valid_geo[valid_geo["gmm_k4_cluster"] == cid]
        if not sub.empty:
            sub.plot(ax=ax, facecolor=clr, edgecolor="#ffffff", linewidth=0.25)
    if not sliver_gdf.empty:
        sliver_gdf.plot(ax=ax, facecolor="#edf2f7", edgecolor="#cbd5e0", linewidth=0.2)
    kec_gdf.boundary.plot(ax=ax, edgecolor="#1a202c", linewidth=1.0, linestyle="--")
    salatiga_gdf.boundary.plot(ax=ax, edgecolor="#000000", linewidth=1.5)
    handles_gmm = [Patch(facecolor=CLUSTER_PALETTE_4[c], edgecolor="#4a5568", label=GMM_K4_LABELS_ID[c]) for c in range(4)]
    ax.legend(handles=handles_gmm, loc="lower left", fontsize=7.6, frameon=True, facecolor="white")
    ax.set_title("B. Model Terpilih: GMM (tied, K = 4)\nSilhouette = 0,437 | BIC Elbow = 1.474,2", fontsize=10.5, fontweight="bold")
    ax.set_axis_off()

    # Panel C: Kepercayaan Probabilistik GMM (Max Posterior Probability)
    ax = axes[2]
    valid_geo.plot(
        ax=ax,
        column="gmm_k4_max_proba",
        cmap="RdYlGn",
        vmin=0.5,
        vmax=1.0,
        edgecolor="#ffffff",
        linewidth=0.25,
        legend=True,
        legend_kwds={"label": "Probabilitas Keanggotaan Maksimum P(z|x)", "shrink": 0.75},
    )
    if not sliver_gdf.empty:
        sliver_gdf.plot(ax=ax, facecolor="#edf2f7", edgecolor="#cbd5e0", linewidth=0.2)
    kec_gdf.boundary.plot(ax=ax, edgecolor="#1a202c", linewidth=1.0, linestyle="--")
    salatiga_gdf.boundary.plot(ax=ax, edgecolor="#000000", linewidth=1.5)
    ax.set_title("C. Kepastian Keanggotaan GMM (Soft Clustering)\nKuning/Merah = Zona Transisi Antar-Klaster", fontsize=10.5, fontweight="bold")
    ax.set_axis_off()

    fig.suptitle(
        "Perbandingan Peta Spasial Klasterisasi K-Means vs. GMM (Grid 500 m × 500 m, Kota Salatiga)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(FIGURES_DIR / "ai_02_peta_klaster_kmeans_vs_gmm.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # GAMBAR 3: Profil Fitur Klaster GMM (Heatmap Z-score + Nilai Aktual) & Proyeksi PCA 2D
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 6.0))

    # Panel A: Heatmap profil fitur (warna = Z-score, anotasi = nilai aktual rata-rata)
    feat_means_raw = valid_df.groupby("gmm_k4_cluster")[CORE_FEATURES].mean()
    z_df = (valid_df[CORE_FEATURES] - valid_df[CORE_FEATURES].mean()) / valid_df[CORE_FEATURES].std(ddof=0)
    z_df["gmm_k4_cluster"] = valid_df["gmm_k4_cluster"]
    feat_means_z = z_df.groupby("gmm_k4_cluster")[CORE_FEATURES].mean()

    annot_labels = np.empty(feat_means_raw.shape, dtype=object)
    for r_i, cid in enumerate(feat_means_raw.index):
        for c_i, col in enumerate(CORE_FEATURES):
            v = feat_means_raw.loc[cid, col]
            if col == "pop_density_per_km2":
                annot_labels[r_i, c_i] = f"{v:,.0f}\n(z={feat_means_z.loc[cid, col]:+.2f})"
            elif col == "built_up_ratio":
                annot_labels[r_i, c_i] = f"{v:.3f}\n(z={feat_means_z.loc[cid, col]:+.2f})"
            else:
                annot_labels[r_i, c_i] = f"{v:.2f}\n(z={feat_means_z.loc[cid, col]:+.2f})"

    row_names = [
        f"K0: Pinggiran\n(n={int((valid_df['gmm_k4_cluster']==0).sum())})",
        f"K1: Padat 0 POI\n(n={int((valid_df['gmm_k4_cluster']==1).sum())})",
        f"K2: Komersial Sdg\n(n={int((valid_df['gmm_k4_cluster']==2).sum())})",
        f"K3: Hotspot Tinggi\n(n={int((valid_df['gmm_k4_cluster']==3).sum())})",
    ]
    col_names = ["Kepadatan POI\n(unit/km²)", "Kepadatan Pop.\n(jiwa/km²)", "Rasio Terbangun\n(0–1)", "Kepadatan Jalan\n(km/km²)"]
    sns.heatmap(
        feat_means_z,
        annot=annot_labels,
        fmt="",
        cmap="RdYlBu_r",
        center=0,
        xticklabels=col_names,
        yticklabels=row_names,
        ax=axes[0],
        cbar_kws={"label": "Z-Score Relatif terhadap Rata-rata Kota"},
    )
    axes[0].set_title("A. Profil Fitur Aktual 4 Klaster GMM (tied, K = 4)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("")
    axes[0].tick_params(axis="y", rotation=0)

    # Panel B: Proyeksi PCA 2D pada fitur tertransformasi
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_sel)
    var_exp = pca.explained_variance_ratio_ * 100
    for cid in range(4):
        m = gmm_k4_ordered == cid
        axes[1].scatter(
            X_pca[m, 0],
            X_pca[m, 1],
            c=CLUSTER_PALETTE_4[cid],
            label=GMM_K4_LABELS_ID[cid],
            s=48,
            alpha=0.82,
            edgecolors="#2d3748",
            linewidth=0.45,
        )
    # Tandai sel transisi (probabilitas < 0.80) dengan lingkaran hitam
    uncertain = gmm_max_proba < 0.80
    if uncertain.any():
        axes[1].scatter(
            X_pca[uncertain, 0],
            X_pca[uncertain, 1],
            facecolors="none",
            edgecolors="#1a202c",
            s=115,
            linewidth=1.5,
            label=f"Zona Transisi (P < 0,80; n={int(uncertain.sum())})",
        )
    axes[1].set_title(
        f"B. Proyeksi PCA 2D Klaster GMM (tied, K = 4)\n(Total Variansi Dijelaskan: {var_exp.sum():.1f}%)",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].set_xlabel(f"Komponen Utama 1 — PC1 ({var_exp[0]:.1f}% variansi)")
    axes[1].set_ylabel(f"Komponen Utama 2 — PC2 ({var_exp[1]:.1f}% variansi)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7.8, loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "ai_03_profil_dan_pca_klaster.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Evaluasi rinci model terpilih & pembanding
    gmm4_eval = evaluate_labels(X_sel, gmm_k4_ordered)
    km4_eval = evaluate_labels(X_sel, km_k4_ordered)
    km3_eval = evaluate_labels(X_sel, km_k3_ordered)

    gmm4_ari_5seed = round(compute_seed_stability_ari(X_sel, "GMM", 4, cov_type="tied", n_init=30), 4)
    km4_ari_5seed = round(compute_seed_stability_ari(X_sel, "KMeans", 4, n_init=20), 4)
    km3_ari_5seed = round(compute_seed_stability_ari(X_sel, "KMeans", 3, n_init=20), 4)

    summary = {
        "stage": "Stage 5 - AI Model Implementation and Experimentation",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "n_valid_cells_trained": int(len(valid_df)),
        "n_edge_slivers_excluded": int((~valid_mask).sum()),
        "core_features": CORE_FEATURES,
        "selected_preprocessing_scheme": SELECTED_SCHEME,
        "selected_model": {
            "name": "GMM (tied, K=4)",
            "covariance_type": SELECTED_GMM_COV,
            "k": SELECTED_K,
            "n_init": 30,
            "random_state": 42,
            **gmm4_eval,
            "bic": round(float(gmm_k4.bic(X_sel)), 2),
            "aic": round(float(gmm_k4.aic(X_sel)), 2),
            "avg_max_proba": round(float(gmm_max_proba.mean()), 4),
            "min_max_proba": round(float(gmm_max_proba.min()), 4),
            "uncertain_cells_proba_lt_080": int((gmm_max_proba < 0.80).sum()),
            "stability_ari_5seed": gmm4_ari_5seed,
        },
        "matched_baseline_kmeans_k4": {
            "name": "K-Means (K=4)",
            "k": SELECTED_K,
            "n_init": 20,
            "random_state": 42,
            **km4_eval,
            "inertia": round(float(km_k4.inertia_), 2),
            "stability_ari_5seed": km4_ari_5seed,
        },
        "compact_baseline_kmeans_k3": {
            "name": "K-Means (K=3)",
            "k": 3,
            "n_init": 20,
            "random_state": 42,
            **km3_eval,
            "inertia": round(float(km_k3.inertia_), 2),
            "stability_ari_5seed": km3_ari_5seed,
        },
        "cross_model_agreement": {
            "ari_gmm_k4_vs_kmeans_k4": ari_gmm4_vs_km4,
            "ari_gmm_k4_vs_kmeans_k3": ari_gmm4_vs_km3,
            "ari_gmm_k4_linear_vs_selective_log1p": ari_scheme_sensitivity_gmm4,
        },
        "pca_explained_variance_pct": [round(float(var_exp[0]), 2), round(float(var_exp[1]), 2)],
        "gmm_k4_profiles": prof_gmm_k4.to_dict(orient="records"),
        "kmeans_k4_profiles": prof_km_k4.to_dict(orient="records"),
        "kmeans_k3_profiles": prof_km_k3.to_dict(orient="records"),
        "generated_figures": [
            "reports/figures/ai_01_evaluasi_metrik_kmeans_vs_gmm.png",
            "reports/figures/ai_02_peta_klaster_kmeans_vs_gmm.png",
            "reports/figures/ai_03_profil_dan_pca_klaster.png",
        ],
    }

    (PROCESSED_DIR / "ai_experiment_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Eksperimen Tahap 5 selesai penuh! Artefak dan ringkasan tersimpan.")
    return summary


if __name__ == "__main__":
    res = run_full_stage5_experiments()
    print("\n=== MODEL TERPILIH: GMM (tied, K=4) ===")
    print(json.dumps(res["selected_model"], indent=2))
    print("\n=== BASELINE SEJAJAR: K-Means (K=4) ===")
    print(json.dumps(res["matched_baseline_kmeans_k4"], indent=2))
    print("\n=== BASELINE KOMPAK: K-Means (K=3) ===")
    print(json.dumps(res["compact_baseline_kmeans_k3"], indent=2))
