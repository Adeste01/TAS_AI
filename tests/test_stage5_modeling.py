"""Pengujian validasi otomatis untuk Tahap 5 (AI Clustering Experiments & Artifacts)."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd

from src.modeling import apply_saved_transform


def test_stage5_artifacts_and_figures_exist() -> None:
    expected = [
        "models/clustering_artifacts.joblib",
        "data/processed/ai_experiment_sweep_all.csv",
        "data/processed/ai_model_comparison_table.csv",
        "data/processed/ai_cluster_profiles_gmm_k4.csv",
        "data/processed/ai_cluster_profiles_kmeans_k4.csv",
        "data/processed/ai_cluster_profiles_kmeans_k3.csv",
        "data/processed/ai_experiment_summary.json",
        "data/processed/salatiga_grid_500m_clustered.gpkg",
        "data/processed/salatiga_grid_500m_clustered.geojson",
        "data/processed/salatiga_grid_500m_clustered.csv",
        "notebooks/03_ai_clustering_experiments.ipynb",
        "reports/figures/ai_01_evaluasi_metrik_kmeans_vs_gmm.png",
        "reports/figures/ai_02_peta_klaster_kmeans_vs_gmm.png",
        "reports/figures/ai_03_profil_dan_pca_klaster.png",
    ]
    for rel in expected:
        p = Path(rel)
        assert p.exists() and p.stat().st_size > 0, f"Luaran Tahap 5 tidak ditemukan/kosong: {rel}"


def test_stage5_clustered_dataset_and_model_reproducibility() -> None:
    grid = gpd.read_file("data/processed/salatiga_grid_500m_clustered.gpkg", layer="grid_500m_clustered_utm49s")
    summary = json.loads(Path("data/processed/ai_experiment_summary.json").read_text(encoding="utf-8"))
    art = joblib.load("models/clustering_artifacts.joblib")

    valid = grid[~grid["is_edge_sliver"]].copy().reset_index(drop=True)
    slivers = grid[grid["is_edge_sliver"]]

    assert len(valid) == 240
    assert len(slivers) == 28

    # Sel sliver harus NaN pada kolom numerik klaster (tidak masuk klasterisasi)
    assert slivers["gmm_k4_cluster"].isna().all()
    assert slivers["kmeans_k4_cluster"].isna().all()

    # Sel valid harus 100% terklaster pada {0, 1, 2, 3}
    assert set(valid["gmm_k4_cluster"].astype(int).unique()) == {0, 1, 2, 3}
    assert set(valid["kmeans_k4_cluster"].astype(int).unique()) == {0, 1, 2, 3}
    assert set(valid["kmeans_k3_cluster"].astype(int).unique()) == {0, 1, 2}

    # Probabilitas posterior GMM harus berjumlah ~1.0 pada setiap sel valid
    prob_sum = valid[["gmm_k4_prob_c0", "gmm_k4_prob_c1", "gmm_k4_prob_c2", "gmm_k4_prob_c3"]].sum(axis=1)
    assert np.allclose(prob_sum.to_numpy(), 1.0, atol=0.01)
    assert (valid["gmm_k4_entropy"] >= 0.0).all() and (valid["gmm_k4_entropy"] <= 1.0001).all()

    # Inferensi ulang dari artefak joblib harus menghasilkan prediksi identik 100%
    X_check = apply_saved_transform(valid, art["preprocessing_scheme"], art["scaler"])
    raw_pred = art["gmm_k4_model"].predict(X_check)
    ordered_pred = np.array([art["gmm_k4_order_map"][int(c)] for c in raw_pred])
    assert (ordered_pred == valid["gmm_k4_cluster"].astype(int).to_numpy()).all()

    # Urutan klaster GMM harus monoton: K3 memiliki rata-rata kepadatan POI tertinggi, K0 & K1 = 0
    means_poi = valid.groupby("gmm_k4_cluster")["poi_density_per_km2"].mean()
    assert means_poi.loc[3] > means_poi.loc[2] > means_poi.loc[1]
    assert summary["selected_model"]["silhouette"] > summary["matched_baseline_kmeans_k4"]["silhouette"]
