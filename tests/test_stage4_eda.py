"""Pengujian validasi konsistensi luaran Tahap 4 (Exploratory Data Analysis)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def test_stage4_outputs_and_figures_exist() -> None:
    expected = [
        "notebooks/02_exploratory_data_analysis.ipynb",
        "data/processed/eda_summary_stats.json",
        "data/processed/eda_descriptive_stats_valid_240.csv",
        "data/processed/eda_kecamatan_summary_valid_240.csv",
        "data/processed/eda_poi_category_by_kecamatan.csv",
        "reports/figures/eda_01_distribusi_variabel.png",
        "reports/figures/eda_02_kategori_dan_kecamatan.png",
        "reports/figures/eda_03_peta_spasial_4panel.png",
        "reports/figures/eda_04_korelasi_dan_hubungan.png",
        "reports/figures/eda_05_konsentrasi_lorenz_outlier.png",
        "docs/stage4_laporan_eda.md",
    ]
    for rel in expected:
        p = Path(rel)
        assert p.exists() and p.stat().st_size > 0, f"Luaran Tahap 4 tidak ditemukan atau kosong: {rel}"


def test_stage4_numeric_consistency() -> None:
    eda = json.loads(Path("data/processed/eda_summary_stats.json").read_text(encoding="utf-8"))
    grid = pd.read_csv("data/processed/salatiga_grid_500m.csv")
    valid = grid[~grid["is_edge_sliver"]]

    assert eda["dataset_overview"]["valid_non_sliver_cells"] == len(valid) == 240
    assert eda["dataset_overview"]["total_clean_pois"] == int(valid["poi_total_count"].sum()) == 108

    # Jumlah POI & sel valid pada ringkasan kecamatan harus konsisten 100%
    kec_df = pd.DataFrame(eda["kecamatan_summary_valid_240"])
    assert int(kec_df["sel_valid"].sum()) == 240
    assert int(kec_df["total_poi"].sum()) == 108
    assert abs(float(kec_df["pangsa_poi_pct"].sum()) - 100.0) < 0.05

    # Rentang koefisien Gini [0, 1] dan Moran's I [-1, 1]
    for g in eda["spatial_concentration"]["gini_coefficients_valid_240"].values():
        assert 0.0 <= g <= 1.0
    for m in eda["spatial_concentration"]["global_morans_i_valid_240"].values():
        assert -1.0 <= m["morans_i"] <= 1.0
        assert 0.0 < m["p_perm_two_sided"] <= 1.0

    # VIF 4 fitur inti harus < 5.0
    for v in eda["collinearity_vif_log1p"]["4_core_density_features"].values():
        assert 1.0 <= v < 5.0
