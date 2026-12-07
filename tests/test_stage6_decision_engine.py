"""Pengujian unit dan validasi lengkap Tahap 6 (Intelligent Decision Support Engine)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.decision_engine import (
    DECISION_LABELS_ID,
    THRESHOLDS,
    evaluate_custom_scenario,
    evaluate_decision_row,
)


def test_all_five_decision_branches_and_edge_cases() -> None:
    # R1a: Edge sliver -> Insufficient Data
    r1a = evaluate_decision_row(
        poi_density_per_km2=0.0, pop_density_per_km2=8000.0, built_up_ratio=0.15,
        road_density_km_per_km2=20.0, area_fraction=0.05, is_edge_sliver=True,
    )
    assert r1a["decision_class"] == "Insufficient Data" and r1a["rule_id"] == "R1a"

    # R1a: Input negatif / NaN -> Insufficient Data
    r1a_bad = evaluate_decision_row(
        poi_density_per_km2=-1.0, pop_density_per_km2=3000.0, built_up_ratio=0.05,
        road_density_km_per_km2=10.0, area_fraction=1.0,
    )
    assert r1a_bad["decision_class"] == "Insufficient Data" and r1a_bad["rule_id"] == "R1a"

    # R1b: Populasi tinggi >= Q3, 0 POI, namun built_up_ratio < 0.03 -> Insufficient Data (Under-mapping)
    r1b = evaluate_decision_row(
        poi_density_per_km2=0.0, pop_density_per_km2=7500.0, built_up_ratio=0.008,
        road_density_km_per_km2=20.0, area_fraction=1.0, gmm_cluster=0, gmm_max_proba=0.99, kecamatan="Tingkir",
    )
    assert r1b["decision_class"] == "Insufficient Data" and r1b["rule_id"] == "R1b"
    assert "Tingkir" in r1b["caution_notes"]

    # R2: High Commercial Concentration
    r2 = evaluate_decision_row(
        poi_density_per_km2=40.0, pop_density_per_km2=9500.0, built_up_ratio=0.24,
        road_density_km_per_km2=22.0, area_fraction=1.0, gmm_cluster=3, gmm_max_proba=1.0,
    )
    assert r2["decision_class"] == "High Commercial Concentration" and r2["rule_id"] == "R2"

    # R3: Moderate Commercial Activity
    r3 = evaluate_decision_row(
        poi_density_per_km2=4.0, pop_density_per_km2=5500.0, built_up_ratio=0.08,
        road_density_km_per_km2=17.0, area_fraction=1.0, gmm_cluster=2, gmm_max_proba=0.95,
    )
    assert r3["decision_class"] == "Moderate Commercial Activity" and r3["rule_id"] == "R3"

    # R4: Potential Commercial Service Gap (pop >= Q3 & built_up >= 0.03 & 0 POI)
    r4 = evaluate_decision_row(
        poi_density_per_km2=0.0, pop_density_per_km2=11000.0, built_up_ratio=0.22,
        road_density_km_per_km2=24.0, area_fraction=1.0, gmm_cluster=1, gmm_max_proba=0.99,
    )
    assert r4["decision_class"] == "Potential Commercial Service Gap" and r4["rule_id"] == "R4"
    assert r4["priority_tier"] == "Prioritas Verifikasi Tinggi"
    assert "BUKAN" in r4["rec_umkm"]

    # R5: Low Commercial Activity + uji peringatan zona transisi (P_max < 0.80)
    r5 = evaluate_decision_row(
        poi_density_per_km2=0.0, pop_density_per_km2=1800.0, built_up_ratio=0.004,
        road_density_km_per_km2=8.0, area_fraction=1.0, gmm_cluster=0, gmm_max_proba=0.65,
    )
    assert r5["decision_class"] == "Low Commercial Activity" and r5["rule_id"] == "R5"
    assert "Transisi" in r5["uncertainty_status"]


def test_custom_scenario_end_to_end_inference() -> None:
    # Skenario A: Hotspot
    res_a = evaluate_custom_scenario(
        poi_density_per_km2=32.0, pop_density_per_km2=9200.0, built_up_ratio=0.20, road_density_km_per_km2=21.0
    )
    assert res_a["ai_clustering"]["gmm_k4_cluster"] == 3
    assert res_a["decision"]["decision_class"] == "High Commercial Concentration"

    # Skenario B: Potential Service Gap
    res_b = evaluate_custom_scenario(
        poi_density_per_km2=0.0, pop_density_per_km2=9500.0, built_up_ratio=0.18, road_density_km_per_km2=22.0
    )
    assert res_b["ai_clustering"]["gmm_k4_cluster"] == 1
    assert res_b["decision"]["decision_class"] == "Potential Commercial Service Gap"

    # Skenario C: Low Commercial Activity
    res_c = evaluate_custom_scenario(
        poi_density_per_km2=0.0, pop_density_per_km2=1200.0, built_up_ratio=0.002, road_density_km_per_km2=6.0
    )
    assert res_c["ai_clustering"]["gmm_k4_cluster"] == 0
    assert res_c["decision"]["decision_class"] == "Low Commercial Activity"


def test_batch_decision_outputs_and_mece_integrity() -> None:
    expected = [
        "data/processed/salatiga_grid_500m_decisions.gpkg",
        "data/processed/salatiga_grid_500m_decisions.geojson",
        "data/processed/salatiga_grid_500m_decisions.csv",
        "data/processed/decision_summary.json",
        "data/processed/decision_distribution_summary.csv",
        "data/processed/decision_by_kecamatan.csv",
        "reports/figures/decision_01_peta_keputusan_salatiga.png",
        "docs/diagrams/arsitektur_sistem_ai.png",
        "docs/diagrams/flowchart_keputusan_ai.png",
    ]
    for rel in expected:
        p = Path(rel)
        assert p.exists() and p.stat().st_size > 0, f"Luaran Tahap 6 tidak ditemukan/kosong: {rel}"

    df = pd.read_csv("data/processed/salatiga_grid_500m_decisions.csv")
    assert len(df) == 268
    assert df["decision_class"].isna().sum() == 0
    assert set(df["decision_class"].unique()) == set(DECISION_LABELS_ID.keys())
    # Semua 108 POI harus berada di High + Moderate
    active_poi = int(
        df[df["decision_class"].isin(["High Commercial Concentration", "Moderate Commercial Activity"])]["poi_total_count"].sum()
    )
    assert active_poi == 108
    # Seluruh sel Potential Commercial Service Gap harus pop >= Q3 & built_up >= 0.03 & poi == 0
    gaps = df[df["decision_class"] == "Potential Commercial Service Gap"]
    assert (gaps["poi_total_count"] == 0).all()
    assert (gaps["pop_density_per_km2"] >= THRESHOLDS["pop_high_q3_jiwa_per_km2"]).all()
    assert (gaps["built_up_ratio"] >= THRESHOLDS["built_up_osm_min_verified"]).all()
