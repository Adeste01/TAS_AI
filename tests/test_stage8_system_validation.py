"""
Pengujian validasi sistem menyeluruh (Tahap 8):
- Verifikasi integritas MECE & kelengkapan artefak riset + skenario Tahap 8
- Verifikasi konsistensi 100% antara luaran batch Tahap 6 dan inferensi live
  untuk seluruh 6 skenario riil (termasuk 3 skenario wajib TAS) + 4 uji batas sintetis
- Verifikasi end-to-end 3 skenario wajib TAS melalui antarmuka Streamlit AppTest
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.decision_engine import evaluate_custom_scenario

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_FILE = PROJECT_ROOT / "streamlit_app.py"
STAGE8_DIR = PROJECT_ROOT / "docs" / "scenario_testing"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def test_stage8_artifacts_and_mece_integrity() -> None:
    """Memastikan seluruh berkas bukti skenario Tahap 8 ada dan klasifikasi 268 sel bersifat MECE."""
    for fname in [
        "stage8_scenario_test_results.json",
        "stage8_real_scenarios_table.csv",
        "stage8_synthetic_edge_cases_table.csv",
        "scenario_01_peta_lokasi_skenario_salatiga.png",
        "scenario_02_profil_dan_probabilitas_skenario.png",
    ]:
        p = STAGE8_DIR / fname
        assert p.exists() and p.stat().st_size > 0, f"Artefak Tahap 8 hilang/kosong: {p}"

    res = json.loads((STAGE8_DIR / "stage8_scenario_test_results.json").read_text(encoding="utf-8"))
    assert res["real_scenarios_passed"] == 6
    assert res["real_scenarios_total"] == 6
    assert res["synthetic_edge_cases_passed"] == 4
    assert res["synthetic_edge_cases_total"] == 4

    df = pd.read_csv(PROCESSED_DIR / "salatiga_grid_500m_decisions.csv")
    assert len(df) == 268
    assert df["decision_class"].isna().sum() == 0
    assert df["rule_id"].isna().sum() == 0
    counts = df["decision_class"].value_counts().to_dict()
    assert counts == {
        "Low Commercial Activity": 168,
        "Insufficient Data": 34,
        "Potential Commercial Service Gap": 28,
        "Moderate Commercial Activity": 24,
        "High Commercial Concentration": 14,
    }


def test_stage8_live_inference_matches_batch_for_all_real_and_edge_scenarios() -> None:
    """Memastikan inferensi langsung cocok 100% dengan tabel hasil Tahap 6 & Tahap 8."""
    df = pd.read_csv(PROCESSED_DIR / "salatiga_grid_500m_decisions.csv")
    res = json.loads((STAGE8_DIR / "stage8_scenario_test_results.json").read_text(encoding="utf-8"))

    for sc in res["real_scenarios"]:
        row = df[df["grid_id"] == sc["grid_id"]].iloc[0]
        live = evaluate_custom_scenario(
            poi_density_per_km2=float(row["poi_density_per_km2"]),
            pop_density_per_km2=float(row["pop_density_per_km2"]),
            built_up_ratio=float(row["built_up_ratio"]),
            road_density_km_per_km2=float(row["road_density_km_per_km2"]),
            area_fraction=float(row["area_fraction"]),
            kecamatan=str(row["kecamatan"]),
        )
        assert live["decision"]["decision_class"] == str(row["decision_class"])
        assert live["decision"]["rule_id"] == str(row["rule_id"])
        assert live["ai_clustering"]["gmm_k4_cluster"] == int(row["gmm_k4_cluster"])

    for edge in res["synthetic_edge_cases"]:
        live = evaluate_custom_scenario(**edge["inputs"])
        assert live["decision"]["decision_class"] == edge["expected_decision"]
        assert live["decision"]["rule_id"] == edge["expected_rule"]


def test_stage8_mandatory_three_scenarios_end_to_end_in_streamlit_ui() -> None:
    """Memverifikasi 3 skenario wajib TAS (Hotspot, Service Gap, Low Activity) berjalan penuh di UI Streamlit."""
    at = AppTest.from_file(APP_FILE, default_timeout=25).run()
    at.switch_page("app_pages/06_scenario_testing.py").run()
    assert not at.exception

    # 1. Commercial Hotspot (S1: SLTG_R16_C08 -> R2)
    m_s1 = {m.label: m.value for m in at.metric}
    assert m_s1["ID Grid & Kecamatan"] == "SLTG_R16_C08"
    assert m_s1["Keputusan & Aturan"] == "R2"

    # 2. Potential Commercial Service Gap (S2B: SLTG_R11_C09 Argomulyo -> R4)
    at.selectbox(key="scen_real_select").select(
        "Skenario 2B (Wajib TAS) — Potential Service Gap Interior (SLTG_R11_C09 · Argomulyo)"
    ).run()
    assert not at.exception
    m_s2b = {m.label: m.value for m in at.metric}
    assert m_s2b["ID Grid & Kecamatan"] == "SLTG_R11_C09"
    assert m_s2b["Keputusan & Aturan"] == "R4"

    # 3. Low Commercial Activity (S3: SLTG_R11_C02 Sidomukti -> R5)
    at.selectbox(key="scen_real_select").select(
        "Skenario 3 (Wajib TAS) — Low Commercial Activity (SLTG_R11_C02 · Sidomukti)"
    ).run()
    assert not at.exception
    m_s3 = {m.label: m.value for m in at.metric}
    assert m_s3["ID Grid & Kecamatan"] == "SLTG_R11_C02"
    assert m_s3["Keputusan & Aturan"] == "R5"
