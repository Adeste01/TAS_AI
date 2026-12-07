"""Pengujian headless AppTest untuk Tahap 7 — Modul 4 (Laboratorium Model AI)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_FILE = Path(__file__).resolve().parent.parent / "streamlit_app.py"


def test_module4_ai_model_lab_renders_and_switches_controls() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=25).run()
    at.switch_page("app_pages/04_ai_model_lab.py").run()
    assert not at.exception, f"Halaman 4 (AI Model Lab) gagal dirender: {at.exception}"

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Model terpilih"] == "GMM (tied, K=4)"
    assert metrics["Siku utama BIC (K=4)"] == "1.474,2"
    assert metrics["Stabilitas 5-seed (ARI)"] == "1,000"
    assert metrics["Rata-rata kepastian GMM"] == "97,0%"

    # Uji ganti metrik ke BIC, skema ke Linear, dan profil ke K-Means K=3
    at.segmented_control(key="ai_metric_choice").set_value("BIC — Khusus GMM (↓)").run()
    assert not at.exception
    at.segmented_control(key="ai_scheme_choice").set_value("Linear StandardScaler").run()
    assert not at.exception
    at.segmented_control(key="ai_profile_choice").set_value("K-Means (K=3) — Baseline Kompak").run()
    assert not at.exception
