"""Pengujian headless AppTest untuk Tahap 7 — Modul 3 (Eksplorasi Data / EDA)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_FILE = Path(__file__).resolve().parent.parent / "streamlit_app.py"


def test_module3_data_exploration_renders_and_switches_scale() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=25).run()
    at.switch_page("app_pages/03_data_exploration.py").run()
    assert not at.exception, f"Halaman 3 (EDA) gagal dirender: {at.exception}"

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Sel valid dianalisis"] == "240 sel"
    assert metrics["Koefisien Gini POI"] == "0,912"
    assert metrics["Global Moran's I (POI)"] == "0,482"
    assert metrics["Korelasi Populasi ↔ POI"] == "ρ = 0,420"

    # Uji ganti variabel & skala log1p pada eksplorasi distribusi
    at.selectbox(key="eda_dist_feature").select("Kepadatan Populasi 2025 (jiwa/km²)").run()
    assert not at.exception
    at.segmented_control(key="eda_scale_mode").set_value("Transformasi log1p").run()
    assert not at.exception
    metrics_pop = {m.label: m.value for m in at.metric}
    assert metrics_pop["Skewness asli"] == "0,81"
    assert metrics_pop["Skewness log1p"] == "-2,56"
