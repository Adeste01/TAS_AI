"""Pengujian headless AppTest untuk Tahap 7 — Modul 1 (Kerangka & Dashboard Overview)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_FILE = Path(__file__).resolve().parent.parent / "streamlit_app.py"


def test_module1_dashboard_overview_renders_actual_metrics() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=20).run()
    assert not at.exception, f"Aplikasi menghasilkan exception: {at.exception}"

    # Memastikan 5 kartu KPI utama menampilkan angka aktual terverifikasi
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Total sel grid"] == "268 sel"
    assert metrics["POI komersial OSM"] == "108 unit"
    assert metrics["Estimasi populasi 2025"] == "203.021 jiwa"
    assert metrics["Konsentrasi tinggi (R2)"] == "14 sel"
    assert metrics["Potensi kesenjangan (R4)"] == "28 sel"


def test_module1_filters_update_metrics_and_handle_empty_selection() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=20).run()
    assert not at.exception

    # Uji toggle hilangkan 28 sel tepi (sliver) -> harus tepat 240 sel valid
    at.toggle(key="ov_include_slivers").set_value(False).run()
    assert not at.exception
    metrics_valid = {m.label: m.value for m in at.metric}
    assert metrics_valid["Total sel grid"] == "240 sel"
    assert metrics_valid["POI komersial OSM"] == "108 unit"

    # Uji filter khusus Kecamatan Argomulyo (tanpa sliver -> 84 sel valid, 9 POI, 11 Gap)
    at.pills(key="ov_kec_filter").set_value(["Argomulyo"]).run()
    assert not at.exception
    metrics_argo = {m.label: m.value for m in at.metric}
    assert metrics_argo["Total sel grid"] == "84 sel"
    assert metrics_argo["POI komersial OSM"] == "9 unit"
    assert metrics_argo["Potensi kesenjangan (R4)"] == "11 sel"

    # Uji guard saat tidak ada kecamatan dipilih -> muncul warning tanpa crash
    at.pills(key="ov_kec_filter").set_value([]).run()
    assert not at.exception
    assert len(at.warning) >= 1
