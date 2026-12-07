"""Pengujian headless AppTest untuk Tahap 7 — Modul 5 (Keputusan Cerdas)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_FILE = Path(__file__).resolve().parent.parent / "streamlit_app.py"


def test_module5_intelligent_decision_renders_and_traces_rules() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=25).run()
    at.switch_page("app_pages/05_intelligent_decision.py").run()
    assert not at.exception, f"Halaman 5 (Keputusan Cerdas) gagal dirender: {at.exception}"

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Konsentrasi tinggi (R2)"] == "14 sel"
    assert metrics["Aktivitas sedang (R3)"] == "24 sel"
    assert metrics["Potensi kesenjangan (R4)"] == "28 sel"
    assert metrics["Aktivitas rendah (R5)"] == "168 sel"
    assert metrics["Data tak memadai (R1)"] == "34 sel"
    # Default grid terpilih = SLTG_R13_C08 (R4)
    assert metrics["Keputusan & kode aturan"] == "R4"

    # Uji ganti perspektif peran ke Pelaku Usaha & UMKM + ganti sel ke R1b (SLTG_R15_C11)
    at.segmented_control(key="dec_role_view").set_value("Pelaku Usaha & UMKM").run()
    assert not at.exception
    assert any("UMKM" in info.value or "survei lapangan" in info.value.lower() for info in at.info)

    at.selectbox(key="dec_selected_grid").select("SLTG_R15_C11").run()
    assert not at.exception
    metrics_r1b = {m.label: m.value for m in at.metric}
    assert metrics_r1b["Keputusan & kode aturan"] == "R1b"
