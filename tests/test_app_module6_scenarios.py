"""Pengujian headless AppTest untuk Tahap 7 — Modul 6 (Pengujian Skenario)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_FILE = Path(__file__).resolve().parent.parent / "streamlit_app.py"


def test_module6_scenario_testing_real_and_custom_simulation() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=25).run()
    at.switch_page("app_pages/06_scenario_testing.py").run()
    assert not at.exception, f"Halaman 6 (Pengujian Skenario) gagal dirender: {at.exception}"

    # Default S1 (Hotspot SLTG_R16_C08 -> R2) dan simulasi default (Pop=8500, POI=0, Built-up=0.14 -> R4)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["ID Grid & Kecamatan"] == "SLTG_R16_C08"
    assert metrics["Keputusan & Aturan"] == "R2"
    assert metrics["Kelas keputusan [Simulasi]"] == "R4"

    # Ganti ke Skenario 2A (Potential Service Gap SLTG_R13_C08 -> R4)
    at.selectbox(key="scen_real_select").select(
        "Skenario 2A (Wajib TAS) — Potential Service Gap Prioritas #1 (SLTG_R13_C08 · Sidomukti)"
    ).run()
    assert not at.exception
    metrics_s2a = {m.label: m.value for m in at.metric}
    assert metrics_s2a["ID Grid & Kecamatan"] == "SLTG_R13_C08"
    assert metrics_s2a["Keputusan & Aturan"] == "R4"

    # Ganti ke Skenario 4 (Audit Under-mapping OSM SLTG_R15_C11 -> R1b)
    at.selectbox(key="scen_real_select").select(
        "Skenario 4 (Pelengkap Audit) — Insufficient Data / Under-mapping OSM (SLTG_R15_C11 · Tingkir)"
    ).run()
    assert not at.exception
    metrics_s4 = {m.label: m.value for m in at.metric}
    assert metrics_s4["ID Grid & Kecamatan"] == "SLTG_R15_C11"
    assert metrics_s4["Keputusan & Aturan"] == "R1b"

    # Uji Simulator Sintetis: ubah POI ke 24.0 (harus memicu R2) lalu tekan tombol submit form
    at.number_input(key="sim_poi_input").set_value(24.0)
    at.button[0].click().run()
    assert not at.exception
    metrics_sim_r2 = {m.label: m.value for m in at.metric}
    assert metrics_sim_r2["Kelas keputusan [Simulasi]"] == "R2"

    # Uji Simulator Sintetis: ubah area_fraction < 0.10 (harus memicu R1a Sliver)
    at.slider(key="sim_area_input").set_value(0.05)
    at.button[0].click().run()
    assert not at.exception
    metrics_sim_r1a = {m.label: m.value for m in at.metric}
    assert metrics_sim_r1a["Kelas keputusan [Simulasi]"] == "R1a"
    assert metrics_sim_r1a["Klaster GMM (tied, K=4)"] == "Sliver (R1a)"
