"""Pengujian headless AppTest untuk Tahap 7 — Modul 7 (Metodologi & Dokumentasi)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_FILE = Path(__file__).resolve().parent.parent / "streamlit_app.py"


def test_module7_methodology_docs_renders_verified_metadata() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=25).run()
    at.switch_page("app_pages/07_methodology_docs.py").run()
    assert not at.exception, f"Halaman 7 (Metodologi & Dokumentasi) gagal dirender: {at.exception}"

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Pertanyaan penelitian"] == "4 RQ"
    assert metrics["Arsip data mentah"] == "6 berkas"
    assert metrics["Unit analisis grid"] == "268 sel"
    assert metrics["Eksperimen & artefak"] == "50 konfigurasi"

    # Pastikan peringatan etika human-in-the-loop dan tabel RQ/manifest terpasang
    assert any("human-in-the-loop" in w.value.lower() for w in at.warning)
    assert len(at.dataframe) >= 3
