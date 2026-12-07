"""Pengujian otomatis untuk Tahap 7 — Modul 2 (Peta Komersial Interaktif)."""

from __future__ import annotations

from pathlib import Path

import folium
from streamlit.testing.v1 import AppTest

from app_utils.data_loader import (
    KECAMATAN_ORDER,
    load_geojson_dict,
    load_pois_df,
)
from app_utils.map_builder import build_salatiga_interactive_map

APP_FILE = Path(__file__).resolve().parent.parent / "streamlit_app.py"


def test_map_builder_generates_valid_folium_map_for_all_layers() -> None:
    grid_gj = load_geojson_dict("salatiga_grid_500m_decisions.geojson")
    bnd_gj = load_geojson_dict("salatiga_boundary_wgs84.geojson")
    kec_gj = load_geojson_dict("salatiga_kecamatan_wgs84.geojson")
    pois_df = load_pois_df()

    for mode in [
        "Kelas Keputusan Cerdas",
        "Kepadatan POI (unit/km²)",
        "Kepadatan Populasi 2025 (jiwa/km²)",
        "Rasio Terbangun (Built-up)",
    ]:
        fmap = build_salatiga_interactive_map(
            grid_geojson=grid_gj,
            boundary_geojson=bnd_gj,
            kecamatan_geojson=kec_gj,
            pois_df=pois_df,
            selected_kec=KECAMATAN_ORDER,
            layer_mode=mode,
            highlight_grid_id="SLTG_R16_C08",
        )
        assert isinstance(fmap, folium.Map)
        html = fmap.get_root().render()
        assert "SLTG_R16_C08" in html


def test_module2_commercial_map_page_renders_and_filters() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=25).run()
    at.switch_page("app_pages/02_commercial_map.py").run()
    assert not at.exception, f"Halaman 2 gagal dirender: {at.exception}"

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Sel grid tampil"] == "268 sel"
    assert metrics["Penanda POI tampil"] == "108 unit"
    assert metrics["Sel potensi kesenjangan"] == "28 sel"

    # Uji filter kecamatan = Sidorejo + sorot grid hotspot SLTG_R16_C08
    at.pills(key="map_kec_filter").set_value(["Sidorejo"]).run()
    assert not at.exception
    metrics_sid = {m.label: m.value for m in at.metric}
    assert metrics_sid["Sel grid tampil"] == "82 sel"
    assert metrics_sid["Penanda POI tampil"] == "65 unit"

    at.selectbox(key="map_highlight_grid").select("SLTG_R16_C08").run()
    assert not at.exception
    metrics_detail = {m.label: m.value for m in at.metric}
    assert metrics_detail["Jumlah POI"] == "12 unit"
    assert metrics_detail["Status keputusan"] == "R2"
