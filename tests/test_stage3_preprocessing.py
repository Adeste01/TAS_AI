"""
Pengujian validasi otomatis untuk Tahap 3 (Data Acquisition & Preprocessing).
Memverifikasi integritas berkas mentah, konsistensi geometri, konservasi data,
skema kolom, dan ketiadaan anomali nilai pada dataset terolah Kota Salatiga.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd


def test_raw_and_processed_files_exist() -> None:
    expected = [
        "data/raw/acquisition_manifest.json",
        "data/raw/osm/salatiga_boundary_osm_raw.json",
        "data/raw/osm/salatiga_pois_osm_raw.json",
        "data/raw/osm/salatiga_buildings_osm_raw.json",
        "data/raw/osm/salatiga_roads_osm_raw.json",
        "data/raw/gadm/gadm41_IDN_3.json.zip",
        "data/raw/worldpop/idn_pop_2025_CN_100m_R2025A_v1.tif",
        "data/processed/salatiga_boundaries_clean.gpkg",
        "data/processed/salatiga_pois_clean.gpkg",
        "data/processed/salatiga_pois_clean.csv",
        "data/processed/salatiga_grid_500m.gpkg",
        "data/processed/salatiga_grid_500m.geojson",
        "data/processed/salatiga_grid_500m.csv",
        "data/processed/worldpop_2025_salatiga_wgs84.tif",
        "data/metadata/preprocessing_log.json",
    ]
    for rel in expected:
        p = Path(rel)
        assert p.exists() and p.stat().st_size > 0, f"Berkas wajib tidak ditemukan atau kosong: {rel}"


def test_grid_schema_and_conservation() -> None:
    grid = gpd.read_file("data/processed/salatiga_grid_500m.gpkg", layer="grid_500m_utm49s")
    pois = pd.read_csv("data/processed/salatiga_pois_clean.csv")
    log = json.loads(Path("data/metadata/preprocessing_log.json").read_text(encoding="utf-8"))

    # CRS & geometri valid
    assert grid.crs.to_epsg() == 32749
    assert grid.geometry.is_valid.all()
    assert grid["grid_id"].is_unique

    # 4 kecamatan tepat
    expected_kec = {"Argomulyo", "Sidomukti", "Sidorejo", "Tingkir"}
    assert set(grid["kecamatan"].unique()) == expected_kec

    # Konservasi POI 100%
    assert int(grid["poi_total_count"].sum()) == len(pois)
    assert (
        grid["poi_cafe_count"]
        + grid["poi_restaurant_count"]
        + grid["poi_retail_count"]
        + grid["poi_mall_count"]
        == grid["poi_total_count"]
    ).all()

    # Konservasi luas dan populasi
    assert log["grid_validation"]["area_conservation_diff_km2"] < 0.01
    assert log["grid_validation"]["pop_conservation_diff"] < 1.0

    # Batas rentang fitur rasio dan non-negatif
    assert (grid["built_up_ratio"] >= 0.0).all() and (grid["built_up_ratio"] <= 1.0).all()
    assert (grid["poi_category_diversity"] >= 0).all() and (grid["poi_category_diversity"] <= 4).all()
    for col in ["area_km2", "pop_est_2025", "poi_density_per_km2", "pop_density_per_km2", "building_density_per_km2"]:
        assert (grid[col] >= 0).all()
        assert grid[col].isna().sum() == 0

    # Aturan NaN pada poi_per_1000_pop hanya saat pop_est_2025 < 50
    low_pop = grid["pop_est_2025"] < 50.0
    assert grid.loc[low_pop, "poi_per_1000_pop"].isna().all()
    assert grid.loc[~low_pop, "poi_per_1000_pop"].notna().all()
