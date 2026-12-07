"""
Modul pemuatan data terverifikasi (Single Source of Truth) untuk aplikasi
SMART COMMERCIAL CITY ANALYTICS — SALATIGA.

Seluruh data dibaca langsung dari keluaran pipeline riset Tahap 3–6 pada
data/processed/ dan models/, tanpa menghasilkan angka fiktif.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
DIAGRAMS_DIR = PROJECT_ROOT / "docs" / "diagrams"

KECAMATAN_ORDER = ["Sidorejo", "Sidomukti", "Tingkir", "Argomulyo"]

CAT_LABELS_ID = {
    "coffee_shop_cafe": "Kedai Kopi & Kafe",
    "restaurant_food": "Restoran & Tempat Makan",
    "minimarket_supermarket": "Minimarket & Supermarket",
    "shopping_mall": "Mal & Pusat Perbelanjaan",
}

DECISION_ORDER = [
    "High Commercial Concentration",
    "Moderate Commercial Activity",
    "Potential Commercial Service Gap",
    "Low Commercial Activity",
    "Insufficient Data",
]

DECISION_LABELS_ID = {
    "High Commercial Concentration": "Konsentrasi Komersial Tinggi",
    "Moderate Commercial Activity": "Aktivitas Komersial Sedang",
    "Potential Commercial Service Gap": "Potensi Kesenjangan Layanan Komersial",
    "Low Commercial Activity": "Aktivitas Komersial Rendah",
    "Insufficient Data": "Data Tidak Memadai",
}

DECISION_COLORS = {
    "High Commercial Concentration": "#c53030",
    "Moderate Commercial Activity": "#3182ce",
    "Potential Commercial Service Gap": "#dd6b20",
    "Low Commercial Activity": "#94a3b8",
    "Insufficient Data": "#805ad5",
}

REQUIRED_ARTIFACTS = [
    PROCESSED_DIR / "salatiga_grid_500m_decisions.csv",
    PROCESSED_DIR / "salatiga_grid_500m_decisions.geojson",
    PROCESSED_DIR / "salatiga_pois_clean.csv",
    PROCESSED_DIR / "salatiga_boundary_wgs84.geojson",
    PROCESSED_DIR / "salatiga_kecamatan_wgs84.geojson",
    PROCESSED_DIR / "eda_summary_stats.json",
    PROCESSED_DIR / "ai_experiment_summary.json",
    PROCESSED_DIR / "decision_summary.json",
    MODELS_DIR / "clustering_artifacts.joblib",
]


def verify_required_artifacts() -> list[str]:
    """Mengembalikan daftar jalur relatif berkas wajib yang tidak ditemukan."""
    missing = []
    for path in REQUIRED_ARTIFACTS:
        if not path.exists() or path.stat().st_size == 0:
            missing.append(str(path.relative_to(PROJECT_ROOT)))
    return missing


def fmt_int_id(val: float | int) -> str:
    """Memformat bilangan bulat dengan pemisah ribuan titik (gaya Indonesia)."""
    return f"{int(round(float(val))):,}".replace(",", ".")


def fmt_dec_id(val: float, decimals: int = 2) -> str:
    """Memformat bilangan desimal dengan titik ribuan dan koma desimal (gaya Indonesia)."""
    raw = f"{float(val):,.{decimals}f}"
    return raw.replace(",", "_").replace(".", ",").replace("_", ".")


@st.cache_data(ttl=3600, max_entries=4)
def load_grid_decisions_df() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / "salatiga_grid_500m_decisions.csv")
    df["is_edge_sliver"] = df["is_edge_sliver"].astype(bool)
    return df


@st.cache_data(ttl=3600, max_entries=4)
def load_pois_df() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / "salatiga_pois_clean.csv")
    df["category_id"] = df["category"].map(CAT_LABELS_ID).fillna(df["category"])
    return df


@st.cache_data(ttl=3600, max_entries=6)
def load_geojson_dict(filename: str) -> dict[str, Any]:
    return json.loads((PROCESSED_DIR / filename).read_text(encoding="utf-8"))


@st.cache_data(ttl=3600, max_entries=10)
def load_json_summary(filename: str, from_metadata: bool = False) -> dict[str, Any]:
    base = METADATA_DIR if from_metadata else PROCESSED_DIR
    return json.loads((base / filename).read_text(encoding="utf-8"))


@st.cache_data(ttl=3600, max_entries=10)
def load_processed_csv(filename: str) -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / filename)


@st.cache_data(ttl=3600, max_entries=2)
def load_acquisition_manifest() -> dict[str, Any]:
    return json.loads((RAW_DIR / "acquisition_manifest.json").read_text(encoding="utf-8"))


@st.cache_resource(max_entries=2)
def load_clustering_artifacts() -> dict[str, Any]:
    return joblib.load(MODELS_DIR / "clustering_artifacts.joblib")
