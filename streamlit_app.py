"""
Titik masuk utama (Entrypoint) aplikasi web prototipe penelitian:
SMART COMMERCIAL CITY ANALYTICS — SALATIGA

Mata Kuliah: BD002 – Artificial Intelligence (S2 Sains Data, FSM UKSW)
Arsitektur multipage menggunakan st.navigation & st.Page (Streamlit >= 1.57).
"""

from __future__ import annotations

import streamlit as st

from app_utils.data_loader import verify_required_artifacts

st.set_page_config(
    page_title="SMART COMMERCIAL CITY ANALYTICS — SALATIGA",
    page_icon=":material/location_city:",
    layout="wide",
)

# Sidebar identitas sistem & status data terverifikasi
with st.sidebar:
    st.markdown("### :material/location_city: SMART COMMERCIAL CITY ANALYTICS")
    st.caption("**Studi Kasus Kota Salatiga** · Prototipe Penelitian AI Smart City")
    st.divider()
    st.markdown(
        "**Cakupan Wilayah:** 4 Kecamatan (Argomulyo, Sidomukti, Sidorejo, Tingkir)\n\n"
        "**Unit Analisis:** Grid Spasial `500 m × 500 m` (`EPSG:32749`)\n\n"
        "**Model AI Utama:** `GMM (tied, K=4)` + *Rule-Based Reasoning*\n\n"
        "**Snapshot Data:** OSM (1 Des 2026) · WorldPop 2025 (`R2025A`) · GADM v4.1"
    )
    st.divider()
    st.caption(
        ":material/verified_user: **Prinsip Human-in-the-Loop:** Seluruh luaran merupakan "
        "indikator analitis berbasis data terbuka, bukan rekomendasi investasi atau kebijakan otomatis."
    )

# Verifikasi ketersediaan artefak pipeline riset sebelum merender halaman
missing_files = verify_required_artifacts()
if missing_files:
    st.error(
        "Sebagian berkas dataset terolah atau artefak model belum tersedia:\n- "
        + "\n- ".join(missing_files)
        + "\n\nJalankan terlebih dahulu pipeline `src/preprocessing.py`, `src/modeling.py`, "
        "dan `src/decision_engine.py`.",
        title="Artefak Riset Tidak Lengkap",
    )
    st.stop()

# Navigasi multipage lengkap (Tahap 7 — seluruh 7 modul/halaman aktif)
pages = [
    st.Page(
        "app_pages/01_dashboard_overview.py",
        title="Ringkasan Dashboard",
        icon=":material/dashboard:",
        url_path="dashboard_overview",
        default=True,
        help=(
            "Ringkasan KPI aktual Kota Salatiga, distribusi 5 kelas keputusan cerdas, "
            "komposisi 4 kategori usaha, dan rekap komparatif per kecamatan."
        ),
    ),
    st.Page(
        "app_pages/02_commercial_map.py",
        title="Peta Komersial Interaktif",
        icon=":material/map:",
        url_path="commercial_map",
        help=(
            "Peta geospasial interaktif Folium menampilkan grid 500 m × 500 m, batas 4 kecamatan, "
            "108 penanda POI 4 kategori, pilihan lapisan tematik, serta inspektor detail sel grid."
        ),
    ),
    st.Page(
        "app_pages/03_data_exploration.py",
        title="Eksplorasi Data (EDA)",
        icon=":material/analytics:",
        url_path="data_exploration",
        help=(
            "Eksplorasi statistik & spasial 240 sel valid: distribusi asli vs log1p, matriks Spearman, "
            "kuadran populasi-POI, kurva Lorenz, Global Moran's I, VIF, dan laporan kualitas data."
        ),
    ),
    st.Page(
        "app_pages/04_ai_model_lab.py",
        title="Laboratorium Model AI",
        icon=":material/model_training:",
        url_path="ai_model_lab",
        help=(
            "Perbandingan eksperimen K-Means vs. GMM pada 50 konfigurasi (Silhouette, DBI, CHI, BIC/AIC), "
            "profil klaster, proyeksi PCA, dan daftar 15 sel zona transisi probabilistik."
        ),
    ),
    st.Page(
        "app_pages/05_intelligent_decision.py",
        title="Keputusan Cerdas",
        icon=":material/psychology:",
        url_path="intelligent_decision",
        help=(
            "Penelusuran 5 kelas keputusan (R1a–R5), jejak aturan per sel grid, rekomendasi spesifik "
            "Pemkot/UMKM/Masyarakat, daftar 28 sel potensi kesenjangan, dan analisis risiko error."
        ),
    ),
    st.Page(
        "app_pages/06_scenario_testing.py",
        title="Pengujian Skenario",
        icon=":material/science:",
        url_path="scenario_testing",
        help=(
            "Uji end-to-end 5 skenario riil Kota Salatiga (Hotspot, Service Gap, Low Activity, Under-mapping OSM) "
            "serta simulator skenario kustom (simulasi sintetis what-if) berbasis GMM dan aturan R1a–R5."
        ),
    ),
    st.Page(
        "app_pages/07_methodology_docs.py",
        title="Metodologi & Dokumentasi",
        icon=":material/menu_book:",
        url_path="methodology_docs",
        help=(
            "Identitas riset, 4 pertanyaan penelitian (RQ1–RQ4), audit SHA-256 sumber data, "
            "arsitektur sistem, flowchart, etika human-in-the-loop, dan unduhan dataset terverifikasi."
        ),
    ),
]

current_page = st.navigation(pages, position="sidebar")

st.title(current_page.title, icon=current_page.icon)
current_page.run()
