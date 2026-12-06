"""
Tahap 7 — Modul 7: Halaman 7 — Metodologi & Dokumentasi (Methodology & Documentation)
Menyajikan identitas akademik riset, 4 pertanyaan penelitian (RQ1–RQ4),
inventaris dan jejak audit SHA-256 data mentah, arsitektur sistem cerdas &
flowchart keputusan, ringkasan metodologi AI, etika/keterbatasan
(human-in-the-loop), sitasi resmi, serta tombol unduh dataset terverifikasi.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app_utils.data_loader import (
    DIAGRAMS_DIR,
    PROCESSED_DIR,
    fmt_dec_id,
    load_acquisition_manifest,
    load_grid_decisions_df,
    load_pois_df,
    load_processed_csv,
)

st.caption(
    "Dokumentasi ilmiah lengkap, ketertelusuran sumber data terbuka (audit SHA-256), arsitektur sistem cerdas, "
    "etika penggunaan (human-in-the-loop), serta unduhan artefak riset yang dapat direproduksi."
)

manifest = load_acquisition_manifest()
df_grid = load_grid_decisions_df()
df_pois = load_pois_df()
df_sweep = load_processed_csv("ai_experiment_sweep_all.csv")

# Baris KPI Ringkas Dokumentasi Riset
m1, m2, m3, m4 = st.columns(4, gap="small")
with m1:
    st.metric("Pertanyaan penelitian", "4 RQ", "RQ1–RQ4 selaras dokumen TAS", delta_color="off", border=True, height="stretch")
with m2:
    st.metric("Arsip data mentah", f"{len(manifest['datasets'])} berkas", "OSM · GADM v4.1 · WorldPop 2025", delta_color="off", border=True, height="stretch")
with m3:
    n_valid = int((~df_grid["is_edge_sliver"]).sum())
    n_sliv = int(df_grid["is_edge_sliver"].sum())
    st.metric("Unit analisis grid", f"{len(df_grid)} sel", f"{n_valid} valid · {n_sliv} sliver tepi", delta_color="off", border=True, height="stretch")
with m4:
    st.metric("Eksperimen & artefak", f"{len(df_sweep)} konfigurasi", "3 Notebook · Pipeline modular", delta_color="off", border=True, height="stretch")

tab_id, tab_data, tab_arch, tab_eth = st.tabs(
    [
        "1. Identitas Riset & 4 RQ",
        "2. Sumber Data, Lisensi & Audit SHA-256",
        "3. Arsitektur Sistem, Flowchart & Metodologi AI",
        "4. Etika, Keterbatasan & Unduh Dataset",
    ]
)

# ==============================================================================
# TAB 1: IDENTITAS RISET & 4 PERTANYAAN PENELITIAN
# ==============================================================================
with tab_id:
    with st.container(border=True):
        st.subheader("Identitas proyek akademik")
        st.markdown(
            "- **Judul Penelitian (ID):** *Analisis Kepadatan Komersial dan Identifikasi Kesenjangan Persebaran Fasilitas Usaha Perkotaan Menggunakan Artificial Intelligence untuk Mendukung Pengambilan Keputusan Smart City: Studi Kasus Kota Salatiga*\n"
            "- **Judul Penelitian (EN):** *AI-Based Urban Commercial Density and Service Gap Identification for Smart City Decision Support: A Case Study of Salatiga City, Indonesia*\n"
            "- **Mata Kuliah:** `BD002` — *Artificial Intelligence (Exploratory Artificial Intelligence: From Data Understanding to Intelligent Decision Making)*\n"
            "- **Program Studi & Institusi:** Magister (S2) Sains Data, Fakultas Sains dan Matematika, Universitas Kristen Satya Wacana (UKSW)\n"
            "- **Dosen Pengampu:** Prof. Dr. Hanna Arini Parhusip, M.Sc.nat. (Semester Ganjil 2026/2027)\n"
            "- **Cakupan Spasial:** Seluruh wilayah administratif Kota Salatiga — 4 kecamatan (**Argomulyo, Sidomukti, Sidorejo, Tingkir**; luas poligon OSM `53,0654 km²`, IoU terhadap GADM v4.1 = `0,9753`).\n"
            "- **Status Aplikasi:** Prototipe penelitian akademik (*decision support prototype*), **bukan** sistem perencanaan resmi pemerintah daerah."
        )

    with st.container(border=True):
        st.subheader("Empat pertanyaan penelitian (RQ1–RQ4)")
        rq_rows = [
            {
                "Kode": "RQ1",
                "Pertanyaan Penelitian": (
                    "Bagaimana pola distribusi spasial dan tingkat konsentrasi kepadatan empat kategori fasilitas "
                    "komersial terpetakan (kedai kopi/kafe, restoran/tempat makan, minimarket/supermarket, dan mal) "
                    "pada tingkat grid 500 m × 500 m di seluruh 4 kecamatan Kota Salatiga?"
                ),
                "Halaman Terkait": "Ringkasan Dashboard · Peta Komersial · EDA",
            },
            {
                "Kode": "RQ2",
                "Pertanyaan Penelitian": (
                    "Bagaimana hubungan statistik dan spasial antara kepadatan fasilitas komersial dengan estimasi "
                    "distribusi populasi WorldPop 2025 serta karakteristik kawasan terbangun (OSM Building Footprints)?"
                ),
                "Halaman Terkait": "Eksplorasi Data (EDA)",
            },
            {
                "Kode": "RQ3",
                "Pertanyaan Penelitian": (
                    "Bagaimana perbandingan kinerja kuantitatif, stabilitas, dan interpretabilitas antara K-Means "
                    "(baseline) dan Gaussian Mixture Model / GMM (metode pembanding) menggunakan metrik evaluasi "
                    "internal multi-kriteria (Silhouette, DBI, CHI, BIC/AIC)?"
                ),
                "Halaman Terkait": "Laboratorium Model AI",
            },
            {
                "Kode": "RQ4",
                "Pertanyaan Penelitian": (
                    "Bagaimana hasil klasterisasi AI dapat dipadukan dengan rule-based reasoning yang transparan "
                    "untuk mengklasifikasikan konsentrasi komersial, mendeteksi indikasi service gap, dan menandai "
                    "kondisi insufficient data secara akuntabel (human-in-the-loop)?"
                ),
                "Halaman Terkait": "Keputusan Cerdas · Pengujian Skenario",
            },
        ]
        st.dataframe(
            pd.DataFrame(rq_rows),
            hide_index=True,
            width="stretch",
            alt="Tabel empat pertanyaan penelitian RQ1 hingga RQ4 beserta pemetaan halaman aplikasi",
        )

    with st.container(border=True):
        st.subheader("Kebijakan taksonomi 4 kategori usaha primer (OSM)")
        tax_rows = [
            {"Kategori": "Kedai Kopi & Kafe (`coffee_shop_cafe`)", "Tag OSM Eksak": "`amenity=cafe`, `shop=coffee`", "Jumlah Terpetakan": "21 POI (19,4%)"},
            {"Kategori": "Restoran & Tempat Makan (`restaurant_food`)", "Tag OSM Eksak": "`amenity=restaurant`, `fast_food`, `food_court`", "Jumlah Terpetakan": "57 POI (52,8%)"},
            {"Kategori": "Minimarket & Supermarket (`minimarket_supermarket`)", "Tag OSM Eksak": "`shop=convenience`, `shop=supermarket`", "Jumlah Terpetakan": "27 POI (25,0%)"},
            {"Kategori": "Mal & Pusat Perbelanjaan (`shopping_mall`)", "Tag OSM Eksak": "`shop=mall` (Mall Ramayana, Aneka Jaya, Luwes Swalayan)", "Jumlah Terpetakan": "3 POI (2,8%)"},
        ]
        st.dataframe(
            pd.DataFrame(tax_rows),
            hide_index=True,
            width="stretch",
            alt="Tabel definisi tag OpenStreetMap untuk empat kategori usaha primer Kota Salatiga",
        )
        st.caption(
            "Catatan transparansi: 13 objek pelengkap audit (`1 shop=department_store` Roma dan `12 amenity=marketplace` "
            "termasuk `way/297302866` bernama *Shopping Center*) sengaja dipisahkan ke `salatiga_pois_supplementary_audit.csv` "
            "agar taksonomi 108 POI primer tetap ketat, objektif, dan dapat direproduksi."
        )

# ==============================================================================
# TAB 2: SUMBER DATA, LISENSI & AUDIT SHA-256
# ==============================================================================
with tab_data:
    with st.container(border=True):
        st.subheader("Inventaris arsip data mentah (`data/raw/`) & verifikasi integritas SHA-256")
        st.caption(
            f"Waktu akuisisi terverifikasi: `{manifest['started_utc']}` hingga `{manifest['finished_utc']}` (1 Desember 2026). "
            "Seluruh berkas mentah disimpan utuh dan terpisah dari direktori `data/processed/`."
        )
        raw_rows = []
        for ds_key, meta in manifest["datasets"].items():
            size_mb = float(meta["size_bytes"]) / (1024 * 1024)
            size_txt = f"{fmt_dec_id(size_mb, 2)} MB" if size_mb >= 1.0 else f"{fmt_dec_id(float(meta['size_bytes']) / 1024, 1)} KB"
            ts = meta.get("osm3s_timestamp") or meta.get("last_modified") or meta.get("acquired_utc", "—")
            raw_rows.append(
                {
                    "Dataset": ds_key,
                    "Sumber Resmi": meta["source"],
                    "Lisensi": meta["license"],
                    "Ukuran": size_txt,
                    "Timestamp / Rilis": ts,
                    "SHA-256 (16 awal)": str(meta["sha256"])[:16],
                }
            )
        st.dataframe(
            pd.DataFrame(raw_rows),
            hide_index=True,
            width="stretch",
            alt="Tabel inventaris 6 berkas data mentah proyek beserta sumber resmi, lisensi, ukuran, dan hash SHA-256",
        )

    with st.container(border=True):
        st.subheader("Ringkasan hasil audit ketersediaan & validasi silang data (Tahap 1 & Tahap 3)")
        c_d1, c_d2 = st.columns(2, gap="medium")
        with c_d1:
            st.markdown(
                "**1. Validasi Batas Administratif & Populasi:**\n"
                "- Batas Kota Salatiga pada OSM tercatat sebagai `relation/9686812` (`admin_level=5`, luas `53,0654 km²` pada `EPSG:32749`).\n"
                "- Karena OSM belum memuat 4 poligon kecamatan Salatiga, batas 4 kecamatan menggunakan **GADM v4.1 IDN ADM3** (`53,0934 km²`, **IoU OSM–GADM = `0,9753`**).\n"
                "- Estimasi populasi **WorldPop 2025 Constrained 100 m (`R2025A v1`)** hasil *overlay* tertimbang luas berjumlah **`203.021,17` jiwa** (jumlah grid `203.021,16`), berada tepat di rentang referensi resmi Disdukcapil/BPS (`200.716–205.821` jiwa)."
            )
        with c_d2:
            st.markdown(
                "**2. Sumber Alternatif yang Tidak Tersedia pada Audit Tahap 1:**\n"
                "- *GHSL FTP* (`jeodpp.jrc.ec.europa.eu`): *timeout* 4/4 percobaan → digantikan **OSM Building Footprints** (`18.075` poligon bangunan valid, total luas tapak `2,2608 km²`).\n"
                "- *Portal data lokal* (`data.salatiga.go.id`): kegagalan rantai sertifikat TLS → tidak digunakan sebagai ketergantungan *pipeline* otomatis.\n"
                "- *geoBoundaries IDN ADM3*: mengembalikan HTTP 404 → digantikan **GADM v4.1 ADM3**.\n"
                "- *Catatan Silang Kecamatan Tingkir:* Estimasi WorldPop pada Tingkir (`~37,1–37,9 ribu` jiwa) tercatat ~20% lebih rendah dibanding catatan Disdukcapil (`~47,5 ribu`), sehingga dicatat eksplisit pada peringatan keputusan."
            )

# ==============================================================================
# TAB 3: ARSITEKTUR SISTEM, FLOWCHART & METODOLOGI AI
# ==============================================================================
with tab_arch:
    with st.container(border=True):
        st.subheader("Diagram arsitektur sistem cerdas & flowchart penalaran keputusan")
        arch_path = DIAGRAMS_DIR / "arsitektur_sistem_ai.png"
        if arch_path.exists():
            st.image(
                str(arch_path),
                width="stretch",
                alt="Diagram arsitektur end-to-end sistem cerdas SMART COMMERCIAL CITY ANALYTICS SALATIGA dari akuisisi data hingga antarmuka Streamlit",
                caption="Gambar 1. Arsitektur Sistem Cerdas End-to-End (Akuisisi Data → Pra-pemrosesan Grid 500 m → Klasterisasi GMM/K-Means → Mesin Aturan R1a–R5 → Antarmuka Streamlit).",
            )
        st.divider()
        fc_path = DIAGRAMS_DIR / "flowchart_keputusan_ai.png"
        if fc_path.exists():
            st.image(
                str(fc_path),
                width="stretch",
                alt="Flowchart alur penalaran keputusan hibrida dari pemeriksaan data tepi dan under-mapping OSM hingga penetapan 5 kelas keputusan MECE",
                caption="Gambar 2. Flowchart Proses Penalaran Keputusan Hibrida (Aturan Pengaman R1a/R1b → Konsentrasi R2/R3 → Deteksi Kesenjangan R4 → Aktivitas Rendah R5).",
            )

    with st.container(border=True):
        st.subheader("Ringkasan metodologi spasial, klasterisasi AI, dan sistem keputusan")
        st.markdown(
            "1. **Unit Analisis & Proyeksi Metrik:** Grid seragam **`500 m × 500 m`** (`0,25 km²`, kelipatan eksak `5 × 5` piksel WorldPop `100 m`, selaras jangkauan jalan kaki 5–7 menit) pada proyeksi **`EPSG:32749` (WGS 84 / UTM Zone 49S)**. Menghasilkan `268` sel (`240` sel valid + `28` sel tepi *sliver* dengan `area_fraction < 0,10` yang dikecualikan dari pelatihan AI untuk mencegah *denominator explosion*).\n"
            "2. **Seleksi 4 Fitur Inti Non-Redundan (Uji VIF Tahap 4):** Dari 6 kandidat fitur awal (VIF mencapai `17,20` akibat korelasi `poi_density` ↔ `poi_diversity` $\\rho = 0,9987$), dipilih 4 fitur inti bebas multikolinearitas (seluruh VIF `< 2,5`): `poi_density_per_km2` (`1,55`), `pop_density_per_km2` (`2,13`), `built_up_ratio` (`2,00`), dan `road_density_km_per_km2` (`2,31`).\n"
            "3. **Skema Pra-pemrosesan (`selective_log1p_scaled`):** Transformasi $\\ln(1+x)$ pada fitur berkecondongan ekstrem (`poi_density_per_km2`, `built_up_ratio × 100`), skala linear pada `pop_density` dan `road_density`, dilanjutkan standardisasi `StandardScaler`.\n"
            "4. **Eksperimen AI (50 Konfigurasi `K-Means` vs. `GMM`):** Model **`GMM (tied, K=4)`** (`n_init=30`, `random_state=42`) dipilih sebagai model utama karena menghindari *covariance variance collapse* (yang terjadi pada `GMM full/diag` akibat *zero-inflation* POI), mengungguli `K-Means (K=4)` pada *Silhouette* (`0,4366` vs `0,3934`), membentuk siku utama *BIC* (`1.474,18`, $\\Delta\\text{BIC} = -305,6$ dari `K=3`), mencapai stabilitas sempurna **5-seed ARI = `1,0000`**, serta menyediakan probabilitas posterior untuk menandai `15` sel zona transisi ($P_{\\max} < 0,80$).\n"
            "5. **Sistem Keputusan Hibrida (`R1a–R5`):** Memetakan seluruh `268` sel secara *mutually exclusive and collectively exhaustive* (MECE) ke dalam 5 kelas: Konsentrasi Tinggi (`R2`: 14 sel), Aktivitas Sedang (`R3`: 24 sel), Potensi Kesenjangan (`R4`: 28 sel), Aktivitas Rendah (`R5`: 168 sel), dan Data Tidak Memadai (`R1a`: 28 sel tepi + `R1b`: 6 sel *under-mapping* OSM)."
        )

# ==============================================================================
# TAB 4: ETIKA, KETERBATASAN, SITASI & UNDUH DATASET
# ==============================================================================
with tab_eth:
    with st.container(border=True):
        st.subheader("Prinsip etika AI, human-in-the-loop, dan keterbatasan penelitian")
        st.warning(
            "Prototipe **SMART COMMERCIAL CITY ANALYTICS — SALATIGA** dirancang ketat sebagai alat bantu eksplorasi "
            "dan penyaringan awal (*exploratory decision support*). Sistem ini **tidak boleh** digunakan sebagai "
            "pengambil keputusan otomatis untuk perizinan usaha, investasi komersial, maupun penetapan zonasi tanpa "
            "verifikasi lapangan, tinjauan regulasi RTRW/RDTR, dan pertimbangan ahli manusia (*human-in-the-loop*).",
            icon=":material/verified_user:",
            title="Guardrail Etika & Prinsip Human-in-the-Loop",
        )
        st.markdown(
            "**Lima keterbatasan utama yang wajib diperhatikan pembaca dan pengguna:**\n"
            "1. **Bias Kelengkapan *Crowdsourcing* OSM:** Tercatat `108` POI primer pada *snapshot* 1 Desember 2026; usaha mikro/warung informal maupun perubahan tutup/buka usaha terkini belum tentu terpetakan.\n"
            "2. **Populasi Mukim vs. Mobilitas Harian:** WorldPop 2025 mengukur estimasi penduduk bermukim (*residential*), bukan volume komuter, pekerja harian, mahasiswa kampus, atau wisatawan.\n"
            "3. **Efek Batas Spasial (*MAUP / Border Effect*):** Pengelompokan ke grid `500 m × 500 m` menyebabkan sebagian sel `R4` (seperti `SLTG_R13_C08` di Sidomukti) tampak memiliki 0 POI padahal berbatasan langsung dengan sel *hotspot* tetangga dalam jarak jalan kaki.\n"
            "4. **Variasi Estimasi WorldPop Tingkat Kecamatan:** Hasil validasi silang menunjukkan estimasi populasi Kecamatan Tingkir pada raster WorldPop `R2025A` ~20% lebih rendah daripada catatan Disdukcapil.\n"
            "5. **Ketiadaan Variabel Ekonomi-Regulasi:** Model belum memasukkan harga sewa lahan, daya beli rumah tangga, data omzet, kepadatan lalu lintas aktual, maupun peta zonasi resmi RDTR Kota Salatiga."
        )

    with st.container(border=True):
        st.subheader("Sitasi sumber data terbuka & unduh artefak terverifikasi")
        st.markdown(
            "- **OpenStreetMap:** `© OpenStreetMap contributors`, tersedia di bawah lisensi *Open Database License (ODbL 1.0)* (`https://www.openstreetmap.org/copyright`).\n"
            "- **WorldPop 2025 (`R2025A v1`):** Bondarenko, M. et al. (2025). *Constrained estimates of 2015–2030 total number of people per grid square at a resolution of 3 arc (approx. 100m at the equator) R2025A version v1*. WorldPop, University of Southampton. DOI: `10.5258/SOTON/WP00839` (Lisensi CC BY 4.0).\n"
            "- **GADM v4.1:** Database of Global Administrative Areas (`https://gadm.org/`), digunakan khusus untuk penelitian akademik non-komersial."
        )

        st.markdown("#### Unduh dataset terolah & hasil eksperimen (CSV)")
        d1, d2, d3 = st.columns(3, gap="small")
        with d1:
            st.download_button(
                label="Unduh grid keputusan (268 sel · CSV)",
                data=(PROCESSED_DIR / "salatiga_grid_500m_decisions.csv").read_bytes(),
                file_name="salatiga_grid_500m_decisions.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
                key="doc_dl_grid",
            )
        with d2:
            st.download_button(
                label=f"Unduh POI bersih ({len(df_pois)} POI · CSV)",
                data=(PROCESSED_DIR / "salatiga_pois_clean.csv").read_bytes(),
                file_name="salatiga_pois_clean.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
                key="doc_dl_pois",
            )
        with d3:
            st.download_button(
                label=f"Unduh eksperimen AI ({len(df_sweep)} uji · CSV)",
                data=(PROCESSED_DIR / "ai_experiment_sweep_all.csv").read_bytes(),
                file_name="ai_experiment_sweep_all.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
                key="doc_dl_ai",
            )
