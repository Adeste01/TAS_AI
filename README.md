# SMART COMMERCIAL CITY ANALYTICS — SALATIGA

**Judul Penelitian (ID):** *Analisis Kepadatan Komersial dan Identifikasi Kesenjangan Persebaran Fasilitas Usaha Perkotaan Menggunakan Artificial Intelligence untuk Mendukung Pengambilan Keputusan Smart City: Studi Kasus Kota Salatiga*  
**Judul Penelitian (EN):** *AI-Based Urban Commercial Density and Service Gap Identification for Smart City Decision Support: A Case Study of Salatiga City, Indonesia*

- **Mata Kuliah:** `BD002` — *Artificial Intelligence* (*Exploratory Artificial Intelligence: From Data Understanding to Intelligent Decision Making*)
- **Program Studi:** Magister (S2) Sains Data, Fakultas Sains dan Matematika, Universitas Kristen Satya Wacana (UKSW)
- **Dosen Pengampu:** Prof. Dr. Hanna Arini Parhusip, M.Sc.nat.
- **Semester:** Ganjil 2026/2027
- **Status Sistem:** Prototipe Penelitian Akademik (*Exploratory Decision Support Prototype*), **bukan** sistem perencanaan resmi pemerintah daerah.

---

## 1. Ringkasan Temuan Utama (Data Aktual Terverifikasi)

- **Cakupan Spasial:** Seluruh wilayah Kota Salatiga pada 4 kecamatan (**Argomulyo, Sidomukti, Sidorejo, Tingkir**), luas poligon OSM `53,0654 km²` (`EPSG:32749`, IoU terhadap GADM v4.1 = `0,9753`), dibagi menjadi **268 sel grid `500 m × 500 m`** (`240` sel valid + `28` sel *edge sliver* dengan fraksi luas `< 10%`).
- **Inventaris Data Aktual:** `108` POI komersial primer unik OSM (57 restoran/tempat makan, 27 minimarket/supermarket, 21 kedai kopi/kafe, 3 mal/pusat perbelanjaan), `18.075` poligon bangunan OSM (`2,2608 km²`), `5.297` segmen jalan (`695,224 km`), dan estimasi penduduk **WorldPop 2025 Constrained 100 m (`R2025A v1`)** sebesar **`203.021,17` jiwa**.
- **Ketimpangan Spasial (EDA):** Indeks Gini spasial POI sebesar **`0,9117`** (10 sel terpadat menampung `59,26%` total POI; Kecamatan Sidorejo sendiri menampung `64` POI atau `59,26%`). Seluruh 5 indikator spasial menunjukkan autokorelasi positif signifikan (*Global Moran's I*, $p = 0,001$).
- **Model AI Terpilih:** **`GMM (tied, K=4)`** pada 4 fitur inti non-redundan (`VIF < 2,5`, transformasi `selective_log1p_scaled`) mengungguli baseline `K-Means (K=4)` pada *Silhouette* (`0,4366` vs `0,3934`), membentuk siku utama *BIC* (`1.474,18`, $\Delta\text{BIC} = -305,6$), mencapai stabilitas sempurna **5-seed ARI = `1,0000`**, serta menandai `15` sel zona transisi probabilistik ($P_{\max} < 0,80$).
- **Luaran Keputusan Cerdas Hibrida (`R1a–R5`, MECE 268 sel):**
  - `R2` — **Konsentrasi Komersial Tinggi:** `14` sel (`78` POI / `72,2%`)
  - `R3` — **Aktivitas Komersial Sedang:** `24` sel (`30` POI / `27,8%`)
  - `R4` — **Potensi Kesenjangan Layanan Komersial:** `28` sel (`46.098` jiwa: Argomulyo 11, Sidomukti 8, Sidorejo 5, Tingkir 4; 9 Prioritas Verifikasi Tinggi + 19 Menengah)
  - `R5` — **Aktivitas Komersial Rendah:** `168` sel
  - `R1a`/`R1b` — **Data Tidak Memadai:** `34` sel (`28` sel tepi `R1a` + `6` sel audit *under-mapping* OSM `R1b`)

---

## 2. Struktur Direktori Proyek

```text
TAS Prof. Hanna/
├── .streamlit/config.toml               # Konfigurasi tema resmi Streamlit
├── streamlit_app.py                     # Titik masuk utama multipage (st.navigation)
├── app_pages/                           # 7 halaman modular aplikasi Streamlit
│   ├── 01_dashboard_overview.py         # Halaman 1: Ringkasan Dashboard
│   ├── 02_commercial_map.py             # Halaman 2: Peta Komersial Interaktif (Folium)
│   ├── 03_data_exploration.py           # Halaman 3: Eksplorasi Data (EDA)
│   ├── 04_ai_model_lab.py               # Halaman 4: Laboratorium Model AI (K-Means vs GMM)
│   ├── 05_intelligent_decision.py       # Halaman 5: Keputusan Cerdas (Rule Trace & Prioritas)
│   ├── 06_scenario_testing.py           # Halaman 6: Pengujian Skenario Riil & Simulator Kustom
│   └── 07_methodology_docs.py           # Halaman 7: Metodologi, Audit SHA-256 & Unduhan
├── app_utils/                           # Utilitas data loader (@st.cache_data) & builder peta
├── src/                                 # Pipeline riset modular (dapat dijalankan ulang)
│   ├── preprocessing.py                 # Tahap 3: Pembersihan & pembangunan grid 500 m
│   ├── eda.py                           # Tahap 4: Statistik deskriptif, Moran's I, Lorenz, VIF
│   ├── modeling.py                      # Tahap 5: Sweep 50 konfigurasi K-Means vs GMM
│   └── decision_engine.py               # Tahap 6: Mesin penalaran aturan R1a–R5 & simulasi
├── notebooks/                           # 3 Jupyter Notebook reproducible (telah dieksekusi)
│   ├── 01_data_acquisition_preprocessing.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   └── 03_ai_clustering_experiments.ipynb
├── data/
│   ├── raw/                             # Arsip data mentah asli + acquisition_manifest.json (SHA-256)
│   ├── processed/                       # Dataset bersih (GPKG, GeoJSON, CSV, JSON)
│   └── metadata/                        # Log pra-pemrosesan, audit data & metadata lisensi
├── models/clustering_artifacts.joblib   # Artefak scaler + GMM(tied,K=4) + K-Means(K=4,K=3)
├── docs/                                # Dokumentasi tahap 0–9, diagram arsitektur/flowchart & bukti skenario
├── reports/
│   ├── laporan_ilmiah_tas.md            # Laporan ilmiah individu final (est. 14,2 hlm inti + lampiran)
│   └── figures/                         # 14 visualisasi EDA, AI, keputusan, diagram & skenario
├── scripts/                             # Skrip akuisisi, diagram, uji skenario, runtime & audit konsistensi
├── tests/                               # Suite pengujian otomatis pytest (pipeline & 7 modul web)
├── requirements.txt                     # Daftar dependensi Python
└── README.md                            # Panduan instalasi & reproduksi proyek
```

---

## 3. Prasyarat dan Instalasi

1. **Prasyarat:** Python `3.12+` dan `pip`.
2. **Buat dan aktifkan *virtual environment* (Windows PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. **Instal seluruh dependensi:**
   ```powershell
   pip install -r requirements.txt
   ```

---

## 4. Menjalankan Aplikasi Web Prototipe (Streamlit)

Pastikan seluruh artefak pada `data/processed/` dan `models/clustering_artifacts.joblib` tersedia, lalu jalankan:

```powershell
streamlit run streamlit_app.py
```

Aplikasi akan berjalan secara lokal (bawaan `http://localhost:8501`) dengan **7 halaman navigasi**:
1. **Ringkasan Dashboard** — KPI aktual, distribusi 5 kelas keputusan, 4 kategori usaha, dan rekap 4 kecamatan.
2. **Peta Komersial Interaktif** — Peta Folium dengan lapisan tematik, batas kecamatan, penanda 108 POI, dan inspektor sel.
3. **Eksplorasi Data (EDA)** — Skala asli vs `log1p`, korelasi Spearman, kuadran populasi–POI, kurva Lorenz, Moran's I, dan VIF.
4. **Laboratorium Model AI** — Perbandingan 50 konfigurasi K-Means vs GMM, profil klaster, proyeksi PCA, dan 15 sel zona transisi.
5. **Keputusan Cerdas** — Jejak aturan (`R1a–R5`) per sel, pengalih perspektif (Pemkot/UMKM/Masyarakat), daftar 28 sel `R4` & 6 sel `R1b`.
6. **Pengujian Skenario** — Verifikasi *end-to-end* 5 skenario riil Kota Salatiga dan simulator skenario kustom (`[SIMULASI SINTETIS]`).
7. **Metodologi & Dokumentasi** — Identitas riset, `RQ1–RQ4`, jejak audit SHA-256, diagram arsitektur & *flowchart*, etika, dan unduhan CSV.

---

## 5. Reproduksi Pipeline Riset & Pengujian Otomatis

- **Menjalankan ulang *pipeline* dari data mentah terarsip:**
  ```powershell
  python src/preprocessing.py
  python src/eda.py
  python src/modeling.py
  python src/decision_engine.py
  ```
- **Menjalankan seluruh rangkaian pengujian otomatis (`pytest`):**
  ```powershell
  python -m pytest tests/ -v
  ```
- **Memverifikasi *runtime* seluruh 7 halaman Streamlit secara otomatis:**
  ```powershell
  python scripts/verify_streamlit_runtime.py
  ```

---

## 6. Lisensi Sumber Data & Prinsip *Human-in-the-Loop*

- **OpenStreetMap:** `© OpenStreetMap contributors`, Lisensi **ODbL 1.0** (`https://www.openstreetmap.org/copyright`).
- **WorldPop 2025 (`R2025A v1`):** Bondarenko, M. et al. (2025), DOI `10.5258/SOTON/WP00839`, Lisensi **CC BY 4.0**.
- **GADM v4.1:** Database of Global Administrative Areas (`https://gadm.org/`), khusus riset akademik non-komersial.
- **Prinsip *Human-in-the-Loop*:** Seluruh luaran klasterisasi dan kelas keputusan pada prototipe ini merupakan **indikator analitis awal berbasis data terbuka**, bukan keputusan investasi, perizinan, atau kebijakan tata ruang otomatis. Verifikasi lapangan terhadap UMKM informal, daya beli, aksesibilitas aktual, dan kesesuaian RTRW/RDTR tetap wajib dilakukan oleh pengambil keputusan manusia.
