# Metadata Dataset Penelitian — Kota Salatiga

**Proyek:** Analisis Kepadatan Komersial dan Identifikasi Kesenjangan Persebaran Fasilitas Usaha Perkotaan Menggunakan Artificial Intelligence untuk Mendukung Pengambilan Keputusan Smart City: Studi Kasus Kota Salatiga  
**Tanggal Akuisisi & Pra-pemrosesan:** 1 Desember 2026 (15:00–15:09 UTC / 22:00–22:09 WIB)  
**Bukti Mesin (JSON):** `data/raw/acquisition_manifest.json` dan `data/metadata/preprocessing_log.json`

---

## 1. Inventaris Data Mentah (`data/raw/` — Arsip Asli Tidak Dimodifikasi)

| Berkas | Sumber Resmi | Timestamp / Periode | Ukuran | Resolusi / Cakupan | CRS Asli | Lisensi | SHA-256 (16 karakter awal) |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| `data/raw/osm/salatiga_boundary_osm_raw.json` | OpenStreetMap Overpass (`relation/9686812`, `admin_level=5`) | `2026-12-01T15:00:06Z` | 66,3 KB | Poligon administratif Kota Salatiga | `EPSG:4326` | ODbL 1.0 | `08acc71a53fd9c84` |
| `data/raw/osm/salatiga_pois_osm_raw.json` | OpenStreetMap Overpass (`area 3609686812`) | `2026-12-01T15:01:06Z` | 35,9 KB | 121 objek (108 POI primer + 13 audit pelengkap) | `EPSG:4326` | ODbL 1.0 | `3f1e7efdb3e41386` |
| `data/raw/osm/salatiga_buildings_osm_raw.json` | OpenStreetMap Overpass (`building`, `area 3609686812`) | `2026-12-01T15:02:06Z` | 10,48 MB | 18.076 jejak bangunan (*building footprints*) | `EPSG:4326` | ODbL 1.0 | `bc870616dab03c96` |
| `data/raw/osm/salatiga_roads_osm_raw.json` | OpenStreetMap Overpass (`highway`, `area 3609686812`) | `2026-12-01T15:03:06Z` | 3,88 MB | 5.297 segmen jaringan jalan | `EPSG:4326` | ODbL 1.0 | `e667ff0184f994a1` |
| `data/raw/gadm/gadm41_IDN_3.json.zip` | GADM v4.1 (UC Davis) — Indonesia ADM3 | Rilis v4.1 (`2022-07-20`) | 2,82 MB | Seluruh kecamatan Indonesia (4 kecamatan Salatiga) | `EPSG:4326` | Bebas untuk riset akademik non-komersial | `06f37e41dc662a26` |
| `data/raw/worldpop/idn_pop_2025_CN_100m_R2025A_v1.tif` | WorldPop R2025A v1 (ID `73823`, DOI `10.5258/SOTON/WP00839`) | Estimasi tahun **2025** (`2025-08-03`) | 169,34 MB | 3 arc-sec (~100 m), seluruh Indonesia (Constrained) | `EPSG:4326` | **CC BY 4.0** | `b428a90c3cd2b74b` |

---

## 2. Inventaris Data Terolah (`data/processed/`)

| Berkas | Deskripsi | Jumlah Baris / Fitur | CRS |
| :--- | :--- | :---: | :--- |
| `data/processed/salatiga_boundaries_clean.gpkg` | Layer `kota_salatiga_osm` (1 poligon) & `kecamatan_gadm41` (4 poligon) | 1 + 4 | `EPSG:32749` |
| `data/processed/salatiga_boundary_wgs84.geojson` | Batas Kota Salatiga untuk peta web | 1 | `EPSG:4326` |
| `data/processed/salatiga_kecamatan_wgs84.geojson` | Batas 4 kecamatan (Argomulyo, Sidomukti, Sidorejo, Tingkir) untuk peta web | 4 | `EPSG:4326` |
| `data/processed/salatiga_pois_clean.gpkg` / `.geojson` / `.csv` | POI komersial primer bersih (4 kategori fokus, terdeduplikasi) | 108 | `EPSG:32749` / `EPSG:4326` |
| `data/processed/salatiga_pois_supplementary_audit.csv` | Objek audit pelengkap terpisah (`shop=department_store` = 1, `amenity=marketplace` = 12) | 13 | — (`lat/lon`) |
| `data/processed/salatiga_buildings_clean.gpkg` | Poligon jejak bangunan OSM tervalidasi dan terpotong ke batas Kota Salatiga | 18.075 | `EPSG:32749` |
| `data/processed/salatiga_roads_clean.gpkg` | Segmen jaringan jalan OSM terpotong ke batas Kota Salatiga (`695,224 km`) | 5.297 | `EPSG:32749` |
| `data/processed/worldpop_2025_salatiga_wgs84.tif` | Raster populasi WorldPop 2025 terpotong ke wilayah Salatiga (`124 × 81` piksel, LZW) | 6.024 piksel valid | `EPSG:4326` |
| **`data/processed/salatiga_grid_500m.gpkg`** | Dataset spasial utama grid `500 m × 500 m` (layer `grid_500m_utm49s`) | **268 sel** (`240` valid + `28` *sliver*) | `EPSG:32749` |
| **`data/processed/salatiga_grid_500m.geojson`** | Dataset spasial grid `500 m × 500 m` untuk visualisasi Folium/Streamlit | **268 sel** | `EPSG:4326` |
| **`data/processed/salatiga_grid_500m.csv`** | Dataset tabular grid `500 m × 500 m` (30 kolom atribut/fitur tanpa geometri) | **268 baris × 30 kolom** | — |

---

## 3. Ketentuan Sitasi & Keterbatasan Data

1. **OpenStreetMap:** `© OpenStreetMap contributors`, tersedia di bawah lisensi ODbL 1.0 (`https://www.openstreetmap.org/copyright`). Bersifat *crowdsourced*, tidak mencakup usaha informal yang belum terpetakan, dan tidak menjamin status operasional terkini.
2. **WorldPop 2025 (`R2025A v1`):** Bondarenko M. et al. (2025), *Constrained estimates of 2015–2030 total number of people per grid square at a resolution of 3 arc (approx. 100m at the equator) R2025A version v1*, WorldPop, University of Southampton, DOI: `10.5258/SOTON/WP00839` (CC BY 4.0). Merupakan estimasi penduduk mukim (*residential population*) berstatus versi *alpha*, bukan kepadatan pengunjung *real-time*.
3. **GADM v4.1:** Database of Global Administrative Areas (`https://gadm.org/`), hanya untuk penggunaan akademik non-komersial.
4. **Pemisahan Nol vs. Nilai Hilang (`NaN`):** Nilai `0` pada hitungan POI, bangunan, jalan, dan populasi menunjukkan nol aktual hasil pemetaan/model; `NaN` hanya muncul pada kolom `poi_per_1000_pop` untuk 50 sel (termasuk 28 sel *edge sliver* dan 22 sel valid berpenduduk `< 50` jiwa) agar menghindari pembagian oleh populasi sangat kecil.
