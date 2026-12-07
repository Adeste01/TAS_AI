"""
Tahap 6 — Modul Mesin Penalaran Berbasis Aturan (Rule-Based Reasoning Engine)
Studi Kasus: Kota Salatiga, Jawa Tengah, Indonesia

Mengintegrasikan hasil klasterisasi AI terpilih (GMM tied, K=4 beserta
probabilitas keanggotaan lunak P(z|x)) dengan aturan keputusan deterministik
yang transparan, dapat dilacak (rule trace), sadar ketidakpastian, dan
menerapkan prinsip human-in-the-loop.

Lima kelas keluaran keputusan (MECE — saling lepas & menyeluruh):
1. High Commercial Concentration (Konsentrasi Komersial Tinggi)
2. Moderate Commercial Activity (Aktivitas Komersial Sedang)
3. Low Commercial Activity (Aktivitas Komersial Rendah)
4. Potential Commercial Service Gap (Potensi Kesenjangan Layanan Komersial)
5. Insufficient Data (Data Tidak Memadai)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from src.modeling import CORE_FEATURES, apply_saved_transform

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
FIGURES_DIR = Path("reports/figures")

# Ambang batas terjustifikasi secara empiris dari distribusi 240 sel valid Tahap 4–5
THRESHOLDS = {
    "edge_sliver_min_area_fraction": 0.10,       # < 10% (0,025 km²) -> R1a Insufficient Data
    "pop_high_q3_jiwa_per_km2": 5252.39,         # Kuartil 3 (Q3) kepadatan penduduk 240 sel valid
    "pop_very_high_p85_jiwa_per_km2": 7033.23,   # Persentil 85 untuk prioritas verifikasi gap
    "built_up_osm_min_verified": 0.03,           # >= 3% tapak bangunan OSM -> pemetaan OSM cukup terverifikasi
    "built_up_high_verified": 0.10,              # >= 10% -> kawasan terbangun sangat padat
    "poi_high_density_per_km2": 12.0,            # >= 12 POI/km² (>= 3 POI / 0,25 km²), selaras GMM K3
    "gmm_uncertainty_prob_threshold": 0.80,      # P_max < 0,80 -> Zona Transisi Klaster
}

DECISION_LABELS_ID = {
    "High Commercial Concentration": "Konsentrasi Komersial Tinggi",
    "Moderate Commercial Activity": "Aktivitas Komersial Sedang",
    "Low Commercial Activity": "Aktivitas Komersial Rendah",
    "Potential Commercial Service Gap": "Potensi Kesenjangan Layanan Komersial",
    "Insufficient Data": "Data Tidak Memadai",
}

DECISION_COLORS = {
    "High Commercial Concentration": "#c53030",     # Merah tua
    "Moderate Commercial Activity": "#3182ce",      # Biru
    "Potential Commercial Service Gap": "#dd6b20",  # Oranye kuat
    "Low Commercial Activity": "#cbd5e0",           # Abu muda
    "Insufficient Data": "#805ad5",                 # Ungu (kualitas/cakupan data)
}


def build_role_recommendations(decision_class: str, priority_note: str = "") -> dict[str, str]:
    """Menyusun rekomendasi terpisah per kelompok pengguna dengan pagar etika human-in-the-loop."""
    if decision_class == "High Commercial Concentration":
        return {
            "pemerintah": (
                "Pantau kepadatan lalu lintas, ketersediaan parkir, pengelolaan sampah komersial, dan "
                "kepatuhan tata ruang pada koridor inti komersial ini untuk menjaga daya dukung kawasan."
            ),
            "umkm": (
                "Zona ini menunjukkan tingkat persaingan fasilitas komersial terpetakan yang tinggi. "
                "Pelaku usaha perlu melakukan diferensiasi produk/layanan serta analisis biaya sewa sebelum berekspansi."
            ),
            "masyarakat": (
                "Wilayah dengan ketersediaan pilihan fasilitas komersial terpetakan paling tinggi dan beragam "
                "(namun kepadatan fasilitas bukan indikator langsung kepadatan pengunjung saat ini)."
            ),
        }
    if decision_class == "Moderate Commercial Activity":
        return {
            "pemerintah": (
                "Dukung konektivitas koridor ekonomi sekunder serta dorong pemutakhiran data usaha formal "
                "dan UMKM lokal agar pemetaan layanan komersial kota lebih komprehensif."
            ),
            "umkm": (
                "Menunjukkan aktivitas komersial aktif skala menengah dengan tingkat aglomerasi lebih rendah "
                "dari inti kota; layak dijadikan bahan perbandingan awal sebelum survei daya beli lapangan."
            ),
            "masyarakat": (
                "Tersedia sejumlah fasilitas komersial harian terpetakan dalam jangkauan lokal, meski keragaman "
                "kategorinya lebih terbatas dibanding pusat kota."
            ),
        }
    if decision_class == "Potential Commercial Service Gap":
        tier_txt = f" ({priority_note})" if priority_note else ""
        return {
            "pemerintah": (
                f"Indikator prioritas survei lapangan{tier_txt}: wilayah berpenduduk mukim padat dan terbangun "
                "namun minim fasilitas komersial terpetakan di OSM. Lakukan verifikasi silang dengan data "
                "perizinan OSS/NIB, keberadaan usaha informal, serta kesesuaian zonasi RDTR/RTRW."
            ),
            "umkm": (
                "Hanya merupakan sinyal penyaringan awal berbasis data terbuka—BUKAN rekomendasi otomatis "
                "membuka usaha. Wajib melakukan survei lapangan untuk memeriksa usaha informal/warung yang "
                "belum terpetakan di OSM, daya beli warga, aksesibilitas, dan regulasi setempat."
            ),
            "masyarakat": (
                "Mengindikasikan kemungkinan keterbatasan fasilitas komersial formal yang terpetakan pada "
                "lingkungan permukiman padat, namun usaha lokal skala kecil tetap mungkin beroperasi di lapangan."
            ),
        }
    if decision_class == "Low Commercial Activity":
        return {
            "pemerintah": (
                "Pertahankan fungsi ruang sesuai peruntukan (pinggiran, pertanian, ruang terbuka, atau "
                "permukiman kepadatan rendah–menengah) serta pantau pertumbuhan penduduk secara berkala."
            ),
            "umkm": (
                "Basis estimasi kepadatan penduduk mukim masih di bawah kuartil atas kota; ekspansi komersial "
                "memerlukan kajian permintaan khusus (mis. wisata/koridor jalan utama) dan tidak disarankan "
                "hanya berdasarkan ketiadaan kompetitor."
            ),
            "masyarakat": (
                "Kawasan berkepadatan penduduk dan fasilitas komersial terpetakan rendah; akses kebutuhan "
                "komersial utama umumnya bergantung pada koridor pusat atau kecamatan sekitar."
            ),
        }
    # Insufficient Data
    return {
        "pemerintah": (
            "Lakukan audit kelengkapan pemetaan geospasial (pembaruan data bangunan/POI atau verifikasi batas "
            "tepi kota) sebelum menjadikan sel ini dasar evaluasi pemerataan layanan komersial."
        ),
        "umkm": (
            "Data terbuka pada sel ini belum memadai untuk menyimpulkan tingkat persaingan maupun peluang "
            "layanan; jangan mengambil keputusan bisnis tanpa survei langsung di lokasi."
        ),
        "masyarakat": (
            "Status data belum memadai (sel tepi batas kota sangat sempit atau indikasi kuat kurangnya "
            "pemetaan sukarelawan OSM pada area berpenduduk padat)."
        ),
    }


def evaluate_decision_row(
    *,
    poi_density_per_km2: float,
    pop_density_per_km2: float,
    built_up_ratio: float,
    road_density_km_per_km2: float,
    area_fraction: float = 1.0,
    is_edge_sliver: bool = False,
    gmm_cluster: int | None = None,
    gmm_max_proba: float | None = None,
    kecamatan: str = "",
    poi_total_count: int | None = None,
) -> dict[str, Any]:
    """
    Mengevaluasi satu sel grid (aktual maupun simulasi skenario) melalui
    pohon aturan deterministik R1a -> R1b -> R2 -> R3 -> R4 -> R5.
    """
    cautions: list[str] = []

    # Cek validitas angka input (NaN / negatif)
    numeric_vals = [poi_density_per_km2, pop_density_per_km2, built_up_ratio, road_density_km_per_km2, area_fraction]
    invalid_numeric = any(v is None or pd.isna(v) or float(v) < 0 for v in numeric_vals)

    # Catatan ketidakpastian probabilistik GMM
    uncertainty_status = "Tidak Berlaku (Dikecualikan)"
    if gmm_max_proba is not None and not pd.isna(gmm_max_proba):
        if float(gmm_max_proba) < THRESHOLDS["gmm_uncertainty_prob_threshold"]:
            uncertainty_status = f"Zona Transisi Klaster (P_max = {float(gmm_max_proba):.2f} < 0,80)"
            cautions.append(
                f"Sel berada pada batas transisi antar-klaster GMM (P_max={float(gmm_max_proba):.2f}); "
                "interpretasi perlu kehati-hatian tambahan."
            )
        else:
            uncertainty_status = f"Keyakinan Klaster Tinggi (P_max = {float(gmm_max_proba):.2f})"

    # Catatan validasi khusus Kecamatan Tingkir (dari Tahap 3)
    if str(kecamatan).strip().lower() == "tingkir":
        cautions.append(
            "Catatan validasi Tahap 3: estimasi populasi WorldPop 2025 di Kec. Tingkir ~20% lebih rendah "
            "dari referensi Disdukcapil, sehingga potensi kesenjangan layanan bisa sedikit ter-underestimasi."
        )

    # --- ATURAN R1a: Sel Tepi Sliver atau Input Tidak Lengkap ---
    if invalid_numeric or bool(is_edge_sliver) or float(area_fraction) < THRESHOLDS["edge_sliver_min_area_fraction"]:
        decision = "Insufficient Data"
        rule_id = "R1a"
        priority_tier = "Tidak Berlaku"
        reason = (
            "Input fitur tidak lengkap/tidak valid."
            if invalid_numeric
            else (
                f"Sel tepi perbatasan kota terlalu sempit (fraksi luas = {float(area_fraction)*100:.1f}% < 10% "
                "dari sel penuh 0,25 km²) sehingga rawan distorsi kepadatan dan dikecualikan dari pelatihan AI."
            )
        )
        cautions.append("Keputusan ditahan pada kelas Insufficient Data untuk mencegah estimasi kepadatan semu.")

    # --- ATURAN R1b: Deteksi Indikasi Under-mapping Berat OSM ---
    elif (
        float(poi_density_per_km2) == 0.0
        and float(pop_density_per_km2) >= THRESHOLDS["pop_high_q3_jiwa_per_km2"]
        and float(built_up_ratio) < THRESHOLDS["built_up_osm_min_verified"]
    ):
        decision = "Insufficient Data"
        rule_id = "R1b"
        priority_tier = "Audit Pemetaan OSM"
        reason = (
            f"Estimasi populasi tinggi ({float(pop_density_per_km2):,.1f} jiwa/km² ≥ Q3 {THRESHOLDS['pop_high_q3_jiwa_per_km2']:,.2f}) "
            f"dan 0 POI, tetapi cakupan tapak bangunan OSM sangat rendah (built_up_ratio = {float(built_up_ratio):.4f} < 0,03). "
            "Kondisi ini mengindikasikan kurangnya pemetaan sukarelawan OSM (under-mapping) sehingga ditahan sebagai Insufficient Data."
        )
        cautions.append("Mencegah kesalahan False Positive Service Gap akibat bias cakupan data OSM.")

    # --- ATURAN R2: Konsentrasi Komersial Tinggi (Hotspot) ---
    elif float(poi_density_per_km2) > 0.0 and (
        (gmm_cluster is not None and not pd.isna(gmm_cluster) and int(gmm_cluster) == 3)
        or float(poi_density_per_km2) >= THRESHOLDS["poi_high_density_per_km2"]
    ):
        decision = "High Commercial Concentration"
        rule_id = "R2"
        priority_tier = "Hotspot Inti"
        poi_txt = f"{int(poi_total_count)} POI, " if poi_total_count is not None and not pd.isna(poi_total_count) else ""
        reason = (
            f"Kepadatan fasilitas komersial terpetakan tinggi ({poi_txt}{float(poi_density_per_km2):.2f} POI/km² ≥ "
            f"{THRESHOLDS['poi_high_density_per_km2']:.1f} atau termasuk Klaster GMM K3), didukung kepadatan penduduk "
            f"{float(pop_density_per_km2):,.1f} jiwa/km² dan rasio terbangun {float(built_up_ratio):.3f}."
        )
        cautions.append("Kepadatan POI tidak sama dengan volume pengunjung aktual dan tidak menjamin seluruh usaha masih aktif.")

    # --- ATURAN R3: Aktivitas Komersial Sedang ---
    elif float(poi_density_per_km2) > 0.0:
        decision = "Moderate Commercial Activity"
        rule_id = "R3"
        priority_tier = "Koridor Sekunder"
        poi_txt = f"{int(poi_total_count)} POI, " if poi_total_count is not None and not pd.isna(poi_total_count) else ""
        reason = (
            f"Terdapat aktivitas komersial terpetakan skala sedang ({poi_txt}{float(poi_density_per_km2):.2f} POI/km², "
            f"di bawah ambang hotspot {THRESHOLDS['poi_high_density_per_km2']:.1f} POI/km², selaras Klaster GMM K2) "
            f"dengan kepadatan penduduk {float(pop_density_per_km2):,.1f} jiwa/km²."
        )
        cautions.append("Usaha mikro/informal tambahan mungkin ada di luar POI yang terpetakan di OSM.")

    # --- ATURAN R4: Indikasi Potensi Kesenjangan Layanan Komersial ---
    elif (
        float(poi_density_per_km2) == 0.0
        and float(pop_density_per_km2) >= THRESHOLDS["pop_high_q3_jiwa_per_km2"]
        and float(built_up_ratio) >= THRESHOLDS["built_up_osm_min_verified"]
    ):
        decision = "Potential Commercial Service Gap"
        rule_id = "R4"
        if (
            float(pop_density_per_km2) >= THRESHOLDS["pop_very_high_p85_jiwa_per_km2"]
            and float(built_up_ratio) >= THRESHOLDS["built_up_high_verified"]
        ):
            priority_tier = "Prioritas Verifikasi Tinggi"
        else:
            priority_tier = "Prioritas Verifikasi Menengah"
        reason = (
            f"Kepadatan estimasi penduduk tinggi ({float(pop_density_per_km2):,.1f} jiwa/km² ≥ Q3 "
            f"{THRESHOLDS['pop_high_q3_jiwa_per_km2']:,.2f}) dan kawasan terbangun terpetakan baik di OSM "
            f"(built_up_ratio = {float(built_up_ratio):.3f} ≥ 0,03, selaras Klaster GMM K1), namun belum terdapat "
            f"fasilitas komersial formal terpetakan (0 POI). Status: {priority_tier}."
        )
        cautions.append(
            "Indikator berbasis data, BUKAN rekomendasi bisnis otomatis: wajib verifikasi lapangan terhadap usaha "
            "informal/warung tak terpetakan, daya beli, akses jalan, dan kesesuaian zonasi RTRW/RDTR."
        )

    # --- ATURAN R5: Aktivitas Komersial Rendah ---
    else:
        decision = "Low Commercial Activity"
        rule_id = "R5"
        if gmm_cluster is not None and not pd.isna(gmm_cluster) and int(gmm_cluster) == 1:
            priority_tier = "Permukiman Menengah (Observasi)"
            reason = (
                f"Belum terdapat POI terpetakan (0 POI) dengan kepadatan penduduk menengah "
                f"({float(pop_density_per_km2):,.1f} jiwa/km² < Q3 {THRESHOLDS['pop_high_q3_jiwa_per_km2']:,.2f}) "
                f"meskipun tergolong terbangun (Klaster GMM K1, built_up_ratio = {float(built_up_ratio):.3f})."
            )
        else:
            priority_tier = "Pinggiran / Kepadatan Rendah"
            reason = (
                f"Kepadatan penduduk ({float(pop_density_per_km2):,.1f} jiwa/km² < Q3) dan fasilitas komersial "
                f"terpetakan rendah (0 POI, built_up_ratio = {float(built_up_ratio):.3f}, selaras Klaster GMM K0)."
            )
        cautions.append("Wilayah berkepadatan penduduk rendah umumnya secara alami memiliki konsentrasi komersial rendah.")

    recs = build_role_recommendations(decision, priority_tier)
    return {
        "decision_class": decision,
        "decision_label_id": DECISION_LABELS_ID[decision],
        "rule_id": rule_id,
        "priority_tier": priority_tier,
        "uncertainty_status": uncertainty_status,
        "rule_explanation": reason,
        "rec_pemerintah": recs["pemerintah"],
        "rec_umkm": recs["umkm"],
        "rec_masyarakat": recs["masyarakat"],
        "caution_notes": " | ".join(cautions),
    }


def evaluate_custom_scenario(
    *,
    poi_density_per_km2: float,
    pop_density_per_km2: float,
    built_up_ratio: float,
    road_density_km_per_km2: float,
    area_fraction: float = 1.0,
    kecamatan: str = "Simulasi",
    artifacts_path: Path | str = MODELS_DIR / "clustering_artifacts.joblib",
) -> dict[str, Any]:
    """
    Menjalankan inferensi penuh (Transformasi -> Prediksi GMM & K-Means -> Rule-Based Reasoning)
    untuk satu input skenario baru atau simulasi pengguna.
    """
    art = joblib.load(artifacts_path)
    is_sliver = float(area_fraction) < THRESHOLDS["edge_sliver_min_area_fraction"]

    gmm_c: int | None = None
    gmm_lbl: str = "Sliver Tepi (Dikecualikan dari Klasterisasi)"
    gmm_max_p: float | None = None
    gmm_probs_dict: dict[str, float] = {}
    km4_c: int | None = None
    km4_lbl: str = "Sliver Tepi (Dikecualikan dari Klasterisasi)"

    numeric_ok = all(
        v is not None and not pd.isna(v) and float(v) >= 0
        for v in [poi_density_per_km2, pop_density_per_km2, built_up_ratio, road_density_km_per_km2, area_fraction]
    )

    if numeric_ok and not is_sliver:
        row_df = pd.DataFrame(
            [
                {
                    "poi_density_per_km2": float(poi_density_per_km2),
                    "pop_density_per_km2": float(pop_density_per_km2),
                    "built_up_ratio": float(built_up_ratio),
                    "road_density_km_per_km2": float(road_density_km_per_km2),
                }
            ]
        )
        X_t = apply_saved_transform(row_df, art["preprocessing_scheme"], art["scaler"])

        raw_g = int(art["gmm_k4_model"].predict(X_t)[0])
        probs_raw = art["gmm_k4_model"].predict_proba(X_t)[0]
        order_g = art["gmm_k4_order_map"]
        inv_g = {new_c: old_c for old_c, new_c in order_g.items()}
        gmm_c = int(order_g[raw_g])
        gmm_lbl = art["gmm_k4_labels_id"][gmm_c]
        probs_ord = [float(probs_raw[inv_g[c]]) for c in range(4)]
        gmm_max_p = round(max(probs_ord), 4)
        gmm_probs_dict = {f"P(K{c})": round(probs_ord[c], 4) for c in range(4)}

        raw_km = int(art["kmeans_k4_model"].predict(X_t)[0])
        km4_c = int(art["kmeans_k4_order_map"][raw_km])
        km4_lbl = art["kmeans_k4_labels_id"][km4_c]

    dec = evaluate_decision_row(
        poi_density_per_km2=poi_density_per_km2,
        pop_density_per_km2=pop_density_per_km2,
        built_up_ratio=built_up_ratio,
        road_density_km_per_km2=road_density_km_per_km2,
        area_fraction=area_fraction,
        is_edge_sliver=is_sliver,
        gmm_cluster=gmm_c,
        gmm_max_proba=gmm_max_p,
        kecamatan=kecamatan,
    )
    return {
        "input_features": {
            "poi_density_per_km2": poi_density_per_km2,
            "pop_density_per_km2": pop_density_per_km2,
            "built_up_ratio": built_up_ratio,
            "road_density_km_per_km2": road_density_km_per_km2,
            "area_fraction": area_fraction,
            "kecamatan": kecamatan,
        },
        "ai_clustering": {
            "gmm_k4_cluster": gmm_c,
            "gmm_k4_label": gmm_lbl,
            "gmm_k4_max_proba": gmm_max_p,
            "gmm_k4_probabilities": gmm_probs_dict,
            "kmeans_k4_cluster": km4_c,
            "kmeans_k4_label": km4_lbl,
        },
        "decision": dec,
    }


def run_decision_pipeline() -> dict[str, Any]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white"})

    grid_gdf = gpd.read_file(PROCESSED_DIR / "salatiga_grid_500m_clustered.gpkg", layer="grid_500m_clustered_utm49s")
    salatiga_gdf = gpd.read_file(PROCESSED_DIR / "salatiga_boundaries_clean.gpkg", layer="kota_salatiga_osm")
    kec_gdf = gpd.read_file(PROCESSED_DIR / "salatiga_boundaries_clean.gpkg", layer="kecamatan_gadm41")

    dec_rows = []
    for _, row in grid_gdf.iterrows():
        dec = evaluate_decision_row(
            poi_density_per_km2=row["poi_density_per_km2"],
            pop_density_per_km2=row["pop_density_per_km2"],
            built_up_ratio=row["built_up_ratio"],
            road_density_km_per_km2=row["road_density_km_per_km2"],
            area_fraction=row["area_fraction"],
            is_edge_sliver=bool(row["is_edge_sliver"]),
            gmm_cluster=None if pd.isna(row["gmm_k4_cluster"]) else int(row["gmm_k4_cluster"]),
            gmm_max_proba=None if pd.isna(row["gmm_k4_max_proba"]) else float(row["gmm_k4_max_proba"]),
            kecamatan=row["kecamatan"],
            poi_total_count=int(row["poi_total_count"]),
        )
        dec_rows.append(dec)

    dec_df = pd.DataFrame(dec_rows)
    out_gdf = pd.concat([grid_gdf.reset_index(drop=True), dec_df], axis=1)

    # Simpan dataset keputusan final
    out_gdf.to_file(PROCESSED_DIR / "salatiga_grid_500m_decisions.gpkg", layer="grid_500m_decisions_utm49s", driver="GPKG")
    out_gdf.to_crs("EPSG:4326").to_file(PROCESSED_DIR / "salatiga_grid_500m_decisions.geojson", driver="GeoJSON")
    out_gdf.drop(columns=["geometry"]).to_csv(PROCESSED_DIR / "salatiga_grid_500m_decisions.csv", index=False, encoding="utf-8")

    # Ringkasan distribusi keputusan
    class_order = [
        "High Commercial Concentration",
        "Moderate Commercial Activity",
        "Potential Commercial Service Gap",
        "Low Commercial Activity",
        "Insufficient Data",
    ]
    dist_rows = []
    for cls in class_order:
        sub = out_gdf[out_gdf["decision_class"] == cls]
        dist_rows.append(
            {
                "decision_class": cls,
                "label_id": DECISION_LABELS_ID[cls],
                "jumlah_sel": int(len(sub)),
                "pangsa_sel_pct": round(len(sub) / len(out_gdf) * 100, 2),
                "total_poi": int(sub["poi_total_count"].sum()),
                "total_pop_2025": round(float(sub["pop_est_2025"].sum()), 1),
                "mean_pop_density": round(float(sub["pop_density_per_km2"].mean()), 1) if len(sub) else 0.0,
                "mean_poi_density": round(float(sub["poi_density_per_km2"].mean()), 2) if len(sub) else 0.0,
                "mean_built_up_ratio": round(float(sub["built_up_ratio"].mean()), 4) if len(sub) else 0.0,
                "rule_ids": ", ".join(sorted(sub["rule_id"].unique().tolist())),
                "per_kecamatan": sub["kecamatan"].value_counts().to_dict(),
            }
        )
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(PROCESSED_DIR / "decision_distribution_summary.csv", index=False, encoding="utf-8")

    # Tabulasi silang Keputusan vs Kecamatan
    ct_kec = pd.crosstab(out_gdf["kecamatan"], out_gdf["decision_class"]).reindex(
        index=["Sidorejo", "Sidomukti", "Tingkir", "Argomulyo"],
        columns=class_order,
        fill_value=0,
    )
    ct_kec.to_csv(PROCESSED_DIR / "decision_by_kecamatan.csv", encoding="utf-8")

    # Ambil contoh konkret grid aktual untuk setiap kelas (5 contoh representatif)
    examples = {}
    for cls in class_order:
        sub = out_gdf[out_gdf["decision_class"] == cls].copy()
        if cls == "High Commercial Concentration":
            pick = sub.sort_values("poi_total_count", ascending=False).iloc[0]
        elif cls == "Moderate Commercial Activity":
            pick = sub.sort_values(["poi_total_count", "pop_density_per_km2"], ascending=[False, False]).iloc[0]
        elif cls == "Potential Commercial Service Gap":
            pick = sub.sort_values("pop_density_per_km2", ascending=False).iloc[0]
        elif cls == "Low Commercial Activity":
            pick = sub[sub["pop_density_per_km2"] > 500].sort_values("pop_density_per_km2", ascending=True).iloc[len(sub[sub["pop_density_per_km2"] > 500]) // 3]
        else:
            # Pilih contoh R1b (under-mapping OSM) karena paling ilustratif secara analitis
            sub_r1b = sub[sub["rule_id"] == "R1b"].sort_values("pop_density_per_km2", ascending=False)
            pick = sub_r1b.iloc[0] if not sub_r1b.empty else sub.iloc[0]
        examples[cls] = {
            "grid_id": pick["grid_id"],
            "kecamatan": pick["kecamatan"],
            "area_km2": round(float(pick["area_km2"]), 4),
            "poi_total_count": int(pick["poi_total_count"]),
            "poi_density_per_km2": round(float(pick["poi_density_per_km2"]), 2),
            "pop_est_2025": round(float(pick["pop_est_2025"]), 1),
            "pop_density_per_km2": round(float(pick["pop_density_per_km2"]), 1),
            "building_count": int(pick["building_count"]),
            "built_up_ratio": round(float(pick["built_up_ratio"]), 4),
            "road_density_km_per_km2": round(float(pick["road_density_km_per_km2"]), 2),
            "gmm_k4_label": pick["gmm_k4_label"],
            "gmm_k4_max_proba": None if pd.isna(pick["gmm_k4_max_proba"]) else round(float(pick["gmm_k4_max_proba"]), 4),
            "rule_id": pick["rule_id"],
            "priority_tier": pick["priority_tier"],
            "decision_label_id": pick["decision_label_id"],
            "rule_explanation": pick["rule_explanation"],
        }

    # Visualisasi Peta 5 Kelas Keputusan & Komposisi per Kecamatan
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Peta Spasial 5 Kelas Keputusan
    ax = axes[0]
    for cls in class_order:
        sub = out_gdf[out_gdf["decision_class"] == cls]
        if not sub.empty:
            sub.plot(ax=ax, facecolor=DECISION_COLORS[cls], edgecolor="#ffffff", linewidth=0.25)
    kec_gdf.boundary.plot(ax=ax, edgecolor="#1a202c", linewidth=1.05, linestyle="--")
    salatiga_gdf.boundary.plot(ax=ax, edgecolor="#000000", linewidth=1.6)
    for _, krow in kec_gdf.iterrows():
        c = krow.geometry.representative_point()
        ax.text(
            c.x,
            c.y,
            krow["kecamatan"],
            fontsize=8.2,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.75),
        )
    handles = [
        Patch(
            facecolor=DECISION_COLORS[cls],
            edgecolor="#4a5568",
            label=f"{DECISION_LABELS_ID[cls]} (n={int((out_gdf['decision_class']==cls).sum())})",
        )
        for cls in class_order
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95)
    ax.set_title("A. Peta 5 Kelas Keputusan Cerdas Kota Salatiga (268 Sel Grid)", fontsize=11, fontweight="bold")
    ax.set_axis_off()

    # Panel B: Distribusi Kelas Keputusan per Kecamatan (Stacked Horizontal Bar)
    ax2 = axes[1]
    ct_plot = ct_kec.rename(columns=DECISION_LABELS_ID)
    ct_plot.plot(
        kind="barh",
        stacked=True,
        ax=ax2,
        color=[DECISION_COLORS[c] for c in class_order],
        edgecolor="white",
        width=0.58,
    )
    ax2.set_title("B. Komposisi Kelas Keputusan pada 4 Kecamatan Salatiga", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Jumlah Sel Grid (500 m × 500 m)")
    ax2.set_ylabel("Kecamatan")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(
        title="Kelas Keputusan",
        fontsize=8.0,
        title_fontsize=8.5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        frameon=True,
    )
    for idx_y, kec_name in enumerate(ct_plot.index):
        gap_cnt = int(ct_kec.loc[kec_name, "Potential Commercial Service Gap"])
        tot_cnt = int(ct_kec.loc[kec_name].sum())
        ax2.text(
            tot_cnt + 1.2,
            idx_y,
            f"Total: {tot_cnt} | Gap: {gap_cnt}",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#2d3748",
        )
    ax2.set_xlim(0, ct_kec.sum(axis=1).max() + 28)

    fig.suptitle(
        "Luaran Sistem Pendukung Keputusan Cerdas (Hybrid GMM tied K=4 + Rule-Based Reasoning)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(FIGURES_DIR / "decision_01_peta_keputusan_salatiga.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "stage": "Stage 6 - Intelligent Decision Support Design",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "thresholds": THRESHOLDS,
        "total_cells": int(len(out_gdf)),
        "rule_counts": out_gdf["rule_id"].value_counts().to_dict(),
        "priority_tier_counts": out_gdf["priority_tier"].value_counts().to_dict(),
        "decision_distribution": dist_rows,
        "decision_by_kecamatan": ct_kec.to_dict(),
        "representative_examples": examples,
        "top_10_service_gap_grids": (
            out_gdf[out_gdf["decision_class"] == "Potential Commercial Service Gap"]
            .sort_values("pop_density_per_km2", ascending=False)
            .head(10)[
                [
                    "grid_id",
                    "kecamatan",
                    "pop_est_2025",
                    "pop_density_per_km2",
                    "building_count",
                    "built_up_ratio",
                    "road_density_km_per_km2",
                    "gmm_k4_max_proba",
                    "priority_tier",
                ]
            ]
            .to_dict(orient="records")
        ),
        "generated_figure": "reports/figures/decision_01_peta_keputusan_salatiga.png",
    }
    (PROCESSED_DIR / "decision_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Pipeline keputusan Tahap 6 selesai penuh!")
    return summary


if __name__ == "__main__":
    s = run_decision_pipeline()
    print(pd.DataFrame(s["decision_distribution"])[["decision_class", "jumlah_sel", "pangsa_sel_pct", "total_poi", "total_pop_2025", "rule_ids"]].to_string(index=False))
