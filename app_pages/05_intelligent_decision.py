"""
Tahap 7 — Modul 5: Halaman 5 — Keputusan Cerdas (Intelligent Decision)
Menyajikan luaran sistem pendukung keputusan hibrida (GMM tied K=4 + Rule-Based
Reasoning R1a–R5) beserta transparansi ambang batas, jejak aturan (rule trace),
rekomendasi spesifik peran (Pemkot, UMKM, Masyarakat), daftar prioritas survei
lapangan, dan analisis potensi kesalahan keputusan (human-in-the-loop).
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app_utils.data_loader import (
    DECISION_LABELS_ID,
    DECISION_ORDER,
    DIAGRAMS_DIR,
    FIGURES_DIR,
    KECAMATAN_ORDER,
    fmt_dec_id,
    fmt_int_id,
    load_grid_decisions_df,
    load_json_summary,
)

st.caption(
    "Penerjemahan hasil klasterisasi GMM (tied, K=4) melalui mesin penalaran berbasis aturan (R1a–R5) "
    "menjadi 5 kelas keputusan transparan yang dapat dilacak dan tetap berada di bawah kendali manusia (human-in-the-loop)."
)

# Muat data keputusan terverifikasi (Tahap 6)
df_all = load_grid_decisions_df()
dec_summary = load_json_summary("decision_summary.json")
thresholds = dec_summary["thresholds"]

# Baris KPI 5 Kelas Keputusan MECE (seluruh 268 sel)
k1, k2, k3, k4, k5 = st.columns(5, gap="small")
with k1:
    s_hi = df_all[df_all["decision_class"] == "High Commercial Concentration"]
    st.metric("Konsentrasi tinggi (R2)", f"{len(s_hi)} sel", f"{int(s_hi['poi_total_count'].sum())} POI (72,2%)", delta_color="off", border=True, height="stretch")
with k2:
    s_mo = df_all[df_all["decision_class"] == "Moderate Commercial Activity"]
    st.metric("Aktivitas sedang (R3)", f"{len(s_mo)} sel", f"{int(s_mo['poi_total_count'].sum())} POI (27,8%)", delta_color="off", border=True, height="stretch")
with k3:
    s_gp = df_all[df_all["decision_class"] == "Potential Commercial Service Gap"]
    n_hi_p = int((s_gp["priority_tier"] == "Prioritas Verifikasi Tinggi").sum())
    st.metric("Potensi kesenjangan (R4)", f"{len(s_gp)} sel", f"{n_hi_p} tinggi · {len(s_gp) - n_hi_p} menengah", delta_color="off", border=True, height="stretch")
with k4:
    s_lo = df_all[df_all["decision_class"] == "Low Commercial Activity"]
    st.metric("Aktivitas rendah (R5)", f"{len(s_lo)} sel", f"{fmt_int_id(s_lo['pop_est_2025'].sum())} jiwa", delta_color="off", border=True, height="stretch")
with k5:
    s_in = df_all[df_all["decision_class"] == "Insufficient Data"]
    n_r1a = int((s_in["rule_id"] == "R1a").sum())
    n_r1b = int((s_in["rule_id"] == "R1b").sum())
    st.metric("Data tak memadai (R1)", f"{len(s_in)} sel", f"{n_r1a} tepi · {n_r1b} under-map", delta_color="off", border=True, height="stretch")

# BAGIAN 1: Filter Perspektif Peran, Kelas Keputusan, dan Kecamatan
with st.container(border=True):
    role_view = st.segmented_control(
        "Perspektif peran pengguna (menyesuaikan rekomendasi yang disorot)",
        options=["Pemerintah Kota Salatiga", "Pelaku Usaha & UMKM", "Masyarakat & Peneliti"],
        default="Pemerintah Kota Salatiga",
        key="dec_role_view",
    )
    if role_view is None:
        role_view = "Pemerintah Kota Salatiga"

    c_f1, c_f2 = st.columns([1.8, 1.2])
    label_list = [DECISION_LABELS_ID[c] for c in DECISION_ORDER]
    with c_f1:
        selected_labels = st.pills(
            "Filter kelas keputusan",
            options=label_list,
            default=label_list,
            selection_mode="multi",
            key="dec_class_filter",
        )
    with c_f2:
        selected_kec = st.pills(
            "Filter kecamatan",
            options=KECAMATAN_ORDER,
            default=KECAMATAN_ORDER,
            selection_mode="multi",
            key="dec_kec_filter",
        )

if not selected_labels or not selected_kec:
    st.warning(
        "Pilih minimal satu kelas keputusan dan satu kecamatan untuk menampilkan hasil keputusan cerdas.",
        icon=":material/warning:",
        title="Filter Kosong",
    )
    st.stop()

filtered_df = df_all[
    df_all["decision_label_id"].isin(selected_labels) & df_all["kecamatan"].isin(selected_kec)
].copy()

if filtered_df.empty:
    st.info("Tidak ada sel grid yang cocok dengan kombinasi filter kelas keputusan dan kecamatan tersebut.")
    st.stop()

# BAGIAN 2: Penjelajah Jejak Aturan (Rule Trace) & Rekomendasi Peran Spesifik
with st.container(border=True):
    st.subheader("Penelusuran jejak aturan (rule trace) dan rekomendasi per sel grid")
    sorted_ids = (
        filtered_df.sort_values(["pop_density_per_km2", "poi_density_per_km2"], ascending=[False, False])["grid_id"]
        .tolist()
    )
    default_idx = sorted_ids.index("SLTG_R13_C08") if "SLTG_R13_C08" in sorted_ids else 0
    selected_gid = st.selectbox(
        "Pilih sel grid untuk menelusuri dasar keputusan AI & aturan",
        options=sorted_ids,
        index=default_idx,
        key="dec_selected_grid",
    )
    row = filtered_df[filtered_df["grid_id"] == selected_gid].iloc[0]

    r1, r2, r3, r4 = st.columns(4, gap="small")
    with r1:
        st.metric("Keputusan & kode aturan", str(row["rule_id"]), str(row["priority_tier"]), delta_color="off", border=True, height="stretch")
    with r2:
        st.metric("POI komersial OSM", f"{int(row['poi_total_count'])} unit", f"{fmt_dec_id(row['poi_density_per_km2'], 2)} /km²", delta_color="off", border=True, height="stretch")
    with r3:
        st.metric("Estimasi populasi 2025", f"{fmt_int_id(row['pop_est_2025'])} jiwa", f"{fmt_int_id(row['pop_density_per_km2'])} /km²", delta_color="off", border=True, height="stretch")
    with r4:
        p_txt = "Dikecualikan (Sliver)" if pd.isna(row["gmm_k4_max_proba"]) else f"P_max = {fmt_dec_id(row['gmm_k4_max_proba'], 3)}"
        st.metric("Rasio terbangun & GMM", fmt_dec_id(row["built_up_ratio"], 4), p_txt, delta_color="off", border=True, height="stretch")

    st.markdown(
        f"**Kelas Keputusan:** `{row['decision_label_id']}` (`{row['decision_class']}`) · **Kecamatan:** `{row['kecamatan']}`\n\n"
        f"**Klaster AI (`GMM tied, K=4`):** `{row['gmm_k4_label']}` · **Status Ketidakpastian:** *{row['uncertainty_status']}*\n\n"
        f"**Penjelasan Jejak Aturan (`{row['rule_id']}`):** {row['rule_explanation']}"
    )

    role_col_map = {
        "Pemerintah Kota Salatiga": ("rec_pemerintah", "Rekomendasi untuk Pemerintah Kota Salatiga (Bappeda / Disdag / UKM)"),
        "Pelaku Usaha & UMKM": ("rec_umkm", "Rekomendasi untuk Pelaku Usaha & UMKM Lokal"),
        "Masyarakat & Peneliti": ("rec_masyarakat", "Informasi untuk Masyarakat Umum & Peneliti"),
    }
    rec_col, rec_title = role_col_map[role_view]
    st.info(str(row[rec_col]), icon=":material/recommend:", title=rec_title)
    st.warning(str(row["caution_notes"]), icon=":material/gpp_maybe:", title="Peringatan Keterbatasan & Prinsip Human-in-the-Loop")

# BAGIAN 3: Tab Daftar Keputusan, Daftar Prioritas Verifikasi, & Transparansi Aturan/Flowchart
tab_tbl, tab_prio, tab_rules = st.tabs(
    [
        f"Daftar sel terfilter ({len(filtered_df)} sel)",
        "Prioritas verifikasi lapangan (28 Gap & 6 Audit OSM)",
        "Transparansi aturan (R1a–R5), flowchart, & risiko error",
    ]
)

with tab_tbl:
    with st.container(border=True):
        cols_show = [
            "grid_id",
            "kecamatan",
            "decision_label_id",
            "rule_id",
            "priority_tier",
            "poi_total_count",
            "poi_density_per_km2",
            "pop_est_2025",
            "pop_density_per_km2",
            "built_up_ratio",
            "gmm_k4_label",
            "gmm_k4_max_proba",
        ]
        st.dataframe(
            filtered_df.sort_values(["rule_id", "pop_density_per_km2"], ascending=[True, False])[cols_show].rename(
                columns={
                    "grid_id": "ID Grid",
                    "kecamatan": "Kecamatan",
                    "decision_label_id": "Kelas Keputusan",
                    "rule_id": "Aturan",
                    "priority_tier": "Sub-Tingkat",
                    "poi_total_count": "POI",
                    "poi_density_per_km2": "POI/km²",
                    "pop_est_2025": "Pop. 2025",
                    "pop_density_per_km2": "Pop./km²",
                    "built_up_ratio": "Built-up",
                    "gmm_k4_label": "Klaster GMM",
                    "gmm_k4_max_proba": "P_max",
                }
            ),
            hide_index=True,
            width="stretch",
            alt="Daftar sel grid Kota Salatiga beserta kelas keputusan cerdas, kode aturan, dan profil fitur",
        )
        st.download_button(
            label="Unduh hasil keputusan terfilter (CSV)",
            data=filtered_df.to_csv(index=False).encode("utf-8"),
            file_name="salatiga_keputusan_cerdas_terfilter.csv",
            mime="text/csv",
            icon=":material/download:",
            key="dec_download_csv",
        )

with tab_prio:
    with st.container(border=True):
        st.markdown("### 1. Daftar 28 sel indikasi *Potential Commercial Service Gap* (Aturan R4)")
        st.caption(
            "Diurutkan berdasarkan kepadatan estimasi penduduk tertinggi. Seluruh sel ini memiliki 0 POI OSM, "
            "populasi ≥ Q3 (5.252,39 jiwa/km²), dan tapak bangunan OSM terverifikasi ≥ 3% (Klaster GMM K1). "
            "Wajib diverifikasi di lapangan terhadap usaha informal & kesesuaian zonasi RDTR."
        )
        gap_tbl = (
            df_all[df_all["decision_class"] == "Potential Commercial Service Gap"]
            .sort_values("pop_density_per_km2", ascending=False)[
                [
                    "grid_id",
                    "kecamatan",
                    "priority_tier",
                    "pop_est_2025",
                    "pop_density_per_km2",
                    "building_count",
                    "built_up_ratio",
                    "road_density_km_per_km2",
                    "gmm_k4_max_proba",
                ]
            ]
            .rename(
                columns={
                    "grid_id": "ID Grid",
                    "kecamatan": "Kecamatan",
                    "priority_tier": "Prioritas Survei",
                    "pop_est_2025": "Est. Pop. 2025",
                    "pop_density_per_km2": "Pop./km²",
                    "building_count": "Bangunan OSM",
                    "built_up_ratio": "Built-up",
                    "road_density_km_per_km2": "Jalan (km/km²)",
                    "gmm_k4_max_proba": "P_max GMM",
                }
            )
        )
        st.dataframe(
            gap_tbl,
            hide_index=True,
            width="stretch",
            alt="Daftar 28 sel grid indikasi potensi kesenjangan layanan komersial di Kota Salatiga",
        )

        st.divider()
        st.markdown("### 2. Daftar 6 sel audit *under-mapping* OSM (Aturan R1b — Data Tidak Memadai)")
        st.caption(
            "Sel berpenduduk padat (≥ Q3) dengan 0 POI namun tapak bangunan OSM < 3%. Ditahan dari kelas "
            "Service Gap untuk mencegah kesalahan False Positive akibat ketimpangan kontribusi peta OSM."
        )
        r1b_tbl = (
            df_all[df_all["rule_id"] == "R1b"]
            .sort_values("pop_density_per_km2", ascending=False)[
                ["grid_id", "kecamatan", "pop_est_2025", "pop_density_per_km2", "building_count", "built_up_ratio", "road_density_km_per_km2"]
            ]
            .rename(
                columns={
                    "grid_id": "ID Grid",
                    "kecamatan": "Kecamatan",
                    "pop_est_2025": "Est. Pop. 2025",
                    "pop_density_per_km2": "Pop./km²",
                    "building_count": "Bangunan OSM",
                    "built_up_ratio": "Built-up (<0,03)",
                    "road_density_km_per_km2": "Jalan (km/km²)",
                }
            )
        )
        st.dataframe(
            r1b_tbl,
            hide_index=True,
            width="stretch",
            alt="Daftar 6 sel grid yang ditahan sebagai Data Tidak Memadai karena indikasi under-mapping OSM",
        )

with tab_rules:
    with st.container(border=True):
        st.markdown("### Parameter ambang batas resmi (terjustifikasi empiris Tahap 3–5)")
        thr_rows = [
            {"Parameter": "Fraksi luas minimal non-sliver (`R1a`)", "Nilai": f"{thresholds['edge_sliver_min_area_fraction']*100:.0f}% (0,025 km²)", "Dasar Penetapan": "Menghindari denominator explosion pada sel tepi batas kota"},
            {"Parameter": "Ambang kepadatan penduduk tinggi (`R4`/`R1b`)", "Nilai": f"{fmt_dec_id(thresholds['pop_high_q3_jiwa_per_km2'], 2)} jiwa/km²", "Dasar Penetapan": "Kuartil 3 (Q3) distribusi 240 sel valid WorldPop 2025"},
            {"Parameter": "Ambang prioritas verifikasi tinggi (`R4`)", "Nilai": f"{fmt_dec_id(thresholds['pop_very_high_p85_jiwa_per_km2'], 2)} jiwa/km² & built-up ≥ 0,10", "Dasar Penetapan": "Persentil 85 populasi + kawasan terbangun sangat padat"},
            {"Parameter": "Ambang verifikasi pemetaan bangunan OSM (`R1b`/`R4`)", "Nilai": f"built_up_ratio ≥ {fmt_dec_id(thresholds['built_up_osm_min_verified'], 2)} (3%)", "Dasar Penetapan": "Memisahkan kawasan padat terpetakan baik (GMM K1) vs under-mapped (GMM K0)"},
            {"Parameter": "Ambang konsentrasi komersial tinggi (`R2`)", "Nilai": f"≥ {fmt_dec_id(thresholds['poi_high_density_per_km2'], 1)} POI/km² atau GMM K3", "Dasar Penetapan": "Selaras Klaster GMM K3 (≥ 3 POI/sel, 72,2% total POI kota)"},
            {"Parameter": "Ambang zona transisi probabilistik", "Nilai": f"P_max < {fmt_dec_id(thresholds['gmm_uncertainty_prob_threshold'], 2)}", "Dasar Penetapan": "Menandai 15 sel di perbatasan antar-klaster GMM"},
        ]
        st.dataframe(pd.DataFrame(thr_rows), hide_index=True, width="stretch", alt="Tabel parameter ambang batas mesin aturan keputusan cerdas")

        c_d1, c_d2 = st.columns(2, gap="medium")
        with c_d1:
            fc_path = DIAGRAMS_DIR / "flowchart_keputusan_ai.png"
            if fc_path.exists():
                st.image(str(fc_path), width="stretch", alt="Flowchart proses penalaran keputusan hibrida GMM dan aturan R1a hingga R5", caption="Flowchart proses penalaran keputusan R1a–R5.")
        with c_d2:
            dm_path = FIGURES_DIR / "decision_01_peta_keputusan_salatiga.png"
            if dm_path.exists():
                st.image(str(dm_path), width="stretch", alt="Peta 5 kelas keputusan cerdas Kota Salatiga dan komposisi per empat kecamatan", caption="Sebaran spasial 5 kelas keputusan dan komposisi per kecamatan.")

        st.markdown(
            "### Ringkasan 4 potensi kesalahan keputusan\n"
            "1. ***False Positive Service Gap*:** Warung/UMKM informal riil belum terpetakan di OSM pada sel `R4` (mitigasi: wajib survei lapangan).\n"
            "2. ***False Negative Service Gap*:** Usaha tutup permanen masih tercatat di OSM atau populasi Kec. Tingkir ter-underestimasi ~20% di WorldPop `R2025A`.\n"
            "3. **Efek Batas Grid (*Border / MAUP Error*):** Sel `R4` (mis. `SLTG_R13_C08` di Sidomukti) berbatasan langsung dengan sel *hotspot* tetangga (`SLTG_R14_C08`/`C09`) yang dapat dijangkau dengan berjalan kaki.\n"
            "4. **Populasi Mukim vs. Aktivitas Harian:** WorldPop mengukur penduduk mukim, bukan arus komuter/mahasiswa siang hari."
        )
