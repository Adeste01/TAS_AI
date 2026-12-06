"""
Tahap 7 — Modul 6: Halaman 6 — Pengujian Skenario (Scenario Testing)
Menyajikan pengujian langsung terhadap skenario riil wajib Kota Salatiga
(Commercial Hotspot, Potential Commercial Service Gap, Low Commercial Activity,
dan Insufficient Data / Under-mapping OSM) serta simulator skenario kustom
berlabel jelas "SIMULASI SINTETIS" menggunakan mesin inferensi hibrida
src.decision_engine.evaluate_custom_scenario().
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app_utils.data_loader import (
    fmt_dec_id,
    fmt_int_id,
    load_grid_decisions_df,
)
from src.decision_engine import evaluate_custom_scenario

st.caption(
    "Pengujian fungsional dan penalaran keputusan pada 5 skenario riil terkurasi di Kota Salatiga "
    "(mencakup 3 skenario wajib TAS + audit under-mapping OSM) serta simulator skenario kustom "
    "(simulasi sintetis what-if) menggunakan artefak model terlatih `GMM (tied, K=4)` dan aturan `R1a–R5`."
)

df_all = load_grid_decisions_df()

# Definisi 5 skenario riil terkurasi dari grid aktual Kota Salatiga
CURATED_SCENARIOS = [
    {
        "code": "S1",
        "title": "Skenario 1 (Wajib TAS) — Commercial Hotspot (SLTG_R16_C08 · Sidorejo)",
        "grid_id": "SLTG_R16_C08",
        "expected_class": "High Commercial Concentration",
        "expected_rule": "R2",
        "context_note": (
            "Merepresentasikan koridor komersial terpadat di Kecamatan Sidorejo (12 POI pada satu sel "
            "500 m × 500 m, setara 48,00 POI/km²) dengan kepadatan penduduk dan rasio bangunan tinggi."
        ),
        "critical_note": (
            "Tingginya POI tidak otomatis menunjukkan tingkat okupansi pengunjung harian maupun status "
            "operasional terkini seluruh gerai; tetap perlu pemantauan kemacetan, parkir, dan usaha tutup."
        ),
    },
    {
        "code": "S2A",
        "title": "Skenario 2A (Wajib TAS) — Potential Service Gap Prioritas #1 (SLTG_R13_C08 · Sidomukti)",
        "grid_id": "SLTG_R13_C08",
        "expected_class": "Potential Commercial Service Gap",
        "expected_rule": "R4",
        "context_note": (
            "Sel dengan kepadatan estimasi penduduk tertinggi di antara 28 sel R4 (11.366,7 jiwa/km²; "
            "522 bangunan OSM; built_up_ratio 0,2229) namun memiliki 0 POI komersial terpetakan di OSM."
        ),
        "critical_note": (
            "CATATAN KRITIS EFEK BATAS (MAUP): Sel SLTG_R13_C08 berbatasan langsung di sisi utara dengan "
            "sel hotspot SLTG_R14_C08/C09. Penduduk berpotensi tetap mengakses fasilitas tetangga dengan "
            "berjalan kaki; wajib verifikasi lapangan terhadap warung informal dan aksesibilitas nyata."
        ),
    },
    {
        "code": "S2B",
        "title": "Skenario 2B (Wajib TAS) — Potential Service Gap Interior (SLTG_R11_C09 · Argomulyo)",
        "grid_id": "SLTG_R11_C09",
        "expected_class": "Potential Commercial Service Gap",
        "expected_rule": "R4",
        "context_note": (
            "Sel permukiman padat di Kecamatan Argomulyo (9.526,3 jiwa/km²; 426 bangunan OSM; "
            "built_up_ratio 0,1848; 0 POI), berada di kecamatan dengan konsentrasi sel kesenjangan "
            "terbanyak di Salatiga (11 dari 28 sel R4)."
        ),
        "critical_note": (
            "Meskipun relatif lebih jauh dari pusat koridor Sidorejo, ketiadaan POI pada OSM bukan bukti "
            "mutlak kekosongan ekonomi mikro; wajib cek usaha informal, daya beli, dan zonasi RTRW/RDTR."
        ),
    },
    {
        "code": "S3",
        "title": "Skenario 3 (Wajib TAS) — Low Commercial Activity (SLTG_R11_C02 · Sidomukti)",
        "grid_id": "SLTG_R11_C02",
        "expected_class": "Low Commercial Activity",
        "expected_rule": "R5",
        "context_note": (
            "Sel pinggiran berkepadatan penduduk rendah (1.758,6 jiwa/km² < Q3 5.252,39), 0 POI, dan "
            "0 tapak bangunan OSM terpetakan (Klaster GMM K0)."
        ),
        "critical_note": (
            "Sistem secara tepat TIDAK menandai sel ini sebagai Service Gap karena rendahnya aktivitas "
            "komersial selaras dengan rendahnya kepadatan penduduk serta karakter lahan pinggiran/pertanian."
        ),
    },
    {
        "code": "S4",
        "title": "Skenario 4 (Pelengkap Audit) — Insufficient Data / Under-mapping OSM (SLTG_R15_C11 · Tingkir)",
        "grid_id": "SLTG_R15_C11",
        "expected_class": "Insufficient Data",
        "expected_rule": "R1b",
        "context_note": (
            "Sel berkepadatan penduduk tinggi di Kecamatan Tingkir (7.594,7 jiwa/km² ≥ Q3) dengan 0 POI, "
            "tetapi tapak bangunan OSM sangat minim (28 bangunan, built_up_ratio 0,0088 < ambang 0,03)."
        ),
        "critical_note": (
            "Aturan pengaman R1b menahan sel ini dari kelas Service Gap guna mencegah False Positive "
            "akibat bias ketimpangan pemetaan sukarelawan OSM. Diperlukan pemetaan ulang bangunan/POI "
            "(serta memperhatikan indikasi under-estimasi ~20% WorldPop di Kecamatan Tingkir)."
        ),
    },
]


def _render_proba_chart(probs_dict: dict[str, float], chart_alt: str) -> None:
    """Merender grafik batang horizontal probabilitas posterior GMM (K0–K3)."""
    if not probs_dict:
        st.info(
            "Klasterisasi AI (GMM & K-Means) tidak dijalankan karena sel termasuk fragmen tepi (`area_fraction < 0,10`) "
            "dan langsung disaring oleh Aturan `R1a`.",
            icon=":material/info:",
            title="Klasterisasi Dilewati (Aturan R1a)",
        )
        return

    cluster_names = {
        "P(K0)": "K0: Pinggiran Kepadatan Rendah",
        "P(K1)": "K1: Permukiman Padat Tanpa POI",
        "P(K2)": "K2: Aktivitas Komersial Sedang",
        "P(K3)": "K3: Konsentrasi Tinggi (Hotspot)",
    }
    prob_df = pd.DataFrame(
        [
            {"Klaster": cluster_names.get(k, k), "Kode": k, "Probabilitas": float(v)}
            for k, v in probs_dict.items()
        ]
    )
    chart = (
        alt.Chart(prob_df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Probabilitas:Q", scale=alt.Scale(domain=[0, 1]), title="Probabilitas Posterior GMM (0–1)"),
            y=alt.Y("Klaster:N", sort=list(cluster_names.values()), title=None),
            color=alt.Color(
                "Kode:N",
                scale=alt.Scale(
                    domain=["P(K0)", "P(K1)", "P(K2)", "P(K3)"],
                    range=["#94a3b8", "#dd6b20", "#3182ce", "#c53030"],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Klaster:N", title="Klaster GMM"),
                alt.Tooltip("Probabilitas:Q", title="Probabilitas", format=".4f"),
            ],
        )
        .properties(height=180)
    )
    st.altair_chart(chart, width="stretch", alt=chart_alt)


tab_real, tab_sim = st.tabs(
    [
        "1. Pengujian Skenario Riil Salatiga (Data Aktual)",
        "2. Simulator Skenario Kustom (Simulasi Sintetis / What-If)",
    ]
)

# ==============================================================================
# TAB 1: SKENARIO RIIL TERKURASI (DATA AKTUAL KOTA SALATIGA)
# ==============================================================================
with tab_real:
    with st.container(border=True):
        st.subheader("Uji langsung 5 skenario riil Kota Salatiga (Verifikasi End-to-End)")
        titles = [s["title"] for s in CURATED_SCENARIOS]
        chosen_title = st.selectbox(
            "Pilih skenario pengujian riil Kota Salatiga",
            options=titles,
            index=0,
            key="scen_real_select",
        )
        sc = next(s for s in CURATED_SCENARIOS if s["title"] == chosen_title)
        row = df_all[df_all["grid_id"] == sc["grid_id"]].iloc[0]

        # Jalankan inferensi langsung untuk verifikasi konsistensi real-time terhadap pipeline Tahap 6
        live_res = evaluate_custom_scenario(
            poi_density_per_km2=float(row["poi_density_per_km2"]),
            pop_density_per_km2=float(row["pop_density_per_km2"]),
            built_up_ratio=float(row["built_up_ratio"]),
            road_density_km_per_km2=float(row["road_density_km_per_km2"]),
            area_fraction=float(row["area_fraction"]),
            kecamatan=str(row["kecamatan"]),
        )
        live_dec = live_res["decision"]
        live_ai = live_res["ai_clustering"]
        consistent = (
            live_dec["decision_class"] == sc["expected_class"]
            and live_dec["rule_id"] == sc["expected_rule"]
            and live_dec["decision_class"] == str(row["decision_class"])
        )

        if consistent:
            st.success(
                f"Verifikasi konsisten: Inferensi langsung menghasilkan kelas `{live_dec['decision_label_id']}` "
                f"(`{live_dec['rule_id']}`), cocok 100% dengan target skenario dan luaran pipeline Tahap 6.",
                icon=":material/check_circle:",
                title=f"Hasil Uji {sc['code']} — Lulus Verifikasi",
            )
        else:
            st.error(
                f"Ketidaksesuaian terdeteksi: live=`{live_dec['decision_class']}` ({live_dec['rule_id']}), "
                f"ekspektasi=`{sc['expected_class']}` ({sc['expected_rule']}).",
                icon=":material/error:",
                title=f"Hasil Uji {sc['code']} — Perlu Pemeriksaan",
            )

        c1, c2, c3, c4 = st.columns(4, gap="small")
        with c1:
            st.metric("ID Grid & Kecamatan", str(row["grid_id"]), str(row["kecamatan"]), delta_color="off", border=True, height="stretch")
        with c2:
            st.metric("Keputusan & Aturan", str(live_dec["rule_id"]), str(live_dec["decision_label_id"]), delta_color="off", border=True, height="stretch")
        with c3:
            p_str = "—" if live_ai["gmm_k4_max_proba"] is None else f"P_max = {fmt_dec_id(live_ai['gmm_k4_max_proba'], 4)}"
            st.metric("Klaster GMM (Utama)", f"K{live_ai['gmm_k4_cluster']}", p_str, delta_color="off", border=True, height="stretch")
        with c4:
            st.metric("Baseline K-Means (K=4)", f"K{live_ai['kmeans_k4_cluster']}", str(live_dec["priority_tier"]), delta_color="off", border=True, height="stretch")

        col_l, col_r = st.columns([1.05, 1.15], gap="medium")
        with col_l:
            st.markdown("#### Profil fitur aktual sel grid")
            feat_tbl = pd.DataFrame(
                [
                    {"Fitur / Indikator": "Jumlah & Kepadatan POI OSM", "Nilai Aktual": f"{int(row['poi_total_count'])} POI ({fmt_dec_id(row['poi_density_per_km2'], 2)} POI/km²)"},
                    {"Fitur / Indikator": "Estimasi Populasi 2025 (WorldPop)", "Nilai Aktual": f"{fmt_int_id(row['pop_est_2025'])} jiwa ({fmt_dec_id(row['pop_density_per_km2'], 1)} jiwa/km²)"},
                    {"Fitur / Indikator": "Tapak Bangunan & Rasio Terbangun OSM", "Nilai Aktual": f"{int(row['building_count'])} bangunan (built_up = {fmt_dec_id(row['built_up_ratio'], 4)})"},
                    {"Fitur / Indikator": "Kepadatan Jaringan Jalan OSM", "Nilai Aktual": f"{fmt_dec_id(row['road_density_km_per_km2'], 2)} km/km²"},
                    {"Fitur / Indikator": "Luas Efektif & Fraksi Grid", "Nilai Aktual": f"{fmt_dec_id(row['area_km2'], 4)} km² (fraksi = {fmt_dec_id(row['area_fraction'], 4)})"},
                ]
            )
            st.dataframe(feat_tbl, hide_index=True, width="stretch", alt=f"Tabel profil fitur aktual untuk skenario {sc['code']} sel {sc['grid_id']}")
            st.caption(f"**Konteks Lokasi:** {sc['context_note']}")

        with col_r:
            st.markdown("#### Distribusi probabilitas posterior `GMM (tied, K=4)`")
            _render_proba_chart(
                live_ai["gmm_k4_probabilities"],
                chart_alt=f"Grafik batang probabilitas posterior klaster GMM K0 hingga K3 untuk skenario {sc['code']} sel {sc['grid_id']}",
            )
            st.markdown(f"**Jejak Penalaran Aturan (`{live_dec['rule_id']}`):** {row['rule_explanation']}")

        st.markdown("#### Rekomendasi spesifik pemangku kepentingan")
        r_pem, r_umkm, r_mas = st.columns(3, gap="small")
        with r_pem:
            st.info(str(row["rec_pemerintah"]), icon=":material/account_balance:", title="Pemerintah Kota Salatiga")
        with r_umkm:
            st.info(str(row["rec_umkm"]), icon=":material/storefront:", title="Pelaku Usaha & UMKM")
        with r_mas:
            st.info(str(row["rec_masyarakat"]), icon=":material/groups:", title="Masyarakat & Peneliti")

        st.warning(
            f"{sc['critical_note']}\n\n**Catatan Mesin Aturan:** {row['caution_notes']}",
            icon=":material/gpp_maybe:",
            title="Analisis Kritis & Guardrail Human-in-the-Loop",
        )

    # Tabel perbandingan ringkas seluruh 5 skenario riil
    with st.container(border=True):
        st.subheader("Rekap perbandingan seluruh 5 skenario riil Kota Salatiga")
        summary_rows = []
        for item in CURATED_SCENARIOS:
            r = df_all[df_all["grid_id"] == item["grid_id"]].iloc[0]
            summary_rows.append(
                {
                    "Kode": item["code"],
                    "ID Grid": item["grid_id"],
                    "Kecamatan": r["kecamatan"],
                    "POI": int(r["poi_total_count"]),
                    "POI/km²": round(float(r["poi_density_per_km2"]), 2),
                    "Pop./km²": round(float(r["pop_density_per_km2"]), 1),
                    "Built-up": round(float(r["built_up_ratio"]), 4),
                    "Jalan (km/km²)": round(float(r["road_density_km_per_km2"]), 2),
                    "Klaster GMM": r["gmm_k4_label"],
                    "P_max": round(float(r["gmm_k4_max_proba"]), 4),
                    "Aturan": r["rule_id"],
                    "Kelas Keputusan": r["decision_label_id"],
                }
            )
        summary_df = pd.DataFrame(summary_rows)
        st.dataframe(
            summary_df,
            hide_index=True,
            width="stretch",
            alt="Tabel rekap perbandingan 5 skenario riil Kota Salatiga beserta fitur, klaster GMM, dan keputusan",
        )
        st.download_button(
            label="Unduh rekap 5 skenario riil (CSV)",
            data=summary_df.to_csv(index=False).encode("utf-8"),
            file_name="salatiga_rekap_5_skenario_riil.csv",
            mime="text/csv",
            icon=":material/download:",
            key="scen_download_csv",
        )

# ==============================================================================
# TAB 2: SIMULATOR SKENARIO KUSTOM (SIMULASI SINTETIS / WHAT-IF)
# ==============================================================================
with tab_sim:
    st.warning(
        "Hasil pada tab ini merupakan **SIMULASI SINTETIS (what-if)** berdasarkan parameter hipotetis yang "
        "dimasukkan pengguna untuk menguji perilaku model `GMM (tied, K=4)` dan mesin aturan `R1a–R5`. "
        "Angka di bawah ini **BUKAN** data observasi aktual wilayah Kota Salatiga.",
        icon=":material/science:",
        title="MODE SIMULASI SINTETIS — BUKAN DATA AKTUAL SALATIGA",
    )

    with st.container(border=True):
        st.subheader("Parameter input simulasi hipotetis")
        st.caption(
            "Ambang batas referensi mesin aturan: `area_fraction < 0,10` → `R1a`; "
            "`POI = 0 & Pop ≥ 5.252,39 & Built-up < 0,03` → `R1b`; "
            "`POI ≥ 12,0` atau `GMM K3` → `R2`; `0 < POI < 12,0` → `R3`; "
            "`POI = 0 & Pop ≥ 5.252,39 & Built-up ≥ 0,03` → `R4`; lainnya → `R5`."
        )
        with st.form("sim_custom_form"):
            f1, f2, f3 = st.columns(3, gap="medium")
            with f1:
                sim_poi = st.number_input(
                    "Kepadatan POI komersial (POI/km²)",
                    min_value=0.0,
                    max_value=200.0,
                    value=0.0,
                    step=1.0,
                    key="sim_poi_input",
                    help="Masukkan 0 untuk menguji wilayah tanpa POI terpetakan, atau ≥ 12,0 untuk ambang hotspot.",
                )
                sim_pop = st.number_input(
                    "Kepadatan estimasi penduduk (jiwa/km²)",
                    min_value=0.0,
                    max_value=30000.0,
                    value=8500.0,
                    step=250.0,
                    key="sim_pop_input",
                    help="Ambang kepadatan tinggi Q3 Salatiga = 5.252,39 jiwa/km²; P85 = 7.033,23 jiwa/km².",
                )
            with f2:
                sim_built = st.slider(
                    "Rasio area tapak bangunan (built_up_ratio)",
                    min_value=0.0,
                    max_value=0.60,
                    value=0.140,
                    step=0.005,
                    format="%.3f",
                    key="sim_built_input",
                    help="Ambang verifikasi pemetaan OSM = 0,030; kawasan sangat padat ≥ 0,100.",
                )
                sim_road = st.number_input(
                    "Kepadatan jaringan jalan (km/km²)",
                    min_value=0.0,
                    max_value=60.0,
                    value=18.5,
                    step=0.5,
                    key="sim_road_input",
                )
            with f3:
                sim_area = st.slider(
                    "Fraksi luas sel di dalam batas kota (area_fraction)",
                    min_value=0.01,
                    max_value=1.00,
                    value=1.00,
                    step=0.01,
                    format="%.2f",
                    key="sim_area_input",
                    help="Nilai < 0,10 memicu pengaman fragmen tepi (R1a: Data Tidak Memadai).",
                )
                sim_kec = st.selectbox(
                    "Konteks simulasi wilayah",
                    options=["Simulasi Umum", "Sidorejo", "Sidomukti", "Tingkir", "Argomulyo"],
                    index=0,
                    key="sim_kec_input",
                )
            submitted = st.form_submit_button(
                "Jalankan inferensi AI & mesin aturan",
                type="primary",
                icon=":material/play_arrow:",
            )

    # Jalankan inferensi live (langsung tampil dengan nilai awal dan diperbarui saat tombol ditekan)
    sim_res = evaluate_custom_scenario(
        poi_density_per_km2=float(sim_poi),
        pop_density_per_km2=float(sim_pop),
        built_up_ratio=float(sim_built),
        road_density_km_per_km2=float(sim_road),
        area_fraction=float(sim_area),
        kecamatan=str(sim_kec),
    )
    s_ai = sim_res["ai_clustering"]
    s_dec = sim_res["decision"]

    with st.container(border=True):
        st.subheader("Luaran inferensi [SIMULASI SINTETIS]")
        if submitted:
            st.toast("Inferensi simulasi sintetis berhasil diperbarui.", icon=":material/check_circle:")

        m1, m2, m3, m4 = st.columns(4, gap="small")
        with m1:
            st.metric("Kelas keputusan [Simulasi]", str(s_dec["rule_id"]), str(s_dec["decision_label_id"]), delta_color="off", border=True, height="stretch")
        with m2:
            st.metric("Sub-tingkat prioritas", str(s_dec["priority_tier"]), str(s_dec["uncertainty_status"]), delta_color="off", border=True, height="stretch")
        with m3:
            g_lbl = "Sliver (R1a)" if s_ai["gmm_k4_cluster"] is None else f"K{s_ai['gmm_k4_cluster']}"
            g_sub = "Tidak diklaster" if s_ai["gmm_k4_max_proba"] is None else f"P_max = {fmt_dec_id(s_ai['gmm_k4_max_proba'], 4)}"
            st.metric("Klaster GMM (tied, K=4)", g_lbl, g_sub, delta_color="off", border=True, height="stretch")
        with m4:
            k_lbl = "Sliver (R1a)" if s_ai["kmeans_k4_cluster"] is None else f"K{s_ai['kmeans_k4_cluster']}"
            st.metric("Baseline K-Means (K=4)", k_lbl, str(s_ai["kmeans_k4_label"]), delta_color="off", border=True, height="stretch")

        _render_proba_chart(
            s_ai["gmm_k4_probabilities"],
            chart_alt="Grafik batang probabilitas posterior klaster GMM K0 hingga K3 untuk skenario simulasi sintetis kustom",
        )

        st.markdown(
            f"**Label Lengkap GMM (`tied, K=4`):** `{s_ai['gmm_k4_label']}`\n\n"
            f"**Jejak Penalaran Aturan (`{s_dec['rule_id']}`):** {s_dec['rule_explanation']}"
        )

        sr1, sr2, sr3 = st.columns(3, gap="small")
        with sr1:
            st.info(str(s_dec["rec_pemerintah"]), icon=":material/account_balance:", title="Saran Pemkot [Simulasi]")
        with sr2:
            st.info(str(s_dec["rec_umkm"]), icon=":material/storefront:", title="Saran UMKM [Simulasi]")
        with sr3:
            st.info(str(s_dec["rec_masyarakat"]), icon=":material/groups:", title="Info Masyarakat [Simulasi]")

        st.warning(
            str(s_dec["caution_notes"]),
            icon=":material/gpp_maybe:",
            title="Peringatan Keterbatasan & Human-in-the-Loop [Simulasi]",
        )
