"""
Tahap 7 — Modul 3: Halaman 3 — Eksplorasi Data (Data Exploration)
Menyajikan eksplorasi statistik & spasial interaktif berbasis angka aktual Tahap 4
pada 240 sel grid valid Kota Salatiga (distribusi, korelasi Spearman, kuadran populasi-POI,
kurva Lorenz & Moran's I, Mann-Whitney U, statistik deskriptif, VIF, dan kualitas data).
"""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app_utils.data_loader import (
    FIGURES_DIR,
    KECAMATAN_ORDER,
    fmt_dec_id,
    fmt_int_id,
    load_grid_decisions_df,
    load_json_summary,
    load_processed_csv,
)

st.caption(
    "Eksplorasi karakteristik data, distribusi variabel, ketimpangan spasial, hubungan populasi–komersial–kawasan "
    "terbangun, serta diagnostik kualitas data dan multikolinearitas (VIF) pada 240 sel grid valid Kota Salatiga."
)

# Muat data terverifikasi (ter-cache)
grid_df = load_grid_decisions_df()
valid_df = grid_df[~grid_df["is_edge_sliver"]].copy().reset_index(drop=True)
eda_summary = load_json_summary("eda_summary_stats.json")
desc_df = load_processed_csv("eda_descriptive_stats_valid_240.csv")

FEATURE_MAP = {
    "Kepadatan POI (unit/km²)": "poi_density_per_km2",
    "Keragaman Kategori POI (0–4)": "poi_category_diversity",
    "Kepadatan Populasi 2025 (jiwa/km²)": "pop_density_per_km2",
    "Kepadatan Bangunan OSM (unit/km²)": "building_density_per_km2",
    "Rasio Terbangun (Built-up Ratio)": "built_up_ratio",
    "Kepadatan Jaringan Jalan (km/km²)": "road_density_km_per_km2",
}
SHORT_NAMES = {
    "poi_density_per_km2": "Kepadatan POI",
    "poi_category_diversity": "Keragaman POI",
    "pop_density_per_km2": "Kepadatan Pop.",
    "building_density_per_km2": "Kepadatan Bgn.",
    "built_up_ratio": "Rasio Terbangun",
    "road_density_km_per_km2": "Kepadatan Jalan",
}

# Baris KPI Ringkasan EDA
sc = eda_summary["spatial_concentration"]
rho_pop_poi = eda_summary["correlations"]["spearman_rho"]["pop_density_per_km2"]["poi_density_per_km2"]

k1, k2, k3, k4 = st.columns(4, gap="small")
with k1:
    st.metric(
        "Sel valid dianalisis",
        f"{fmt_int_id(len(valid_df))} sel",
        "28 sel tepi dikecualikan",
        delta_color="off",
        border=True,
        height="stretch",
    )
with k2:
    st.metric(
        "Koefisien Gini POI",
        fmt_dec_id(sc["gini_coefficients_valid_240"]["poi_total_count"], 3),
        f"{fmt_dec_id(sc['top_10_grids_poi_share_pct'], 1)}% POI di 10 sel teratas",
        delta_color="off",
        border=True,
        height="stretch",
    )
with k3:
    mi_poi = sc["global_morans_i_valid_240"]["poi_density_per_km2"]
    st.metric(
        "Global Moran's I (POI)",
        fmt_dec_id(mi_poi["morans_i"], 3),
        f"p = {fmt_dec_id(mi_poi['p_perm_two_sided'], 3)} (terklaster)",
        delta_color="off",
        border=True,
        height="stretch",
    )
with k4:
    st.metric(
        "Korelasi Populasi ↔ POI",
        f"ρ = {fmt_dec_id(rho_pop_poi, 3)}",
        "Spearman (p < 0,001)",
        delta_color="off",
        border=True,
        height="stretch",
    )

# BAGIAN 1: Eksplorasi Distribusi Interaktif & Dampak Transformasi log1p
with st.container(border=True):
    st.subheader("Distribusi variabel dan uji dampak transformasi log1p")
    c_sel1, c_sel2 = st.columns([2, 1.3], vertical_alignment="bottom")
    with c_sel1:
        selected_feat_label = st.selectbox(
            "Pilih variabel untuk diperiksa distribusinya",
            options=list(FEATURE_MAP.keys()),
            index=0,
            key="eda_dist_feature",
        )
    with c_sel2:
        scale_mode = st.segmented_control(
            "Skala tampilan",
            options=["Skala Asli", "Transformasi log1p"],
            default="Skala Asli",
            key="eda_scale_mode",
        )
    if scale_mode is None:
        scale_mode = "Skala Asli"

    feat_col = FEATURE_MAP[selected_feat_label]
    stat_row = desc_df[desc_df["variabel"] == feat_col].iloc[0]

    plot_series = (
        np.log1p(valid_df[feat_col] * 100.0 if feat_col == "built_up_ratio" else valid_df[feat_col])
        if scale_mode == "Transformasi log1p"
        else valid_df[feat_col]
    )
    x_title = (
        f"log1p({selected_feat_label})" if scale_mode == "Transformasi log1p" else selected_feat_label
    )
    dist_df_plot = pd.DataFrame({"nilai": plot_series, "Kecamatan": valid_df["kecamatan"]})

    hist_chart = (
        alt.Chart(dist_df_plot)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, opacity=0.85)
        .encode(
            x=alt.X("nilai:Q", bin=alt.Bin(maxbins=24), title=x_title),
            y=alt.Y("count():Q", title="Jumlah sel grid"),
            color=alt.value("#2b6cb0" if scale_mode == "Skala Asli" else "#2f855a"),
            tooltip=[
                alt.Tooltip("nilai:Q", bin=alt.Bin(maxbins=24), title="Rentang nilai"),
                alt.Tooltip("count():Q", title="Jumlah sel"),
            ],
        )
        .properties(height=260)
    )
    med_rule = (
        alt.Chart(pd.DataFrame({"med": [float(plot_series.median())]}))
        .mark_rule(color="#c53030", strokeDash=[5, 4], strokeWidth=2)
        .encode(x="med:Q")
    )
    st.altair_chart(
        hist_chart + med_rule,
        width="stretch",
        alt=f"Histogram distribusi {selected_feat_label} pada 240 sel grid valid Kota Salatiga dengan garis median",
    )

    s1, s2, s3, s4, s5 = st.columns(5, gap="small")
    with s1:
        st.metric("Rata-rata (asli)", fmt_dec_id(stat_row["mean"], 2), border=True)
    with s2:
        st.metric("Median (asli)", fmt_dec_id(stat_row["median"], 2), border=True)
    with s3:
        st.metric("Sel bernilai nol", f"{fmt_dec_id(stat_row['pct_zero'], 1)}%", border=True)
    with s4:
        st.metric("Skewness asli", fmt_dec_id(stat_row["skewness_raw"], 2), border=True)
    with s5:
        sk_log = stat_row["skewness_log1p"]
        st.metric("Skewness log1p", "-" if pd.isna(sk_log) else fmt_dec_id(sk_log, 2), border=True)

# BAGIAN 2: Korelasi Spearman & Kuadran Populasi vs Kepadatan POI
col_r1, col_r2 = st.columns([1.0, 1.25], gap="medium")

with col_r1:
    with st.container(border=True, height="stretch"):
        st.subheader("Matriks korelasi Spearman (ρ)")
        spear_dict = eda_summary["correlations"]["spearman_rho"]
        corr_rows = []
        cols_order = list(SHORT_NAMES.keys())
        for c1 in cols_order:
            for c2 in cols_order:
                corr_rows.append(
                    {
                        "Var X": SHORT_NAMES[c1],
                        "Var Y": SHORT_NAMES[c2],
                        "rho": float(spear_dict[c1][c2]),
                        "label": f"{float(spear_dict[c1][c2]):.2f}",
                    }
                )
        corr_df = pd.DataFrame(corr_rows)
        short_order = [SHORT_NAMES[c] for c in cols_order]
        base_hm = alt.Chart(corr_df).encode(
            x=alt.X("Var X:N", sort=short_order, title=None, axis=alt.Axis(labelAngle=-30)),
            y=alt.Y("Var Y:N", sort=short_order, title=None),
        )
        rects = base_hm.mark_rect().encode(
            color=alt.Color("rho:Q", scale=alt.Scale(scheme="redblue", reverse=True, domain=[-1, 1]), title="ρ"),
            tooltip=[
                alt.Tooltip("Var Y:N", title="Variabel 1"),
                alt.Tooltip("Var X:N", title="Variabel 2"),
                alt.Tooltip("rho:Q", title="Spearman ρ", format=".4f"),
            ],
        )
        texts = base_hm.mark_text(fontSize=11, fontWeight="bold").encode(
            text="label:N",
            color=alt.condition(alt.datum.rho > 0.65, alt.value("white"), alt.value("#1e293b")),
        )
        st.altair_chart(
            (rects + texts).properties(height=340),
            width="stretch",
            alt="Heatmap matriks korelasi peringkat Spearman antar enam variabel utama pada 240 sel grid valid",
        )
        st.caption("Seluruh korelasi signifikan secara statistik (p < 0,001). Perhatikan kolinearitas tinggi Kepadatan POI ↔ Keragaman POI (ρ = 1,00) dan Bangunan ↔ Built-up (ρ = 0,96).")

with col_r2:
    with st.container(border=True, height="stretch"):
        st.subheader("Kuadran kepadatan populasi vs. kepadatan POI")
        pop_q3 = float(sc["pop_q3_threshold_jiwa_per_km2"])
        pop_med = float(valid_df["pop_density_per_km2"].median())

        scatter_base = (
            alt.Chart(valid_df)
            .mark_circle(opacity=0.8, stroke="#ffffff", strokeWidth=0.6)
            .encode(
                x=alt.X("pop_density_per_km2:Q", title="Kepadatan estimasi populasi 2025 (jiwa/km²)"),
                y=alt.Y("poi_density_per_km2:Q", title="Kepadatan POI komersial OSM (unit/km²)"),
                color=alt.Color(
                    "kecamatan:N",
                    sort=KECAMATAN_ORDER,
                    scale=alt.Scale(
                        domain=KECAMATAN_ORDER,
                        range=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"],
                    ),
                    title="Kecamatan",
                    legend=alt.Legend(orient="bottom"),
                ),
                size=alt.Size(
                    "built_up_ratio:Q",
                    scale=alt.Scale(range=[35, 320]),
                    title="Rasio terbangun",
                    legend=None,
                ),
                tooltip=[
                    alt.Tooltip("grid_id:N", title="ID Grid"),
                    alt.Tooltip("kecamatan:N", title="Kecamatan"),
                    alt.Tooltip("poi_total_count:Q", title="Jumlah POI"),
                    alt.Tooltip("poi_density_per_km2:Q", title="Kepadatan POI (/km²)", format=".2f"),
                    alt.Tooltip("pop_density_per_km2:Q", title="Kepadatan Pop. (/km²)", format=",.1f"),
                    alt.Tooltip("built_up_ratio:Q", title="Rasio terbangun", format=".4f"),
                    alt.Tooltip("decision_label_id:N", title="Keputusan"),
                ],
            )
            .properties(height=340)
        )
        q3_line = (
            alt.Chart(pd.DataFrame({"x": [pop_q3]}))
            .mark_rule(color="#c53030", strokeDash=[6, 4], strokeWidth=1.6)
            .encode(x="x:Q")
        )
        med_line = (
            alt.Chart(pd.DataFrame({"x": [pop_med]}))
            .mark_rule(color="#64748b", strokeDash=[3, 3], strokeWidth=1.2)
            .encode(x="x:Q")
        )
        st.altair_chart(
            scatter_base + q3_line + med_line,
            width="stretch",
            alt="Scatter plot hubungan kepadatan populasi 2025 terhadap kepadatan POI komersial dengan garis batas Kuartil 3 populasi",
        )
        st.caption(
            f"Garis merah putus-putus: Kuartil 3 populasi ({fmt_dec_id(pop_q3, 2)} jiwa/km²). "
            f"Dari {sc['high_pop_q3_total_cells']} sel di kanan Q3, sebanyak {sc['high_pop_q3_zero_poi_cells']} sel "
            f"({fmt_dec_id(sc['high_pop_q3_zero_poi_pct'], 1)}%) memiliki 0 POI terpetakan."
        )

# BAGIAN 3: Kurva Lorenz Konsentrasi Spasial + Uji Autokorelasi & Mann-Whitney U
col_l1, col_l2 = st.columns([1.05, 1.15], gap="medium")

with col_l1:
    with st.container(border=True, height="stretch"):
        st.subheader("Kurva Lorenz konsentrasi spasial (240 sel valid)")
        lorenz_rows = []
        lorenz_specs = [
            ("poi_total_count", f"POI Komersial OSM (Gini = {fmt_dec_id(sc['gini_coefficients_valid_240']['poi_total_count'], 3)})"),
            ("building_area_m2", f"Luas Tapak Bangunan (Gini = {fmt_dec_id(sc['gini_coefficients_valid_240']['building_area_m2'], 3)})"),
            ("pop_est_2025", f"Estimasi Populasi 2025 (Gini = {fmt_dec_id(sc['gini_coefficients_valid_240']['pop_est_2025'], 3)})"),
            ("road_length_m", f"Panjang Jalan OSM (Gini = {fmt_dec_id(sc['gini_coefficients_valid_240']['road_length_m'], 3)})"),
        ]
        for col_name, lbl in lorenz_specs:
            vals = np.sort(valid_df[col_name].to_numpy(dtype=float))
            cum_v = np.concatenate([[0.0], np.cumsum(vals) / vals.sum() * 100.0])
            x_pct = np.linspace(0.0, 100.0, len(cum_v))
            # Downsample ringan tiap 4 titik (tetap persis memuat ujung 0 dan 100)
            idx = sorted(set(list(range(0, len(cum_v), 4)) + [len(cum_v) - 1]))
            for i in idx:
                lorenz_rows.append({"Persen Sel (%)": round(float(x_pct[i]), 2), "Persen Kumulatif (%)": round(float(cum_v[i]), 2), "Variabel": lbl})
        lorenz_df = pd.DataFrame(lorenz_rows)
        diag_df = pd.DataFrame({"x": [0, 100], "y": [0, 100]})

        lorenz_chart = (
            alt.Chart(lorenz_df)
            .mark_line(strokeWidth=2.3)
            .encode(
                x=alt.X("Persen Sel (%):Q", title="Persentase kumulatif sel grid (%)"),
                y=alt.Y("Persen Kumulatif (%):Q", title="Persentase kumulatif variabel (%)"),
                color=alt.Color(
                    "Variabel:N",
                    scale=alt.Scale(range=["#c53030", "#2b6cb0", "#dd6b20", "#2f855a"]),
                    legend=alt.Legend(orient="bottom", title=None, columns=1),
                ),
            )
            .properties(height=300)
        )
        eq_line = alt.Chart(diag_df).mark_line(strokeDash=[5, 4], color="#64748b").encode(x="x:Q", y="y:Q")
        st.altair_chart(
            lorenz_chart + eq_line,
            width="stretch",
            alt="Kurva Lorenz yang menunjukkan konsentrasi ekstrem POI komersial dibanding populasi dan jaringan jalan",
        )

with col_l2:
    with st.container(border=True, height="stretch"):
        st.subheader("Autokorelasi spasial & uji perbedaan sel aktif")
        st.markdown("**Global Moran's I (Queen Contiguity, 999 permutasi)**")
        mi_rows = []
        for col_k, vals in sc["global_morans_i_valid_240"].items():
            mi_rows.append(
                {
                    "Variabel": SHORT_NAMES.get(col_k, col_k),
                    "Moran's I": vals["morans_i"],
                    "Expected I": vals["expected_i"],
                    "p-value": vals["p_perm_two_sided"],
                    "Pola Spasial": "Terklaster Signifikan" if vals["p_perm_two_sided"] < 0.05 else "Acak",
                }
            )
        st.dataframe(
            pd.DataFrame(mi_rows),
            hide_index=True,
            width="stretch",
            alt="Tabel Global Moran's I untuk lima variabel spasial utama Kota Salatiga",
        )

        st.markdown("**Uji Mann-Whitney U: Sel Ber-POI (n=38) vs. Sel 0 POI (n=202)**")
        mw_rows = []
        for col_k, vals in eda_summary["mann_whitney_active_vs_zero_poi"].items():
            mw_rows.append(
                {
                    "Variabel": SHORT_NAMES.get(col_k, col_k),
                    "Median Ber-POI": vals["median_poi_gt_0"],
                    "Median 0 POI": vals["median_poi_eq_0"],
                    "p-value": f"{vals['p_value']:.2e}",
                }
            )
        st.dataframe(
            pd.DataFrame(mw_rows),
            hide_index=True,
            width="stretch",
            alt="Hasil uji non-parametrik Mann-Whitney U antara sel ber-POI dan sel tanpa POI",
        )

# BAGIAN 4: Detail Statistik Deskriptif, Diagnostik VIF, & Peta 4 Panel + Kualitas Data
tab_desc, tab_vif, tab_qual = st.tabs(
    ["Statistik deskriptif lengkap (240 sel)", "Diagnostik multikolinearitas (VIF)", "Peta spasial 4 panel & kualitas data"]
)

with tab_desc:
    with st.container(border=True):
        st.dataframe(
            desc_df,
            hide_index=True,
            width="stretch",
            alt="Tabel statistik deskriptif lengkap meliputi mean, median, kuartil, skewness, dan outlier untuk 13 variabel",
        )
        st.download_button(
            label="Unduh statistik deskriptif EDA (CSV)",
            data=desc_df.to_csv(index=False).encode("utf-8"),
            file_name="eda_statistik_deskriptif_salatiga_240sel.csv",
            mime="text/csv",
            icon=":material/download:",
            key="eda_download_desc_csv",
        )

with tab_vif:
    with st.container(border=True):
        st.markdown(
            "Pemeriksaan **Variance Inflation Factor (VIF)** pada fitur terstandardisasi membuktikan perlunya "
            "menghapus fitur redundan (`poi_category_diversity` [ρ = 0,999] dan `building_density_per_km2` [ρ = 0,964]) "
            "sehingga 4 fitur inti klasterisasi seluruhnya memiliki **VIF < 2,5**."
        )
        vif_dict = eda_summary["collinearity_vif_log1p"]
        vif_df = pd.DataFrame(
            {
                "Fitur Kandidat": [SHORT_NAMES[c] for c in SHORT_NAMES],
                "6 Kandidat Lengkap": [vif_dict["all_6_candidates"].get(c) for c in SHORT_NAMES],
                "5 Fitur (tanpa Kep. Bgn.)": [vif_dict["5_features_without_building_density"].get(c) for c in SHORT_NAMES],
                "4 Fitur Inti Terpilih (VIF < 2,5)": [vif_dict["4_core_density_features"].get(c) for c in SHORT_NAMES],
            }
        )
        st.dataframe(
            vif_df,
            hide_index=True,
            width="stretch",
            alt="Tabel perbandingan Variance Inflation Factor tiga skenario seleksi fitur untuk pemodelan AI",
        )

with tab_qual:
    with st.container(border=True):
        c_q1, c_q2 = st.columns([1.35, 1.0], gap="medium")
        with c_q1:
            fig_path = FIGURES_DIR / "eda_03_peta_spasial_4panel.png"
            if fig_path.exists():
                st.image(
                    str(fig_path),
                    width="stretch",
                    alt="Peta choropleth 4 panel Kota Salatiga: kepadatan POI, kepadatan populasi 2025, rasio terbangun, dan kepadatan jalan",
                    caption="Peta 4 panel distribusi spasial variabel utama pada grid 500 m × 500 m Kota Salatiga (Tahap 4).",
                )
        with c_q2:
            st.markdown("### Ringkasan kualitas data (Tugas 1d TAS)")
            st.markdown(
                "- **Total observasi:** `268` sel grid (`240` valid non-sliver + `28` *edge slivers* < 10% luas).\n"
                "- **Nilai hilang (`NaN`):** `0` pada 29 dari 30 kolom; `50` `NaN` (termasuk `23` pada sel valid) khusus pada `poi_per_1000_pop` sesuai aturan `pop_est_2025 < 50` jiwa.\n"
                "- **Nol aktual vs. hilang:** `202/240` sel (`84,17%`) bernilai `0` POI dan `77/240` sel (`32,08%`) bernilai `0` luas bangunan OSM.\n"
                "- **Duplikasi & kedekatan:** `0` duplikat `grid_id`/`osm_uid`; `1` pasangan `node`/`way` kategori sama berjarak `3,62 m` (*BakSen Sinode* & *Food Court Sinode*) ditandai `near_same_cat_flag=True`.\n"
                "- **Outlier dipertahankan:** `38` sel ber-POI terdeteksi sebagai ekor kanan ekstrem (*skewness* `+4,70`) karena merepresentasikan *hotspot* komersial riil, bukan kesalahan ukur."
            )
