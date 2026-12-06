"""
Tahap 7 — Modul 4: Halaman 4 — Laboratorium Model AI (AI Model Lab)
Menyajikan hasil eksperimen terverifikasi Tahap 5: perbandingan K-Means (baseline)
vs. Gaussian Mixture Model (GMM) pada 50 konfigurasi, evaluasi multi-metrik,
profil klaster, peta & proyeksi PCA, serta analisis ketidakpastian probabilistik P(z|x).
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app_utils.data_loader import (
    FIGURES_DIR,
    fmt_dec_id,
    fmt_int_id,
    load_grid_decisions_df,
    load_json_summary,
    load_processed_csv,
)

st.caption(
    "Perbandingan objektif metode unsupervised clustering K-Means (baseline) vs. Gaussian Mixture Model (GMM) "
    "pada 240 sel grid valid menggunakan 4 fitur inti non-redundan (VIF < 2,5) dan evaluasi multi-metrik tanpa classification accuracy."
)

# Muat artefak hasil eksperimen terverifikasi (Tahap 5)
ai_summary = load_json_summary("ai_experiment_summary.json")
sweep_df = load_processed_csv("ai_experiment_sweep_all.csv")
prof_gmm4 = load_processed_csv("ai_cluster_profiles_gmm_k4.csv")
prof_km4 = load_processed_csv("ai_cluster_profiles_kmeans_k4.csv")
prof_km3 = load_processed_csv("ai_cluster_profiles_kmeans_k3.csv")
grid_df = load_grid_decisions_df()
valid_df = grid_df[~grid_df["is_edge_sliver"]].copy()

sel_m = ai_summary["selected_model"]
km4_m = ai_summary["matched_baseline_kmeans_k4"]
km3_m = ai_summary["compact_baseline_kmeans_k3"]

# Baris KPI Utama Model Terpilih
k1, k2, k3, k4 = st.columns(4, gap="small")
with k1:
    st.metric(
        "Model terpilih",
        "GMM (tied, K=4)",
        f"Silhouette {fmt_dec_id(sel_m['silhouette'], 3)} vs KM4 {fmt_dec_id(km4_m['silhouette'], 3)}",
        delta_color="off",
        border=True,
        height="stretch",
    )
with k2:
    st.metric(
        "Siku utama BIC (K=4)",
        fmt_dec_id(sel_m["bic"], 1),
        "ΔBIC = -305,6 dari K=3",
        delta_color="off",
        border=True,
        height="stretch",
    )
with k3:
    st.metric(
        "Stabilitas 5-seed (ARI)",
        fmt_dec_id(sel_m["stability_ari_5seed"], 3),
        f"KM4: {fmt_dec_id(km4_m['stability_ari_5seed'], 3)} · KM3: {fmt_dec_id(km3_m['stability_ari_5seed'], 3)}",
        delta_color="off",
        border=True,
        height="stretch",
    )
with k4:
    st.metric(
        "Rata-rata kepastian GMM",
        f"{fmt_dec_id(sel_m['avg_max_proba'] * 100, 1)}%",
        f"{sel_m['uncertain_cells_proba_lt_080']} sel transisi (P < 0,80)",
        delta_color="off",
        border=True,
        height="stretch",
    )

# BAGIAN 1: Eksplorasi Interaktif Kurva Multi-Metrik (K=2..6, Skema A vs Skema B)
with st.container(border=True):
    st.subheader("Perbandingan kurva evaluasi multi-metrik (K = 2 s.d. 6)")
    c_ctrl1, c_ctrl2 = st.columns([1.2, 1.8], vertical_alignment="bottom")
    with c_ctrl1:
        scheme_choice = st.segmented_control(
            "Skema pra-pemrosesan fitur",
            options=["Transformasi Selektif log1p (Terpilih)", "Linear StandardScaler"],
            default="Transformasi Selektif log1p (Terpilih)",
            key="ai_scheme_choice",
        )
    with c_ctrl2:
        metric_choice = st.segmented_control(
            "Metrik evaluasi internal",
            options=[
                "Silhouette Score (↑)",
                "Davies-Bouldin Index (↓)",
                "Calinski-Harabasz Index (↑)",
                "BIC — Khusus GMM (↓)",
            ],
            default="Silhouette Score (↑)",
            key="ai_metric_choice",
        )
    if scheme_choice is None:
        scheme_choice = "Transformasi Selektif log1p (Terpilih)"
    if metric_choice is None:
        metric_choice = "Silhouette Score (↑)"

    scheme_key = (
        "selective_log1p_scaled"
        if scheme_choice.startswith("Transformasi")
        else "linear_scaled"
    )
    metric_col_map = {
        "Silhouette Score (↑)": ("silhouette", "Silhouette Score (lebih tinggi lebih baik)"),
        "Davies-Bouldin Index (↓)": ("davies_bouldin", "Davies-Bouldin Index (lebih rendah lebih baik)"),
        "Calinski-Harabasz Index (↑)": ("calinski_harabasz", "Calinski-Harabasz Index (lebih tinggi lebih baik)"),
        "BIC — Khusus GMM (↓)": ("bic", "Bayesian Information Criterion / BIC (lebih rendah lebih baik)"),
    }
    m_col, m_axis_title = metric_col_map[metric_choice]

    sub_sw = sweep_df[sweep_df["scheme"] == scheme_key].copy()
    sub_sw["varian_model"] = sub_sw.apply(
        lambda r: "K-Means (Baseline)" if r["model"] == "K-Means" else f"GMM ({r['covariance_type']})",
        axis=1,
    )
    # Untuk BIC, tampilkan GMM tied & spherical agar skala tidak terdistorsi oleh variance collapse full/diag
    if m_col == "bic":
        plot_sw = sub_sw[sub_sw["varian_model"].isin(["GMM (tied)", "GMM (spherical)"])].copy()
    else:
        plot_sw = sub_sw[sub_sw["varian_model"].isin(["K-Means (Baseline)", "GMM (tied)", "GMM (spherical)", "GMM (full)"])].copy()

    line_chart = (
        alt.Chart(plot_sw)
        .mark_line(point=alt.OverlayMarkDef(size=75), strokeWidth=2.4)
        .encode(
            x=alt.X("k:O", title="Jumlah klaster (K)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y(f"{m_col}:Q", title=m_axis_title, scale=alt.Scale(zero=False)),
            color=alt.Color(
                "varian_model:N",
                title="Varian model",
                scale=alt.Scale(
                    domain=["K-Means (Baseline)", "GMM (tied)", "GMM (spherical)", "GMM (full)"],
                    range=["#2b6cb0", "#c53030", "#2f855a", "#805ad5"],
                ),
                legend=alt.Legend(orient="bottom"),
            ),
            tooltip=[
                alt.Tooltip("varian_model:N", title="Model"),
                alt.Tooltip("k:O", title="K"),
                alt.Tooltip("silhouette:Q", title="Silhouette", format=".4f"),
                alt.Tooltip("davies_bouldin:Q", title="DBI", format=".4f"),
                alt.Tooltip("calinski_harabasz:Q", title="CHI", format=".2f"),
                alt.Tooltip("bic:Q", title="BIC", format=".2f"),
                alt.Tooltip("stability_ari_5seed:Q", title="ARI 5-seed", format=".4f"),
                alt.Tooltip("cluster_sizes:N", title="Ukuran klaster"),
            ],
        )
        .properties(height=300)
    )
    st.altair_chart(
        line_chart,
        width="stretch",
        alt=f"Kurva perbandingan {metric_choice} antara K-Means dan GMM pada K=2 hingga K=6",
    )

    st.warning(
        "Seluruh varian `GMM (full)` dan `GMM (diag)` mengalami **covariance variance collapse** pada dimensi "
        "`poi_density_per_km2` (84,2% sel bernilai 0), menghasilkan BIC negatif artifisial (-1.356,7) namun separasi "
        "geometris buruk (Silhouette 0,17–0,28). Oleh karena itu, **`GMM (tied)`** dipilih karena berbagi matriks "
        "kovarians bersama sehingga kebal terhadap keruntuhan variansi dan menghasilkan BIC yang valid.",
        icon=":material/science:",
        title="Temuan Metodologis Kritis: Pencegahan Covariance Variance Collapse",
    )

# BAGIAN 2: Perbandingan Head-to-Head & Profil Klaster Interaktif
with st.container(border=True):
    st.subheader("Perbandingan sejajar model terpilih vs. baseline")
    h2h_df = pd.DataFrame([sel_m, km4_m, km3_m])[
        [
            "name",
            "k",
            "silhouette",
            "davies_bouldin",
            "calinski_harabasz",
            "bic",
            "stability_ari_5seed",
            "min_cluster_size",
            "cluster_sizes",
        ]
    ].rename(
        columns={
            "name": "Model",
            "k": "K",
            "silhouette": "Silhouette (↑)",
            "davies_bouldin": "DBI (↓)",
            "calinski_harabasz": "CHI (↑)",
            "bic": "BIC (↓)",
            "stability_ari_5seed": "ARI 5-Seed (↑)",
            "min_cluster_size": "Min. Sel",
            "cluster_sizes": "Distribusi Ukuran Klaster",
        }
    )
    st.dataframe(
        h2h_df,
        hide_index=True,
        width="stretch",
        alt="Tabel perbandingan sejajar GMM tied K=4 terhadap baseline K-Means K=4 dan K-Means K=3",
    )
    agr = ai_summary["cross_model_agreement"]
    st.caption(
        f"Kesesuaian antar-model (Adjusted Rand Index): GMM(K=4) vs. K-Means(K=4) = **{fmt_dec_id(agr['ari_gmm_k4_vs_kmeans_k4'], 4)}** · "
        f"GMM(K=4) vs. K-Means(K=3) = **{fmt_dec_id(agr['ari_gmm_k4_vs_kmeans_k3'], 4)}** · "
        f"Sensitivitas skema (linear vs. selective log1p pada GMM K=4) = **{fmt_dec_id(agr['ari_gmm_k4_linear_vs_selective_log1p'], 4)}**."
    )

with st.container(border=True):
    st.subheader("Interpretasi profil klaster")
    prof_choice = st.segmented_control(
        "Pilih model untuk melihat profil klaster",
        options=[
            "GMM (tied, K=4) — Model Terpilih",
            "K-Means (K=4) — Baseline Sejajar",
            "K-Means (K=3) — Baseline Kompak",
        ],
        default="GMM (tied, K=4) — Model Terpilih",
        key="ai_profile_choice",
    )
    if prof_choice is None:
        prof_choice = "GMM (tied, K=4) — Model Terpilih"

    if prof_choice.startswith("GMM"):
        active_prof = prof_gmm4.copy()
    elif "K=4" in prof_choice:
        active_prof = prof_km4.copy()
    else:
        active_prof = prof_km3.copy()

    c_p1, c_p2 = st.columns(2, gap="medium")
    with c_p1:
        ch_poi = (
            alt.Chart(active_prof)
            .mark_bar(cornerRadiusEnd=4, color="#c53030")
            .encode(
                y=alt.Y("cluster_label:N", sort=active_prof["cluster_label"].tolist(), title=None),
                x=alt.X("mean_poi_density:Q", title="Rata-rata kepadatan POI (unit/km²)"),
                tooltip=[
                    alt.Tooltip("cluster_label:N", title="Klaster"),
                    alt.Tooltip("jumlah_sel:Q", title="Jumlah sel"),
                    alt.Tooltip("total_poi:Q", title="Total POI"),
                    alt.Tooltip("mean_poi_density:Q", title="Mean POI/km²", format=".2f"),
                ],
            )
            .properties(height=210, title="Rata-rata kepadatan POI per klaster")
        )
        st.altair_chart(ch_poi, width="stretch", alt=f"Grafik batang rata-rata kepadatan POI tiap klaster pada {prof_choice}")

    with c_p2:
        ch_pop = (
            alt.Chart(active_prof)
            .mark_bar(cornerRadiusEnd=4, color="#dd6b20")
            .encode(
                y=alt.Y("cluster_label:N", sort=active_prof["cluster_label"].tolist(), title=None),
                x=alt.X("mean_pop_density:Q", title="Rata-rata kepadatan populasi 2025 (jiwa/km²)"),
                tooltip=[
                    alt.Tooltip("cluster_label:N", title="Klaster"),
                    alt.Tooltip("jumlah_sel:Q", title="Jumlah sel"),
                    alt.Tooltip("total_pop_2025:Q", title="Total pop. 2025", format=",.0f"),
                    alt.Tooltip("mean_pop_density:Q", title="Mean pop./km²", format=",.1f"),
                ],
            )
            .properties(height=210, title="Rata-rata kepadatan populasi per klaster")
        )
        st.altair_chart(ch_pop, width="stretch", alt=f"Grafik batang rata-rata kepadatan populasi tiap klaster pada {prof_choice}")

    st.dataframe(
        active_prof[
            [
                "cluster_label",
                "jumlah_sel",
                "pangsa_sel_pct",
                "total_poi",
                "pangsa_poi_pct",
                "mean_poi_density",
                "mean_pop_density",
                "mean_built_up_ratio",
                "mean_road_density",
                "distribusi_kecamatan",
            ]
        ].rename(
            columns={
                "cluster_label": "Klaster",
                "jumlah_sel": "Sel",
                "pangsa_sel_pct": "% Sel",
                "total_poi": "POI",
                "pangsa_poi_pct": "% POI",
                "mean_poi_density": "Mean POI/km²",
                "mean_pop_density": "Mean Pop./km²",
                "mean_built_up_ratio": "Built-up",
                "mean_road_density": "Jalan (km/km²)",
                "distribusi_kecamatan": "Sebaran Kecamatan",
            }
        ),
        hide_index=True,
        width="stretch",
        alt=f"Tabel profil statistik lengkap tiap klaster untuk model {prof_choice}",
    )

    st.download_button(
        label="Unduh seluruh hasil 50 konfigurasi eksperimen AI (CSV)",
        data=sweep_df.to_csv(index=False).encode("utf-8"),
        file_name="ai_eksperimen_50_konfigurasi_salatiga.csv",
        mime="text/csv",
        icon=":material/download:",
        key="ai_download_sweep_csv",
    )

# BAGIAN 3: Visualisasi Peta Klaster, PCA 2D, & 15 Sel Transisi Probabilistik
tab_map, tab_pca, tab_unc = st.tabs(
    [
        "Peta spasial K-Means vs. GMM",
        "Heatmap profil & proyeksi PCA 2D",
        f"Zona transisi probabilistik (P < 0,80 · {sel_m['uncertain_cells_proba_lt_080']} sel)",
    ]
)

with tab_map:
    with st.container(border=True):
        fig_map = FIGURES_DIR / "ai_02_peta_klaster_kmeans_vs_gmm.png"
        if fig_map.exists():
            st.image(
                str(fig_map),
                width="stretch",
                alt="Perbandingan peta spasial klasterisasi K-Means K=4, GMM tied K=4, dan peta kepastian probabilistik GMM pada Kota Salatiga",
                caption="Perbandingan sebaran geografis klaster K-Means (K=4), GMM (tied, K=4), dan tingkat kepastian keanggotaan posterior P(z|x).",
            )

with tab_pca:
    with st.container(border=True):
        fig_pca = FIGURES_DIR / "ai_03_profil_dan_pca_klaster.png"
        if fig_pca.exists():
            st.image(
                str(fig_pca),
                width="stretch",
                alt="Heatmap Z-score profil fitur 4 klaster GMM dan proyeksi PCA 2 dimensi yang menjelaskan 89,9 persen variansi",
                caption="Profil Z-score fitur aktual dan proyeksi PCA 2D (89,9% variansi total) yang memperlihatkan pemisahan tegas antara klaster tanpa POI (K0/K1) dan komersial aktif (K2/K3).",
            )

with tab_unc:
    with st.container(border=True):
        st.markdown(
            "Salah satu keunggulan utama **Gaussian Mixture Model (GMM)** dibanding *hard clustering* K-Means adalah "
            "kemampuannya mengkuantifikasi ketidakpastian keanggotaan klaster melalui probabilitas posterior $P(z_k \\mid x_i)$ "
            "dan entropi Shannon. Berikut adalah **15 sel valid** di Kota Salatiga yang berada pada batas transisi antar-klaster (`P_max < 0,80`):"
        )
        unc_df = (
            valid_df[valid_df["gmm_k4_max_proba"] < 0.80]
            .sort_values("gmm_k4_max_proba", ascending=True)[
                [
                    "grid_id",
                    "kecamatan",
                    "gmm_k4_label",
                    "gmm_k4_prob_c0",
                    "gmm_k4_prob_c1",
                    "gmm_k4_prob_c2",
                    "gmm_k4_prob_c3",
                    "gmm_k4_max_proba",
                    "gmm_k4_entropy",
                    "decision_label_id",
                ]
            ]
            .rename(
                columns={
                    "grid_id": "ID Grid",
                    "kecamatan": "Kecamatan",
                    "gmm_k4_label": "Klaster GMM",
                    "gmm_k4_prob_c0": "P(K0)",
                    "gmm_k4_prob_c1": "P(K1)",
                    "gmm_k4_prob_c2": "P(K2)",
                    "gmm_k4_prob_c3": "P(K3)",
                    "gmm_k4_max_proba": "P Maks",
                    "gmm_k4_entropy": "Entropi",
                    "decision_label_id": "Keputusan Akhir",
                }
            )
        )
        st.dataframe(
            unc_df,
            hide_index=True,
            width="stretch",
            alt="Daftar 15 sel grid zona transisi dengan probabilitas keanggotaan maksimum GMM di bawah 0,80",
        )
