"""
Tahap 7 — Modul 1: Halaman 1 — Ringkasan Dashboard (Dashboard Overview)
Menampilkan KPI aktual terverifikasi, distribusi 5 kelas keputusan cerdas,
komposisi 4 kategori komersial, serta tabel komparatif per kecamatan dengan ekspor CSV.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app_utils.data_loader import (
    CAT_LABELS_ID,
    DECISION_COLORS,
    DECISION_LABELS_ID,
    DECISION_ORDER,
    KECAMATAN_ORDER,
    fmt_dec_id,
    fmt_int_id,
    load_grid_decisions_df,
    load_json_summary,
    load_pois_df,
)

st.caption(
    "Analisis Kepadatan Komersial dan Identifikasi Kesenjangan Persebaran Fasilitas Usaha Perkotaan "
    "Menggunakan Artificial Intelligence untuk Mendukung Pengambilan Keputusan Smart City — Kota Salatiga"
)

st.info(
    "Seluruh angka pada dashboard ini bersumber langsung dari luaran terverifikasi pipeline riset "
    "(OpenStreetMap per 1 Desember 2026, WorldPop 2025 Constrained 100 m, dan GADM v4.1) pada "
    "268 sel grid 500 m × 500 m menggunakan model klasterisasi GMM (tied, K=4) dan mesin aturan R1a–R5.",
    icon=":material/info:",
    title="Prototipe Penelitian Sistem Pendukung Keputusan Cerdas",
)

# Memuat dataset terverifikasi (ter-cache)
grid_df = load_grid_decisions_df()
pois_df = load_pois_df()
eda_summary = load_json_summary("eda_summary_stats.json")
ai_summary = load_json_summary("ai_experiment_summary.json")

# Bilah filter interaktif
with st.container(border=True):
    col_f1, col_f2 = st.columns([3, 1.4], vertical_alignment="bottom")
    with col_f1:
        selected_kec = st.pills(
            "Filter wilayah kecamatan",
            options=KECAMATAN_ORDER,
            default=KECAMATAN_ORDER,
            selection_mode="multi",
            key="ov_kec_filter",
        )
    with col_f2:
        include_slivers = st.toggle(
            "Sertakan 28 sel tepi (edge slivers)",
            value=True,
            key="ov_include_slivers",
            help="Sel tepi perbatasan kota berluas < 10% sel penuh ditandai Insufficient Data (R1a).",
        )

if not selected_kec:
    st.warning(
        "Silakan pilih minimal satu kecamatan pada filter di atas untuk menampilkan ringkasan analitis.",
        icon=":material/warning:",
        title="Belum Ada Kecamatan Dipilih",
    )
    st.stop()

# Terapkan filter murah di luar fungsi cache
filtered_grid = grid_df[grid_df["kecamatan"].isin(selected_kec)].copy()
if not include_slivers:
    filtered_grid = filtered_grid[~filtered_grid["is_edge_sliver"]].copy()

filtered_pois = pois_df[pois_df["kecamatan"].isin(selected_kec)].copy()

# Perhitungan KPI aktual
n_cells = len(filtered_grid)
n_valid = int((~filtered_grid["is_edge_sliver"]).sum())
n_slivers = int(filtered_grid["is_edge_sliver"].sum())
total_poi_grid = int(filtered_grid["poi_total_count"].sum())
total_pop = float(filtered_grid["pop_est_2025"].sum())
n_hotspot = int((filtered_grid["decision_class"] == "High Commercial Concentration").sum())
poi_hotspot = int(
    filtered_grid.loc[filtered_grid["decision_class"] == "High Commercial Concentration", "poi_total_count"].sum()
)
n_gap = int((filtered_grid["decision_class"] == "Potential Commercial Service Gap").sum())
pop_gap = float(
    filtered_grid.loc[filtered_grid["decision_class"] == "Potential Commercial Service Gap", "pop_est_2025"].sum()
)

# Baris KPI Utama (5 kartu sejajar seragam)
k1, k2, k3, k4, k5 = st.columns(5, gap="small")
with k1:
    st.metric(
        "Total sel grid",
        f"{fmt_int_id(n_cells)} sel",
        f"{n_valid} valid · {n_slivers} tepi",
        delta_color="off",
        border=True,
        height="stretch",
    )
with k2:
    pct_active = (
        (filtered_grid["poi_total_count"] > 0).mean() * 100.0 if n_cells > 0 else 0.0
    )
    st.metric(
        "POI komersial OSM",
        f"{fmt_int_id(total_poi_grid)} unit",
        f"{fmt_dec_id(pct_active, 1)}% sel ber-POI",
        delta_color="off",
        border=True,
        height="stretch",
    )
with k3:
    area_tot = float(filtered_grid["area_km2"].sum())
    avg_pop_dens = total_pop / area_tot if area_tot > 0 else 0.0
    st.metric(
        "Estimasi populasi 2025",
        f"{fmt_int_id(total_pop)} jiwa",
        f"{fmt_int_id(avg_pop_dens)} jiwa/km²",
        delta_color="off",
        border=True,
        height="stretch",
    )
with k4:
    share_hot_poi = (poi_hotspot / total_poi_grid * 100.0) if total_poi_grid > 0 else 0.0
    st.metric(
        "Konsentrasi tinggi (R2)",
        f"{fmt_int_id(n_hotspot)} sel",
        f"{fmt_dec_id(share_hot_poi, 1)}% pangsa POI",
        delta_color="off",
        border=True,
        height="stretch",
    )
with k5:
    st.metric(
        "Potensi kesenjangan (R4)",
        f"{fmt_int_id(n_gap)} sel",
        f"{fmt_int_id(pop_gap)} jiwa terdampak",
        delta_color="off",
        border=True,
        height="stretch",
    )

# Dua grafik interaktif Altair berdampingan
col_c1, col_c2 = st.columns(2, gap="medium")

with col_c1:
    with st.container(border=True):
        st.subheader("Distribusi 5 kelas keputusan cerdas")
        dec_rows = []
        for cls in DECISION_ORDER:
            sub = filtered_grid[filtered_grid["decision_class"] == cls]
            dec_rows.append(
                {
                    "Kelas Keputusan": DECISION_LABELS_ID[cls],
                    "Jumlah Sel": int(len(sub)),
                    "Total POI": int(sub["poi_total_count"].sum()),
                    "Estimasi Populasi": round(float(sub["pop_est_2025"].sum()), 1),
                    "Warna": DECISION_COLORS[cls],
                }
            )
        dec_chart_df = pd.DataFrame(dec_rows)
        domain_labels = [DECISION_LABELS_ID[c] for c in DECISION_ORDER]
        range_colors = [DECISION_COLORS[c] for c in DECISION_ORDER]

        chart_dec = (
            alt.Chart(dec_chart_df)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                y=alt.Y("Kelas Keputusan:N", sort=domain_labels, title=None),
                x=alt.X("Jumlah Sel:Q", title="Jumlah sel grid (500 m × 500 m)"),
                color=alt.Color(
                    "Kelas Keputusan:N",
                    scale=alt.Scale(domain=domain_labels, range=range_colors),
                    legend=None,
                ),
                tooltip=[
                    alt.Tooltip("Kelas Keputusan:N", title="Kelas keputusan"),
                    alt.Tooltip("Jumlah Sel:Q", title="Jumlah sel"),
                    alt.Tooltip("Total POI:Q", title="Total POI OSM"),
                    alt.Tooltip("Estimasi Populasi:Q", title="Estimasi populasi 2025", format=",.0f"),
                ],
            )
            .properties(height=280)
        )
        text_dec = (
            alt.Chart(dec_chart_df)
            .mark_text(align="left", dx=5, fontWeight="bold")
            .encode(
                y=alt.Y("Kelas Keputusan:N", sort=domain_labels),
                x=alt.X("Jumlah Sel:Q"),
                text=alt.Text("Jumlah Sel:Q"),
            )
        )
        st.altair_chart(
            chart_dec + text_dec,
            width="stretch",
            alt="Distribusi jumlah sel grid Kota Salatiga menurut 5 kelas keputusan cerdas",
        )

with col_c2:
    with st.container(border=True):
        st.subheader("Komposisi 4 kategori fasilitas komersial OSM")
        if filtered_pois.empty:
            st.info("Tidak terdapat POI komersial terpetakan pada wilayah filter terpilih.")
        else:
            cat_order_id = [CAT_LABELS_ID[k] for k in ["restaurant_food", "minimarket_supermarket", "coffee_shop_cafe", "shopping_mall"]]
            cat_kec_df = (
                filtered_pois.groupby(["kecamatan", "category_id"], as_index=False)
                .size()
                .rename(columns={"kecamatan": "Kecamatan", "category_id": "Kategori Usaha", "size": "Jumlah POI"})
            )
            chart_cat = (
                alt.Chart(cat_kec_df)
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X("Kecamatan:N", sort=selected_kec, title="Kecamatan", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Jumlah POI:Q", title="Jumlah POI terpetakan (OSM)"),
                    color=alt.Color(
                        "Kategori Usaha:N",
                        sort=cat_order_id,
                        scale=alt.Scale(
                            domain=cat_order_id,
                            range=["#2f855a", "#3182ce", "#e53e3e", "#805ad5"],
                        ),
                        legend=alt.Legend(orient="bottom", title=None, columns=2),
                    ),
                    tooltip=[
                        alt.Tooltip("Kecamatan:N", title="Kecamatan"),
                        alt.Tooltip("Kategori Usaha:N", title="Kategori usaha"),
                        alt.Tooltip("Jumlah POI:Q", title="Jumlah POI"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(
                chart_cat,
                width="stretch",
                alt="Komposisi 4 kategori fasilitas komersial OSM menurut kecamatan di Kota Salatiga",
            )

# Tabel ringkasan komparatif per kecamatan + tombol unduh CSV
with st.container(border=True):
    st.subheader("Ringkasan komparatif per kecamatan")
    kec_rows = []
    for kec in KECAMATAN_ORDER:
        if kec not in selected_kec:
            continue
        sub = filtered_grid[filtered_grid["kecamatan"] == kec]
        pop_k = float(sub["pop_est_2025"].sum())
        poi_k = int(sub["poi_total_count"].sum())
        kec_rows.append(
            {
                "Kecamatan": kec,
                "Jumlah Sel": int(len(sub)),
                "Luas (km²)": round(float(sub["area_km2"].sum()), 2),
                "Estimasi Pop. 2025": round(pop_k, 0),
                "Total POI (Grid)": poi_k,
                "POI / 10 rb Jiwa": round(poi_k / pop_k * 10000.0, 2) if pop_k > 0 else 0.0,
                "Hotspot (R2)": int((sub["decision_class"] == "High Commercial Concentration").sum()),
                "Sedang (R3)": int((sub["decision_class"] == "Moderate Commercial Activity").sum()),
                "Potensi Gap (R4)": int((sub["decision_class"] == "Potential Commercial Service Gap").sum()),
                "Data Tak Memadai (R1)": int((sub["decision_class"] == "Insufficient Data").sum()),
            }
        )
    kec_table_df = pd.DataFrame(kec_rows)
    st.dataframe(
        kec_table_df,
        hide_index=True,
        width="stretch",
        alt="Tabel ringkasan komparatif 4 kecamatan Kota Salatiga meliputi sel grid, populasi, POI, dan kelas keputusan",
        column_config={
            "Luas (km²)": st.column_config.NumberColumn(format="%.2f"),
            "Estimasi Pop. 2025": st.column_config.NumberColumn(format="%,.0f"),
            "POI / 10 rb Jiwa": st.column_config.NumberColumn(format="%.2f"),
        },
    )

    csv_bytes = filtered_grid.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Unduh dataset grid terfilter (CSV)",
        data=csv_bytes,
        file_name="salatiga_grid_500m_decisions_terfilter.csv",
        mime="text/csv",
        icon=":material/download:",
        key="ov_download_csv",
    )

# Ringkasan temuan ilmiah kunci & catatan keterbatasan
col_n1, col_n2 = st.columns(2, gap="medium")
with col_n1:
    with st.container(border=True, height="stretch"):
        st.subheader("Temuan kunci penelitian (Tahap 4–6)")
        gini_poi = eda_summary["spatial_concentration"]["gini_coefficients_valid_240"]["poi_total_count"]
        moran_poi = eda_summary["spatial_concentration"]["global_morans_i_valid_240"]["poi_density_per_km2"]["morans_i"]
        sil_gmm = ai_summary["selected_model"]["silhouette"]
        ari_gmm = ai_summary["selected_model"]["stability_ari_5seed"]
        st.markdown(
            f"- **Konsentrasi Spasial Ekstrem:** Koefisien Gini POI mencapai **`{fmt_dec_id(gini_poi, 3)}`** "
            f"(Global Moran's I = **`{fmt_dec_id(moran_poi, 3)}`**, $p = 0,001$); `14` sel *hotspot* (`5,2%` wilayah) "
            "menampung **`72,2%`** seluruh POI komersial terpetakan.\n"
            "- **Ketimpangan Antar-Kecamatan:** Sidorejo menguasai `59,3%` POI (`10,54` POI/10 rb jiwa), "
            "sedangkan Argomulyo (`28,6%` penduduk) baru mencatat `8,3%` POI (`1,55` POI/10 rb jiwa) dengan `11` sel *Potential Service Gap*.\n"
            f"- **Kinerja Model AI Terpilih (`GMM tied, K=4`):** *Silhouette* **`{fmt_dec_id(sil_gmm, 3)}`** "
            f"(mengungguli *baseline* K-Means K=4 sebesar `0,393`), siku utama BIC `1.474,2`, dan stabilitas 5 seed **`ARI = {fmt_dec_id(ari_gmm, 3)}`**."
        )

with col_n2:
    with st.container(border=True, height="stretch"):
        st.subheader("Catatan integritas data & batasan keputusan")
        st.markdown(
            "- **Bias *Crowdsourcing* OSM:** Jumlah `108` POI mencerminkan usaha formal yang terpetakan di OpenStreetMap, "
            "bukan seluruh UMKM/warung informal aktual dan tidak menjamin status operasional terkini.\n"
            "- **Populasi Mukim WorldPop 2025:** Total estimasi `203.021` jiwa sangat selaras dengan referensi BPS/Disdukcapil "
            "(`200.716–205.821` jiwa), namun estimasi Kecamatan Tingkir tercatat ~20% lebih rendah sehingga perlu kehati-hatian.\n"
            "- **Perlindungan *Under-mapping*:** `6` sel berpenduduk padat dengan tapak bangunan OSM `< 3%` ditahan pada kelas "
            "**Data Tidak Memadai (R1b)** agar tidak menimbulkan *False Positive Service Gap*."
        )
