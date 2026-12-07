"""
Tahap 7 — Modul 2: Halaman 2 — Peta Komersial Interaktif (Commercial Map)
Menampilkan peta geospasial interaktif Folium Kota Salatiga (grid 500 m × 500 m,
batas 4 kecamatan, dan penanda 108 POI komersial 4 kategori) beserta filter,
inspektor detail sel grid, dan daftar POI terfilter.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from app_utils.data_loader import (
    CAT_LABELS_ID,
    DECISION_COLORS,
    DECISION_LABELS_ID,
    DECISION_ORDER,
    KECAMATAN_ORDER,
    fmt_dec_id,
    fmt_int_id,
    load_geojson_dict,
    load_grid_decisions_df,
    load_pois_df,
)
from app_utils.map_builder import POI_CAT_COLORS, build_salatiga_interactive_map

st.caption(
    "Eksplorasi spasial interaktif sebaran 108 POI komersial OpenStreetMap, batas 4 kecamatan "
    "(GADM v4.1), dan overlay 268 sel grid 500 m × 500 m Kota Salatiga."
)

# Memuat data terverifikasi (ter-cache)
grid_df = load_grid_decisions_df()
pois_df = load_pois_df()
grid_geojson = load_geojson_dict("salatiga_grid_500m_decisions.geojson")
boundary_geojson = load_geojson_dict("salatiga_boundary_wgs84.geojson")
kecamatan_geojson = load_geojson_dict("salatiga_kecamatan_wgs84.geojson")

# Panel kontrol filter peta
with st.container(border=True):
    c1, c2 = st.columns([1.3, 1.7])
    with c1:
        selected_kec = st.pills(
            "Filter kecamatan",
            options=KECAMATAN_ORDER,
            default=KECAMATAN_ORDER,
            selection_mode="multi",
            key="map_kec_filter",
        )
    with c2:
        cat_label_list = [
            CAT_LABELS_ID["restaurant_food"],
            CAT_LABELS_ID["minimarket_supermarket"],
            CAT_LABELS_ID["coffee_shop_cafe"],
            CAT_LABELS_ID["shopping_mall"],
        ]
        selected_cat_labels = st.pills(
            "Filter kategori fasilitas komersial (penanda POI)",
            options=cat_label_list,
            default=cat_label_list,
            selection_mode="multi",
            key="map_cat_filter",
        )

    c3, c4 = st.columns([2.2, 1.5], vertical_alignment="bottom")
    with c3:
        layer_mode = st.segmented_control(
            "Lapisan warna grid 500 m × 500 m",
            options=[
                "Kelas Keputusan Cerdas",
                "Kepadatan POI (unit/km²)",
                "Kepadatan Populasi 2025 (jiwa/km²)",
                "Rasio Terbangun (Built-up)",
            ],
            default="Kelas Keputusan Cerdas",
            key="map_layer_mode",
        )
    with c4:
        t1, t2, t3 = st.columns(3)
        with t1:
            show_pois = st.toggle("Titik POI", value=True, key="map_show_pois")
        with t2:
            show_kec = st.toggle("Batas kec.", value=True, key="map_show_kec")
        with t3:
            include_slivers = st.toggle("Sel tepi", value=True, key="map_include_slivers")

if not selected_kec:
    st.warning(
        "Silakan pilih minimal satu kecamatan untuk menampilkan peta interaktif Kota Salatiga.",
        icon=":material/warning:",
        title="Belum Ada Kecamatan Dipilih",
    )
    st.stop()

if layer_mode is None:
    layer_mode = "Kelas Keputusan Cerdas"

# Terapkan filter
filtered_grid = grid_df[grid_df["kecamatan"].isin(selected_kec)].copy()
if not include_slivers:
    filtered_grid = filtered_grid[~filtered_grid["is_edge_sliver"]].copy()

filtered_pois = pois_df[
    pois_df["kecamatan"].isin(selected_kec) & pois_df["category_id"].isin(selected_cat_labels)
].copy()

# Ringkasan KPI spasial terfilter
m1, m2, m3, m4 = st.columns(4, gap="small")
with m1:
    st.metric("Sel grid tampil", f"{fmt_int_id(len(filtered_grid))} sel", border=True, height="stretch")
with m2:
    st.metric("Penanda POI tampil", f"{fmt_int_id(len(filtered_pois))} unit", border=True, height="stretch")
with m3:
    avg_pop = float(filtered_grid["pop_density_per_km2"].mean()) if not filtered_grid.empty else 0.0
    st.metric("Rata-rata kepadatan pop.", f"{fmt_int_id(avg_pop)} jiwa/km²", border=True, height="stretch")
with m4:
    gap_cnt = int((filtered_grid["decision_class"] == "Potential Commercial Service Gap").sum())
    st.metric("Sel potensi kesenjangan", f"{fmt_int_id(gap_cnt)} sel", border=True, height="stretch")

# Opsi sorot satu grid tertentu pada peta (opsional)
grid_options = ["(Tidak menyorot grid tertentu)"] + (
    filtered_grid.sort_values(["poi_total_count", "pop_density_per_km2"], ascending=[False, False])["grid_id"].tolist()
)
highlight_choice = st.selectbox(
    "Sorot dan inspeksi sel grid tertentu pada peta",
    options=grid_options,
    index=0,
    key="map_highlight_grid",
)
highlight_id = None if highlight_choice == "(Tidak menyorot grid tertentu)" else highlight_choice

# Render Peta Folium + Legenda Ringkas
with st.container(border=True):
    st.subheader(f"Peta interaktif Kota Salatiga — {layer_mode}")
    fmap = build_salatiga_interactive_map(
        grid_geojson=grid_geojson,
        boundary_geojson=boundary_geojson,
        kecamatan_geojson=kecamatan_geojson,
        pois_df=filtered_pois,
        selected_kec=selected_kec,
        layer_mode=layer_mode,
        show_pois=show_pois,
        show_kecamatan_boundaries=show_kec,
        include_slivers=include_slivers,
        highlight_grid_id=highlight_id,
    )
    st_folium(
        fmap,
        width=None,
        height=560,
        returned_objects=[],
        key="salatiga_commercial_folium_map",
    )

    # Keterangan warna legenda secara ringkas & aksesibel
    if layer_mode == "Kelas Keputusan Cerdas":
        legend_items = " · ".join(
            f"**{DECISION_LABELS_ID[c]}**" for c in DECISION_ORDER
        )
        st.caption(
            "Keterangan warna grid: Merah tua = Konsentrasi Tinggi (R2) · Biru = Aktivitas Sedang (R3) · "
            "Oranye = Potensi Kesenjangan Layanan (R4) · Abu-abu = Aktivitas Rendah (R5) · Ungu = Data Tidak Memadai (R1a/R1b)."
        )
    st.caption(
        "Keterangan penanda POI: Merah = Kedai Kopi & Kafe · Hijau = Restoran & Tempat Makan · "
        "Biru = Minimarket & Supermarket · Ungu = Mal & Pusat Perbelanjaan. Arahkan kursor ke sel grid atau klik titik POI untuk detail."
    )

# Panel Bawah: Inspektor Detail Grid & Tabel POI Terfilter
tab_grid, tab_pois = st.tabs(["Inspektor detail sel grid", f"Daftar POI terfilter ({len(filtered_pois)} unit)"])

with tab_grid:
    with st.container(border=True):
        if highlight_id is None:
            st.info(
                "Pilih salah satu ID sel grid pada kotak **Sorot dan inspeksi sel grid tertentu** di atas peta "
                "untuk membaca profil lengkap fitur, klaster GMM, jejak aturan keputusan, dan rekomendasinya.",
                icon=":material/touch_app:",
                title="Pilih Sel Grid untuk Inspeksi Rinci",
            )
            preview_cols = [
                "grid_id",
                "kecamatan",
                "decision_label_id",
                "rule_id",
                "poi_total_count",
                "poi_density_per_km2",
                "pop_est_2025",
                "pop_density_per_km2",
                "built_up_ratio",
            ]
            st.dataframe(
                filtered_grid.sort_values(["poi_total_count", "pop_density_per_km2"], ascending=[False, False])[preview_cols].head(15),
                hide_index=True,
                width="stretch",
                alt="15 sel grid teratas berdasarkan jumlah POI dan kepadatan populasi pada wilayah terfilter",
            )
        else:
            row = filtered_grid[filtered_grid["grid_id"] == highlight_id].iloc[0]
            st.markdown(f"### Detail sel `{row['grid_id']}` — Kecamatan {row['kecamatan']}")
            d1, d2, d3, d4 = st.columns(4)
            with d1:
                st.metric("Jumlah POI", f"{int(row['poi_total_count'])} unit", f"{fmt_dec_id(row['poi_density_per_km2'], 2)} /km²", delta_color="off", border=True, height="stretch")
            with d2:
                st.metric("Estimasi pop. 2025", f"{fmt_int_id(row['pop_est_2025'])} jiwa", f"{fmt_int_id(row['pop_density_per_km2'])} /km²", delta_color="off", border=True, height="stretch")
            with d3:
                st.metric("Rasio terbangun", fmt_dec_id(row["built_up_ratio"], 4), f"{int(row['building_count'])} bangunan", delta_color="off", border=True, height="stretch")
            with d4:
                p_txt = "-" if pd.isna(row["gmm_k4_max_proba"]) else f"P_max = {fmt_dec_id(row['gmm_k4_max_proba'], 3)}"
                st.metric("Status keputusan", str(row["rule_id"]), p_txt, delta_color="off", border=True, height="stretch")

            st.markdown(
                f"- **Kelas Keputusan:** `{row['decision_label_id']}` (*{row['priority_tier']}*)\n"
                f"- **Klaster AI (`GMM tied, K=4`):** `{row['gmm_k4_label']}` · *{row['uncertainty_status']}*\n"
                f"- **Jejak Aturan (*Rule Trace*):** {row['rule_explanation']}\n"
                f"- **Rekomendasi Pemkot:** {row['rec_pemerintah']}\n"
                f"- **Rekomendasi UMKM:** {row['rec_umkm']}\n"
                f"- **Catatan Kehati-hatian:** {row['caution_notes']}"
            )

with tab_pois:
    with st.container(border=True):
        if filtered_pois.empty:
            st.info("Tidak ada POI yang cocok dengan kombinasi filter kecamatan dan kategori saat ini.")
        else:
            show_poi_cols = [
                "osm_uid",
                "name",
                "category_id",
                "matched_tag",
                "kecamatan",
                "addr_street",
                "brand",
                "opening_hours",
                "lat",
                "lon",
            ]
            st.dataframe(
                filtered_pois[show_poi_cols].rename(
                    columns={
                        "osm_uid": "ID OSM",
                        "name": "Nama Usaha",
                        "category_id": "Kategori",
                        "matched_tag": "Tag OSM",
                        "kecamatan": "Kecamatan",
                        "addr_street": "Jalan/Alamat",
                        "brand": "Merek",
                        "opening_hours": "Jam Buka",
                        "lat": "Lintang",
                        "lon": "Bujur",
                    }
                ),
                hide_index=True,
                width="stretch",
                alt="Daftar fasilitas komersial OpenStreetMap terfilter menurut kecamatan dan kategori",
            )
            st.download_button(
                label="Unduh daftar POI terfilter (CSV)",
                data=filtered_pois.to_csv(index=False).encode("utf-8"),
                file_name="salatiga_pois_osm_terfilter.csv",
                mime="text/csv",
                icon=":material/download:",
                key="map_download_pois_csv",
            )
