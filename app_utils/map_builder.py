"""
Modul pembangun peta geospasial interaktif Folium untuk aplikasi
SMART COMMERCIAL CITY ANALYTICS — SALATIGA.
"""

from __future__ import annotations

from typing import Any

import branca.colormap as cm
import folium
import pandas as pd

from app_utils.data_loader import CAT_LABELS_ID, DECISION_COLORS, DECISION_LABELS_ID

SALATIGA_CENTER = (-7.3305, 110.5020)

POI_CAT_COLORS = {
    "coffee_shop_cafe": "#e53e3e",        # Merah
    "restaurant_food": "#2f855a",         # Hijau
    "minimarket_supermarket": "#2b6cb0",  # Biru
    "shopping_mall": "#805ad5",           # Ungu
}


def build_salatiga_interactive_map(
    *,
    grid_geojson: dict[str, Any],
    boundary_geojson: dict[str, Any],
    kecamatan_geojson: dict[str, Any],
    pois_df: pd.DataFrame,
    selected_kec: list[str],
    layer_mode: str = "Kelas Keputusan Cerdas",
    show_pois: bool = True,
    show_kecamatan_boundaries: bool = True,
    include_slivers: bool = True,
    highlight_grid_id: str | None = None,
) -> folium.Map:
    """Membangun objek folium.Map interaktif Kota Salatiga berbasis data terverifikasi."""
    m = folium.Map(
        location=SALATIGA_CENTER,
        zoom_start=12,
        tiles="OpenStreetMap",
        control_scale=True,
    )
    folium.TileLayer(
        tiles="https://a.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",
        attr="&copy; OpenStreetMap contributors &copy; CARTO",
        name="Peta Dasar Terang (Positron)",
        show=False,
    ).add_to(m)

    # Saring fitur grid sesuai filter kecamatan dan sliver
    filtered_features = []
    for feat in grid_geojson.get("features", []):
        props = feat.get("properties", {})
        if props.get("kecamatan") not in selected_kec:
            continue
        if (not include_slivers) and bool(props.get("is_edge_sliver")):
            continue
        filtered_features.append(feat)

    filtered_fc = {"type": "FeatureCollection", "features": filtered_features}

    # Siapkan fungsi warna dan legenda sesuai lapisan terpilih
    colormap = None
    if layer_mode == "Kepadatan POI (unit/km²)":
        colormap = cm.linear.PuRd_09.scale(0, 48)
        colormap.caption = "Kepadatan POI Komersial OSM (unit/km²)"
    elif layer_mode == "Kepadatan Populasi 2025 (jiwa/km²)":
        colormap = cm.linear.YlOrRd_09.scale(0, 11500)
        colormap.caption = "Kepadatan Estimasi Populasi WorldPop 2025 (jiwa/km²)"
    elif layer_mode == "Rasio Terbangun (Built-up)":
        colormap = cm.linear.YlGnBu_09.scale(0.0, 0.27)
        colormap.caption = "Rasio Tapak Bangunan OSM (Built-up Ratio 0–0,27)"

    if colormap is not None:
        colormap.add_to(m)

    def style_grid(feature: dict[str, Any]) -> dict[str, Any]:
        props = feature.get("properties", {})
        is_hl = highlight_grid_id is not None and props.get("grid_id") == highlight_grid_id
        if layer_mode == "Kelas Keputusan Cerdas":
            fill = DECISION_COLORS.get(props.get("decision_class", ""), "#cbd5e0")
            opacity = 0.68 if props.get("decision_class") != "Low Commercial Activity" else 0.42
        elif layer_mode == "Kepadatan POI (unit/km²)":
            val = float(props.get("poi_density_per_km2") or 0.0)
            fill = colormap(min(val, 48.0)) if colormap else "#f7fafc"
            opacity = 0.72 if val > 0 else 0.28
        elif layer_mode == "Kepadatan Populasi 2025 (jiwa/km²)":
            val = float(props.get("pop_density_per_km2") or 0.0)
            fill = colormap(min(val, 11500.0)) if colormap else "#fff5f5"
            opacity = 0.65
        else:
            val = float(props.get("built_up_ratio") or 0.0)
            fill = colormap(min(val, 0.27)) if colormap else "#ebf8ff"
            opacity = 0.68 if val > 0 else 0.25

        return {
            "fillColor": fill,
            "color": "#111827" if is_hl else "#ffffff",
            "weight": 2.8 if is_hl else 0.55,
            "fillOpacity": 0.85 if is_hl else opacity,
        }

    # Layer Grid 500 m × 500 m
    if filtered_features:
        folium.GeoJson(
            filtered_fc,
            name=f"Grid 500 m ({layer_mode})",
            style_function=style_grid,
            highlight_function=lambda _: {"weight": 2.2, "color": "#1e293b", "fillOpacity": 0.82},
            tooltip=folium.GeoJsonTooltip(
                fields=[
                    "grid_id",
                    "kecamatan",
                    "decision_label_id",
                    "rule_id",
                    "poi_total_count",
                    "poi_density_per_km2",
                    "pop_est_2025",
                    "pop_density_per_km2",
                    "built_up_ratio",
                    "gmm_k4_label",
                ],
                aliases=[
                    "ID Grid:",
                    "Kecamatan:",
                    "Keputusan:",
                    "Kode Aturan:",
                    "Jumlah POI:",
                    "Kepadatan POI (/km²):",
                    "Est. Populasi 2025:",
                    "Kepadatan Pop. (/km²):",
                    "Rasio Terbangun:",
                    "Klaster GMM:",
                ],
                localize=True,
                sticky=False,
            ),
        ).add_to(m)

    # Layer Batas 4 Kecamatan (GADM v4.1)
    if show_kecamatan_boundaries:
        folium.GeoJson(
            kecamatan_geojson,
            name="Batas 4 Kecamatan (GADM v4.1)",
            style_function=lambda _: {
                "fillColor": "transparent",
                "color": "#1e293b",
                "weight": 1.6,
                "dashArray": "5, 5",
                "fillOpacity": 0.0,
            },
            tooltip=folium.GeoJsonTooltip(fields=["kecamatan"], aliases=["Kecamatan:"]),
        ).add_to(m)

    # Layer Batas Luar Kota Salatiga (OSM relation/9686812)
    folium.GeoJson(
        boundary_geojson,
        name="Batas Kota Salatiga (OSM)",
        style_function=lambda _: {
            "fillColor": "transparent",
            "color": "#0f172a",
            "weight": 2.3,
            "fillOpacity": 0.0,
        },
    ).add_to(m)

    # Layer Penanda POI Komersial OSM
    if show_pois and not pois_df.empty:
        poi_group = folium.FeatureGroup(name="POI Komersial Terpetakan (OSM)", show=True)
        for _, row in pois_df.iterrows():
            cat = str(row["category"])
            color = POI_CAT_COLORS.get(cat, "#334155")
            name_txt = str(row["name"]) if pd.notna(row["name"]) and str(row["name"]).strip() else "(Tanpa nama di OSM)"
            cat_id = CAT_LABELS_ID.get(cat, cat)
            tag_txt = str(row.get("matched_tag", "-"))
            kec_txt = str(row.get("kecamatan", "-"))
            addr_txt = str(row["addr_street"]) if pd.notna(row.get("addr_street")) else "Tidak tercatat di OSM"
            popup_html = (
                f"<div style='font-family:sans-serif;font-size:12px;min-width:190px;'>"
                f"<b>{name_txt}</b><br/>"
                f"Kategori: <b>{cat_id}</b><br/>"
                f"Tag OSM: <code>{tag_txt}</code><br/>"
                f"Kecamatan: {kec_txt}<br/>"
                f"Alamat: {addr_txt}<br/>"
                f"ID OSM: <code>{row['osm_uid']}</code>"
                f"</div>"
            )
            radius = 7 if cat == "shopping_mall" else 5
            folium.CircleMarker(
                location=[float(row["lat"]), float(row["lon"])],
                radius=radius,
                color="#ffffff",
                weight=1.2,
                fill=True,
                fill_color=color,
                fill_opacity=0.92,
                tooltip=f"{name_txt} ({cat_id})",
                popup=folium.Popup(popup_html, max_width=280),
            ).add_to(poi_group)
        poi_group.add_to(m)

    folium.LayerControl(collapsed=True).add_to(m)
    return m
