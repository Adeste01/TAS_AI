"""
Tahap 3 — Modul Pra-pemrosesan Spasial dan Pembuatan Dataset Grid 500 m × 500 m
Studi Kasus: Kota Salatiga, Jawa Tengah, Indonesia

Prinsip integritas:
- Data mentah di data/raw/ tidak pernah dimodifikasi.
- Proyeksi metrik analisis: EPSG:32749 (WGS 84 / UTM Zone 49S).
- Transfer populasi WorldPop 100 m ke grid 500 m menggunakan area-weighted
  pixel polygon overlay agar total populasi terkonservasi 100%.
- Seluruh pengecekan geometri, duplikasi, outlier, dan konservasi dicatat ke
  data/metadata/preprocessing_log.json.
"""

from __future__ import annotations

import json
import math
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask as rasterio_mask
from shapely import make_valid
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box
from shapely.ops import linemerge, polygonize, unary_union

CRS_WGS84 = "EPSG:4326"
CRS_UTM49S = "EPSG:32749"
GRID_SIZE_M = 500.0
FULL_CELL_AREA_KM2 = (GRID_SIZE_M * GRID_SIZE_M) / 1_000_000.0  # 0.25 km²
EDGE_SLIVER_MIN_FRACTION = 0.10  # < 10% (0.025 km²) ditandai is_edge_sliver
MIN_POP_FOR_RATIO = 50.0  # ambang minimum populasi untuk menghitung poi_per_1000_pop

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
METADATA_DIR = Path("data/metadata")


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def load_osm_salatiga_boundary() -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    raw_path = RAW_DIR / "osm" / "salatiga_boundary_osm_raw.json"
    data = json.loads(raw_path.read_text(encoding="utf-8"))
    elements = data.get("elements", [])
    if not elements:
        raise ValueError("Data batas OSM Salatiga kosong.")

    rel = elements[0]
    outer_lines = []
    inner_lines = []
    for member in rel.get("members", []):
        if member.get("type") == "way" and member.get("geometry"):
            coords = [(pt["lon"], pt["lat"]) for pt in member["geometry"]]
            if len(coords) >= 2:
                ls = LineString(coords)
                if member.get("role") == "inner":
                    inner_lines.append(ls)
                else:
                    outer_lines.append(ls)

    outer_polys = list(polygonize(linemerge(outer_lines)))
    if not outer_polys:
        outer_polys = list(polygonize(outer_lines))
    if not outer_polys:
        raise ValueError("Gagal merekonstruksi poligon batas Kota Salatiga dari relation OSM.")

    boundary_geom = unary_union(outer_polys)
    if inner_lines:
        inner_polys = list(polygonize(inner_lines))
        if inner_polys:
            boundary_geom = boundary_geom.difference(unary_union(inner_polys))
    boundary_geom = make_valid(boundary_geom)

    gdf_wgs = gpd.GeoDataFrame(
        [
            {
                "osm_relation_id": rel["id"],
                "name": rel.get("tags", {}).get("name", "Salatiga"),
                "admin_level": rel.get("tags", {}).get("admin_level", "5"),
                "wikidata": rel.get("tags", {}).get("wikidata", "Q11021"),
            }
        ],
        geometry=[boundary_geom],
        crs=CRS_WGS84,
    )
    gdf_utm = gdf_wgs.to_crs(CRS_UTM49S)
    area_km2 = float(gdf_utm.geometry.area.iloc[0] / 1_000_000.0)
    info = {
        "source_file": str(raw_path),
        "osm_relation_id": rel["id"],
        "osm3s_timestamp": data.get("osm3s", {}).get("timestamp_osm_base"),
        "is_valid": bool(gdf_utm.geometry.is_valid.all()),
        "area_km2_utm49s": round(area_km2, 4),
        "bounds_wgs84": [round(x, 6) for x in gdf_wgs.total_bounds.tolist()],
    }
    return gdf_utm, info


def load_gadm_kecamatan(salatiga_utm: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    zip_path = RAW_DIR / "gadm" / "gadm41_IDN_3.json.zip"
    with zipfile.ZipFile(zip_path, "r") as zf:
        json_names = [n for n in zf.namelist() if n.endswith(".json") or n.endswith(".geojson")]
        if not json_names:
            raise ValueError("Tidak ditemukan file JSON/GeoJSON di dalam arsip GADM.")
        raw_geojson = json.loads(zf.read(json_names[0]).decode("utf-8"))

    matched_features = []
    for feat in raw_geojson.get("features", []):
        props = feat.get("properties", {})
        name2 = str(props.get("NAME_2", "")).strip().lower()
        name1 = str(props.get("NAME_1", "")).strip().lower()
        if "salatiga" in name2 and ("jawa" in name1 or "central" in name1):
            matched_features.append(feat)

    if not matched_features:
        raise ValueError("Poligon kecamatan Kota Salatiga tidak ditemukan di GADM v4.1 ADM3.")

    gdf_wgs = gpd.GeoDataFrame.from_features(matched_features, crs=CRS_WGS84)
    gdf_wgs["geometry"] = gdf_wgs["geometry"].apply(make_valid)
    gdf_utm = gdf_wgs.to_crs(CRS_UTM49S).copy()
    gdf_utm["kecamatan"] = gdf_utm["NAME_3"].astype(str).str.strip()
    gdf_utm["gadm_area_km2"] = gdf_utm.geometry.area / 1_000_000.0

    # Validasi overlay GADM vs OSM boundary
    gadm_union = unary_union(gdf_utm.geometry)
    osm_geom = salatiga_utm.geometry.iloc[0]
    inter_area = gadm_union.intersection(osm_geom).area / 1_000_000.0
    union_area = gadm_union.union(osm_geom).area / 1_000_000.0
    iou = inter_area / union_area if union_area > 0 else 0.0

    keep_cols = [c for c in ["GID_3", "NAME_1", "NAME_2", "kecamatan", "gadm_area_km2", "geometry"] if c in gdf_utm.columns]
    gdf_utm = gdf_utm[keep_cols].sort_values("kecamatan").reset_index(drop=True)

    info = {
        "source_file": str(zip_path),
        "kecamatan_count": int(len(gdf_utm)),
        "kecamatan_names": gdf_utm["kecamatan"].tolist(),
        "gadm_total_area_km2": round(float(gdf_utm["gadm_area_km2"].sum()), 4),
        "osm_total_area_km2": round(float(osm_geom.area / 1_000_000.0), 4),
        "osm_gadm_intersection_km2": round(float(inter_area), 4),
        "osm_gadm_iou": round(float(iou), 4),
        "per_kecamatan_gadm_area_km2": {
            row["kecamatan"]: round(float(row["gadm_area_km2"]), 4) for _, row in gdf_utm.iterrows()
        },
        "all_valid_geometries": bool(gdf_utm.geometry.is_valid.all()),
    }
    return gdf_utm, info


def classify_poi(tags: dict[str, Any]) -> tuple[str | None, str | None]:
    amenity = tags.get("amenity")
    shop = tags.get("shop")
    matched = []
    if amenity == "cafe":
        matched.append(("coffee_shop_cafe", "amenity=cafe"))
    if shop == "coffee":
        matched.append(("coffee_shop_cafe", "shop=coffee"))
    if amenity in {"restaurant", "fast_food", "food_court"}:
        matched.append(("restaurant_food", f"amenity={amenity}"))
    if shop in {"convenience", "supermarket"}:
        matched.append(("minimarket_supermarket", f"shop={shop}"))
    if shop == "mall":
        matched.append(("shopping_mall", "shop=mall"))

    if not matched:
        return None, None
    # Ambil kategori unik pertama (sudah diverifikasi 0 multi-category overlap pada audit)
    cats = list(dict.fromkeys(m[0] for m in matched))
    tag_str = ";".join(m[1] for m in matched)
    return cats[0], tag_str


def process_pois(
    salatiga_utm: gpd.GeoDataFrame, kecamatan_utm: gpd.GeoDataFrame
) -> tuple[gpd.GeoDataFrame, pd.DataFrame, dict[str, Any]]:
    raw_path = RAW_DIR / "osm" / "salatiga_pois_osm_raw.json"
    data = json.loads(raw_path.read_text(encoding="utf-8"))
    elements = data.get("elements", [])

    # Deduplikasi berdasarkan (osm_type, osm_id)
    unique_elems = {}
    dup_osmid_count = 0
    for el in elements:
        key = (el["type"], el["id"])
        if key in unique_elems:
            dup_osmid_count += 1
        else:
            unique_elems[key] = el

    primary_rows = []
    supplementary_rows = []
    dropped_missing_coord = 0

    for (etype, eid), el in unique_elems.items():
        tags = el.get("tags", {})
        lat = el.get("lat") if etype == "node" else el.get("center", {}).get("lat")
        lon = el.get("lon") if etype == "node" else el.get("center", {}).get("lon")
        if lat is None or lon is None:
            dropped_missing_coord += 1
            continue

        cat, matched_tag = classify_poi(tags)
        if cat:
            primary_rows.append(
                {
                    "osm_uid": f"{etype}/{eid}",
                    "osm_type": etype,
                    "osm_id": int(eid),
                    "name": tags.get("name"),
                    "category": cat,
                    "matched_tag": matched_tag,
                    "amenity": tags.get("amenity"),
                    "shop": tags.get("shop"),
                    "brand": tags.get("brand"),
                    "opening_hours": tags.get("opening_hours"),
                    "addr_street": tags.get("addr:street"),
                    "lat": float(lat),
                    "lon": float(lon),
                }
            )
        else:
            supplementary_rows.append(
                {
                    "osm_uid": f"{etype}/{eid}",
                    "osm_type": etype,
                    "osm_id": int(eid),
                    "name": tags.get("name"),
                    "amenity": tags.get("amenity"),
                    "shop": tags.get("shop"),
                    "lat": float(lat),
                    "lon": float(lon),
                }
            )

    df_prim = pd.DataFrame(primary_rows)
    df_supp = pd.DataFrame(supplementary_rows)

    # Cek kedekatan spasial (node vs way kategori sama <= 30m) & koordinat identik (< 1m)
    near_flags = [False] * len(df_prim)
    near_pairs = []
    exact_coord_dups = []
    for i in range(len(df_prim)):
        for j in range(i + 1, len(df_prim)):
            if abs(df_prim.at[i, "lat"] - df_prim.at[j, "lat"]) > 0.001 or abs(df_prim.at[i, "lon"] - df_prim.at[j, "lon"]) > 0.001:
                continue
            d = haversine_m(df_prim.at[i, "lat"], df_prim.at[i, "lon"], df_prim.at[j, "lat"], df_prim.at[j, "lon"])
            if d < 1.0:
                exact_coord_dups.append({"a": df_prim.at[i, "osm_uid"], "b": df_prim.at[j, "osm_uid"], "dist_m": round(d, 2)})
            if d <= 30.0 and df_prim.at[i, "osm_type"] != df_prim.at[j, "osm_type"] and df_prim.at[i, "category"] == df_prim.at[j, "category"]:
                near_flags[i] = True
                near_flags[j] = True
                near_pairs.append(
                    {
                        "a": f"{df_prim.at[i, 'osm_uid']} ({df_prim.at[i, 'name']})",
                        "b": f"{df_prim.at[j, 'osm_uid']} ({df_prim.at[j, 'name']})",
                        "category": df_prim.at[i, "category"],
                        "dist_m": round(d, 2),
                    }
                )
    df_prim["near_same_cat_flag"] = near_flags
    df_prim["is_name_missing"] = df_prim["name"].isna() | (df_prim["name"].astype(str).str.strip() == "")

    gdf_wgs = gpd.GeoDataFrame(
        df_prim,
        geometry=[Point(xy) for xy in zip(df_prim["lon"], df_prim["lat"])],
        crs=CRS_WGS84,
    )
    gdf_utm = gdf_wgs.to_crs(CRS_UTM49S)

    # Validasi berada di dalam poligon Kota Salatiga (OSM)
    salatiga_geom = salatiga_utm.geometry.iloc[0]
    inside_mask = gdf_utm.geometry.intersects(salatiga_geom)
    outside_count = int((~inside_mask).sum())
    gdf_utm = gdf_utm[inside_mask].copy().reset_index(drop=True)

    # Atribusi kecamatan (spatial join + fallback terdekat bila tepat di garis tepi GADM)
    joined = gpd.sjoin(gdf_utm, kecamatan_utm[["kecamatan", "geometry"]], how="left", predicate="intersects")
    joined = joined.drop_duplicates(subset=["osm_uid"]).drop(columns=["index_right"], errors="ignore").reset_index(drop=True)

    missing_kec_idx = joined[joined["kecamatan"].isna()].index
    fallback_kec_count = len(missing_kec_idx)
    for idx in missing_kec_idx:
        pt = joined.at[idx, "geometry"]
        dists = kecamatan_utm.geometry.distance(pt)
        joined.at[idx, "kecamatan"] = kecamatan_utm.loc[dists.idxmin(), "kecamatan"]

    info = {
        "source_file": str(raw_path),
        "osm3s_timestamp": data.get("osm3s", {}).get("timestamp_osm_base"),
        "raw_elements_total": len(elements),
        "duplicate_osmid_removed": dup_osmid_count,
        "dropped_missing_coord": dropped_missing_coord,
        "primary_pois_before_boundary_check": len(df_prim),
        "outside_salatiga_boundary_removed": outside_count,
        "clean_primary_pois_total": int(len(joined)),
        "supplementary_audit_objects_total": int(len(df_supp)),
        "by_category": joined["category"].value_counts().to_dict(),
        "by_kecamatan": joined["kecamatan"].value_counts().to_dict(),
        "missing_name_count": int(joined["is_name_missing"].sum()),
        "exact_coord_dups_lt_1m": exact_coord_dups,
        "near_node_way_same_cat_le_30m": near_pairs,
        "kecamatan_nearest_fallback_count": int(fallback_kec_count),
    }
    return joined, df_supp, info


def process_buildings(salatiga_utm: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    raw_path = RAW_DIR / "osm" / "salatiga_buildings_osm_raw.json"
    data = json.loads(raw_path.read_text(encoding="utf-8"))
    elements = data.get("elements", [])

    rows = []
    invalid_raw = 0
    skipped_unclosed = 0

    for el in elements:
        etype = el["type"]
        eid = el["id"]
        tags = el.get("tags", {})
        geom = None

        if etype == "way":
            pts = el.get("geometry", [])
            if len(pts) >= 4:
                coords = [(p["lon"], p["lat"]) for p in pts]
                if coords[0] != coords[-1]:
                    coords.append(coords[0])
                geom = Polygon(coords)
            else:
                skipped_unclosed += 1
                continue
        elif etype == "relation":
            outer_lines = []
            inner_lines = []
            for m in el.get("members", []):
                if m.get("type") == "way" and m.get("geometry"):
                    c = [(p["lon"], p["lat"]) for p in m["geometry"]]
                    if len(c) >= 2:
                        (inner_lines if m.get("role") == "inner" else outer_lines).append(LineString(c))
            out_p = list(polygonize(outer_lines))
            if out_p:
                geom = unary_union(out_p)
                if inner_lines:
                    in_p = list(polygonize(inner_lines))
                    if in_p:
                        geom = geom.difference(unary_union(in_p))
            else:
                skipped_unclosed += 1
                continue

        if geom is None or geom.is_empty:
            skipped_unclosed += 1
            continue
        if not geom.is_valid:
            invalid_raw += 1
            geom = make_valid(geom)
        if geom.is_empty:
            skipped_unclosed += 1
            continue

        rows.append(
            {
                "osm_uid": f"{etype}/{eid}",
                "building_type": tags.get("building", "yes"),
                "geometry": geom,
            }
        )

    gdf_wgs = gpd.GeoDataFrame(rows, crs=CRS_WGS84).drop_duplicates(subset=["osm_uid"])
    gdf_utm = gdf_wgs.to_crs(CRS_UTM49S)
    gdf_utm["geometry"] = gdf_utm["geometry"].apply(make_valid)

    # Clip ke batas Kota Salatiga
    salatiga_geom = salatiga_utm.geometry.iloc[0]
    gdf_utm = gdf_utm[gdf_utm.geometry.intersects(salatiga_geom)].copy()
    gdf_utm["geometry"] = gdf_utm.geometry.intersection(salatiga_geom)
    gdf_utm = gdf_utm[~gdf_utm.geometry.is_empty].copy()
    gdf_utm["area_m2"] = gdf_utm.geometry.area
    # Hapus hasil irisan garis/titik (area = 0)
    gdf_utm = gdf_utm[gdf_utm["area_m2"] > 0.5].copy().reset_index(drop=True)

    info = {
        "source_file": str(raw_path),
        "raw_elements_total": len(elements),
        "invalid_geometries_repaired": invalid_raw,
        "skipped_unclosed_or_empty": skipped_unclosed,
        "clean_buildings_count": int(len(gdf_utm)),
        "total_building_footprint_area_m2": round(float(gdf_utm["area_m2"].sum()), 2),
        "total_building_footprint_area_km2": round(float(gdf_utm["area_m2"].sum() / 1_000_000.0), 4),
        "median_building_area_m2": round(float(gdf_utm["area_m2"].median()), 2),
        "all_valid_geometries": bool(gdf_utm.geometry.is_valid.all()),
    }
    return gdf_utm, info


def process_roads(salatiga_utm: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    raw_path = RAW_DIR / "osm" / "salatiga_roads_osm_raw.json"
    data = json.loads(raw_path.read_text(encoding="utf-8"))
    elements = data.get("elements", [])

    rows = []
    skipped = 0
    for el in elements:
        if el.get("type") != "way":
            continue
        pts = el.get("geometry", [])
        if len(pts) < 2:
            skipped += 1
            continue
        coords = [(p["lon"], p["lat"]) for p in pts]
        rows.append(
            {
                "osm_uid": f"way/{el['id']}",
                "highway": el.get("tags", {}).get("highway", "unknown"),
                "geometry": LineString(coords),
            }
        )

    gdf_wgs = gpd.GeoDataFrame(rows, crs=CRS_WGS84).drop_duplicates(subset=["osm_uid"])
    gdf_utm = gdf_wgs.to_crs(CRS_UTM49S)
    salatiga_geom = salatiga_utm.geometry.iloc[0]
    gdf_utm = gdf_utm[gdf_utm.geometry.intersects(salatiga_geom)].copy()
    gdf_utm["geometry"] = gdf_utm.geometry.intersection(salatiga_geom)
    gdf_utm = gdf_utm[~gdf_utm.geometry.is_empty].copy()
    gdf_utm["length_m"] = gdf_utm.geometry.length
    gdf_utm = gdf_utm[gdf_utm["length_m"] > 0.1].copy().reset_index(drop=True)

    info = {
        "source_file": str(raw_path),
        "raw_elements_total": len(elements),
        "skipped_short_or_invalid": skipped,
        "clean_road_segments_count": int(len(gdf_utm)),
        "total_road_length_km": round(float(gdf_utm["length_m"].sum() / 1000.0), 3),
    }
    return gdf_utm, info


def extract_worldpop_pixels(
    salatiga_utm: gpd.GeoDataFrame, kecamatan_utm: gpd.GeoDataFrame
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    raw_tif = RAW_DIR / "worldpop" / "idn_pop_2025_CN_100m_R2025A_v1.tif"
    clipped_tif = PROCESSED_DIR / "worldpop_2025_salatiga_wgs84.tif"
    salatiga_wgs = salatiga_utm.to_crs(CRS_WGS84)

    with rasterio.open(raw_tif) as src:
        nodata = src.nodata
        # Clip menggunakan poligon Salatiga (all_touched=True agar piksel tepi masuk untuk pemotongan proporsional presisi)
        out_img, out_transform = rasterio_mask(
            src,
            [salatiga_wgs.geometry.iloc[0].__geo_interface__],
            crop=True,
            all_touched=True,
            filled=True,
        )
        out_meta = src.meta.copy()
        out_meta.update(
            {
                "driver": "GTiff",
                "height": out_img.shape[1],
                "width": out_img.shape[2],
                "transform": out_transform,
                "compress": "lzw",
            }
        )
        clipped_tif.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(clipped_tif, "w", **out_meta) as dst:
            dst.write(out_img)

        band = out_img[0]
        rows_pix = []
        valid_pixels = 0
        nodata_pixels = 0
        nrows, ncols = band.shape

        for r in range(nrows):
            for c in range(ncols):
                val = float(band[r, c])
                if np.isnan(val) or (nodata is not None and math.isclose(val, float(nodata), rel_tol=1e-5)) or val < 0:
                    nodata_pixels += 1
                    continue
                valid_pixels += 1
                x0, y0 = out_transform * (c, r)
                x1, y1 = out_transform * (c + 1, r + 1)
                poly = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
                rows_pix.append({"pop_pixel_raw": val, "geometry": poly})

    pix_wgs = gpd.GeoDataFrame(rows_pix, crs=CRS_WGS84)
    pix_utm = pix_wgs.to_crs(CRS_UTM49S)
    pix_utm["orig_pixel_area_m2"] = pix_utm.geometry.area

    # Potong persis terhadap batas Kota Salatiga dengan alokasi proporsional luas (population conservation!)
    salatiga_geom = salatiga_utm.geometry.iloc[0]
    pix_utm = pix_utm[pix_utm.geometry.intersects(salatiga_geom)].copy()
    pix_utm["geometry"] = pix_utm.geometry.intersection(salatiga_geom)
    pix_utm = pix_utm[~pix_utm.geometry.is_empty].copy()
    pix_utm["clipped_area_m2"] = pix_utm.geometry.area
    pix_utm["pop_in_salatiga"] = pix_utm["pop_pixel_raw"] * (pix_utm["clipped_area_m2"] / pix_utm["orig_pixel_area_m2"])
    pix_utm = pix_utm[pix_utm["clipped_area_m2"] > 0.01].copy().reset_index(drop=True)

    total_pop_salatiga = float(pix_utm["pop_in_salatiga"].sum())

    # Hitung juga estimasi WorldPop 2025 per 4 kecamatan GADM untuk validasi silang BPS
    kec_pop = {}
    for _, krow in kecamatan_utm.iterrows():
        kgeom = krow.geometry
        sub = pix_utm[pix_utm.geometry.intersects(kgeom)].copy()
        if sub.empty:
            kec_pop[krow["kecamatan"]] = 0.0
            continue
        inter_a = sub.geometry.intersection(kgeom).area
        k_val = float((sub["pop_in_salatiga"] * (inter_a / sub["clipped_area_m2"])).sum())
        kec_pop[krow["kecamatan"]] = round(k_val, 1)

    info = {
        "source_file": str(raw_tif),
        "clipped_file": str(clipped_tif),
        "clipped_shape_px": [int(nrows), int(ncols)],
        "valid_inhabited_pixels_in_bbox": int(valid_pixels),
        "nodata_or_uninhabited_pixels_in_bbox": int(nodata_pixels),
        "pixels_intersecting_salatiga": int(len(pix_utm)),
        "total_pop_est_2025_salatiga": round(total_pop_salatiga, 2),
        "pop_est_2025_by_kecamatan_gadm": kec_pop,
        "bps_disdukcapil_reference_range": "200.716 - 205.821 jiwa (referensi agregat resmi Kota Salatiga)",
    }
    return pix_utm, info


def build_spatial_grid(
    salatiga_utm: gpd.GeoDataFrame,
    kecamatan_utm: gpd.GeoDataFrame,
    pois_utm: gpd.GeoDataFrame,
    buildings_utm: gpd.GeoDataFrame,
    roads_utm: gpd.GeoDataFrame,
    pop_pix_utm: gpd.GeoDataFrame,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    salatiga_geom = salatiga_utm.geometry.iloc[0]
    minx, miny, maxx, maxy = salatiga_geom.bounds

    # Selaraskan origin grid pada kelipatan eksak 500 m UTM untuk reproduksibilitas penuh
    x_start = math.floor(minx / GRID_SIZE_M) * GRID_SIZE_M
    y_start = math.floor(miny / GRID_SIZE_M) * GRID_SIZE_M
    x_end = math.ceil(maxx / GRID_SIZE_M) * GRID_SIZE_M
    y_end = math.ceil(maxy / GRID_SIZE_M) * GRID_SIZE_M

    xs = np.arange(x_start, x_end, GRID_SIZE_M)
    ys = np.arange(y_start, y_end, GRID_SIZE_M)

    cells = []
    for r_idx, y in enumerate(ys, start=1):
        for c_idx, x in enumerate(xs, start=1):
            cell_box = box(x, y, x + GRID_SIZE_M, y + GRID_SIZE_M)
            if not cell_box.intersects(salatiga_geom):
                continue
            clipped = cell_box.intersection(salatiga_geom)
            if clipped.is_empty or clipped.area < 1.0:
                continue
            clipped = make_valid(clipped)
            cells.append(
                {
                    "grid_id": f"SLTG_R{r_idx:02d}_C{c_idx:02d}",
                    "grid_row": r_idx,
                    "grid_col": c_idx,
                    "geometry": clipped,
                }
            )

    grid = gpd.GeoDataFrame(cells, crs=CRS_UTM49S).reset_index(drop=True)
    grid["area_km2"] = grid.geometry.area / 1_000_000.0
    grid["area_fraction"] = grid["area_km2"] / FULL_CELL_AREA_KM2
    grid["is_edge_sliver"] = grid["area_fraction"] < EDGE_SLIVER_MIN_FRACTION

    # Sentroid WGS84 untuk visualisasi peta
    centroids_wgs = grid.geometry.centroid.to_crs(CRS_WGS84)
    grid["centroid_lat"] = centroids_wgs.y.round(6)
    grid["centroid_lon"] = centroids_wgs.x.round(6)

    # 1. Atribusi kecamatan dominan (largest area overlap dengan GADM v4.1 ADM3)
    dom_kec = []
    dom_ratio = []
    for _, row in grid.iterrows():
        g = row.geometry
        best_k = None
        best_a = -1.0
        for _, krow in kecamatan_utm.iterrows():
            if g.intersects(krow.geometry):
                ia = g.intersection(krow.geometry).area
                if ia > best_a:
                    best_a = ia
                    best_k = krow["kecamatan"]
        if best_k is None:
            dists = kecamatan_utm.geometry.distance(g.centroid)
            best_k = kecamatan_utm.loc[dists.idxmin(), "kecamatan"]
            best_a = 0.0
        dom_kec.append(best_k)
        dom_ratio.append(round(best_a / g.area, 4) if g.area > 0 else 0.0)
    grid["kecamatan"] = dom_kec
    grid["kecamatan_overlap_ratio"] = dom_ratio

    # 2. Agregasi POI komersial ke grid (gunakan sjoin within/intersects + deduplikasi uid agar 1 POI = tepat 1 grid)
    poi_join = gpd.sjoin(pois_utm[["osm_uid", "category", "geometry"]], grid[["grid_id", "geometry"]], how="left", predicate="intersects")
    poi_join = poi_join.drop_duplicates(subset=["osm_uid"]).reset_index(drop=True)

    # Jika ada POI di luar sedikit karena presisi tepi, assign ke grid terdekat
    unmatched_pois = poi_join[poi_join["grid_id"].isna()]
    for idx in unmatched_pois.index:
        pt = poi_join.at[idx, "geometry"]
        dists = grid.geometry.distance(pt)
        poi_join.at[idx, "grid_id"] = grid.loc[dists.idxmin(), "grid_id"]

    poi_pivot = poi_join.pivot_table(index="grid_id", columns="category", values="osm_uid", aggfunc="count", fill_value=0)
    cat_map = {
        "coffee_shop_cafe": "poi_cafe_count",
        "restaurant_food": "poi_restaurant_count",
        "minimarket_supermarket": "poi_retail_count",
        "shopping_mall": "poi_mall_count",
    }
    for src_cat, col_name in cat_map.items():
        grid[col_name] = grid["grid_id"].map(poi_pivot[src_cat] if src_cat in poi_pivot.columns else {}).fillna(0).astype(int)

    grid["poi_total_count"] = (
        grid["poi_cafe_count"] + grid["poi_restaurant_count"] + grid["poi_retail_count"] + grid["poi_mall_count"]
    )
    grid["poi_category_diversity"] = (
        (grid["poi_cafe_count"] > 0).astype(int)
        + (grid["poi_restaurant_count"] > 0).astype(int)
        + (grid["poi_retail_count"] > 0).astype(int)
        + (grid["poi_mall_count"] > 0).astype(int)
    )

    # 3. Agregasi populasi WorldPop 2025 (area-weighted overlay — population conservation 100%)
    pop_overlay = gpd.overlay(
        grid[["grid_id", "geometry"]],
        pop_pix_utm[["pop_in_salatiga", "clipped_area_m2", "geometry"]],
        how="intersection",
        keep_geom_type=False,
    )
    pop_overlay["piece_area_m2"] = pop_overlay.geometry.area
    pop_overlay["pop_alloc"] = pop_overlay["pop_in_salatiga"] * (pop_overlay["piece_area_m2"] / pop_overlay["clipped_area_m2"])
    pop_by_grid = pop_overlay.groupby("grid_id")["pop_alloc"].sum()
    grid["pop_est_2025"] = grid["grid_id"].map(pop_by_grid).fillna(0.0).round(2)

    # 4. Agregasi bangunan OSM (jumlah berdasar sentroid + luas tapak presisi berdasar overlay)
    bldg_centroids = gpd.GeoDataFrame(
        {"osm_uid": buildings_utm["osm_uid"]},
        geometry=buildings_utm.geometry.centroid,
        crs=CRS_UTM49S,
    )
    bldg_cnt_join = gpd.sjoin(bldg_centroids, grid[["grid_id", "geometry"]], how="left", predicate="intersects")
    bldg_cnt_join = bldg_cnt_join.drop_duplicates(subset=["osm_uid"])
    bldg_counts = bldg_cnt_join.groupby("grid_id")["osm_uid"].count()
    grid["building_count"] = grid["grid_id"].map(bldg_counts).fillna(0).astype(int)

    # Untuk luas tapak bangunan per grid: union dahulu per bangunan tidak wajib kecuali overlap; cek & cap rasio
    bldg_overlay = gpd.overlay(
        grid[["grid_id", "geometry"]],
        buildings_utm[["osm_uid", "geometry"]],
        how="intersection",
        keep_geom_type=False,
    )
    bldg_overlay["bldg_piece_m2"] = bldg_overlay.geometry.area
    bldg_area_by_grid = bldg_overlay.groupby("grid_id")["bldg_piece_m2"].sum()
    grid["building_area_m2"] = grid["grid_id"].map(bldg_area_by_grid).fillna(0.0).round(2)

    # 5. Agregasi panjang jalan OSM per grid
    road_overlay = gpd.overlay(
        grid[["grid_id", "geometry"]],
        roads_utm[["osm_uid", "geometry"]],
        how="intersection",
        keep_geom_type=False,
    )
    road_overlay["road_piece_m"] = road_overlay.geometry.length
    road_len_by_grid = road_overlay.groupby("grid_id")["road_piece_m"].sum()
    grid["road_length_m"] = grid["grid_id"].map(road_len_by_grid).fillna(0.0).round(2)

    # 6. Rekayasa fitur kepadatan & rasio
    grid["poi_density_per_km2"] = (grid["poi_total_count"] / grid["area_km2"]).round(4)
    grid["cafe_density_per_km2"] = (grid["poi_cafe_count"] / grid["area_km2"]).round(4)
    grid["restaurant_density_per_km2"] = (grid["poi_restaurant_count"] / grid["area_km2"]).round(4)
    grid["retail_density_per_km2"] = (grid["poi_retail_count"] / grid["area_km2"]).round(4)
    grid["mall_density_per_km2"] = (grid["poi_mall_count"] / grid["area_km2"]).round(4)
    grid["pop_density_per_km2"] = (grid["pop_est_2025"] / grid["area_km2"]).round(2)
    grid["building_density_per_km2"] = (grid["building_count"] / grid["area_km2"]).round(2)

    raw_built_ratio = grid["building_area_m2"] / (grid["area_km2"] * 1_000_000.0)
    over_one_count = int((raw_built_ratio > 1.0).sum())
    grid["built_up_ratio"] = raw_built_ratio.clip(0.0, 1.0).round(6)
    grid["road_density_km_per_km2"] = ((grid["road_length_m"] / 1000.0) / grid["area_km2"]).round(4)

    grid["poi_per_1000_pop"] = np.where(
        grid["pop_est_2025"] >= MIN_POP_FOR_RATIO,
        ((grid["poi_total_count"] / grid["pop_est_2025"]) * 1000.0).round(4),
        np.nan,
    )

    # 7. Deteksi outlier statistik pada sel valid (non-sliver) menggunakan metode IQR (1.5*IQR)
    valid_df = grid[~grid["is_edge_sliver"]].copy()
    outlier_summary = {}
    for feat in [
        "poi_density_per_km2",
        "pop_density_per_km2",
        "building_density_per_km2",
        "built_up_ratio",
        "road_density_km_per_km2",
    ]:
        q1 = float(valid_df[feat].quantile(0.25))
        q3 = float(valid_df[feat].quantile(0.75))
        iqr = q3 - q1
        upper = q3 + 1.5 * iqr
        lower = max(0.0, q1 - 1.5 * iqr)
        n_high = int((valid_df[feat] > upper).sum())
        outlier_summary[feat] = {
            "q1": round(q1, 4),
            "median": round(float(valid_df[feat].median()), 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "upper_fence_iqr": round(upper, 4),
            "high_outlier_count": n_high,
            "max_value": round(float(valid_df[feat].max()), 4),
        }

    # 8. Validasi Invarian Konservasi & Integritas
    validations = {
        "grid_total_cells": int(len(grid)),
        "grid_valid_non_sliver_cells": int((~grid["is_edge_sliver"]).sum()),
        "grid_edge_sliver_cells": int(grid["is_edge_sliver"].sum()),
        "grid_unique_ids_ok": bool(grid["grid_id"].is_unique),
        "grid_all_valid_geometries": bool(grid.geometry.is_valid.all()),
        "area_sum_grid_km2": round(float(grid["area_km2"].sum()), 4),
        "area_boundary_km2": round(float(salatiga_geom.area / 1_000_000.0), 4),
        "area_conservation_diff_km2": round(abs(float(grid["area_km2"].sum()) - float(salatiga_geom.area / 1_000_000.0)), 6),
        "poi_sum_grid": int(grid["poi_total_count"].sum()),
        "poi_clean_total": int(len(pois_utm)),
        "poi_conservation_exact": bool(int(grid["poi_total_count"].sum()) == int(len(pois_utm))),
        "poi_in_edge_slivers": int(grid.loc[grid["is_edge_sliver"], "poi_total_count"].sum()),
        "pop_sum_grid": round(float(grid["pop_est_2025"].sum()), 2),
        "pop_clipped_pixels_total": round(float(pop_pix_utm["pop_in_salatiga"].sum()), 2),
        "pop_conservation_diff": round(abs(float(grid["pop_est_2025"].sum()) - float(pop_pix_utm["pop_in_salatiga"].sum())), 3),
        "pop_in_edge_slivers": round(float(grid.loc[grid["is_edge_sliver"], "pop_est_2025"].sum()), 2),
        "built_up_ratio_over_1_capped_count": over_one_count,
        "valid_cells_with_poi_gt_0": int((valid_df["poi_total_count"] > 0).sum()),
        "valid_cells_with_poi_eq_0": int((valid_df["poi_total_count"] == 0).sum()),
        "valid_cells_by_kecamatan": valid_df["kecamatan"].value_counts().to_dict(),
        "poi_by_kecamatan_from_grid": grid.groupby("kecamatan")["poi_total_count"].sum().to_dict(),
        "pop_by_kecamatan_from_grid": grid.groupby("kecamatan")["pop_est_2025"].sum().round(1).to_dict(),
        "missing_values_per_column": {c: int(grid[c].isna().sum()) for c in grid.columns if c != "geometry"},
        "outlier_diagnostics_valid_cells": outlier_summary,
    }
    return grid, validations


def run_preprocessing_pipeline() -> dict[str, Any]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    log_data: dict[str, Any] = {
        "pipeline": "Stage 3 - Spatial Preprocessing & Grid Generation",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "parameters": {
            "crs_source": CRS_WGS84,
            "crs_metric": CRS_UTM49S,
            "grid_size_m": GRID_SIZE_M,
            "full_cell_area_km2": FULL_CELL_AREA_KM2,
            "edge_sliver_min_fraction": EDGE_SLIVER_MIN_FRACTION,
            "min_pop_for_ratio": MIN_POP_FOR_RATIO,
        },
    }

    log("1/6 Memuat dan memvalidasi batas administratif Kota Salatiga (OSM)...")
    salatiga_utm, b_info = load_osm_salatiga_boundary()
    log_data["salatiga_boundary"] = b_info

    log("2/6 Memuat dan memvalidasi batas 4 kecamatan (GADM v4.1 ADM3)...")
    kecamatan_utm, k_info = load_gadm_kecamatan(salatiga_utm)
    log_data["kecamatan_boundaries"] = k_info

    log("3/6 Membersihkan dan memvalidasi POI komersial OSM...")
    pois_utm, supp_df, p_info = process_pois(salatiga_utm, kecamatan_utm)
    log_data["pois"] = p_info

    log("4/6 Memproses jejak bangunan dan jaringan jalan OSM...")
    buildings_utm, bldg_info = process_buildings(salatiga_utm)
    roads_utm, road_info = process_roads(salatiga_utm)
    log_data["buildings"] = bldg_info
    log_data["roads"] = road_info

    log("5/6 Memotong raster WorldPop 2025 (100m) dan menyiapkan poligon piksel konservatif...")
    pop_pix_utm, wp_info = extract_worldpop_pixels(salatiga_utm, kecamatan_utm)
    log_data["worldpop_2025"] = wp_info

    log("6/6 Membangun grid 500 m × 500 m, mengagregasi fitur, dan memvalidasi konservasi...")
    grid_utm, grid_val = build_spatial_grid(salatiga_utm, kecamatan_utm, pois_utm, buildings_utm, roads_utm, pop_pix_utm)
    log_data["grid_validation"] = grid_val

    # Simpan seluruh luaran bersih ke data/processed/
    log("Menyimpan seluruh dataset terolah ke data/processed/...")
    salatiga_utm.to_file(PROCESSED_DIR / "salatiga_boundaries_clean.gpkg", layer="kota_salatiga_osm", driver="GPKG")
    kecamatan_utm.to_file(PROCESSED_DIR / "salatiga_boundaries_clean.gpkg", layer="kecamatan_gadm41", driver="GPKG")
    salatiga_utm.to_crs(CRS_WGS84).to_file(PROCESSED_DIR / "salatiga_boundary_wgs84.geojson", driver="GeoJSON")
    kecamatan_utm.to_crs(CRS_WGS84).to_file(PROCESSED_DIR / "salatiga_kecamatan_wgs84.geojson", driver="GeoJSON")

    pois_utm.to_file(PROCESSED_DIR / "salatiga_pois_clean.gpkg", layer="commercial_pois", driver="GPKG")
    pois_utm.to_crs(CRS_WGS84).to_file(PROCESSED_DIR / "salatiga_pois_clean.geojson", driver="GeoJSON")
    pois_utm.drop(columns=["geometry"]).to_csv(PROCESSED_DIR / "salatiga_pois_clean.csv", index=False, encoding="utf-8")
    supp_df.to_csv(PROCESSED_DIR / "salatiga_pois_supplementary_audit.csv", index=False, encoding="utf-8")

    buildings_utm.to_file(PROCESSED_DIR / "salatiga_buildings_clean.gpkg", layer="buildings", driver="GPKG")
    roads_utm.to_file(PROCESSED_DIR / "salatiga_roads_clean.gpkg", layer="roads", driver="GPKG")

    grid_utm.to_file(PROCESSED_DIR / "salatiga_grid_500m.gpkg", layer="grid_500m_utm49s", driver="GPKG")
    grid_utm.to_crs(CRS_WGS84).to_file(PROCESSED_DIR / "salatiga_grid_500m.geojson", driver="GeoJSON")
    grid_utm.drop(columns=["geometry"]).to_csv(PROCESSED_DIR / "salatiga_grid_500m.csv", index=False, encoding="utf-8")

    log_path = METADATA_DIR / "preprocessing_log.json"
    log_path.write_text(json.dumps(log_data, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"Pipeline pra-pemrosesan selesai! Log tersimpan di: {log_path.resolve()}")
    return log_data


if __name__ == "__main__":
    run_preprocessing_pipeline()
