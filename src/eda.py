"""
Tahap 4 — Modul Exploratory Data Analysis (EDA)
Studi Kasus: Kota Salatiga, Jawa Tengah, Indonesia

Seluruh statistik, uji korelasi, uji non-parametrik, indeks konsentrasi spasial
(Gini & Global Moran's I), diagnostik multikolinearitas (VIF), dan 5 grafik
publikasi dihitung langsung dari dataset tervalidasi pada data/processed/.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler

PROCESSED_DIR = Path("data/processed")
FIGURES_DIR = Path("reports/figures")

CANDIDATE_FEATURES = [
    "poi_density_per_km2",
    "poi_category_diversity",
    "pop_density_per_km2",
    "building_density_per_km2",
    "built_up_ratio",
    "road_density_km_per_km2",
]

FEATURE_LABELS_ID = {
    "poi_density_per_km2": "Kepadatan POI (unit/km²)",
    "poi_category_diversity": "Keragaman Kategori POI (0–4)",
    "pop_density_per_km2": "Kepadatan Populasi (jiwa/km²)",
    "building_density_per_km2": "Kepadatan Bangunan (unit/km²)",
    "built_up_ratio": "Rasio Terbangun (Built-up)",
    "road_density_km_per_km2": "Kepadatan Jalan (km/km²)",
}

CAT_LABELS_ID = {
    "coffee_shop_cafe": "Kedai Kopi & Kafe",
    "restaurant_food": "Restoran & Tempat Makan",
    "minimarket_supermarket": "Minimarket & Supermarket",
    "shopping_mall": "Mal & Pusat Perbelanjaan",
}

KEC_COLORS = {
    "Sidorejo": "#1f77b4",
    "Sidomukti": "#ff7f0e",
    "Tingkir": "#2ca02c",
    "Argomulyo": "#d62728",
}


def gini_coefficient(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0 or np.all(arr == 0):
        return 0.0
    arr = np.sort(arr)
    n = len(arr)
    index = np.arange(1, n + 1)
    return float((2.0 * np.sum(index * arr)) / (n * np.sum(arr)) - (n + 1.0) / n)


def lorenz_curve(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.sort(np.asarray(values, dtype=float))
    cum_vals = np.cumsum(arr)
    total = cum_vals[-1] if len(cum_vals) > 0 and cum_vals[-1] > 0 else 1.0
    y = np.concatenate([[0.0], cum_vals / total])
    x = np.linspace(0.0, 1.0, len(y))
    return x, y


def compute_global_morans_i(
    gdf: gpd.GeoDataFrame, col: str, permutations: int = 999, seed: int = 42
) -> dict[str, Any]:
    """Menghitung Global Moran's I (Queen contiguity row-standardized) + uji permutasi."""
    n = len(gdf)
    geoms = gdf.geometry.reset_index(drop=True)
    # Matriks bobot Queen contiguity (sel yang bersentuhan titik/sisi)
    w = np.zeros((n, n), dtype=float)
    sindex = geoms.sindex
    for i, geom in enumerate(geoms):
        cand = list(sindex.intersection(geom.bounds))
        for j in cand:
            if i != j and geom.touches(geoms.iloc[j]):
                w[i, j] = 1.0
    # Row standardization
    row_sums = w.sum(axis=1)
    islands = int((row_sums == 0).sum())
    nz = row_sums > 0
    w[nz] = w[nz] / row_sums[nz, None]
    s0 = float(w.sum())

    y = gdf[col].to_numpy(dtype=float)
    z = y - y.mean()
    denom = float(np.sum(z**2))
    if denom == 0 or s0 == 0:
        return {"morans_i": 0.0, "expected_i": -1.0 / (n - 1), "p_perm_two_sided": 1.0, "islands": islands}

    obs_i = float((n / s0) * (z @ (w @ z)) / denom)
    rng = np.random.default_rng(seed)
    ge_count = 0
    for _ in range(permutations):
        zp = rng.permutation(z)
        sim_i = float((n / s0) * (zp @ (w @ zp)) / denom)
        if abs(sim_i) >= abs(obs_i):
            ge_count += 1
    p_val = float((ge_count + 1) / (permutations + 1))
    return {
        "morans_i": round(obs_i, 4),
        "expected_i": round(-1.0 / (n - 1), 4),
        "p_perm_two_sided": round(p_val, 4),
        "islands_no_neighbor": islands,
        "permutations": permutations,
    }


def compute_vif(df: pd.DataFrame, cols: list[str], use_log1p: bool = True) -> dict[str, float]:
    X = df[cols].copy().astype(float)
    if use_log1p:
        for c in cols:
            if c != "poi_category_diversity":
                X[c] = np.log1p(X[c])
    X_std = StandardScaler().fit_transform(X.to_numpy())
    vifs = {}
    for i, col in enumerate(cols):
        y = X_std[:, i]
        others = np.delete(X_std, i, axis=1)
        coef, *_ = np.linalg.lstsq(others, y, rcond=None)
        y_hat = others @ coef
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        vif = float(1.0 / (1.0 - r2)) if r2 < 0.999999 else float("inf")
        vifs[col] = round(vif, 3)
    return vifs


def sig_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def run_eda_analysis() -> dict[str, Any]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.facecolor": "white",
        }
    )

    grid_gdf = gpd.read_file(PROCESSED_DIR / "salatiga_grid_500m.gpkg", layer="grid_500m_utm49s")
    pois_df = pd.read_csv(PROCESSED_DIR / "salatiga_pois_clean.csv")
    salatiga_gdf = gpd.read_file(PROCESSED_DIR / "salatiga_boundaries_clean.gpkg", layer="kota_salatiga_osm")
    kec_gdf = gpd.read_file(PROCESSED_DIR / "salatiga_boundaries_clean.gpkg", layer="kecamatan_gadm41")

    valid_gdf = grid_gdf[~grid_gdf["is_edge_sliver"]].copy().reset_index(drop=True)
    sliver_gdf = grid_gdf[grid_gdf["is_edge_sliver"]].copy().reset_index(drop=True)

    # 1. Struktur dataset & kualitas data
    dtypes_summary = {col: str(dtype) for col, dtype in grid_gdf.drop(columns=["geometry"]).dtypes.items()}
    missing_all = {col: int(grid_gdf[col].isna().sum()) for col in grid_gdf.columns if col != "geometry"}
    missing_valid = {col: int(valid_gdf[col].isna().sum()) for col in valid_gdf.columns if col != "geometry"}

    # 2. Statistik deskriptif lengkap pada 240 sel valid
    desc_cols = [
        "area_km2",
        "poi_total_count",
        "poi_density_per_km2",
        "poi_category_diversity",
        "pop_est_2025",
        "pop_density_per_km2",
        "building_count",
        "building_density_per_km2",
        "building_area_m2",
        "built_up_ratio",
        "road_length_m",
        "road_density_km_per_km2",
        "poi_per_1000_pop",
    ]
    desc_rows = []
    for col in desc_cols:
        s = valid_gdf[col].dropna()
        q1, med, q3, p90 = s.quantile([0.25, 0.50, 0.75, 0.90])
        iqr = q3 - q1
        upper_iqr = q3 + 1.5 * iqr
        n_iqr_out = int((s > upper_iqr).sum())
        std_val = float(s.std(ddof=1))
        n_z3 = int((((s - s.mean()) / std_val).abs() > 3.0).sum()) if std_val > 0 else 0
        raw_skew = float(stats.skew(s, bias=False))
        log_skew = float(stats.skew(np.log1p(s), bias=False)) if (s >= 0).all() else np.nan
        desc_rows.append(
            {
                "variabel": col,
                "n_non_null": int(len(s)),
                "n_missing": int(valid_gdf[col].isna().sum()),
                "n_zero": int((s == 0).sum()),
                "pct_zero": round(float((s == 0).mean() * 100), 2),
                "mean": round(float(s.mean()), 4),
                "std": round(std_val, 4),
                "min": round(float(s.min()), 4),
                "q1": round(float(q1), 4),
                "median": round(float(med), 4),
                "q3": round(float(q3), 4),
                "p90": round(float(p90), 4),
                "max": round(float(s.max()), 4),
                "skewness_raw": round(raw_skew, 4),
                "skewness_log1p": round(log_skew, 4) if not np.isnan(log_skew) else None,
                "kurtosis_raw": round(float(stats.kurtosis(s, bias=False)), 4),
                "iqr_high_outliers": n_iqr_out,
                "zscore_gt3_outliers": n_z3,
            }
        )
    desc_df = pd.DataFrame(desc_rows)
    desc_df.to_csv(PROCESSED_DIR / "eda_descriptive_stats_valid_240.csv", index=False, encoding="utf-8")

    # 3. Distribusi kategori komersial & tabulasi silang per kecamatan (level POI)
    cat_kec_ct = pd.crosstab(pois_df["kecamatan"], pois_df["category"], margins=True, margins_name="Total")
    cat_kec_ct.to_csv(PROCESSED_DIR / "eda_poi_category_by_kecamatan.csv", encoding="utf-8")

    # 4. Ringkasan komparatif per kecamatan pada 240 sel valid
    kec_rows = []
    total_pois_valid = int(valid_gdf["poi_total_count"].sum())
    total_pop_valid = float(valid_gdf["pop_est_2025"].sum())
    for kec, sub in valid_gdf.groupby("kecamatan"):
        n_cells = len(sub)
        n_active = int((sub["poi_total_count"] > 0).sum())
        pois_sum = int(sub["poi_total_count"].sum())
        pop_sum = float(sub["pop_est_2025"].sum())
        area_sum = float(sub["area_km2"].sum())
        kec_rows.append(
            {
                "kecamatan": kec,
                "sel_valid": n_cells,
                "luas_valid_km2": round(area_sum, 3),
                "total_poi": pois_sum,
                "pangsa_poi_pct": round(pois_sum / total_pois_valid * 100, 2),
                "sel_ber_poi": n_active,
                "pct_sel_ber_poi": round(n_active / n_cells * 100, 2),
                "rata2_kepadatan_poi": round(float(sub["poi_density_per_km2"].mean()), 3),
                "maks_kepadatan_poi": round(float(sub["poi_density_per_km2"].max()), 3),
                "estimasi_pop_2025": round(pop_sum, 1),
                "pangsa_pop_pct": round(pop_sum / total_pop_valid * 100, 2),
                "rata2_kepadatan_pop": round(float(sub["pop_density_per_km2"].mean()), 1),
                "median_kepadatan_pop": round(float(sub["pop_density_per_km2"].median()), 1),
                "poi_per_10rb_jiwa": round(pois_sum / pop_sum * 10000.0, 2) if pop_sum > 0 else 0.0,
                "rata2_kepadatan_bangunan": round(float(sub["building_density_per_km2"].mean()), 1),
                "rata2_built_up_ratio": round(float(sub["built_up_ratio"].mean()), 4),
                "rata2_kepadatan_jalan": round(float(sub["road_density_km_per_km2"].mean()), 2),
            }
        )
    kec_summary_df = pd.DataFrame(kec_rows).sort_values("total_poi", ascending=False).reset_index(drop=True)
    kec_summary_df.to_csv(PROCESSED_DIR / "eda_kecamatan_summary_valid_240.csv", index=False, encoding="utf-8")

    # 5. Konsentrasi spasial (Gini, Top-K shares, Global Moran's I)
    gini_metrics = {
        "poi_total_count": round(gini_coefficient(valid_gdf["poi_total_count"].to_numpy()), 4),
        "poi_density_per_km2": round(gini_coefficient(valid_gdf["poi_density_per_km2"].to_numpy()), 4),
        "pop_est_2025": round(gini_coefficient(valid_gdf["pop_est_2025"].to_numpy()), 4),
        "building_count": round(gini_coefficient(valid_gdf["building_count"].to_numpy()), 4),
        "building_area_m2": round(gini_coefficient(valid_gdf["building_area_m2"].to_numpy()), 4),
        "road_length_m": round(gini_coefficient(valid_gdf["road_length_m"].to_numpy()), 4),
    }

    sorted_poi = valid_gdf.sort_values("poi_total_count", ascending=False)
    top_10_poi_sum = int(sorted_poi.head(10)["poi_total_count"].sum())
    top_12_poi_sum = int(sorted_poi.head(12)["poi_total_count"].sum())  # top 5% dari 240 sel
    top_24_poi_sum = int(sorted_poi.head(24)["poi_total_count"].sum())  # top 10% dari 240 sel

    morans_results = {
        col: compute_global_morans_i(valid_gdf, col, permutations=999, seed=42)
        for col in ["poi_density_per_km2", "pop_density_per_km2", "built_up_ratio", "building_density_per_km2", "road_density_km_per_km2"]
    }

    # 6. Top-10 Hotspot Grid & Top-10 Grid Populasi Tinggi dengan 0 POI (observasional)
    top_hotspots = (
        valid_gdf.sort_values(["poi_total_count", "poi_density_per_km2"], ascending=False)
        .head(10)[
            [
                "grid_id",
                "kecamatan",
                "poi_total_count",
                "poi_cafe_count",
                "poi_restaurant_count",
                "poi_retail_count",
                "poi_mall_count",
                "poi_category_diversity",
                "poi_density_per_km2",
                "pop_est_2025",
                "pop_density_per_km2",
                "built_up_ratio",
            ]
        ]
        .to_dict(orient="records")
    )

    high_pop_zero_poi = (
        valid_gdf[valid_gdf["poi_total_count"] == 0]
        .sort_values("pop_density_per_km2", ascending=False)
        .head(10)[
            [
                "grid_id",
                "kecamatan",
                "area_km2",
                "pop_est_2025",
                "pop_density_per_km2",
                "building_count",
                "building_density_per_km2",
                "built_up_ratio",
                "road_density_km_per_km2",
            ]
        ]
        .to_dict(orient="records")
    )

    # 7. Analisis Hubungan (Spearman, Pearson raw, Pearson log1p) & Mann-Whitney U (POI>0 vs POI=0)
    n_f = len(CANDIDATE_FEATURES)
    spearman_r = pd.DataFrame(index=CANDIDATE_FEATURES, columns=CANDIDATE_FEATURES, dtype=float)
    spearman_p = pd.DataFrame(index=CANDIDATE_FEATURES, columns=CANDIDATE_FEATURES, dtype=float)
    pearson_raw_r = pd.DataFrame(index=CANDIDATE_FEATURES, columns=CANDIDATE_FEATURES, dtype=float)
    pearson_log_r = pd.DataFrame(index=CANDIDATE_FEATURES, columns=CANDIDATE_FEATURES, dtype=float)

    log_df = valid_gdf[CANDIDATE_FEATURES].copy()
    for c in CANDIDATE_FEATURES:
        if c != "poi_category_diversity":
            log_df[c] = np.log1p(log_df[c])

    for i in range(n_f):
        for j in range(n_f):
            c1, c2 = CANDIDATE_FEATURES[i], CANDIDATE_FEATURES[j]
            sr, sp = stats.spearmanr(valid_gdf[c1], valid_gdf[c2])
            pr, _ = stats.pearsonr(valid_gdf[c1], valid_gdf[c2])
            plr, _ = stats.pearsonr(log_df[c1], log_df[c2])
            spearman_r.loc[c1, c2] = round(float(sr), 4)
            spearman_p.loc[c1, c2] = round(float(sp), 6)
            pearson_raw_r.loc[c1, c2] = round(float(pr), 4)
            pearson_log_r.loc[c1, c2] = round(float(plr), 4)

    # Uji Mann-Whitney U antara sel ber-POI (>0) vs sel tanpa POI (=0)
    active_g = valid_gdf[valid_gdf["poi_total_count"] > 0]
    zero_g = valid_gdf[valid_gdf["poi_total_count"] == 0]
    mw_tests = {}
    for col in ["pop_density_per_km2", "building_density_per_km2", "built_up_ratio", "road_density_km_per_km2"]:
        u_stat, p_val = stats.mannwhitneyu(active_g[col], zero_g[col], alternative="two-sided")
        mw_tests[col] = {
            "median_poi_gt_0": round(float(active_g[col].median()), 4),
            "median_poi_eq_0": round(float(zero_g[col].median()), 4),
            "mean_poi_gt_0": round(float(active_g[col].mean()), 4),
            "mean_poi_eq_0": round(float(zero_g[col].mean()), 4),
            "u_stat": round(float(u_stat), 2),
            "p_value": float(f"{p_val:.4e}"),
        }

    # 8. Diagnostik Multikolinearitas (VIF) untuk membantu seleksi fitur Tahap 5
    vif_6_all = compute_vif(valid_gdf, CANDIDATE_FEATURES, use_log1p=True)
    vif_5_no_bldg_cnt = compute_vif(
        valid_gdf,
        [c for c in CANDIDATE_FEATURES if c != "building_density_per_km2"],
        use_log1p=True,
    )
    vif_4_core = compute_vif(
        valid_gdf,
        ["poi_density_per_km2", "pop_density_per_km2", "built_up_ratio", "road_density_km_per_km2"],
        use_log1p=True,
    )

    # =========================================================================
    # VISUALISASI PUBLIKASI BERBAHASA INDONESIA (5 GAMBAR)
    # =========================================================================

    # GAMBAR 1: Distribusi 6 Variabel Utama (240 Sel Valid)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    axes_flat = axes.flatten()
    palette_hist = ["#2b6cb0", "#805ad5", "#dd6b20", "#38a169", "#319795", "#718096"]
    for idx, col in enumerate(CANDIDATE_FEATURES):
        ax = axes_flat[idx]
        s = valid_gdf[col]
        if col == "poi_category_diversity":
            vc = s.value_counts().sort_index()
            ax.bar(vc.index.astype(str), vc.values, color=palette_hist[idx], edgecolor="white", alpha=0.88)
            for k_idx, v in enumerate(vc.values):
                ax.text(k_idx, v + 3, str(v), ha="center", va="bottom", fontsize=9, fontweight="bold")
        else:
            sns.histplot(s, bins=24, kde=True, ax=ax, color=palette_hist[idx], edgecolor="white", alpha=0.75)
            med = float(s.median())
            mean = float(s.mean())
            ax.axvline(med, color="#1a202c", linestyle="--", linewidth=1.4, label=f"Median: {med:,.2f}")
            ax.axvline(mean, color="#e53e3e", linestyle=":", linewidth=1.6, label=f"Rata-rata: {mean:,.2f}")
            ax.legend(fontsize=8, loc="upper right", frameon=True)
        skew_v = float(stats.skew(s, bias=False))
        ax.set_title(f"{FEATURE_LABELS_ID[col]}\n(Skewness = {skew_v:.2f})", fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Jumlah Sel Grid")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(
        "Distribusi Enam Variabel Utama pada 240 Sel Grid Valid (500 m × 500 m) Kota Salatiga",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(FIGURES_DIR / "eda_01_distribusi_variabel.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # GAMBAR 2: Sebaran 4 Kategori Komersial & Ketimpangan Populasi vs POI per Kecamatan
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))
    ct_plot = pd.crosstab(pois_df["kecamatan"], pois_df["category"]).reindex(
        ["Sidorejo", "Sidomukti", "Tingkir", "Argomulyo"]
    )
    ct_plot = ct_plot.rename(columns=CAT_LABELS_ID)
    ct_plot.plot(
        kind="bar",
        stacked=True,
        ax=axes[0],
        color=["#e53e3e", "#3182ce", "#38a169", "#805ad5"],
        edgecolor="white",
        width=0.62,
    )
    axes[0].set_title("Komposisi 108 POI Komersial OSM Menurut Kategori & Kecamatan", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Kecamatan")
    axes[0].set_ylabel("Jumlah POI Terpetakan (OSM)")
    axes[0].set_ylim(0, ct_plot.sum(axis=1).max() + 10)
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(title="Kategori Usaha", fontsize=8.5, title_fontsize=9)
    for i, total in enumerate(ct_plot.sum(axis=1)):
        axes[0].text(i, total + 1.5, f"{int(total)} POI", ha="center", va="bottom", fontweight="bold", fontsize=9.5)

    # Panel B: Pangsa Populasi (%) vs Pangsa POI (%) per Kecamatan
    comp = kec_summary_df.set_index("kecamatan").reindex(["Sidorejo", "Sidomukti", "Tingkir", "Argomulyo"])
    x_pos = np.arange(len(comp))
    w = 0.36
    b1 = axes[1].bar(x_pos - w / 2, comp["pangsa_pop_pct"], width=w, label="Pangsa Estimasi Populasi 2025 (%)", color="#ed8936")
    b2 = axes[1].bar(x_pos + w / 2, comp["pangsa_poi_pct"], width=w, label="Pangsa POI Komersial OSM (%)", color="#2b6cb0")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(comp.index)
    axes[1].set_title("Perbandingan Pangsa Populasi vs. Pangsa POI Komersial per Kecamatan", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Kecamatan")
    axes[1].set_ylabel("Persentase terhadap Total Kota (%)")
    axes[1].set_ylim(0, max(comp["pangsa_poi_pct"].max(), comp["pangsa_pop_pct"].max()) + 12)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=9)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_02_kategori_dan_kecamatan.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # GAMBAR 3: Peta Spasial 4 Panel (Choropleth Grid 500m)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 13))
    map_specs = [
        ("poi_density_per_km2", "A. Kepadatan POI Komersial (unit/km²)", "PuRd", "POI / km²"),
        ("pop_density_per_km2", "B. Kepadatan Estimasi Populasi 2025 (jiwa/km²)", "YlOrRd", "Jiwa / km²"),
        ("built_up_ratio", "C. Rasio Kawasan Terbangun (OSM Built-up Ratio)", "YlGnBu", "Proporsi (0–1)"),
        ("road_density_km_per_km2", "D. Kepadatan Jaringan Jalan OSM (km/km²)", "viridis", "km / km²"),
    ]
    for ax, (col, title, cmap, lbl) in zip(axes.flatten(), map_specs):
        valid_gdf.plot(
            ax=ax,
            column=col,
            cmap=cmap,
            edgecolor="#e2e8f0",
            linewidth=0.25,
            legend=True,
            legend_kwds={"label": lbl, "shrink": 0.78},
        )
        if not sliver_gdf.empty:
            sliver_gdf.plot(ax=ax, facecolor="#e2e8f0", edgecolor="#cbd5e0", linewidth=0.2)
        kec_gdf.boundary.plot(ax=ax, edgecolor="#1a202c", linewidth=1.0, linestyle="--")
        salatiga_gdf.boundary.plot(ax=ax, edgecolor="#000000", linewidth=1.5)
        # Label nama kecamatan pada centroid
        for _, krow in kec_gdf.iterrows():
            c = krow.geometry.representative_point()
            ax.text(
                c.x,
                c.y,
                krow["kecamatan"],
                fontsize=8.5,
                fontweight="bold",
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.72),
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_axis_off()
    fig.suptitle(
        "Peta Distribusi Spasial Variabel Utama Penelitian (Grid 500 m × 500 m, Kota Salatiga)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(FIGURES_DIR / "eda_03_peta_spasial_4panel.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # GAMBAR 4: Matriks Korelasi Spearman & Kuadran Populasi vs Kepadatan POI
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))
    short_labels = [
        "Kepadatan POI",
        "Keragaman POI",
        "Kepadatan Pop.",
        "Kepadatan Bgn.",
        "Rasio Terbangun",
        "Kepadatan Jalan",
    ]
    annot_mat = np.empty((n_f, n_f), dtype=object)
    for i in range(n_f):
        for j in range(n_f):
            r_v = spearman_r.iloc[i, j]
            p_v = spearman_p.iloc[i, j]
            stars = "" if i == j else sig_stars(p_v)
            annot_mat[i, j] = f"{r_v:.2f}{stars}"

    sns.heatmap(
        spearman_r,
        annot=annot_mat,
        fmt="",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        xticklabels=short_labels,
        yticklabels=short_labels,
        ax=axes[0],
        cbar_kws={"label": "Korelasi Peringkat Spearman (ρ)"},
    )
    axes[0].set_title("A. Korelasi Spearman Antarvariabel (* p<0,05; ** p<0,01; *** p<0,001)", fontsize=10.5, fontweight="bold")
    axes[0].tick_params(axis="x", rotation=30)

    # Panel B: Scatter Populasi vs Kepadatan POI (dengan garis Q3 populasi untuk kuadran observasional)
    pop_q3 = float(valid_gdf["pop_density_per_km2"].quantile(0.75))
    pop_med = float(valid_gdf["pop_density_per_km2"].median())
    for kec, color in KEC_COLORS.items():
        sub = valid_gdf[valid_gdf["kecamatan"] == kec]
        sizes = 25 + sub["built_up_ratio"] * 450
        axes[1].scatter(
            sub["pop_density_per_km2"],
            sub["poi_density_per_km2"],
            s=sizes,
            c=color,
            alpha=0.72,
            edgecolors="white",
            linewidth=0.5,
            label=kec,
        )
    axes[1].axvline(pop_med, color="#4a5568", linestyle=":", linewidth=1.2, label=f"Median Populasi ({pop_med:,.0f})")
    axes[1].axvline(pop_q3, color="#c53030", linestyle="--", linewidth=1.4, label=f"Kuartil 3 Populasi ({pop_q3:,.0f})")
    axes[1].axhline(0.0, color="#a0aec0", linewidth=0.8)
    axes[1].annotate(
        "Zona Observasional:\nPopulasi Tinggi (≥Q3)\nnamun 0 POI Terpetakan",
        xy=(7200, 0.4),
        xytext=(3100, 26),
        arrowprops=dict(arrowstyle="->", color="#c53030", lw=1.3),
        fontsize=8.5,
        fontweight="bold",
        color="#9b2c2c",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f5", edgecolor="#feb2b2"),
    )
    sr_pop_poi = spearman_r.loc["pop_density_per_km2", "poi_density_per_km2"]
    axes[1].set_title(f"B. Hubungan Kepadatan Populasi vs. Kepadatan POI (ρ = {sr_pop_poi:.2f})\n(Ukuran titik = Rasio Terbangun)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Kepadatan Estimasi Populasi 2025 (jiwa/km²)")
    axes[1].set_ylabel("Kepadatan POI Komersial OSM (unit/km²)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8.2, loc="upper left", frameon=True)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_04_korelasi_dan_hubungan.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # GAMBAR 5: Kurva Lorenz Konsentrasi Spasial (Gini) & Perbandingan Sel Aktif vs Sel 0 POI
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))
    for col, lbl, clr in [
        ("poi_total_count", f"POI Komersial OSM (Gini = {gini_metrics['poi_total_count']:.3f})", "#c53030"),
        ("building_area_m2", f"Luas Tapak Bangunan (Gini = {gini_metrics['building_area_m2']:.3f})", "#2b6cb0"),
        ("pop_est_2025", f"Estimasi Populasi 2025 (Gini = {gini_metrics['pop_est_2025']:.3f})", "#dd6b20"),
        ("road_length_m", f"Panjang Jaringan Jalan (Gini = {gini_metrics['road_length_m']:.3f})", "#38a169"),
    ]:
        lx, ly = lorenz_curve(valid_gdf[col].to_numpy())
        axes[0].plot(lx * 100, ly * 100, linewidth=2.2, label=lbl, color=clr)
    axes[0].plot([0, 100], [0, 100], linestyle="--", color="#718096", linewidth=1.2, label="Distribusi Merata Sempurna (Gini = 0)")
    axes[0].set_title("A. Kurva Lorenz Konsentrasi Spasial pada 240 Sel Valid", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Persentase Kumulatif Sel Grid (%)")
    axes[0].set_ylabel("Persentase Kumulatif Variabel (%)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8.5, loc="upper left")

    # Panel B: Perbandingan kepadatan populasi pada Sel POI = 0 vs Sel POI > 0
    comp_df = valid_gdf.copy()
    comp_df["status_poi"] = np.where(
        comp_df["poi_total_count"] > 0,
        f"Sel Ber-POI (n={len(active_g)})",
        f"Sel 0 POI (n={len(zero_g)})",
    )
    sns.boxplot(
        data=comp_df,
        x="status_poi",
        y="pop_density_per_km2",
        hue="status_poi",
        palette=["#cbd5e0", "#fc8181"],
        legend=False,
        ax=axes[1],
        width=0.5,
    )
    sns.stripplot(
        data=comp_df,
        x="status_poi",
        y="pop_density_per_km2",
        color="#2d3748",
        alpha=0.35,
        size=3.5,
        jitter=0.18,
        ax=axes[1],
    )
    p_mw_pop = mw_tests["pop_density_per_km2"]["p_value"]
    axes[1].set_title(
        f"B. Kepadatan Populasi: Sel 0 POI vs. Sel Ber-POI\n(Uji Mann-Whitney U, p = {p_mw_pop:.2e})",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Kepadatan Estimasi Populasi 2025 (jiwa/km²)")
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_05_konsentrasi_lorenz_outlier.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Hitung kuadran populasi tinggi (>= Q3) namun 0 POI
    n_high_pop_zero_poi = int(((valid_gdf["pop_density_per_km2"] >= pop_q3) & (valid_gdf["poi_total_count"] == 0)).sum())
    n_high_pop_total = int((valid_gdf["pop_density_per_km2"] >= pop_q3).sum())

    summary = {
        "stage": "Stage 4 - Exploratory Data Analysis",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_overview": {
            "total_grid_cells": int(len(grid_gdf)),
            "valid_non_sliver_cells": int(len(valid_gdf)),
            "edge_sliver_cells": int(len(sliver_gdf)),
            "total_clean_pois": int(len(pois_df)),
            "valid_cells_with_poi_gt_0": int(len(active_g)),
            "valid_cells_with_poi_eq_0": int(len(zero_g)),
            "pct_valid_cells_with_poi_gt_0": round(len(active_g) / len(valid_gdf) * 100, 2),
            "dtypes": dtypes_summary,
            "missing_values_all_268": missing_all,
            "missing_values_valid_240": missing_valid,
        },
        "descriptive_statistics_valid_240": desc_rows,
        "poi_category_counts_overall": pois_df["category"].value_counts().to_dict(),
        "poi_category_by_kecamatan": cat_kec_ct.to_dict(),
        "kecamatan_summary_valid_240": kec_summary_df.to_dict(orient="records"),
        "spatial_concentration": {
            "gini_coefficients_valid_240": gini_metrics,
            "top_10_grids_poi_count": top_10_poi_sum,
            "top_10_grids_poi_share_pct": round(top_10_poi_sum / total_pois_valid * 100, 2),
            "top_5pct_12grids_poi_count": top_12_poi_sum,
            "top_5pct_12grids_poi_share_pct": round(top_12_poi_sum / total_pois_valid * 100, 2),
            "top_10pct_24grids_poi_count": top_24_poi_sum,
            "top_10pct_24grids_poi_share_pct": round(top_24_poi_sum / total_pois_valid * 100, 2),
            "global_morans_i_valid_240": morans_results,
            "pop_q3_threshold_jiwa_per_km2": round(pop_q3, 2),
            "high_pop_q3_total_cells": n_high_pop_total,
            "high_pop_q3_zero_poi_cells": n_high_pop_zero_poi,
            "high_pop_q3_zero_poi_pct": round(n_high_pop_zero_poi / n_high_pop_total * 100, 2),
        },
        "top_10_commercial_hotspot_grids": top_hotspots,
        "top_10_high_pop_zero_poi_grids": high_pop_zero_poi,
        "correlations": {
            "spearman_rho": spearman_r.to_dict(),
            "spearman_p_value": spearman_p.to_dict(),
            "pearson_raw_r": pearson_raw_r.to_dict(),
            "pearson_log1p_r": pearson_log_r.to_dict(),
        },
        "mann_whitney_active_vs_zero_poi": mw_tests,
        "collinearity_vif_log1p": {
            "all_6_candidates": vif_6_all,
            "5_features_without_building_density": vif_5_no_bldg_cnt,
            "4_core_density_features": vif_4_core,
        },
        "generated_figures": [
            "reports/figures/eda_01_distribusi_variabel.png",
            "reports/figures/eda_02_kategori_dan_kecamatan.png",
            "reports/figures/eda_03_peta_spasial_4panel.png",
            "reports/figures/eda_04_korelasi_dan_hubungan.png",
            "reports/figures/eda_05_konsentrasi_lorenz_outlier.png",
        ],
    }

    out_json = PROCESSED_DIR / "eda_summary_stats.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"EDA selesai penuh! Ringkasan tersimpan ke: {out_json.resolve()}")
    return summary


if __name__ == "__main__":
    run_eda_analysis()
