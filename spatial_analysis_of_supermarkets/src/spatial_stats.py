"""Narzędzia analizy przestrzennej (Moran's I / LISA, najbliżsi sąsiedzi, mapa Folium z logotypami)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
from branca.element import Element
from folium.plugins import MarkerCluster
from scipy import sparse
from scipy.spatial import cKDTree


def build_queen_weights(gdf: gpd.GeoDataFrame) -> sparse.csr_matrix:
    """Buduje wierszowo standaryzowaną macierz sąsiedztwa Queen (styczność/przecięcie granic gmin)."""
    n = len(gdf)
    geom_df = gpd.GeoDataFrame({"_idx": np.arange(n)}, geometry=gdf.geometry.values, crs=gdf.crs)
    # Predykat 'intersects' wykorzystuje indeksy przygotowane w GEOS i daje dokładne sąsiedztwo Queen ~30x szybciej niż 'touches'
    joined = gpd.sjoin(geom_df, geom_df, how="inner", predicate="intersects")
    mask = joined["_idx_left"].values != joined["_idx_right"].values
    rows = joined["_idx_left"].values[mask]
    cols = joined["_idx_right"].values[mask]

    W = sparse.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n, n))
    W.sum_duplicates()
    W.data[:] = 1.0

    row_sums = np.asarray(W.sum(axis=1)).ravel()
    inv_sums = np.where(row_sums > 0, 1.0 / np.where(row_sums > 0, row_sums, 1.0), 0.0)
    return sparse.diags(inv_sums) @ W


def morans_i_global(
    values: Sequence[float] | np.ndarray,
    W: sparse.csr_matrix,
    permutations: int = 999,
    seed: int = 42,
) -> dict[str, float]:
    """Oblicza Globalne I Morana wraz z permutacyjnym pseudo p-value i statystyką Z."""
    x = np.asarray(values, dtype=np.float64)
    z = x - np.nanmean(x)
    denom = float(np.dot(z, z))
    n = len(z)
    s0 = float(W.sum())
    if denom == 0 or s0 == 0:
        return {"I": 0.0, "expected_I": -1.0 / max(n - 1, 1), "z_score": 0.0, "p_value": 1.0}

    scale = n / s0
    obs_I = float(scale * np.dot(z, W @ z) / denom)

    rng = np.random.default_rng(seed)
    sim_I = np.empty(permutations, dtype=np.float64)
    for k in range(permutations):
        zp = rng.permutation(z)
        sim_I[k] = scale * np.dot(zp, W @ zp) / denom

    sim_mean = float(sim_I.mean())
    sim_std = float(sim_I.std(ddof=1)) if permutations > 1 else 1.0
    z_score = (obs_I - sim_mean) / sim_std if sim_std > 0 else 0.0
    p_value = float((np.sum(np.abs(sim_I - sim_mean) >= abs(obs_I - sim_mean)) + 1) / (permutations + 1))

    return {
        "I": obs_I,
        "expected_I": -1.0 / max(n - 1, 1),
        "z_score": float(z_score),
        "p_value": p_value,
    }


def morans_i_local(
    values: Sequence[float] | np.ndarray,
    W: sparse.csr_matrix,
    permutations: int = 999,
    alpha: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Oblicza Lokalne I Morana (LISA) z warunkowymi permutacjami i klasyfikacją klastrów."""
    x = np.asarray(values, dtype=np.float64)
    n = len(x)
    std = float(np.std(x))
    z = (x - np.mean(x)) / std if std > 0 else np.zeros(n, dtype=np.float64)

    lag = W @ z
    local_I = z * lag

    rng = np.random.default_rng(seed)
    row_deg = np.diff(W.indptr)
    p_vals = np.ones(n, dtype=np.float64)

    for deg in np.unique(row_deg):
        if deg == 0:
            continue
        idxs = np.where(row_deg == deg)[0]
        m = len(idxs)
        rand_indices = rng.integers(0, n - 1, size=(m, permutations, deg))
        rand_indices = rand_indices + (rand_indices >= idxs[:, None, None])
        sim_lag = z[rand_indices].mean(axis=2)
        sim_I = z[idxs, None] * sim_lag
        obs = local_I[idxs, None]
        extreme = np.where(obs >= 0, sim_I >= obs, sim_I <= obs).sum(axis=1)
        p_vals[idxs] = (extreme + 1.0) / (permutations + 1.0)

    quadrant = np.full(n, "Nieistotne", dtype=object)
    sig = (p_vals <= alpha) & (row_deg > 0)
    quadrant[sig & (z > 0) & (lag > 0)] = "High-High (Hotspot)"
    quadrant[sig & (z < 0) & (lag < 0)] = "Low-Low (Coldspot)"
    quadrant[sig & (z > 0) & (lag < 0)] = "High-Low (Wyspa nasycenia)"
    quadrant[sig & (z < 0) & (lag > 0)] = "Low-High (Luka w klastrze)"

    return pd.DataFrame(
        {
            "z_val": z,
            "spatial_lag": lag,
            "local_I": local_I,
            "p_value": p_vals,
            "lisa_cluster": quadrant,
        }
    )


def compute_nearest_distances(
    gdf_stores: gpd.GeoDataFrame,
    brands: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Oblicza odległości (m) do najbliższego sklepu tej samej sieci, najbliższego konkurenta i macierz para-para."""
    coords = np.column_stack([gdf_stores.geometry.x.values, gdf_stores.geometry.y.values])
    brand_arr = gdf_stores["brand"].values
    n = len(gdf_stores)

    trees = {}
    brand_indices = {}
    for b in brands:
        idx = np.where(brand_arr == b)[0]
        brand_indices[b] = idx
        trees[b] = cKDTree(coords[idx])

    dist_same = np.full(n, np.nan, dtype=np.float64)
    dist_comp = np.full(n, np.inf, dtype=np.float64)
    nearest_comp = np.full(n, "", dtype=object)

    pairwise_median = pd.DataFrame(index=list(brands), columns=list(brands), dtype=np.float64)

    for b_from in brands:
        idx_from = brand_indices[b_from]
        pts_from = coords[idx_from]

        d_self, _ = trees[b_from].query(pts_from, k=2)
        dist_same[idx_from] = d_self[:, 1]
        pairwise_median.loc[b_from, b_from] = float(np.median(d_self[:, 1]))

        for b_to in brands:
            if b_to == b_from:
                continue
            d_other, _ = trees[b_to].query(pts_from, k=1)
            pairwise_median.loc[b_from, b_to] = float(np.median(d_other))
            closer = d_other < dist_comp[idx_from]
            dist_comp[idx_from[closer]] = d_other[closer]
            nearest_comp[idx_from[closer]] = b_to

    res = pd.DataFrame(
        {
            "brand": brand_arr,
            "dist_same_brand_m": dist_same,
            "dist_nearest_comp_m": dist_comp,
            "nearest_comp_brand": nearest_comp,
        },
        index=gdf_stores.index,
    )
    return res, pairwise_median


def build_supermarkets_map(
    df_supermarkets: pd.DataFrame,
    top_brands: Sequence[str],
    brand_colors: Mapping[str, str],
    logo_data_uris: Mapping[str, str],
    output_path: Path,
    gdf_potential: gpd.GeoDataFrame | None = None,
    disable_clustering_at_zoom: int = 13,
) -> folium.Map:
    """Buduje lekką interaktywną mapę Folium z logotypami sieci, kolorowymi klastrami i warstwą potencjału gmin."""
    m = folium.Map(
        location=[float(df_supermarkets["lat"].mean()), float(df_supermarkets["lon"].mean())],
        zoom_start=6,
        tiles="OpenStreetMap",
        prefer_canvas=True,
    )

    # Jednorazowe osadzenie 5 logotypów w CSS (zero duplikacji base64 w markerach!)
    css_rules = [
        """
        .store-pin {
            width: 30px;
            height: 30px;
            border-radius: 50%;
            background-color: #ffffff;
            background-repeat: no-repeat;
            background-position: center;
            background-size: 22px 22px;
            box-shadow: 0 2px 6px rgba(0,0,0,0.35);
            box-sizing: border-box;
            transition: transform 0.12s ease;
        }
        .store-pin:hover {
            transform: scale(1.22);
            z-index: 9999 !important;
        }
        .brand-cluster {
            border-radius: 50%;
            color: #ffffff;
            font-weight: 700;
            font-size: 12px;
            font-family: Arial, sans-serif;
            display: flex;
            align-items: center;
            justify-content: center;
            border: 2.5px solid #ffffff;
            box-shadow: 0 2px 6px rgba(0,0,0,0.35);
        }
        .legend-logo {
            width: 16px;
            height: 16px;
            vertical-align: middle;
            margin-right: 5px;
            border-radius: 3px;
            background: #fff;
            padding: 1px;
            border: 1px solid #ddd;
        }
        """
    ]
    for brand in top_brands:
        slug = brand.lower()
        color = brand_colors[brand]
        uri = logo_data_uris[brand]
        css_rules.append(
            f".store-pin-{slug} {{ border: 2.5px solid {color}; background-image: url('{uri}'); }}"
        )
    m.get_root().header.add_child(Element("<style>\n" + "\n".join(css_rules) + "\n</style>"))

    # Opcjonalna warstwa: potencjał otwarcia naszego sklepu (kartogram gmin)
    if gdf_potential is not None and not gdf_potential.empty:
        pot_wgs = gdf_potential.to_crs("EPSG:4326").copy()
        pot_wgs["geometry"] = pot_wgs.geometry.simplify(0.0025, preserve_topology=False)

        pot_layer = folium.FeatureGroup(name="Potencjał otwarcia naszego sklepu (TOP gminy)", show=True)

        def _style_potential(feature: dict) -> dict:
            score = feature["properties"].get("potential_score", 0) or 0
            if score >= 80:
                fill, op = "#006837", 0.58
            elif score >= 65:
                fill, op = "#31a354", 0.45
            elif score >= 50:
                fill, op = "#78c679", 0.34
            else:
                fill, op = "#c2e699", 0.24
            return {
                "fillColor": fill,
                "color": "#1b5e20",
                "weight": 1.2,
                "fillOpacity": op,
            }

        cols_keep = [
            "nazwa_gminy",
            "wojewodztwo",
            "typ_gminy",
            "ludnosc_ogolem",
            "pit_per_capita",
            "sklepy_ogolem",
            "pred_sklepy_ogolem",
            "luka_rynkowa",
            "rekomendowany_format",
            "potential_score",
            "geometry",
        ]
        cols_present = [c for c in cols_keep if c in pot_wgs.columns]
        geojson_data = json.loads(pot_wgs[cols_present].to_json())

        tooltip_fields = [c for c in cols_present if c != "geometry"]
        aliases_map = {
            "nazwa_gminy": "Gmina:",
            "wojewodztwo": "Województwo:",
            "typ_gminy": "Typ gminy:",
            "ludnosc_ogolem": "Ludność:",
            "pit_per_capita": "PIT per capita (zł):",
            "sklepy_ogolem": "Obecne sklepy TOP 5:",
            "pred_sklepy_ogolem": "Pojemność rynku (model):",
            "luka_rynkowa": "Luka rynkowa (brakujące):",
            "rekomendowany_format": "Sugerowany format:",
            "potential_score": "Scoring potencjału (0–100):",
        }
        folium.GeoJson(
            geojson_data,
            style_function=_style_potential,
            highlight_function=lambda _: {"weight": 2.5, "color": "#000000", "fillOpacity": 0.7},
            tooltip=folium.GeoJsonTooltip(
                fields=tooltip_fields,
                aliases=[aliases_map.get(c, c) for c in tooltip_fields],
                localize=True,
                sticky=False,
            ),
        ).add_to(pot_layer)
        pot_layer.add_to(m)

    # Warstwy klastrów per sieć — zbiorcze ładowanie markerów przez addLayers (15x lżejszy HTML i błyskawiczny render)
    batch_js_blocks = []
    for brand in top_brands:
        slug = brand.lower()
        color = brand_colors[brand]
        uri = logo_data_uris[brand]
        subset = df_supermarkets.loc[df_supermarkets["brand"] == brand]

        layer_label = (
            f"<img class='legend-logo' src='{uri}'/>"
            f"<span style='color:{color};font-weight:600'>{brand}</span> ({len(subset):,})"
        )

        icon_create_fn = f"""
        function(cluster) {{
            var count = cluster.getChildCount();
            var size = count < 10 ? 30 : (count < 50 ? 36 : (count < 200 ? 42 : 48));
            return L.divIcon({{
                html: '<div class="brand-cluster" style="background:{color};width:' + size + 'px;height:' + size + 'px;">' + count + '</div>',
                className: '',
                iconSize: L.point(size, size)
            }});
        }}
        """

        cluster = MarkerCluster(
            name=layer_label,
            overlay=True,
            control=True,
            show=True,
            icon_create_function=icon_create_fn,
            options={
                "maxClusterRadius": 45,
                "disableClusteringAtZoom": disable_clustering_at_zoom,
                "spiderfyOnMaxZoom": True,
                "showCoverageOnHover": False,
                "chunkedLoading": True,
            },
        ).add_to(m)

        cities = subset["addr:city"].fillna("") if "addr:city" in subset.columns else [""] * len(subset)
        streets = subset["addr:street"].fillna("") if "addr:street" in subset.columns else [""] * len(subset)
        nums = subset["addr:housenumber"].fillna("") if "addr:housenumber" in subset.columns else [""] * len(subset)

        points_payload = []
        for lat, lon, city, street, num in zip(subset["lat"], subset["lon"], cities, streets, nums):
            addr_parts = [p for p in [f"{street} {num}".strip(), city] if p]
            addr_txt = ", ".join(addr_parts)
            tip = f"<b>{brand}</b> — {addr_txt}" if addr_txt else f"<b>{brand}</b>"
            points_payload.append([round(float(lat), 5), round(float(lon), 5), tip])

        cluster_var = cluster.get_name()
        payload_json = json.dumps(points_payload, ensure_ascii=False, separators=(",", ":"))
        batch_js_blocks.append(
            f"""
            (function() {{
                var pinIcon = L.divIcon({{
                    html: '<div class="store-pin store-pin-{slug}"></div>',
                    className: '',
                    iconSize: [30, 30],
                    iconAnchor: [15, 15]
                }});
                var pts = {payload_json};
                var markers = new Array(pts.length);
                for (var i = 0; i < pts.length; i++) {{
                    markers[i] = L.marker([pts[i][0], pts[i][1]], {{icon: pinIcon}}).bindTooltip(pts[i][2]);
                }}
                {cluster_var}.addLayers(markers);
            }})();
            """
        )

    m.get_root().script.add_child(Element("\n".join(batch_js_blocks)))
    folium.LayerControl(collapsed=False).add_to(m)
    m.fit_bounds(
        [
            [float(df_supermarkets["lat"].min()), float(df_supermarkets["lon"].min())],
            [float(df_supermarkets["lat"].max()), float(df_supermarkets["lon"].max())],
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(output_path))
    return m
