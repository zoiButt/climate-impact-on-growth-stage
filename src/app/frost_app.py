"""Phase 10: Streamlit + Folium interactive frost risk app.

Reads pre-computed Phase 9 risk CSVs and renders an interactive map
with district-level choropleth, cell-level markers, baseline comparison,
and plain-language explanations.

Run:  streamlit run src/app/frost_app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import folium
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.config.settings import load_config, project_path, season_config

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------

RISK_LEVELS = ["none_dormant", "none_no_exceedance", "low", "moderate", "high"]

STAGE_DISPLAY_NAMES = {
    "dormant": "Winter dormant",
    "tillering": "Tillering (before stem elongation)",
    "jointing": "Stem elongation",
    "booting": "Booting",
    "heading": "Heading",
    "flowering": "Flowering",
    "end_of_season": "Maturity",
}

LOW_CONFIDENCE_KM2 = 20  # districts with cereal area below this get a warning

CAVEATS_TEXT = """\
**This is a feasibility prototype, not an operational warning system.**

- **ERA5-Land resolution (~9 km)** smooths out valley cold-air pooling; \
local night frosts are likely underestimated.
- **Snow insulation threshold (5 cm) is an ASSUMPTION** with no primary \
citation for Sivas wheat. The April result depends strongly on this value \
(see Phase 9 sensitivity analysis). "Snow insulation threshold for Sivas \
wheat" is a funded-phase research question.
- **No verified damage labels** — this shows frost RISK (hazard x exposure), \
not damage. 2025 cereal losses in Turkey mixed frost and drought.
- **WorldCereal 2021 mask** may not match 2025 field locations; spring-sown \
cereals are not captured.
- **No separate wheat/barley calendar** — satellite cannot separate them. \
Barley-specific stage and threshold differences are not modelled.
- **K-State C-646 thresholds are plant-level temperatures** (2-hour exposure), \
not 2 m air temperature. Snow insulates crowns, so ERA5 t2m overstates exposure.
- **Growth stage +/-10 day uncertainty** — Susehri and Akincilar valleys are \
less reliable (spurious early green-up in NDVI).
- **Reanalysis, not forecast** — ERA5-Land is published with delay; actual \
early warning needs forecast input (Phase 11).
"""

FORECAST_CAVEATS_TEXT = """\
**Forecast mode — additional limitations:**

- **Forecast skill degrades rapidly** beyond 2-3 days for frost events.
- **Resolution mismatch:** Open-Meteo ~11 km vs ERA5-Land 0.1° (~9 km). \
Multiple ERA5-Land cells may map to the same forecast point, so the map \
appears coarser than reanalysis.
- **No skin temperature:** skt_c := t2m_c (conservative assumption — \
understates frost exposure).
- **No fractional snow cover:** snow_cover_pct = 100% if any snow depth, 0% otherwise.
- **No ML bias correction** on forecast data (Phase 14 correction was trained \
on ERA5-Land, a different data source).
- **GDD gap-fill** uses Open-Meteo ERA5 archive (0.25°) for the ~5-day lag \
period. The GDD difference vs ERA5-Land (0.1°) is not validated.
"""


# ------------------------------------------------------------------
# Data loading (cached)
# ------------------------------------------------------------------

@st.cache_data
def load_district_night(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["night_date"] = pd.to_datetime(df["night_date"]).dt.date
    return df


@st.cache_data
def load_cell_night(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["night_date"] = pd.to_datetime(df["night_date"]).dt.date
    return df


@st.cache_data
def load_geojson(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


@st.cache_data
def load_phenology(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _col_prefix(baseline: str, uncertainty: str) -> str:
    """Return the column prefix for a baseline/uncertainty combination.

    District CSV: {prefix}_{level}_share
    Cell CSV: {prefix} is the column name itself
    """
    if baseline == "A":
        return "risk_A"
    if uncertainty == "central":
        return f"risk_{baseline}"
    return f"risk_{baseline}_{uncertainty}"


def _dominant_risk(row: pd.Series, prefix: str) -> str:
    """Find the risk level with the highest cereal area share."""
    best_level = "none_no_exceedance"
    best_share = -1.0
    for level in RISK_LEVELS:
        col = f"{prefix}_{level}_share"
        if col in row.index:
            val = row[col]
            if val > best_share:
                best_share = val
                best_level = level
    return best_level


def _mod_high_share(row: pd.Series, prefix: str) -> float:
    """Return share of cereal area at moderate + high risk (0-1)."""
    mod_col = f"{prefix}_moderate_share"
    high_col = f"{prefix}_high_share"
    return row.get(mod_col, 0.0) + row.get(high_col, 0.0)


def _format_date(d) -> str:
    """Format a date for display: 'Apr 11'."""
    if hasattr(d, "strftime"):
        return d.strftime("%b %d")
    return str(d)


def _friendly_stage(stage: str) -> str:
    """Return a human-readable growth stage name."""
    if pd.isna(stage) or stage == "—":
        return "—"
    return STAGE_DISPLAY_NAMES.get(str(stage), str(stage))


def _make_legend_html(colors: dict, labels: dict) -> str:
    """Build an HTML legend for the Folium map."""
    items = []
    for level in RISK_LEVELS:
        c = colors.get(level, "#ccc")
        lbl = labels.get(level, level)
        items.append(
            f'<li><span style="background:{c};width:14px;height:14px;'
            f'display:inline-block;margin-right:6px;border:1px solid #666;'
            f'vertical-align:middle;"></span>{lbl}</li>'
        )
    return (
        '<div style="position:fixed;bottom:30px;right:30px;z-index:1000;'
        'background:white;padding:10px 14px;border-radius:6px;'
        'box-shadow:0 2px 6px rgba(0,0,0,0.3);font-size:13px;color:#222;">'
        '<b style="color:#222;">Frost Risk</b>'
        '<ul style="list-style:none;padding:0;margin:4px 0 0 0;color:#222;">'
        + "".join(items)
        + '</ul></div>'
    )


# ------------------------------------------------------------------
# Map builders
# ------------------------------------------------------------------

def _get_bounds(geojson: dict) -> list[list[float]]:
    """Compute [[south, west], [north, east]] from GeoJSON features."""
    lats, lons = [], []
    for feat in geojson["features"]:
        geom = feat["geometry"]
        coords_list = geom["coordinates"]
        if geom["type"] == "Polygon":
            coords_list = [coords_list]
        for polygon in coords_list:
            for ring in polygon:
                for lon, lat, *_ in ring:
                    lats.append(lat)
                    lons.append(lon)
    return [[min(lats), min(lons)], [max(lats), max(lons)]]


def _tooltip_stage(stage: str, baseline: str) -> str:
    """Format stage for tooltip, marking unused in baseline A."""
    if baseline == "A":
        return "(not used in A)"
    return _friendly_stage(stage)


def _tooltip_snow(snow_cm: str, baseline: str) -> str:
    """Format snow for tooltip, marking unused in baseline A."""
    if baseline == "A":
        return "(not used in A)"
    return snow_cm


def build_district_map(
    night_df: pd.DataFrame,
    geojson: dict,
    prefix: str,
    cfg: dict,
    baseline: str = "C",
) -> folium.Map:
    """Build a Folium choropleth of district-level dominant risk."""
    app_cfg = cfg["app"]
    colors = app_cfg["risk_colors"]
    labels = app_cfg["risk_labels"]

    # Compute dominant risk per district
    risk_lookup = {}
    info_lookup = {}
    for _, row in night_df.iterrows():
        dom = _dominant_risk(row, prefix)
        risk_lookup[row["district"]] = dom
        stage_str = _tooltip_stage(row.get("dominant_stage", "—"), baseline)
        snow_str = _tooltip_snow(
            f"{row.get('mean_snow_depth_cm', 0):.0f} cm", baseline
        )
        min_t2m_str = f"{row['min_t2m_c']:.1f}°C" if pd.notna(row["min_t2m_c"]) else "—"
        confidence = ""
        if row.get("cereal_area_km2", 999) < LOW_CONFIDENCE_KM2:
            confidence = " ⚠ low confidence"
        info_lookup[row["district"]] = {
            "risk": labels.get(dom, dom) + confidence,
            "min_t2m": min_t2m_str,
            "stage": stage_str,
            "snow": snow_str,
        }

    m = folium.Map(tiles="OpenStreetMap")
    m.fit_bounds(_get_bounds(geojson))

    def style_fn(feature):
        district = feature["properties"]["district"]
        risk = risk_lookup.get(district, "none_no_exceedance")
        return {
            "fillColor": colors.get(risk, "#ccc"),
            "color": "#333",
            "weight": 1.2,
            "fillOpacity": 0.7,
        }

    def highlight_fn(feature):
        return {"weight": 3, "color": "#000", "fillOpacity": 0.85}

    # Tooltip
    for feat in geojson["features"]:
        d = feat["properties"]["district"]
        info = info_lookup.get(d, {})
        feat["properties"]["risk_label"] = info.get("risk", "—")
        feat["properties"]["min_t2m"] = info.get("min_t2m", "—")
        feat["properties"]["stage"] = info.get("stage", "—")
        feat["properties"]["snow"] = info.get("snow", "—")

    folium.GeoJson(
        geojson,
        style_function=style_fn,
        highlight_function=highlight_fn,
        tooltip=folium.GeoJsonTooltip(
            fields=["district", "risk_label", "min_t2m", "stage", "snow"],
            aliases=["District", "Risk", "Coldest 2 m air temp (cereal cells)",
                     "Stage", "Snow depth"],
            sticky=True,
        ),
    ).add_to(m)

    # Legend
    legend_html = _make_legend_html(colors, labels)
    m.get_root().html.add_child(folium.Element(legend_html))

    return m


def build_share_map(
    night_df: pd.DataFrame,
    geojson: dict,
    prefix: str,
    cfg: dict,
    baseline: str = "C",
) -> folium.Map:
    """Build a Folium map with districts shaded by moderate+high share (0-100%)."""
    import branca.colormap as cm

    app_cfg = cfg["app"]

    # Compute moderate+high share per district
    share_lookup = {}
    info_lookup = {}
    for _, row in night_df.iterrows():
        sh = _mod_high_share(row, prefix)
        share_lookup[row["district"]] = sh
        stage_str = _tooltip_stage(row.get("dominant_stage", "—"), baseline)
        min_t2m_str = f"{row['min_t2m_c']:.1f}°C" if pd.notna(row["min_t2m_c"]) else "—"
        confidence = ""
        if row.get("cereal_area_km2", 999) < LOW_CONFIDENCE_KM2:
            confidence = " ⚠ low confidence"
        info_lookup[row["district"]] = {
            "share_pct": f"{sh * 100:.0f}%" + confidence,
            "min_t2m": min_t2m_str,
            "stage": stage_str,
        }

    m = folium.Map(tiles="OpenStreetMap")
    m.fit_bounds(_get_bounds(geojson))

    colormap = cm.LinearColormap(
        colors=["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c"],
        vmin=0, vmax=100,
        caption="Cereal area at moderate + high risk (%)",
    )

    def style_fn(feature):
        district = feature["properties"]["district"]
        share = share_lookup.get(district, 0.0)
        return {
            "fillColor": colormap(share * 100),
            "color": "#333",
            "weight": 1.2,
            "fillOpacity": 0.75,
        }

    def highlight_fn(feature):
        return {"weight": 3, "color": "#000", "fillOpacity": 0.9}

    for feat in geojson["features"]:
        d = feat["properties"]["district"]
        info = info_lookup.get(d, {})
        feat["properties"]["mod_high"] = info.get("share_pct", "0%")
        feat["properties"]["min_t2m"] = info.get("min_t2m", "—")
        feat["properties"]["stage"] = info.get("stage", "—")

    folium.GeoJson(
        geojson,
        style_function=style_fn,
        highlight_function=highlight_fn,
        tooltip=folium.GeoJsonTooltip(
            fields=["district", "mod_high", "min_t2m", "stage"],
            aliases=["District", "Moderate+High",
                     "Coldest 2 m air temp (cereal cells)", "Stage"],
            sticky=True,
        ),
    ).add_to(m)

    colormap.add_to(m)
    return m


def add_cell_markers(
    m: folium.Map,
    cell_df: pd.DataFrame,
    risk_col: str,
    colors: dict,
    baseline: str = "C",
) -> None:
    """Add CircleMarkers for cell-level risk to an existing map."""
    for _, row in cell_df.iterrows():
        risk = row[risk_col]
        color = colors.get(risk, "#ccc")
        stage_str = _tooltip_stage(row.get("stage", "—"), baseline)
        snow_str = _tooltip_snow(f"{row['snow_depth_cm']:.0f} cm", baseline)
        tooltip_text = (
            f"{row['district']}: {risk}<br>"
            f"T2m: {row['min_t2m_c']:.1f}°C | {stage_str}<br>"
            f"Snow: {snow_str}"
        )
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=5,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.85,
            weight=1,
            tooltip=tooltip_text,
        ).add_to(m)


# ------------------------------------------------------------------
# Risk breakdown chart
# ------------------------------------------------------------------

def plot_risk_breakdown(dist_row: pd.Series, uncertainty: str, cfg: dict) -> plt.Figure:
    """Horizontal stacked bar chart: cereal area share per risk level for A/B/C."""
    colors = cfg["app"]["risk_colors"]
    labels_map = cfg["app"]["risk_labels"]

    baselines = []
    for bl in ["A", "B", "C"]:
        prefix = _col_prefix(bl, uncertainty)
        shares = []
        for level in RISK_LEVELS:
            col = f"{prefix}_{level}_share"
            shares.append(dist_row.get(col, 0.0) * 100)
        baselines.append((bl, shares))

    fig, ax = plt.subplots(figsize=(7, 2.0))
    y_pos = np.arange(len(baselines))
    left = np.zeros(len(baselines))

    for i, level in enumerate(RISK_LEVELS):
        widths = [b[1][i] for b in baselines]
        ax.barh(
            y_pos, widths, left=left, height=0.5,
            color=colors[level], label=labels_map[level],
            edgecolor="white", linewidth=0.5,
        )
        left += widths

    ax.set_yticks(y_pos)
    ax.set_yticklabels([b[0] for b in baselines])
    ax.set_xlabel("Cereal area (%)")
    ax.set_xlim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35),
              ncol=5, fontsize=8, frameon=False)
    ax.set_title("Risk breakdown by baseline", fontsize=10)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------
# Forecast view
# ------------------------------------------------------------------

def _render_forecast(cfg: dict):
    """Render the Forecast tab — shows forecast risk maps or dormant status."""
    app_cfg = cfg["app"]
    fcfg = cfg["forecast"]

    fc_dist_path = str(project_path(fcfg["forecast_district_night"]))
    fc_cell_path = str(project_path(fcfg["forecast_cell_night"]))
    geojson_path = str(project_path(app_cfg["input_districts_geojson"]))

    # Load data
    try:
        district_df = load_district_night(fc_dist_path)
        cell_df = load_cell_night(fc_cell_path)
    except Exception:
        st.warning(
            "No forecast data available. Run:\n\n"
            "```\npython -m src.forecast.run_forecast\n```"
        )
        return

    geojson = load_geojson(geojson_path)

    # Load metadata
    meta_path = project_path(fcfg["output_dir"]) / "forecast_meta.csv"
    if meta_path.exists():
        meta_df = pd.read_csv(meta_path)
        model_name = meta_df["model"].iloc[0] if "model" in meta_df.columns else fcfg["model"]
        st.sidebar.caption(f"Source: Open-Meteo ({model_name})")

    # Forecast caveat banner
    st.warning(
        "**Forecast mode** — predictions from Open-Meteo, not verified reanalysis. "
        "Skill degrades beyond 2-3 days. See caveats below."
    )

    if district_df.empty or cell_df.empty:
        st.info(
            "Currently dormant — no frost nights in the forecast window. "
            "This is expected outside the spring frost season (Feb-Jun)."
        )
        with st.expander("Forecast caveats"):
            st.markdown(FORECAST_CAVEATS_TEXT)
        return

    # Available dates (limited to display_days)
    display_days = fcfg.get("display_days", 3)
    dates = sorted(district_df["night_date"].unique())[:display_days]

    if not dates:
        st.info("No frost nights in forecast window.")
        return

    selected_date = st.sidebar.select_slider(
        "Forecast night",
        options=dates,
        value=dates[0],
        format_func=_format_date,
    )

    baseline = st.sidebar.radio(
        "Baseline model",
        ["A", "B", "C"],
        index=2,
        help="A = temp only | B = temp + stage | C = full (stage + snow)",
        key="fc_baseline",
    )

    uncertainty = "central"
    if baseline != "A":
        uncertainty = st.sidebar.radio(
            "Stage uncertainty",
            ["best", "central", "worst"],
            index=1,
            key="fc_uncertainty",
        )

    st.sidebar.markdown("**Crop:** wheat & barley (combined cereal calendar)")

    with st.sidebar.expander("Forecast caveats"):
        st.markdown(FORECAST_CAVEATS_TEXT)

    # ---- Filter and render ----
    night_dist = district_df[district_df["night_date"] == selected_date]
    night_cells = cell_df[cell_df["night_date"] == selected_date]
    prefix = _col_prefix(baseline, uncertainty)

    st.header(f"Forecast frost risk — {_format_date(selected_date)}")

    if night_dist.empty:
        st.info("No frost data for this night.")
        return

    gj_copy = json.loads(json.dumps(geojson))
    m = build_district_map(night_dist, gj_copy, prefix, cfg, baseline=baseline)
    st_folium(m, width=800, height=520, returned_objects=[])

    snow_thresh = cfg["risk_score"]["snow_insulation_depth_cm"]
    if baseline == "C":
        caption = f"Forecast, Baseline C, {uncertainty} stage, snow rule {snow_thresh:.0f} cm"
    elif baseline == "B":
        caption = f"Forecast, Baseline B, {uncertainty} stage"
    else:
        caption = "Forecast, Baseline A: temperature only"
    st.caption(caption)


# ------------------------------------------------------------------
# Main app
# ------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="Sivas Frost Risk",
        page_icon=None,
        layout="wide",
    )

    cfg = load_config()
    app_cfg = cfg["app"]

    # ---- Sidebar: mode selector (top) ----
    st.sidebar.title(app_cfg["title"])

    # Detect if forecast data is available
    forecast_available = False
    if "forecast" in cfg:
        fc_dist = project_path(cfg["forecast"].get("forecast_district_night", ""))
        forecast_available = fc_dist.exists() and fc_dist.stat().st_size > 0

    mode_options = ["Reanalysis"]
    if forecast_available:
        mode_options.append("Forecast")

    mode = st.sidebar.radio(
        "Data source",
        mode_options,
        index=0,
        help="Reanalysis = ERA5-Land (historical). Forecast = Open-Meteo (next days).",
    )

    if mode == "Forecast":
        _render_forecast(cfg)
        return

    # ---- Reanalysis mode (existing code) ----

    # Detect available seasons by checking for risk_district_night.csv
    available_seasons = [2025]
    sc_2016 = season_config(2016)
    if (project_path(sc_2016["processed_dir"]) / "risk_district_night.csv").exists():
        available_seasons.append(2016)
    available_seasons.sort(reverse=True)

    season = st.sidebar.selectbox(
        "Season",
        available_seasons,
        index=0,
        help="Select the frost season to display.",
    )

    sc = season_config(season)

    # Load data — season-aware paths
    if season == 2025:
        dist_path = str(project_path(app_cfg["input_district_night"]))
        cell_path = str(project_path(app_cfg["input_cell_night"]))
        pheno_path = str(project_path(app_cfg["input_phenology"]))
    else:
        proc = project_path(sc["processed_dir"])
        dist_path = str(proc / "risk_district_night.csv")
        cell_path = str(proc / "risk_cell_night.csv")
        pheno_path = None  # no S2 phenology for other seasons

    district_df = load_district_night(dist_path)
    cell_df = load_cell_night(cell_path)
    geojson = load_geojson(str(project_path(app_cfg["input_districts_geojson"])))
    phenology_df = load_phenology(pheno_path) if pheno_path and Path(pheno_path).exists() else None

    # Available dates
    dates = sorted(district_df["night_date"].unique())
    if season == 2025:
        default_date = pd.Timestamp(app_cfg["default_date"]).date()
    else:
        # Default to the coldest April spring night (the main frost period)
        spring = cell_df[~cell_df["dormant"]].copy()
        april_mask = spring["night_date"].apply(lambda d: d.month == 4)
        april_spring = spring[april_mask]
        if not april_spring.empty:
            coldest_idx = april_spring["min_t2m_c"].idxmin()
            default_date = cell_df.loc[coldest_idx, "night_date"]
        else:
            default_date = dates[len(dates) // 2]
    default_idx = dates.index(default_date) if default_date in dates else len(dates) // 2

    if season != 2025:
        st.sidebar.warning(
            f"**Season {season}:** Growth stages are GDD-predicted only "
            f"(no Sentinel-2 calibration). Stage uncertainty is higher "
            f"than for 2025."
        )

    selected_date = st.sidebar.select_slider(
        "Frost night",
        options=dates,
        value=dates[default_idx],
        format_func=_format_date,
    )

    baseline = st.sidebar.radio(
        "Baseline model",
        ["A", "B", "C"],
        index=2,
        help="A = temp only (t2m < 0°C) | B = temp + growth stage | C = full (stage + snow)",
    )

    if baseline == "A":
        uncertainty = "central"
        st.sidebar.info("Baseline A has no stage uncertainty.")
    else:
        uncertainty = st.sidebar.radio(
            "Stage uncertainty (+-10 days)",
            ["best", "central", "worst"],
            index=1,
        )

    st.sidebar.markdown("**Crop:** wheat & barley (combined cereal calendar)")

    map_color = st.sidebar.radio(
        "Map colouring",
        ["Dominant risk class", "Moderate+high share (%)"],
        index=0,
        help="'Dominant class' colours by the most common risk level. "
             "'Moderate+high share' uses a 0-100% gradient so small "
             "high-risk areas aren't hidden by a dominant 'none'.",
    )

    selected_district = st.sidebar.selectbox(
        "District detail",
        ["(select a district)"] + sorted(district_df["district"].unique()),
    )

    show_cells = st.sidebar.checkbox("Show cell-level markers", value=False)

    with st.sidebar.expander("Data caveats & limitations"):
        st.markdown(CAVEATS_TEXT)

    # ---- Filter data for selected night ----
    night_dist = district_df[district_df["night_date"] == selected_date]
    night_cells = cell_df[cell_df["night_date"] == selected_date]
    prefix = _col_prefix(baseline, uncertainty)
    cell_risk_col = prefix  # cell CSV column name = prefix

    # ---- Main area ----
    st.header(f"Frost risk — {_format_date(selected_date)} {season}")

    if night_dist.empty:
        st.info("No frost data for this night.")
        return

    # Build map
    # Deep copy geojson to avoid mutation across reruns
    gj_copy = json.loads(json.dumps(geojson))

    if map_color == "Dominant risk class":
        m = build_district_map(night_dist, gj_copy, prefix, cfg, baseline=baseline)
    else:
        m = build_share_map(night_dist, gj_copy, prefix, cfg, baseline=baseline)

    # Add cell markers for selected district if toggled
    if show_cells and selected_district != "(select a district)":
        dist_cells = night_cells[night_cells["district"] == selected_district]
        if not dist_cells.empty:
            add_cell_markers(m, dist_cells, cell_risk_col, app_cfg["risk_colors"],
                             baseline=baseline)

    st_folium(m, width=800, height=520, returned_objects=[])

    # Caption under the map
    snow_thresh = cfg["risk_score"]["snow_insulation_depth_cm"]
    if baseline == "C":
        caption = (f"Baseline C, {uncertainty} stage, "
                   f"snow rule {snow_thresh:.0f} cm (assumption)")
    elif baseline == "B":
        caption = f"Baseline B, {uncertainty} stage, no snow rule"
    else:
        caption = "Baseline A: temperature only (t2m < 0°C), no stage or snow"
    st.caption(caption)

    # ---- District detail panel ----
    if selected_district != "(select a district)":
        dist_row_df = night_dist[night_dist["district"] == selected_district]
        if dist_row_df.empty:
            st.info(f"No frost data for {selected_district} on this night.")
        else:
            dist_row = dist_row_df.iloc[0]
            st.subheader(f"{selected_district} — {_format_date(selected_date)}")

            # Low-confidence warning
            cereal_km2 = dist_row.get("cereal_area_km2", 999)
            if cereal_km2 < LOW_CONFIDENCE_KM2:
                st.warning(
                    f"Low confidence: {selected_district} has only "
                    f"{cereal_km2:.1f} km\u00B2 of cereal area in the "
                    f"WorldCereal 2021 mask."
                )

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Coldest 2 m air temp", f"{dist_row['min_t2m_c']:.1f}°C")
            c2.metric("Stage", _friendly_stage(dist_row.get("dominant_stage", "—")))
            c3.metric("Snow depth", f"{dist_row.get('mean_snow_depth_cm', 0):.0f} cm")
            c4.metric("Cereal area", f"{cereal_km2:.0f} km\u00B2")

            # Dominant risk
            dom_risk = _dominant_risk(dist_row, prefix)
            risk_label = app_cfg["risk_labels"].get(dom_risk, dom_risk)
            risk_color = app_cfg["risk_colors"].get(dom_risk, "#ccc")
            st.markdown(
                f"**Dominant risk (Baseline {baseline}, {uncertainty}):** "
                f'<span style="background:{risk_color};padding:2px 10px;'
                f'border-radius:4px;color:#fff;font-weight:bold;">'
                f'{risk_label}</span>',
                unsafe_allow_html=True,
            )

            # Risk breakdown chart
            fig = plot_risk_breakdown(dist_row, uncertainty, cfg)
            st.pyplot(fig)
            plt.close(fig)

            # Phenology info
            if phenology_df is not None:
                pheno_row = phenology_df[phenology_df["district"] == selected_district]
                if not pheno_row.empty:
                    pr = pheno_row.iloc[0]
                    st.caption(
                        f"Phenology: green-up {pr['greenup_date']}, "
                        f"peak {pr['peak_date']} (NDVI {pr['peak_ndvi']:.2f})"
                    )
            else:
                st.caption(
                    f"Phenology: GDD-predicted stages (no Sentinel-2 data for {season})."
                )

            # Cell-level table
            if show_cells:
                dist_cells = night_cells[night_cells["district"] == selected_district]
                if not dist_cells.empty:
                    st.markdown("**Cell-level detail:**")
                    display_cols = [
                        "lat", "lon", "min_t2m_c", "stage",
                        "snow_depth_cm", cell_risk_col, "reason",
                    ]
                    display_cols = [c for c in display_cols if c in dist_cells.columns]
                    st.dataframe(
                        dist_cells[display_cols].reset_index(drop=True),
                        use_container_width=True,
                        height=300,
                    )
                else:
                    st.caption("No cell data for this district on this night.")


if __name__ == "__main__":
    main()
