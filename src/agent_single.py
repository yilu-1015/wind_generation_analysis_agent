from __future__ import annotations

"""
Single-file agent for CEE 322 final project.

Pipeline:
1) prepare_data:
   - Check if a preprocessed plant-month-event file exists.
   - If not, load raw simu&actu.xlsx and gdf_cleaned_extreme_events.gpkg,
     perform spatial + temporal matching, and save a clean CSV
     with ONE ROW per (plant, month), plus aggregated event info
     (Event_IDs, Event_Types, Event_Days, Magnitudes, Has_Weather_Event).

2) load_data:
   - Load the preprocessed CSV.
   - Load basic info for simu&actu.xlsx and gdf_cleaned_extreme_events.gpkg.
   - Print dataset overviews (rows, columns, high-level description).

3) validate_data:
   - Run basic validation on the merged CSV:
       * missing fractions for key columns
       * simple sanity checks

4) clean_data:
   - Normalize Has_Weather_Event to boolean.
   - (Placeholder for any future cleaning.)
   - Store cleaned DataFrame in state.

5) compute_metrics:
   - For each EVENT_ID:
       * "Extreme" period: all months where this event affects the plant(s).
       * "Normal" period: all no-event months for the same plants.
     Compute energy-weighted relative errors in PERCENT:
       rel_err(%) = (Simulated - Actual) / Actual * 100
   - Aggregate to 7 coarse event types:
       Hurricane (Typhoon), Blizzard, Extreme Cold/Wind Chill,
       Heavy Snow, Cold/Wind Chill, Winter Storm, Ice Storm
     (all other detailed event types are grouped into "Other").
   - ALSO compute overall aggregate relative error (%) for:
       - all Has_Weather_Event = False months
       - all Has_Weather_Event = True months
   - Build event-level dataframe with duration & magnitude for EDA.
   - Build plant-level dataframe for mapping.
   - NEW: For each of the 7 event groups, compute:
       - number of events (unique EVENT_ID records)
       - distribution of event months (1–12) based on BEGIN_DATE_TIME.

6) reflect_on_metrics:
   - Use an LLM to interpret and critique the metrics, including:
       * event-group relative errors
       * event counts per group
       * month-of-year distribution per group
       * duration & magnitude effects.

7) improvement_cycle:
   - Ask LLM for follow-up analyses / improvement ideas based on current
     metrics and limitations.

8) generate_visualizations:
   - Maps:
       (a) all plants on a US basemap (points; optional state outlines
           if you provide data/us_states.shp)
       (b) plants affected by extremes, colored by the 7 event groups
   - Plots:
       (c) Delta_Relative_Error(%) by event group
       (d) Extreme vs Normal relative error (%) by event group (side-by-side)
       (e) Aggregate relative error (%) for no-event vs event months
       (f) For each event group: duration vs Extreme_Relative_Error(%) (scatter)
       (g) For each event group: magnitude vs Extreme_Relative_Error(%) (scatter)
       (h) NEW: Number of events (EVENT_ID count) by event group
       (i) NEW: Event month distribution by event group:
             - all groups on one plot
             - per-group month histograms.

9) draft_report:
   - Short research-style summary for the project (can be long and detailed).

10) final_review:
   - Ask LLM to sanity-check metrics vs text and append a "guardrail"
     section to the report.

Run from project root as:
    python -m src.agent_single

Or from a notebook:
    from src.agent_single import compile_agent
    agent = compile_agent()
    result = agent.invoke({})
    print(result.get("report", "")[:2000])
"""

from pathlib import Path
from typing import TypedDict, Optional, Dict, Any, List

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END


# ==============================
# 0. Global config & constants
# ==============================

load_dotenv()  # Loads OPENAI_API_KEY, LANGSMITH_API_KEY, etc.
llm = init_chat_model(model="gpt-4o-mini")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Raw data paths
RAW_SIMU_ACTU = PROJECT_ROOT / "data" / "simu&actu.xlsx"
RAW_EVENTS = PROJECT_ROOT / "data" / "gdf_cleaned_extreme_events.gpkg"

# Preprocessed (matched) file path
PREPROCESSED_CSV = PROJECT_ROOT / "data" / "wind_plant_month_events.csv"

# Optional US states shapefile for nicer basemap (if you ever add it)
US_STATES_SHP = PROJECT_ROOT / "data" / "us_states.shp"

# Columns in simu&actu.xlsx
PLANT_ID_COL = "Plant Id"
DATE_COL = "Date"
LAT_COL = "lat"
LON_COL = "lon"
SIM_COL = "final_Pred_Adjusted_MWh"   # simulated generation (baseline)
ACT_COL = "Net_Generation_MWh"        # actual generation
STATE_COL = "Plant State"

# Columns in events GeoPackage
EVENT_ID_COL = "EVENT_ID"
EVENT_TYPE_COL = "EVENT_TYPE"
BEGIN_YM_COL = "BEGIN_YEARMONTH"
END_YM_COL = "END_YEARMONTH"
BEGIN_DT_COL = "BEGIN_DATE_TIME"
END_DT_COL = "END_DATE_TIME"
MAG_COL = "MAGNITUDE"

# Seven main event categories (everything else -> "Other")
MAIN_EVENT_TYPES = [
    "Hurricane (Typhoon)",
    "Blizzard",
    "Extreme Cold/Wind Chill",
    "Heavy Snow",
    "Cold/Wind Chill",
    "Winter Storm",
    "Ice Storm",
]


# ==============================
# 1. Agent state definition
# ==============================

class EnergyAgentState(TypedDict, total=False):
    """Shared state object passed between LangGraph nodes."""

    preprocessed_path: Optional[str]

    # Data tables
    merged_df: Optional[pd.DataFrame]
    clean_df: Optional[pd.DataFrame]

    # Event-group level metrics (DataFrame)
    metrics_by_event_type: Optional[pd.DataFrame]

    # Overall aggregate relative error for event vs non-event months
    metrics_event_vs_nonevent: Optional[pd.DataFrame]

    # Event-level dataframe (per EVENT_ID)
    event_level_df: Optional[pd.DataFrame]

    # Magnitude – error correlation stats (small df)
    magnitude_stats: Optional[pd.DataFrame]

    # Plant-level info for mapping (one row per plant)
    plant_map_df: Optional[pd.DataFrame]

    # NEW: event counts and month distributions
    event_counts: Optional[pd.DataFrame]
    event_month_distribution: Optional[pd.DataFrame]

    # Text outputs
    critique: Optional[str]
    improvement_notes: Optional[str]
    report: Optional[str]
    review_notes: Optional[str]


# ==============================
# 2. Helpers
# ==============================

def _compute_event_days_for_month(row: pd.Series) -> float:
    """
    Compute how many days an event overlaps with the plant-month represented by `row`.

    `row` must contain:
      - Date (month start)
      - BEGIN_DATE_TIME
      - END_DATE_TIME
    """
    if pd.isna(row[BEGIN_DT_COL]) or pd.isna(row[END_DT_COL]):
        return 0.0

    month_start = pd.to_datetime(row[DATE_COL]).replace(day=1)

    # month_end = first day of next month - 1 second
    if month_start.month == 12:
        month_end = month_start.replace(year=month_start.year + 1, month=1) - pd.Timedelta(
            seconds=1
        )
    else:
        month_end = month_start.replace(month=month_start.month + 1) - pd.Timedelta(
            seconds=1
        )

    ev_start = pd.to_datetime(row[BEGIN_DT_COL])
    ev_end = pd.to_datetime(row[END_DT_COL])

    overlap_start = max(month_start, ev_start)
    overlap_end = min(month_end, ev_end)

    if overlap_end <= overlap_start:
        return 0.0

    overlap_days = (overlap_end - overlap_start).total_seconds() / (24 * 3600)
    return float(overlap_days)


def _slugify(name: str) -> str:
    """Make a safe filename fragment from an event type."""
    return "".join(c if c.isalnum() else "_" for c in str(name))[:50]


# ==============================
# 3. Node: prepare_data
# ==============================

def prepare_data(state: EnergyAgentState) -> EnergyAgentState:
    """
    Build a plant-month table with aggregated event information.

    Output CSV columns:
      - Date, year, month, plant_ym
      - Plant Id, Plant State, lat, lon
      - final_Pred_Adjusted_MWh, Net_Generation_MWh
      - Has_Weather_Event (bool)
      - Event_IDs (e.g., "123;456")
      - Event_Types (e.g., "Blizzard;Heavy Snow")
      - Event_Days (e.g., "0.8;1.2")
      - Magnitudes (e.g., "None;3.5")
    """

    if PREPROCESSED_CSV.exists():
        print(f"[prepare_data] Found existing preprocessed file: {PREPROCESSED_CSV}")
        state["preprocessed_path"] = str(PREPROCESSED_CSV)
        return state

    print("[prepare_data] Preprocessed file not found. Running matching pipeline...")
    print(f"[prepare_data] Loading raw plant-month data from {RAW_SIMU_ACTU} ...")
    df = pd.read_excel(RAW_SIMU_ACTU, engine="openpyxl")
    print(f"[prepare_data] Plant-month rows: {len(df)}, columns: {list(df.columns)}")

    print(f"[prepare_data] Loading raw events from {RAW_EVENTS} ...")
    events = gpd.read_file(RAW_EVENTS)
    print(f"[prepare_data] Event rows: {len(events)}, columns: {list(events.columns)}")

    # ---- Build plant GeoDataFrame ----
    plants = gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df[LON_COL], df[LAT_COL]),
        crs=events.crs if events.crs is not None else "EPSG:4326",
    )

    plants[DATE_COL] = pd.to_datetime(plants[DATE_COL])
    plants["year"] = plants[DATE_COL].dt.year
    plants["month"] = plants[DATE_COL].dt.month
    plants["plant_ym"] = plants["year"] * 100 + plants["month"]

    # ---- Prepare events year-month window ----
    events = events.copy()
    events[BEGIN_YM_COL] = events[BEGIN_YM_COL].astype(int)
    events[END_YM_COL] = events[END_YM_COL].astype(int)
    events["begin_ym"] = events[BEGIN_YM_COL]
    events["end_ym"] = events[END_YM_COL]

    events[BEGIN_DT_COL] = pd.to_datetime(events[BEGIN_DT_COL])
    events[END_DT_COL] = pd.to_datetime(events[END_DT_COL])

    events_sub = events[
        [EVENT_ID_COL, EVENT_TYPE_COL, "begin_ym", "end_ym", BEGIN_DT_COL, END_DT_COL, MAG_COL, "geometry"]
    ].copy()

    # ---- Spatial join: plant-month × event ----
    print("[prepare_data] Spatial join plants ↔ extreme events...")
    joined = gpd.sjoin(
        plants,
        events_sub,
        how="left",
        predicate="intersects",
    )

    # -------- Row-level event_days_tmp --------
    def _row_event_days(r: pd.Series) -> float:
        """Check time window and EVENT_ID for a single row."""
        if pd.isna(r.get(EVENT_ID_COL)):
            return 0.0
        if pd.isna(r.get("begin_ym")) or pd.isna(r.get("end_ym")):
            return 0.0

        try:
            plant_ym = int(r.get("plant_ym"))
            begin_ym = int(r.get("begin_ym"))
            end_ym = int(r.get("end_ym"))
        except Exception:
            return 0.0

        in_window = (plant_ym >= begin_ym) and (plant_ym <= end_ym)
        if not in_window:
            return 0.0

        return _compute_event_days_for_month(r)

    joined["event_days_tmp"] = joined.apply(_row_event_days, axis=1)

    # -------- Aggregate back to one row per plant-month --------
    group_cols = [
        DATE_COL,
        "year",
        "month",
        "plant_ym",
        PLANT_ID_COL,
        STATE_COL,
        LAT_COL,
        LON_COL,
        SIM_COL,
        ACT_COL,
    ]

    def _agg_events(group: pd.DataFrame) -> pd.Series:
        """Aggregate all events for one plant-month into string lists."""
        sub = group[(group["event_days_tmp"] > 0) & group[EVENT_ID_COL].notna()].copy()

        has_event = not sub.empty

        if not has_event:
            return pd.Series(
                {
                    "Has_Weather_Event": False,
                    "Event_IDs": None,
                    "Event_Types": None,
                    "Event_Days": None,
                    "Magnitudes": None,
                }
            )

        sub = sub.sort_values(EVENT_ID_COL)

        event_ids: List[str] = [str(e) for e in sub[EVENT_ID_COL].tolist()]
        event_types: List[str] = [str(t) for t in sub[EVENT_TYPE_COL].tolist()]
        event_days: List[str] = [f"{d:.3f}" for d in sub["event_days_tmp"].tolist()]
        mags: List[str] = [
            "None" if pd.isna(m) else str(m) for m in sub[MAG_COL].tolist()
        ]

        return pd.Series(
            {
                "Has_Weather_Event": True,
                "Event_IDs": ";".join(event_ids),
                "Event_Types": ";".join(event_types),
                "Event_Days": ";".join(event_days),
                "Magnitudes": ";".join(mags),
            }
        )

    agg_df = joined.groupby(group_cols, dropna=False).apply(_agg_events).reset_index()

    PREPROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
    agg_df.to_csv(PREPROCESSED_CSV, index=False)
    print(f"[prepare_data] Saved matched plant-month-event data to {PREPROCESSED_CSV}")
    print(f"[prepare_data] Matched rows (plant-month level): {len(agg_df)}")

    state["preprocessed_path"] = str(PREPROCESSED_CSV)
    return state


# ==============================
# 4. Node: load_data
# ==============================

def load_data(state: EnergyAgentState) -> EnergyAgentState:
    """Load merged plant–month–event CSV and print dataset-level info."""
    preprocessed_path = state.get("preprocessed_path")
    if not preprocessed_path:
        raise RuntimeError("[load_data] preprocessed_path is missing in state.")

    csv_path = Path(preprocessed_path)

    print(f"[load_data] Loading merged plant–month–event table from {csv_path} ...")
    df_merged = pd.read_csv(csv_path)
    print(f"[load_data] merged CSV: rows={len(df_merged)}, cols={df_merged.shape[1]}")

    # Dataset overview for report / EDA context
    # 1) simu&actu.xlsx
    try:
        df_raw = pd.read_excel(RAW_SIMU_ACTU, engine="openpyxl")
        print(
            "[load_data] - simu&actu.xlsx: "
            f"{len(df_raw)} rows, {df_raw.shape[1]} columns. "
            "Plant–month table with simulated wind generation (final_Pred_Adjusted_MWh), "
            "actual monthly generation from EIA-923 (Net_Generation_MWh), and plant metadata "
            "(e.g., Plant Id, Plant State, lat, lon, Date)."
        )
    except Exception as e:
        print(f"[load_data] Warning: failed to read {RAW_SIMU_ACTU}: {e}")

    # 2) gdf_cleaned_extreme_events.gpkg
    try:
        gdf_events = gpd.read_file(RAW_EVENTS)
        print(
            "[load_data] - gdf_cleaned_extreme_events.gpkg: "
            f"{len(gdf_events)} rows, {gdf_events.shape[1]} columns. "
            "NOAA Storm Events geometries with EVENT_ID, EVENT_TYPE, BEGIN/END timestamps, "
            "and intensity measure MAGNITUDE."
        )
    except Exception as e:
        print(f"[load_data] Warning: failed to read {RAW_EVENTS}: {e}")

    # 3) merged CSV itself
    print(
        "[load_data] - wind_plant_month_events.csv: "
        f"{len(df_merged)} rows, {df_merged.shape[1]} columns. "
        "One row per (plant, month) with joined extreme-event information "
        "(Event_IDs, Event_Types, Event_Days, Magnitudes, Has_Weather_Event)."
    )

    state["merged_df"] = df_merged
    return state


# ==============================
# 5. Node: validate_data
# ==============================

def validate_data(state: EnergyAgentState) -> EnergyAgentState:
    """Basic validation: missing fractions for key columns."""
    df = state.get("merged_df")
    if df is None:
        raise RuntimeError("[validate_data] merged_df is missing in state.")

    key_cols = [
        DATE_COL,
        PLANT_ID_COL,
        LAT_COL,
        LON_COL,
        SIM_COL,
        ACT_COL,
        "Has_Weather_Event",
    ]

    missing_info: Dict[str, float] = {}
    for col in key_cols:
        if col in df.columns:
            missing_info[col] = float(df[col].isna().mean())
        else:
            missing_info[col] = 1.0

    print("[validate_data] Validation summary:")
    print(f"[validate_data] Missing fractions: {missing_info}")

    return state


# ==============================
# 6. Node: clean_data
# ==============================

def clean_data(state: EnergyAgentState) -> EnergyAgentState:
    """Normalize Has_Weather_Event to boolean; keep all rows."""
    df = state.get("merged_df")
    if df is None:
        raise RuntimeError("[clean_data] merged_df is missing in state.")

    print("[clean_data] Cleaning steps:")

    df = df.copy()

    if "Has_Weather_Event" in df.columns:
        df["Has_Weather_Event"] = (
            df["Has_Weather_Event"]
            .astype(str)
            .str.strip()
            .map({"True": True, "False": False, "1": True, "0": False})
            .fillna(False)
            .astype(bool)
        )
        print("[clean_data] Normalized Has_Weather_Event to boolean {True, False}.")
    else:
        df["Has_Weather_Event"] = False
        print("[clean_data] Has_Weather_Event missing; filled with False.")

    print(
        f"[clean_data] Final cleaned table: {len(df)} rows "
        f"(starting from {state['merged_df'].shape[0]})."
    )

    state["clean_df"] = df
    return state


# ==============================
# 7. Node: compute_metrics
# ==============================

def compute_metrics(state: EnergyAgentState) -> EnergyAgentState:
    """
    Compute energy-weighted relative errors (percent).

    rel_err_pct = (Simulated - Actual) / Actual * 100

    Outputs:
      - metrics_by_event_type: 7-category Extreme/Normal/Delta errors (%)
        + number of events per group.
      - metrics_event_vs_nonevent: overall aggregate relative error (%) for
        Has_Weather_Event=False vs True.
      - event_level_df: event-level df with duration & magnitude (for EDA).
      - magnitude_stats: correlation between magnitude & error by event category.
      - plant_map_df: plant locations + whether affected + dominant event category.
      - event_counts: table with number of events (unique EVENT_IDs) per group.
      - event_month_distribution: table with counts per (Event_Types, Event_Month).
    """

    df = state.get("clean_df")
    if df is None:
        raise RuntimeError("[compute_metrics] clean_df is missing in state.")

    print(
        f"[compute_metrics] Working on cleaned table: rows={len(df)}, "
        f"cols={df.shape[1]}"
    )

    # Row-level relative error in percent (for info; the main aggregation uses sums)
    df["rel_err_pct"] = (df[SIM_COL] - df[ACT_COL]) / df[ACT_COL].replace(0, np.nan) * 100.0

    # ========= Plant-level info for mapping =========
    plants_unique = df[[PLANT_ID_COL, LAT_COL, LON_COL]].drop_duplicates(subset=[PLANT_ID_COL])
    plant_has_event = (
        df.groupby(PLANT_ID_COL)["Has_Weather_Event"].any().rename("Has_Weather_Event")
    )
    plants_unique = plants_unique.merge(
        plant_has_event,
        left_on=PLANT_ID_COL,
        right_index=True,
        how="left",
    )
    plants_unique["Has_Weather_Event"] = plants_unique["Has_Weather_Event"].fillna(False)

    # ========= Event vs baseline by EVENT_ID =========
    df_event = df[df["Has_Weather_Event"]].copy()
    df_event = df_event.dropna(subset=["Event_IDs"])
    df_event["Event_IDs"] = df_event["Event_IDs"].astype(str).str.split(";")
    df_event = df_event.explode("Event_IDs")
    df_event["Event_IDs"] = df_event["Event_IDs"].str.strip()

    # explode Event_Types to align with Event_IDs
    df_event["Event_Types"] = df_event["Event_Types"].astype(str).str.split(";")
    df_event = df_event.explode("Event_Types")
    df_event["Event_Types"] = df_event["Event_Types"].str.strip()

    # Map detailed event type -> 7 main categories (+ "Other")
    df_event["Event_Group"] = np.where(
        df_event["Event_Types"].isin(MAIN_EVENT_TYPES),
        df_event["Event_Types"],
        "Other",
    )

    # mapping Event_ID -> Event_Group (7 main + Other)
    event_mapping = df_event[["Event_IDs", "Event_Group"]].dropna().drop_duplicates()
    event_mapping_dict = event_mapping.set_index("Event_IDs")["Event_Group"].to_dict()

    # dominant event group per plant (for mapping)
    plant_evt_counts = (
        df_event.groupby([PLANT_ID_COL, "Event_Group"])
        .size()
        .reset_index(name="count")
    )
    plant_main_evt = (
        plant_evt_counts.sort_values([PLANT_ID_COL, "count"], ascending=[True, False])
        .drop_duplicates(subset=[PLANT_ID_COL])
        .rename(columns={"Event_Group": "Main_Event_Type"})
    )
    plant_map_df = plants_unique.merge(
        plant_main_evt[[PLANT_ID_COL, "Main_Event_Type"]],
        on=PLANT_ID_COL,
        how="left",
    )

    # baseline: all no-event months for each plant
    df_no_event = df[~df["Has_Weather_Event"]].copy()
    plant_baseline = df_no_event.groupby(PLANT_ID_COL)[[SIM_COL, ACT_COL]].sum()

    # ========= Load event meta for duration, magnitude, and month =========
    events_meta = gpd.read_file(RAW_EVENTS)[
        [EVENT_ID_COL, BEGIN_DT_COL, END_DT_COL, MAG_COL]
    ].copy()
    events_meta[EVENT_ID_COL] = events_meta[EVENT_ID_COL].astype(str)
    events_meta[BEGIN_DT_COL] = pd.to_datetime(
        events_meta[BEGIN_DT_COL], errors="coerce"
    )
    events_meta[END_DT_COL] = pd.to_datetime(
        events_meta[END_DT_COL], errors="coerce"
    )

    events_meta["Event_Duration_Days"] = (
        (events_meta[END_DT_COL] - events_meta[BEGIN_DT_COL]).dt.total_seconds()
        / (24 * 3600)
    )
    events_meta["Event_Month"] = events_meta[BEGIN_DT_COL].dt.month

    duration_map = (
        events_meta.dropna(subset=[EVENT_ID_COL])
        .drop_duplicates(subset=[EVENT_ID_COL])
        .set_index(EVENT_ID_COL)["Event_Duration_Days"]
        .to_dict()
    )
    magnitude_map = (
        events_meta.dropna(subset=[EVENT_ID_COL])
        .drop_duplicates(subset=[EVENT_ID_COL])
        .set_index(EVENT_ID_COL)[MAG_COL]
        .to_dict()
    )
    month_map = (
        events_meta.dropna(subset=[EVENT_ID_COL])
        .drop_duplicates(subset=[EVENT_ID_COL])
        .set_index(EVENT_ID_COL)["Event_Month"]
        .to_dict()
    )

    # ========= Event-level summary =========
    event_summary: List[Dict[str, Any]] = []

    unique_event_ids = df_event["Event_IDs"].unique()
    print(f"[compute_metrics] Number of unique events with matches: {len(unique_event_ids)}")

    for eid in unique_event_ids:
        df_e = df_event[df_event["Event_IDs"] == eid]
        if df_e.empty:
            continue

        affected_plants = df_e[PLANT_ID_COL].unique()

        total_pred_e = df_e[SIM_COL].sum()
        total_actu_e = df_e[ACT_COL].sum()
        rel_err_e = (
            (total_pred_e - total_actu_e) / total_actu_e * 100.0
            if total_actu_e != 0
            else np.nan
        )

        df_p = plant_baseline.loc[plant_baseline.index.isin(affected_plants)]
        total_pred_n = df_p[SIM_COL].sum()
        total_actu_n = df_p[ACT_COL].sum()
        rel_err_n = (
            (total_pred_n - total_actu_n) / total_actu_n * 100.0
            if total_actu_n != 0
            else np.nan
        )

        event_summary.append(
            {
                "Event_ID": eid,
                "Extreme_Pred_Sum": total_pred_e,
                "Extreme_Actu_Sum": total_actu_e,
                "Extreme_Relative_Error(%)": rel_err_e,
                "Normal_Pred_Sum": total_pred_n,
                "Normal_Actu_Sum": total_actu_n,
                "Normal_Relative_Error(%)": rel_err_n,
                "Event_Types": event_mapping_dict.get(eid, None),  # already grouped
                "Event_Duration_Days": duration_map.get(str(eid), np.nan),
                "Magnitude": magnitude_map.get(str(eid), np.nan),
                "Event_Month": month_map.get(str(eid), np.nan),
            }
        )

    df_event_summary = pd.DataFrame(event_summary).dropna(subset=["Event_Types"])

    # ========= NEW: event counts & month distributions =========
    event_counts = (
        df_event_summary.groupby("Event_Types")["Event_ID"]
        .nunique()
        .reset_index(name="N_events")
    )

    # Month-of-year distribution (1–12). Note: some months may be NaN.
    month_dist = (
        df_event_summary.dropna(subset=["Event_Month"])
        .groupby(["Event_Types", "Event_Month"])["Event_ID"]
        .nunique()
        .reset_index(name="N_events")
    )

    # ========= Aggregate to 7 main event groups =========
    agg = df_event_summary.groupby("Event_Types").agg(
        Extreme_Pred_Sum=("Extreme_Pred_Sum", "sum"),
        Extreme_Actu_Sum=("Extreme_Actu_Sum", "sum"),
        Normal_Pred_Sum=("Normal_Pred_Sum", "sum"),
        Normal_Actu_Sum=("Normal_Actu_Sum", "sum"),
    ).reset_index()

    # add event counts
    agg = agg.merge(event_counts, on="Event_Types", how="left")

    agg["Extreme_Relative_Error(%)"] = (
        (agg["Extreme_Pred_Sum"] - agg["Extreme_Actu_Sum"])
        / agg["Extreme_Actu_Sum"].replace(0, np.nan)
        * 100.0
    )
    agg["Normal_Relative_Error(%)"] = (
        (agg["Normal_Pred_Sum"] - agg["Normal_Actu_Sum"])
        / agg["Normal_Actu_Sum"].replace(0, np.nan)
        * 100.0
    )
    agg["Delta_Relative_Error(%)"] = (
        agg["Extreme_Relative_Error(%)"] - agg["Normal_Relative_Error(%)"]
    )

    # sort by |Delta|
    agg = agg.sort_values(
        "Delta_Relative_Error(%)",
        key=lambda s: s.abs(),
        ascending=False
    ).reset_index(drop=True)

    print("[compute_metrics] Event vs baseline relative error by event group (percent):")
    for _, row in agg.iterrows():
        print(
            f"  {row['Event_Types']}: "
            f"event_rel_err={row['Extreme_Relative_Error(%)']:.3f}%, "
            f"baseline_rel_err={row['Normal_Relative_Error(%)']:.3f}%, "
            f"delta_rel_err={row['Delta_Relative_Error(%)']:.3f}%, "
            f"N_events={int(row['N_events']) if not pd.isna(row['N_events']) else 0}"
        )

    # ========= Overall aggregate: Has_Weather_Event False vs True =========
    df_no_ev_all = df[~df["Has_Weather_Event"]].copy()
    df_ev_all = df[df["Has_Weather_Event"]].copy()

    total_pred_no_ev = df_no_ev_all[SIM_COL].sum()
    total_actu_no_ev = df_no_ev_all[ACT_COL].sum()
    rel_err_no_ev = (
        (total_pred_no_ev - total_actu_no_ev) / total_actu_no_ev * 100.0
        if total_actu_no_ev != 0
        else np.nan
    )

    total_pred_ev = df_ev_all[SIM_COL].sum()
    total_actu_ev = df_ev_all[ACT_COL].sum()
    rel_err_ev = (
        (total_pred_ev - total_actu_ev) / total_actu_ev * 100.0
        if total_actu_ev != 0
        else np.nan
    )

    metrics_event_vs_nonevent = pd.DataFrame(
        {
            "Has_Weather_Event": [False, True],
            "Total_Predicted_MWh": [total_pred_no_ev, total_pred_ev],
            "Total_Actual_MWh": [total_actu_no_ev, total_actu_ev],
            "Aggregate_Relative_Error(%)": [rel_err_no_ev, rel_err_ev],
        }
    )

    print("\n[compute_metrics] Aggregate relative error by event presence (percent):")
    for _, row in metrics_event_vs_nonevent.iterrows():
        label = "No Extreme Weather" if not row["Has_Weather_Event"] else "Extreme Weather"
        print(
            f"  {label}: "
            f"rel_err={row['Aggregate_Relative_Error(%)']:.3f}% "
            f"(Pred={row['Total_Predicted_MWh']:.1f} MWh, "
            f"Actu={row['Total_Actual_MWh']:.1f} MWh)"
        )

    # ========= Magnitude – error correlation (per event group) =========
    mag_stats_rows: List[Dict[str, Any]] = []
    for etype, sub in df_event_summary.groupby("Event_Types"):
        sub_use = sub.dropna(subset=["Magnitude", "Extreme_Relative_Error(%)"])
        if len(sub_use) < 3:
            continue
        mag = sub_use["Magnitude"].astype(float)
        err = sub_use["Extreme_Relative_Error(%)"].astype(float)
        if mag.nunique() < 2 or err.nunique() < 2:
            continue
        corr = float(np.corrcoef(mag, err)[0, 1])
        mag_stats_rows.append(
            {
                "Event_Types": etype,
                "N_events_with_magnitude": len(sub_use),
                "Corr_Magnitude_vs_ExtremeRelErr": corr,
                "Mean_Magnitude": float(mag.mean()),
                "Mean_ExtremeRelErr(%)": float(err.mean()),
            }
        )

    mag_stats_df = pd.DataFrame(mag_stats_rows)

    # Store in state
    state["metrics_by_event_type"] = agg
    state["metrics_event_vs_nonevent"] = metrics_event_vs_nonevent
    state["event_level_df"] = df_event_summary
    state["magnitude_stats"] = mag_stats_df
    state["plant_map_df"] = plant_map_df
    state["event_counts"] = event_counts
    state["event_month_distribution"] = month_dist

    return state


# ==============================
# 8. Node: reflect_on_metrics
# ==============================

def reflect_on_metrics(state: EnergyAgentState) -> EnergyAgentState:
    metrics_event = state.get("metrics_by_event_type")
    metrics_ev_flag = state.get("metrics_event_vs_nonevent")
    event_level_df = state.get("event_level_df")
    magnitude_stats = state.get("magnitude_stats")
    event_counts = state.get("event_counts")
    event_month_dist = state.get("event_month_distribution")

    event_table = ""
    if isinstance(metrics_event, pd.DataFrame) and not metrics_event.empty:
        event_table = metrics_event[
            [
                "Event_Types",
                "Extreme_Relative_Error(%)",
                "Normal_Relative_Error(%)",
                "Delta_Relative_Error(%)",
                "N_events",
            ]
        ].to_string(index=False)

    flag_table = ""
    if isinstance(metrics_ev_flag, pd.DataFrame) and not metrics_ev_flag.empty:
        flag_table = metrics_ev_flag.to_string(index=False)

    duration_table = ""
    if isinstance(event_level_df, pd.DataFrame) and not event_level_df.empty:
        dur_stats = (
            event_level_df.groupby("Event_Types")["Event_Duration_Days"]
            .median()
            .reset_index(name="Median_Event_Duration_Days")
        )
        duration_table = dur_stats.to_string(index=False)

    mag_table = ""
    if isinstance(magnitude_stats, pd.DataFrame) and not magnitude_stats.empty:
        mag_table = magnitude_stats.to_string(index=False)

    counts_table = ""
    if isinstance(event_counts, pd.DataFrame) and not event_counts.empty:
        counts_table = event_counts.to_string(index=False)

    month_dist_table = ""
    if isinstance(event_month_dist, pd.DataFrame) and not event_month_dist.empty:
        month_dist_table = event_month_dist.sort_values(
            ["Event_Types", "Event_Month"]
        ).to_string(index=False)

    prompt = f"""
You are an energy systems researcher.

We analyze monthly wind generation across US wind plants.
Relative error in PERCENT is defined as:

    rel_err_pct = (Simulated - Actual) / Actual * 100

Positive values mean the simulation over-predicts generation;
negative values mean it under-predicts.

Using spatial and temporal matching, we associate wind plants with NOAA
extreme weather events. For each EVENT_GROUP (7 main types plus Other), we derive
energy-weighted relative errors (in %):

[event-type relative error table]
{event_table}

We also compute energy-weighted aggregate relative error for all months with
no extreme events vs all months with extreme events:

[no-event vs event table]
{flag_table}

For each event group, we summarize typical event durations (median days):

[duration summary by event type]
{duration_table}

For events with non-missing magnitude, we compute the correlation between
magnitude and Extreme_Relative_Error(%):

[magnitude–error correlation]
{mag_table}

We also compute, at the EVENT level (unique EVENT_ID):

1) The number of events per group:
[event counts by group]
{counts_table}

2) The month-of-year distribution of events (based on BEGIN_DATE_TIME.month):
[event month distribution]
{month_dist_table}

Please:
1. Explain which event groups show the largest additional relative error under extreme conditions
   (Delta_Relative_Error(%)), and interpret the sign & magnitude physically.
2. Compare the aggregate relative error for "No Extreme Weather" vs "Extreme Weather"
   and explain what this says about model bias during extremes.
3. Comment on which event groups are most frequent in terms of N_events and whether
   the groups with the largest bias are also the most common.
4. Discuss the main seasonal patterns: which event groups are concentrated in winter,
   which are more shoulder-season or summer, and how that interacts with wind plant
   operating conditions.
5. Discuss whether longer-duration events tend to be associated with larger
   relative errors, and whether this pattern is consistent across event groups.
6. Discuss whether event magnitude appears to systematically increase or decrease
   Extreme_Relative_Error(%), using the correlation table as evidence.
7. Point out key limitations or potential confounders (monthly aggregation, overlapping events,
   plant-level heterogeneity, missing magnitude information, uneven event sampling, etc.).
8. Suggest 2–3 follow-up analyses that would make this event-type comparison more robust.

Write your reflection as a concise but technical mini-essay (not bullet points).
"""

    response = llm.invoke(prompt)
    critique_text = response.content if hasattr(response, "content") else str(response)

    print("[reflect_on_metrics] Critique summary (preview):")
    print(critique_text[:800])

    state["critique"] = critique_text
    return state


# ==============================
# 9. Node: improvement_cycle
# ==============================

def improvement_cycle(state: EnergyAgentState) -> EnergyAgentState:
    """Ask LLM for improvement / future extension ideas."""
    critique = state.get("critique") or ""
    metrics_event = state.get("metrics_by_event_type")
    metrics_ev_flag = state.get("metrics_event_vs_nonevent")

    event_table = ""
    if isinstance(metrics_event, pd.DataFrame) and not metrics_event.empty:
        event_table = metrics_event[
            [
                "Event_Types",
                "Extreme_Relative_Error(%)",
                "Normal_Relative_Error(%)",
                "Delta_Relative_Error(%)",
                "N_events",
            ]
        ].to_string(index=False)

    flag_table = ""
    if isinstance(metrics_ev_flag, pd.DataFrame) and not metrics_ev_flag.empty:
        flag_table = metrics_ev_flag.to_string(index=False)

    prompt = f"""
You are now asked to propose an improvement cycle for this agent.

We have the following event-group metrics:
{event_table}

And the following event vs non-event aggregate metrics:
{flag_table}

The current reflection text is:
{critique}

Please propose:
1. 3–5 concrete follow-up analyses (e.g., stratifying by region, plant size,
   turbine type, or co-occurring events).
2. Ideas for additional data features that could help explain remaining errors.
3. Suggestions for monitoring / guardrail checks to detect pathological outputs
   or unstable model behavior in future runs.
4. How you would prioritize these improvements for a typical CEE 322 final project
   (what to do first if time is limited).

Write in 2–3 paragraphs plus a short bullet list of prioritized next steps.
"""

    response = llm.invoke(prompt)
    notes = response.content if hasattr(response, "content") else str(response)

    print("[improvement_cycle] Improvement notes (preview):")
    print(notes[:800])

    state["improvement_notes"] = notes
    return state


# ==============================
# 10. Node: generate_visualizations
# ==============================

def generate_visualizations(state: EnergyAgentState) -> EnergyAgentState:
    """
    Generate maps + plots.

    Maps:
      - US basemap (country polygon; optional state polygons if provided)
      - All plants, and plants colored by dominant event group.

    Plots:
      - Delta_Relative_Error(%) by event group
      - Extreme vs Normal relative error by event group
      - Aggregate relative error: no-event vs event months
      - Duration vs relative error per event group
      - Magnitude vs relative error per event group
      - NEW: N_events per event group
      - NEW: Month-of-year distribution of events (overall + per group)
    """
    reports_dir = PROJECT_ROOT / "reports"
    figs_dir = reports_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    metrics_event = state.get("metrics_by_event_type")
    metrics_ev_flag = state.get("metrics_event_vs_nonevent")
    event_level_df = state.get("event_level_df")
    plant_map_df = state.get("plant_map_df")
    event_counts = state.get("event_counts")
    event_month_dist = state.get("event_month_distribution")

    # ---------- (A) Maps ----------
    if isinstance(plant_map_df, pd.DataFrame) and not plant_map_df.empty:
        gdf_plants = gpd.GeoDataFrame(
            plant_map_df.copy(),
            geometry=gpd.points_from_xy(plant_map_df[LON_COL], plant_map_df[LAT_COL]),
            crs="EPSG:4326",
        )

        # Try to load Natural Earth outline (GeoPandas <1.0 had it built-in; now may fail)
        us = None
        try:
            # This will fail on GeoPandas>=1.0 but is safe inside try/except
            world = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
            us = world[world["name"] == "United States of America"]
            if us.crs != gdf_plants.crs:
                us = us.to_crs(gdf_plants.crs)
        except Exception as e:
            print(
                "[generate_visualizations] Warning: failed to load Natural Earth basemap:",
                e,
            )

        # Optional: US states shapefile (if the user ever provides data/us_states.shp)
        states = None
        if US_STATES_SHP.exists():
            try:
                states = gpd.read_file(US_STATES_SHP)
                if states.crs is not None and states.crs != gdf_plants.crs:
                    states = states.to_crs(gdf_plants.crs)
                print(
                    f"[generate_visualizations] Loaded US states shapefile from {US_STATES_SHP}"
                )
            except Exception as e:
                print(
                    "[generate_visualizations] Warning: failed to load US states shapefile:",
                    e,
                )
                states = None
        else:
            print(
                f"[generate_visualizations] No US states shapefile at {US_STATES_SHP}. "
                "State boundaries will NOT be drawn (only country outline if available)."
            )

        # Common map extent
        margin_deg = 2.0
        minx, miny, maxx, maxy = gdf_plants.total_bounds
        x_min = minx - margin_deg
        x_max = maxx + margin_deg
        y_min = miny - margin_deg
        y_max = maxy + margin_deg

        # 1) All plants map
        out_map_all = figs_dir / "plants_map_all.png"
        fig, ax = plt.subplots(figsize=(9, 5))

        if us is not None and not us.empty:
            us.plot(
                ax=ax,
                facecolor="#e0e7f4",
                edgecolor="#555555",
                linewidth=0.8,
            )

        if states is not None and not states.empty:
            states.boundary.plot(ax=ax, linewidth=0.5, color="#777777")

        gdf_plants.plot(ax=ax, markersize=6, alpha=0.9, color="#264e86")

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title("US wind plants – plant-level locations")
        fig.tight_layout()
        fig.savefig(out_map_all, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[generate_visualizations] Saved {out_map_all}")

        # 2) Plants with extreme events, colored by main event group
        out_map_evt = figs_dir / "plants_map_by_event_type.png"
        fig2, ax2 = plt.subplots(figsize=(9, 5))

        if us is not None and not us.empty:
            us.plot(
                ax=ax2,
                facecolor="#f3f5fa",
                edgecolor="#555555",
                linewidth=0.8,
            )
        if states is not None and not states.empty:
            states.boundary.plot(ax=ax2, linewidth=0.5, color="#777777")

        # non-event plants in light grey
        sub_none = gdf_plants[~gdf_plants["Has_Weather_Event"]]
        if not sub_none.empty:
            sub_none.plot(
                ax=ax2,
                markersize=4,
                alpha=0.3,
                color="#bbbbbb",
                label="No extreme events",
            )

        subset = gdf_plants[gdf_plants["Has_Weather_Event"]].copy()
        if not subset.empty:
            subset["Main_Event_Type"] = subset["Main_Event_Type"].fillna("Other")
            types = subset["Main_Event_Type"].unique()
            for et in types:
                sub_et = subset[subset["Main_Event_Type"] == et]
                sub_et.plot(
                    ax=ax2,
                    markersize=10,
                    alpha=0.9,
                    label=str(et),
                )

        ax2.set_xlim(x_min, x_max)
        ax2.set_ylim(y_min, y_max)
        ax2.set_aspect("equal", adjustable="box")
        ax2.set_xlabel("Longitude")
        ax2.set_ylabel("Latitude")
        ax2.set_title("Wind plants affected by extreme weather (7 main event groups)")
        ax2.legend(fontsize=7, loc="upper right", frameon=True)
        fig2.tight_layout()
        fig2.savefig(out_map_evt, dpi=300, bbox_inches="tight")
        plt.close(fig2)
        print(f"[generate_visualizations] Saved {out_map_evt}")

    # ---------- (B) Event-group relative error bar charts ----------
    if isinstance(metrics_event, pd.DataFrame) and not metrics_event.empty:
        out_path = figs_dir / "delta_relative_error_by_event_type.png"
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(metrics_event["Event_Types"], metrics_event["Delta_Relative_Error(%)"])
        ax.set_xticks(np.arange(len(metrics_event["Event_Types"])))
        ax.set_xticklabels(metrics_event["Event_Types"], rotation=45, ha="right")
        ax.set_ylabel("Delta relative error (percentage points)")
        ax.set_title("Additional relative error under extreme events by group")
        fig.tight_layout()
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[generate_visualizations] Saved {out_path}")

        out_path2 = figs_dir / "event_vs_baseline_relative_error_by_event_type.png"
        x = np.arange(len(metrics_event))
        width = 0.35
        fig2, ax2 = plt.subplots(figsize=(9, 5))
        ax2.bar(
            x - width / 2,
            metrics_event["Extreme_Relative_Error(%)"],
            width,
            label="Extreme months",
        )
        ax2.bar(
            x + width / 2,
            metrics_event["Normal_Relative_Error(%)"],
            width,
            label="Normal months",
        )
        ax2.set_xticks(x)
        ax2.set_xticklabels(metrics_event["Event_Types"], rotation=45, ha="right")
        ax2.set_ylabel("Energy-weighted relative error (%)")
        ax2.set_title("Extreme vs normal relative error by event group")
        ax2.legend()
        fig2.tight_layout()
        fig2.savefig(out_path2, dpi=300, bbox_inches="tight")
        plt.close(fig2)
        print(f"[generate_visualizations] Saved {out_path2}")

    # ---------- (C) Aggregate event vs non-event ----------
    if isinstance(metrics_ev_flag, pd.DataFrame) and not metrics_ev_flag.empty:
        out_path3 = figs_dir / "aggregate_relative_error_event_vs_nonevent.png"
        fig, ax = plt.subplots(figsize=(6, 4))
        labels = metrics_ev_flag["Has_Weather_Event"].map(
            {False: "No Extreme Weather", True: "Extreme Weather"}
        )
        values = metrics_ev_flag["Aggregate_Relative_Error(%)"]
        ax.bar(labels, values)
        ax.set_ylabel("Aggregate relative error (%)")
        ax.set_title("Aggregate relative error: no-event vs event months")
        fig.tight_layout()
        fig.savefig(out_path3, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[generate_visualizations] Saved {out_path3}")

    # ---------- (D) Duration & Magnitude vs relative error ----------
    if isinstance(event_level_df, pd.DataFrame) and not event_level_df.empty:
        for etype, sub in event_level_df.groupby("Event_Types"):
            sub_use = sub.dropna(subset=["Event_Duration_Days", "Extreme_Relative_Error(%)"])
            if len(sub_use) < 5:
                continue
            fname = f"duration_vs_relerr_{_slugify(etype)}.png"
            out_scatter = figs_dir / fname
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(
                sub_use["Event_Duration_Days"],
                sub_use["Extreme_Relative_Error(%)"],
                s=10,
            )
            ax.set_xlabel("Event duration (days)")
            ax.set_ylabel("Extreme-period relative error (%)")
            ax.set_title(f"Duration vs relative error – {etype}")
            fig.tight_layout()
            fig.savefig(out_scatter, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"[generate_visualizations] Saved {out_scatter}")

        for etype, sub in event_level_df.groupby("Event_Types"):
            sub_use = sub.dropna(subset=["Magnitude", "Extreme_Relative_Error(%)"])
            if len(sub_use) < 5:
                continue
            fname = f"magnitude_vs_relerr_{_slugify(etype)}.png"
            out_scatter2 = figs_dir / fname
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(
                sub_use["Magnitude"].astype(float),
                sub_use["Extreme_Relative_Error(%)"].astype(float),
                s=10,
            )
            ax.set_xlabel("Event magnitude")
            ax.set_ylabel("Extreme-period relative error (%)")
            ax.set_title(f"Magnitude vs relative error – {etype}")
            fig.tight_layout()
            fig.savefig(out_scatter2, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"[generate_visualizations] Saved {out_scatter2}")

    # ---------- (E) NEW: event counts & month distributions ----------
    if isinstance(event_counts, pd.DataFrame) and not event_counts.empty:
        out_counts = figs_dir / "event_counts_by_type.png"
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(event_counts["Event_Types"], event_counts["N_events"])
        ax.set_xticks(np.arange(len(event_counts["Event_Types"])))
        ax.set_xticklabels(event_counts["Event_Types"], rotation=45, ha="right")
        ax.set_ylabel("Number of events (unique EVENT_ID)")
        ax.set_title("Number of extreme events by group")
        fig.tight_layout()
        fig.savefig(out_counts, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[generate_visualizations] Saved {out_counts}")

    if isinstance(event_month_dist, pd.DataFrame) and not event_month_dist.empty:
        # overall multi-series plot
        out_month_all = figs_dir / "event_month_distribution_all.png"
        fig, ax = plt.subplots(figsize=(9, 5))

        pivot = (
            event_month_dist.pivot(
                index="Event_Month", columns="Event_Types", values="N_events"
            )
            .fillna(0)
            .sort_index()
        )

        for col in pivot.columns:
            ax.plot(
                pivot.index,
                pivot[col],
                marker="o",
                label=str(col),
            )

        ax.set_xticks(range(1, 13))
        ax.set_xlabel("Month")
        ax.set_ylabel("Number of events (unique EVENT_ID)")
        ax.set_title("Seasonal distribution of extreme events by group")
        ax.legend(fontsize=7, loc="upper right", frameon=True)
        fig.tight_layout()
        fig.savefig(out_month_all, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[generate_visualizations] Saved {out_month_all}")

        # per-group month histograms
        for etype, sub in event_month_dist.groupby("Event_Types"):
            fname = f"event_month_hist_{_slugify(etype)}.png"
            out_hist = figs_dir / fname
            fig, ax = plt.subplots(figsize=(6, 4))
            sub_sorted = sub.sort_values("Event_Month")
            ax.bar(sub_sorted["Event_Month"], sub_sorted["N_events"])
            ax.set_xticks(range(1, 13))
            ax.set_xlabel("Month")
            ax.set_ylabel("Number of events (unique EVENT_ID)")
            ax.set_title(f"Monthly distribution of events – {etype}")
            fig.tight_layout()
            fig.savefig(out_hist, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"[generate_visualizations] Saved {out_hist}")

    return state


# ==============================
# 11. Node: draft_report
# ==============================

def draft_report(state: EnergyAgentState) -> EnergyAgentState:
    metrics_event = state.get("metrics_by_event_type")
    metrics_ev_flag = state.get("metrics_event_vs_nonevent")
    critique = state.get("critique") or ""
    improvement_notes = state.get("improvement_notes") or ""

    event_table = ""
    if isinstance(metrics_event, pd.DataFrame) and not metrics_event.empty:
        event_table = metrics_event[
            [
                "Event_Types",
                "N_events",
                "Extreme_Relative_Error(%)",
                "Normal_Relative_Error(%)",
                "Delta_Relative_Error(%)",
            ]
        ].to_string(index=False)

    flag_table = ""
    if isinstance(metrics_ev_flag, pd.DataFrame) and not metrics_ev_flag.empty:
        flag_table = metrics_ev_flag.to_string(index=False)

    prompt = f"""
You are writing a detailed research-style summary for a graduate energy systems class project.

The agent:
- Matches US wind plants' monthly generation with NOAA extreme weather events
  using spatial overlap and BEGIN_YEARMONTH / END_YEARMONTH.
- Aggregates back to one row per plant-month, with string lists of
  Event_IDs / Event_Types / Event_Days / Magnitudes and a Has_Weather_Event flag.
- Maps detailed NOAA event types into 7 main groups:
  Hurricane (Typhoon), Blizzard, Extreme Cold/Wind Chill, Heavy Snow,
  Cold/Wind Chill, Winter Storm, Ice Storm (plus an Other category).
- Defines energy-weighted relative error in percent as:
      rel_err_pct = (Simulated - Actual) / Actual * 100.
- For each event, compares relative error during extreme months
  to a baseline of all non-event months for the same plants, then aggregates by
  event group to obtain:
      N_events (unique EVENT_ID),
      Extreme_Relative_Error(%), Normal_Relative_Error(%),
      Delta_Relative_Error(%).
- Computes aggregate relative error for all no-event months vs all event months.
- Generates figures:
  1) reports/figures/plants_map_all.png
  2) reports/figures/plants_map_by_event_type.png
  3) reports/figures/delta_relative_error_by_event_type.png
  4) reports/figures/event_vs_baseline_relative_error_by_event_type.png
  5) reports/figures/aggregate_relative_error_event_vs_nonevent.png
  6) reports/figures/duration_vs_relerr_*.png
  7) reports/figures/magnitude_vs_relerr_*.png
  8) reports/figures/event_counts_by_type.png
  9) reports/figures/event_month_distribution_all.png
 10) reports/figures/event_month_hist_*.png

Here are the event-group metrics:
{event_table}

Here are the aggregate no-event vs event metrics:
{flag_table}

Internal critique and reflection:
{critique}

Improvement / future work notes:
{improvement_notes}

Write 4–7 coherent paragraphs that:
1. Describe the three datasets, the spatial/temporal matching logic, and how we obtain
   one row per plant-month with aggregated event information.
2. Explain the definition of energy-weighted relative error (%), and how to interpret positive
   and negative values in terms of model bias.
3. Highlight which of the seven main event groups show the largest Delta_Relative_Error(%),
   and what this implies about model performance under different extremes. Explicitly mention
   both their relative errors and how many events (N_events) each group contains.
4. Compare overall model bias in "No Extreme Weather" vs "Extreme Weather" months,
   explaining whether extremes systematically amplify over-prediction and what this means
   in terms of energy volumes (MWh).
5. Summarize the spatial exposure patterns (from the maps), and the seasonal patterns from the
   month-of-year histograms, commenting on which event types are concentrated in winter or
   shoulder seasons and how that aligns with physical expectations.
6. Briefly describe what the duration vs relative error and magnitude vs relative error plots show,
   and whether we see systematic relationships.
7. Acknowledge key limitations (monthly aggregation, overlapping events,
   plant heterogeneity, missing magnitudes) and connect them to the critique above.
8. Outline 2–3 concrete directions for improving the analysis, consistent with the
   improvement notes, but phrased as future research.

Use clear, precise technical language appropriate for a graduate-level report.
"""

    response = llm.invoke(prompt)
    report_text = response.content if hasattr(response, "content") else str(response)

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    out_path = reports_dir / "wind_extreme_report.txt"

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"[draft_report] Saved text report to {out_path}")

    state["report"] = report_text
    return state


# ==============================
# 12. Node: final_review
# ==============================

def final_review(state: EnergyAgentState) -> EnergyAgentState:
    """LLM-based sanity check of the report vs metrics; append guardrail section."""
    report = state.get("report") or ""
    metrics_event = state.get("metrics_by_event_type")
    metrics_ev_flag = state.get("metrics_event_vs_nonevent")

    event_table = ""
    if isinstance(metrics_event, pd.DataFrame) and not metrics_event.empty:
        event_table = metrics_event[
            [
                "Event_Types",
                "N_events",
                "Extreme_Relative_Error(%)",
                "Normal_Relative_Error(%)",
                "Delta_Relative_Error(%)",
            ]
        ].to_string(index=False)

    flag_table = ""
    if isinstance(metrics_ev_flag, pd.DataFrame) and not metrics_ev_flag.empty:
        flag_table = metrics_ev_flag.to_string(index=False)

    prompt = f"""
You are performing a final review of the following report produced by an AI agent.

Report:
\"\"\"{report}\"\"\"

Key quantitative tables are:
[event-group metrics]
{event_table}

[event vs non-event metrics]
{flag_table}

Please:
1. Check whether the main numerical claims in the report are consistent with the tables
   (e.g., ranking of Delta_Relative_Error, aggregate relative errors, etc.).
2. List 3–6 sanity checks and state if they pass or fail.
3. Identify any sentences that may be exaggerated, overly speculative, or go beyond
   what the tables strictly support (e.g., strong causal claims or strong wording).
4. Write a short review note (1–2 paragraphs) advising a human reader how to interpret
   the report: which parts are solid, which are more speculative.

Write the output in a structured way with headings:
\"Sanity Checks\", \"Potentially Exaggerated or Speculative Statements\", \"Review Note\".
"""

    response = llm.invoke(prompt)
    review_text = response.content if hasattr(response, "content") else str(response)

    print("[final_review] Review notes (preview):")
    print(review_text[:800])

    # Append to report and save as a second file
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    out_path = reports_dir / "wind_extreme_report_with_review.txt"
    combined = report + "\n\n===== Final Review & Guardrails =====\n" + review_text

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(combined)

    print(f"[final_review] Saved report with review to {out_path}")

    state["review_notes"] = review_text
    state["report"] = combined
    return state


# ==============================
# 13. Build & compile LangGraph
# ==============================

def compile_agent():
    graph = StateGraph(EnergyAgentState)

    graph.add_node("prepare_data", prepare_data)
    graph.add_node("load_data", load_data)
    graph.add_node("validate_data", validate_data)
    graph.add_node("clean_data", clean_data)
    graph.add_node("compute_metrics", compute_metrics)
    graph.add_node("reflect_on_metrics", reflect_on_metrics)
    graph.add_node("improvement_cycle", improvement_cycle)
    graph.add_node("generate_visualizations", generate_visualizations)
    graph.add_node("draft_report", draft_report)
    graph.add_node("final_review", final_review)

    graph.add_edge(START, "prepare_data")
    graph.add_edge("prepare_data", "load_data")
    graph.add_edge("load_data", "validate_data")
    graph.add_edge("validate_data", "clean_data")
    graph.add_edge("clean_data", "compute_metrics")
    graph.add_edge("compute_metrics", "reflect_on_metrics")
    graph.add_edge("reflect_on_metrics", "improvement_cycle")
    graph.add_edge("improvement_cycle", "generate_visualizations")
    graph.add_edge("generate_visualizations", "draft_report")
    graph.add_edge("draft_report", "final_review")
    graph.add_edge("final_review", END)

    return graph.compile()


# ==============================
# 14. Main runner
# ==============================

def main() -> None:
    print("Running wind–extreme-event analysis agent...\n")

    agent = compile_agent()
    result = agent.invoke({})

    print("\n=== Agent finished. Report preview ===\n")
    report = result.get("report", "")
    print(str(report)[:2000])


if __name__ == "__main__":
    main()
