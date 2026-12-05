import ast
import re
import numpy as np
import pandas as pd
from scipy.stats import kendalltau


SURFACE_WATER_SHEET = "surfaceWaterBodies_annual"
MWS_VILLAGES_SHEET = "mws_intersect_villages"
LIVESTOCK_SHEET = "livestock"
NREGA_SHEET = "nrega_annual"
RIVER_SHEET = "river"

UID_CANDIDATES = ["UID", "uid", "mws_id", "MWS UID"]
VILLAGE_ID_CANDIDATES = ["village_id", "Village ID", "index"]

# Thresholds
WATER_RATIO_THRESHOLD = 0.30
WATER_AREA_TREND_THRESHOLD = 0.7       # hectares/year
ANIMAL_LOAD_THRESHOLD = 2500
NREGA_SWC_THRESHOLD = 20


def read_sheet(excel_file, sheet_name, required=True):
    """Read a sheet. Return None when an optional sheet is unavailable."""
    try:
        return pd.read_excel(excel_file, sheet_name=sheet_name)
    except (ValueError, KeyError) as exc:
        if required:
            raise ValueError(
                f"Could not read required sheet '{sheet_name}' "
                f"from {excel_file}: {exc}"
            ) from exc
        return None


def find_column(df, candidates):
    """Find a column using case- and whitespace-insensitive matching."""
    lookup = {str(column).strip().lower(): column for column in df.columns}
    for candidate in candidates:
        actual = lookup.get(candidate.strip().lower())
        if actual is not None:
            return actual
    return None


def get_row(df, uid, uid_candidates=UID_CANDIDATES):
    """Return the first row for a UID, or None if it is absent."""
    uid_column = find_column(df, uid_candidates)
    if uid_column is None:
        raise ValueError(
            f"No UID column found. Available columns: {list(df.columns)}"
        )

    matches = df[uid_column].astype(str).str.strip() == str(uid).strip()
    if not matches.any():
        return None
    return df.loc[matches].iloc[0]


def get_year_columns(df, prefix):
    """Get annual columns matching prefixYYYY-YYYY, in chronological order."""
    pattern = re.compile(rf"^{re.escape(prefix)}(\d{{4}})-\d{{4}}$")
    columns = []
    for column in df.columns:
        match = pattern.match(str(column).strip())
        if match:
            columns.append((int(match.group(1)), column))
    return [column for _, column in sorted(columns)]


def numeric_value(value):
    return pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]


def calculate_water_ratio(row, df):
    """
    Calculate mean(rabi water area / kharif water area).
    The rabi area is stored in rabi_area_in_ha_YYYY-YYYY.
    The kharif area is stored in kharif_area_in_ha_YYYY-YYYY.
    Columns are paired chronologically by position.
    """
    rabi_columns = get_year_columns(df, "rabi_area_in_ha_")
    kharif_columns = get_year_columns(df, "kharif_area_in_ha_")

    ratios = []
    for rabi_col, kharif_col in zip(rabi_columns, kharif_columns):
        rabi_area = numeric_value(row[rabi_col])
        kharif_area = numeric_value(row[kharif_col])
        if pd.notna(rabi_area) and pd.notna(kharif_area) and kharif_area > 0:
            ratios.append(float(rabi_area / kharif_area))

    return float(np.mean(ratios)) if ratios else np.nan


def get_total_area_series(row, df):
    """Return valid (column, area) values in chronological order."""
    columns = get_year_columns(df, "total_area_in_ha_")
    values = []
    for column in columns:
        value = numeric_value(row[column])
        if pd.notna(value) and np.isfinite(value):
            values.append((column, float(value)))
    return values


def trend_mann_kendall(area_series):
    """Return Kendall tau, p-value, and Sen's slope in hectares/year."""
    years = []
    areas = []
    for column, area in area_series:
        match = re.search(r"(\d{4})-\d{4}$", str(column))
        if match:
            years.append(int(match.group(1)))
            areas.append(float(area))

    if len(areas) < 2:
        return {
            "kendall_tau": np.nan,
            "mann_kendall_p_value": np.nan,
            "sen_slope_ha_per_year": np.nan,
        }

    tau, p_value = kendalltau(years, areas)
    slopes = [
        (areas[j] - areas[i]) / (years[j] - years[i])
        for i in range(len(areas))
        for j in range(i + 1, len(areas))
        if years[j] != years[i]
    ]
    return {
        "kendall_tau": float(tau) if pd.notna(tau) else np.nan,
        "mann_kendall_p_value": (
            float(p_value) if pd.notna(p_value) else np.nan
        ),
        "sen_slope_ha_per_year": (
            float(np.median(slopes)) if slopes else np.nan
        ),
    }


def parse_village_ids(value):
    """Parse Village IDs stored as a Python-list-like string or list."""
    if isinstance(value, (list, tuple, set, np.ndarray)):
        raw_ids = list(value)
    elif pd.isna(value):
        return []
    else:
        try:
            parsed = ast.literal_eval(str(value))
            raw_ids = list(parsed) if isinstance(
                parsed, (list, tuple, set)
            ) else []
        except (ValueError, SyntaxError):
            return []

    village_ids = []
    for village_id in raw_ids:
        if pd.notna(village_id):
            village_ids.append(str(village_id).strip())
    return village_ids


def get_village_ids(excel_file, uid):
    """Get the village IDs intersecting this MWS."""
    df = read_sheet(excel_file, MWS_VILLAGES_SHEET)
    row = get_row(df, uid)
    if row is None:
        return []

    village_column = find_column(df, ["Village IDs", "village_ids"])
    if village_column is None:
        raise ValueError(
            f"'Village IDs' column not found in {MWS_VILLAGES_SHEET}. "
            f"Available columns: {list(df.columns)}"
        )
    return parse_village_ids(row[village_column])


def calculate_max_animal_load(excel_file, uid):
    """
    Calculate max(large_animals * 3 + small_animals) across
    all villages intersecting the MWS.

    The village number is matched against the livestock sheet's 'index'
    column, as specified.
    """
    village_ids = get_village_ids(excel_file, uid)
    if not village_ids:
        return np.nan

    livestock_df = read_sheet(excel_file, LIVESTOCK_SHEET)
    village_column = find_column(livestock_df, VILLAGE_ID_CANDIDATES)
    if village_column is None:
        raise ValueError(
            f"No village identifier column found in '{LIVESTOCK_SHEET}'. "
            f"Expected one of {VILLAGE_ID_CANDIDATES}; "
            f"available columns: {list(livestock_df.columns)}"
        )

    large_column = find_column(livestock_df, ["large_animals_total"])
    small_column = find_column(livestock_df, ["small_animals_total"])
    if large_column is None or small_column is None:
        raise ValueError(
            "Could not find large_animals_total and/or "
            f"small_animals_total in '{LIVESTOCK_SHEET}'."
        )

    village_keys = set(village_ids)
    livestock_ids = livestock_df[village_column].astype(str).str.strip()
    matched = livestock_df[livestock_ids.isin(village_keys)].copy()

    if matched.empty:
        return np.nan

    large = pd.to_numeric(matched[large_column], errors="coerce")
    small = pd.to_numeric(matched[small_column], errors="coerce")
    loads = large * 3 + small
    loads = loads.dropna()

    return float(loads.max()) if not loads.empty else np.nan


def get_swc_count(excel_file, uid):
    """Sum all annual SWC count columns for this MWS."""
    df = read_sheet(excel_file, NREGA_SHEET)
    row = get_row(df, uid, ["mws_id", "UID", "uid", "MWS UID"])
    if row is None:
        return np.nan

    columns = [
        column for column in df.columns
        if re.match(
            r"^Soil and water\s+conservation_count_\d{4}",
            str(column).strip(),
            flags=re.IGNORECASE,
        )
    ]
    if not columns:
        return np.nan

    values = pd.to_numeric(row[columns], errors="coerce")
    return float(values.sum()) if values.notna().any() else np.nan


def check_river(excel_file, uid):
    """
    Return True when the UID is absent from the river sheet (no river).
    If the river sheet is missing, print a warning and return False,
    since absence of the sheet cannot establish that the MWS has no river.
    """
    river_df = read_sheet(excel_file, RIVER_SHEET, required=False)
    if river_df is None:
        print(
            f"Warning: river sheet '{RIVER_SHEET}' not found in "
            f"{excel_file}; sig_05 set to False."
        )
        return False

    uid_column = find_column(river_df, ["UID", "uid", "mws_id"])
    if uid_column is None:
        print(
            f"Warning: no UID column in river sheet of {excel_file}; "
            "sig_05 set to False."
        )
        return False

    has_river = (
        river_df[uid_column].astype(str).str.strip()
        == str(uid).strip()
    ).any()
    return not bool(has_river)


def compute_signals(excel_file, uid):
    """
    Livestock-water signals.

    sig_01: mean(rabi water area / kharif water area) < 0.30
    sig_02: Sen's slope of total water-surface area < 1 ha/year
    sig_03: max(large_animals * 3 + small_animals) across intersecting
            villages > 300
    sig_04: sum of annual NREGA soil-and-water-conservation counts < 50
    sig_05: UID is absent from the river sheet

    final_signal = sig_03 AND (sig_01 OR (sig_02 AND (sig_04 OR sig_05)))

    intensity counts the four components:
        sig_03
        sig_03 AND sig_01
        sig_03 AND sig_02 AND sig_04
        sig_03 AND sig_02 AND sig_05
    Maximum intensity = 4.
    """
    surface_df = read_sheet(excel_file, SURFACE_WATER_SHEET)
    surface_row = get_row(surface_df, uid)

    if surface_row is None:
        print(
            f"UID {uid} not found in sheet '{SURFACE_WATER_SHEET}' "
            f"of {excel_file}."
        )
        return {
            "sig_01": False,
            "sig_02": False,
            "sig_03": False,
            "sig_04": False,
            "sig_05": False,
            "final_signal": False,
            "intensity": 0,
        }

    # Signal 1: mean rabi/kharif water-surface-area ratio.
    mean_ratio = calculate_water_ratio(surface_row, surface_df)
    sig_01 = (
        bool(mean_ratio < WATER_RATIO_THRESHOLD)
        if pd.notna(mean_ratio) else False
    )
    # print(mean_ratio)

    # Signal 2: Sen's slope of annual total water-surface area.
    area_series = get_total_area_series(surface_row, surface_df)
    trend_results = trend_mann_kendall(area_series)
    sen_slope = trend_results["sen_slope_ha_per_year"]
    sig_02 = (
        bool(sen_slope < 0.7)
        if pd.notna(sen_slope) else False
    )
    # print(sen_slope)

    # Signal 3: maximum weighted livestock count among intersecting villages.
    max_animal_load = calculate_max_animal_load(excel_file, uid)
    sig_03 = (
        bool(max_animal_load > ANIMAL_LOAD_THRESHOLD)
        if pd.notna(max_animal_load) else False
    )
    # print(max_animal_load)

    # Signal 4: total SWC works across all available years.
    swc_count = get_swc_count(excel_file, uid)
    sig_04 = (
        bool(swc_count < NREGA_SWC_THRESHOLD)
        if pd.notna(swc_count) else False
    )
    print(swc_count)

    # Signal 5: no matching UID in the river sheet.
    sig_05 = check_river(excel_file, uid)

    final_signal = bool(
        sig_03 and (sig_01 or (sig_02 and (sig_04 or sig_05)))
    )

    # Four intensity components, giving a maximum of 4.
    intensity = (
        int(sig_03 and sig_01)
        + int(sig_03 and sig_02 and sig_04)
        + int(sig_03 and sig_02 and sig_05)
    )

    print(
        f"UID {uid}: sig_01={sig_01}, sig_02={sig_02}, "
        f"sig_03={sig_03}, sig_04={sig_04}, sig_05={sig_05}, "
        f"final_signal={final_signal}, intensity={intensity}"
    )

    return {
        "sig_01": sig_01,
        "sig_02": sig_02,
        "sig_03": sig_03,
        "sig_04": sig_04,
        "sig_05": sig_05,
        "final_signal": final_signal,
        "intensity": intensity,

        # Signal 1 diagnostic
        "mean_rabi_kharif_ratio": mean_ratio,

        # Signal 2 diagnostics
        "kendall_tau": trend_results["kendall_tau"],
        "mann_kendall_p_value": trend_results["mann_kendall_p_value"],
        "sen_slope_ha_per_year": sen_slope,

        # Signal 3 diagnostic
        "max_weighted_livestock": max_animal_load,
        "intersecting_village_count": len(
            get_village_ids(excel_file, uid)
        ),

        # Signal 4 diagnostic
        "nrega_swc_count": swc_count,
    }
