import ast
import re
import numpy as np
import pandas as pd
from scipy.stats import theilslopes

SURFACE_WATER_SHEET = "surfaceWaterBodies_annual"
NREGA_SHEET = "nrega_annual"
CROPPING_INTENSITY_SHEET = "croppingIntensity_annual"
ANTYODAYA_SHEET = "antyodaya"
MWS_VILLAGES_SHEET = "mws_intersect_villages"


def read_sheet(excel_file, sheet_name):
    try:
        return pd.read_excel(excel_file, sheet_name=sheet_name)
    except (ValueError, KeyError) as exc:
        raise ValueError(f"Required sheet '{sheet_name}' not found") from exc


def find_column(df, candidates):
    columns = {str(c).strip().lower(): c for c in df.columns}
    for candidate in candidates:
        key = candidate.strip().lower()
        if key in columns:
            return columns[key]
    return None


def normalize_id(value):
    if pd.isna(value):
        return None
    value = str(value).strip()
    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
    except (ValueError, TypeError):
        pass
    return value or None


def get_row(df, uid):
    uid_col = find_column(df, ["mws_uid", "MWS UID", "uid", "mws_id"])
    if uid_col is None:
        print("Warning: MWS UID column not found.")
        return None
    matches = df[df[uid_col].apply(normalize_id) == normalize_id(uid)]
    return None if matches.empty else matches.iloc[0]


def year_columns(df, prefix):
    pattern = re.compile(rf"^{re.escape(prefix)}(\d{{4}})-(\d{{4}})$", re.I)
    found = []
    for col in df.columns:
        match = pattern.match(str(col).strip())
        if match:
            found.append((int(match.group(1)), col))
    return [col for _, col in sorted(found)]


def calculate_rabi_kharif_ratio(excel_file, uid):
    df = read_sheet(excel_file, SURFACE_WATER_SHEET)
    row = get_row(df, uid)
    if row is None:
        return np.nan, 0

    rabi = year_columns(df, "rabi_area_in_ha_")
    kharif = year_columns(df, "kharif_area_in_ha_")
    kharif_by_year = {
        re.search(r"(\d{4}-\d{4})$", str(c)).group(1): c
        for c in kharif
    }

    ratios = []
    for col in rabi:
        year = re.search(r"(\d{4}-\d{4})$", str(col)).group(1)
        if year not in kharif_by_year:
            continue
        r = pd.to_numeric(row[col], errors="coerce")
        k = pd.to_numeric(row[kharif_by_year[year]], errors="coerce")
        if pd.notna(r) and pd.notna(k) and k > 0:
            ratios.append(float(r / k))

    return (float(np.mean(ratios)) if ratios else np.nan, len(ratios))


def calculate_water_area_sen_slope(excel_file, uid):
    df = read_sheet(excel_file, SURFACE_WATER_SHEET)
    row = get_row(df, uid)
    cols = year_columns(df, "total_area_in_ha_")
    if row is None:
        return np.nan

    years, values = [], []
    for col in cols:
        match = re.search(r"(\d{4})-(\d{4})$", str(col))
        value = pd.to_numeric(row[col], errors="coerce")
        if match and pd.notna(value):
            years.append(int(match.group(1)))
            values.append(float(value))

    if len(values) < 2:
        return np.nan
    slope, _, _, _ = theilslopes(values, years)
    return float(slope)


def calculate_nrega_swc_count(excel_file, uid):
    df = read_sheet(excel_file, NREGA_SHEET)
    row = get_row(df, uid)
    if row is None:
        return np.nan

    cols = [
        c for c in df.columns
        if re.match(
            r"^Soil and\s+water conservation_count_\d{4}$",
            str(c).strip(), re.I
        )
    ]
    if not cols:
        print("Warning: no Soil and water conservation count columns found.")
        return np.nan

    values = pd.to_numeric(row[cols], errors="coerce")
    return float(values.sum()) if values.notna().any() else np.nan


def calculate_average_cropping_intensity(excel_file, uid):
    df = read_sheet(excel_file, CROPPING_INTENSITY_SHEET)
    row = get_row(df, uid)
    cols = year_columns(df, "cropping_intensity_unit_less_")
    if row is None or not cols:
        return np.nan, 0

    values = pd.to_numeric(row[cols], errors="coerce").dropna()
    return (
        float(values.mean()) if not values.empty else np.nan,
        len(values)
    )


def parse_village_details(value):
    """
    Parse Village Details, which contains a dictionary such as:
    {
        493323: {'area_intersect': 228.43, ...},
        493324: {'area_intersect': 409.4, ...}
    }
    """
    if isinstance(value, dict):
        return value

    if pd.isna(value):
        return {}

    try:
        parsed = ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        print("Warning: could not parse Village Details.")
        return {}

    return parsed if isinstance(parsed, dict) else {}


def calculate_total_shg(excel_file, uid):
    """Get total_shg for the village with the largest MWS intersection."""
    intersect_df = read_sheet(excel_file, MWS_VILLAGES_SHEET)

    uid_column = find_column(intersect_df, ["MWS UID", "uid", "mws_id"])
    details_column = find_column(intersect_df, ["Village Details"])

    if uid_column is None or details_column is None:
        print(
            "Warning: mws_intersect_villages must contain "
            "'MWS UID' and 'Village Details' columns."
        )
        return np.nan, None

    target_uid = normalize_id(uid)
    matches = intersect_df[
        intersect_df[uid_column].apply(normalize_id) == target_uid
    ]

    if matches.empty:
        print(f"Warning: no village intersections found for MWS {uid}.")
        return np.nan, None

    village_details = parse_village_details(matches.iloc[0][details_column])
    if not village_details:
        print(f"Warning: Village Details is empty or invalid for MWS {uid}.")
        return np.nan, None

    # Find the village with the greatest area_intersect.
    valid_intersections = []
    for village_id, details in village_details.items():
        if not isinstance(details, dict):
            continue

        area = pd.to_numeric(details.get("area_intersect"), errors="coerce")
        if pd.notna(area):
            valid_intersections.append((village_id, float(area)))

    if not valid_intersections:
        print(f"Warning: no valid area_intersect values for MWS {uid}.")
        return np.nan, None

    selected_village_id = max(
        valid_intersections, key=lambda item: item[1]
    )[0]
    selected_village_id = normalize_id(selected_village_id)

    # Match the selected village against antyodaya.village_id.
    antyodaya_df = read_sheet(excel_file, ANTYODAYA_SHEET)
    antyodaya_village_column = find_column(
        antyodaya_df, ["village_id", "Village ID"]
    )
    shg_column = find_column(antyodaya_df, ["total_hhd_mobilized_into_shg"])
    hhd_column = find_column(antyodaya_df, ["total_hhd"])

    if antyodaya_village_column is None or shg_column is None:
        print(
            "Warning: village_id or total_shg column not found in antyodaya."
        )
        return np.nan, selected_village_id

    matched = antyodaya_df[
        antyodaya_df[antyodaya_village_column].apply(normalize_id)
        == selected_village_id
    ]

    if matched.empty:
        print(
            f"Warning: village {selected_village_id} not found in antyodaya."
        )
        return np.nan, selected_village_id

    value = pd.to_numeric(matched.iloc[0][shg_column], errors="coerce")
    hhd_value = pd.to_numeric(matched.iloc[0][hhd_column], errors="coerce")
    return (
        float(value/hhd_value) if pd.notna(value) else np.nan,
        selected_village_id
    )


def compute_signals(excel_file, uid):
    """
    sig_01: mean(rabi_area / kharif_area) >= 0.50
    sig_02: Sen's slope of total water area >= 1 ha/year
    sig_03: total NREGA soil and water conservation count >= 50
    sig_04: average cropping intensity < 1.25
    sig_05: total_shg of the village with the largest MWS intersection > 5

    Trigger: sig_01 and (sig_02 or sig_03 or sig_04 or sig_05)
    Intensity: count of sig_02...sig_05 that are true when sig_01 is true.
    """
    ratio, ratio_years = calculate_rabi_kharif_ratio(excel_file, uid)
    sig_01 = bool(pd.notna(ratio) and ratio >= 0.80)

    area_slope = calculate_water_area_sen_slope(excel_file, uid)
    sig_02 = bool(pd.notna(area_slope) and area_slope >= 0.3)
    # print(area_slope)

    swc_count = calculate_nrega_swc_count(excel_file, uid)
    sig_03 = bool(pd.notna(swc_count) and swc_count >= 20)
    # print(swc_count)

    cropping_intensity, cropping_years = (
        calculate_average_cropping_intensity(excel_file, uid)
    )
    sig_04 = bool(
        pd.notna(cropping_intensity) and cropping_intensity < 1
    )
    # print(cropping_intensity)

    total_shg, selected_village_id = calculate_total_shg(excel_file, uid)
    print(total_shg)
    sig_05 = bool(pd.notna(total_shg) and total_shg >= 0.5)
    print(total_shg)

    final_signal = bool(
        sig_01 and (sig_02 or sig_03 or sig_04 or sig_05)
    )
    intensity = (
        int(sig_01 and sig_02)
        + int(sig_01 and sig_03)
        + int(sig_01 and sig_04)
        + int(sig_01 and sig_05)
    )

    return {
        "sig_01": sig_01,
        "sig_02": sig_02,
        "sig_03": sig_03,
        "sig_04": sig_04,
        "sig_05": sig_05,
        "final_signal": final_signal,
        "intensity": intensity,
        "diagnostics": {
            "mean_rabi_kharif_ratio": (
                None if pd.isna(ratio) else float(ratio)
            ),
            "ratio_year_count": ratio_years,
            "water_area_sens_slope_ha_per_year": (
                None if pd.isna(area_slope) else float(area_slope)
            ),
            "nrega_swc_count": (
                None if pd.isna(swc_count) else float(swc_count)
            ),
            "average_cropping_intensity": (
                None if pd.isna(cropping_intensity)
                else float(cropping_intensity)
            ),
            "cropping_intensity_year_count": cropping_years,
            "selected_village_id": selected_village_id,
            "total_shg": (
                None if pd.isna(total_shg) else float(total_shg)
            ),
        },
    }
