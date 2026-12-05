import ast
import re
import numpy as np
import pandas as pd
from scipy.stats import theilslopes


CHANGE_DETECTION_SHEET = "change_detection_degradation"
CROPPING_INTENSITY_SHEET = "croppingIntensity_annual"
NREGA_SHEET = "nrega_annual"
ANTYODAYA_SHEET = "antyodaya"
MWS_VILLAGES_SHEET = "mws_intersect_villages"
FACILITIES_SHEET = "facilities_proximity"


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


def get_mws_row(df, uid):
    uid_col = find_column(df, ["MWS UID", "mws_uid", "uid", "mws_id"])
    if uid_col is None:
        print("Warning: MWS UID column not found.")
        return None

    matches = df[df[uid_col].apply(normalize_id) == normalize_id(uid)]
    return None if matches.empty else matches.iloc[0]


def year_columns(df, prefix):
    pattern = re.compile(
        rf"^{re.escape(prefix)}(\d{{4}})-(\d{{4}})$", re.I
    )
    found = []
    for col in df.columns:
        match = pattern.match(str(col).strip())
        if match:
            found.append((int(match.group(1)), col))
    return [col for _, col in sorted(found)]


def calculate_cropping_to_shrub_percentage(excel_file, uid):
    df = read_sheet(excel_file, CHANGE_DETECTION_SHEET)
    row = get_mws_row(df, uid)
    if row is None:
        return np.nan

    shrub_col = find_column(df, ["farm_to_scrub_land_area_in_ha"])
    area_col = find_column(df, ["total_degradation_area_in_ha"])
    if shrub_col is None or area_col is None:
        print(
            "Warning: change_detection_degradation must contain "
            "'farm_to_scrub_land_area_in_ha' and 'area_in_ha'."
        )
        return np.nan

    shrub_area = pd.to_numeric(row[shrub_col], errors="coerce")
    total_area = pd.to_numeric(row[area_col], errors="coerce")
    if pd.isna(shrub_area) or pd.isna(total_area) or total_area <= 0:
        return np.nan

    return float(shrub_area / total_area * 100)


def calculate_cropping_intensity_sen_slope(excel_file, uid):
    df = read_sheet(excel_file, CROPPING_INTENSITY_SHEET)
    row = get_mws_row(df, uid)
    if row is None:
        return np.nan

    cols = year_columns(df, "cropping_intensity_unit_less_")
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


def calculate_plantations_count(excel_file, uid):
    df = read_sheet(excel_file, NREGA_SHEET)
    row = get_mws_row(df, uid)
    if row is None:
        return np.nan

    cols = [
        col for col in df.columns
        if re.match(r"^Plantations_count_\d{4}$", str(col).strip(), re.I)
    ]
    if not cols:
        print("Warning: no Plantations_count_YYYY columns found in nrega_annual.")
        return np.nan

    values = pd.to_numeric(row[cols], errors="coerce")
    return float(values.sum()) if values.notna().any() else np.nan


def parse_village_details(value):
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


def get_largest_intersection_village(excel_file, uid):
    df = read_sheet(excel_file, MWS_VILLAGES_SHEET)
    uid_col = find_column(df, ["MWS UID", "mws_uid", "uid", "mws_id"])
    details_col = find_column(df, ["Village Details"])

    if uid_col is None or details_col is None:
        print(
            "Warning: mws_intersect_villages must contain "
            "'MWS UID' and 'Village Details'."
        )
        return None

    matches = df[df[uid_col].apply(normalize_id) == normalize_id(uid)]
    if matches.empty:
        print(f"Warning: no village intersections found for MWS {uid}.")
        return None

    details = parse_village_details(matches.iloc[0][details_col])
    valid = []

    for village_id, village_info in details.items():
        if not isinstance(village_info, dict):
            continue
        area = pd.to_numeric(village_info.get("area_intersect"), errors="coerce")
        if pd.notna(area):
            valid.append((normalize_id(village_id), float(area)))

    if not valid:
        print(f"Warning: no valid village intersection areas for MWS {uid}.")
        return None

    return max(valid, key=lambda item: item[1])[0]


def calculate_total_shg(excel_file, village_id):
    if village_id is None:
        return np.nan

    df = read_sheet(excel_file, ANTYODAYA_SHEET)
    village_col = find_column(df, ["village_id", "Village ID"])
    shg_col = find_column(df, ["total_hhd_mobilized_into_shg"])
    hhd_column = find_column(df, ["total_hhd"])

    if village_col is None or shg_col is None:
        print("Warning: village_id or total_shg not found in antyodaya.")
        return np.nan

    matches = df[
        df[village_col].apply(normalize_id) == normalize_id(village_id)
    ]
    if matches.empty:
        print(f"Warning: village {village_id} not found in antyodaya.")
        return np.nan

    value = pd.to_numeric(matches.iloc[0][shg_col], errors="coerce")
    hhd_value = pd.to_numeric(matches.iloc[0][hhd_column], errors="coerce")
    return float(value/hhd_value) if pd.notna(value) else np.nan


def calculate_cooperative_distance(excel_file, village_id):
    if village_id is None:
        return np.nan

    df = read_sheet(excel_file, FACILITIES_SHEET)
    village_col = find_column(df, ["village_id"])
    distance_col = find_column(df, ["cooperative_cat_distance_in_km"])

    if village_col is None or distance_col is None:
        print(
            "Warning: facilities_proximity must contain 'village_id' "
            "and 'cooperative_cat_distance_in_km'."
        )
        return np.nan

    matches = df[
        df[village_col].apply(normalize_id) == normalize_id(village_id)
    ]
    if matches.empty:
        print(f"Warning: village {village_id} not found in facilities_proximity.")
        return np.nan

    value = pd.to_numeric(matches.iloc[0][distance_col], errors="coerce")
    return float(value) if pd.notna(value) else np.nan

def get_fpo_availability(excel_file, village_id):
    if village_id is None:
        return None

    df = read_sheet(excel_file, ANTYODAYA_SHEET)
    village_col = find_column(df, ["village_id", "Village ID"])
    fpo_col = find_column(df, ["availability_of_fpos_pacs"])

    if village_col is None or fpo_col is None:
        print(
            "Warning: village_id or availability_of_fpos_pacs "
            "not found in antyodaya."
        )
        return None

    matches = df[
        df[village_col].apply(normalize_id) == normalize_id(village_id)
    ]

    if matches.empty:
        print(f"Warning: village {village_id} not found in antyodaya.")
        return None

    value = matches.iloc[0][fpo_col]

    if pd.isna(value):
        return None

    return str(value).strip().upper()

def compute_signals(excel_file, uid):
    """
    sig_01: farm_to_scrub_land_area_in_ha / area_in_ha * 100 > 30
    sig_02: Sen's slope of cropping intensity < 0.10 (10%)
    sig_03: sum of Plantations_count_YYYY >= 5
    sig_04: total_shg for the village with the largest MWS intersection > 5
    sig_05: cooperative_cat_distance_in_km for that village < 5

    Trigger: sig_01 or sig_02
    Intensity: (sig_01 + sig_02) * (1 + sig_03 + sig_04 + sig_05), out of 8.
    """
    shrub_percentage = calculate_cropping_to_shrub_percentage(excel_file, uid)
    sig_01 = bool(
        pd.notna(shrub_percentage) and shrub_percentage > 60
    )
    # print(shrub_percentage)

    cropping_slope = calculate_cropping_intensity_sen_slope(excel_file, uid)
    sig_02 = bool(
        pd.notna(cropping_slope) and cropping_slope < 0
    )
    # print(cropping_slope)

    plantations_count = calculate_plantations_count(excel_file, uid)
    sig_03 = bool(
        pd.notna(plantations_count) and plantations_count >= 5
    )

    selected_village_id = get_largest_intersection_village(excel_file, uid)

    total_shg = calculate_total_shg(excel_file, selected_village_id)
    sig_04 = bool(pd.notna(total_shg) and total_shg > 0.5)
    print(total_shg)

    cooperative_distance = calculate_cooperative_distance(
        excel_file, selected_village_id
    )
    fpo_availability = get_fpo_availability(
        excel_file, selected_village_id
    )

    sig_05 = bool(
        pd.notna(cooperative_distance)
        and cooperative_distance < 5
        and fpo_availability in ["FPO", "BOTH"]
    )

    final_signal = bool(sig_01 or sig_02)
    intensity = int(sig_01 + sig_02) * (
        1 + int(sig_03) + int(sig_04) + int(sig_05)
    )

    return {
        "sig_01": sig_01,
        "sig_02": sig_02,
        "sig_03": sig_03,
        "sig_04": sig_04,
        "sig_05": sig_05,
        "final_signal": final_signal,
        "intensity": int(intensity),
        "diagnostics": {
            "cropping_to_shrub_percentage": shrub_percentage,
            "cropping_intensity_sen_slope": cropping_slope,
            "plantations_count": plantations_count,
            "selected_village_id": selected_village_id,
            "total_shg": total_shg,
            "cooperative_distance_km": cooperative_distance,
        },
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate agroforestry signals for an MWS."
    )
    parser.add_argument("excel_file", help="Path to the block Excel workbook")
    parser.add_argument("uid", help="MWS UID")
    args = parser.parse_args()

    print(compute_signals(args.excel_file, args.uid))
