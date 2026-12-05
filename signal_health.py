import ast
import re
import numpy as np
import pandas as pd
from scipy.stats import theilslopes


def read_sheet(excel_file, sheet_name):
    if sheet_name=="mining":
        try:
            return pd.read_excel(excel_file, sheet_name=sheet_name)
        except (ValueError, KeyError) as exc:
            return pd.DataFrame()
    try:
        return pd.read_excel(excel_file, sheet_name=sheet_name)
    except (ValueError, KeyError) as exc:
        raise ValueError(f"Required sheet '{sheet_name}' not found") from exc


def find_column(df, candidates):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.strip().lower() in lookup:
            return lookup[candidate.strip().lower()]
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


def get_uid_row(df, uid, candidates=("UID", "mws_id", "MWS UID", "uid")):
    uid_col = find_column(df, list(candidates))
    if uid_col is None:
        print(f"Warning: UID column not found. Tried {candidates}.")
        return None
    rows = df[df[uid_col].apply(normalize_id) == normalize_id(uid)]
    return None if rows.empty else rows.iloc[0]


def year_columns(df, prefix):
    pattern = re.compile(rf"^{re.escape(prefix)}(\d{{4}})-(\d{{4}})$", re.I)
    found = []
    for col in df.columns:
        match = pattern.match(str(col).strip())
        if match:
            found.append((int(match.group(1)), col))
    return [col for _, col in sorted(found)]


def calculate_mining_signal(excel_file, uid):
    df = read_sheet(excel_file, "mining")
    # print(df)
    col = find_column(df, ["UID"])
    if col is None:
        print("Warning: UID column not found in mining sheet.")
        return False
    return bool((df[col].apply(normalize_id) == normalize_id(uid)).any())


def calculate_terrain_signal(excel_file, uid):
    terrain = read_sheet(excel_file, "terrain")
    row = get_uid_row(terrain, uid, ("UID",))
    cluster_col = find_column(terrain, ["terrain_cluster_id"])
    cluster = np.nan
    if row is not None and cluster_col is not None:
        cluster = pd.to_numeric(row[cluster_col], errors="coerce")
    non_plain = pd.notna(cluster) and cluster != 1

    def_df = read_sheet(excel_file, "change_detection_deforestation")
    def_row = get_uid_row(def_df, uid)
    def_col = find_column(def_df, ["total_deforestation_area_in_ha"])
    tree_loss = np.nan
    if def_row is not None and def_col is not None:
        tree_loss = pd.to_numeric(def_row[def_col], errors="coerce")

    crop_df = read_sheet(excel_file, "croppingIntensity_annual")
    crop_row = get_uid_row(crop_df, uid)
    crop_cols = year_columns(crop_df, "cropping_intensity_unit_less_")
    crop_values = []
    if crop_row is not None and crop_cols:
        crop_values = pd.to_numeric(
            crop_row[crop_cols], errors="coerce"
        ).dropna().tolist()
    mean_crop = float(np.mean(crop_values)) if crop_values else np.nan
    # print(cluster, " --- ", tree_loss, " --- ", mean_crop)

    signal = bool(
        non_plain and pd.notna(tree_loss) and tree_loss > 20
        and pd.notna(mean_crop) and mean_crop < 1.5
    )
    return signal, cluster, tree_loss, mean_crop


def calculate_water_ratio_signal(excel_file, uid):
    df = read_sheet(excel_file, "surfaceWaterBodies_annual")
    row = get_uid_row(df, uid)
    rabi_cols = year_columns(df, "rabi_area_in_ha_")
    kharif_cols = year_columns(df, "kharif_area_in_ha_")
    kharif_by_year = {
        re.search(r"(\d{4}-\d{4})$", str(c)).group(1): c
        for c in kharif_cols
        if re.search(r"(\d{4}-\d{4})$", str(c))
    }
    ratios = []
    if row is not None:
        for rabi_col in rabi_cols:
            match = re.search(r"(\d{4}-\d{4})$", str(rabi_col))
            if not match or match.group(1) not in kharif_by_year:
                continue
            kharif_col = kharif_by_year[match.group(1)]
            rabi = pd.to_numeric(row[rabi_col], errors="coerce")
            kharif = pd.to_numeric(row[kharif_col], errors="coerce")
            if pd.notna(rabi) and pd.notna(kharif) and kharif > 0:
                ratios.append(float(rabi / kharif))
    if not ratios:
        return False, np.nan
    mean_percent = float(np.mean(ratios) * 100)
    # print(mean_percent)
    return mean_percent < 95, mean_percent


def calculate_soge_signal(excel_file, uid):
    df = read_sheet(excel_file, "soge_vector")
    row = get_uid_row(df, uid)
    year_cols = []
    for col in df.columns:
        match = re.match(r"^class_name_(\d{4})$", str(col).strip(), re.I)
        if match:
            year_cols.append((int(match.group(1)), col))
    if row is None or not year_cols:
        return False, None
    latest_col = max(year_cols)[1]
    value = row[latest_col]
    return bool(pd.notna(value) and str(value).strip().lower() != "safe"), value


def calculate_delta_g_signal(excel_file, uid):
    df = read_sheet(excel_file, "hydrological_annual")
    row = get_uid_row(df, uid)
    cols = year_columns(df, "DeltaG_in_mm_")
    if row is None or not cols:
        return False, np.nan
    values = pd.to_numeric(row[cols], errors="coerce").dropna()
    if values.empty:
        return False, np.nan
    mean_value = float(values.mean())
    print(mean_value)
    return mean_value <= 0, mean_value


def calculate_no_upstream_signal(excel_file, uid):
    df = read_sheet(excel_file, "mws_connectivity")
    uid_col = find_column(df, ["MWS UID", "mws_uid", "uid", "mws_id"])
    upstream_col = find_column(df, ["upstream_mws"])
    if uid_col is None or upstream_col is None:
        print("Warning: MWS UID/upstream_mws not found in mws_connectivity.")
        return False, None
    rows = df[df[uid_col].apply(normalize_id) == normalize_id(uid)]
    if rows.empty:
        return True, None
    value = rows.iloc[0][upstream_col]
    if isinstance(value, (list, tuple, set, dict)):
        parsed = value
    elif pd.isna(value):
        parsed = []
    else:
        try:
            parsed = ast.literal_eval(str(value))
        except (ValueError, SyntaxError):
            parsed = str(value).strip()
    empty = isinstance(parsed, (list, tuple, set, dict)) and len(parsed) == 0
    return bool(empty), value


def calculate_hard_rock_signal(excel_file, uid):
    df = read_sheet(excel_file, "aquifer_vector")
    row = get_uid_row(df, uid)
    col = find_column(df, ["aquifer_class"])
    if row is None or col is None:
        return False, None
    value = row[col]
    return (
        bool(pd.notna(value) and str(value).strip().lower() == "hard rock"),
        value,
    )


def calculate_sig_04(excel_file, uid):
    soge_bad, soge_class = calculate_soge_signal(excel_file, uid)
    delta_low, mean_delta = calculate_delta_g_signal(excel_file, uid)
    no_upstream, upstream = calculate_no_upstream_signal(excel_file, uid)
    hard_rock, aquifer = calculate_hard_rock_signal(excel_file, uid)
    # Standard Boolean precedence: NOT Safe OR
    # (mean DeltaG < 50 AND (no upstream MWS OR Hard Rock)).
    result = soge_bad or (delta_low and (no_upstream or hard_rock))
    return bool(result), {
        "soge_class": soge_class,
        "mean_delta_g_mm": mean_delta,
        "upstream_mws": upstream,
        "no_upstream_mws": no_upstream,
        "aquifer_type": aquifer,
    }


def calculate_sig_05(excel_file, uid):
    water_df = read_sheet(excel_file, "surfaceWaterBodies_annual")
    water_row = get_uid_row(water_df, uid)
    water_cols = year_columns(water_df, "total_area_in_ha_")
    slope = np.nan
    if water_row is not None:
        years, values = [], []
        for col in water_cols:
            match = re.search(r"(\d{4})-(\d{4})$", str(col))
            value = pd.to_numeric(water_row[col], errors="coerce")
            if match and pd.notna(value):
                years.append(int(match.group(1)))
                values.append(float(value))
        if len(values) >= 2:
            slope = float(theilslopes(values, years)[0])
    low_trend = bool(pd.notna(slope) and slope < 0.5)

    nrega_df = read_sheet(excel_file, "nrega_annual")
    nrega_row = get_uid_row(
        nrega_df, uid, ("mws_id", "MWS UID", "mws_uid", "uid")
    )
    nrega_cols = [
        c for c in nrega_df.columns
        if re.match(
            r"^Soil and\s*water conservation_count_\d{4}$",
            str(c).strip(), re.I
        )
    ]
    swc_count = np.nan
    if nrega_row is not None and nrega_cols:
        counts = pd.to_numeric(nrega_row[nrega_cols], errors="coerce")
        if counts.notna().any():
            swc_count = float(counts.sum())
    few_swc = bool(pd.notna(swc_count) and swc_count < 10)
    print(swc_count, " ---- ", slope)
    return bool(low_trend and few_swc), slope, swc_count


def compute_signals(excel_file, uid):
    """
    sig_01: UID is present in mining.
    sig_02: terrain_cluster_id != 1, deforestation > 30 ha,
            and mean cropping intensity < 1.25.
    sig_03: mean annual rabi/kharif water-area ratio < 50%.
    sig_04: latest SOGE class is not Safe OR
            (mean DeltaG < 50 AND (no upstream MWS OR aquifer is Hard Rock)).
    sig_05: Sen's slope of waterbody area < 1 ha/year AND NREGA SWC count < 50.

    Trigger: sig_01 OR (sig_03 AND (sig_02 OR sig_04 OR sig_05))
    Intensity: sig_01 + (sig_03 AND sig_02) +
               (sig_03 AND sig_04) + (sig_03 AND sig_05), out of 4.
    """
    sig_01 = calculate_mining_signal(excel_file, uid)
    sig_02, cluster, tree_loss, mean_crop = calculate_terrain_signal(
        excel_file, uid
    )
    sig_03, water_ratio = calculate_water_ratio_signal(excel_file, uid)
    sig_04, sig_04_info = calculate_sig_04(excel_file, uid)
    sig_05, water_slope, swc_count = calculate_sig_05(excel_file, uid)

    final_signal = bool(sig_01 or (sig_03 and (sig_02 or sig_04 or sig_05)))
    intensity = (
        int(sig_01) + int(sig_03 and sig_02)
        + int(sig_03 and sig_04) + int(sig_03 and sig_05)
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
            "terrain_cluster_id": cluster,
            "tree_deforestation_area_ha": tree_loss,
            "mean_cropping_intensity": mean_crop,
            "mean_rabi_kharif_water_ratio_percent": water_ratio,
            **sig_04_info,
            "water_area_sen_slope_ha_per_year": water_slope,
            "nrega_swc_count": swc_count,
        },
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Evaluate health stressor signals for an MWS."
    )
    parser.add_argument("excel_file", help="Path to the block Excel workbook")
    parser.add_argument("uid", help="MWS UID")
    args = parser.parse_args()
    print(compute_signals(args.excel_file, args.uid))
