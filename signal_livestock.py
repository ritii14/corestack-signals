import ast
import numpy as np
import pandas as pd


GRASSLAND_SHEET = "tree_in_grassland"
FOREST_FRINGE_SHEET = "forest_fringes"
NDVI_SHEET = "ndvi"
MWS_VILLAGES_SHEET = "mws_intersect_villages"
LIVESTOCK_SHEET = "livestock"


def read_sheet(excel_file, sheet_name, required=True):
    try:
        return pd.read_excel(excel_file, sheet_name=sheet_name)
    except (ValueError, KeyError):
        if required:
            raise ValueError(
                f"Required sheet '{sheet_name}' was not found in {excel_file}"
            )
        print(f"Warning: optional sheet '{sheet_name}' was not found.")
        return None


def find_column(df, candidates):
    if df is None:
        return None
    normalized = {str(c).strip().lower(): c for c in df.columns}
    for candidate in candidates:
        key = str(candidate).strip().lower()
        if key in normalized:
            return normalized[key]
    return None


def normalize_id(value):
    if pd.isna(value):
        return None
    value = str(value).strip()
    if not value:
        return None
    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass
    return value


def get_uid_column(df):
    return find_column(
        df, ["mws_uid", "MWS UID", "uid", "UID", "mws_id", "MWS_ID"]
    )


def get_row(df, uid):
    if df is None:
        return None
    uid_column = get_uid_column(df)
    if uid_column is None:
        print("Warning: no MWS UID column found in a worksheet.")
        return None
    target_uid = normalize_id(uid)
    matches = df[df[uid_column].apply(normalize_id) == target_uid]
    return None if matches.empty else matches.iloc[0]


def get_numeric_value(row, column):
    if row is None or column is None:
        return np.nan
    return pd.to_numeric(row[column], errors="coerce")


def parse_village_ids(value):
    if pd.isna(value):
        return []
    if isinstance(value, (list, tuple, set, np.ndarray)):
        values = list(value)
    else:
        text = str(value).strip()
        if not text:
            return []
        try:
            parsed = ast.literal_eval(text)
            values = list(parsed) if isinstance(
                parsed, (list, tuple, set, np.ndarray)
            ) else [parsed]
        except (ValueError, SyntaxError):
            text = text.strip("[](){}")
            values = [part.strip().strip("'\"") for part in text.split(",")]
    return [
        item for item in (normalize_id(v) for v in values)
        if item is not None
    ]


def get_village_ids(excel_file, uid):
    df = read_sheet(excel_file, MWS_VILLAGES_SHEET)
    row = get_row(df, uid)
    if row is None:
        return []
    column = find_column(df, ["Village IDs", "village_ids"])
    if column is None:
        print("Warning: 'Village IDs' column not found.")
        return []
    return parse_village_ids(row[column])


def calculate_max_animal_load(excel_file, village_ids):
    if not village_ids:
        return np.nan

    df = read_sheet(excel_file, LIVESTOCK_SHEET)
    # village_id must be preferred; 'index' is only a fallback.
    village_column = find_column(df, ["village_id", "Village ID", "index"])
    large_column = find_column(
        df, ["large_animals_total", "large_animals", "Large Animals"]
    )
    small_column = find_column(
        df, ["small_animals_total", "small_animals", "Small Animals"]
    )

    if village_column is None:
        print("Warning: village ID column not found in livestock sheet.")
        return np.nan
    if large_column is None or small_column is None:
        print("Warning: large_animals/small_animals columns not found.")
        return np.nan

    df = df.copy()
    df["_normalized_village_id"] = df[village_column].apply(normalize_id)
    matched = df[df["_normalized_village_id"].isin(set(village_ids))].copy()

    if matched.empty:
        print("Warning: no intersecting village IDs matched the livestock sheet.")
        return np.nan

    large = pd.to_numeric(matched[large_column], errors="coerce")
    small = pd.to_numeric(matched[small_column], errors="coerce")
    weighted_load = large * 3 + small
    return (
        float(weighted_load.max())
        if weighted_load.notna().any()
        else np.nan
    )


def compute_signals(excel_file, uid):
    # Signal 1: tree loss in grassland/shrub area > 30 ha
    grassland_df = read_sheet(excel_file, GRASSLAND_SHEET)
    grassland_row = get_row(grassland_df, uid)
    grassland_column = find_column(
        grassland_df, ["tree_loss_in_tree_in_shrub_area_in_ha"]
    )
    grassland_loss = get_numeric_value(grassland_row, grassland_column)
    sig_01 = bool(pd.notna(grassland_loss) and grassland_loss > 2)
    print(grassland_loss)

    # Signal 2: tree deforestation in forest fringes > 30 ha
    forest_df = read_sheet(excel_file, FOREST_FRINGE_SHEET)
    forest_row = get_row(forest_df, uid)
    forest_column = find_column(
        forest_df, ["tree_deforestation_fringe_area_in_ha"]
    )
    forest_column_degr = find_column(
        forest_df, ["tree_degradation_fringe_area_in_ha"]
    )
    forest_loss = get_numeric_value(forest_row, forest_column)
    degr_loss = get_numeric_value(forest_row, forest_column_degr)
    sig_02 = bool(pd.notna(forest_loss) and forest_loss > 25 and degr_loss>25)
    # print(forest_loss)
    # print(degr_loss)

    # Signal 3: negative shrub NDVI trend; shrub_slope stores the trend value.
    ndvi_df = read_sheet(excel_file, NDVI_SHEET)
    ndvi_row = get_row(ndvi_df, uid)
    slope_column = find_column(ndvi_df, ["shrub_slope"])
    shrub_slope = get_numeric_value(ndvi_row, slope_column)
    sig_03 = bool(pd.notna(shrub_slope) and shrub_slope < 0)

    # Signal 4: maximum (large_animals * 3 + small_animals) > 300
    village_ids = get_village_ids(excel_file, uid)
    max_animal_load = calculate_max_animal_load(excel_file, village_ids)
    sig_04 = bool(
        pd.notna(max_animal_load) and max_animal_load > 2000
    )
    # print(max_animal_load)

    final_signal = bool(sig_04 and (sig_01 or sig_02 or sig_03))
    intensity = (
        int(sig_04 and sig_01)
        + int(sig_04 and sig_02)
        + int(sig_04 and sig_03)
    )

    return {
        "sig_01": sig_01,
        "sig_02": sig_02,
        "sig_03": sig_03,
        "sig_04": sig_04,
        "sig_05": 0,
        "final_signal": final_signal,
        "intensity": intensity,
        "diagnostics": {
            "grassland_tree_loss_ha": (
                None if pd.isna(grassland_loss) else float(grassland_loss)
            ),
            "forest_fringe_tree_loss_ha": (
                None if pd.isna(forest_loss) else float(forest_loss)
            ),
            "shrub_slope": (
                None if pd.isna(shrub_slope) else float(shrub_slope)
            ),
            "village_count": len(village_ids),
            "max_weighted_animal_load": (
                None if pd.isna(max_animal_load)
                else float(max_animal_load)
            ),
        },
    }
