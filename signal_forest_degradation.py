import os
import sys
import numpy as np
import pandas as pd


# -------------------------------------------------------
# HELPERS
# -------------------------------------------------------

def get_row(df, uid):
    """
    Find the row corresponding to the given UID.
    Supports both UID and mws_id columns.
    """

    if "UID" in df.columns:
        uid_col = "UID"
    elif "mws_id" in df.columns:
        uid_col = "mws_id"
    else:
        raise ValueError(
            "Neither 'UID' nor 'mws_id' column found."
        )

    row = df[df[uid_col].astype(str) == str(uid)]

    if row.empty:
        raise ValueError(f"UID {uid} not found.")

    return row.iloc[0]


def get_columns(df, prefix):
    """
    Get all columns beginning with the given prefix.
    """

    cols = sorted(
        [c for c in df.columns if c.startswith(prefix)]
    )

    if len(cols) == 0:
        print(
            f"Warning: No columns found with prefix "
            f"'{prefix}'. Using 0."
        )

    return cols


def get_numeric_value(row, column, default=0):
    """
    Read a numeric value from a row.
    """

    if column not in row.index:
        print(
            f"Warning: Column '{column}' not found. "
            f"Using {default}."
        )
        return default

    value = pd.to_numeric(
        row[column],
        errors="coerce"
    )

    if pd.isna(value):
        print(
            f"Warning: Value for '{column}' is missing. "
            f"Using {default}."
        )
        return default

    return float(value)


def compute_average_prefix_value(row, df, prefix, name):
    """
    Compute the average of all numeric columns
    beginning with the given prefix.
    """

    cols = get_columns(df, prefix)

    if len(cols) == 0:
        return 0

    values = pd.to_numeric(
        row[cols],
        errors="coerce"
    ).dropna()

    if len(values) == 0:
        print(
            f"Warning: No valid values found for "
            f"{name}. Using 0."
        )
        return 0

    return float(values.mean())


# -------------------------------------------------------
# SIG_01
# -------------------------------------------------------

def compute_deforestation_area(row, df):
    """
    Total deforestation area.

    Source:
        change_detection_deforestation

    Column:
        total_deforestation_area_in_ha
    """

    return get_numeric_value(
        row,
        "total_deforestation_area_in_ha",
        0
    )


def compute_degradation_area(row, df):
    """
    Total degradation area in forests.

    Source:
        change_detection_degradation

    Column:
        total_degradation_area_in_ha
    """

    return get_numeric_value(
        row,
        "total_degradation_area_in_ha",
        0
    )


# -------------------------------------------------------
# SIG_02
# -------------------------------------------------------

def compute_tree_cover_area(row, df):
    """
    Compute average tree/forest cover area.

    Source:
        lulc_vector

    Columns:
        tree_forest_area_in_ha_2019...
    """

    return compute_average_prefix_value(
        row,
        df,
        "tree_forest_area_in_ha_",
        "tree forest area"
    )


def compute_afforestation_area(row, df):
    """
    Total afforestation area.

    Source:
        change_detection_afforestation

    Column:
        total_afforestation_area_in_ha
    """

    return get_numeric_value(
        row,
        "total_afforestation_area_in_ha",
        0
    )


# -------------------------------------------------------
# SIG_03
# -------------------------------------------------------

def compute_terrain_description(row, df):
    """
    Terrain description.

    Source:
        terrain

    Column:
        terrain_description
    """

    column = "terrain_description"

    if column not in row.index:
        print(
            f"Warning: Column '{column}' not found. "
            f"Using 'Unknown'."
        )
        return "Unknown"

    value = row[column]

    if pd.isna(value):
        print(
            f"Warning: '{column}' is missing. "
            f"Using 'Unknown'."
        )
        return "Unknown"

    return str(value)

def compute_mws_area(row, df):
    return get_numeric_value(
        row,
        "area_in_ha",
        0
    )


# -------------------------------------------------------
# SIG_04
# -------------------------------------------------------

def compute_forest_to_farm_area(row, df):
    """
    Forest converted to farm area.

    Source:
        change_detection_deforestation

    Column:
        forest_to_farm_area_in_ha
    """

    return get_numeric_value(
        row,
        "forest_to_farm_area_in_ha",
        0
    )


# -------------------------------------------------------
# SIG_05
# -------------------------------------------------------

def compute_st_population_percentage(row, df):
    """
    Compute ST population as a percentage of total population.

    Sources:
        total_ST_population_count
        total_population_count
    """

    st_population = get_numeric_value(
        row,
        "total_ST_population_count",
        0
    )

    total_population = get_numeric_value(
        row,
        "total_population_count",
        0
    )

    if total_population == 0:
        print(
            "Warning: Total population is 0. "
            "Cannot compute ST population percentage."
        )
        return 0

    return (
        100.0 * st_population / total_population
    )

import ee
import json

import ee
import json

# ee.Initialize(project="riti-483509")


# LTP_CHANGE = ee.Image(
#     "projects/corestack-trees/assets/tree_characteristics/ltp_stp_change_2017_2024"
# )


# def load_geometry(block_name, uid):
#     json_file = f"{block_name}_mws_layers_features.json"
#     geojson_file = f"{block_name}_mws_layers_features.geojson"

#     if os.path.exists(json_file):
#         geojson_file = json_file
#     elif os.path.exists(geojson_file):
#         geojson_file = geojson_file
#     else:
#         raise FileNotFoundError(
#             f"Could not find {json_file} or {geojson_file}"
#         )

#     with open(geojson_file) as f:
#         geojson = json.load(f)

#     mws_fc = ee.FeatureCollection(geojson)

#     feature = (
#         mws_fc
#         .filter(ee.Filter.eq("uid", uid))
#         .first()
#     )

#     return ee.Feature(feature).geometry()


# def get_fragmentation_area(block_name, uid):
#     """
#     Returns fragmentation area (class 3) within the MWS geometry,
#     in hectares.
#     """

#     geometry = load_geometry(block_name, uid)

#     # Class 3 = Fragmentation
#     fragmentation = LTP_CHANGE.eq(3)

#     # Pixel area, masked to fragmentation pixels
#     fragmentation_area = (
#         ee.Image.pixelArea()
#         .updateMask(fragmentation)
#     )

#     # Sum area within the MWS
#     result = fragmentation_area.reduceRegion(
#         reducer=ee.Reducer.sum(),
#         geometry=geometry,
#         scale=30,
#         maxPixels=1e13,
#         bestEffort=True
#     )

#     area_m2 = result.get("area")

#     # Convert square metres to hectares
#     area_ha = ee.Number(area_m2).divide(10000)

#     return area_ha.getInfo()
import os
import json
import ee


ee.Initialize(project="riti-483509")

LTP_CHANGE = ee.Image(
    "projects/corestack-trees/assets/tree_characteristics/ltp_stp_change_2017_2024"
)

CACHE_FILE = "fragmentation_cache.json"


# Load existing cache
if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE) as f:
        CACHE = json.load(f)
else:
    CACHE = {}


def load_geometry(block_name, uid):
    json_file = f"{block_name}_mws_layers_features.json"
    geojson_file = f"{block_name}_mws_layers_features.geojson"

    if os.path.exists(json_file):
        geometry_file = json_file
    elif os.path.exists(geojson_file):
        geometry_file = geojson_file
    else:
        raise FileNotFoundError(
            f"Could not find {json_file} or {geojson_file}"
        )

    with open(geometry_file) as f:
        geojson = json.load(f)

    mws_fc = ee.FeatureCollection(geojson)

    feature = (
        mws_fc
        .filter(ee.Filter.eq("uid", uid))
        .first()
    )

    return ee.Feature(feature).geometry()


def get_fragmentation_area(block_name, uid):

    # Unique key for this computation
    cache_key = f"{block_name}::{uid}"

    # Return cached result if available
    if cache_key in CACHE:
        print(f"Using cached result: {cache_key}")
        return CACHE[cache_key]

    print(f"Computing from GEE: {cache_key}")

    geometry = load_geometry(block_name, uid)

    # Class 3 = Fragmentation
    fragmentation = LTP_CHANGE.eq(3)

    fragmentation_area = (
        ee.Image.pixelArea()
        .updateMask(fragmentation)
    )

    result = fragmentation_area.reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=geometry,
        scale=30,
        maxPixels=1e13,
        bestEffort=True
    )

    area_m2 = result.get("area")

    area_ha = ee.Number(area_m2).divide(10000).getInfo()

    # Save to cache
    CACHE[cache_key] = area_ha

    with open(CACHE_FILE, "w") as f:
        json.dump(CACHE, f, indent=2)

    return area_ha
# -------------------------------------------------------
# MAIN SIGNAL COMPUTATION
# -------------------------------------------------------

def compute_signals(excel_file, uid):

    # ---------------------------------------------------
    # INITIALIZE
    # ---------------------------------------------------

    total_deforestation_area = 0
    total_degradation_area = 0

    tree_cover_area = 0
    total_afforestation_area = 0

    terrain_description = "Unknown"

    forest_to_farm_area = 0

    st_population_percentage = 0

    frag_area = get_fragmentation_area(excel_file.removesuffix(".xlsx"), uid)

    # ---------------------------------------------------
    # LOAD DEFORESTATION SHEET
    # ---------------------------------------------------

    try:

        deforestation_df = pd.read_excel(
            excel_file,
            sheet_name="change_detection_deforestation"
        )

        deforestation_row = get_row(
            deforestation_df,
            uid
        )

        total_deforestation_area = (
            compute_deforestation_area(
                deforestation_row,
                deforestation_df
            )
        )

        forest_to_farm_area = (
            compute_forest_to_farm_area(
                deforestation_row,
                deforestation_df
            )
        )

    except Exception as e:

        print(
            "Warning: Could not read "
            "'change_detection_deforestation' sheet."
        )

        print(
            f"Reason: {e}"
        )

    # ---------------------------------------------------
    # LOAD DEGRADATION SHEET
    # ---------------------------------------------------

    try:

        degradation_df = pd.read_excel(
            excel_file,
            sheet_name="change_detection_degradation"
        )

        degradation_row = get_row(
            degradation_df,
            uid
        )

        total_degradation_area = (
            compute_degradation_area(
                degradation_row,
                degradation_df
            )
        )

    except Exception as e:

        print(
            "Warning: Could not read "
            "'change_detection_degradation' sheet."
        )

        print(
            f"Reason: {e}"
        )

    # ---------------------------------------------------
    # LOAD LULC SHEET
    # ---------------------------------------------------

    try:

        lulc_df = pd.read_excel(
            excel_file,
            sheet_name="lulc_vector"
        )

        lulc_row = get_row(
            lulc_df,
            uid
        )

        tree_cover_area = compute_tree_cover_area(
            lulc_row,
            lulc_df
        )

    except Exception as e:

        print(
            "Warning: Could not read "
            "'lulc_vector' sheet."
        )

        print(
            f"Reason: {e}"
        )

    # ---------------------------------------------------
    # LOAD AFFORESTATION SHEET
    # ---------------------------------------------------

    try:

        afforestation_df = pd.read_excel(
            excel_file,
            sheet_name="change_detection_afforestation"
        )

        afforestation_row = get_row(
            afforestation_df,
            uid
        )

        total_afforestation_area = (
            compute_afforestation_area(
                afforestation_row,
                afforestation_df
            )
        )

    except Exception as e:

        print(
            "Warning: Could not read "
            "'change_detection_afforestation' sheet."
        )

        print(
            f"Reason: {e}"
        )

    # ---------------------------------------------------
    # LOAD TERRAIN SHEET
    # ---------------------------------------------------

    try:

        terrain_df = pd.read_excel(
            excel_file,
            sheet_name="terrain"
        )

        terrain_row = get_row(
            terrain_df,
            uid
        )

        terrain_description = compute_terrain_description(
            terrain_row,
            terrain_df
        )

        mws_area = compute_mws_area(terrain_row, terrain_df)

    except Exception as e:

        print(
            "Warning: Could not read "
            "'terrain' sheet."
        )

        print(
            f"Reason: {e}"
        )

    # ---------------------------------------------------
    # SIG_01
    # ---------------------------------------------------

    sig_01 = (
        100*total_deforestation_area/mws_area > 7
        or
        100*total_degradation_area/mws_area > 4
    )

    # ---------------------------------------------------
    # SIG_02
    # ---------------------------------------------------
    frag_ratio = frag_area/tree_cover_area

    sig_02 = (
        tree_cover_area > 320
        and
        total_afforestation_area
        < total_deforestation_area * 0.70
    )

    # ---------------------------------------------------
    # SIG_03
    # ---------------------------------------------------

    sig_03 = (
        terrain_description != "Mostly Plains"
    )

    # ---------------------------------------------------
    # SIG_04
    # ---------------------------------------------------

    sig_04 = (
        100*forest_to_farm_area/tree_cover_area > 6 and tree_cover_area>600
    )


    # # ---------------------------------------------------
    # # SIG_05
    # # ---------------------------------------------------

    # sig_05 = (
    #     st_population_percentage > 33
    # )
    sig_05 = 0

    # ---------------------------------------------------
    # FINAL TRIGGER
    #
    # ONLY SIG_01 OR SIG_02
    # ---------------------------------------------------

    final_signal = (
        sig_01
        or
        sig_02
        or sig_04
    )
    intensity = int(sig_01)+ int(sig_02)+int(sig_04)

    # ---------------------------------------------------
    # PRINT VALUES
    # ---------------------------------------------------

    print()
    print("=" * 60)
    print(f"Forest Degradation — UID: {uid}")
    print("=" * 60)

    # print()
    # print("SIG_01")
    # print(
    #     f"Total deforestation area : "
    #     f"{total_deforestation_area/mws_area:.3f} ha"
    # )
    # print(
    #     f"Total degradation area   : "
    #     f"{total_degradation_area/mws_area:.3f} ha"
    # )
    # print(
    #     f"sig_01                   : "
    #     f"{sig_01}"
    # )

    print()
    print(forest_to_farm_area/tree_cover_area)
    

    # print("Frag area ratio " , frag_area/tree_cover_area)
    # print("SIG_02")
    # print("frag area ", frag_area)
    print(
        f"Average tree cover area  : "
        f"{tree_cover_area:.3f} ha"
    )
    # print(
    #     f"Total afforestation     : "
    #     f"{total_afforestation_area:.3f} ha"
    # )
    # print(
    #     f"Total deforestation     : "
    #     f"{total_deforestation_area:.3f} ha"
    # )
    # print(
    #     f"75% of deforestation    : "
    #     f"{total_deforestation_area * 0.75:.3f} ha"
    # )
    # print(
    #     f"sig_02                   : "
    #     f"{sig_02}"
    # )

    # print()
    # print("SIG_03")
    # print(
    #     f"Terrain description      : "
    #     f"{terrain_description}"
    # )
    # print(
    #     f"sig_03                   : "
    #     f"{sig_03}"
    # )

    # print()
    print("SIG_04")
    print(
        f"Forest to farm area      : "
        f"{forest_to_farm_area:.3f} ha"
    )
    # print(
    #     f"sig_04                   : "
    #     f"{sig_04}"
    # )

    # print()
    # print("SIG_05")
    # print(
    #     f"ST population %          : "
    #     f"{st_population_percentage:.3f}%"
    # )
    # print(
    #     f"sig_05                   : "
    #     f"{sig_05}"
    # )

    print()
    print("-" * 60)
    print(
        f"FINAL SIGNAL             : "
        f"{final_signal}"
    )
    print("=" * 60)


    # ---------------------------------------------------
    # RETURN
    # ---------------------------------------------------

    return {
        "sig_01": sig_01,
        "sig_02": sig_02,
        "sig_03": sig_03,
        "sig_04": sig_04,
        "sig_05": sig_05,
        "final_signal": final_signal,
        "intensity": intensity

    }


# -------------------------------------------------------
# COMMAND-LINE INTERFACE
# -------------------------------------------------------

def main():

    if len(sys.argv) != 3:

        print(
            "Usage: python signal_forest_degradation.py "
            "<excel_file> <UID>"
        )

        sys.exit(1)

    excel_file = sys.argv[1]
    uid = sys.argv[2]

    signals = compute_signals(
        excel_file,
        uid
    )

    print()
    print("Signals")
    print("-" * 50)

    for key, value in signals.items():

        print(
            f"{key:35}: {value}"
        )


if __name__ == "__main__":
    main()