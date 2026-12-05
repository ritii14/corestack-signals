# signal_soil_degradation.py

import json
import os
import sys

import ee
import geemap
import pandas as pd


# -------------------------------------------------------
# EARTH ENGINE INITIALIZATION
# -------------------------------------------------------

ee.Initialize(project="riti-483509")

PROJECT_ID = "ee-mtpictd-ratinder-mcs"

ASSET_BASE = f"projects/{PROJECT_ID}/assets/"
MODEL_DATE = "20260311"
SUFFIX = "_new_reproj"


# -------------------------------------------------------
# BUILD SOIL MOSAICS
# -------------------------------------------------------

def build_mosaic(nutrient):

    images = []

    for aez in range(2, 20):

        img = ee.Image(
            f"{ASSET_BASE}AEZ_{aez}_{nutrient}_{MODEL_DATE}{SUFFIX}"
        )

        images.append(img)

    return (
        ee.ImageCollection(images)
        .mosaic()
        .rename(nutrient)
    )


N = build_mosaic("N")
P = build_mosaic("P")
K = build_mosaic("K")
OC = build_mosaic("OC")

OC_OLM = ee.Image(
    ASSET_BASE + "PanIndia_OLM_OC_Raw"
).rename("OC_OLM")

soil_image = (
    N
    .addBands(P)
    .addBands(K)
    .addBands(OC)
    .addBands(OC_OLM)
)


# -------------------------------------------------------
# HELPERS
# -------------------------------------------------------

def get_row(df, uid):

    uid_col = "UID" if "UID" in df.columns else "mws_id"

    row = df[df[uid_col] == uid]

    if row.empty:
        raise ValueError(f"UID {uid} not found.")

    return row.iloc[0]


def get_columns(df, prefix):

    cols = sorted([
        c for c in df.columns
        if c.startswith(prefix)
    ])

    if len(cols) == 0:
        print(
            f"Warning: No columns found with prefix "
            f"{prefix}. Using 0."
        )

    return cols


def compute_mean(row, cols):

    if len(cols) == 0:
        return 0

    return (
        pd.to_numeric(
            row[cols],
            errors="coerce"
        )
        .mean()
    )


# -------------------------------------------------------
# EARTH ENGINE HELPERS
# -------------------------------------------------------

def load_geometry(block_name, uid):

    geojson_file = (
        f"{block_name}_mws_layers_features.json"
    )

    with open(geojson_file) as f:
        geojson = json.load(f)

    mws_fc = ee.FeatureCollection(geojson)

    feature = (
        mws_fc
        .filter(
            ee.Filter.eq("uid", uid)
        )
        .first()
    )

    return ee.Feature(feature).geometry()


def area_below_threshold(
    image,
    threshold,
    geom,
):

    area_img = (
        ee.Image.pixelArea()
        .rename("area")
        .divide(10000)
        .updateMask(
            image.lt(threshold)
        )
    )

    result = area_img.reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=geom,
        scale=30,
        maxPixels=1e13,
    )

    value = result.get("area")

    if value is None:
        return 0

    return ee.Number(value).getInfo()

# def area_below_threshold_from_excel(row, nutrient, threshold):
#     """
#     Estimate area below a threshold using percentile values
#     from the soil-health Excel sheet.

#     Returns area in hectares.
#     """

#     percentile_points = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95]

#     if nutrient in ["N", "P", "K"]:
#         suffix = "_in_kg_per_ha"
#     elif nutrient == "OC":
#         suffix = "_in_percent"
#     else:
#         raise ValueError(f"Unknown nutrient: {nutrient}")

#     values = []

#     for p in percentile_points:
#         col = f"{nutrient}_p{p:02d}{suffix}"
#         value = pd.to_numeric(row[col], errors="coerce")
#         values.append(value)

#     cropped_area = pd.to_numeric(
#         row["area_under_cropping_in_ha"],
#         errors="coerce"
#     )

#     if pd.isna(cropped_area):
#         return 0

#     # Below P5
#     if threshold <= values[0]:
#         estimated_percentile = 0

#     # Above P95
#     elif threshold >= values[-1]:
#         estimated_percentile = 100

#     else:
#         estimated_percentile = None

#         for i in range(len(values) - 1):

#             p1 = percentile_points[i]
#             p2 = percentile_points[i + 1]

#             v1 = values[i]
#             v2 = values[i + 1]

#             if v1 <= threshold <= v2:

#                 # Linear interpolation
#                 estimated_percentile = (
#                     p1
#                     + (threshold - v1)
#                     / (v2 - v1)
#                     * (p2 - p1)
#                 )

#                 break

#     if estimated_percentile is None:
#         return 0

#     return cropped_area * estimated_percentile / 100

def area_below_threshold_from_excel(row, nutrient, threshold):
    """
    Estimate cropped area below a nutrient threshold using
    percentile values and linear interpolation.

    Percentile values describe cropped land only.
    Returns estimated area in hectares.
    """

    import numpy as np
    import pandas as pd

    percentile_points = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95]

    if nutrient in ["N", "P", "K"]:
        suffix = "_in_kg_per_ha"
    elif nutrient == "OC":
        suffix = "_in_percent"
    else:
        raise ValueError(f"Unknown nutrient: {nutrient}")

    cropped_area = pd.to_numeric(
        row.get("area_under_cropping_in_ha"),
        errors="coerce"
    )

    if pd.isna(cropped_area) or cropped_area < 0:
        return np.nan

    if cropped_area == 0:
        return 0.0

    values = []

    for p in percentile_points:
        col = f"{nutrient}_p{p:02d}{suffix}"

        if col not in row.index:
            return np.nan

        value = pd.to_numeric(row[col], errors="coerce")

        if pd.isna(value):
            return np.nan

        values.append(float(value))

    # Percentile values must be non-decreasing.
    if any(values[i] > values[i + 1]
           for i in range(len(values) - 1)):
        return np.nan

    # Threshold below P5: assume 5% of cropped area.
    if threshold < values[0]:
        estimated_percentile = 5.0

    # Threshold at or above P95: assume 95% of cropped area.
    elif threshold >= values[-1]:
        estimated_percentile = 95.0

    else:
        estimated_percentile = None

        for i in range(len(values) - 1):
            p1, p2 = percentile_points[i:i + 2]
            v1, v2 = values[i], values[i + 1]

            # Threshold lies between adjacent percentile values.
            if v1 <= threshold < v2:
                if v2 == v1:
                    estimated_percentile = float(p2)
                else:
                    estimated_percentile = (
                        p1
                        + (threshold - v1)
                        / (v2 - v1)
                        * (p2 - p1)
                    )
                break

            # Threshold exactly equals a percentile value.
            if threshold == v1:
                estimated_percentile = float(p1)
                break

        if estimated_percentile is None:
            return np.nan

    return cropped_area * estimated_percentile / 100.0

# -------------------------------------------------------
# MAIN FUNCTION
# -------------------------------------------------------

def compute_signals(
    excel_file,
    uid,
):

    block_name = os.path.splitext(
        os.path.basename(excel_file)
    )[0]
    print(uid)

    crop_df = pd.read_excel(
        excel_file,
        sheet_name="croppingIntensity_annual"
    )

    crop_row = get_row(
        crop_df,
        uid
    )

    # geom = load_geometry(
    #     block_name,
    #     uid
    # )
    soil_df = pd.read_excel(
        excel_file,
        sheet_name="soil_health"
    )

    soil_row = get_row(
        soil_df,
        uid
    )

    # -------------------------------------------------------
    # CROPPING AREA
    # -------------------------------------------------------

    total_cols = get_columns(
        crop_df,
        "sum_area_in_ha"
    )

    total = pd.to_numeric(
        crop_row[total_cols],
        errors="coerce"
    )
    yearly_crop_area = (
        total.fillna(0).values
    )

    if len(yearly_crop_area):
        cropping_area = yearly_crop_area.mean()
    else:
        cropping_area = 0

    if cropping_area == 0:
        print(
            "Warning: Cropping area is zero."
        )

    # -------------------------------------------------------
    # LOW NUTRIENT AREAS (ha)
    # -------------------------------------------------------

    # low_n_area = area_below_threshold(
    #     N,
    #     280,
    #     geom,
    # )

    # low_p_area = area_below_threshold(
    #     P,
    #     10,
    #     geom,
    # )

    # low_k_area = area_below_threshold(
    #     K,
    #     120,
    #     geom,
    # )

    # low_oc_area = area_below_threshold(
    #     OC,
    #     0.5,
    #     geom,
    # )
    low_n_area = area_below_threshold_from_excel(
        soil_row,
        "N",
        120
    )

    low_p_area = area_below_threshold_from_excel(
        soil_row,
        "P",
        25
    )

    mid_p_area = area_below_threshold_from_excel(
        soil_row,
        "P",
        25
    )

    low_k_area = area_below_threshold_from_excel(
        soil_row,
        "K",
        210
    )
    mid_k_area = area_below_threshold_from_excel(
        soil_row,
        "K",
        280
    )

    low_oc_area = area_below_threshold_from_excel(
        soil_row,
        "OC",
        0.5
    )

    # -------------------------------------------------------
    # RATIOS
    # -------------------------------------------------------
    cropping_area =  soil_row["area_under_cropping_in_ha"]

    if cropping_area > 0:

        nitrogen_ratio = (
            low_n_area /
            cropping_area
        )

        phosphorus_ratio = (
            low_p_area /
            cropping_area
        )

        mid_phosphorus_ratio = (
            mid_p_area /
            cropping_area
        )

        potassium_ratio = (
            low_k_area /
            cropping_area
        )

        mid_potassium_ratio = (
            mid_k_area /
            cropping_area
        )

        organic_carbon_ratio = (
            low_oc_area /
            cropping_area
        )

    else:

        nitrogen_ratio = 0
        phosphorus_ratio = 0
        potassium_ratio = 0
        organic_carbon_ratio = 0
        mid_phosphorus_ratio=0

    # -------------------------------------------------------
    # SIGNALS
    # -------------------------------------------------------

    sig_01 = nitrogen_ratio >= 0.95

    sig_02 = phosphorus_ratio > 0.8

    sig_03 = potassium_ratio > 0.4

    sig_04 = organic_carbon_ratio >= 0.4


    print(cropping_area)
    print("nitrogen -", nitrogen_ratio, " phos - ", phosphorus_ratio, "mid ", mid_phosphorus_ratio, "pott - ", potassium_ratio, "mid ", mid_potassium_ratio, " OC ", organic_carbon_ratio)

        # -------------------------------------------------------
    # FINAL SIGNAL
    # -------------------------------------------------------

    activated = (
        int(sig_01)
        + int(sig_02)
        + int(sig_03)
        + int(sig_04)
    )

    final_signal = activated >= 2
    intensity = activated
    # final_signal= (sig_01 or sig_04) and (sig_02 or sig_03)

    return {
        "sig_01": sig_01,
        "sig_02": sig_02,
        "sig_03": sig_03,
        "sig_04": sig_04,
        "sig_05": 0,
        "final_signal": final_signal,
        "intensity":intensity
    }


# -------------------------------------------------------
# MAIN
# -------------------------------------------------------

def main():

    if len(sys.argv) != 3:

        print(
            "Usage: python signal_soil_degradation.py "
            "<excel_file> <UID>"
        )

        sys.exit(1)

    excel_file = sys.argv[1]
    uid = sys.argv[2]

    signals = compute_signals(
        excel_file,
        uid,
    )

    print("\nSignals")
    print("-" * 40)

    for key, value in signals.items():
        print(f"{key:15}: {value}")


if __name__ == "__main__":
    main()