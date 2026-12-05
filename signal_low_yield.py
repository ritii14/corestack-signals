# signal_low_yield.py

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, theilslopes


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
    Get all columns beginning with prefix.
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


# -------------------------------------------------------
# SIG_01
# -------------------------------------------------------

def compute_cropping_to_shrub_area(row, df):
    """
    Get cropping-to-shrub area.

    Source column:
        farm_to_scrub_land_area_in_ha
    """

    column = "farm_to_scrub_land_area_in_ha"

    if column not in df.columns:
        print(
            f"Warning: Column '{column}' not found. "
            f"Using 0."
        )
        return 0

    value = pd.to_numeric(
        row[column],
        errors="coerce"
    )

    if pd.isna(value):
        print(
            f"Warning: '{column}' is missing for this UID. "
            f"Using 0."
        )
        return 0

    return float(value)


# -------------------------------------------------------
# SIG_01
# -------------------------------------------------------

def compute_total_double_to_single_area(row, crop_row, df, crop_df):
    """
    Get cropping-to-shrub area.

    Source column:
        farm_to_barren_area_in_ha
    """

    column = "triple_to_double_area_in_ha"

    if column not in crop_df.columns:
        print(
            f"Warning: Column '{column}' not found. "
            f"Using 0."
        )
        return 0

    value = pd.to_numeric(
        crop_row[column],
        errors="coerce"
    )

    if pd.isna(value):
        print(
            f"Warning: '{column}' is missing for this UID. "
            f"Using 0."
        )
        return 0
    
    column = "area_in_ha"

    if column not in df.columns:
        print(
            f"Warning: Column '{column}' not found. "
            f"Using 0."
        )
        return 0

    den = pd.to_numeric(
        row[column],
        errors="coerce"
    )

    if pd.isna(den):
        print(
            f"Warning: '{column}' is missing for this UID. "
            f"Using 0."
        )
        return 0

    return float(value)/float(den)


# def template(row, df):

#     column = "kharif_cropped_area_percent_"


#     den = pd.to_numeric(
#         row[column],
#         errors="coerce"
#     )


#     return float(den)

def compute_kharif_cropped_area_percent(row, df):
    """
    Compute the average Kharif cropped-area percentage.

    Columns look like:
        kharif_cropped_area_percent_2021-2022
        kharif_cropped_area_percent_2022-2023
        ...

    Returns the average percentage across available years.
    """

    prefix = "kharif_cropped_area_percent_"

    cols = get_columns(df, prefix)

    if len(cols) == 0:
        return 0

    values = pd.to_numeric(
        row[cols],
        errors="coerce"
    ).dropna()

    if len(values) == 0:
        print(
            "Warning: No valid Kharif cropped-area "
            "percentage values found. Using 0."
        )
        return 0

    return float(values.mean())

def compute_sum_area(row, df):
    """
    Compute average total cropping area from yearly
    sum_area_in_ha* columns.

    Example columns:

        sum_area_in_ha_2021-2022
        sum_area_in_ha_2022-2023
        sum_area_in_ha_2023-2024
        sum_area_in_ha_2024-2025
    """

    prefix = "sum_area_in_ha"

    cols = get_columns(df, prefix)

    if len(cols) == 0:
        return 0

    values = pd.to_numeric(
        row[cols],
        errors="coerce"
    )

    values = values.dropna()

    if len(values) == 0:
        print(
            "Warning: No valid sum_area_in_ha values "
            "found. Using 0."
        )
        return 0

    return float(values.mean())


# -------------------------------------------------------
# CROPPING INTENSITY
# -------------------------------------------------------

def get_cropping_intensity(row, df):
    """
    Get yearly cropping intensity.

    Columns look like:

        cropping_intensity_unit_less_2021-2022
        cropping_intensity_unit_less_2022-2023
        cropping_intensity_unit_less_2023-2024
        cropping_intensity_unit_less_2024-2025

    Values are kept in their original units here.
    """

    prefix = "cropping_intensity_unit_less_"

    cols = get_columns(df, prefix)

    values = []

    for col in cols:

        value = pd.to_numeric(
            row[col],
            errors="coerce"
        )

        if pd.notna(value):

            values.append(
                (col, float(value))
            )

    if len(values) == 0:
        print(
            "Warning: No valid cropping intensity "
            "values found."
        )

    return values


# -------------------------------------------------------
# TREND 1: FINAL - INITIAL
# -------------------------------------------------------

def compute_final_initial_trend(values):
    """
    Compute relative change:

        100 * (final - initial) / initial

    Example:

        Initial = 1.50
        Final   = 1.35

        Trend = 100 * (1.35 - 1.50) / 1.50
              = -10%

    Negative value means cropping intensity decreased.
    """

    if len(values) < 2:
        print(
            "Warning: Fewer than 2 cropping intensity "
            "values. Cannot compute final-initial trend."
        )
        return 0

    initial = (values[0][1] + values[1][1])/2
    final = (values[-1][1]+values[-2][1])/2

    if initial == 0:
        print(
            "Warning: Initial cropping intensity is zero. "
            "Cannot compute percentage trend."
        )
        return 0

    return 100 * (final - initial) / initial


# -------------------------------------------------------
# TREND 2: MANN-KENDALL + SEN'S SLOPE
# -------------------------------------------------------

def compute_mk_trend(values):
    """
    Compute:

    1. Kendall tau
    2. Mann-Kendall p-value
    3. Sen's slope

    Sen's slope is computed on the original cropping
    intensity values.

    Negative Sen's slope means decreasing intensity.
    """

    if len(values) < 2:
        print(
            "Warning: Fewer than 2 cropping intensity "
            "values. Cannot compute MK trend."
        )

        return {
            "kendall_tau": 0,
            "mk_p_value": 1,
            "sen_slope": 0
        }

    y = np.array(
        [value for _, value in values],
        dtype=float
    )

    x = np.arange(
        len(y),
        dtype=float
    )

    # Mann-Kendall / Kendall tau
    tau, p_value = kendalltau(
        x,
        y
    )

    if np.isnan(tau):
        tau = 0

    if np.isnan(p_value):
        p_value = 1

    # Sen's slope
    slope_result = theilslopes(
        y,
        x,
        alpha=0.95
    )

    sen_slope = float(
        slope_result.slope
    )

    return {
        "kendall_tau": float(tau),
        "mk_p_value": float(p_value),
        "sen_slope": sen_slope
    }

def compute_average_prefix_value(row, df, prefix, name):
    """
    Compute the average of all numeric columns beginning with prefix.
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
            f"Warning: No valid values found for {name}. "
            f"Using 0."
        )
        return 0

    return float(values.mean())


def get_soge_class(row, df):
    """
    Get SOGE class from class_name.
    """
    column = "class_name"

    if column not in df.columns:
        print(
            f"Warning: Column '{column}' not found in soge_vector. "
            f"Using 'Unknown'."
        )
        return "Unknown"

    value = row[column]

    if pd.isna(value):
        return "Unknown"

    return str(value)

# -------------------------------------------------------
# MAIN SIGNAL COMPUTATION
# -------------------------------------------------------

def compute_signals(excel_file, uid):

    # ---------------------------------------------------
    # LOAD CHANGE DETECTION SHEET
    # ---------------------------------------------------

    try:

        change_df = pd.read_excel(
            excel_file,
            sheet_name="change_detection_degradation"
        )

    except Exception as e:

        print(
            "Warning: Could not read "
            "'change_detection_degradation' sheet."
        )

        print(
            f"Reason: {e}"
        )

        change_df = None

    try:

        change_crop_df = pd.read_excel(
            excel_file,
            sheet_name="change_detection_cropintensity"
        )

    except Exception as e:

        print(
            "Warning: Could not read "
            "'change_detection_degradation' sheet."
        )

        print(
            f"Reason: {e}"
        )

        change_crop_df = None

    # ---------------------------------------------------
    # LOAD CROPPING INTENSITY SHEET
    # ---------------------------------------------------

    try:

        crop_df = pd.read_excel(
            excel_file,
            sheet_name="croppingIntensity_annual"
        )

    except Exception as e:

        print(
            "Warning: Could not read "
            "'croppingIntensity_annual' sheet."
        )

        print(
            f"Reason: {e}"
        )

        crop_df = None

    # ---------------------------------------------------
    # SIG_01
    # ---------------------------------------------------

    cropping_to_shrub_area = 0
    sum_area = 0

    # Get cropping-to-shrub area
    if change_df is not None:

        try:

            change_row = get_row(
                change_df,
                uid
            )

            change_crop_row = get_row(
                change_crop_df,
                uid
            )

            cropping_to_shrub_area = (
                compute_cropping_to_shrub_area(
                    change_row,
                    change_df
                )
            )
            total_degradation_area = (
                compute_total_double_to_single_area(
                    change_row,
                    change_crop_row,
                    change_df,
                    change_crop_df
                )
            )

        except Exception as e:

            print(
                f"Warning while computing "
                f"cropping-to-shrub area: {e}"
            )

    # Get total cropping area
    if crop_df is not None:

        try:

            crop_row = get_row(
                crop_df,
                uid
            )

            sum_area = compute_sum_area(
                crop_row,
                crop_df
            )

        except Exception as e:

            print(
                f"Warning while computing "
                f"sum area: {e}"
            )

    # ---------------------------------------------------
    # SIG_01 CONDITION
    # ---------------------------------------------------
    #
    # sum_area > 10 ha
    # AND
    # cropping_to_shrub_area < 30 ha
    #

    # print("crop area ", sum_area , " crop to shrub area ", cropping_to_shrub_area)

    # ---------------------------------------------------
    # SIG_02
    # ---------------------------------------------------

    if crop_df is not None:

        try:

            crop_row = get_row(
                crop_df,
                uid
            )

            intensity_values = (
                get_cropping_intensity(
                    crop_row,
                    crop_df
                )
            )

        except Exception as e:

            print(
                f"Warning while computing cropping "
                f"intensity: {e}"
            )

            intensity_values = []

    else:

        intensity_values = []

    # ---------------------------------------------------
    # FINAL - INITIAL TREND
    # ---------------------------------------------------

    final_initial_trend = (
        compute_final_initial_trend(
            intensity_values
        )
    )
    

    # ---------------------------------------------------
    # MANN-KENDALL + SEN'S SLOPE SIGNAL 3
    # ---------------------------------------------------

    mk_result = compute_mk_trend(
        intensity_values
    )

    kendall_tau = (
        mk_result["kendall_tau"]
    )

    mk_p_value = (
        mk_result["mk_p_value"]
    )

    sen_slope = (
        mk_result["sen_slope"]
    )

    # Significant decreasing trend
    sig_05 = (
        sen_slope < 0
        and
        mk_p_value < 0.05
    )

        # ---------------------------------------------------
    # SIG_04 FEATURE: KHARIF CROPPED AREA %
    # ---------------------------------------------------

    try:

        Crop_drought_df = pd.read_excel(
            excel_file,
            sheet_name="croppingDrought_kharif"
        )

        crop_drought_row = get_row(
            Crop_drought_df,
            uid
        )

        kharif_cropped_area_percent = (
            compute_kharif_cropped_area_percent(
                crop_drought_row,
                Crop_drought_df
            )
        )

    except Exception as e:

        print(
            f"Warning while computing Kharif "
            f"cropped area percentage: {e}"
        )

        kharif_cropped_area_percent = 0

    print(
        f"Average Kharif cropped area % : "
        f"{kharif_cropped_area_percent:.3f}%"
    )
    
        # ---------------------------------------------------
    # CANDIDATE FEATURES FOR LOW YIELD
    # ---------------------------------------------------

    # ---------------------------------------------------
    # 1. AVERAGE ANNUAL RAINFALL
    # ---------------------------------------------------

    average_annual_rainfall = 0

    try:
        hydrological_df = pd.read_excel(
            excel_file,
            sheet_name="hydrological_annual"
        )

        hydrological_row = get_row(
            hydrological_df,
            uid
        )

        average_annual_rainfall = compute_average_prefix_value(
            hydrological_row,
            hydrological_df,
            "Precipitation_in_mm_",
            "annual rainfall"
        )

    except Exception as e:
        print(
            f"Warning while computing average annual rainfall: {e}"
        )

        average_annual_rainfall = 0

    print(
        f"Average annual rainfall : "
        f"{average_annual_rainfall:.3f} mm"
    )


    # ---------------------------------------------------
    # 2. AVERAGE DRY SPELL
    # ---------------------------------------------------

    average_dry_spell = 0

    try:
        drought_df = pd.read_excel(
            excel_file,
            sheet_name="croppingDrought_kharif"
        )

        drought_row = get_row(
            drought_df,
            uid
        )

        average_dry_spell = compute_average_prefix_value(
            drought_row,
            drought_df,
            "drysp_unit_4_weeks_",
            "dry spell"
        )

    except Exception as e:
        print(
            f"Warning while computing average dry spell: {e}"
        )

        average_dry_spell = 0

    print(
        f"Average dry spell       : "
        f"{average_dry_spell:.3f} weeks"
    )


    # ---------------------------------------------------
    # 3. SOGE CLASS
    # ---------------------------------------------------

    soge_class = "Unknown"

    try:
        soge_df = pd.read_excel(
            excel_file,
            sheet_name="soge_vector"
        )

        soge_row = get_row(
            soge_df,
            uid
        )

        soge_class = get_soge_class(
            soge_row,
            soge_df
        )

    except Exception as e:
        print(
            f"Warning while reading SOGE class: {e}"
        )

        soge_class = "Unknown"

    print(
        f"SOGE class               : "
        f"{soge_class}"
    )


    # ---------------------------------------------------
    # 4. AVERAGE DOUBLY CROPPED AREA
    # ---------------------------------------------------

    average_doubly_cropped_area = 0

    if crop_df is not None:

        try:
            crop_row = get_row(
                crop_df,
                uid
            )

            average_doubly_cropped_area = (
                compute_average_prefix_value(
                    crop_row,
                    crop_df,
                    "doubly_cropped_area_in_ha_",
                    "doubly cropped area"
                )
            )

        except Exception as e:
            print(
                f"Warning while computing average doubly "
                f"cropped area: {e}"
            )

            average_doubly_cropped_area = 0

    print(
        f"Average doubly cropped area : "
        f"{average_doubly_cropped_area:.3f} ha"
    )


    # ---------------------------------------------------
    # 5. AVERAGE TRIPLY CROPPED AREA
    # ---------------------------------------------------

    average_triply_cropped_area = 0

    if crop_df is not None:

        try:
            crop_row = get_row(
                crop_df,
                uid
            )

            average_triply_cropped_area = (
                compute_average_prefix_value(
                    crop_row,
                    crop_df,
                    "triply_cropped_area_in_ha_",
                    "triply cropped area"
                )
            )

            average_single_cropped_area = (
                compute_average_prefix_value(
                    crop_row,
                    crop_df,
                    "single_kharif_cropped_area_in_ha",
                    "single cropped area"
                )
            )

            

        except Exception as e:
            print(
                f"Warning while computing average triply "
                f"cropped area: {e}"
            )

            average_triply_cropped_area = 0

    print(
        f"Average triply cropped area : "
        f"{average_triply_cropped_area:.3f} ha"
    )
    print(
        f"Average single cropped area : "
        f"{average_single_cropped_area/sum_area:.3f} ha"
    )

    sig_01 = (
        0 < sum_area < 500
        and
        100*cropping_to_shrub_area/sum_area > 8
    )
    # print(cropping_to_shrub_area/sum_area)

    # Decreasing cropping intensity signal 2
    sig_02_final_initial = (
        final_initial_trend < 0
    )

    sig_03 = average_triply_cropped_area<15 and average_single_cropped_area<140

    sig_05 = soge_class!="Safe" and average_dry_spell>6

    sig_04 = kharif_cropped_area_percent<85# and average_triply_cropped_area<100

    # print("kharif cropped prec sig 4 - ", sig_04)

    # ---------------------------------------------------
    # FINAL TRIGGER
    # ---------------------------------------------------
    #
    # sig_01 OR sig_02
    #
    # Here we use both trend methods for comparison,
    # as in the current version of your code.
    #

    final_signal = (
        (sig_01
        or
        sig_02_final_initial or sig_03)
        and (sig_04 or sig_05)
    )
    # final_signal = cropping_to_shrub_area>30 or sig_02_final_initial<20
    intensity = (int(sig_01)+int(sig_02_final_initial)+int(sig_03))*(int(sig_04)+int(sig_05))

    # ---------------------------------------------------
    # RETURN
    # ---------------------------------------------------

    return {

        "sig_01": sig_01,

        "sig_02": sig_02_final_initial,

        "sig_05":
            sig_05,

        "sig_04":
            sig_04,

        "sig_03":
            sig_03,

        "final_signal":
            final_signal,
        
        "intensity": intensity

    }


# -------------------------------------------------------
# COMMAND-LINE INTERFACE
# -------------------------------------------------------

def main():

    if len(sys.argv) != 3:

        print(
            "Usage: python signal_low_yield.py "
            "<excel_file> <UID>"
        )

        sys.exit(1)

    excel_file = sys.argv[1]
    uid = sys.argv[2]

    signals = compute_signals(
        excel_file,
        uid
    )

    print(
        "\nSignals"
    )

    print(
        "-" * 50
    )

    for key, value in signals.items():

        print(
            f"{key:25}: {value}"
        )


if __name__ == "__main__":
    main()