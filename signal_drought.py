# signal_drought.py

import sys
import pandas as pd


def get_row(df, uid, uid_col="UID"):
    row = df[df[uid_col] == uid]
    if row.empty:
        raise ValueError(f"UID '{uid}' not found.")
    return row.iloc[0]


def get_columns(df, prefix):
    cols = [c for c in df.columns if c.startswith(prefix)]
    if len(cols) == 0:
        print(f"Warning: No columns found with prefix '{prefix}'. Using 0.")
    return sorted(cols)


def compute_mean(row, cols):
    if len(cols) == 0:
        return 0
    return pd.to_numeric(row[cols], errors="coerce").mean()


def compute_max(row, cols):
    if len(cols) == 0:
        return 0
    return pd.to_numeric(row[cols], errors="coerce").max()

def compute_min(row, cols):
    if len(cols) == 0:
        return 0
    return pd.to_numeric(row[cols], errors="coerce").min()


def compute_trend(row, cols):
    if len(cols) < 2:
        return 0

    values = pd.to_numeric(row[cols], errors="coerce").dropna().tolist()

    if len(values) < 2:
        return 0

    return values[-1] - values[0]


def day_of_year_range(row, cols):
    if len(cols) == 0:
        return 0

    dates = pd.to_datetime(row[cols], errors="coerce")

    doy = dates.dt.dayofyear.dropna()

    if len(doy) == 0:
        return 0

    return doy.max() - doy.min()

def compute_drought_frequency(row, moderate_cols, severe_cols):
    """
    For each year:
        drought duration = moderate weeks + severe weeks

    Count a drought occurrence when:
        moderate + severe >= 5

    Returns the total number of years/periods satisfying
    the drought-frequency condition.
    """

    droughtfreq = 0

    for moderate_col, severe_col in zip(
        moderate_cols,
        severe_cols
    ):
        moderate = pd.to_numeric(
            row[moderate_col],
            errors="coerce"
        )

        severe = pd.to_numeric(
            row[severe_col],
            errors="coerce"
        )

        if (
            pd.notna(moderate)
            and pd.notna(severe)
            and (moderate + severe) >= 5
        ):
            droughtfreq += 1

    return droughtfreq

def compute_signals(excel_file, uid):

    xls = pd.ExcelFile(excel_file)

    drought_df = pd.read_excel(xls, "croppingDrought_kharif")
    hydro_annual_df = pd.read_excel(xls, "hydrological_annual")
    hydro_seasonal_df = pd.read_excel(xls, "hydrological_seasonal")
    crop_df = pd.read_excel(xls, "croppingIntensity_annual")

    drought_row = get_row(drought_df, uid)
    annual_row = get_row(hydro_annual_df, uid)
    seasonal_row = get_row(hydro_seasonal_df, uid)
    crop_row = get_row(crop_df, uid)

    # ---------------------------------------------------
    # Signal 1
    # max(severe) + max(moderate) > 5
    # ---------------------------------------------------

    severe_cols = get_columns(drought_df, "Severe_in_weeks_")
    moderate_cols = get_columns(drought_df, "Moderate_in_weeks_")

    severe_mean = compute_mean(drought_row, severe_cols)
    moderate_mean = compute_mean(drought_row, moderate_cols)
    severe_max = compute_max(drought_row, severe_cols)
    moderate_max = compute_max(drought_row, moderate_cols)
    # print("severe max ", severe_max, " moderate max ", moderate_max)

    sig_01 = ((severe_mean + moderate_mean) > 1) and (severe_max + moderate_max) > 6

    # ---------------------------------------------------
    # Signal 2
    #
    # Existing condition:
    # max(dry spell) > 5
    #
    # AND
    #
    # Drought frequency:
    # Count years where
    # Moderate weeks + Severe weeks >= 5
    #
    # Require drought frequency > 4
    # ---------------------------------------------------

    dry_cols = get_columns(
        drought_df,
        "drysp_unit_4_weeks_"
    )

    dry_mean = compute_mean(
        drought_row,
        dry_cols
    )

    dry_max = compute_max(
        drought_row,
        dry_cols
    )

    moderate_cols = get_columns(
        drought_df,
        "Moderate_in_weeks_"
    )

    severe_cols = get_columns(
        drought_df,
        "Severe_in_weeks_"
    )

    drought_frequency = compute_drought_frequency(
        drought_row,
        moderate_cols,
        severe_cols
    )

    sig_02 = (
        (dry_mean > 2.5 and dry_max>4)
    )
    # print("dry spell - ", dry_mean, "dry max ", dry_max, " drought freq ", drought_frequency)

    # ---------------------------------------------------
    # Signal 3
    # rainfall
    # ---------------------------------------------------

    annual_cols = get_columns(hydro_annual_df, "Precipitation_in_mm_")
    runoff_cols = get_columns(hydro_annual_df, "RunOff_in_mm")
    kharif_cols = get_columns(
        hydro_seasonal_df,
        "precipitation_kharif_in_mm_",
    )

    annual_mean = compute_mean(annual_row, annual_cols)
    annual_min = compute_min(annual_row, annual_cols)
    kharif_mean = compute_mean(seasonal_row, kharif_cols)

    annual_trend = compute_trend(annual_row, annual_cols)

    ratio = 1
    if annual_mean != 0:
        ratio = kharif_mean / annual_mean

    annual_max = compute_max(annual_row, annual_cols)
    sig_03 = (
        (annual_mean < 600
        or ratio < 0.66) and annual_max<1500
    )

    print("annual mean ", annual_mean, "annual min ", annual_min, " ratio ", ratio, "annual max ", annual_max)

    # ---------------------------------------------------
    # Signal 4
    # monsoon onset variation
    # ---------------------------------------------------

    runoff_mean = compute_mean(annual_row, runoff_cols)
    ratio = 0
    if annual_mean != 0:
        ratio = runoff_mean / annual_mean
    sig_04 = ratio > 0.2
    print("runoff/ prec ratio ", ratio, "mean runoff ", runoff_mean)

    # ---------------------------------------------------
    # Signal 5
    # cropping intensity
    # ---------------------------------------------------

    crop_cols = get_columns(
        crop_df,
        "cropping_intensity_unit_less_",
    )

    crop_mean = compute_max(crop_row, crop_cols)

    # sig_05 = crop_mean < 0
    sig_05 = annual_min<400
    # print(crop_mean)

    # ---------------------------------------------------
    # Final
    # ---------------------------------------------------

    final_signal = (sig_01 or sig_02) and ((int(sig_03) + int(sig_04) + int(sig_05))>1)
    intensity = (int(sig_01)+int(sig_02))*(int(sig_03)+int(sig_04)+int(sig_05))

    return {
        "final_signal": final_signal,
        "sig_01": sig_01,
        "sig_02": sig_02,
        "sig_03": sig_03,
        "sig_04": sig_04,
        "sig_05": sig_05,
        "intensity":intensity
    }


def main():
    if len(sys.argv) != 3:
        print("Usage:")
        print("python signal_drought.py <excel_file> <UID>")
        sys.exit(1)

    excel_file = sys.argv[1]
    uid = sys.argv[2]

    signals = compute_signals(excel_file, uid)

    print("\nSignals")
    print("-" * 30)

    for k, v in signals.items():
        print(f"{k:15}: {v}")


if __name__ == "__main__":
    main()