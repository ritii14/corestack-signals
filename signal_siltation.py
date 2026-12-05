
import re
import numpy as np
import pandas as pd
from scipy.stats import kendalltau


SHEET_NAME = "surfaceWaterBodies_annual"
UID_CANDIDATES = ["UID", "uid", "mws_id"]


def get_row(df, uid):
    """Return the row for a UID, or None if it is absent."""
    uid_column = next(
        (column for column in UID_CANDIDATES if column in df.columns),
        None
    )

    if uid_column is None:
        raise ValueError(
            f"No UID column found. Available columns: {list(df.columns)}"
        )

    matches = (
        df[uid_column].astype(str).str.strip()
        == str(uid).strip()
    )

    if not matches.any():
        return None

    return df.loc[matches].iloc[0]


def get_year_columns(df, prefix):
    """Get annual columns matching a prefix, sorted chronologically."""
    pattern = re.compile(
        rf"^{re.escape(prefix)}(\d{{4}}-\d{{4}})$"
    )

    columns = []

    for column in df.columns:
        match = pattern.match(str(column))

        if match:
            start_year = int(match.group(1).split("-")[0])
            columns.append((start_year, column))

    return [column for _, column in sorted(columns)]


def calculate_ratio(row, df):
    """
    Calculate mean(rabi area / kharif area).

    Rabi and kharif columns are sorted chronologically and paired
    by position. Missing values and zero kharif areas are excluded.
    """
    rabi_columns = get_year_columns(df, "rabi_area_in_ha_")
    kharif_columns = get_year_columns(df, "kharif_area_in_ha_")

    if not rabi_columns or not kharif_columns:
        return np.nan

    ratios = []

    for rabi_column, kharif_column in zip(
        rabi_columns, kharif_columns
    ):
        rabi_area = pd.to_numeric(
            pd.Series([row[rabi_column]]), errors="coerce"
        ).iloc[0]

        kharif_area = pd.to_numeric(
            pd.Series([row[kharif_column]]), errors="coerce"
        ).iloc[0]

        if (
            pd.notna(rabi_area)
            and pd.notna(kharif_area)
            and kharif_area > 0
        ):
            ratios.append(rabi_area / kharif_area)

    if not ratios:
        return np.nan

    return float(np.mean(ratios))


def get_total_area_series(row, df):
    """Extract valid total-area values in chronological order."""
    columns = get_year_columns(df, "total_area_in_ha_")

    values = []

    for column in columns:
        value = pd.to_numeric(
            pd.Series([row[column]]), errors="coerce"
        ).iloc[0]

        if pd.notna(value) and np.isfinite(value):
            values.append((column, float(value)))

    return values


def trend_mann_kendall(area_series):
    """
    Calculate Kendall's tau, p-value, and Sen's slope.

    Sen's slope is measured in hectares per year. The year interval
    is approximated using the starting years in the column names.
    """
    if len(area_series) < 2:
        return {
            "kendall_tau": np.nan,
            "mann_kendall_p_value": np.nan,
            "sen_slope_ha_per_year": np.nan,
        }

    years = []
    areas = []

    for column, area in area_series:
        match = re.search(r"(\d{4})-\d{4}$", column)

        if match:
            years.append(int(match.group(1)))
            areas.append(area)

    if len(areas) < 2:
        return {
            "kendall_tau": np.nan,
            "mann_kendall_p_value": np.nan,
            "sen_slope_ha_per_year": np.nan,
        }

    tau, p_value = kendalltau(years, areas)

    slopes = []

    for i in range(len(areas)):
        for j in range(i + 1, len(areas)):
            year_difference = years[j] - years[i]

            if year_difference != 0:
                slopes.append(
                    (areas[j] - areas[i]) / year_difference
                )

    sen_slope = float(np.median(slopes)) if slopes else np.nan

    return {
        "kendall_tau": float(tau) if pd.notna(tau) else np.nan,
        "mann_kendall_p_value": (
            float(p_value) if pd.notna(p_value) else np.nan
        ),
        "sen_slope_ha_per_year": sen_slope,
    }


def trend_first_last(area_series):
    """Last year's area minus first year's area, in hectares."""
    if len(area_series) < 2:
        return np.nan

    return area_series[-1][1] - area_series[0][1]


def trend_two_year_means(area_series):
    """
    Mean of final two areas minus mean of initial two areas,
    in hectares.
    """
    if len(area_series) < 4:
        return np.nan

    initial_mean = np.mean([
        area_series[0][1],
        area_series[1][1],
    ])

    final_mean = np.mean([
        area_series[-2][1],
        area_series[-1][1],
    ])

    return float(final_mean - initial_mean)


def compute_signals(excel_file, uid):
    """
    Siltation signals.

    sig_01: mean(rabi area / kharif area) < 0.5
    sig_02: Sen's slope from the Mann-Kendall trend analysis < 1 ha/year

    final_signal = sig_01 OR sig_02
    intensity = sig_01 + sig_02
    """
    df = pd.read_excel(excel_file, sheet_name=SHEET_NAME)

    row = get_row(df, uid)

    if row is None:
        print(
            f"UID {uid} not found in sheet '{SHEET_NAME}' "
            f"of {excel_file}."
        )
        return {
            "sig_01": 0,
            "sig_02": 0,
            "final_signal": 0,
            "intensity": 0
        }

    # Signal 1: mean rabi/kharif water-area ratio
    mean_ratio = calculate_ratio(row, df)
    print(mean_ratio)

    sig_01 = (
        bool(mean_ratio < 0.95)
        if pd.notna(mean_ratio)
        else False
    )

    # Calculate all three trend methods
    area_series = get_total_area_series(row, df)

    mann_kendall_results = trend_mann_kendall(area_series)
    first_last_trend = trend_first_last(area_series)
    two_year_mean_trend = trend_two_year_means(area_series)

    # Signal 2 currently uses Sen's slope from the
    # Mann-Kendall trend analysis.
    sen_slope = mann_kendall_results["sen_slope_ha_per_year"]
    print(sen_slope)

    sig_02 = (
        bool(sen_slope < 0)
        if pd.notna(sen_slope)
        else False
    )

    final_signal = bool(sig_01 or sig_02)
    intensity = int(sig_01) + int(sig_02)
    print("sig 1  - ", sig_01, ", sig 2 - ", sig_02)


    return {
        "sig_01": sig_01,
        "sig_02": sig_02,
        "final_signal": final_signal,
        "intensity": intensity,

        # Signal 1 diagnostic
        "mean_rabi_kharif_ratio": mean_ratio,

        # Trend method 1: Mann-Kendall + Sen's slope
        "kendall_tau": mann_kendall_results["kendall_tau"],
        "mann_kendall_p_value": (
            mann_kendall_results["mann_kendall_p_value"]
        ),
        "sen_slope_ha_per_year": sen_slope,

        # Trend method 2: last - first
        "first_last_trend_ha": first_last_trend,

        # Trend method 3: final-two mean - initial-two mean
        "two_year_mean_trend_ha": two_year_mean_trend,
    }
