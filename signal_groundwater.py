
import ast
import sys
import pandas as pd


SAFE_CLASSES = ["Safe"]


def get_value(row, column_name, default=0):
    if row is None:
        return None
    if column_name not in row.index:
        return default

    value = row[column_name]

    if pd.isna(value):
        return default

    return value


def get_columns(df, prefix):
    return [
        column for column in df.columns
        if column.startswith(prefix)
    ]


def average_numeric_columns(df, prefix):
    columns = get_columns(df, prefix)

    if not columns:
        return None

    values = pd.to_numeric(df[columns].iloc[0], errors="coerce")
    values = values.dropna()

    if values.empty:
        return None

    return values.mean()


def parse_list(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []

    if isinstance(value, list):
        return value

    if isinstance(value, str):
        value = value.strip()

        if not value:
            return []

        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, list):
                return parsed
        except (ValueError, SyntaxError):
            pass

        return [item.strip() for item in value.split(",") if item.strip()]

    return []


def get_row(df, uid, uid_col="UID"):
    if uid_col not in df.columns:
        raise ValueError(
            f"Column '{uid_col}' not found in the dataframe."
        )

    row = df[df[uid_col].astype(str) == str(uid)]

    if row.empty:
        return None

    return row.iloc[0]


def compute_signals(excel_file, uid):
    xls = pd.ExcelFile(excel_file)

    # Read sheets
    soge_df = pd.read_excel(xls, sheet_name="soge_vector")
    hydro_df = pd.read_excel(xls, sheet_name="hydrological_annual")
    connectivity_df = pd.read_excel(xls, sheet_name="mws_connectivity")
    aquifer_df = pd.read_excel(xls, sheet_name="aquifer_vector")
    crop_df = pd.read_excel(xls, sheet_name="croppingIntensity_annual")
    river_df = pd.read_excel(xls, sheet_name="river")

    if "canal" in xls.sheet_names:
        canal_df = pd.read_excel(xls, sheet_name="canal")
    else:
        print("Warning: 'canal' sheet not found. Using empty dataframe.")
        canal_df = pd.DataFrame(columns=["UID"])

    # Get rows for the given UID
    soge_row = get_row(soge_df, uid)
    hydro_row = get_row(hydro_df, uid)
    connectivity_row = get_row(connectivity_df, uid)
    aquifer_row = get_row(aquifer_df, uid)
    crop_row = get_row(crop_df, uid)
    river_row = get_row(river_df, uid)

    canal_row = None
    if not canal_df.empty:
        matching_canal = canal_df[
            canal_df["UID"].astype(str) == str(uid)
        ]

        if not matching_canal.empty:
            canal_row = matching_canal.iloc[0]

    import re

    def calculate_soge_signal(row):
        if row is None:
            return None

        # Case 1: Direct aggregate column
        if "class_name" in row.index:
            value = row["class_name"]
            if pd.notna(value) and str(value).strip():
                return str(value).strip()

        # Case 2: Year-wise class_name columns
        year_cols = []

        for col in row.index:
            match = re.match(
                r"^class_name_(\d{4})$",
                str(col).strip(),
                re.IGNORECASE
            )

            if match:
                year_cols.append((int(match.group(1)), col))

        if not year_cols:
            return None

        # Sort by year and take the latest available non-null value
        year_cols.sort(reverse=True)

        for year, col in year_cols:
            value = row[col]

            if pd.notna(value) and str(value).strip():
                return str(value).strip()

        return None


    # Signal 1: SOge class is not Safe
    # soge_class_name = get_value(
    #     soge_row, "class_name", default=None
    # )
    # soge_class_name = calculate_soge_signal(soge_row, uid)
    # print(soge_class_name)
    soge_class_name = calculate_soge_signal(soge_row)

    # print("SOge class name:", soge_class_name)

    # Signal 2: Mean annual groundwater delta is less than 50 mm
    mean_annual_delta_g_mm = get_value(
        hydro_row, "mean_annual_delta_g_mm", default=None
    )


    # If the aggregate column is unavailable, average the annual
    # DeltaG columns when they are present.
    if mean_annual_delta_g_mm is None:
        delta_g_columns = get_columns(hydro_df, "DeltaG_in_mm_")

        if delta_g_columns:
            delta_g_values = pd.to_numeric(
                hydro_row[delta_g_columns], errors="coerce"
            ).dropna()

            if not delta_g_values.empty:
                mean_annual_delta_g_mm = delta_g_values.mean()

    prec_columns = get_columns(hydro_df, "Precipitation_in_mm_")
    if prec_columns:
        prec_values = pd.to_numeric(
            hydro_row[prec_columns], errors="coerce"
        ).dropna()
    mean_prec = prec_values.mean()
    # print(soge_class_name)

    sig_01 = (
        mean_prec<800 and soge_class_name not in SAFE_CLASSES
        if soge_class_name is not None
        else False
    )

    sig_02 = (
        float(mean_annual_delta_g_mm) < -70
        if mean_annual_delta_g_mm is not None
        else False
    )

    # print(mean_annual_delta_g_mm)

    # Signal 3: No upstream MWS
    upstream_mws = parse_list(
        get_value(connectivity_row, "upstream_mws", default=[])
    )
    # print(upstream_mws)
    # Check whether UID exists in river sheet
    has_river = (
        river_df["UID"].astype(str).eq(str(uid)).any()
        if "UID" in river_df.columns
        else False
    )

    # Check whether UID exists in canal sheet
    has_canal = (
        canal_df["UID"].astype(str).eq(str(uid)).any()
        if "UID" in canal_df.columns
        else False
    )

    sig_03 = len(upstream_mws) ==0

    # Signal 4: Aquifer type is Hard rock
    aquifer_type = get_value(
        aquifer_row, "aquifer_class", default=None
    )

    sig_04 = (
         not has_river and not has_canal
    )

    # Signal 5: Cropping intensity > 1.5 and no river or canal
    cropping_intensity = get_value(
        crop_row, "cropping_intensity", default=None
    )

    if cropping_intensity is None:
        cropping_intensity = average_numeric_columns(
            pd.DataFrame([crop_row]), "cropping_intensity_unit_less_"
        )

    print(cropping_intensity)
    sig_05 = (
        float(cropping_intensity) > 1.6
        if cropping_intensity is not None
        else False
    )

    # Final trigger:
    # sig_01 OR (sig_02 AND (sig_03 OR sig_04 OR sig_05))
    final_signal = (sig_01 or sig_02) and ((sig_03 or sig_04 or sig_05))
    

    # Intensity out of 4:
    # sig_01 + (sig_02 AND sig_03)
    #         + (sig_02 AND sig_04)
    #         + (sig_02 AND sig_05)
    intensity = (
        (int(sig_01) + int(sig_02))*(int(sig_03) + int(sig_04) + int(sig_05))
    )
    print("sig 1  - ", sig_01, ", sig 2 - ", sig_02, ", sig 3 - ", sig_03, ", sig 4 - ", sig_04, ", sig 5 - ", sig_05)

    return {
        "final_signal": final_signal,
        "intensity": intensity,
        "sig_01": sig_01,
        "sig_02": sig_02,
        "sig_03": sig_03,
        "sig_04": sig_04,
        "sig_05": sig_05,
    }


def main():
    if len(sys.argv) != 3:
        print("Usage: python signal_groundwater.py <excel_file> <uid>")
        sys.exit(1)

    excel_file = sys.argv[1]
    uid = sys.argv[2]

    signals = compute_signals(excel_file, uid)
    print(signals)


if __name__ == "__main__":
    main()