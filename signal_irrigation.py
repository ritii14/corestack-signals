# signal_irrigation.py

import ast
import sys
import pandas as pd


SAFE_CLASSES = ["Safe"]


def parse_list(value):
    if pd.isna(value):
        return []

    if isinstance(value, list):
        return value

    try:
        parsed = ast.literal_eval(str(value))
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass

    return []


def get_row(df, uid):
    uid_col = "UID" if "UID" in df.columns else "mws_id"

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


def compute_sum(row, cols):
    if len(cols) == 0:
        return 0

    return pd.to_numeric(row[cols], errors="coerce").sum()


def compute_trend(row, cols):
    if len(cols) < 2:
        return 0

    values = pd.to_numeric(row[cols], errors="coerce").dropna().tolist()

    if len(values) < 2:
        return 0

    return values[-1] - values[0]


def count_decreases_above_threshold(row, cols, threshold):
    """
    Counts the number of times total surface-water area
    decreased by more than the given threshold between
    consecutive years.

    Example:
        values = [100, 95, 80, 78, 50]
        threshold = 10

        Decreases:
        100 -> 95  : 5   -> no
        95  -> 80  : 15  -> yes
        80  -> 78  : 2   -> no
        78  -> 50  : 28  -> yes

        Returns 2.
    """

    if len(cols) < 2:
        return 0

    values = (
        pd.to_numeric(row[cols], errors="coerce")
        .dropna()
        .tolist()
    )
    # print(values)

    if len(values) < 2:
        return 0

    count = 0

    for previous, current in zip(values[:-1], values[1:]):

        if(previous==0):
            continue
        decrease = (previous - current)/previous

        if decrease > threshold:
            count += 1

    return count

def compute_signals(excel_file, uid):

    xls = pd.ExcelFile(excel_file)

    surface_df = pd.read_excel(xls, "surfaceWaterBodies_annual")
    soge_df = pd.read_excel(xls, "soge_vector")
    hydro_df = pd.read_excel(xls, "hydrological_annual")
    connectivity_df = pd.read_excel(xls, "mws_connectivity")
    aquifer_df = pd.read_excel(xls, "aquifer_vector")
    nrega_df = pd.read_excel(xls, "nrega_annual")

    if "river" in xls.sheet_names:
        river_df = pd.read_excel(xls, "river")
    else:
        print("Warning: Sheet 'river' not found.")
        river_df = pd.DataFrame(columns=["UID"])

    if "canal" in xls.sheet_names:
        canal_df = pd.read_excel(xls, "canal")
    else:
        print("Warning: Sheet 'canal' not found. for ", excel_file)

        canal_df = pd.DataFrame(columns=["UID"])

    surface_row = get_row(surface_df, uid)
    soge_row = get_row(soge_df, uid)
    hydro_row = get_row(hydro_df, uid)
    conn_row = get_row(connectivity_df, uid)
    aquifer_row = get_row(aquifer_df, uid)
    nrega_row = get_row(nrega_df, uid)

    # -------------------------------------------------
    # Signal 1
    # -------------------------------------------------

    rabi_cols = get_columns(surface_df, "rabi_area_in_ha_")
    kharif_cols = get_columns(surface_df, "kharif_area_in_ha_")

    cropping_df = pd.read_excel(
        xls,
        "croppingIntensity_annual"
    )

    ratios = []

    for rabi_col, kharif_col in zip(rabi_cols, kharif_cols):
        rabi = pd.to_numeric(surface_row[rabi_col], errors="coerce")
        kharif = pd.to_numeric(surface_row[kharif_col], errors="coerce")

        if pd.notna(rabi) and pd.notna(kharif) and kharif != 0:
            ratios.append(rabi / kharif)

    ratio = sum(ratios) / len(ratios) if ratios else 0
    sig_01 = ratio < 0.995
    

    # Both conditions must be satisfied
    # sig_01 = (
    #     ratio
    #     and double_crop_signal
    # )

    # -------------------------------------------------
    # Signal 2
    # -------------------------------------------------

    total_cols = get_columns(surface_df, "total_area_in_ha_")

    trend = compute_trend(surface_row, total_cols)


    current_sig_02 = trend < 0

    decrease_threshold = 0

    decrease_count = count_decreases_above_threshold(
        surface_row,
        total_cols,
        decrease_threshold
    )

    significant_decrease_signal = (
        decrease_count >= 0.5*len(total_cols)
    )

    # Signal 2 requires BOTH conditions
    sig_02 = (
        current_sig_02
        and significant_decrease_signal
    )

    print(
        uid,
        "trend =", trend,
        "decrease_count =", decrease_count
    )

    # print(uid)
    # print(trend)

    # -------------------------------------------------
    # Signal 3
    # -------------------------------------------------

    soge = str(soge_row["class_name"]).strip()

    soge_signal = soge == "Semi-Critical" or soge == "Critical"#not in SAFE_CLASSES

    delta_cols = get_columns(hydro_df, "DeltaG_in_mm_")

    delta_mean = compute_mean(hydro_row, delta_cols)

    groundwater_signal = delta_mean < -120

    upstream = parse_list(conn_row["upstream_mws"])

    no_upstream = len(upstream) <= 2

    hardrock = str(aquifer_row["aquifer_class"]).strip() == "Hard Rock"

    sig_03 = (soge_signal or groundwater_signal) and (no_upstream)
    # print(soge, soge_signal, delta_mean, groundwater_signal, no_upstream)
    

    # -------------------------------------------------
    # Signal 4
    # -------------------------------------------------

    mws_df = pd.read_excel(xls, "mws")
    mws_row = get_row(mws_df, uid)

    mws_area = pd.to_numeric(
        mws_row["area_in_ha"],
        errors="coerce"
    )

    total_cols = get_columns(
        surface_df,
        "rabi_area_in_ha_"
    )

    surface_water_percentages = []

    if pd.notna(mws_area) and mws_area > 0:

        for col in total_cols:

            surface_area = pd.to_numeric(
                surface_row[col],
                errors="coerce"
            )

            if pd.notna(surface_area):
                percentage = (
                    surface_area / mws_area
                ) * 100

                surface_water_percentages.append(
                    percentage
                )

    average_surface_water_percentage = (
        sum(surface_water_percentages)
        / len(surface_water_percentages)
        if surface_water_percentages
        else 0
    )


    river_exists = (
        "UID" in river_df.columns
        and uid in river_df["UID"].values
    )

    canal_exists = (
        "UID" in canal_df.columns
        and uid in canal_df["UID"].values
    )

    no_river = not river_exists
    no_canal = not canal_exists

    low_surface_water = (
        average_surface_water_percentage < 0.4
    )

    # print(no_river," , ", no_canal, " , ", low_surface_water, ", ",average_surface_water_percentage)


    sig_04 = (
        (no_river
        and no_canal)
        and low_surface_water
    )

    # -------------------------------------------------
    # Signal 5
    # -------------------------------------------------

    irrigation_cols = get_columns(
        nrega_df,
        "Irrigation on farms_count_"
    )

    irrigation_count = compute_sum(
        nrega_row,
        irrigation_cols
    )

    # ---------------------------------------------
    # Double-cropping percentage
    # ---------------------------------------------

    mws_df = pd.read_excel(xls, "mws")
    mws_row = get_row(mws_df, uid)

    mws_area = pd.to_numeric(
        mws_row["area_in_ha"],
        errors="coerce"
    )

    double_crop_cols = get_columns(
        cropping_df,
        "doubly_cropped_area_in_ha_"
    )

    double_crop_percentages = []

    if pd.notna(mws_area) and mws_area > 0:

        for col in double_crop_cols:

            double_crop_area = pd.to_numeric(
                cropping_df.loc[
                    cropping_df[
                        "UID" if "UID" in cropping_df.columns
                        else "mws_id"
                    ] == uid,
                    col
                ].iloc[0],
                errors="coerce"
            )

            if pd.notna(double_crop_area):

                percentage = (
                    double_crop_area / mws_area
                ) * 100

                double_crop_percentages.append(
                    percentage
                )

    avg_double_crop_percentage = (
        sum(double_crop_percentages)
        / len(double_crop_percentages)
        if double_crop_percentages
        else 0
    )

    double_crop_signal = (
        avg_double_crop_percentage > 10
    )

    sig_05 = irrigation_count < 15 and double_crop_signal

    # print(irrigation_count , avg_double_crop_percentage)

    # -------------------------------------------------
    # Final
    # -------------------------------------------------

    activated = sum([
        int(bool(sig_02)),
        int(bool(sig_03)),
        int(bool(sig_04)),
        int(bool(sig_05))
    ])
    # print(
    #     "DEBUG:",
    #     "sig_01 =", sig_01,
    #     "sig_02 =", sig_02,
    #     "sig_03 =", sig_03,
    #     "sig_04 =", sig_04,
    #     "sig_05 =", sig_05,
    #     "activated =", activated,
    #     "activated >= 2 =", activated >= 2,
    # )

    final_signal = sig_01 and (activated >= 2)
    intensity = int(sig_01)* (int(sig_02)+int(sig_03)+int(sig_04)+int(sig_05))

    return {
        "sig_01": sig_01,
        "sig_02": sig_02,
        "sig_03": sig_03,
        "sig_04": sig_04,
        "sig_05": sig_05,
        "final_signal": final_signal,
        "intensity":intensity
    }


def main():

    if len(sys.argv) != 3:
        print("Usage:")
        print("python signal_irrigation.py <excel_file> <UID>")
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