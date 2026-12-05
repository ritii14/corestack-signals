import ast
import numpy as np
import pandas as pd


def read_sheet(excel_file, sheet):
    try:
        return pd.read_excel(excel_file, sheet_name=sheet)
    except (ValueError, KeyError) as exc:
        raise ValueError(f"Required sheet '{sheet}' not found") from exc


def find_column(df, names):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    return next((lookup[n.lower()] for n in names if n.lower() in lookup), None)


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


def largest_intersection_village(excel_file, uid):
    df = read_sheet(excel_file, "mws_intersect_villages")
    uid_col = find_column(df, ["MWS UID", "mws_uid", "uid", "mws_id"])
    details_col = find_column(df, ["Village Details"])
    if uid_col is None or details_col is None:
        print("Warning: MWS UID or Village Details column missing.")
        return None

    rows = df[df[uid_col].apply(normalize_id) == normalize_id(uid)]
    if rows.empty:
        return None

    value = rows.iloc[0][details_col]
    if isinstance(value, dict):
        details = value
    elif pd.isna(value):
        details = {}
    else:
        try:
            details = ast.literal_eval(str(value))
        except (ValueError, SyntaxError):
            print(f"Warning: cannot parse Village Details for {uid}.")
            return None

    intersections = []
    if isinstance(details, dict):
        for village_id, info in details.items():
            if isinstance(info, dict):
                area = pd.to_numeric(info.get("area_intersect"), errors="coerce")
                if pd.notna(area):
                    intersections.append((normalize_id(village_id), float(area)))
    return max(intersections, key=lambda x: x[1])[0] if intersections else None


def village_row(excel_file, sheet, village_id):
    if village_id is None:
        return None, None
    df = read_sheet(excel_file, sheet)
    id_col = find_column(df, ["village_id", "Village ID"])
    if id_col is None:
        print(f"Warning: village_id column missing in {sheet}.")
        return df, None
    rows = df[df[id_col].apply(normalize_id) == normalize_id(village_id)]
    return df, None if rows.empty else rows.iloc[0]


def social_indicators(excel_file, village_id):
    df, row = village_row(excel_file, "social_economic_indicator", village_id)
    if row is None:
        return np.nan, np.nan, np.nan, np.nan
    sc_col = find_column(df, ["SC_percent"])
    st_col = find_column(df, ["ST_percent"])
    literacy_col = find_column(df, ["literacy_rate_percent"])
    sc = pd.to_numeric(row[sc_col], errors="coerce") if sc_col else np.nan
    st = pd.to_numeric(row[st_col], errors="coerce") if st_col else np.nan
    literacy = (
        pd.to_numeric(row[literacy_col], errors="coerce")
        if literacy_col else np.nan
    )
    combined = sc + st if pd.notna(sc) and pd.notna(st) else np.nan
    return combined, literacy, sc, st


def nrega_works_count(excel_file, uid):
    df = read_sheet(excel_file, "nrega_annual")
    id_col = find_column(df, ["mws_id"])
    if id_col is None:
        print("Warning: mws_id column missing in nrega_annual.")
        return np.nan

    rows = df[df[id_col].apply(normalize_id) == normalize_id(uid)]
    if rows.empty:
        return np.nan

    # Sum every column except mws_id.
    value_cols = [col for col in df.columns if col != id_col]
    values = pd.to_numeric(rows.iloc[0][value_cols], errors="coerce")
    return float(values.sum()) if values.notna().any() else np.nan


def bank_distance(excel_file, village_id):
    df, row = village_row(excel_file, "facilities_proximity", village_id)
    if row is None:
        return np.nan
    col = find_column(df, ["bank_branch_distance_in_km"])
    if col is None:
        print("Warning: bank_branch_distance_in_km column missing.")
        return np.nan
    value = pd.to_numeric(row[col], errors="coerce")
    return float(value) if pd.notna(value) else np.nan


def shg_penetration(excel_file, village_id):
    df, row = village_row(excel_file, "antyodaya", village_id)
    if row is None:
        return np.nan
    mobilized_col = find_column(df, ["total_hhd_mobilized_into_shg"])
    households_col = find_column(df, ["total_hhd"])
    if mobilized_col is None or households_col is None:
        print("Warning: SHG mobilization or total_hhd column missing.")
        return np.nan
    mobilized = pd.to_numeric(row[mobilized_col], errors="coerce")
    households = pd.to_numeric(row[households_col], errors="coerce")
    if pd.isna(mobilized) or pd.isna(households) or households <= 0:
        return np.nan
    return float(mobilized / households * 100)


def compute_signals(excel_file, uid):
    village_id = largest_intersection_village(excel_file, uid)

    combined_sc_st, literacy, sc, st = social_indicators(excel_file, village_id)
    sig_01 = bool(pd.notna(combined_sc_st) and combined_sc_st > 60)
    print(" sc st  - " ,combined_sc_st)

    works = nrega_works_count(excel_file, uid)
    sig_02 = bool(pd.notna(works) and works < 50)
    print(" nrega - " ,works)

    distance = bank_distance(excel_file, village_id)
    sig_03 = bool(pd.notna(distance) and distance > 5)
    print("bank - " , distance)

    sig_04 = bool(pd.notna(literacy) and literacy < 55)
    print("lit - " , literacy)

    shg = shg_penetration(excel_file, village_id)
    sig_05 = bool(pd.notna(shg) and shg > 40)
    print(" shg - " ,shg)

    intensity = sum(map(int, [sig_01, sig_02, sig_03, sig_04, sig_05]))
    return {
        "sig_01": sig_01,
        "sig_02": sig_02,
        "sig_03": sig_03,
        "sig_04": sig_04,
        "sig_05": sig_05,
        "final_signal": bool(intensity >= 2),
        "intensity": int(intensity),
        "diagnostics": {
            "selected_village_id": village_id,
            "sc_percent": sc,
            "st_percent": st,
            "combined_sc_st_percent": combined_sc_st,
            "nrega_works_count": works,
            "bank_branch_distance_km": distance,
            "literacy_rate_percent": literacy,
            "shg_penetration_percent": shg,
        },
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate caste signals for an MWS.")
    parser.add_argument("excel_file", help="Path to the block Excel workbook")
    parser.add_argument("uid", help="MWS UID")
    args = parser.parse_args()
    print(compute_signals(args.excel_file, args.uid))