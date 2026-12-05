import os
import sys
import json
import importlib
import pandas as pd

from sklearn.metrics import confusion_matrix


PHASE_FILES = {
    "1": "ground_truth_phase1.json",
    "2": "ground_truth_phase2.json",
}

# Mapping from stressor keys in JSON to their signal Python module names
STRESSOR_TO_MODULE = {
    "soil_degradation": "signal_soil_degradation",
    "agroforestry": "signal_agroforestry",
    "caste": "signal_caste",
    "drought": "signal_drought",
    "fishery": "signal_fishery",
    "forest_degradation": "signal_forest_degradation",
    "groundwater": "signal_groundwater",
    "health": "signal_health",
    "irrigation": "signal_irrigation",
    "livestock_decline": "signal_livestock",
    "water_scarcity": "signal_livestock_water",
    "low_yield": "signal_low_yield",
    "siltation": "signal_siltation",
}

EXCEL_DIRS = [".", ".."]


def normalize_id(value):
    if pd.isna(value):
        return ""
    s = str(value).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def normalize_key(block_name, uid):
    return (
        str(block_name).strip().lower(),
        normalize_id(uid),
    )


def resolve_excel_path(block_name):
    for base_dir in EXCEL_DIRS:
        candidate = os.path.join(base_dir, f"{block_name}.xlsx")
        if os.path.exists(candidate):
            return candidate
    return None


def resolve_json_path(filename):
    for base_dir in EXCEL_DIRS:
        candidate = os.path.join(base_dir, filename)
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f"Could not find {filename} in current or parent directory.")


def load_phase_ground_truth(json_path, stressor, production_system=None):
    """
    Loads positive and negative examples for a stressor from
    ground_truth_phase1.json or ground_truth_phase2.json.

    Expected JSON structure:
    {
        "<production_system>": {
            "<stressor>": {
                "positive": [{"block_name": "...", "uid": "..."}],
                "negative": [{"block_name": "...", "uid": "..."}]
            }
        }
    }
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    matches = []
    for prod_sys, stressors in data.items():
        if production_system and prod_sys != production_system:
            continue
        if isinstance(stressors, dict) and stressor in stressors:
            matches.append((prod_sys, stressors[stressor]))

    if not matches:
        available = {
            ps: list(st.keys())
            for ps, st in data.items()
            if isinstance(st, dict)
        }
        raise ValueError(
            f"Stressor '{stressor}' not found in {json_path}.\n"
            f"Available stressors by production system: {available}"
        )

    if len(matches) > 1:
        found_systems = [ps for ps, _ in matches]
        raise ValueError(
            f"Stressor '{stressor}' appears in multiple production systems: {found_systems}. "
            f"Pass <production_system> as the 3rd CLI argument to disambiguate."
        )

    matched_prod_sys, stressor_data = matches[0]
    records = []

    for label_name, label_value in [("positive", True), ("negative", False)]:
        for item in stressor_data.get(label_name, []):
            if "block_name" not in item or "uid" not in item:
                raise ValueError(
                    f"Every {label_name} entry must contain 'block_name' and 'uid'."
                )
            records.append({
                "block_name": str(item["block_name"]).strip(),
                "uid": normalize_id(item["uid"]),
                "y_true": label_value,
            })

    if not records:
        raise ValueError(
            f"No positive or negative examples found for '{stressor}' in {json_path}."
        )

    gt_df = pd.DataFrame(records)
    gt_df["_key"] = gt_df.apply(
        lambda r: normalize_key(r["block_name"], r["uid"]), axis=1
    )

    # Check for conflicting labels
    conflicts = gt_df.groupby("_key")["y_true"].nunique()
    conflicts = conflicts[conflicts > 1]
    if not conflicts.empty:
        raise ValueError(
            f"The following MWSs are labeled as both positive and negative:\n{conflicts}"
        )

    gt_df = gt_df.drop_duplicates(subset=["_key"]).drop(columns=["_key"]).reset_index(drop=True)
    return matched_prod_sys, gt_df


def normalize_prediction(value):
    """Safely convert a returned signal to a boolean."""
    if isinstance(value, str):
        value = value.strip().lower()
        if value in ("true", "1", "yes"):
            return True
        if value in ("false", "0", "no"):
            return False
        raise ValueError(f"Unrecognized signal boolean value: {value}")

    if pd.isna(value):
        raise ValueError("Signal contains a missing value.")

    return bool(value)


def evaluate_mws_list(gt_df, stressor):
    """
    Runs the stressor's signal module on every MWS in gt_df.
    """
    module_name = STRESSOR_TO_MODULE.get(stressor, f"signal_{stressor}")
    module = importlib.import_module(module_name)

    results = []

    for _, item in gt_df.iterrows():
        block_name = item["block_name"]
        uid = item["uid"]
        y_true = bool(item["y_true"])

        excel_file = resolve_excel_path(block_name)
        if excel_file is None:
            print(f"WARNING: File not found: {block_name}.xlsx. Skipping UID {uid}.")
            continue

        try:
            result = module.compute_signals(excel_file, uid)
        except (ValueError, TypeError, KeyError) as exc:
            print(f"WARNING: Could not evaluate {block_name}, UID {uid}: {exc}")
            continue

        if "intensity" not in result or "final_signal" not in result:
            raise ValueError(
                f"{module_name}.py must return both 'intensity' and 'final_signal'."
            )

        row = {
            "block_name": block_name,
            "uid": uid,
            "y_true": y_true,
            "intensity": result["intensity"],
            "final_signal": normalize_prediction(result["final_signal"]),
        }

        for key, value in result.items():
            if key.startswith("sig_"):
                row[key] = normalize_prediction(value)

        results.append(row)

        print(
            f"[{'POS' if y_true else 'NEG'}] Block: {block_name}, UID: {uid}, "
            f"Intensity: {result['intensity']}, Final: {row['final_signal']}"
        )

    if not results:
        raise ValueError("No MWSs were evaluated successfully.")

    return pd.DataFrame(results)


def print_confusion_matrix(results, title):
    print()
    print("=" * 60)
    print(title)
    print("=" * 60)

    y_true = results["y_true"].astype(bool)
    y_pred = results["final_signal"].astype(bool)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[False, True],
    ).ravel()

    total = len(results)
    negative_count = int((~y_true).sum())
    positive_count = int(y_true.sum())

    accuracy = (tp + tn) / total if total else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    specificity = tn / (tn + fp) if (tn + fp) else 0

    print(f"Total MWSs evaluated: {total}")
    print(f"Positive examples:    {positive_count}")
    print(f"Negative examples:    {negative_count}")
    print()
    print("                 Predicted")
    print("                 Negative  Positive")
    print(f"Actual Negative  {tn:8d}  {fp:8d}")
    print(f"Actual Positive  {fn:8d}  {tp:8d}")
    print()
    print(f"TP : {tp}")
    print(f"FP : {fp}")
    print(f"FN : {fn}")
    print(f"TN : {tn}")
    print()
    print(f"Accuracy   : {accuracy:.3f}")
    print(f"Precision  : {precision:.3f}")
    print(f"Recall     : {recall:.3f}")
    print(f"Specificity: {specificity:.3f}")


def print_signal_trigger_counts(results):
    """
    Prints how many MWSs from Positive and Negative sets separately
    triggered each individual signal (sig_01, sig_02, ...) and final_signal.
    """
    signal_columns = sorted(
        [col for col in results.columns if col.startswith("sig_")]
    )
    if "final_signal" in results.columns:
        signal_columns.append("final_signal")

    groups = [
        ("POSITIVE MWSs - SIGNAL TRIGGER COUNTS", results[results["y_true"]]),
        ("NEGATIVE MWSs - SIGNAL TRIGGER COUNTS", results[~results["y_true"]]),
    ]

    for title, group in groups:
        print()
        print("=" * 60)
        print(title)
        print("=" * 60)
        print(f"Total MWSs: {len(group)}")

        if group.empty:
            print("No examples in this group.")
            continue

        for col in signal_columns:
            triggered = int(group[col].astype(bool).sum())
            not_triggered = int((~group[col].astype(bool)).sum())
            print(f"{col}: Triggered (True) = {triggered}, Not Triggered (False) = {not_triggered}")


def print_intensity_counts(results):
    """
    Prints intensity value counts overall, and separately for Positive and Negative MWSs.
    """
    print()
    print("=" * 60)
    print("MWS INTENSITY COUNTS")
    print("=" * 60)

    overall_counts = results["intensity"].value_counts().sort_index()
    pos_counts = results[results["y_true"]]["intensity"].value_counts().sort_index()
    neg_counts = results[~results["y_true"]]["intensity"].value_counts().sort_index()

    all_intensities = sorted(results["intensity"].unique())

    print(f"{'Intensity':<12} {'Total MWSs':<14} {'Positive MWSs':<16} {'Negative MWSs':<16}")
    print("-" * 58)
    for val in all_intensities:
        tot = int(overall_counts.get(val, 0))
        pos = int(pos_counts.get(val, 0))
        neg = int(neg_counts.get(val, 0))
        print(f"{str(val):<12} {tot:<14} {pos:<16} {neg:<16}")

    print("-" * 58)
    print(
        f"{'Total':<12} {len(results):<14} "
        f"{int(results['y_true'].sum()):<16} {int((~results['y_true']).sum()):<16}"
    )


def main():
    if len(sys.argv) not in (3, 4):
        print("Usage: python run_sample_confusion_matrix.py <stressor> <phase> [production_system]")
        print("Example: python run_sample_confusion_matrix.py siltation 1")
        print("Example: python run_sample_confusion_matrix.py groundwater 2 agriculture")
        sys.exit(1)

    stressor = sys.argv[1].strip()
    if stressor=="livestock_water":
        stressor = "water_scarcity"
    phase = sys.argv[2].strip()
    production_system = sys.argv[3].strip() if len(sys.argv) == 4 else None

    if phase not in PHASE_FILES:
        raise ValueError(f"Invalid phase '{phase}'. Choose '1' or '2'.")

    gt_path = resolve_json_path(PHASE_FILES[phase])
    matched_prod_sys, gt_df = load_phase_ground_truth(gt_path, stressor, production_system)

    print(f"Loaded Phase {phase} Ground Truth from: {gt_path}")
    print(f"Production System: {matched_prod_sys} | Stressor: {stressor}")
    print(
        f"Total MWSs in JSON: {len(gt_df)} "
        f"(Positive={int(gt_df['y_true'].sum())}, Negative={int((~gt_df['y_true']).sum())})"
    )
    print()

    results = evaluate_mws_list(gt_df, stressor)

    print_confusion_matrix(
        results,
        f"PHASE {phase} CONFUSION MATRIX ({stressor.upper()})"
    )
    print_signal_trigger_counts(results)
    print_intensity_counts(results)

    output_csv = f"confusion_matrix_{stressor}_phase{phase}.csv"
    results.to_csv(output_csv, index=False)
    print()
    print(f"Detailed results saved to: {output_csv}")


if __name__ == "__main__":
    main()