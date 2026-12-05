import copy
import importlib
import json
import math
import os
import pandas as pd


# Stressors whose signal modules are not built yet
SIGNAL_NOT_READY = [
    "collectivization",
    "forest_fire",
    "encroachment",
    "wildlife",
]

# Explicit mapping from JSON stressor keys to their signal Python module names
STRESSOR_TO_MODULE = {
    "soil_degradation": "signal_soil_degradation",
    "agroforestry": "signal_agroforestry",
    "caste": "signal_caste",
    "drought": "signal_drought",
    "fishery": "signal_fishery",
    "forest_degradation": "signal_forest_degradation",
    "groundwater": "signal_groundwater",
    "groundwater_stress": "signal_groundwater",
    "health": "signal_health",
    "irrigation": "signal_irrigation",
    "overgrazing": "signal_livestock",
    "livestock_decline": "signal_livestock",
    "water_scarcity": "signal_livestock_water",
    "livestock_water": "signal_livestock_water",
    "low_yield": "signal_low_yield",
    "siltation": "signal_siltation",
}

EXCEL_DIR = ".."  # Parent directory (sem7)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def normalize_id(value):
    if pd.isna(value):
        return ""
    s = str(value).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s

def resolve_excel_path(block_name):
    """
    Looks for <block_name>.xlsx in the parent directory (sem7) first,
    then in the current directory.
    """
    parent_path = os.path.join(EXCEL_DIR, f"{block_name}.xlsx")
    if os.path.exists(parent_path):
        return parent_path
    local_path = f"{block_name}.xlsx"
    if os.path.exists(local_path):
        return local_path
    return None


def load_aez_samples(csv_path):
    """
    Loads aez_mws_sample.csv and returns deduplicated MWS records
    with block_name, uid, and resolved excel_file path.
    """
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip().lower() for c in df.columns]

    samples = []
    seen = set()

    for _, row in df.iterrows():
        uid = normalize_id(row.get("uid"))

        # Extract block_name from block_name column or source_file prefix
        block_name = ""
        if "block_name" in df.columns and pd.notna(row["block_name"]):
            block_name = str(row["block_name"]).strip()
        elif "source_file" in df.columns and pd.notna(row["source_file"]):
            src = str(row["source_file"]).strip()
            block_name = os.path.basename(src).split("_", 1)[0]

        key = (block_name.lower(), uid)
        if not block_name or not uid or key in seen:
            continue

        seen.add(key)

        excel_file = resolve_excel_path(block_name)
        if excel_file is None:
            print(f"WARNING: File not found for block '{block_name}'. Skipping UID {uid}.")
            continue

        samples.append({
            "block_name": block_name,
            "uid": uid,
            "excel_file": excel_file,
        })

    return samples


def evaluate_aez_samples(module_name, aez_samples):
    """
    Runs compute_signals on every AEZ MWS sample, skipping UIDs that lack
    required rows/sheets, and returns (sample_dict, intensity) sorted ascending.
    """
    module = importlib.import_module(module_name)
    scored = []

    for sample in aez_samples:
        try:
            result = module.compute_signals(sample["excel_file"], sample["uid"])
        except (ValueError, TypeError, KeyError) as exc:
            print(
                f"WARNING: Could not evaluate {sample['block_name']}, "
                f"UID {sample['uid']} in {module_name}: {exc}"
            )
            continue

        if "intensity" not in result or pd.isna(result["intensity"]):
            print(
                f"WARNING: Missing intensity for {sample['block_name']}, "
                f"UID {sample['uid']} in {module_name}. Skipping."
            )
            continue

        scored.append((sample, result["intensity"]))

    scored.sort(key=lambda x: x[1])
    return scored


def split_bottom_20_percent_with_ties(scored_samples):
    """
    Takes (sample, intensity) sorted ascending by intensity.
    Bottom 20% (plus all ties at the 20% cutoff intensity) -> negative.
    Remaining -> positive.
    """
    if not scored_samples:
        return [], []

    n = len(scored_samples)
    cutoff_idx = max(1, int(n * 0.20)) - 1
    cutoff_intensity = scored_samples[cutoff_idx][1]

    negatives = []
    positives = []

    for sample, intensity in scored_samples:
        entry = {
            "block_name": sample["block_name"],
            "uid": sample["uid"],
        }
        if intensity <= cutoff_intensity:
            negatives.append(entry)
        else:
            positives.append(entry)

    return positives, negatives


def merge_without_duplicates(existing_list, new_list, exclude_keys=None):
    """
    Appends items from new_list into existing_list while avoiding duplicates
    (keyed by (block_name.lower(), uid)) and excluding any keys in exclude_keys.
    """
    if exclude_keys is None:
        exclude_keys = set()

    merged = [dict(item) for item in existing_list]
    seen = {
        (str(item["block_name"]).strip().lower(), normalize_id(item["uid"]))
        for item in merged
    }

    for item in new_list:
        key = (str(item["block_name"]).strip().lower(), normalize_id(item["uid"]))
        if key in seen or key in exclude_keys:
            continue
        seen.add(key)
        merged.append(dict(item))

    return merged


def main():
    phase1_path = "ground_truth_phase1.json"
    aez_csv_path = os.path.join(EXCEL_DIR, "aez_mws_sample.csv")
    if not os.path.exists(aez_csv_path):
        aez_csv_path = "aez_mws_sample.csv"

    output_path = "ground_truth_phase2.json"

    ground_truth = copy.deepcopy(load_json(phase1_path))
    aez_samples = load_aez_samples(aez_csv_path)
    print(f"Loaded {len(aez_samples)} valid AEZ MWS samples.\n")

    for production_system, stressors in ground_truth.items():
        for stressor, data in stressors.items():
            # 1. Skip stressors marked as not ready
            if stressor in SIGNAL_NOT_READY:
                print(f"[SKIP - NOT READY] {production_system} -> {stressor}")
                continue

            # 2. Check if either positive or negative has fewer than 4 examples
            pos_list = data.get("positive", [])
            neg_list = data.get("negative", [])

            if len(pos_list) >= 4 and len(neg_list) >= 4:
                print(
                    f"[SKIP - ENOUGH DATA] {production_system} -> {stressor} "
                    f"(pos={len(pos_list)}, neg={len(neg_list)})"
                )
                continue

            # 3. Resolve Python module from mapping
            module_name = STRESSOR_TO_MODULE.get(stressor)
            if not module_name:
                print(f"[WARN - NO MAPPING] {production_system} -> {stressor}")
                continue

            print(
                f"[PROCESSING] {production_system} -> {stressor} "
                f"(initial pos={len(pos_list)}, neg={len(neg_list)}) using {module_name}"
            )

            # 4. Run signal module on AEZ MWS samples and split at bottom 20% + ties
            scored = evaluate_aez_samples(module_name, aez_samples)
            aez_positives, aez_negatives = split_bottom_20_percent_with_ties(scored)

            # 5. Append AEZ positives and negatives without duplicates or cross-label conflicts
            updated_positives = merge_without_duplicates(pos_list, aez_positives)
            positive_keys = {
                (str(item["block_name"]).strip().lower(), normalize_id(item["uid"]))
                for item in updated_positives
            }
            updated_negatives = merge_without_duplicates(
                neg_list, aez_negatives, exclude_keys=positive_keys
            )

            ground_truth[production_system][stressor]["positive"] = updated_positives
            ground_truth[production_system][stressor]["negative"] = updated_negatives

            print(
                f"  -> Updated {stressor}: pos={len(updated_positives)}, "
                f"neg={len(updated_negatives)}"
            )

    save_json(ground_truth, output_path)
    print(f"\nSaved augmented ground truth to {output_path}")


if __name__ == "__main__":
    main()