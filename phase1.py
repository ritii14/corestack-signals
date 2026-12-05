import json


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def get_unique_key(item):
    """
    Defines uniqueness for an MWS entry using (block_name, uid).
    """
    return (item["block_name"], item["uid"])


def build_stressor_ground_truth(mapping, production_system, stressor):
    """
    Extracts deduplicated positive and negative MWS entries (preserving all fields
    like state, district, block_name, uid) for a given stressor within a production system.
    """
    seen = set()
    positive_list = []
    negative_list = []

    # ---------------- Positive examples ---------------- #
    positives = mapping[production_system][stressor]
    positive_set = {get_unique_key(item) for item in positives}

    for item in positives:
        key = get_unique_key(item)
        if key in seen:
            continue

        seen.add(key)
        positive_list.append(dict(item))

    # ---------------- Negative examples ---------------- #
    for other_stressor, items in mapping[production_system].items():
        if other_stressor == stressor:
            continue

        for item in items:
            key = get_unique_key(item)

            # Exclude if it belongs to the target stressor's positive set
            if key in positive_set:
                continue

            # Exclude if already added as a negative
            if key in seen:
                continue

            seen.add(key)
            negative_list.append(dict(item))

    return {
        "positive": positive_list,
        "negative": negative_list,
    }


def main():
    input_path = "raw_input.json"
    output_path = "ground_truth_phase1.json"

    raw_data = load_json(input_path)
    ground_truth_phase1 = {}

    for production_system, stressors in raw_data.items():
        ground_truth_phase1[production_system] = {}

        for stressor in stressors:
            ground_truth_phase1[production_system][stressor] = (
                build_stressor_ground_truth(raw_data, production_system, stressor)
            )

    save_json(ground_truth_phase1, output_path)
    print(f"Successfully generated {output_path}")


if __name__ == "__main__":
    main()