import json
import argparse
from src.extractor import extract_attributes
from sklearn.metrics import f1_score


def evaluate(test_data_path):
    with open(test_data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    attributes = [
        "silhouette",
        "fabric",
        "neckline",
        "sleeve",
        "length",
        "embellishment",
        "color",
    ]

    total = len(data)
    if total == 0:
        print("Dataset is empty. Nothing to evaluate.")
        return

    correct_counts = {attr: 0 for attr in attributes}

    y_true_all = []
    y_pred_all = []

    for sample in data:
        true_values = sample
        predicted = extract_attributes(sample.get("description", ""))

        for attr in attributes:
            true_val = true_values.get(attr)
            pred_val = predicted.get(attr)

            # Normalize list-like attributes (e.g., color) for stable comparison/metrics.
            if isinstance(true_val, list):
                true_val = tuple(true_val)
            if isinstance(pred_val, list):
                pred_val = tuple(pred_val)

            if true_val == pred_val:
                correct_counts[attr] += 1

            y_true_all.append(str(true_val))
            y_pred_all.append(str(pred_val))

    print("\nAttribute-Level Accuracy:\n")
    for attr in attributes:
        accuracy = correct_counts[attr] / total
        print(f"{attr}: {accuracy:.2f}")

    overall_f1 = f1_score(y_true_all, y_pred_all, average="macro", zero_division=0)
    print(f"\nOverall F1 Score: {overall_f1:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate extracted attributes on a dataset.")
    parser.add_argument("test_data_path", help="Path to JSON dataset file")
    args = parser.parse_args()

    evaluate(args.test_data_path)


if __name__ == "__main__":
    main()
