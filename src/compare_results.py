"""Compare saved model metric JSON files."""

import json
from pathlib import Path

import pandas as pd


RESULTS_DIR = Path("results")
METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
DISPLAY_COLUMNS = [
    "model_name",
    "feature_set",
    "vectorizer",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "train_row_count",
    "test_row_count",
    "file_name",
]


def load_metric_file(file_path: Path) -> dict:
    """Load one metrics JSON file and keep the fields needed for comparison."""
    with file_path.open("r", encoding="utf-8") as file:
        metrics = json.load(file)

    return {
        "model_name": metrics.get("model_name"),
        "feature_set": metrics.get("feature_set"),
        "vectorizer": metrics.get("vectorizer"),
        "accuracy": metrics.get("accuracy"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
        "f1": metrics.get("f1"),
        "roc_auc": metrics.get("roc_auc"),
        "train_row_count": metrics.get("train_row_count"),
        "test_row_count": metrics.get("test_row_count"),
        "file_name": file_path.name,
    }


def load_all_results(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Load all JSON metric files from the results folder."""
    if not results_dir.exists():
        raise FileNotFoundError(f"Could not find results folder: {results_dir}")

    rows = []
    for file_path in sorted(results_dir.glob("*.json")):
        rows.append(load_metric_file(file_path))

    if not rows:
        raise ValueError(f"No JSON metric files found in {results_dir}")

    return pd.DataFrame(rows)


def print_comparison_table(results: pd.DataFrame) -> None:
    """Print a clean model comparison table."""
    results = results.sort_values(by="f1", ascending=False).reset_index(drop=True)
    rounded_results = results.copy()
    rounded_results[METRIC_COLUMNS] = rounded_results[METRIC_COLUMNS].round(3)
    rounded_results = rounded_results.fillna("")

    for column in ["train_row_count", "test_row_count"]:
        rounded_results[column] = rounded_results[column].apply(
            lambda value: int(value) if value != "" else ""
        )

    print("Model Results Comparison")
    print("========================")
    print(rounded_results[DISPLAY_COLUMNS].to_string(index=False))


def main() -> None:
    """Load saved metrics and print a comparison table."""
    results = load_all_results()
    print_comparison_table(results)


if __name__ == "__main__":
    main()
