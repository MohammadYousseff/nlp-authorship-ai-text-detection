"""Train an HC3 baseline with character TF-IDF features and logistic regression."""

import json
from pathlib import Path

import pandas as pd
from numpy.typing import NDArray
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DATA_PATH = Path("data/processed/hc3_binary.csv")
RESULTS_PATH = Path("results/tfidf_char_logistic_regression_metrics.json")
REQUIRED_COLUMNS = {"text", "label", "source"}
LABEL_MAPPING = {"human": 0, "ai": 1}

MODEL_NAME = "logistic_regression"
FEATURE_SET = "tfidf_char"
VECTORIZER_NAME = "TfidfVectorizer_char_wb"
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_hc3_data(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load and clean the prepared HC3 CSV file."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Could not find {data_path}. Run 'python src/prepare_data.py' first."
        )

    data = pd.read_csv(data_path)

    missing_columns = REQUIRED_COLUMNS - set(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    # Keep only rows with usable text and known labels.
    data = data.dropna(subset=["text", "label"]).copy()
    data["text"] = data["text"].astype(str).str.strip()
    data["label"] = data["label"].astype(str).str.strip().str.lower()
    data = data[data["text"] != ""]
    data = data[data["label"].isin(LABEL_MAPPING)]

    if data.empty:
        raise ValueError("No usable rows found after cleaning the dataset.")

    return data.reset_index(drop=True)


def evaluate_model(
    y_test: pd.Series,
    predictions: NDArray,
    probabilities: NDArray,
    rows_after_cleaning: int,
    train_row_count: int,
    test_row_count: int,
) -> dict:
    """Calculate standard binary classification metrics."""
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])

    return {
        "model_name": MODEL_NAME,
        "feature_set": FEATURE_SET,
        "vectorizer": VECTORIZER_NAME,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "rows_after_cleaning": rows_after_cleaning,
        "train_row_count": train_row_count,
        "test_row_count": test_row_count,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": ["human", "ai"],
        "label_mapping": LABEL_MAPPING,
    }


def save_metrics(metrics: dict, results_path: Path = RESULTS_PATH) -> None:
    """Save evaluation metrics as a JSON file."""
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)


def print_metrics(metrics: dict, data: pd.DataFrame) -> None:
    """Print a readable training summary and metric report."""
    print("Character TF-IDF Logistic Regression Baseline")
    print("=============================================")
    print(f"Dataset rows after cleaning: {len(data)}")
    print(f"Train rows: {metrics['train_row_count']}")
    print(f"Test rows: {metrics['test_row_count']}")
    print("Label counts:")
    print(data["label"].value_counts().to_string())
    print(f"Model: {metrics['model_name']}")
    print(f"Feature set: {metrics['feature_set']}")
    print(f"Vectorizer: {metrics['vectorizer']}\n")

    print("Evaluation metrics:")
    print(f"Accuracy:  {metrics['accuracy']:.3f}")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall:    {metrics['recall']:.3f}")
    print(f"F1:        {metrics['f1']:.3f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.3f}")

    print("\nConfusion matrix")
    print("Rows = true labels, columns = predicted labels")
    print("Labels: ['human', 'ai']")
    print(metrics["confusion_matrix"])
    print(f"\nSaved metrics to: {RESULTS_PATH}")


def main() -> None:
    """Run the HC3 character TF-IDF logistic regression baseline."""
    # Step 1: Load and clean the prepared HC3 dataset.
    data = load_hc3_data()
    texts = data["text"]
    labels = data["label"].map(LABEL_MAPPING)

    # Step 2: Split the data into train and test sets.
    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    # Step 3: Convert text to character TF-IDF features and train logistic regression.
    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    lowercase=True,
                    max_features=50000,
                    min_df=2,
                ),
            ),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )
    model.fit(x_train, y_train)

    # Step 4: Evaluate predictions on the held-out test set.
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]
    metrics = evaluate_model(
        y_test,
        predictions,
        probabilities,
        rows_after_cleaning=len(data),
        train_row_count=len(x_train),
        test_row_count=len(x_test),
    )

    # Step 5: Print metrics and save them for later comparison.
    print_metrics(metrics, data)
    save_metrics(metrics)


if __name__ == "__main__":
    main()
