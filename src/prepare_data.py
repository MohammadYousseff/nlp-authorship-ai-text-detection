"""Prepare the HC3 dataset for binary human-vs-AI text detection.

This script downloads the HC3 dataset from Hugging Face, extracts human answers
and ChatGPT answers, and saves a simple CSV file with three columns:

- text: the answer text
- label: either "human" or "ai"
- source: the HC3 source/category when available

The output is intended as the first real dataset milestone for this project.
"""

import argparse
from pathlib import Path
from typing import Any, cast

import pandas as pd
from datasets import load_dataset

DATASET_NAME = "Hello-SimpleAI/HC3"
DATASET_CONFIG = "all"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_NAME}/resolve/main/{DATASET_CONFIG}.jsonl"
OUTPUT_PATH = Path("data/processed/hc3_binary.csv")


def add_answer_rows(
    rows: list[dict[str, str]],
    answers: list[str],
    label: str,
    source: str,
    max_examples_per_class: int | None,
    class_counts: dict[str, int],
) -> None:
    """Add cleaned answer texts to the flat row list."""
    for answer in answers:
        if max_examples_per_class is not None and class_counts[label] >= max_examples_per_class:
            return

        if answer is None:
            continue

        cleaned_answer = answer.strip()
        if not cleaned_answer:
            continue

        rows.append(
            {
                "text": cleaned_answer,
                "label": label,
                "source": source,
            }
        )
        class_counts[label] += 1


def build_hc3_dataframe(max_examples_per_class: int | None = 500) -> pd.DataFrame:
    """Load HC3 and convert nested answers into a flat pandas DataFrame."""
    print(f"Loading {DATASET_NAME} with config '{DATASET_CONFIG}'...")

    # HC3 is hosted on Hugging Face as JSONL files. Loading the JSONL file keeps
    # the script compatible with current versions of the datasets library.
    dataset = load_dataset("json", data_files=DATASET_URL, split="train")

    rows: list[dict[str, str]] = []
    class_counts = {"human": 0, "ai": 0}

    for raw_example in dataset:
        example = cast(dict[str, Any], raw_example)

        source = str(example.get("source", DATASET_CONFIG))
        human_answers = cast(list[str], example["human_answers"])
        chatgpt_answers = cast(list[str], example["chatgpt_answers"])

        add_answer_rows(
            rows=rows,
            answers=human_answers,
            label="human",
            source=source,
            max_examples_per_class=max_examples_per_class,
            class_counts=class_counts,
        )

        add_answer_rows(
            rows=rows,
            answers=chatgpt_answers,
            label="ai",
            source=source,
            max_examples_per_class=max_examples_per_class,
            class_counts=class_counts,
        )

        if (
            max_examples_per_class is not None
            and class_counts["human"] >= max_examples_per_class
            and class_counts["ai"] >= max_examples_per_class
        ):
            break

    dataframe = pd.DataFrame(rows, columns=["text", "label", "source"])
    return dataframe.dropna(subset=["text"]).reset_index(drop=True)


def save_dataframe(dataframe: pd.DataFrame, output_path: Path = OUTPUT_PATH) -> None:
    """Save the prepared DataFrame as a CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(output_path, index=False)


def parse_args() -> argparse.Namespace:
    """Read simple command-line options for data preparation."""
    parser = argparse.ArgumentParser(description="Prepare HC3 as a binary CSV dataset.")
    parser.add_argument(
        "--max-examples-per-class",
        type=int,
        default=500,
        help="Maximum number of human and AI examples to keep. Use 0 for the full dataset.",
    )
    return parser.parse_args()


def main() -> None:
    """Prepare HC3 with a small default limit so testing stays fast."""
    args = parse_args()
    max_examples_per_class = args.max_examples_per_class

    if max_examples_per_class == 0:
        max_examples_per_class = None

    dataframe = build_hc3_dataframe(max_examples_per_class=max_examples_per_class)
    save_dataframe(dataframe)

    print("HC3 data preparation complete.")
    print(f"Rows saved: {len(dataframe)}")
    print("Label counts:")
    print(dataframe["label"].value_counts())
    print(f"Output file: {OUTPUT_PATH}")
    print("\nNote: this prepares data only. It does not train or evaluate a model.")


if __name__ == "__main__":
    main()