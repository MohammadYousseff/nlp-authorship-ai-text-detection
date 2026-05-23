"""Train and evaluate a tiny toy baseline for pipeline sanity checking."""

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from features import build_feature_table


def build_toy_dataset() -> tuple[list[str], list[str]]:
    """Create a tiny hardcoded dataset for checking that the pipeline works."""
    human_texts = [
        "I wrote this note after lunch because the meeting ran longer than expected.",
        "Honestly, I am not sure the paragraph sounds finished yet.",
        "My train was late again, so I drafted the email on my phone.",
        "This example is short, a bit uneven, and probably too casual.",
        "I checked the numbers twice, but something still feels off.",
    ]

    ai_texts = [
        "This response provides a clear and structured overview of the topic.",
        "In conclusion, the proposed approach offers several important benefits.",
        "The following analysis highlights key factors and practical considerations.",
        "Overall, this method can improve efficiency, consistency, and scalability.",
        "It is important to evaluate the results carefully before making decisions.",

    ]

    texts = human_texts + ai_texts
    print(texts)
    labels = ["human"] * len(human_texts) + ["ai"] * len(ai_texts)
    print(labels)
    return texts, labels


def main() -> None:
    """Run the toy baseline pipeline from features to evaluation metrics."""
    texts, labels = build_toy_dataset()
    features = build_feature_table(texts)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.3,
        random_state=42,
        stratify=labels,
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)

    print("Toy AI Text Detection Baseline")
    print("==============================")
    print("This toy dataset is only a pipeline sanity check.")
    print("The metrics below are not meaningful evidence of real detector performance.\n")

    print("Feature table preview:")
    print(features, "\n")

    print("Evaluation metrics:")
    print(f"Accuracy:  {accuracy_score(y_test, predictions):.3f}")
    print(
        f"Precision: {precision_score(y_test, predictions, pos_label='ai'):.3f}")
    print(
        f"Recall:    {recall_score(y_test, predictions, pos_label='ai'):.3f}")
    print(f"F1:        {f1_score(y_test, predictions, pos_label='ai'):.3f}")

    print("\nConfusion matrix")
    print("Labels: ['ai', 'human']")
    print(confusion_matrix(y_test, predictions, labels=["ai", "human"]))


if __name__ == "__main__":
    main()
