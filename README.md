# NLP Authorship and AI Text Detection

## Project Goal

This repository contains a small research-style Python NLP/ML prototype for AI-generated text detection and authorship analysis.

The project starts with simple, defensible methods: classical stylometric features, baseline machine learning classifiers, and proper evaluation metrics. Later extensions may include embedding-based features and an interactive Streamlit demo.

## Relevance

AI-generated text detection and authorship analysis are relevant for digital forensics, information security, academic integrity, misinformation analysis, and trustworthy AI research. A careful prototype should make the assumptions, data dependencies, evaluation setup, and limitations visible instead of treating detection as a solved problem.

## Planned Methods

- Stylometric and classical text features
- TF-IDF and character n-grams
- Sentence-transformer embeddings in a later phase
- Logistic regression, SVM, and random forest classifiers
- Evaluation with precision, recall, F1, ROC-AUC, and confusion matrix
- Streamlit demo in a later phase

## Limitations

- This is not a production AI detector.
- AI-generated text detection is dataset-dependent.
- Models can learn shortcut features or spurious correlations.
- Paraphrasing and prompt changes can reduce reliability.

## Development Note

AI coding assistants may be used for scaffolding and debugging, but all methods, results, limitations, and final choices are reviewed and documented by me.
