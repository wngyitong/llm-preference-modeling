import os
import re
import ast
import argparse
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, accuracy_score


LABEL_COLS = ["winner_model_a", "winner_model_b", "winner_tie"]


def remove_bad_unicode(text):
    """
    Remove invalid unicode surrogate characters that may appear in Kaggle text fields.
    """
    if text is None:
        return ""
    text = str(text)
    return text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")


def clean_text(x):
    """
    Convert Kaggle text fields into plain strings.
    It handles:
    - normal strings
    - list-like strings
    - missing values
    - invalid unicode surrogate characters
    """
    if pd.isna(x):
        return ""

    x = remove_bad_unicode(x)

    try:
        parsed = ast.literal_eval(x)
        if isinstance(parsed, list):
            return " ".join(
                [remove_bad_unicode(item) for item in parsed if item is not None]
            )
        return remove_bad_unicode(parsed)
    except Exception:
        return remove_bad_unicode(x)


def normalize_space(text):
    text = remove_bad_unicode(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_input_text(row):
    prompt = normalize_space(clean_text(row["prompt"]))
    response_a = normalize_space(clean_text(row["response_a"]))
    response_b = normalize_space(clean_text(row["response_b"]))

    return (
        "Prompt:\n"
        + prompt
        + "\n\nResponse A:\n"
        + response_a
        + "\n\nResponse B:\n"
        + response_b
        + "\n\nTask: Predict which response is preferred by human annotators."
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train_csv",
        type=str,
        default="data/llm-classification-finetuning/train.csv",
    )
    parser.add_argument(
        "--test_csv",
        type=str,
        default="data/llm-classification-finetuning/test.csv",
    )
    parser.add_argument(
        "--sample_submission",
        type=str,
        default="data/llm-classification-finetuning/sample_submission.csv",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/tfidf_baseline",
    )
    parser.add_argument(
        "--max_features",
        type=int,
        default=100000,
    )
    parser.add_argument(
        "--valid_size",
        type=float,
        default=0.2,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading data...")
    train_df = pd.read_csv(args.train_csv)
    test_df = pd.read_csv(args.test_csv)
    sample_sub = pd.read_csv(args.sample_submission)

    print("Train shape:", train_df.shape)
    print("Test shape:", test_df.shape)

    print("Building input text...")
    train_texts = []
    for i, row in train_df.iterrows():
        train_texts.append(build_input_text(row))
        if (i + 1) % 5000 == 0:
            print(f"Built train texts: {i + 1}/{len(train_df)}")

    test_texts = []
    for i, row in test_df.iterrows():
        test_texts.append(build_input_text(row))
        if (i + 1) % 1000 == 0:
            print(f"Built test texts: {i + 1}/{len(test_df)}")

    print("Finished building text inputs.")

    y = train_df[LABEL_COLS].values.argmax(axis=1)

    print("Label distribution:", np.bincount(y))

    X_train, X_valid, y_train, y_valid = train_test_split(
        train_texts,
        y,
        test_size=args.valid_size,
        random_state=args.seed,
        stratify=y,
    )

    print("Train split:", len(X_train))
    print("Valid split:", len(X_valid))

    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=args.max_features,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    strip_accents="unicode",
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=2.0,
                    max_iter=1000,
                    solver="saga",
                    n_jobs=-1,
                    verbose=1,
                ),
            ),
        ]
    )

    print("Training TF-IDF + Logistic Regression baseline...")
    model.fit(X_train, y_train)

    print("Evaluating...")
    valid_probs = model.predict_proba(X_valid)
    valid_preds = valid_probs.argmax(axis=1)

    val_logloss = log_loss(y_valid, valid_probs)
    val_acc = accuracy_score(y_valid, valid_preds)

    print("=" * 60)
    print("TF-IDF Baseline Results")
    print("Validation Log Loss:", val_logloss)
    print("Validation Accuracy:", val_acc)
    print("=" * 60)

    metrics_path = os.path.join(args.output_dir, "metrics.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("TF-IDF + Logistic Regression Baseline\n")
        f.write(f"Validation Log Loss: {val_logloss}\n")
        f.write(f"Validation Accuracy: {val_acc}\n")
        f.write(f"max_features: {args.max_features}\n")
        f.write(f"valid_size: {args.valid_size}\n")
        f.write(f"seed: {args.seed}\n")

    print("Predicting test set...")
    test_probs = model.predict_proba(test_texts)

    submission = sample_sub.copy()
    submission["winner_model_a"] = test_probs[:, 0]
    submission["winner_model_b"] = test_probs[:, 1]
    submission["winner_tie"] = test_probs[:, 2]

    submission_path = os.path.join(args.output_dir, "tfidf_submission.csv")
    submission.to_csv(submission_path, index=False)

    model_path = os.path.join(args.output_dir, "tfidf_logreg_model.joblib")
    joblib.dump(model, model_path)

    print("Saved metrics:", metrics_path)
    print("Saved submission:", submission_path)
    print("Saved model:", model_path)

    print("Checking probability sums:")
    print(
        submission[
            ["winner_model_a", "winner_model_b", "winner_tie"]
        ].sum(axis=1).describe()
    )


if __name__ == "__main__":
    main()