from pathlib import Path
import re
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


def normalize_text(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def load_spam_csv(path: Path) -> pd.DataFrame:
    """
    Supports typical Kaggle spam.csv:
      - v1: label (ham/spam)
      - v2: text
    Also supports:
      - columns named (label, text)
      - or first two columns
    """
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path, encoding="latin-1")

    if "v1" in df.columns and "v2" in df.columns:
        df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "text"})
    elif "label" in df.columns and "text" in df.columns:
        df = df[["label", "text"]]
    else:
        df = df.iloc[:, :2]
        df.columns = ["label", "text"]

    df = df.dropna()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].astype(str).apply(normalize_text)

    df = df[df["label"].isin(["spam", "ham"])].reset_index(drop=True)

    if len(df) == 0:
        raise ValueError("After cleaning, dataset is empty. Check column names / labels.")

    return df


def evaluate_model(name: str, pipeline: Pipeline, X_train, X_test, y_train, y_test):
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    acc = accuracy_score(y_test, preds)
    print(f"\n{name}")
    print(f"Accuracy: {acc:.4f}")
    print("Confusion Matrix (labels: ham, spam):")
    print(confusion_matrix(y_test, preds, labels=["ham", "spam"]))
    print("\nClassification Report:")
    print(classification_report(y_test, preds, digits=4))

    return acc, preds


def main():
    data_path = Path("data/spam.csv")  
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    df = load_spam_csv(data_path)

    print("Dataset size:", len(df))
    print("Label distribution:")
    print(df["label"].value_counts())
    print()

    X = df["text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    nb_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 1),   
            min_df=2,
            max_df=0.95
        )),
        ("clf", MultinomialNB(alpha=1.0))
    ])

    lr_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),  
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )),
        ("clf", LogisticRegression(
            max_iter=2000,
            C=2.0,
            class_weight="balanced"
        ))
    ])

    acc_nb, preds_nb = evaluate_model(
        "TF-IDF + MultinomialNB (baseline)",
        nb_pipeline, X_train, X_test, y_train, y_test
    )
    acc_lr, preds_lr = evaluate_model(
        "TF-IDF + LogisticRegression (improved)",
        lr_pipeline, X_train, X_test, y_train, y_test
    )

    results = pd.DataFrame({
        "text": X_test.values,
        "true_label": y_test.values,
        "pred_nb": preds_nb,
        "pred_lr": preds_lr
    })

    correct_lr = results[results["true_label"] == results["pred_lr"]].head(10)
    wrong_lr = results[results["true_label"] != results["pred_lr"]].head(10)

    correct_lr.to_csv(out_dir / "correct_examples_lr.csv", index=False, encoding="utf-8")
    wrong_lr.to_csv(out_dir / "wrong_examples_lr.csv", index=False, encoding="utf-8")

    summary_path = out_dir / "task_results.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Spam Classification Experiment Results\n")
        f.write(f"Dataset path: {data_path}\n")
        f.write(f"Dataset size: {len(df)}\n\n")
        f.write("Label distribution:\n")
        f.write(df["label"].value_counts().to_string())
        f.write("\n\n")
        f.write(f"Baseline (NB) accuracy: {acc_nb:.4f}\n")
        f.write(f"Improved (LR) accuracy: {acc_lr:.4f}\n\n")
        f.write("Optimization changes (Baseline -> Improved):\n")
        f.write("TF-IDF unigrams -> TF-IDF (1,2) n-grams\n")
        f.write("sublinear_tf=True\n")
        f.write("LogisticRegression with class_weight='balanced'\n")
        f.write("C=2.0 (regularization strength)\n")

    print("\nSaved files in outputs/:")
    print("task_results.txt")
    print("correct_examples_lr.csv")
    print("wrong_examples_lr.csv")


if __name__ == "__main__":
    main()
