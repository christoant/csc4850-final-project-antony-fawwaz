#!/usr/bin/env python3
"""
Spam/Ham model selection & prediction

- Loads train1 (v1=label, v2=text), train2 (label,text), and test (message)
- Cleans & TF-IDF vectorizes text (1–2 grams)
- Compares several models via 5-fold CV with tiny grids:
    * Logistic Regression
    * Linear SVM (Calibrated for probabilities)
    * Complement Naive Bayes
    * Decision Tree
    * Random Forest
    * MLPClassifier (small neural net)
- Prints a metrics table (Accuracy, Precision, Recall, F1, ROC-AUC)
- Picks the best (by F1, then ROC-AUC), retrains on all data, predicts test,
  and writes CSV with columns: id, prediction, spam_score (if available)

Run:
  python3 spam_compare.py \
    --train1 spam_train1.csv \
    --train2 spam_train2.csv \
    --test   spam_test.csv \
    --out    spam_test_predictions.csv
"""

import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import ComplementNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


# -----------------------
# Data helpers
# -----------------------
def clean_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = re.sub(r"http\S+|www\.\S+", " URL ", s)
    s = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", " EMAIL ", s)
    s = re.sub(r"\d+", " NUM ", s)
    s = re.sub(r"[^a-zA-Z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_label(x) -> int:
    if isinstance(x, str):
        return 1 if x.strip().lower() == "spam" else 0
    try:
        return 1 if int(x) == 1 else 0
    except Exception:
        return 0


def load_and_unify(train1_path: Path, train2_path: Path) -> pd.DataFrame:
    # latin-1 is robust to classic SMS spam datasets
    t1 = pd.read_csv(train1_path, encoding="latin-1")
    t2 = pd.read_csv(train2_path, encoding="latin-1")

    if not {"v1", "v2"}.issubset(t1.columns):
        raise ValueError(f"Expected v1,v2 in {train1_path}. Got {list(t1.columns)}")
    if not {"label", "text"}.issubset(t2.columns):
        raise ValueError(
            f"Expected label,text in {train2_path}. Got {list(t2.columns)}"
        )

    t1 = t1.rename(columns={"v1": "label", "v2": "text"})[["label", "text"]].copy()
    t2 = t2[["label", "text"]].copy()

    t1["label"] = t1["label"].apply(normalize_label)
    t2["label"] = t2["label"].apply(normalize_label)

    t1["text"] = t1["text"].apply(clean_text)
    t2["text"] = t2["text"].apply(clean_text)

    df = (
        pd.concat([t1, t2], ignore_index=True)
        .dropna(subset=["text"])
        .reset_index(drop=True)
    )
    return df


def load_test(test_path: Path) -> pd.Series:
    test_df = pd.read_csv(test_path, encoding="latin-1")
    if "message" in test_df.columns:
        texts = test_df["message"].astype(str)
    else:
        texts = test_df.iloc[:, 0].astype(str)
    return texts.map(clean_text)


# Model grids


def build_candidates() -> list[tuple[str, Pipeline, dict]]:
    """
    Returns a list of (name, pipeline, param_grid) tuples.
    Grids are intentionally small to keep runtime reasonable.
    """
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_df=0.95, stop_words="english"
    )

    candidates = []

    # Logistic Regression
    lr = Pipeline(
        [
            ("tfidf", tfidf),
            (
                "clf",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=42,
                ),
            ),
        ]
    )
    lr_grid = {"clf__C": [0.5, 1.0, 2.0]}
    candidates.append(("LogisticRegression", lr, lr_grid))

    # Linear SVM (calibrated for proba)  **NOTE: use 'estimator', not 'base_estimator'**
    svm = Pipeline(
        [
            ("tfidf", tfidf),
            (
                "clf",
                CalibratedClassifierCV(
                    LinearSVC(class_weight="balanced", random_state=42),
                    cv=3,
                    method="sigmoid",
                ),
            ),
        ]
    )
    svm_grid = {"clf__estimator__C": [0.5, 1.0, 2.0]}
    candidates.append(("LinearSVM+Calibrated", svm, svm_grid))

    # Complement Naive Bayes
    cnb = Pipeline(
        [
            ("tfidf", tfidf),
            ("clf", ComplementNB()),
        ]
    )
    cnb_grid = {"clf__alpha": [0.3, 0.5, 1.0]}
    candidates.append(("ComplementNB", cnb, cnb_grid))

    # Decision Tree
    dt = Pipeline(
        [
            ("tfidf", tfidf),
            ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=42)),
        ]
    )
    dt_grid = {"clf__max_depth": [30, 60, None], "clf__min_samples_leaf": [1, 2, 4]}
    candidates.append(("DecisionTree", dt, dt_grid))

    # Random Forest
    rf = Pipeline(
        [
            ("tfidf", tfidf),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    n_jobs=-1,
                    class_weight="balanced_subsample",
                    random_state=42,
                ),
            ),
        ]
    )
    rf_grid = {"clf__max_depth": [None, 40], "clf__min_samples_leaf": [1, 2]}
    candidates.append(("RandomForest", rf, rf_grid))

    # MLP (small neural net)
    mlp = Pipeline(
        [
            ("tfidf", tfidf),
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=(128,),
                    activation="relu",
                    alpha=1e-4,
                    max_iter=30,
                    early_stopping=True,
                    random_state=42,
                ),
            ),
        ]
    )
    mlp_grid = {"clf__alpha": [1e-4, 5e-4, 1e-3]}
    candidates.append(("MLPClassifier", mlp, mlp_grid))

    return candidates


def run_selection(train_df: pd.DataFrame):
    X = train_df["text"].values
    y = train_df["label"].values

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    rows = []
    best_models = {}

    for name, pipe, grid in build_candidates():
        gs = GridSearchCV(
            pipe, grid, scoring="f1", cv=cv, refit=True, n_jobs=1, verbose=0
        )
        gs.fit(X, y)
        best_models[name] = gs.best_estimator_

        # CV predictions for metrics
        y_pred = cross_val_predict(gs.best_estimator_, X, y, cv=cv, n_jobs=1)
        acc = accuracy_score(y, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y, y_pred, average="binary", zero_division=0
        )

        # Proba/AUC (fallback to decision_function with rank-normalization)
        try:
            y_proba = cross_val_predict(
                gs.best_estimator_, X, y, cv=cv, method="predict_proba", n_jobs=1
            )[:, 1]
            auc = roc_auc_score(y, y_proba)
        except Exception:
            try:
                y_dec = cross_val_predict(
                    gs.best_estimator_,
                    X,
                    y,
                    cv=cv,
                    method="decision_function",
                    n_jobs=1,
                )
                ranks = pd.Series(y_dec).rank().values
                y_proba = ranks / ranks.max()
                auc = roc_auc_score(y, y_proba)
            except Exception:
                auc = np.nan

        rows.append(
            {
                "model": name,
                "best_params": gs.best_params_,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "roc_auc": auc,
            }
        )

    results = (
        pd.DataFrame(rows)
        .sort_values(by=["f1", "roc_auc"], ascending=False)
        .reset_index(drop=True)
    )
    top_name = results.iloc[0]["model"]
    top_model = best_models[top_name]
    return results, top_name, top_model


# -----------------------
# Main
# -----------------------
def main(args):
    print("Loading and unifying training data...")
    train_df = load_and_unify(Path(args.train1), Path(args.train2))
    print(f"Training rows: {len(train_df)}")

    print("\nRunning 5-fold CV model selection...")
    results, top_name, top_model = run_selection(train_df)

    # Pretty print results
    pd.set_option("display.max_colwidth", 200)
    print("\n=== Model Comparison (sorted by F1, tie-break ROC-AUC) ===")
    print(
        results[
            ["model", "best_params", "accuracy", "precision", "recall", "f1", "roc_auc"]
        ]
    )

    # Train best on full data
    X = train_df["text"].values
    y = train_df["label"].values
    print(f"\nBest model: {top_name}")
    print("Retraining best model on FULL training data...")
    top_model.fit(X, y)

    # Optional CV report for the winner
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred_cv = cross_val_predict(top_model, X, y, cv=cv, n_jobs=1)
    print("\nCross-validated classification report for best model:")
    print(
        classification_report(
            y, y_pred_cv, target_names=["ham", "spam"], zero_division=0
        )
    )

    # Predict test
    print("\nLoading and predicting test data...")
    test_texts = load_test(Path(args.test))

    test_pred = top_model.predict(test_texts).astype(int)

    # Create results directory if it doesn't exist
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    out_path = results_dir / args.out

    # Save as text file (one prediction per line, no header, no index)
    np.savetxt(out_path, test_pred, fmt="%d")

    print(f"\nSaved 0/1 predictions → {out_path.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train1",
        type=str,
        default="Spam Email Detection/spam_train1.csv",
        help="Path to spam_train1.csv",
    )
    parser.add_argument(
        "--train2",
        type=str,
        default="Spam Email Detection/spam_train2.csv",
        help="Path to spam_train2.csv",
    )
    parser.add_argument(
        "--test",
        type=str,
        default="Spam Email Detection/spam_test.csv",
        help="Path to spam_test.csv",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="Antony_Fawwaz_Spam.txt",
        help="Output filename (will be saved in results folder)",
    )
    main(parser.parse_args())
