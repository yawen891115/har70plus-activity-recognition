"""Cross-validate classical models on HAR70+.

Two protocols:

  rows      Shuffled 10-fold CV over smoothed readings, as in the study. A person's readings land in both
            the training and the test folds, and neighbouring readings are almost identical.
  subjects  6-fold CV that holds out whole participants (three per fold), so the model is scored on
            people it has never seen.

    python -m har.classical --models rf logistic --sensors both back thigh --protocol rows
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, recall_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from har.data import ACTIVITIES, SENSORS, SUBJECTS, load_all

MODELS = {
    "rf": lambda seed: RandomForestClassifier(n_estimators=6, criterion="gini", random_state=seed, n_jobs=2),
    "logistic": lambda seed: make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)),
    "nb": lambda seed: GaussianNB(),
    "qda": lambda seed: QuadraticDiscriminantAnalysis(),
}
PROTOCOLS = ("rows", "subjects")
SPLIT_SEED = 42


def make_folds(protocol, labels, subject_ids):
    """Train and test indices of every fold."""
    if protocol == "rows":
        return list(KFold(n_splits=10, shuffle=True, random_state=SPLIT_SEED).split(labels))
    return list(GroupKFold(n_splits=6).split(labels, groups=subject_ids))


def cross_validate(model, features, labels, subject_ids, protocol, seed=42):
    """Out-of-fold predictions and the accuracy of every fold."""
    predicted = np.empty_like(labels)
    fold_accuracy = []
    for number, (train, test) in enumerate(make_folds(protocol, labels, subject_ids), start=1):
        fitted = MODELS[model](seed).fit(features[train], labels[train])
        predicted[test] = fitted.predict(features[test])
        fold_accuracy.append(float(accuracy_score(labels[test], predicted[test])))
        print(f"  fold {number}: accuracy {fold_accuracy[-1]:.4f}", flush=True)
    return predicted, fold_accuracy


def summarize(labels, predicted, fold_accuracy):
    """Pooled metrics over all out-of-fold predictions."""
    classes = np.unique(labels)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predicted, labels=classes, average="macro", zero_division=0)
    per_class = recall_score(labels, predicted, labels=classes, average=None, zero_division=0)
    summary = {
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "recall_by_activity": {ACTIVITIES[int(c)]: float(v) for c, v in zip(classes, per_class)},
        "classes": classes.tolist(),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=classes).tolist(),
    }
    if fold_accuracy:  # cross-validation only; a single holdout has no folds
        summary.update(fold_accuracy=fold_accuracy, fold_accuracy_mean=float(np.mean(fold_accuracy)),
                       fold_accuracy_std=float(np.std(fold_accuracy)))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["rf"])
    parser.add_argument("--sensors", nargs="+", choices=SENSORS, default=["both"])
    parser.add_argument("--protocol", choices=PROTOCOLS, default="rows")
    parser.add_argument("--seed", type=int, default=42, help="model seed (the fold split is fixed)")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    features, labels, subject_ids = load_all(args.data_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(labels):,} smoothed readings from {len(SUBJECTS)} participants", flush=True)
    for model in args.models:
        for sensors in args.sensors:
            print(f"{args.protocol} | {model} | {sensors} sensors", flush=True)
            started = time.time()
            predicted, fold_accuracy = cross_validate(
                model, features[:, SENSORS[sensors]], labels, subject_ids, args.protocol, args.seed)
            record = {
                "protocol": args.protocol, "model": model, "sensors": sensors,
                "participants": list(SUBJECTS), "readings": int(len(labels)),
                "folds": len(fold_accuracy), "seed": args.seed, "seconds": round(time.time() - started),
                "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                             "numpy": np.__version__},
                **summarize(labels, predicted, fold_accuracy),
            }
            path = args.out / f"{args.protocol}-{model}-{sensors}.json"
            path.write_text(json.dumps(record, indent=2) + "\n")
            print(f"  pooled accuracy {record['accuracy']:.4f}, macro F1 {record['macro_f1']:.4f} -> {path}",
                  flush=True)


if __name__ == "__main__":
    main()
