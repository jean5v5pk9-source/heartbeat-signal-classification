#!/usr/bin/env python3
"""Screen normalization and representation choices on one fixed validation split."""
from __future__ import annotations

import json
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data import ROOT, load
from features import cached_features, normalize


SEED = 2026


def evaluate(y_true: np.ndarray, prediction: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "macro_f1": float(f1_score(y_true, prediction, average="macro")),
        "per_class_recall": recall_score(y_true, prediction, average=None, labels=range(4)).tolist(),
        "confusion_matrix": confusion_matrix(y_true, prediction, labels=range(4)).tolist(),
    }


def fit_logistic(x: np.ndarray, y: np.ndarray, train_ids: np.ndarray, val_ids: np.ndarray, scale: bool) -> dict:
    steps = []
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", LogisticRegression(C=1.0, class_weight="balanced", max_iter=400, solver="lbfgs")))
    model = Pipeline(steps)
    start = time.perf_counter(); model.fit(x[train_ids], y[train_ids]); elapsed = time.perf_counter() - start
    return {**evaluate(y[val_ids], model.predict(x[val_ids])), "fit_seconds": elapsed}


def main() -> None:
    _, signals, labels = load("train")
    all_ids = np.arange(len(labels))
    train_ids, val_ids = train_test_split(all_ids, test_size=.2, random_state=SEED, stratify=labels)
    result = {"split": {"seed": SEED, "validation_fraction": .2}, "normalization": {}, "representation": {}}

    for method in ("none", "global_z", "center", "zscore", "minmax", "maxabs"):
        x = normalize(signals, method)
        row = fit_logistic(x, labels, train_ids, val_ids, scale=method == "global_z")
        result["normalization"][method] = row
        print("normalization", method, row["macro_f1"], flush=True)

    for representation in ("raw", "shape", "dwt_db4_4", "dwt_db6_4", "shape_dwt_db4_4"):
        x = np.asarray(signals) if representation == "raw" else cached_features("train", signals, representation)
        row = fit_logistic(x, labels, train_ids, val_ids, scale=True)
        result["representation"][representation] = row
        print("representation", representation, row["macro_f1"], flush=True)

    path = ROOT / "results" / "representation_screen.json"
    path.write_text(json.dumps(result, indent=2))
    print(path)


if __name__ == "__main__":
    main()
