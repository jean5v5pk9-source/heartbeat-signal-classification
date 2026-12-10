#!/usr/bin/env python3
"""Compare nonlinear classifiers on frozen heartbeat representations."""
from __future__ import annotations

import json
import time

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split

from data import ROOT, load
from features import cached_features


SEED = 2026


def metrics(y, prediction) -> dict:
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "macro_f1": float(f1_score(y, prediction, average="macro")),
        "per_class_recall": recall_score(y, prediction, labels=range(4), average=None).tolist(),
        "confusion_matrix": confusion_matrix(y, prediction, labels=range(4)).tolist(),
    }


def representations(signals):
    engineered = cached_features("train", signals, "shape_dwt_db4_4")
    return {
        "raw": np.asarray(signals, dtype=np.float32),
        "engineered": np.asarray(engineered, dtype=np.float32),
        "raw_engineered": np.column_stack([signals, engineered]).astype(np.float32),
    }


def main() -> None:
    _, signals, labels = load("train")
    all_ids = np.arange(len(labels))
    train_ids, val_ids = train_test_split(all_ids, test_size=.2, random_state=SEED, stratify=labels)
    reps = representations(signals)
    trials = []

    lightgbm_configs = [
        {"num_leaves": 31, "min_child_samples": 20, "feature_fraction": .8},
        {"num_leaves": 63, "min_child_samples": 20, "feature_fraction": .8},
        {"num_leaves": 63, "min_child_samples": 50, "feature_fraction": 1.0},
    ]
    for representation in ("raw", "engineered", "raw_engineered"):
        x = reps[representation]
        for config in lightgbm_configs:
            model = lgb.LGBMClassifier(
                objective="multiclass", n_estimators=1200, learning_rate=.05,
                class_weight="balanced", subsample=.85, reg_lambda=1.0,
                random_state=SEED, n_jobs=-1, verbosity=-1, **config,
            )
            start = time.perf_counter()
            model.fit(
                x[train_ids], labels[train_ids], eval_set=[(x[val_ids], labels[val_ids])],
                eval_metric="multi_logloss", callbacks=[lgb.early_stopping(80, verbose=False)],
            )
            row = {
                "family": "LightGBM", "representation": representation,
                "configuration": config, "best_iteration": int(model.best_iteration_),
                "fit_seconds": time.perf_counter() - start,
                **metrics(labels[val_ids], model.predict(x[val_ids])),
            }
            trials.append(row); print(row["family"], representation, config, row["macro_f1"], flush=True)

    for max_features in ("sqrt", .7):
        x = reps["raw_engineered"]
        model = ExtraTreesClassifier(
            n_estimators=500, max_features=max_features, min_samples_leaf=1,
            class_weight="balanced", random_state=SEED, n_jobs=-1,
        )
        start = time.perf_counter(); model.fit(x[train_ids], labels[train_ids])
        row = {
            "family": "Extra Trees", "representation": "raw_engineered",
            "configuration": {"n_estimators": 500, "max_features": max_features},
            "fit_seconds": time.perf_counter() - start,
            **metrics(labels[val_ids], model.predict(x[val_ids])),
        }
        trials.append(row); print(row["family"], max_features, row["macro_f1"], flush=True)

    x = reps["engineered"]
    for leaf_nodes in (31, 63):
        model = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=.08, max_leaf_nodes=leaf_nodes,
            l2_regularization=1.0, class_weight="balanced", random_state=SEED,
        )
        start = time.perf_counter(); model.fit(x[train_ids], labels[train_ids])
        row = {
            "family": "HistGradientBoosting", "representation": "engineered",
            "configuration": {"max_leaf_nodes": leaf_nodes},
            "fit_seconds": time.perf_counter() - start,
            **metrics(labels[val_ids], model.predict(x[val_ids])),
        }
        trials.append(row); print(row["family"], leaf_nodes, row["macro_f1"], flush=True)

    trials.sort(key=lambda row: (row["macro_f1"], row["accuracy"]), reverse=True)
    (ROOT / "results" / "model_screen.json").write_text(json.dumps(trials, indent=2))
    print("best", json.dumps(trials[0], indent=2))


if __name__ == "__main__":
    main()
