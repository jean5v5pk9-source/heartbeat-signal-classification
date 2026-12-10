#!/usr/bin/env python3
"""Reproduce validation metrics for CNN-LightGBM blend weights."""
import json
import lightgbm as lgb
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from data import ROOT, load
from features import cached_features
from train_cnn import HeartbeatCNN, Heartbeats, predict_proba


def score(y, probability):
    prediction = probability.argmax(1)
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "macro_f1": float(f1_score(y, prediction, average="macro")),
        "per_class_recall": recall_score(y, prediction, labels=range(4), average=None).tolist(),
        "confusion_matrix": confusion_matrix(y, prediction, labels=range(4)).tolist(),
    }


_, signals, labels = load("train")
train_ids, val_ids = train_test_split(
    np.arange(len(labels)), test_size=.2, random_state=2026, stratify=labels
)
features = np.column_stack([
    signals, cached_features("train", signals, "shape_dwt_db4_4")
]).astype(np.float32)
model = lgb.LGBMClassifier(
    objective="multiclass", n_estimators=1200, learning_rate=.05, num_leaves=31,
    min_child_samples=20, feature_fraction=.8, class_weight="balanced",
    subsample=.85, reg_lambda=1.0, random_state=2026, n_jobs=-1, verbosity=-1,
)
model.fit(features[train_ids], labels[train_ids], eval_set=[(features[val_ids], labels[val_ids])],
          callbacks=[lgb.early_stopping(80, verbose=False)])
lgb_probability = model.predict_proba(features[val_ids])

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
checkpoint = torch.load(ROOT / "models" / "cnn.pt", map_location=device, weights_only=False)
cnn = HeartbeatCNN().to(device); cnn.load_state_dict(checkpoint["state"])
loader = DataLoader(Heartbeats(signals, labels, val_ids), batch_size=512, shuffle=False)
y_val, cnn_probability = predict_proba(cnn, loader, device)

candidates = []
for weight in np.linspace(0, 1, 11):
    candidates.append({"cnn_weight": float(weight), **score(y_val, weight * cnn_probability + (1 - weight) * lgb_probability)})
selected = max(candidates, key=lambda row: (row["macro_f1"], row["accuracy"]))
report = {"split_seed": 2026, "validation_fraction": .2, "lightgbm_iteration": int(model.best_iteration_),
          "cnn_epoch": int(checkpoint["epoch"]), "candidates": candidates, "selected": selected}
(ROOT / "results" / "blend_validation.json").write_text(json.dumps(report, indent=2))
print(json.dumps(selected, indent=2))
