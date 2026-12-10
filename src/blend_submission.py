#!/usr/bin/env python3
"""Blend saved model probabilities and validate the submission schema."""
import csv
import json
import numpy as np

from data import ROOT, load


CNN_WEIGHT = .7
test_ids, _, _ = load("test")
cnn = np.load(ROOT / "results" / "test_probability_cnn.npy")
lightgbm = np.load(ROOT / "results" / "test_probability_lightgbm.npy")
if cnn.shape != (len(test_ids), 4) or lightgbm.shape != cnn.shape:
    raise ValueError((cnn.shape, lightgbm.shape, len(test_ids)))
probability = CNN_WEIGHT * cnn + (1 - CNN_WEIGHT) * lightgbm
probability = np.clip(probability, 0, 1)
probability /= probability.sum(axis=1, keepdims=True)

output = ROOT / "results" / "submission.csv"
with output.open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["id", "label_0", "label_1", "label_2", "label_3"])
    for row_id, values in zip(test_ids, probability):
        writer.writerow([int(row_id), *values.tolist()])

report = {
    "rows": int(len(test_ids)), "columns": 5,
    "id_min": int(test_ids.min()), "id_max": int(test_ids.max()),
    "cnn_weight": CNN_WEIGHT, "lightgbm_weight": 1 - CNN_WEIGHT,
    "probability_sum_min": float(probability.sum(1).min()),
    "probability_sum_max": float(probability.sum(1).max()),
    "probability_min": float(probability.min()), "probability_max": float(probability.max()),
    "predicted_class_counts": np.bincount(probability.argmax(1), minlength=4).tolist(),
}
(ROOT / "results" / "submission_validation.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2)); print(output)
