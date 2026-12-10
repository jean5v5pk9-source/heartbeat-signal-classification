#!/usr/bin/env python3
"""Audit dimensions, imbalance, padding, and exact duplicates."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from data import ROOT, effective_lengths, load


def hashes(signals: np.ndarray) -> np.ndarray:
    return np.asarray([hashlib.blake2b(row.tobytes(), digest_size=16).hexdigest() for row in signals])


def main() -> None:
    train_ids, train, labels = load("train")
    test_ids, test, _ = load("test")
    classes, counts = np.unique(labels, return_counts=True)
    train_hash = hashes(train); test_hash = hashes(test)
    _, duplicate_counts = np.unique(train_hash, return_counts=True)
    overlap = np.intersect1d(np.unique(train_hash), np.unique(test_hash))
    lengths = effective_lengths(train)
    report = {
        "train_shape": list(train.shape), "test_shape": list(test.shape),
        "train_id_range": [int(train_ids.min()), int(train_ids.max())],
        "test_id_range": [int(test_ids.min()), int(test_ids.max())],
        "class_counts": {str(int(c)): int(n) for c, n in zip(classes, counts)},
        "class_fractions": {str(int(c)): float(n / len(labels)) for c, n in zip(classes, counts)},
        "value_range": [float(train.min()), float(train.max())],
        "effective_length": {
            "min": int(lengths.min()), "median": float(np.median(lengths)),
            "max": int(lengths.max()), "fully_padded_count": int(np.sum(lengths == 0)),
        },
        "exact_duplicate_train_rows_beyond_first": int(np.sum(duplicate_counts - 1)),
        "exact_train_test_overlap_hashes": int(len(overlap)),
    }
    (ROOT / "results" / "data_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
