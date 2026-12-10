"""Load the Tianchi heartbeat CSV files into cached NumPy arrays."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = DATA / "cache"


def _parse_csv(path: Path, labeled: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    ids, signals, labels = [], [], []
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            ids.append(int(row["id"]))
            signals.append(np.fromstring(row["heartbeat_signals"], sep=",", dtype=np.float32))
            if labeled:
                labels.append(int(float(row["label"])))
    lengths = {len(signal) for signal in signals}
    if len(lengths) != 1:
        raise ValueError(f"Inconsistent signal lengths: {sorted(lengths)}")
    return (
        np.asarray(ids, dtype=np.int64),
        np.stack(signals),
        np.asarray(labels, dtype=np.int64) if labeled else None,
    )


def load(split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    CACHE.mkdir(exist_ok=True)
    labeled = split == "train"
    prefix = CACHE / split
    paths = [Path(f"{prefix}_ids.npy"), Path(f"{prefix}_signals.npy")]
    if labeled:
        paths.append(Path(f"{prefix}_labels.npy"))
    if all(path.exists() for path in paths):
        ids = np.load(paths[0], mmap_mode="r")
        signals = np.load(paths[1], mmap_mode="r")
        labels = np.load(paths[2], mmap_mode="r") if labeled else None
        return ids, signals, labels
    filename = "train.csv" if labeled else "testA.csv"
    ids, signals, labels = _parse_csv(DATA / filename, labeled)
    np.save(paths[0], ids); np.save(paths[1], signals)
    if labeled:
        np.save(paths[2], labels)
    return ids, signals, labels


def effective_lengths(signals: np.ndarray, tolerance: float = 1e-12) -> np.ndarray:
    nonzero = np.abs(signals) > tolerance
    return np.where(nonzero.any(axis=1), signals.shape[1] - np.argmax(nonzero[:, ::-1], axis=1), 0)
