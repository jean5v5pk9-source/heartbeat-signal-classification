#!/usr/bin/env python3
"""Verify required assets, checksums, source syntax, and submission format."""
from __future__ import annotations

import csv
import hashlib
import py_compile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CHECKSUMS = {
    "models/cnn_full.pt": "9b705ebcd07c2b4dacc2c0ff5e9bb836df4a1db089622975dd1d0bd3bf2ee9c1",
    "models/lightgbm.joblib": "f110333f71776631b508845af14e60671b90429ff459b256d77bc17812b3cbad",
    "results/submission.csv": "43719e17b4f632c48691189816470c3206e36d79a4bf1f256753ed8b6bcf5e24",
    "data/train.csv": "044b664958992e3b6e3b5448f1445c830fb1cd6db3b576ff3879184093f15e7b",
    "data/testA.csv": "b38e877928da330d532b20914820829647032ecd8010ec80c02f17df449acf91",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_submission(path: Path) -> None:
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        assert header == ["id", "label_0", "label_1", "label_2", "label_3"]
        rows = 0
        first_id = last_id = None
        for row in reader:
            record_id = int(row[0])
            probabilities = [float(value) for value in row[1:]]
            assert len(probabilities) == 4
            assert all(0.0 <= value <= 1.0 for value in probabilities)
            assert abs(sum(probabilities) - 1.0) < 1e-8
            first_id = record_id if first_id is None else first_id
            last_id = record_id
            rows += 1
    assert rows == 20_000
    assert first_id == 100_000 and last_id == 119_999


def main() -> None:
    for source in sorted((ROOT / "src").glob("*.py")):
        py_compile.compile(str(source), doraise=True)
    print("[OK] Python source syntax")

    for relative, expected in CHECKSUMS.items():
        path = ROOT / relative
        assert path.is_file(), f"Missing: {relative}"
        actual = sha256(path)
        assert actual == expected, f"Checksum mismatch: {relative}"
        print(f"[OK] {relative}")

    verify_submission(ROOT / "results" / "submission.csv")
    print("[OK] submission.csv format and probabilities")
    print("Delivery verification passed.")


if __name__ == "__main__":
    main()
