#!/usr/bin/env python3
"""Generate the final submission with isolated model inference processes."""
from __future__ import annotations

import subprocess
import sys

from data import ROOT


def main() -> None:
    # Keep LightGBM/OpenMP and PyTorch/MPS in separate native runtimes on macOS.
    for script in ("predict_lightgbm.py", "predict_cnn.py", "blend_submission.py"):
        print(f"Running {script}...", flush=True)
        subprocess.run(
            [sys.executable, str(ROOT / "src" / script)],
            cwd=ROOT,
            check=True,
        )


if __name__ == "__main__":
    main()
