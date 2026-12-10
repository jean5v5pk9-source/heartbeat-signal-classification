#!/usr/bin/env python3
"""Generate test probabilities from the frozen LightGBM model."""
import joblib
import numpy as np

from data import ROOT, load
from features import cached_features


_, signals, _ = load("test")
features = np.column_stack([
    signals, cached_features("test", signals, "shape_dwt_db4_4")
]).astype(np.float32)
model = joblib.load(ROOT / "models" / "lightgbm.joblib")
probability = model.predict_proba(features)
np.save(ROOT / "results" / "test_probability_lightgbm.npy", probability)
print(probability.shape)
