#!/usr/bin/env python3
"""Generate test probabilities from the frozen full-data CNN."""
import numpy as np
import torch
from torch.utils.data import DataLoader

from data import ROOT, load
from train_cnn import HeartbeatCNN, Heartbeats, predict_proba


_, signals, _ = load("test")
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
checkpoint = torch.load(ROOT / "models" / "cnn_full.pt", map_location=device, weights_only=False)
model = HeartbeatCNN().to(device); model.load_state_dict(checkpoint["state"])
loader = DataLoader(
    Heartbeats(signals, np.zeros(len(signals), dtype=int), np.arange(len(signals))),
    batch_size=512, shuffle=False,
)
_, probability = predict_proba(model, loader, device)
np.save(ROOT / "results" / "test_probability_cnn.npy", probability)
print(device, probability.shape)
