#!/usr/bin/env python3
"""Refit the selected CNN on all labeled heartbeat records."""
from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import ROOT, load
from train_cnn import HeartbeatCNN, Heartbeats, seed_all


SEED = 2026
EPOCHS = 24


def main():
    seed_all(SEED)
    _, signals, labels = load("train")
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    loader = DataLoader(
        Heartbeats(signals, labels, np.arange(len(labels)), True),
        batch_size=256, shuffle=True, num_workers=0,
    )
    counts = np.bincount(labels, minlength=4)
    weights = torch.tensor(np.sqrt(counts.sum() / counts), dtype=torch.float32, device=device)
    model = HeartbeatCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    history = []; start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train(); losses = []
        for x, y in loader:
            logits = model(x.to(device))
            loss = F.cross_entropy(
                logits, y.to(device), weight=weights, label_smoothing=.01
            )
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step(); losses.append(loss.item())
        scheduler.step()
        row = {"epoch": epoch, "loss": float(np.mean(losses))}
        history.append(row); print(row, flush=True)
    output = ROOT / "models" / "cnn_full.pt"
    torch.save({"state": model.state_dict(), "epochs": EPOCHS, "seed": SEED}, output)
    report = {"device": device, "epochs": EPOCHS, "fit_seconds": time.perf_counter() - start,
              "parameters": sum(p.numel() for p in model.parameters()), "history": history}
    (ROOT / "results" / "cnn_full_training.json").write_text(json.dumps(report, indent=2))
    print(output)


if __name__ == "__main__": main()
