#!/usr/bin/env python3
"""Train a compact 1D CNN baseline on raw heartbeat waveforms."""
from __future__ import annotations

import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from data import ROOT, load


SEED = 2026


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available(): torch.mps.manual_seed(seed)


class Heartbeats(Dataset):
    def __init__(self, signals, labels, indices, augment=False):
        self.signals, self.labels, self.indices, self.augment = signals, labels, indices, augment

    def __len__(self): return len(self.indices)

    def __getitem__(self, i):
        index = self.indices[i]
        x = torch.from_numpy(np.array(self.signals[index], dtype=np.float32, copy=True)).unsqueeze(0)
        if self.augment:
            x = x * (.98 + .04 * torch.rand(1)) + .003 * torch.randn_like(x)
        return x, int(self.labels[index])


class ResidualBlock(nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, 5, padding=2 * dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(channels), nn.GELU(), nn.Dropout(.08),
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(channels),
        )

    def forward(self, x): return F.gelu(x + self.net(x))


class HeartbeatCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, 9, padding=4, bias=False), nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, 64, 7, stride=2, padding=3, bias=False), nn.BatchNorm1d(64), nn.GELU(),
        )
        self.blocks = nn.Sequential(ResidualBlock(64, 1), ResidualBlock(64, 2), ResidualBlock(64, 4))
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(.15), nn.Linear(64, 4))

    def forward(self, x): return self.head(self.blocks(self.stem(x)))


@torch.no_grad()
def predict(model, loader, device):
    model.eval(); truth, prediction = [], []
    for x, y in loader:
        prediction.extend(model(x.to(device)).argmax(1).cpu().numpy()); truth.extend(y.numpy())
    return np.asarray(truth), np.asarray(prediction)


@torch.no_grad()
def predict_proba(model, loader, device):
    model.eval(); truth, probabilities = [], []
    for x, y in loader:
        probabilities.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
        truth.extend(y.numpy())
    return np.asarray(truth), np.concatenate(probabilities)


def metrics(y, prediction):
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "macro_f1": float(f1_score(y, prediction, average="macro")),
        "per_class_recall": recall_score(y, prediction, labels=range(4), average=None).tolist(),
        "confusion_matrix": confusion_matrix(y, prediction, labels=range(4)).tolist(),
    }


def main():
    seed_all(SEED)
    _, signals, labels = load("train")
    train_ids, val_ids = train_test_split(
        np.arange(len(labels)), test_size=.2, random_state=SEED, stratify=labels
    )
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    train_loader = DataLoader(Heartbeats(signals, labels, train_ids, True), batch_size=256, shuffle=True, num_workers=0)
    val_loader = DataLoader(Heartbeats(signals, labels, val_ids), batch_size=512, shuffle=False, num_workers=0)
    counts = np.bincount(labels[train_ids], minlength=4)
    weights = torch.tensor(np.sqrt(counts.sum() / counts), dtype=torch.float32, device=device)
    model = HeartbeatCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25)
    best = (-1.0, -1.0); history = []; path = ROOT / "models" / "cnn.pt"
    start = time.perf_counter()
    for epoch in range(1, 26):
        model.train(); losses = []
        for x, y in train_loader:
            logits = model(x.to(device)); loss = F.cross_entropy(logits, y.to(device), weight=weights, label_smoothing=.01)
            optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); optimizer.step()
            losses.append(loss.item())
        scheduler.step(); y_val, pred = predict(model, val_loader, device); score = metrics(y_val, pred)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), **score})
        key = (score["macro_f1"], score["accuracy"])
        if key > best:
            best = key; torch.save({"state": model.state_dict(), "epoch": epoch}, path)
        print(epoch, score["macro_f1"], score["accuracy"], flush=True)
    checkpoint = torch.load(path, map_location=device, weights_only=False); model.load_state_dict(checkpoint["state"])
    y_val, pred = predict(model, val_loader, device)
    result = {"device": device, "parameters": sum(p.numel() for p in model.parameters()),
              "selected_epoch": checkpoint["epoch"], "fit_seconds": time.perf_counter() - start,
              "validation": metrics(y_val, pred), "history": history}
    (ROOT / "results" / "cnn.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))


if __name__ == "__main__": main()
