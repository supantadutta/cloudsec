"""
gnn/train.py — training loop for the heterogeneous GAT edge classifier.

Protocol (per thesis spec)
--------------------------
  * 70/15/15 split **by environment** (no edge leakage across splits)
  * Weighted BCE (``pos_weight`` from train-set class balance) for the rare
    privilege-escalation positive class
  * Adam (lr 1e-3, weight_decay 1e-4) + ReduceLROnPlateau on val AUROC
  * Early stopping (patience 10) on val AUROC; best checkpoint saved by val AUROC
  * Per-epoch logging of loss / precision / recall / F1 / AUROC

Run as a module::

    python -m cloudgraphsec.gnn.train --num-envs 40 --epochs 80
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..evaluation.metrics import binary_classification_metrics, mean_reciprocal_rank
from .dataset import EnvRecord, generate_dataset, split_by_environment
from .model import CloudGraphSecGNN, build_model

CKPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")
DEFAULT_CKPT = os.path.join(CKPT_DIR, "best_model.pt")


@dataclass
class TrainConfig:
    num_envs: int = 40
    epochs: int = 80
    lr: float = 1e-3
    weight_decay: float = 1e-4
    hidden_dim: int = 128
    heads: int = 4
    num_layers: int = 3
    dropout: float = 0.3
    patience: int = 10
    seed: int = 2024
    device: str = "cpu"


@dataclass
class History:
    train_loss: List[float] = field(default_factory=list)
    val_auroc: List[float] = field(default_factory=list)
    val_f1: List[float] = field(default_factory=list)
    val_recall: List[float] = field(default_factory=list)
    val_precision: List[float] = field(default_factory=list)
    lr: List[float] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Prediction / collation helpers
# --------------------------------------------------------------------------- #
def env_logits_labels(model: CloudGraphSecGNN, record: EnvRecord,
                      device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Forward one env and return flat (logits, labels) over supervised edges."""
    data = record.bundle.data.to(device)
    out = model(data)
    logits, labels = [], []
    for rel, lg in out.items():
        if lg.numel() == 0:
            continue
        logits.append(lg)
        labels.append(data[rel].edge_label)
    if not logits:
        return torch.zeros(0, device=device), torch.zeros(0, device=device)
    return torch.cat(logits), torch.cat(labels)


@torch.no_grad()
def predict_env(model: CloudGraphSecGNN, record: EnvRecord, device: str
                ) -> Tuple[np.ndarray, np.ndarray, List]:
    """Return (y_true, y_score, edge_keys) aligned across all supervised edges."""
    model.eval()
    data = record.bundle.data.to(device)
    out = model(data)
    scores, labels, keys = [], [], []
    for rel, lg in out.items():
        if lg.numel() == 0:
            continue
        scores.append(torch.sigmoid(lg).cpu().numpy())
        labels.append(data[rel].edge_label.cpu().numpy())
        keys.extend(record.bundle.edge_registry.get(rel, []))
    if not scores:
        return np.zeros(0), np.zeros(0), []
    return np.concatenate(labels), np.concatenate(scores), keys


def evaluate_split(model: CloudGraphSecGNN, records: List[EnvRecord],
                   device: str, threshold: float = 0.5) -> Dict[str, float]:
    ys, ss = [], []
    for rec in records:
        y, s, _ = predict_env(model, rec, device)
        ys.append(y)
        ss.append(s)
    y_true = np.concatenate(ys) if ys else np.zeros(0)
    y_score = np.concatenate(ss) if ss else np.zeros(0)
    m = binary_classification_metrics(y_true, y_score, threshold)
    m["mrr"] = mean_reciprocal_rank(y_true, y_score)
    return m


def compute_pos_weight(records: List[EnvRecord], device: str) -> torch.Tensor:
    pos = neg = 0
    for rec in records:
        for rel, edges in rec.bundle.edge_registry.items():
            labels = rec.bundle.data[rel].edge_label
            p = int(labels.sum().item())
            pos += p
            neg += len(edges) - p
    weight = (neg / max(pos, 1))
    return torch.tensor([weight], dtype=torch.float, device=device)


# --------------------------------------------------------------------------- #
# Checkpoint I/O (handles PyG lazy-module materialisation)
# --------------------------------------------------------------------------- #
def save_checkpoint(model: CloudGraphSecGNN, cfg: TrainConfig, path: str,
                    metrics: Dict[str, float]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "config": cfg.__dict__,
        "metrics": metrics,
    }, path)


def load_model(path: str = DEFAULT_CKPT, sample_record: EnvRecord = None,
               device: str = "cpu") -> CloudGraphSecGNN:
    """Rebuild a model from checkpoint. A sample env is needed to materialise
    the lazy GAT parameters before ``load_state_dict``."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["hidden_dim"], cfg["num_layers"], cfg["heads"],
                        cfg["dropout"]).to(device)
    if sample_record is None:
        from .dataset import make_env_record
        from ..simulator.env_generator import EnvConfig
        sample_record = make_env_record(EnvConfig.small(), inj_seed=99)
    with torch.no_grad():
        model(sample_record.bundle.data.to(device))   # materialise lazy params
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


# --------------------------------------------------------------------------- #
# Training loop
# --------------------------------------------------------------------------- #
def train(cfg: TrainConfig, ckpt_path: str = DEFAULT_CKPT, verbose: bool = True
          ) -> Tuple[CloudGraphSecGNN, History, Dict[str, float]]:
    records = generate_dataset(num_envs=cfg.num_envs, seed=cfg.seed)
    splits = split_by_environment(records, seed=cfg.seed)
    if verbose:
        print(f"Environments: train={len(splits['train'])} "
              f"val={len(splits['val'])} test={len(splits['test'])}")
    return train_on_split(splits, cfg, ckpt_path=ckpt_path, verbose=verbose)


def train_on_split(splits: Dict[str, List[EnvRecord]], cfg: TrainConfig,
                   ckpt_path: str = DEFAULT_CKPT, verbose: bool = True
                   ) -> Tuple[CloudGraphSecGNN, History, Dict[str, float]]:
    """Train the GAT on a pre-computed environment split (train/val/test)."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = cfg.device

    model = build_model(cfg.hidden_dim, cfg.num_layers, cfg.heads, cfg.dropout).to(device)
    # Materialise lazy params with one forward pass before building the optimizer.
    with torch.no_grad():
        model(splits["train"][0].bundle.data.to(device))

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                                 weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4)
    pos_weight = compute_pos_weight(splits["train"], device)
    if verbose:
        print(f"pos_weight (neg/pos) = {pos_weight.item():.1f}")

    history = History()
    best_auroc = -1.0
    best_f1 = -1.0
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_loss = 0.0
        n = 0
        for rec in splits["train"]:
            optimizer.zero_grad()
            logits, labels = env_logits_labels(model, rec, device)
            if logits.numel() == 0:
                continue
            loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            n += 1
        epoch_loss /= max(n, 1)

        val = evaluate_split(model, splits["val"], device)
        scheduler.step(val["auroc"] if not np.isnan(val["auroc"]) else 0.0)

        history.train_loss.append(epoch_loss)
        history.val_auroc.append(val["auroc"])
        history.val_f1.append(val["f1"])
        history.val_recall.append(val["recall"])
        history.val_precision.append(val["precision"])
        history.lr.append(optimizer.param_groups[0]["lr"])

        if verbose:
            print(f"epoch {epoch:3d} | loss {epoch_loss:.4f} | "
                  f"val AUROC {val['auroc']:.4f} P {val['precision']:.3f} "
                  f"R {val['recall']:.3f} F1 {val['f1']:.3f}")

        # Primary selection by val AUROC; on the AUROC plateau (within 1e-3)
        # prefer the better-calibrated epoch by F1 so the saved checkpoint is
        # not stuck on an early recall-biased model.
        auroc = val["auroc"] if not np.isnan(val["auroc"]) else 0.0
        improved = (auroc > best_auroc + 1e-3) or \
                   (auroc > best_auroc - 1e-3 and val["f1"] > best_f1)
        if improved:
            best_auroc = max(auroc, best_auroc)
            best_f1 = max(val["f1"], best_f1) if auroc > best_auroc - 1e-3 else val["f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            save_checkpoint(model, cfg, ckpt_path, val)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch} (best val AUROC {best_auroc:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    test = evaluate_split(model, splits["test"], device)
    if verbose:
        print(f"\nTEST | AUROC {test['auroc']:.4f} | AUPRC {test['auprc']:.4f} | "
              f"P {test['precision']:.3f} R {test['recall']:.3f} F1 {test['f1']:.3f} "
              f"| MRR {test['mrr']:.3f} | FNR {test['fnr']:.3f}")
    return model, history, test


def ensure_model(ckpt_path: str = DEFAULT_CKPT, device: str = "cpu",
                 quick: bool = True) -> CloudGraphSecGNN:
    """Load the model from ``ckpt_path``; train a fresh one if absent.

    Used by the API and dashboard so they work out of the box. ``quick`` trains
    a smaller, fast model suitable for first-run; rerun ``python -m
    cloudgraphsec.gnn.train`` for the full canonical checkpoint.
    """
    if os.path.exists(ckpt_path):
        return load_model(ckpt_path, device=device)
    cfg = TrainConfig(num_envs=24, epochs=40) if quick else TrainConfig()
    model, _, _ = train(cfg, ckpt_path=ckpt_path, verbose=False)
    return model


def _parse_args() -> TrainConfig:
    ap = argparse.ArgumentParser(description="Train CloudGraphSec GAT edge classifier")
    ap.add_argument("--num-envs", type=int, default=40)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2024)
    a = ap.parse_args()
    return TrainConfig(num_envs=a.num_envs, epochs=a.epochs, lr=a.lr,
                       hidden_dim=a.hidden_dim, heads=a.heads,
                       num_layers=a.layers, seed=a.seed)


if __name__ == "__main__":
    train(_parse_args())
