# utils.py
import os
import random
import json
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_fscore_support,
    confusion_matrix
)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True  # 提速，做论文若需严格复现可改 False


@torch.no_grad()
def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict:
    """
    y_true: {0,1}
    y_prob: [0,1]
    """
    y_pred = (y_prob >= threshold).astype(np.int64)

    # AUC 需要至少两类都出现，否则会报错
    metrics = {}
    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["pr_auc"]  = float(average_precision_score(y_true, y_prob))
    else:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"]  = float("nan")

    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    metrics["precision"] = float(p)
    metrics["recall"]    = float(r)
    metrics["f1"]        = float(f1)
    metrics["acc"]       = float((y_pred == y_true).mean())

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    metrics["confusion_matrix"] = cm.tolist()  # [[tn, fp],[fn,tp]]
    return metrics


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, Dict]:
    """
    在 [0.01, 0.99] 上网格搜索，使 F1 最大
    """
    best_t = 0.5
    best = {"f1": -1.0}
    for t in np.linspace(0.01, 0.99, 99):
        m = compute_metrics(y_true, y_prob, threshold=float(t))
        if m["f1"] > best["f1"]:
            best = m
            best_t = float(t)
    return best_t, best


def save_json(obj: Dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_checkpoint(path: str, model, optimizer, scheduler, scaler, epoch: int, best_val_auc: float):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer else None,
        "scheduler": scheduler.state_dict() if scheduler else None,
        "scaler": scaler.state_dict() if scaler else None,
        "epoch": epoch,
        "best_val_auc": best_val_auc,
    }, path)


def load_checkpoint(path: str, model, optimizer=None, scheduler=None, scaler=None, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model"], strict=True)
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    epoch = int(ckpt.get("epoch", 0))
    best_val_auc = float(ckpt.get("best_val_auc", -1.0))
    return epoch, best_val_auc
