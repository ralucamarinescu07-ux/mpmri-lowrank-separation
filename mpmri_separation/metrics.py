"""Metrici de evaluare."""
from __future__ import annotations

import numpy as np


def relative_error(A: np.ndarray, B: np.ndarray) -> float:
    """||A - B||_F / ||B||_F"""
    return float(np.linalg.norm(A - B) / np.linalg.norm(B))


def dice(pred: np.ndarray, truth: np.ndarray) -> float:
    pred, truth = pred.astype(bool), truth.astype(bool)
    denom = pred.sum() + truth.sum()
    return 1.0 if denom == 0 else float(2 * (pred & truth).sum() / denom)


def support_mask(S: np.ndarray, threshold: float) -> np.ndarray:
    """Masca voxelilor cu norma semnăturii din S peste prag (S: ..., canale)."""
    return np.linalg.norm(S, axis=-1) > threshold
