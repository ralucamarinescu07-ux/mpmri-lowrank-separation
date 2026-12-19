"""SVD trunchiat și aproximare de rang redus (Eckart-Young-Mirsky), secțiunea 3."""
from __future__ import annotations

import numpy as np


def truncated_svd(X: np.ndarray, k: int):
    """Întoarce (U_k, s_k, Vt_k) pentru trunchierea SVD de rang k."""
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    k = int(min(k, len(s)))
    return U[:, :k], s[:k], Vt[:k]


def low_rank_approx(X: np.ndarray, k: int) -> np.ndarray:
    """X_k = sum_{i<=k} sigma_i u_i v_i^T, cea mai bună aproximare de rang <= k."""
    U, s, Vt = truncated_svd(X, k)
    return (U * s) @ Vt


def eckart_young_errors(singular_values: np.ndarray, k: int) -> tuple[float, float]:
    """Erorile teoretice (Frobenius, spectrală) ale trunchierii de rang k.

    Frobenius: sqrt(sum_{i>k} sigma_i^2);  spectrală: sigma_{k+1}.
    """
    s = np.asarray(singular_values)
    fro = float(np.sqrt(np.sum(s[k:] ** 2)))
    spec = float(s[k]) if k < len(s) else 0.0
    return fro, spec


def select_rank_by_energy(singular_values: np.ndarray, energy: float = 0.95) -> int:
    """Cel mai mic k care captează fracțiunea `energy` din varianța totală."""
    s2 = np.asarray(singular_values) ** 2
    cum = np.cumsum(s2) / s2.sum()
    return int(np.searchsorted(cum, energy) + 1)
