"""Metode tensoriale (secțiunea 5): matricizare, produs de mod n, CP-ALS, Tucker/HOSVD,
plus o separare tensorială rang-redus + rar (alternare HOSVD / soft-thresholding).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .rpca import soft_threshold


# --------------------------------------------------------------------------- #
# Operații fundamentale
# --------------------------------------------------------------------------- #
def unfold(X: np.ndarray, mode: int) -> np.ndarray:
    """Desfășurarea de mod n: matrice I_n x prod_{j!=n} I_j (fibrele de mod n = coloane)."""
    return np.moveaxis(X, mode, 0).reshape(X.shape[mode], -1)


def fold(M: np.ndarray, mode: int, shape: tuple[int, ...]) -> np.ndarray:
    """Inversa lui `unfold`."""
    full = [shape[mode]] + [s for i, s in enumerate(shape) if i != mode]
    return np.moveaxis(M.reshape(full), 0, mode)


def mode_product(X: np.ndarray, A: np.ndarray, mode: int) -> np.ndarray:
    """Y = X x_n A, adică Y_(n) = A X_(n)."""
    return np.moveaxis(np.tensordot(A, X, axes=(1, mode)), 0, mode)


def khatri_rao(matrices: list[np.ndarray]) -> np.ndarray:
    """Produs Khatri-Rao pe coloane; primul factor variază cel mai lent (ordine C)."""
    out = matrices[0]
    for B in matrices[1:]:
        out = (out[:, None, :] * B[None, :, :]).reshape(-1, out.shape[1])
    return out


# --------------------------------------------------------------------------- #
# Tucker / HOSVD
# --------------------------------------------------------------------------- #
@dataclass
class TuckerResult:
    core: np.ndarray
    factors: list[np.ndarray]
    ranks: tuple[int, ...]
    error_bound: float  # sqrt(sum_n sum_{i>r_n} sigma_i^(n)^2)


def hosvd(X: np.ndarray, ranks: tuple[int, ...] | None = None) -> TuckerResult:
    """Higher-Order SVD: SVD pe fiecare desfășurare X_(n), trunchiere la `ranks`."""
    N = X.ndim
    if ranks is None:
        ranks = X.shape
    factors, tail = [], 0.0
    for n in range(N):
        U, s, _ = np.linalg.svd(unfold(X, n), full_matrices=False)
        r = int(min(ranks[n], U.shape[1]))
        factors.append(U[:, :r])
        tail += float(np.sum(s[r:] ** 2))
    core = X
    for n, U in enumerate(factors):
        core = mode_product(core, U.T, n)
    return TuckerResult(core, factors, tuple(f.shape[1] for f in factors), float(np.sqrt(tail)))


def tucker_reconstruct(core: np.ndarray, factors: list[np.ndarray]) -> np.ndarray:
    """X_hat = G x_1 U1 x_2 U2 ... x_N UN."""
    X = core
    for n, U in enumerate(factors):
        X = mode_product(X, U, n)
    return X


# --------------------------------------------------------------------------- #
# CP (CANDECOMP/PARAFAC)
# --------------------------------------------------------------------------- #
@dataclass
class CPResult:
    weights: np.ndarray
    factors: list[np.ndarray]
    n_iter: int
    fit: float  # 1 - ||X - X_hat||_F / ||X||_F


def cp_reconstruct(weights: np.ndarray, factors: list[np.ndarray]) -> np.ndarray:
    """X_hat = sum_r lambda_r a_r^(1) o ... o a_r^(N)."""
    shape = tuple(f.shape[0] for f in factors)
    A0 = factors[0] * weights
    X_unf = A0 @ khatri_rao(factors[1:]).T
    return fold(X_unf, 0, shape)


def cp_als(
    X: np.ndarray,
    rank: int,
    max_iter: int = 500,
    tol: float = 1e-10,
    n_restarts: int = 3,
    seed: int | None = 0,
) -> CPResult:
    """CP prin Alternating Least Squares, cu reporniri aleatoare (se păstrează cel mai bun fit)."""
    rng = np.random.default_rng(seed)
    N = X.ndim
    norm_X = np.linalg.norm(X)
    unfolded = [unfold(X, n) for n in range(N)]
    best: CPResult | None = None

    for _ in range(max(1, n_restarts)):
        factors = [rng.standard_normal((X.shape[n], rank)) for n in range(N)]
        weights = np.ones(rank)
        prev_fit = -np.inf
        fit, it = 0.0, 0
        for it in range(1, max_iter + 1):
            for n in range(N):
                others = [factors[j] for j in range(N) if j != n]
                V = np.ones((rank, rank))
                for F in others:
                    V = V * (F.T @ F)
                M = unfolded[n] @ khatri_rao(others)
                A = M @ np.linalg.pinv(V)
                weights = np.linalg.norm(A, axis=0)
                weights[weights == 0] = 1.0
                factors[n] = A / weights
            err = np.linalg.norm(X - cp_reconstruct(weights, factors))
            fit = 1.0 - err / norm_X if norm_X > 0 else 1.0
            if abs(fit - prev_fit) < tol:
                break
            prev_fit = fit
        if best is None or fit > best.fit:
            best = CPResult(weights.copy(), [f.copy() for f in factors], it, float(fit))
    return best


# --------------------------------------------------------------------------- #
# Separare tensorială: X = L + S + E, cu L rang multilinear mic, S rar
# --------------------------------------------------------------------------- #
@dataclass
class TensorSeparationResult:
    L: np.ndarray
    S: np.ndarray
    n_iter: int
    residual: float


def tensor_lowrank_sparse(
    X: np.ndarray,
    ranks: tuple[int, ...],
    lam: float,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> TensorSeparationResult:
    """Minimizare alternată: L <- HOSVD_ranks(X - S);  S <- soft(X - L, lam).

    Păstrează structura 3D+parametri (nu vectorizează voxelii), spre deosebire de RPCA matriceal.
    `lam` este pragul de sparsificare (de ex. 3 * sigma_zgomot).
    """
    S = np.zeros_like(X)
    L = np.zeros_like(X)
    norm_X = np.linalg.norm(X)
    res = np.inf
    it = 0
    for it in range(1, max_iter + 1):
        t = hosvd(X - S, ranks)
        L_new = tucker_reconstruct(t.core, t.factors)
        S_new = soft_threshold(X - L_new, lam)
        delta = np.linalg.norm(L_new - L) + np.linalg.norm(S_new - S)
        L, S = L_new, S_new
        res = np.linalg.norm(X - L - S) / norm_X
        if delta / norm_X < tol:
            break
    return TensorSeparationResult(L, S, it, float(res))
