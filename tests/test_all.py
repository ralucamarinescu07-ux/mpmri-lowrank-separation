import numpy as np
import pytest

from mpmri_separation import (
    cp_als,
    cp_reconstruct,
    dice,
    eckart_young_errors,
    fold,
    hosvd,
    khatri_rao,
    low_rank_approx,
    make_phantom,
    mode_product,
    relative_error,
    rpca_pcp,
    select_rank_by_energy,
    support_mask,
    tensor_lowrank_sparse,
    tucker_reconstruct,
    unfold,
)


@pytest.fixture
def rng():
    return np.random.default_rng(1)


# ------------------------- SVD ------------------------- #
def test_eckart_young(rng):
    X = rng.standard_normal((40, 6))
    s = np.linalg.svd(X, compute_uv=False)
    for k in range(1, 6):
        Xk = low_rank_approx(X, k)
        fro, spec = eckart_young_errors(s, k)
        assert np.isclose(np.linalg.norm(X - Xk), fro)
        assert np.isclose(np.linalg.norm(X - Xk, 2), spec)
        # nicio altă matrice de rang k nu face mai bine (probă aleatoare)
        B = rng.standard_normal((40, k)) @ rng.standard_normal((k, 6))
        assert np.linalg.norm(X - B) >= fro - 1e-9


def test_select_rank():
    assert select_rank_by_energy(np.array([10.0, 1.0, 0.1]), 0.95) == 1


# ------------------------- operații tensoriale ------------------------- #
def test_unfold_fold_roundtrip(rng):
    X = rng.standard_normal((3, 4, 5, 2))
    for n in range(4):
        assert np.allclose(fold(unfold(X, n), n, X.shape), X)


def test_mode_product_definition(rng):
    X = rng.standard_normal((3, 4, 5))
    A = rng.standard_normal((7, 4))
    Y = mode_product(X, A, 1)
    assert Y.shape == (3, 7, 5)
    assert np.allclose(unfold(Y, 1), A @ unfold(X, 1))


# ------------------------- Tucker / HOSVD ------------------------- #
def test_hosvd_exact_full_rank(rng):
    X = rng.standard_normal((4, 5, 6))
    t = hosvd(X)
    assert np.allclose(tucker_reconstruct(t.core, t.factors), X)


def test_hosvd_error_bound(rng):
    X = rng.standard_normal((8, 9, 10))
    t = hosvd(X, (3, 3, 3))
    err = np.linalg.norm(X - tucker_reconstruct(t.core, t.factors))
    assert err <= t.error_bound + 1e-9


# ------------------------- CP ------------------------- #
def test_khatri_rao_shape(rng):
    A, B = rng.standard_normal((3, 2)), rng.standard_normal((4, 2))
    assert khatri_rao([A, B]).shape == (12, 2)


def test_cp_recovers_rank3(rng):
    factors = [rng.standard_normal((n, 3)) for n in (6, 7, 8)]
    X = cp_reconstruct(np.ones(3), factors)
    res = cp_als(X, rank=3, n_restarts=5, seed=0)
    assert res.fit > 1 - 1e-6
    assert relative_error(cp_reconstruct(res.weights, res.factors), X) < 1e-6


# ------------------------- RPCA ------------------------- #
def test_rpca_recovers_lowrank_plus_sparse(rng):
    m, p, r = 200, 60, 3
    L = rng.standard_normal((m, r)) @ rng.standard_normal((r, p))
    S = np.zeros((m, p))
    idx = rng.random((m, p)) < 0.03
    S[idx] = rng.choice([-1, 1], idx.sum()) * 10
    res = rpca_pcp(L + S)
    assert res.converged
    assert relative_error(res.L, L) < 1e-3
    assert res.rank == r


# ------------------------- pipeline pe fantomă ------------------------- #
def test_phantom_tensor_separation():
    ph = make_phantom(seed=0)
    t = tensor_lowrank_sparse(ph.X, ranks=(6, 6, 4, 2), lam=0.15)
    assert relative_error(t.L, ph.L_true) < 0.1
    assert dice(support_mask(t.S, 0.3), ph.inflammation_mask) > 0.8
