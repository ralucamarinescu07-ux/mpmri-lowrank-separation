"""Generator de fantomă mpMRI sintetică (DOAR pentru validarea algoritmilor, NU date clinice).

Tensor X in R^{I1 x I2 x I3 x I4}, canalele: [T2W, ADC, DCE_timpuriu, DCE_tardiv].
  L = fundal glandular neted + nodul BPH/Ca coerent spațial (semnătură multiparametrică proprie)
  S = focare inflamatorii rare, de amplitudine mare, cu altă semnătură
  E = zgomot gaussian
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CHANNELS = ["T2W", "ADC", "DCE_early", "DCE_late"]

SIG_BACKGROUND = np.array([1.0, 1.0, 0.6, 0.7])
SIG_NODULE = np.array([0.35, 0.30, 1.2, 0.9])      # T2 scăzut, ADC scăzut, wash-in
SIG_INFLAMMATION = np.array([0.5, -0.9, 0.8, 1.3])  # semnătură distinctă, fără structură de rang


@dataclass
class Phantom:
    X: np.ndarray
    L_true: np.ndarray
    S_true: np.ndarray
    E_true: np.ndarray
    nodule_mask: np.ndarray
    inflammation_mask: np.ndarray


def _gaussian_blob(shape, center, radius):
    grids = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    d2 = sum(((g - c) / r) ** 2 for g, c, r in zip(grids, center, radius))
    return np.exp(-d2)


def make_phantom(
    shape: tuple[int, int, int] = (24, 24, 12),
    n_foci: int = 12,
    noise_std: float = 0.02,
    seed: int = 0,
) -> Phantom:
    rng = np.random.default_rng(seed)
    gland = _gaussian_blob(shape, [s / 2 for s in shape], [s * 0.7 for s in shape])
    nodule = _gaussian_blob(shape, [shape[0] * 0.35, shape[1] * 0.6, shape[2] * 0.5],
                            [shape[0] * 0.12, shape[1] * 0.12, shape[2] * 0.2])
    nodule_mask = nodule > 0.5

    L = (gland[..., None] * SIG_BACKGROUND + nodule[..., None] * SIG_NODULE)

    infl_mask = np.zeros(shape, dtype=bool)
    flat = rng.choice(np.prod(shape), size=n_foci, replace=False)
    infl_mask.reshape(-1)[flat] = True
    infl_mask &= ~nodule_mask
    amp = rng.uniform(0.8, 1.2, size=shape)
    S = (infl_mask * amp)[..., None] * SIG_INFLAMMATION

    E = noise_std * rng.standard_normal(L.shape)
    return Phantom(L + S + E, L, S, E, nodule_mask, infl_mask)
