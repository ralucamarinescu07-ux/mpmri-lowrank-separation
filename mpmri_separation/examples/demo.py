"""Demo pe fantomă sintetică: SVD vs RPCA vs separare tensorială.

Rulare:  python examples/demo.py          (salvează examples/demo_output.png)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mpmri_separation import (
    cp_als,
    cp_reconstruct,
    dice,
    low_rank_approx,
    make_phantom,
    relative_error,
    rpca_pcp,
    support_mask,
    tensor_lowrank_sparse,
    unfold,
)

ph = make_phantom(shape=(24, 24, 12), n_foci=12, noise_std=0.02, seed=0)
shape4 = ph.X.shape
m, p = int(np.prod(shape4[:3])), shape4[3]
X = unfold(ph.X, 3).T  # (voxeli x parametri) = matricizare pe modul parametric
S_true_mat = unfold(ph.S_true, 3).T
L_true_mat = unfold(ph.L_true, 3).T

print(f"Tensor mpMRI: {shape4}  ->  matrice {X.shape}")

# 1) SVD trunchiat (nu separă componenta rară)
Xk = low_rank_approx(X, 2)
print(f"[SVD k=2]   eroare relativă L: {relative_error(Xk, L_true_mat):.3f}")

# 2) RPCA / PCP
r = rpca_pcp(X, tol=1e-6)
S_hat = r.S.reshape(shape4)
mask = support_mask(S_hat, 0.3)
print(f"[RPCA]      rang(L)={r.rank}, iter={r.n_iter}, "
      f"eroare L: {relative_error(r.L, L_true_mat):.3f}, "
      f"Dice(inflamație): {dice(mask, ph.inflammation_mask):.3f}")

# 3) Separare tensorială (Tucker + prag)
t = tensor_lowrank_sparse(ph.X, ranks=(6, 6, 4, 2), lam=0.15)
mask_t = support_mask(t.S, 0.3)
print(f"[Tucker+S]  eroare L: {relative_error(t.L, ph.L_true):.3f}, "
      f"Dice(inflamație): {dice(mask_t, ph.inflammation_mask):.3f}")

# 4) CP pe componenta L (semnături)
cp = cp_als(t.L, rank=2, seed=0)
print(f"[CP R=2 pe L] fit={cp.fit:.4f}; semnături (mod parametric):")
print(np.round(cp.factors[3], 2))

# Vizualizare felie centrală, canalul DCE_early
z, c = shape4[2] // 2, 2
fig, ax = plt.subplots(1, 5, figsize=(16, 3.4))
panels = [
    ("Observat X", ph.X[:, :, z, c]),
    ("L adevărat", ph.L_true[:, :, z, c]),
    ("S adevărat", ph.S_true[:, :, z, c]),
    ("S estimat (Tucker)", t.S[:, :, z, c]),
    ("S estimat (RPCA)", S_hat[:, :, z, c]),
]
for a, (title, img) in zip(ax, panels):
    a.imshow(img, cmap="gray")
    a.set_title(title, fontsize=9)
    a.axis("off")
plt.tight_layout()
out = Path(__file__).with_name("demo_output.png")
plt.savefig(out, dpi=120)
print("Salvat:", out)
