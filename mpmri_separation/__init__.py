"""Separarea componentelor în mpMRI prin SVD, RPCA și metode tensoriale."""
from .metrics import dice, relative_error, support_mask
from .rpca import RPCAResult, rpca_pcp, singular_value_threshold, soft_threshold
from .svd import (
    eckart_young_errors,
    low_rank_approx,
    select_rank_by_energy,
    truncated_svd,
)
from .synthetic import CHANNELS, Phantom, make_phantom
from .tensor import (
    cp_als,
    cp_reconstruct,
    fold,
    hosvd,
    khatri_rao,
    mode_product,
    tensor_lowrank_sparse,
    tucker_reconstruct,
    unfold,
)

__version__ = "0.1.0"
