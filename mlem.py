"""Mask-based ML-EM reconstruction routines.

The update is evaluated only on pixels with non-zero system sensitivity.
Pixels that are not seen by any LOR are fixed to zero. This avoids using an
artificial small denominator as part of the reconstruction algorithm.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from config import CFG
from system_matrix import image_to_vector, vector_to_image


def _store_iteration(store: dict, iteration: int, vector: np.ndarray, save_iterations, cfg=CFG):
    """Store selected iterations as 2D image copies."""
    if iteration in save_iterations:
        store[iteration] = vector_to_image(vector.copy(), cfg)


def _positive_initial_vector(C: csr_matrix, sensitivity: np.ndarray, initial_value: float) -> tuple[np.ndarray, np.ndarray]:
    """Create a positive initial image only on non-zero-sensitivity pixels."""
    active_mask = sensitivity > 0.0
    lam = np.zeros(C.shape[1], dtype=float)
    lam[active_mask] = float(initial_value)
    if not np.any(active_mask):
        raise ValueError("No active pixels with non-zero sensitivity were found.")
    return lam, active_mask


def _safe_ratio_without_epsilon(measured: np.ndarray, estimated: np.ndarray) -> np.ndarray:
    """Compute measured / estimated without adding an epsilon.

    Rules:
    - if estimated > 0, use measured / estimated;
    - if estimated == 0 and measured == 0, set the ratio to 0 because this LOR
      carries no correction at this iteration;
    - if estimated == 0 and measured > 0, raise an error because the support or
      initialization is inconsistent.

    This avoids an artificial large ratio b/epsilon while still keeping the
    calculation well defined for zero-count LORs.
    """
    ratio = np.zeros_like(measured, dtype=float)

    positive = estimated > 0.0
    ratio[positive] = measured[positive] / estimated[positive]

    bad = (~positive) & (measured > 0.0)
    if np.any(bad):
        n_bad = int(np.sum(bad))
        raise ValueError(
            f"Estimated projection is zero for {n_bad} LORs with positive measured data. "
            "Check zero-response LOR filtering and positive initialization."
        )

    return ratio


def mlem_double_sparse(
    measured: np.ndarray,
    C: csr_matrix,
    n_iterations: int = CFG.n_iterations,
    save_iterations=CFG.save_iterations,
    initial_value: float = 1.0,
    cfg=CFG,
):
    """Conventional MLEM for double-event data using b = C lambda.

    The update is applied only to pixels with S_j = sum_i C_ij > 0.
    Zero-sensitivity pixels remain fixed at zero.
    """
    sensitivity = np.asarray(C.T @ np.ones(C.shape[0], dtype=float)).ravel()
    lam, active_mask = _positive_initial_vector(C, sensitivity, initial_value)

    stored = {}
    for it in range(1, n_iterations + 1):
        estimated = np.asarray(C @ lam).ravel()
        ratio = _safe_ratio_without_epsilon(measured, estimated)
        back = np.asarray(C.T @ ratio).ravel()

        update = np.zeros_like(lam)
        update[active_mask] = back[active_mask] / sensitivity[active_mask]
        lam[active_mask] *= update[active_mask]
        lam[~active_mask] = 0.0

        # If measured data are exactly zero along all LORs through a pixel,
        # ML-EM may drive it to zero. That is valid; it simply leaves the
        # reconstruction support after the data correction.
        lam = np.nan_to_num(lam, nan=0.0, posinf=0.0, neginf=0.0)
        lam = np.maximum(lam, 0.0)
        _store_iteration(stored, it, lam, save_iterations, cfg=cfg)

    return vector_to_image(lam, cfg), stored


def mlem_triple_sparse(
    measured_triple: np.ndarray,
    C: csr_matrix,
    eta_tilde: np.ndarray,
    n_iterations: int = CFG.n_iterations,
    save_iterations=CFG.save_iterations,
    initial_value: float = 1.0,
    cfg=CFG,
):
    """MLEM for triple-event data using b_gamma = C(eta_tilde * lambda_gamma).

    The forward projection contains eta_tilde. The update uses the simplified
    paper-style form in which eta_tilde_j cancels from numerator and sensitivity:

        lambda_j^{new} = lambda_j * [C^T(b / C(eta_tilde*lambda))]_j / [C^T 1]_j

    on pixels with non-zero sensitivity.
    """
    eta_vec = image_to_vector(eta_tilde)
    sensitivity = np.asarray(C.T @ np.ones(C.shape[0], dtype=float)).ravel()
    lam, active_mask = _positive_initial_vector(C, sensitivity, initial_value)

    # Triple reconstruction is only meaningful where eta_tilde is positive.
    # In this model eta_tilde is positive everywhere, but keep the check clear.
    active_mask = active_mask & (eta_vec > 0.0)
    lam[~active_mask] = 0.0

    stored = {}
    for it in range(1, n_iterations + 1):
        estimated = np.asarray(C @ (eta_vec * lam)).ravel()
        ratio = _safe_ratio_without_epsilon(measured_triple, estimated)
        back = np.asarray(C.T @ ratio).ravel()

        update = np.zeros_like(lam)
        update[active_mask] = back[active_mask] / sensitivity[active_mask]
        lam[active_mask] *= update[active_mask]
        lam[~active_mask] = 0.0

        lam = np.nan_to_num(lam, nan=0.0, posinf=0.0, neginf=0.0)
        lam = np.maximum(lam, 0.0)
        _store_iteration(stored, it, lam, save_iterations, cfg=cfg)

    return vector_to_image(lam, cfg), stored


def mlem_beta_with_fixed_gamma_sparse(
    measured_total_double: np.ndarray,
    C: csr_matrix,
    fixed_gamma_image: np.ndarray,
    n_iterations: int = CFG.n_iterations,
    save_iterations=CFG.save_iterations,
    initial_value: float = 1.0,
    cfg=CFG,
):
    """MLEM update for beta image with fixed gamma contribution.

    The total double data are modeled as

        b_D = C(lambda_beta + lambda_gamma_fixed).

    The fixed gamma image is included in the forward projection, while only
    lambda_beta is updated.
    """
    gamma_vec = image_to_vector(fixed_gamma_image)
    sensitivity = np.asarray(C.T @ np.ones(C.shape[0], dtype=float)).ravel()
    beta, active_mask = _positive_initial_vector(C, sensitivity, initial_value)

    fixed_gamma_forward = np.asarray(C @ gamma_vec).ravel()

    stored = {}
    for it in range(1, n_iterations + 1):
        estimated = np.asarray(C @ beta).ravel() + fixed_gamma_forward
        ratio = _safe_ratio_without_epsilon(measured_total_double, estimated)
        back = np.asarray(C.T @ ratio).ravel()

        update = np.zeros_like(beta)
        update[active_mask] = back[active_mask] / sensitivity[active_mask]
        beta[active_mask] *= update[active_mask]
        beta[~active_mask] = 0.0

        beta = np.nan_to_num(beta, nan=0.0, posinf=0.0, neginf=0.0)
        beta = np.maximum(beta, 0.0)
        _store_iteration(stored, it, beta, save_iterations, cfg=cfg)

    return vector_to_image(beta, cfg), stored
