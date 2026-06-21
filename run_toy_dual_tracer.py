"""Run the 2D dual-tracer PET reconstruction demo with Siddon matrix.

This script generates a scenario-1-like phantom, builds a PET-ring sparse
Siddon system matrix, creates synthetic clean and mixed data, reconstructs
reference and dual-tracer images using MLEM, and saves paper-like figures to
the outputs/ directory.

Run from this folder:
    python run_toy_dual_tracer.py
"""

from __future__ import annotations

import os
import time
import numpy as np

from config import CFG
from geometry import make_true_activity
from ratio_maps import make_ratio_maps
from system_matrix import build_siddon_system_matrix, image_to_vector, filter_zero_response_rows, compute_sensitivity_mask
from mlem import (
    mlem_double_sparse,
    mlem_triple_sparse,
    mlem_beta_with_fixed_gamma_sparse,
)
from plotting import (
    plot_geometry,
    plot_true_activity,
    plot_ratio_maps,
    plot_reconstruction_figure9,
    plot_figure10_bars,
    plot_figure11_convergence,
)


def maybe_poisson(data: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Optionally draw Poisson data from a non-negative expectation array."""
    if not CFG.add_poisson_noise:
        return data.copy()
    return rng.poisson(np.maximum(data, 0.0)).astype(float)


def main():
    start = time.time()
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(CFG.random_seed)

    print("[1/9] Building scenario-1-like geometry and true activity maps...")
    lambda_beta_true, lambda_gamma_true, masks = make_true_activity(CFG)

    print("[2/9] Building eta, alpha_gamma, eta_tilde, and correction maps...")
    eta, alpha_gamma, eta_tilde, correction = make_ratio_maps(CFG)

    print("[3/9] Building PET-ring Siddon sparse system matrix...")
    C_raw, lor_geom_raw = build_siddon_system_matrix(CFG)

    raw_row_sum = np.asarray(C_raw.sum(axis=1)).ravel()
    raw_zero_rows = int(np.sum(raw_row_sum == 0.0))

    C, lor_geom, valid_rows = filter_zero_response_rows(C_raw, lor_geom_raw)
    sensitivity, active_pixel_mask = compute_sensitivity_mask(C)

    zero_rows_after = int(np.sum(np.asarray(C.sum(axis=1)).ravel() == 0.0))
    zero_sensitivity_pixels = int(np.sum(~active_pixel_mask))
    active_pixels = int(np.sum(active_pixel_mask))
    min_nonzero_sensitivity = float(np.min(sensitivity[active_pixel_mask]))

    density = C.nnz / (C.shape[0] * C.shape[1])
    print(f"      Raw C shape = {C_raw.shape}, zero rows before filtering = {raw_zero_rows}")
    print(f"      Filtered C shape = {C.shape}, nnz = {C.nnz}, density = {density:.3e}")
    print(f"      Zero rows after filtering = {zero_rows_after}")
    print(f"      Active pixels = {active_pixels}, zero-sensitivity pixels = {zero_sensitivity_pixels}")

    beta_true_vec = image_to_vector(lambda_beta_true)
    gamma_true_vec = image_to_vector(lambda_gamma_true)
    eta_tilde_vec = image_to_vector(eta_tilde)

    print("[4/9] Generating synthetic projection data with the Siddon matrix...")
    # Reference clean isotope-specific double data.
    b_beta_clean_hat = np.asarray(C @ beta_true_vec).ravel()
    b_gamma_clean_hat = np.asarray(C @ gamma_true_vec).ravel()

    # Dual-tracer data: total double and triple.
    b_total_double_hat = np.asarray(C @ (beta_true_vec + gamma_true_vec)).ravel()
    b_triple_hat = np.asarray(C @ (eta_tilde_vec * gamma_true_vec)).ravel()

    b_beta_clean = maybe_poisson(b_beta_clean_hat, rng)
    b_gamma_clean = maybe_poisson(b_gamma_clean_hat, rng)
    b_total_double = maybe_poisson(b_total_double_hat, rng)
    b_triple = maybe_poisson(b_triple_hat, rng)

    # Store every iteration for convergence curves. Plotting functions still
    # use paper-style selected iterations for Figure 9 and Figure 10.
    all_iterations = tuple(range(1, CFG.n_iterations + 1))
    if CFG.gamma_fixed_iteration > CFG.n_iterations:
        raise ValueError("gamma_fixed_iteration cannot exceed n_iterations.")

    print("[5/9] Reconstructing clean-data reference images...")
    beta_ref_final, beta_ref_iters = mlem_double_sparse(
        b_beta_clean,
        C=C,
        n_iterations=CFG.n_iterations,
        save_iterations=all_iterations,
        initial_value=CFG.reference_initial_value,
        cfg=CFG,
    )
    gamma_ref_final, gamma_ref_iters = mlem_double_sparse(
        b_gamma_clean,
        C=C,
        n_iterations=CFG.n_iterations,
        save_iterations=all_iterations,
        initial_value=CFG.reference_initial_value,
        cfg=CFG,
    )

    print("[6/9] Reconstructing 44Sc-like image from triple data...")
    gamma_dt_final, gamma_dt_iters = mlem_triple_sparse(
        b_triple,
        C=C,
        eta_tilde=eta_tilde,
        n_iterations=CFG.n_iterations,
        save_iterations=all_iterations,
        initial_value=CFG.gamma_dt_initial_value,
        cfg=CFG,
    )

    print("[7/9] Reconstructing 18F-like image from total double data with fixed 44Sc estimate...")
    gamma_fixed_image = gamma_dt_iters.get(CFG.gamma_fixed_iteration, gamma_dt_final)
    print(f"      Using gamma DT image from iteration {CFG.gamma_fixed_iteration} as the fixed component.")
    beta_dt_final, beta_dt_iters = mlem_beta_with_fixed_gamma_sparse(
        b_total_double,
        C=C,
        fixed_gamma_image=gamma_fixed_image,
        n_iterations=CFG.n_iterations,
        save_iterations=all_iterations,
        initial_value=CFG.beta_dt_initial_value,
        cfg=CFG,
    )

    print("[8/9] Saving figures...")
    plot_geometry(masks, output_dir=output_dir)
    plot_true_activity(lambda_beta_true, lambda_gamma_true, output_dir=output_dir)
    plot_ratio_maps(eta, eta_tilde, correction, output_dir=output_dir)
    plot_reconstruction_figure9(
        beta_ref_iters[CFG.n_iterations],
        gamma_ref_iters[CFG.n_iterations],
        beta_dt_iters,
        gamma_dt_iters,
        output_dir=output_dir,
    )
    plot_figure10_bars(
        beta_ref_iters,
        beta_dt_iters,
        gamma_ref_iters,
        gamma_dt_iters,
        masks,
        output_dir=output_dir,
    )
    plot_figure11_convergence(
        beta_ref_iters,
        beta_dt_iters,
        gamma_ref_iters,
        gamma_dt_iters,
        masks,
        output_dir=output_dir,
    )

    print("[9/9] Saving arrays and diagnostics...")
    np.savez_compressed(
        os.path.join(output_dir, "siddon_model_results.npz"),
        lambda_beta_true=lambda_beta_true,
        lambda_gamma_true=lambda_gamma_true,
        eta=eta,
        alpha_gamma=alpha_gamma,
        eta_tilde=eta_tilde,
        correction=correction,
        b_beta_clean=b_beta_clean,
        b_gamma_clean=b_gamma_clean,
        b_total_double=b_total_double,
        b_triple=b_triple,
        beta_ref_final=beta_ref_final,
        gamma_ref_final=gamma_ref_final,
        beta_dt_final=beta_dt_final,
        gamma_dt_final=gamma_dt_final,
        C_shape=np.asarray(C.shape),
        C_nnz=np.asarray(C.nnz),
        active_pixel_mask=active_pixel_mask.reshape(CFG.N, CFG.N),
        sensitivity=sensitivity.reshape(CFG.N, CFG.N),
        valid_lor_rows=valid_rows,
        lor_pairs=lor_geom.lor_pairs,
        detector_positions=lor_geom.detector_positions,
    )

    from evaluation import trimmed_mean_in_mask
    with open(os.path.join(output_dir, "diagnostics.txt"), "w", encoding="utf-8") as f:
        f.write("Dual-tracer 2D Siddon sparse-matrix diagnostics\n")
        f.write(f"Raw C shape = {C_raw.shape}\n")
        f.write(f"Raw zero-response LOR rows = {raw_zero_rows}\n")
        f.write(f"Filtered C shape = {C.shape}\n")
        f.write(f"Filtered C nnz = {C.nnz}\n")
        f.write(f"Filtered C density = {density:.6e}\n")
        f.write(f"Zero rows after filtering = {zero_rows_after}\n")
        f.write(f"Active reconstruction pixels = {active_pixels}\n")
        f.write(f"Zero-sensitivity pixels fixed to zero = {zero_sensitivity_pixels}\n")
        f.write(f"Minimum non-zero sensitivity = {min_nonzero_sensitivity:.6e}\n")
        f.write(f"n_detectors = {CFG.n_detectors}\n")
        f.write(f"max_detector_offset = {CFG.max_detector_offset}\n")
        f.write(f"gamma_fixed_iteration = {CFG.gamma_fixed_iteration}\n")
        f.write(f"n_iterations = {CFG.n_iterations}\n")
        f.write(f"reference_initial_value = {CFG.reference_initial_value:.3e}\n")
        f.write(f"gamma_dt_initial_value = {CFG.gamma_dt_initial_value:.3e}\n")
        f.write(f"beta_dt_initial_value = {CFG.beta_dt_initial_value:.3e}\n\n")
        for it in CFG.save_iterations:
            if it not in beta_dt_iters:
                continue
            f.write(f"Iteration {it}:\n")
            f.write(f"  beta_ref_inner = {trimmed_mean_in_mask(beta_ref_iters[it], masks['inner_mask']):.6e}\n")
            f.write(f"  beta_dt_inner  = {trimmed_mean_in_mask(beta_dt_iters[it], masks['inner_mask']):.6e}\n")
            f.write(f"  gamma_ref_inner = {trimmed_mean_in_mask(gamma_ref_iters[it], masks['inner_mask']):.6e}\n")
            f.write(f"  gamma_dt_inner  = {trimmed_mean_in_mask(gamma_dt_iters[it], masks['inner_mask']):.6e}\n")
            f.write(f"  gamma_ref_outer = {trimmed_mean_in_mask(gamma_ref_iters[it], masks['gamma_only_mask']):.6e}\n")
            f.write(f"  gamma_dt_outer  = {trimmed_mean_in_mask(gamma_dt_iters[it], masks['gamma_only_mask']):.6e}\n")
            f.write(f"  beta_dt_gamma_only = {trimmed_mean_in_mask(beta_dt_iters[it], masks['gamma_only_mask']):.6e}\n")

    elapsed = time.time() - start
    print(f"Done. Outputs saved to: {output_dir}/")
    print(f"Elapsed time: {elapsed:.1f} s")


if __name__ == "__main__":
    main()
