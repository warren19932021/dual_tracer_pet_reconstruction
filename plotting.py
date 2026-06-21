"""Plotting functions for paper-like toy model figures."""

from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from config import CFG
from evaluation import trimmed_mean_in_mask


def _ensure_outputs(output_dir: str):
    os.makedirs(output_dir, exist_ok=True)


def _imshow_with_colorbar(ax, image, title=None, vmin=None, vmax=None, cmap="viridis"):
    im = ax.imshow(image, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    if title:
        ax.set_title(title, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return im


def _display_image(image, sigma=CFG.smooth_sigma_for_display):
    """Return a lightly smoothed image for visualization only."""
    if sigma is None or sigma <= 0:
        return image
    return gaussian_filter(image, sigma=sigma)


def plot_geometry(masks, output_dir="outputs"):
    """Create a clean paper-style schematic geometry plot.

    The goal of this plot is explanatory rather than quantitative. A white
    background and external labels with arrows are used so that the geometry
    remains readable when inserted into a report or presentation.
    """
    _ensure_outputs(output_dir)
    X, Y = masks["X"], masks["Y"]
    obj = masks["object_mask"]
    gamma = masks["gamma_mask"]
    inner = masks["inner_mask"]

    # Categorical image: air/background=0, water=1, 44Sc-only/both source=2,
    # inner overlap=3. The source areas are intentionally shown as schematic
    # regions, not as reconstructed activity images.
    geom = np.zeros_like(X, dtype=float)
    geom[obj] = 1
    geom[gamma] = 2
    geom[inner] = 3

    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["white", "0.70", "0.45", "white"])

    fig, ax = plt.subplots(figsize=(7.0, 5.8))
    ax.imshow(geom, origin="lower", cmap=cmap, vmin=0, vmax=3)
    ax.contour(obj, levels=[0.5], colors="black", linewidths=2.0)
    ax.contour(gamma, levels=[0.5], colors="black", linewidths=1.7)
    ax.contour(inner, levels=[0.5], colors="black", linewidths=1.7)

    # Keep a clean rectangular field of view.
    ax.set_xlim(0, CFG.N - 1)
    ax.set_ylim(0, CFG.N - 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.5)

    # External labels with arrows make the figure readable even when printed.
    arrow = dict(arrowstyle="->", lw=1.5, color="black", shrinkA=0, shrinkB=4)
    ax.annotate("Water phantom", xy=(CFG.N * 0.50, CFG.N * 0.79),
                xytext=(CFG.N * 0.08, CFG.N * 0.93),
                fontsize=11, ha="left", va="center", arrowprops=arrow)
    ax.annotate(r"$^{44}$Sc", xy=(CFG.N * 0.70, CFG.N * 0.53),
                xytext=(CFG.N * 0.87, CFG.N * 0.72),
                fontsize=12, ha="left", va="center", arrowprops=arrow)
    ax.annotate(r"$^{18}$F and $^{44}$Sc", xy=(CFG.N * 0.50, CFG.N * 0.50),
                xytext=(CFG.N * 0.08, CFG.N * 0.18),
                fontsize=12, ha="left", va="center", arrowprops=arrow)
    ax.text(CFG.N * 0.86, CFG.N * 0.10, "Air", fontsize=11, ha="center", va="center")

    ax.set_title("Scenario-1 phantom geometry", fontsize=14, weight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "figure4_like_geometry.png"), dpi=240)
    plt.close(fig)

def plot_true_activity(lambda_beta_true, lambda_gamma_true, output_dir="outputs"):
    """Plot true toy activity maps."""
    _ensure_outputs(output_dir)
    vmax = max(lambda_beta_true.max(), lambda_gamma_true.max())
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    _imshow_with_colorbar(axes[0], lambda_beta_true, r"True $\lambda_\beta$ ($^{18}$F-like)", vmin=0, vmax=vmax)
    _imshow_with_colorbar(axes[1], lambda_gamma_true, r"True $\lambda_\gamma$ ($^{44}$Sc-like)", vmin=0, vmax=vmax)
    fig.suptitle("Activity distributions used for synthetic data generation", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "true_activity_maps.png"), dpi=220)
    plt.close(fig)


def plot_ratio_maps(eta, eta_tilde, correction, output_dir="outputs"):
    """Plot a Figure-6-like 1 x 3 layout for one scenario."""
    _ensure_outputs(output_dir)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    _imshow_with_colorbar(axes[0], eta, r"FOV-only ratio $\eta$", vmin=0, vmax=0.12)
    _imshow_with_colorbar(axes[1], eta_tilde, r"Corrected ratio $\tilde{\eta}$", vmin=0, vmax=0.12)
    _imshow_with_colorbar(axes[2], correction, r"Correction factor $\eta/\tilde{\eta}$", vmin=1.0, vmax=1.65)
    fig.suptitle("Triple-to-double ratio maps", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "figure6_like_ratio_maps.png"), dpi=220)
    plt.close(fig)


def plot_reconstruction_figure9(beta_ref, gamma_ref, beta_dt_iters, gamma_dt_iters, output_dir="outputs"):
    """Plot a Figure-9-like 2 x 6 reconstruction comparison.

    The first column shows the reference image. The remaining columns show
    selected dual-tracer iterations chosen for compact presentation.
    """
    _ensure_outputs(output_dir)
    selected_iters = list(CFG.save_iterations)
    cols = ["GT image"] + [f"Iteration {it}" for it in selected_iters]
    beta_imgs = [beta_ref] + [beta_dt_iters[it] for it in selected_iters]
    gamma_imgs = [gamma_ref] + [gamma_dt_iters[it] for it in selected_iters]
    vmax_beta = max(np.max(img) for img in beta_imgs)
    vmax_gamma = max(np.max(img) for img in gamma_imgs)

    fig, axes = plt.subplots(2, len(cols), figsize=(3.2 * len(cols), 6.4))
    for c, title in enumerate(cols):
        axes[0, c].set_title(title, fontsize=11, weight="bold")

    for c, img in enumerate(beta_imgs):
        _imshow_with_colorbar(
            axes[0, c], _display_image(img), None, vmin=0, vmax=vmax_beta
        )
        if c == 0:
            axes[0, c].text(5, CFG.N - 12, r"$\beta$-emitter", color="yellow", fontsize=11, weight="bold")

    for c, img in enumerate(gamma_imgs):
        _imshow_with_colorbar(
            axes[1, c], _display_image(img), None, vmin=0, vmax=vmax_gamma
        )
        if c == 0:
            axes[1, c].text(5, CFG.N - 12, r"$\beta$-$\gamma$-emitter", color="yellow", fontsize=11, weight="bold")

    fig.suptitle("Reconstructed activity images", fontsize=15, weight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "figure9_like_reconstruction.png"), dpi=220)
    plt.close(fig)


def _bar_positions(n_groups, n_bars):
    x = np.arange(n_groups)
    width = 0.8 / n_bars
    offsets = (np.arange(n_bars) - (n_bars - 1) / 2) * width
    return x, width, offsets


def plot_figure10_bars(beta_ref_iters, beta_dt_iters, gamma_ref_iters, gamma_dt_iters, masks, output_dir="outputs"):
    """Plot Figure-10-like VOI mean intensity bar plots."""
    _ensure_outputs(output_dir)
    iters = list(CFG.save_iterations)
    labels = [f"It{it}" for it in iters]
    inner = masks["inner_mask"]
    gamma_only = masks["gamma_only_mask"]

    # Beta panel: inner disk only.
    beta_ref_vals = [trimmed_mean_in_mask(beta_ref_iters[it], inner) for it in iters]
    beta_dt_vals = [trimmed_mean_in_mask(beta_dt_iters[it], inner) for it in iters]

    # Gamma panel: show both overlap region and gamma-only ring.
    gamma_ref_inner = [trimmed_mean_in_mask(gamma_ref_iters[it], inner) for it in iters]
    gamma_dt_inner = [trimmed_mean_in_mask(gamma_dt_iters[it], inner) for it in iters]
    gamma_ref_outer = [trimmed_mean_in_mask(gamma_ref_iters[it], gamma_only) for it in iters]
    gamma_dt_outer = [trimmed_mean_in_mask(gamma_dt_iters[it], gamma_only) for it in iters]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    x, width, offsets = _bar_positions(len(iters), 2)
    axes[0].bar(x + offsets[0], beta_ref_vals, width, label="GT-VOI1")
    axes[0].bar(x + offsets[1], beta_dt_vals, width, label="DT-VOI1")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_title(r"Mean intensity - Scenario 1 - $\beta$ emitter")
    axes[0].set_ylabel("Mean intensity")
    axes[0].legend(fontsize=8)

    x, width, offsets = _bar_positions(len(iters), 4)
    axes[1].bar(x + offsets[0], gamma_ref_inner, width, label="GT-VOI1")
    axes[1].bar(x + offsets[1], gamma_dt_inner, width, label="DT-VOI1")
    axes[1].bar(x + offsets[2], gamma_ref_outer, width, label="GT-VOI2")
    axes[1].bar(x + offsets[3], gamma_dt_outer, width, label="DT-VOI2")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_title(r"Mean intensity - Scenario 1 - $\beta$-$\gamma$ emitter")
    axes[1].set_ylabel("Mean intensity")
    axes[1].legend(fontsize=8)

    fig.suptitle("Comparison of VOI mean intensity values", fontsize=15, weight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "figure10_like_voi_bars.png"), dpi=220)
    plt.close(fig)


def plot_figure11_convergence(beta_ref_iters, beta_dt_iters, gamma_ref_iters, gamma_dt_iters, masks, output_dir="outputs"):
    """Plot a paper-style Figure-11 upper-row analogue for scenario 1.

    The original paper shows three convergence panels for scenario 1 in the
    upper row of Figure 11. This function reproduces that layout for the
    simplified scenario-1 phantom:

    1. beta-gamma emitter image: mean intensity in a VOI containing 44Sc;
    2. beta emitter image: mean intensity in the 18F-containing VOI;
    3. residual beta intensity in the region that contains only 44Sc.

    Quantitative values are computed from unsmoothed images using the
    1--99 percentile trimmed mean, consistent with the paper-style analysis.
    """
    _ensure_outputs(output_dir)
    iters = sorted(beta_dt_iters.keys())
    inner = masks["inner_mask"]
    gamma_only = masks["gamma_only_mask"]
    gamma_source = masks["gamma_mask"]

    # Left panel: 44Sc image convergence over the whole beta-gamma-emitter source region.
    # This is the scenario-1 analogue of the left panel in the upper row of Figure 11.
    gamma_ref_vals = [trimmed_mean_in_mask(gamma_ref_iters[it], gamma_source) for it in iters]
    gamma_dt_vals = [trimmed_mean_in_mask(gamma_dt_iters[it], gamma_source) for it in iters]

    # Middle panel: 18F image convergence in the inner disk that contains the beta emitter.
    beta_ref_vals = [trimmed_mean_in_mask(beta_ref_iters[it], inner) for it in iters]
    beta_dt_vals = [trimmed_mean_in_mask(beta_dt_iters[it], inner) for it in iters]

    # Right panel: beta residual in the 44Sc-only ring, normalized by the reference 44Sc
    # intensity in that same region. This is a cross-talk metric, not a raw intensity.
    denom = trimmed_mean_in_mask(gamma_ref_iters[max(iters)], gamma_only)
    denom = max(denom, CFG.numerical_tolerance)
    residual = [100.0 * trimmed_mean_in_mask(beta_dt_iters[it], gamma_only) / denom for it in iters]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    axes[0].plot(iters, gamma_dt_vals, label="DT-VOI1", linewidth=1.8)
    axes[0].plot(iters, gamma_ref_vals, label="GT-VOI1", linewidth=1.8)
    axes[0].set_title(r"Convergence $\beta$-$\gamma$-emitter")
    axes[0].set_xlabel("Nr. iterations")
    axes[0].set_ylabel("Mean intensity value in VOI")
    axes[0].legend(fontsize=8)

    axes[1].plot(iters, beta_dt_vals, label="DT-VOI1", linewidth=1.8)
    axes[1].plot(iters, beta_ref_vals, label="GT-VOI1", linewidth=1.8)
    axes[1].set_title(r"Convergence $\beta$-emitter")
    axes[1].set_xlabel("Nr. iterations")
    axes[1].set_ylabel("Mean intensity value in VOI")
    axes[1].legend(fontsize=8)

    axes[2].plot(iters, residual, label="DT-VOI2", linewidth=1.8)
    axes[2].set_title(r"Convergence $\beta$-emitter - Regions with only $\beta$-$\gamma$ emitter")
    axes[2].set_xlabel("Nr. iterations")
    axes[2].set_ylabel("Mean residual intensity in %")
    axes[2].legend(fontsize=8)

    for ax in axes:
        ax.grid(False)

    fig.suptitle("Convergence of the reconstruction algorithm", fontsize=15, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    fig.savefig(os.path.join(output_dir, "figure11_like_convergence.png"), dpi=220)
    plt.close(fig)
