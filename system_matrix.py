"""PET-ring LOR generation and Siddon sparse system matrix.

This module replaces the earlier Radon-transform toy projector with a more
paper-like PET geometry:

    voxel image -> PET ring lines of response -> sparse system matrix C.

For every LOR, a Siddon-style ray tracing calculation determines which image
pixels are crossed by the line and how long the line segment inside each pixel
is. These lengths are used as the system-matrix elements c_ij.

The implementation is intentionally 2D and lightweight. It is not a full
3D scanner simulation, but it is much closer to the paper's "system matrix
calculated using the Siddon algorithm" logic than a parallel-beam Radon model.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.sparse import csr_matrix
from config import CFG


@dataclass(frozen=True)
class LORGeometry:
    """Container for detector positions and LOR endpoint indices."""
    detector_positions: np.ndarray   # shape: (n_detectors, 2)
    lor_pairs: np.ndarray            # shape: (n_lors, 2)


def make_detector_ring(cfg=CFG) -> np.ndarray:
    """Return detector point coordinates on a 2D circular PET ring."""
    angles = np.linspace(0.0, 2.0 * np.pi, cfg.n_detectors, endpoint=False)
    x = cfg.detector_radius * np.cos(angles)
    y = cfg.detector_radius * np.sin(angles)
    return np.column_stack([x, y])


def make_lor_pairs(cfg=CFG) -> np.ndarray:
    """Create PET-like LOR detector pairs.

    We connect each detector in the first half of the ring to a range of
    nearly opposite detectors. This avoids exact duplicate LORs while still
    creating many different chords through the FOV.
    """
    if cfg.n_detectors % 2 != 0:
        raise ValueError("n_detectors must be even for opposite-pair LOR generation.")

    pairs = []
    half = cfg.n_detectors // 2
    for d1 in range(half):
        for offset in range(-cfg.max_detector_offset, cfg.max_detector_offset + 1):
            d2 = (d1 + half + offset) % cfg.n_detectors
            if d1 == d2:
                continue
            pairs.append((d1, d2))
    return np.asarray(pairs, dtype=np.int32)


def make_lor_geometry(cfg=CFG) -> LORGeometry:
    """Build detector positions and LOR detector-index pairs."""
    return LORGeometry(
        detector_positions=make_detector_ring(cfg),
        lor_pairs=make_lor_pairs(cfg),
    )


def _siddon_line_pixels(
    p0: np.ndarray,
    p1: np.ndarray,
    cfg=CFG,
) -> tuple[list[int], list[float]]:
    """Return pixel indices and intersection lengths for one LOR.

    Parameters
    ----------
    p0, p1:
        Endpoints of the LOR in continuous image coordinates.
    cfg:
        Model configuration.

    Returns
    -------
    indices:
        Flattened pixel indices in row-major order.
    lengths:
        Physical intersection lengths inside the corresponding pixels.

    Notes
    -----
    The image grid covers [x_min, x_max] x [x_min, x_max]. Pixel indices are
    flattened as j = iy * N + ix, where ix is the x-index and iy is the y-index.
    """
    N = cfg.N
    x_min, x_max = cfg.x_min, cfg.x_max
    y_min, y_max = cfg.x_min, cfg.x_max

    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dx = x1 - x0
    dy = y1 - y0
    seg_len = float(np.hypot(dx, dy))

    if seg_len <= 0:
        return [], []

    # Liang-Barsky style clipping of the segment to the square FOV.
    t0, t1_clip = 0.0, 1.0
    for p, q in [(-dx, x0 - x_min), (dx, x_max - x0),
                 (-dy, y0 - y_min), (dy, y_max - y0)]:
        if abs(p) < 1e-14:
            if q < 0:
                return [], []
            continue
        r = q / p
        if p < 0:
            if r > t1_clip:
                return [], []
            if r > t0:
                t0 = r
        else:
            if r < t0:
                return [], []
            if r < t1_clip:
                t1_clip = r

    if t1_clip <= t0:
        return [], []

    # Pixel boundary coordinates.
    x_edges = np.linspace(x_min, x_max, N + 1)
    y_edges = np.linspace(y_min, y_max, N + 1)

    t_values = [t0, t1_clip]

    if abs(dx) > 1e-14:
        tx = (x_edges - x0) / dx
        tx = tx[(tx > t0) & (tx < t1_clip)]
        t_values.extend(tx.tolist())

    if abs(dy) > 1e-14:
        ty = (y_edges - y0) / dy
        ty = ty[(ty > t0) & (ty < t1_clip)]
        t_values.extend(ty.tolist())

    t_values = np.unique(np.asarray(t_values, dtype=float))
    t_values.sort()

    indices: list[int] = []
    lengths: list[float] = []

    pixel_size = (x_max - x_min) / N

    for a, b in zip(t_values[:-1], t_values[1:]):
        if b <= a:
            continue
        tm = 0.5 * (a + b)
        xm = x0 + tm * dx
        ym = y0 + tm * dy

        if not (x_min <= xm <= x_max and y_min <= ym <= y_max):
            continue

        ix = int(np.floor((xm - x_min) / pixel_size))
        iy = int(np.floor((ym - y_min) / pixel_size))

        # Clamp edge cases where xm or ym lies exactly on the upper boundary.
        ix = min(max(ix, 0), N - 1)
        iy = min(max(iy, 0), N - 1)

        length = seg_len * (b - a)
        if length <= 0:
            continue

        indices.append(iy * N + ix)
        lengths.append(length)

    return indices, lengths


def build_siddon_system_matrix(cfg=CFG) -> tuple[csr_matrix, LORGeometry]:
    """Build the sparse Siddon system matrix C.

    Returns
    -------
    C:
        CSR sparse matrix with shape (n_lors, N*N). Each row is one LOR.
    geom:
        Detector and LOR geometry information.
    """
    geom = make_lor_geometry(cfg)
    det = geom.detector_positions
    pairs = geom.lor_pairs

    row_idx = []
    col_idx = []
    data = []

    for row, (d1, d2) in enumerate(pairs):
        p0 = det[d1]
        p1 = det[d2]
        cols, vals = _siddon_line_pixels(p0, p1, cfg)
        if not cols:
            continue
        row_idx.extend([row] * len(cols))
        col_idx.extend(cols)
        data.extend(vals)

    C = csr_matrix(
        (np.asarray(data, dtype=float), (np.asarray(row_idx), np.asarray(col_idx))),
        shape=(len(pairs), cfg.N * cfg.N),
    )
    C.eliminate_zeros()
    return C, geom


def image_to_vector(image: np.ndarray) -> np.ndarray:
    """Flatten a 2D image in the same order used by the system matrix."""
    return np.asarray(image, dtype=float).reshape(-1)


def vector_to_image(vector: np.ndarray, cfg=CFG) -> np.ndarray:
    """Reshape a flattened vector back to a 2D image."""
    return np.asarray(vector, dtype=float).reshape(cfg.N, cfg.N)


def filter_zero_response_rows(C: csr_matrix, geom: LORGeometry, tol: float = 0.0) -> tuple[csr_matrix, LORGeometry, np.ndarray]:
    """Remove LOR rows with zero total system response.

    A zero-response row corresponds to an LOR that does not cross any image
    pixel. Such a row carries no reconstruction information and should not be
    included in the ML-EM measured-to-estimated ratio.

    Returns
    -------
    C_valid:
        Matrix after removing zero-response rows.
    geom_valid:
        Geometry container with the same detector positions and filtered LOR pairs.
    valid_rows:
        Boolean array indicating which original rows were kept.
    """
    row_sum = np.asarray(C.sum(axis=1)).ravel()
    valid_rows = row_sum > tol
    C_valid = C[valid_rows, :].tocsr()
    geom_valid = LORGeometry(
        detector_positions=geom.detector_positions,
        lor_pairs=geom.lor_pairs[valid_rows],
    )
    return C_valid, geom_valid, valid_rows


def compute_sensitivity_mask(C: csr_matrix, tol: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Return system sensitivity and a non-zero-sensitivity pixel mask.

    Pixels with zero sensitivity are not visible to the LOR set and are not
    mathematically reconstructable. They should be fixed to zero rather than
    updated with an artificial small denominator.
    """
    sensitivity = np.asarray(C.T @ np.ones(C.shape[0], dtype=float)).ravel()
    active_mask = sensitivity > tol
    return sensitivity, active_mask
