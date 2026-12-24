"""Rask, kontrast- og hudtone-invariant HOG-feature-ekstraktor i ren NumPy/OpenCV."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


NUM_BINS = 9


def compute_hog_block_grid(gray: np.ndarray, cell_size: int = 8) -> np.ndarray:
    """Beregner tett 2x2-blokk-normalisert HOG-rutenett for et helt bilde."""
    h, w = gray.shape[:2]
    n_cy = h // cell_size
    n_cx = w // cell_size
    if n_cy < 2 or n_cx < 2:
        return np.zeros((0, 0, NUM_BINS * 4), dtype=np.float32)

    crop = gray[: n_cy * cell_size, : n_cx * cell_size].astype(np.float32)
    gx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=1)

    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) % 180.0)

    bin_width = 180.0 / NUM_BINS
    bin_f = ang / bin_width
    b0 = np.floor(bin_f).astype(np.int32) % NUM_BINS
    b1 = (b0 + 1) % NUM_BINS
    w1 = bin_f - np.floor(bin_f)
    w0 = 1.0 - w1

    c2 = cell_size * cell_size
    b0_c = b0.reshape(n_cy, cell_size, n_cx, cell_size).transpose(0, 2, 1, 3).reshape(n_cy, n_cx, c2)
    b1_c = b1.reshape(n_cy, cell_size, n_cx, cell_size).transpose(0, 2, 1, 3).reshape(n_cy, n_cx, c2)
    m0_c = (mag * w0).reshape(n_cy, cell_size, n_cx, cell_size).transpose(0, 2, 1, 3).reshape(n_cy, n_cx, c2)
    m1_c = (mag * w1).reshape(n_cy, cell_size, n_cx, cell_size).transpose(0, 2, 1, 3).reshape(n_cy, n_cx, c2)

    cells = np.zeros((n_cy, n_cx, NUM_BINS), dtype=np.float32)
    for k in range(NUM_BINS):
        cells[:, :, k] = np.sum(m0_c * (b0_c == k), axis=2) + np.sum(m1_c * (b1_c == k), axis=2)

    blocks = np.concatenate(
        [
            cells[:-1, :-1, :],
            cells[:-1, 1:, :],
            cells[1:, :-1, :],
            cells[1:, 1:, :],
        ],
        axis=2,
    )

    eps = 1e-5
    norm = np.sqrt(np.sum(blocks * blocks, axis=2, keepdims=True) + eps * eps)
    blocks = blocks / norm
    np.clip(blocks, 0.0, 0.2, out=blocks)
    norm2 = np.sqrt(np.sum(blocks * blocks, axis=2, keepdims=True) + eps * eps)
    blocks = blocks / norm2
    return blocks.astype(np.float32, copy=False)


def extract_patch_hog(gray_patch: np.ndarray, canonical_size: Tuple[int, int], cell_size: int = 8) -> np.ndarray:
    """Skalerer en bilde-patch til kanonisk (W, H) og returnerer flat HOG-vektor."""
    w, h = canonical_size
    if gray_patch.shape[1] != w or gray_patch.shape[0] != h:
        interp = cv2.INTER_AREA if (gray_patch.shape[1] > w or gray_patch.shape[0] > h) else cv2.INTER_LINEAR
        resized = cv2.resize(gray_patch, (w, h), interpolation=interp)
    else:
        resized = gray_patch
    blocks = compute_hog_block_grid(resized, cell_size=cell_size)
    return blocks.reshape(-1)


def flip_hog_weights_horizontally(
    weights_flat: np.ndarray,
    canonical_size: Tuple[int, int],
    cell_size: int = 8,
) -> np.ndarray:
    """Speilvender en trent HOG-vektvektor horisontalt (f.eks. venstre øre -> høyre øre)."""
    w, h = canonical_size
    bw = (w // cell_size) - 1
    bh = (h // cell_size) - 1
    grid = weights_flat.reshape(bh, bw, 4, NUM_BINS)
    flipped = grid[:, ::-1, :, :].copy()
    flipped = flipped[:, :, [1, 0, 3, 2], :]
    bin_map = [0, 8, 7, 6, 5, 4, 3, 2, 1]
    flipped = flipped[:, :, :, bin_map]
    return flipped.reshape(-1)


def score_hog_grid_sliding(
    block_grid: np.ndarray,
    weights_flat: np.ndarray,
    bias: float,
    canonical_size: Tuple[int, int],
    cell_size: int = 8,
) -> np.ndarray:
    """Beregner lineær score-kart for alle glidende vinduer i et HOG-rutenett samtidig."""
    w, h = canonical_size
    tw = (w // cell_size) - 1
    th = (h // cell_size) - 1
    gh, gw, ch = block_grid.shape
    if gh < th or gw < tw:
        return np.zeros((0, 0), dtype=np.float32)

    tmpl = weights_flat.reshape(th, tw, ch).astype(np.float32)
    out_h = gh - th + 1
    out_w = gw - tw + 1
    scores = np.full((out_h, out_w), float(bias), dtype=np.float32)

    for c in range(ch):
        scores += cv2.matchTemplate(block_grid[:, :, c], tmpl[:, :, c], cv2.TM_CCORR)
    return scores
