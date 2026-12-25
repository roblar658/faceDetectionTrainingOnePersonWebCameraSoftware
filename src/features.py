"""Høypresisjons, hudtone-, bakgrunns- og lys-invariant Dual Scharr-FHOG + Lokal Luminans-ekstraktor.

Hver 2x2-celle-blokk (62 dimensjoner) inneholder Felzenszwalb-inspirerte trekk:
- 48 dimensjoner: Signert Scharr-HOG (12 orienteringsbins over 0..360° x 4 celler) med
  L2-Hys-normalisering. Bevarer lys-til-mørk-polaritet (øvre vs. nedre øyelokk, neserygg, C-øre).
- 6 dimensjoner: Usignert (kontrast-polaritetsinvariant, 0..180°) blokksummert orientering.
  Sikrer generalisering når kontrastpolariteten snur (f.eks. mørk hud mot lys vegg vs. lys hud mot mørk bakgrunn).
- 4 dimensjoner: Normalisert celle-kantenergi per 2x2-celle (tekstur-/strukturfordeling).
- 4 dimensjoner: Lokal null-middel, L2-normalisert celle-luminans (fanger mørk iris/pupill,
  nesebor og lys neserygg uavhengig av hudtone og rombelysning).
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


NUM_BINS = 12
NUM_UNSIGNED_BINS = NUM_BINS // 2  # 6 (0..180°)
BLOCK_CHANNELS = NUM_BINS * 4 + NUM_UNSIGNED_BINS + 4 + 4  # 48 + 6 + 4 + 4 = 62


def compute_hog_block_grid(gray: np.ndarray, cell_size: int = 8) -> np.ndarray:
    """Beregner tett 2x2-blokk-normalisert Dual Scharr-FHOG + lokal luminans for et helt bilde.

    Returns:
        Array med form (H_blocks, W_blocks, 62) av dtype float32.
    """
    h, w = gray.shape[:2]
    n_cy = h // cell_size
    n_cx = w // cell_size
    if n_cy < 2 or n_cx < 2:
        return np.zeros((0, 0, BLOCK_CHANNELS), dtype=np.float32)

    crop = gray[: n_cy * cell_size, : n_cx * cell_size].astype(np.float32)
    # Mild anti-aliasing demper høyfrekvent webkamera-ISO-støy før Scharr-gradienter
    smooth = cv2.GaussianBlur(crop, (3, 3), 0.55)

    # Rotasjonsinvariante Scharr-gradienter (langt mer nøyaktig enn Sobel på buede øyelokk/ører)
    gx = cv2.Scharr(smooth, cv2.CV_32F, 1, 0) / 16.0
    gy = cv2.Scharr(smooth, cv2.CV_32F, 0, 1) / 16.0

    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) % 360.0)  # Signert [0, 360)

    bin_width = 360.0 / NUM_BINS
    bin_f = ang / bin_width
    b0 = np.floor(bin_f).astype(np.int32) % NUM_BINS
    b1 = (b0 + 1) % NUM_BINS
    w1 = bin_f - np.floor(bin_f)
    w0 = 1.0 - w1

    cell_y = np.arange(n_cy, dtype=np.int32)[:, None] * n_cx
    cell_x = np.arange(n_cx, dtype=np.int32)[None, :]
    base_idx = np.repeat(np.repeat((cell_y + cell_x) * NUM_BINS, cell_size, axis=0), cell_size, axis=1)
    total_bins = n_cy * n_cx * NUM_BINS
    cells = (
        np.bincount((base_idx + b0).ravel(), weights=(mag * w0).ravel(), minlength=total_bins)
        + np.bincount((base_idx + b1).ravel(), weights=(mag * w1).ravel(), minlength=total_bins)
    ).reshape(n_cy, n_cx, NUM_BINS).astype(np.float32)

    # 2x2 signerte HOG-blokker: (n_cy - 1, n_cx - 1, 48)
    blocks_raw = np.concatenate(
        [
            cells[:-1, :-1, :],
            cells[:-1, 1:, :],
            cells[1:, :-1, :],
            cells[1:, 1:, :],
        ],
        axis=2,
    )

    # L2-Hys normalisering (lys- og kontrastinvariant)
    eps = 1e-5
    norm = np.sqrt(np.sum(blocks_raw * blocks_raw, axis=2, keepdims=True) + eps * eps)
    blocks = blocks_raw / norm
    np.clip(blocks, 0.0, 0.2, out=blocks)
    norm2 = np.sqrt(np.sum(blocks * blocks, axis=2, keepdims=True) + eps * eps)
    blocks = blocks / norm2

    # 6 kontrast-polaritetsinvariante (usignerte 0..180°) blokk-kanaler: sum over 2x2 celler av (bin k + bin k+6)
    u_cells = cells[:, :, :NUM_UNSIGNED_BINS] + cells[:, :, NUM_UNSIGNED_BINS:]
    u_block = u_cells[:-1, :-1, :] + u_cells[:-1, 1:, :] + u_cells[1:, :-1, :] + u_cells[1:, 1:, :]
    u_norm = np.sqrt(np.sum(u_block * u_block, axis=2, keepdims=True) + eps * eps)
    u_block = (u_block / u_norm) * 0.65

    # 4 normaliserte celle-kantenergi-kanaler (hvor i 2x2-blokken kantene ligger, uavhengig av tegn)
    cell_energy = np.sum(cells, axis=2)
    e_block = np.stack(
        [cell_energy[:-1, :-1], cell_energy[:-1, 1:], cell_energy[1:, :-1], cell_energy[1:, 1:]],
        axis=2,
    )
    e_norm = np.sqrt(np.sum(e_block * e_block, axis=2, keepdims=True) + eps * eps)
    e_block = (e_block / e_norm) * 0.45

    # 4 lokale null-middel, L2-normaliserte luminans-kontrastkanaler per 2x2-blokk
    cell_lum = crop.reshape(n_cy, cell_size, n_cx, cell_size).mean(axis=(1, 3))
    lum_blocks = np.stack(
        [cell_lum[:-1, :-1], cell_lum[:-1, 1:], cell_lum[1:, :-1], cell_lum[1:, 1:]],
        axis=2,
    )
    lum_blocks = lum_blocks - np.mean(lum_blocks, axis=2, keepdims=True)
    lum_norm = np.sqrt(np.sum(lum_blocks * lum_blocks, axis=2, keepdims=True) + 20.0)
    lum_blocks = (lum_blocks / lum_norm) * 0.45

    return np.concatenate([blocks, u_block, e_block, lum_blocks], axis=2).astype(np.float32, copy=False)


def extract_patch_hog(gray_patch: np.ndarray, canonical_size: Tuple[int, int], cell_size: int = 8) -> np.ndarray:
    """Skalerer en bilde-patch til kanonisk (W, H) og returnerer flat 62-kanals blokkvektor."""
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
    """Speilvender en trent 62-kanals vektvektor horisontalt (venstre øre <-> høyre øre).

    Ved horisontal speiling:
    - gx -> -gx, gy -> +gy => signert vinkel theta -> (180 - theta) mod 360.
      * 12 signerte bins: bin k -> (6 - k) % 12 = [6, 5, 4, 3, 2, 1, 0, 11, 10, 9, 8, 7].
      * 6 usignerte bins: bin u -> (6 - u) % 6 = [0, 5, 4, 3, 2, 1].
    - 2x2 celler bytter venstre<->høyre: [0, 1, 2, 3] -> [1, 0, 3, 2] for HOG, energi og luminans.
    """
    w, h = canonical_size
    bw = (w // cell_size) - 1
    bh = (h // cell_size) - 1
    grid = weights_flat.reshape(bh, bw, BLOCK_CHANNELS)

    # 1. Reverser x-kolonner
    flipped = grid[:, ::-1, :].copy()

    # 2. Speil signert HOG-del (0..48)
    s_end = NUM_BINS * 4
    hog_part = flipped[:, :, :s_end].reshape(bh, bw, 4, NUM_BINS)
    hog_part = hog_part[:, :, [1, 0, 3, 2], :]
    bin_map = [6, 5, 4, 3, 2, 1, 0, 11, 10, 9, 8, 7]
    hog_part = hog_part[:, :, :, bin_map].reshape(bh, bw, s_end)

    # 3. Speil usignert HOG-del (48..54)
    u_end = s_end + NUM_UNSIGNED_BINS
    u_map = [0, 5, 4, 3, 2, 1]
    u_part = flipped[:, :, s_end:u_end][:, :, u_map]

    # 4. Speil 4 celle-energikanaler (54..58) og 4 lokale luminanskanaler (58..62)
    e_end = u_end + 4
    e_part = flipped[:, :, u_end:e_end][:, :, [1, 0, 3, 2]]
    lum_part = flipped[:, :, e_end:][:, :, [1, 0, 3, 2]]

    return np.concatenate([hog_part, u_part, e_part, lum_part], axis=2).reshape(-1)


def score_hog_grid_sliding(
    block_grid: np.ndarray,
    weights_flat: np.ndarray,
    bias: float,
    canonical_size: Tuple[int, int],
    cell_size: int = 8,
) -> np.ndarray:
    """Beregner lineær score-kart for alle glidende vinduer i blokk-rutenettet samtidig."""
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
