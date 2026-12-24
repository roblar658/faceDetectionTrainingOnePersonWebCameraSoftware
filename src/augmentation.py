"""Identitetsbrytende dataaugmentering for 1-person -> mange-personer generalisering."""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np


def _crop_with_padding(img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    h, w = img.shape[:2]
    pad_l = max(0, -x1)
    pad_t = max(0, -y1)
    pad_r = max(0, x2 - w)
    pad_b = max(0, y2 - h)
    if pad_l or pad_t or pad_r or pad_b:
        img = cv2.copyMakeBorder(img, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
        x1 += pad_l
        x2 += pad_l
        y1 += pad_t
        y2 += pad_t
    return img[y1:y2, x1:x2]


def _photometric_jitter(gray: np.ndarray, rng: np.random.Generator, strong: bool = True) -> np.ndarray:
    out = gray.astype(np.float32)
    g_lo, g_hi = (0.55, 1.85) if strong else (0.75, 1.35)
    gamma = float(rng.uniform(g_lo, g_hi))
    out = np.power(np.clip(out / 255.0, 0.0, 1.0), gamma) * 255.0

    c_lo, c_hi = (0.65, 1.45) if strong else (0.80, 1.25)
    alpha = float(rng.uniform(c_lo, c_hi))
    beta = float(rng.uniform(-22.0, 22.0))
    out = (out - 127.5) * alpha + 127.5 + beta

    if rng.random() < 0.50:
        ph, pw = out.shape[:2]
        angle = float(rng.uniform(0, 2 * np.pi))
        strength = float(rng.uniform(0.15, 0.42 if strong else 0.25))
        yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
        xx = (xx / max(1, pw - 1)) - 0.5
        yy = (yy / max(1, ph - 1)) - 0.5
        ramp = 1.0 + strength * (xx * np.cos(angle) + yy * np.sin(angle))
        out = out * ramp

    r = rng.random()
    if r < 0.22:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)
    elif r < 0.45:
        sigma = float(rng.uniform(2.0, 8.0))
        out = out + rng.normal(0.0, sigma, size=out.shape).astype(np.float32)

    return np.clip(out, 0, 255).astype(np.uint8)


def _rotate_patch(patch: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = patch.shape[:2]
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
    return cv2.warpAffine(patch, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def generate_positive_patches(
    gray: np.ndarray,
    box: Tuple[int, int, int, int],
    n_augments: int,
    rng: np.random.Generator,
    allow_hflip: bool = True,
    force_flip: bool = False,
    strong: bool = True,
) -> List[np.ndarray]:
    """Genererer original + augmenterte positive utsnitt rundt (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = box
    bw = max(4, x2 - x1)
    bh = max(4, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    base = _crop_with_padding(gray, int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))
    if force_flip:
        base = cv2.flip(base, 1)

    patches: List[np.ndarray] = [base]
    if allow_hflip and not force_flip:
        patches.append(cv2.flip(base, 1))

    aspect_lim = 0.16 if strong else 0.09
    scale_lim = 0.11 if strong else 0.06
    shift_lim = 0.06 if strong else 0.04
    rot_lim = 12.0 if strong else 7.0

    for _ in range(max(0, n_augments)):
        scale_w = float(rng.uniform(1.0 - scale_lim, 1.0 + scale_lim)) * float(
            rng.uniform(1.0 - aspect_lim, 1.0 + aspect_lim)
        )
        scale_h = float(rng.uniform(1.0 - scale_lim, 1.0 + scale_lim)) * float(
            rng.uniform(1.0 - aspect_lim, 1.0 + aspect_lim)
        )
        dx = float(rng.uniform(-shift_lim, shift_lim)) * bw
        dy = float(rng.uniform(-shift_lim, shift_lim)) * bh

        nw = max(6.0, bw * scale_w)
        nh = max(6.0, bh * scale_h)
        nx1 = int(round(cx + dx - 0.5 * nw))
        ny1 = int(round(cy + dy - 0.5 * nh))
        nx2 = int(round(cx + dx + 0.5 * nw))
        ny2 = int(round(cy + dy + 0.5 * nh))

        crop = _crop_with_padding(gray, nx1, ny1, nx2, ny2)
        if force_flip:
            crop = cv2.flip(crop, 1)
        elif allow_hflip and rng.random() < 0.5:
            crop = cv2.flip(crop, 1)

        if rng.random() < 0.65:
            angle = float(rng.uniform(-rot_lim, rot_lim))
            crop = _rotate_patch(crop, angle)

        crop = _photometric_jitter(crop, rng, strong=strong)
        patches.append(crop)

    return patches
