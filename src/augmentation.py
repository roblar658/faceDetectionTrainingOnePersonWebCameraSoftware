"""Identitets- og bakgrunnsbrytende dataaugmentering for 1-person -> mange-personer generalisering."""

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


def _randomize_outer_background(gray_f: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Varierer lysstyrken/kontrasten i ytterkantene utenfor ansiktsovalen for å bryte bakgrunns-memorering."""
    ph, pw = gray_f.shape[:2]
    if ph < 20 or pw < 20:
        return gray_f
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    nx = (xx - 0.5 * pw) / max(1.0, 0.44 * pw)
    ny = (yy - 0.5 * ph) / max(1.0, 0.46 * ph)
    r2 = nx * nx + ny * ny
    # Myk maske: 0 inni ansiktsovalen, glir opp mot 1 i hjørnene / bakgrunnen
    outer = np.clip((r2 - 0.85) / 0.55, 0.0, 1.0)
    bg_target = float(rng.uniform(25.0, 235.0))
    blend = float(rng.uniform(0.35, 0.80)) * outer
    return gray_f * (1.0 - blend) + bg_target * blend


def _photometric_jitter(
    gray: np.ndarray,
    rng: np.random.Generator,
    strong: bool = True,
    border_bg_jitter: bool = False,
) -> np.ndarray:
    out = gray.astype(np.float32)

    # Bred gamma simulerer alt fra svært lys til mørk hudtone og sterkt/dempet lys
    g_lo, g_hi = (0.45, 2.15) if strong else (0.72, 1.40)
    gamma = float(rng.uniform(g_lo, g_hi))
    out = np.power(np.clip(out / 255.0, 0.0, 1.0), gamma) * 255.0

    # Inkluderer lav-kontrast-eksempler (0.50x) for robusthet i dårlig belysning
    c_lo, c_hi = (0.52, 1.48) if strong else (0.78, 1.26)
    alpha = float(rng.uniform(c_lo, c_hi))
    beta = float(rng.uniform(-24.0, 24.0))
    out = (out - 127.5) * alpha + 127.5 + beta

    if border_bg_jitter and rng.random() < 0.42:
        out = _randomize_outer_background(out, rng)

    if rng.random() < 0.55:
        ph, pw = out.shape[:2]
        angle = float(rng.uniform(0, 2 * np.pi))
        strength = float(rng.uniform(0.15, 0.45 if strong else 0.25))
        yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
        xx = (xx / max(1, pw - 1)) - 0.5
        yy = (yy / max(1, ph - 1)) - 0.5
        ramp = 1.0 + strength * (xx * np.cos(angle) + yy * np.sin(angle))
        out = out * ramp

    r = rng.random()
    if r < 0.20:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    elif r < 0.42:
        sigma = float(rng.uniform(1.5, 5.5))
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
    border_bg_jitter: bool = False,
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

    # Stram posisjons-jitter (<= 3.5%) holder respons-toppen skarp for presis lokalisering!
    aspect_lim = 0.14 if strong else 0.08
    scale_lim = 0.09 if strong else 0.05
    shift_lim = 0.035 if strong else 0.025
    rot_lim = 11.0 if strong else 6.0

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

        if rng.random() < 0.62:
            angle = float(rng.uniform(-rot_lim, rot_lim))
            crop = _rotate_patch(crop, angle)

        crop = _photometric_jitter(crop, rng, strong=strong, border_bg_jitter=border_bg_jitter)
        patches.append(crop)

    return patches
