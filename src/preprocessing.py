"""Kontrast- og lysforbehandling samt sanntids bildekvalitetsmåling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import cv2
import numpy as np


@dataclass
class ContrastSettings:
    use_clahe: bool = True
    clahe_clip: float = 2.6
    clahe_grid: int = 8
    gamma: float = 1.0
    alpha_contrast: float = 1.0
    beta_brightness: float = 0.0
    auto_exposure_hint: bool = True


def apply_contrast_pipeline(bgr: np.ndarray, settings: ContrastSettings) -> np.ndarray:
    """Anvender kontrast-, lys- og adaptiv CLAHE-forbehandling på et BGR-bilde."""
    if bgr is None or bgr.size == 0:
        return bgr

    out = bgr
    if abs(settings.alpha_contrast - 1.0) > 1e-3 or abs(settings.beta_brightness) > 1e-3:
        out = cv2.convertScaleAbs(out, alpha=float(settings.alpha_contrast), beta=float(settings.beta_brightness))

    if abs(settings.gamma - 1.0) > 1e-3:
        inv_gamma = 1.0 / max(0.1, float(settings.gamma))
        lut = np.array([((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(out, lut)

    if settings.use_clahe:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        grid = max(2, int(settings.clahe_grid))
        clip = max(0.5, float(settings.clahe_clip))
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
        l_eq = clahe.apply(l_chan)
        out = cv2.cvtColor(cv2.merge((l_eq, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    return out


def to_normalized_gray(bgr: np.ndarray, use_clahe: bool = True, clahe_clip: float = 2.6) -> np.ndarray:
    """Konverterer til kontrast- og belysningsnormalisert gråtonebilde for detektoren."""
    if bgr.ndim == 2:
        gray = bgr.copy()
    else:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    if use_clahe:
        p2, p98 = np.percentile(gray, [2.0, 98.0])
        dyn_range = float(p98 - p2)
        if 14.0 <= dyn_range < 120.0:
            gray = np.clip((gray.astype(np.float32) - float(p2)) * (180.0 / dyn_range) + 28.0, 0.0, 255.0).astype(
                np.uint8
            )
        clahe = cv2.createCLAHE(clipLimit=max(0.5, float(clahe_clip)), tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    return gray


def analyze_image_quality(bgr: np.ndarray) -> Dict[str, object]:
    """Beregner sanntidsmålinger for lysstyrke, RMS-kontrast og skarphet."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    mean_lum = float(np.mean(gray))
    rms_contrast = float(np.std(gray))
    p5, p95 = np.percentile(gray, [5, 95])
    dynamic_range = float(p95 - p5)

    small = cv2.resize(gray, (320, 240), interpolation=cv2.INTER_AREA)
    lap_var = float(cv2.Laplacian(small, cv2.CV_64F).var())

    if mean_lum < 55:
        lum_status, lum_level = "For mørkt (øk lys/gamma)", "danger"
    elif mean_lum < 80:
        lum_status, lum_level = "Litt mørkt (CLAHE hjelper)", "warning"
    elif mean_lum > 205:
        lum_status, lum_level = "Overeksponert (demp lys)", "danger"
    elif mean_lum > 180:
        lum_status, lum_level = "Litt sterkt lys", "warning"
    else:
        lum_status, lum_level = "God lysstyrke", "success"

    if rms_contrast < 28 or dynamic_range < 75:
        con_status, con_level = "Lav kontrast (slå på Auto-CLAHE)", "danger"
    elif rms_contrast < 40:
        con_status, con_level = "Moderat kontrast", "warning"
    elif rms_contrast > 85:
        con_status, con_level = "Hard kontrast / sterke skygger", "warning"
    else:
        con_status, con_level = "God kontrast", "success"

    if lap_var < 35:
        sharp_status, sharp_level = "Uskarpt (hold hodet rolig)", "danger"
    elif lap_var < 85:
        sharp_status, sharp_level = "OK skarphet", "warning"
    else:
        sharp_status, sharp_level = "Skarpt bilde", "success"

    return {
        "brightness": mean_lum,
        "brightness_pct": min(100.0, max(0.0, (mean_lum / 255.0) * 100.0)),
        "brightness_status": lum_status,
        "brightness_level": lum_level,
        "contrast": rms_contrast,
        "contrast_pct": min(100.0, max(0.0, (rms_contrast / 80.0) * 100.0)),
        "contrast_status": con_status,
        "contrast_level": con_level,
        "dynamic_range": dynamic_range,
        "sharpness": lap_var,
        "sharpness_pct": min(100.0, max(0.0, (lap_var / 250.0) * 100.0)),
        "sharpness_status": sharp_status,
        "sharpness_level": sharp_level,
    }


def make_split_comparison(original_bgr: np.ndarray, processed_bgr: np.ndarray) -> np.ndarray:
    """Lager en delt Før / Etter-visning slik at brukeren direkte ser kontrasteffekten."""
    h, w = original_bgr.shape[:2]
    mid = w // 2
    combined = original_bgr.copy()
    combined[:, mid:] = processed_bgr[:, mid:]
    cv2.line(combined, (mid, 0), (mid, h), (56, 189, 248), 2)
    for text, x_pos in [("ORIGINAL", 12), ("KONTRAST / CLAHE", mid + 12)]:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(combined, (x_pos - 4, 8), (x_pos + tw + 6, 14 + th + 6), (10, 14, 20), -1)
        cv2.putText(combined, text, (x_pos, 14 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return combined


def make_gradient_contrast_view(bgr: np.ndarray, use_clahe: bool = True, clahe_clip: float = 2.6) -> np.ndarray:
    """Visualiserer gradient- og kantstrukturen (det detektoren faktisk ser)."""
    gray = to_normalized_gray(bgr, use_clahe=use_clahe, clahe_clip=clahe_clip).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    p98 = float(np.percentile(mag, 98)) + 1e-5
    norm = np.clip((mag / p98) * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)


def simulate_lighting_conditions(bgr: np.ndarray) -> Dict[str, np.ndarray]:
    """Genererer 5 realistiske lys- og kontrastvarianter for verifiseringstesting."""
    h, w = bgr.shape[:2]
    variants: Dict[str, np.ndarray] = {}
    variants["Original"] = bgr.copy()
    variants["Lav kontrast (0.45x)"] = cv2.convertScaleAbs(bgr, alpha=0.45, beta=68)

    lut_dark = np.array([((i / 255.0) ** 2.1) * 255.0 for i in range(256)], dtype=np.uint8)
    variants["Mørkt rom"] = cv2.LUT(bgr, lut_dark)

    lut_bright = np.array([((i / 255.0) ** 0.5) * 255.0 for i in range(256)], dtype=np.uint8)
    variants["Sterkt lys"] = cv2.LUT(bgr, lut_bright)

    x_grad = np.linspace(0.32, 1.35, w, dtype=np.float32)[None, :, None]
    variants["Hard side-skygge"] = np.clip(bgr.astype(np.float32) * x_grad, 0, 255).astype(np.uint8)
    return variants
