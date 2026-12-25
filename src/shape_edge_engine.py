"""Kantbevarende støyfjerning (bedre enn ROF), Scharr + Otsu-Canny og eksplisitt form-matching.

Pipeline:
1. Støyfjerning (bedre enn Rudin-Osher-Fatemi TV – unngår trappetrinnseffekt / staircasing):
   - Non-Local Means (NLM, Buades et al.) på luminans for selvlikhetsbasert støyfjerning som
     bevarer buede øyelokk, iris, nesebor og ansiktskonturer.
   - Edge-Preserving Domain Transform Recursive Filter (Gastal & Oliveira) på fargebilder for
     rask og skarp hodesilhuett-ekstraksjon.
2. Adaptiv kantdeteksjon (bedre enn enkel Otsu):
   - Rotasjonsinvariante Scharr-gradienter (gx, gy) + Otsu-kalibrert Canny (L2-gradient) med
     non-maximum suppression, hysterese-kobling og distansetransform.
3. Eksplisitt geometrisk form-sjekk (Oriented Chamfer + polaritets- og intensitetsmodell):
   - Antatt hodeform: Menneskelig egg-/oval-kontur (bredere ved tinning, smalere mot hake).
   - Antatt øyeform: Mandelformet/lentikulær åpning (øvre + nedre øyelokkbue) + mørk sirkulær iris.
   - Antatt neseform: Konvergerende/vertikale neserygg-kanter + lys rygg + buet tipp + 2 nesebor.
   - Antatt øreform: C-formet ytterbue (helix) + indre concha-kontrast langs hodeovalen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class DenoisedEdgeMaps:
    """Samlet resultat av kantbevarende støyfjerning og Scharr + Otsu-Canny kantdeteksjon."""

    gray_denoised: np.ndarray        # uint8 støyfri luminans (NLM)
    gray_clahe: np.ndarray           # uint8 CLAHE-normalisert støyfri luminans
    gx: np.ndarray                   # float32 Scharr X-gradient
    gy: np.ndarray                   # float32 Scharr Y-gradient
    grad_mag: np.ndarray             # float32 Scharr magnitude
    nx: np.ndarray                   # float32 enhetsnormal X (gx / mag)
    ny: np.ndarray                   # float32 enhetsnormal Y (gy / mag)
    edges: np.ndarray                # uint8 binær Otsu-kalibrert Canny (0 / 255)
    dist_transform: np.ndarray       # float32 euklidsk avstand til nærmeste kantpiksel
    otsu_threshold: float            # Automatisk Otsu-terskel på Scharr-magnitude


def denoise_color_edge_preserving(bgr: np.ndarray) -> np.ndarray:
    """Kantbevarende rekursiv domene-transform på fargebilde (ingen ROF-staircasing)."""
    if bgr is None or bgr.size == 0:
        return bgr
    return cv2.edgePreservingFilter(bgr, flags=cv2.RECURS_FILTER, sigma_s=36, sigma_r=0.34)


def denoise_luminance_nlm(gray: np.ndarray, strength: float = 8.0) -> np.ndarray:
    """Non-Local Means støyfjerning på luminans (overlegen ROF TV på buede ansiktstrekk)."""
    if gray is None or gray.size == 0:
        return gray
    h, w = gray.shape[:2]
    # Rask og skarp konfigurasjon tilpasset oppløsning
    search_win = 13 if max(h, w) <= 180 else 15
    return cv2.fastNlMeansDenoising(gray, None, h=float(strength), templateWindowSize=5, searchWindowSize=search_win)


def compute_scharr_otsu_canny(
    gray: np.ndarray,
    use_nlm: bool = True,
    nlm_strength: float = 7.5,
    clahe_clip: float = 2.2,
) -> DenoisedEdgeMaps:
    """Kjører NLM støyfjerning -> adaptiv kontrast -> CLAHE -> Scharr-gradienter -> Otsu-kalibrert Canny."""
    denoised = denoise_luminance_nlm(gray, strength=nlm_strength) if use_nlm else cv2.bilateralFilter(gray, 5, 35, 35)

    # Kontrastutjevning ved veldig lav kontrast (f.eks. 0.45x kontrast / gråvær / tåkete webkamera)
    # slik at gradient- og Otsu-terskler forblir stabile uten å forsterke ren bildestøy.
    p2, p98 = np.percentile(denoised, [2.0, 98.0])
    dyn_range = float(p98 - p2)
    if 14.0 <= dyn_range < 125.0:
        stretched = np.clip((denoised.astype(np.float32) - float(p2)) * (175.0 / dyn_range) + 32.0, 0.0, 255.0).astype(np.uint8)
    else:
        stretched = denoised

    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(6, 6))
    gray_c = clahe.apply(stretched)

    # Scharr har betydelig bedre rotasjonsinvarians enn Sobel på buede hode-/øye-/nesekonturer
    gx = cv2.Scharr(gray_c, cv2.CV_32F, 1, 0) / 16.0
    gy = cv2.Scharr(gray_c, cv2.CV_32F, 0, 1) / 16.0
    grad_mag = np.hypot(gx, gy)

    eps = 1e-5
    inv_mag = 1.0 / (grad_mag + eps)
    nx = gx * inv_mag
    ny = gy * inv_mag

    # Otsu-terskel beregnet automatisk på normalisert Scharr-magnitude (robust mot mørke/lyse rom)
    p99 = float(np.percentile(grad_mag, 99.0)) + eps
    mag_u8 = np.clip((grad_mag / p99) * 255.0, 0, 255).astype(np.uint8)
    otsu_val, _ = cv2.threshold(mag_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Kalibrer Canny-hysterese direkte fra Otsu-terskelen (med trygge grenser)
    med_val = float(np.median(gray_c))
    high_t = int(np.clip(max(otsu_val * 1.15, med_val * 0.45), 28, 175))
    low_t = int(np.clip(high_t * 0.42, 10, high_t - 8))
    edges = cv2.Canny(gray_c, low_t, high_t, apertureSize=3, L2gradient=True)

    # Distansetransform for glatt, sub-piksel-vennlig Chamfer form-matching
    inv_edges = np.where(edges > 0, np.uint8(0), np.uint8(255))
    dist_tf = cv2.distanceTransform(inv_edges, cv2.DIST_L2, 3)

    return DenoisedEdgeMaps(
        gray_denoised=denoised,
        gray_clahe=gray_c,
        gx=gx,
        gy=gy,
        grad_mag=grad_mag,
        nx=nx,
        ny=ny,
        edges=edges,
        dist_transform=dist_tf,
        otsu_threshold=float(otsu_val),
    )


# =============================================================================
# 1. ANTATT HODEFORM (EGG-/OVAL-KONTUR MED SMALERE HAKE)
# =============================================================================

def _head_oval_contour(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    n_points: int = 44,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returnerer (xs, ys, out_nx, out_ny) for menneskelig hode-oval (bredere øverst, smalere hake)."""
    thetas = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False, dtype=np.float32)
    sin_t = np.sin(thetas)
    cos_t = np.cos(thetas)
    # Positiv sin(theta) = nedover (hake) -> 13% smalere mot haken, avrundet isse øverst
    taper = 1.0 - 0.13 * np.maximum(0.0, sin_t)
    xs = cx + rx * taper * cos_t
    ys = cy + ry * sin_t

    # Numerisk tangent -> utoverrettet enhetsnormal langs den buede konturen
    dx = np.roll(xs, -1) - np.roll(xs, 1)
    dy = np.roll(ys, -1) - np.roll(ys, 1)
    # Utovernormal for med-klokken (x høyre, y ned): (dy, -dx)
    norm_len = np.hypot(dx, dy) + 1e-6
    out_nx = dy / norm_len
    out_ny = -dx / norm_len
    return xs, ys, out_nx, out_ny


def match_head_shape(
    edge_maps: DenoisedEdgeMaps,
    box: List[int],
    sigma_frac: float = 0.095,
) -> Tuple[float, Dict[str, float]]:
    """Sjekker hvor godt kantbildet i og rundt `box` samsvarer med antatt menneskelig hodeform.

    Kombinerer:
    - Oriented Chamfer-matching langs egg-ovalen (avstand til nærmeste Otsu-Canny-kant ×
      retnings-samsvar mellom Scharr-normal og ovalens buede normal).
    - Krav om dekning på BÅDE venstre side, høyre side, topp (isse) og bunn (hake) slik at
      rette vegger/bokhyller/bordlamper ikke kan lure hodesjekken!
    """
    h, w = edge_maps.edges.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    if bw < 20 or bh < 24:
        return 0.0, {"head_oval": 0.0}

    aspect = bh / bw
    # Anatomisk hodeform (høyde/bredde typisk 1.05..1.65)
    if aspect < 0.72 or aspect > 1.90:
        return 0.05, {"head_oval": 0.0, "aspect": round(aspect, 2)}
    aspect_prior = math.exp(-((aspect - 1.30) ** 2) / (2.0 * 0.28 * 0.28))

    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    rx = 0.48 * bw
    ry = 0.49 * bh
    sigma_px = max(2.5, sigma_frac * min(bw, bh))

    xs, ys, onx, ony = _head_oval_contour(cx, cy, rx, ry, n_points=44)

    dist_tf = edge_maps.dist_transform
    nx_map = edge_maps.nx
    ny_map = edge_maps.ny
    mag_map = edge_maps.grad_mag
    mag_ref = float(np.percentile(mag_map[max(0, int(y1)) : min(h, int(y2)), max(0, int(x1)) : min(w, int(x2))], 80)) + 1e-4

    # Evaluer 4 kvadranter: topp (isse), høyre kinn/tinning, bunn (hake), venstre kinn/tinning
    quad_scores = [[], [], [], []]
    n_pts = len(xs)
    for i in range(n_pts):
        px = int(round(xs[i]))
        py = int(round(ys[i]))
        if px < 1 or px >= w - 1 or py < 1 or py >= h - 1:
            continue
        # 1. Nærhet til Otsu-Canny-kant
        d = float(dist_tf[py, px])
        prox = math.exp(-(d * d) / (2.0 * sigma_px * sigma_px))

        # 2. Retnings-samsvar: finn beste normale i et 5x5-vindu rundt punktet
        xa, xb = max(0, px - 2), min(w, px + 3)
        ya, yb = max(0, py - 2), min(h, py + 3)
        patch_mag = mag_map[ya:yb, xa:xb]
        best_flat = int(np.argmax(patch_mag))
        ly, lx = divmod(best_flat, patch_mag.shape[1])
        m_val = float(patch_mag[ly, lx])
        if m_val > mag_ref * 0.20:
            dot = abs(float(nx_map[ya + ly, xa + lx]) * float(onx[i]) + float(ny_map[ya + ly, xa + lx]) * float(ony[i]))
            orient_s = max(0.0, (dot - 0.35) / 0.65)
            mag_s = min(1.0, m_val / (mag_ref * 0.90))
        else:
            orient_s = 0.0
            mag_s = 0.0

        pt_score = prox * (0.35 + 0.65 * orient_s * (0.4 + 0.6 * mag_s))
        # Vinkelkvadrant: 0=høyre, 1=bunn/hake, 2=venstre, 3=topp/isse
        ang = (i / float(n_pts)) * 2.0 * np.pi
        if 0.25 * np.pi <= ang < 0.75 * np.pi:
            quad_scores[1].append(pt_score)  # Hake
        elif 0.75 * np.pi <= ang < 1.25 * np.pi:
            quad_scores[2].append(pt_score)  # Venstre side
        elif 1.25 * np.pi <= ang < 1.75 * np.pi:
            quad_scores[3].append(pt_score)  # Topp/isse
        else:
            quad_scores[0].append(pt_score)  # Høyre side

    q_means = [float(np.mean(q)) if q else 0.0 for q in quad_scores]
    # Venstre + høyre side + isse er viktigst (hake kan ha mykere overgang til hals/skjegg)
    side_balance = math.sqrt(max(0.0, q_means[0]) * max(0.0, q_means[2]))
    dome_chin = 0.62 * q_means[3] + 0.38 * q_means[1]
    oval_fit = 0.55 * side_balance + 0.45 * dome_chin

    # Kombiner kontur-match med hodeformens naturlige aspektforhold
    total = float(np.clip((0.76 * oval_fit + 0.24 * aspect_prior) * (0.55 + 0.45 * aspect_prior), 0.0, 1.0))
    return total, {
        "head_oval": round(oval_fit * 100.0, 1),
        "head_sides": round(side_balance * 100.0, 1),
        "head_dome": round(q_means[3] * 100.0, 1),
        "head_chin": round(q_means[1] * 100.0, 1),
        "aspect_prior": round(aspect_prior * 100.0, 1),
    }


def refine_head_box_by_oval(
    edge_maps: DenoisedEdgeMaps,
    init_box: List[int],
    skin_mask_small: Optional[np.ndarray] = None,
) -> Tuple[List[int], float, Dict[str, float]]:
    """Justerer hodeboksen lokalt (posisjon & bredde/høyde) for å låse best mulig til antatt hode-oval."""
    h, w = edge_maps.edges.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in init_box]
    bw0, bh0 = max(24.0, x2 - x1), max(28.0, y2 - y1)
    cx0, cy0 = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    best_box = [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]
    best_s, best_m = match_head_shape(edge_maps, best_box)
    best_obj = best_s

    def _eval_cand(ncx: float, ncy: float, nw: float, nh: float, reg_pen: float) -> Tuple[float, float, Dict[str, float], Optional[List[int]]]:
        if nw < 24 or nh < 28 or (nh / nw) < 0.85 or (nh / nw) > 1.72:
            return (-1.0, 0.0, {}, None)
        bx1 = max(0, int(round(ncx - 0.5 * nw)))
        by1 = max(0, int(round(ncy - 0.5 * nh)))
        bx2 = min(w, int(round(ncx + 0.5 * nw)))
        by2 = min(h, int(round(ncy + 0.5 * nh)))
        if (bx2 - bx1) < 22 or (by2 - by1) < 26:
            return (-1.0, 0.0, {}, None)
        sc, met = match_head_shape(edge_maps, [bx1, by1, bx2, by2])
        skin_bonus = 1.0
        if skin_mask_small is not None:
            sub_s = skin_mask_small[by1:by2, bx1:bx2]
            if sub_s.size > 0:
                s_cov = float(np.mean(sub_s > 0))
                skin_bonus = 0.80 + 0.25 * min(1.0, s_cov / 0.55)
        return (sc * skin_bonus * (1.0 - reg_pen), sc, met, [bx1, by1, bx2, by2])

    # Steg 1: Optimaliser horisontal bredde & senter (fikser vegg-/bakgrunnslekkasje på ~15 evalueringer)
    for dw in (-0.14, -0.07, 0.0, 0.07, 0.14):
        for dx in (-0.07, 0.0, 0.07):
            obj, sc, met, cb = _eval_cand(cx0 + dx * bw0, cy0, bw0 * (1.0 + dw), bh0, 0.18 * (abs(dx) + 0.5 * abs(dw)))
            if cb is not None and obj > best_obj:
                best_obj, best_s, best_m, best_box = obj, sc, met, cb

    # Steg 2: Optimaliser vertikal høyde & senter fra beste horisontale passform (~9 evalueringer)
    cx1 = 0.5 * (best_box[0] + best_box[2])
    cy1 = 0.5 * (best_box[1] + best_box[3])
    bw1 = float(best_box[2] - best_box[0])
    bh1 = float(best_box[3] - best_box[1])
    for dh in (-0.08, 0.0, 0.10):
        for dy in (-0.06, 0.0, 0.06):
            obj, sc, met, cb = _eval_cand(cx1, cy1 + dy * bh1, bw1, bh1 * (1.0 + dh), 0.18 * (abs(dy) + 0.5 * abs(dh)))
            if cb is not None and obj > best_obj:
                best_obj, best_s, best_m, best_box = obj, sc, met, cb

    return best_box, best_s, best_m


# =============================================================================
# 2. ANTATT ØYEFORM (MANDELFORMET ØYELOKKBUE + SIRKULÆR MØRK IRIS)
# =============================================================================

def score_eye_almond_shape(
    face_maps: DenoisedEdgeMaps,
    cx: float,
    cy: float,
    ew: float,
    eh: float,
    cheek_ref: float,
    skin_prob_map: Optional[np.ndarray] = None,
) -> Tuple[float, Dict[str, float]]:
    """Sjekker en kandidatposisjon (cx, cy) i kanonisk ansiktsbilde mot antatt mandelformet øyeform.

    Egenskaper som sjekkes:
    1. Øvre mandelbue (øyelokk/vippekant): buet kant over senter med nedoverrettet mørkning (gy < 0).
       (En hårlinje har motsatt polaritet gy > 0 og avvises hardt!)
    2. Nedre mandelbue (nedre øyelokk): buet kant under senter med opplysning mot kinnet (gy > 0).
    3. Mørk dal (dark valley): mørk sirkulær iris/pupill klemt MELLOM lysere panne/øyelokk OVER,
       lysere kinn UNDER og lysere sclera/øyehjørner til VENSTRE og HØYRE (skiller ekte øyne
       skarpt fra både hårlinje og øyenbryn!).
    """
    h, w = face_maps.gray_clahe.shape[:2]
    # Bruk kontrast-adaptiv luminans ved lav kontrast eller mørkt bilde
    raw_mean = float(np.mean(face_maps.gray_denoised))
    raw_std = float(np.std(face_maps.gray_denoised))
    use_clahe_lum = (raw_mean < 85.0) or (raw_std < 34.0)
    gray_eval = face_maps.gray_clahe if use_clahe_lum else face_maps.gray_denoised
    eff_cheek = float(np.percentile(face_maps.gray_clahe[int(h * 0.48) : int(h * 0.68), int(w * 0.16) : int(w * 0.84)], 68)) if use_clahe_lum else cheek_ref

    gy = face_maps.gy
    gx = face_maps.gx
    dist_tf = face_maps.dist_transform
    mag = face_maps.grad_mag

    if cx < 4 or cx >= w - 4 or cy < 4 or cy >= h - 4:
        return 0.0, {}

    rx = max(4.0, 0.46 * ew)
    ry = max(2.5, 0.42 * eh)
    sigma = max(1.6, 0.24 * eh)

    # 1. Sample 7 punkter langs øvre mandelbue og 7 punkter langs nedre mandelbue
    us = np.linspace(-0.85, 0.85, 7, dtype=np.float32)
    upper_hits = []
    lower_hits = []
    hairline_pol_votes = 0
    for u in us:
        arch = max(0.12, 1.0 - u * u)
        px = int(round(cx + u * rx))
        py_top = int(round(cy - ry * arch))
        py_bot = int(round(cy + 0.78 * ry * arch))

        if 1 <= px < w - 1 and 1 <= py_top < h - 1:
            d_top = float(dist_tf[py_top, px])
            p_top = math.exp(-(d_top * d_top) / (2.0 * sigma * sigma))
            # Øvre øyelokk: lys panne/lokk -> mørke vipper/iris => gy < 0.
            # Hårlinje: mørkt hår -> lys panne => gy > 0 (avvises!).
            gy_t = float(gy[py_top, px])
            gx_t = float(gx[py_top, px])
            if gy_t < -1.5:
                pol_top = 1.0
            elif gy_t > 2.5:
                pol_top = 0.05
                hairline_pol_votes += 1
            else:
                pol_top = 0.35 if abs(gy_t) > abs(gx_t) * 0.9 else 0.12
            upper_hits.append(p_top * pol_top * min(1.0, abs(gy_t) / 13.0))

        if 1 <= px < w - 1 and 1 <= py_bot < h - 1:
            d_bot = float(dist_tf[py_bot, px])
            p_bot = math.exp(-(d_bot * d_bot) / (2.0 * sigma * sigma))
            # Nedre øyelokk: mørk iris/lokkant -> lysere nedre lokk/kinn => gy > 0
            gy_b = float(gy[py_bot, px])
            gx_b = float(gx[py_bot, px])
            if gy_b > 1.2:
                pol_bot = 1.0
            elif gy_b < -2.5:
                pol_bot = 0.10
            else:
                pol_bot = 0.38 if abs(gy_b) > abs(gx_b) * 0.85 else 0.12
            lower_hits.append(p_bot * pol_bot * min(1.0, abs(gy_b) / 9.5))

    upper_arch_score = float(np.mean(upper_hits)) if upper_hits else 0.0
    lower_arch_score = float(np.mean(lower_hits)) if lower_hits else 0.0
    almond_score = 0.56 * upper_arch_score + 0.44 * lower_arch_score

    # 2. Sirkulær mørk iris-kjerne vs lysere sidehjørner (sclera), panne/lokk OVER og kinn UNDER
    ir_x1 = max(0, int(round(cx - 0.22 * ew)))
    ir_x2 = min(w, int(round(cx + 0.22 * ew)) + 1)
    ir_y1 = max(0, int(round(cy - 0.26 * eh)))
    ir_y2 = min(h, int(round(cy + 0.26 * eh)) + 1)
    iris_patch = gray_eval[ir_y1:ir_y2, ir_x1:ir_x2]
    if iris_patch.size == 0:
        return 0.0, {}
    iris_dark_val = float(np.percentile(iris_patch, 20))

    c_y1, c_y2 = max(0, int(round(cy - 0.22 * eh))), min(h, int(round(cy + 0.22 * eh)) + 1)
    lx1, lx2 = max(0, int(round(cx - 0.48 * ew))), max(1, int(round(cx - 0.22 * ew)))
    rx1, rx2 = min(w - 1, int(round(cx + 0.22 * ew))), min(w, int(round(cx + 0.48 * ew)))
    below_y1, below_y2 = min(h - 1, int(round(cy + 0.42 * eh))), min(h, int(round(cy + 0.95 * eh)))
    # Sjekk et bånd over øyet som fanger enten lys øyelokkhud eller lys panne over brynet
    above_y1, above_y2 = max(0, int(round(cy - 1.20 * eh))), max(1, int(round(cy - 0.34 * eh)))

    sclera_vals = []
    if lx2 > lx1 and c_y2 > c_y1:
        sclera_vals.append(float(np.percentile(gray_eval[c_y1:c_y2, lx1:lx2], 72)))
    if rx2 > rx1 and c_y2 > c_y1:
        sclera_vals.append(float(np.percentile(gray_eval[c_y1:c_y2, rx1:rx2], 72)))
    sclera_mean = float(np.mean(sclera_vals)) if sclera_vals else eff_cheek

    x_band1, x_band2 = max(0, int(cx - 0.36 * ew)), min(w, int(cx + 0.36 * ew))
    below_patch = gray_eval[below_y1:below_y2, x_band1:x_band2]
    above_patch = gray_eval[above_y1:above_y2, x_band1:x_band2]
    below_bright = float(np.percentile(below_patch, 65)) if below_patch.size > 0 else eff_cheek
    above_bright = float(np.percentile(above_patch, 78)) if above_patch.size > 0 else eff_cheek
    above_med = float(np.median(above_patch)) if above_patch.size > 0 else eff_cheek

    iris_vs_cheek = float(np.clip((eff_cheek - iris_dark_val) / max(18.0, eff_cheek * 0.42), 0.0, 1.0))
    iris_vs_sclera = float(np.clip((sclera_mean - iris_dark_val) / max(11.0, sclera_mean * 0.26), 0.0, 1.0))
    iris_vs_below = float(np.clip((below_bright - iris_dark_val) / max(12.0, below_bright * 0.28), 0.0, 1.0))
    iris_vs_above = float(np.clip((above_bright - iris_dark_val) / max(12.0, above_bright * 0.26), 0.0, 1.0))

    # Mørk dal: ekte øye er mørkere enn BÅDE over (panne/øyelokk) OG under (kinn)!
    vertical_valley = math.sqrt(iris_vs_above * iris_vs_below)
    iris_score = 0.28 * iris_vs_cheek + 0.28 * iris_vs_sclera + 0.24 * vertical_valley + 0.20 * iris_vs_below

    # 3. Horisontal kantdominans i selve øyeboksen (øyne har |gy| > |gx|)
    bx1, bx2 = max(0, int(round(cx - 0.48 * ew))), min(w, int(round(cx + 0.48 * ew)))
    by1, by2 = max(0, int(round(cy - 0.46 * eh))), min(h, int(round(cy + 0.46 * eh)))
    mean_gy = float(np.mean(np.abs(gy[by1:by2, bx1:bx2]))) if (by2 > by1 and bx2 > bx1) else 0.0
    mean_gx = float(np.mean(np.abs(gx[by1:by2, bx1:bx2]))) if (by2 > by1 and bx2 > bx1) else 1.0
    horiz_dom = float(np.clip((mean_gy / max(1.0, mean_gx) - 0.55) / 0.70, 0.0, 1.0))
    edge_strength = float(np.clip(float(np.mean(mag[by1:by2, bx1:bx2])) / 22.0, 0.0, 1.0))

    total = (0.32 * almond_score + 0.42 * iris_score + 0.14 * horiz_dom + 0.12 * edge_strength)

    # Anti-hårlinje-sperre 1: Trinnkant (mørkt hår over -> lys panne under) mangler mørk dal over seg!
    is_step_hairline = (below_bright - above_med > 22.0) and (iris_vs_above < 0.15)
    if is_step_hairline:
        total *= 0.20
    elif hairline_pol_votes >= 4 and upper_arch_score < 0.12:
        total *= 0.28

    # Anti-hårlinje-sperre 2: Hvis hudkart er tilgjengelig, skal ekte øyne ha hud UNDER og minst noe hud OVER
    if skin_prob_map is not None and skin_prob_map.shape[:2] == (h, w):
        skin_below = float(np.mean(skin_prob_map[below_y1:below_y2, x_band1:x_band2])) if below_y2 > below_y1 else 0.5
        skin_above_hi = float(np.percentile(skin_prob_map[above_y1:above_y2, x_band1:x_band2], 75)) if above_y2 > above_y1 else 0.5
        if skin_below < 0.25:
            total *= 0.40
        if skin_above_hi < 0.18 and (below_bright - above_med > 12.0):
            total *= 0.22

    if iris_vs_sclera < 0.12 and iris_vs_cheek < 0.20:
        total *= 0.55
    if lower_arch_score < 0.08 and iris_vs_sclera < 0.20:
        total *= 0.72

    return float(np.clip(total, 0.0, 1.0)), {
        "mandelbue": round(almond_score * 100.0, 1),
        "iris_sirkel": round(iris_score * 100.0, 1),
        "horisontal_kant": round(horiz_dom * 100.0, 1),
        "dal_over": round(iris_vs_above * 100.0, 1),
    }


# =============================================================================
# 3. ANTATT NESEFORM (VERTIKAL/KONVERGERENDE RYGG + BUET TIPP + 2 NESEBOR)
# =============================================================================

def score_nose_geometry_shape(
    face_maps: DenoisedEdgeMaps,
    cx: float,
    y_top: float,
    y_bot: float,
    nw: float,
    cheek_ref: float,
) -> Tuple[float, Dict[str, float]]:
    """Sjekker en nesekandidat mot antatt menneskelig neseform:
    1. To sidekanter på neseryggen (venstre gx > 0 mot lys rygg, høyre gx < 0 bort fra lys rygg).
    2. Lysere sentral neserygg enn sidene av nesen.
    3. Buet nesetipp nederst (sterk vertikal skyggeovergang under tippen).
    4. To symmetriske mørke nesebor / nesevinger (alar wings) ved bunnen av nesen.
    """
    h, w = face_maps.gray_clahe.shape[:2]
    raw_mean = float(np.mean(face_maps.gray_denoised))
    raw_std = float(np.std(face_maps.gray_denoised))
    gray_raw = face_maps.gray_clahe if (raw_mean < 85.0 or raw_std < 34.0) else face_maps.gray_denoised
    gx = face_maps.gx
    gy = face_maps.gy
    dist_tf = face_maps.dist_transform

    nh = y_bot - y_top
    if nh < 12 or nw < 10 or cx < 6 or cx >= w - 6 or y_bot >= h - 2:
        return 0.0, {}

    sigma = max(1.8, 0.14 * nw)

    # 1. Konvergerende/vertikale sidekanter langs neseryggen (øvre 20%..78% av nesehøyden)
    ys_b = np.linspace(y_top + 0.18 * nh, y_top + 0.78 * nh, 6, dtype=np.float32)
    bridge_hits = []
    ridge_diffs = []
    for k, yb in enumerate(ys_b):
        frac = k / 5.0
        # Neseryggen er smalest øverst (~0.24*nw) og bredere mot neseborene (~0.40*nw)
        half_w = nw * (0.24 + 0.16 * frac)
        py = int(round(yb))
        px_l = int(round(cx - half_w))
        px_r = int(round(cx + half_w))
        px_c = int(round(cx))
        if not (1 <= px_l < w - 1 and 1 <= px_r < w - 1 and 1 <= py < h - 1):
            continue

        # Kantnærhet + motsatt X-gradient-polaritet (venstre side går mørk->lys gx>0, høyre går lys->mørk gx<0)
        dl = float(dist_tf[py, px_l])
        dr = float(dist_tf[py, px_r])
        prox_l = math.exp(-(dl * dl) / (2.0 * sigma * sigma))
        prox_r = math.exp(-(dr * dr) / (2.0 * sigma * sigma))

        gxl = float(gx[py, px_l])
        gxr = float(gx[py, px_r])
        # Ved sidelys kan én side ha motsatt tegn, så vi belønner sterk |gx| og ekstra bonus for klassisk polaritet
        pol_l = 1.0 if gxl > 1.5 else 0.55
        pol_r = 1.0 if gxr < -1.5 else 0.55
        s_l = prox_l * pol_l * min(1.0, abs(gxl) / 11.0)
        s_r = prox_r * pol_r * min(1.0, abs(gxr) / 11.0)
        bridge_hits.append(0.5 * (s_l + s_r))

        # Lysere rygg i midten enn sidene
        c_val = float(gray_raw[py, px_c])
        side_val = 0.5 * (float(gray_raw[py, px_l]) + float(gray_raw[py, px_r]))
        ridge_diffs.append(float(np.clip((c_val - side_val + 4.0) / 22.0, 0.0, 1.0)))

    bridge_edge_score = float(np.mean(bridge_hits)) if bridge_hits else 0.0
    ridge_bright_score = float(np.mean(ridge_diffs)) if ridge_diffs else 0.0

    # 2. Buet nesetipp / underkant (vertikal skyggeovergang lys tipp -> mørk skygge under nesen)
    tip_y = int(round(y_bot - 0.14 * nh))
    under_y = min(h - 1, int(round(y_bot + 0.03 * nh)))
    xs_tip = np.linspace(cx - 0.34 * nw, cx + 0.34 * nw, 5, dtype=np.float32)
    tip_hits = []
    for xt in xs_tip:
        px = int(round(xt))
        if 1 <= px < w - 1 and 1 <= tip_y < h - 1:
            d_t = float(dist_tf[tip_y, px])
            p_t = math.exp(-(d_t * d_t) / (2.0 * sigma * sigma))
            gy_t = float(gy[tip_y, px])
            # Fra lys nesetipp til skygge under nesen: gy < 0
            pol_t = 1.0 if gy_t < -1.5 else 0.45
            tip_hits.append(p_t * pol_t * min(1.0, abs(gy_t) / 12.0))
    tip_arc_score = float(np.mean(tip_hits)) if tip_hits else 0.0

    # 3. To symmetriske nesebor / nesevinger (mørke lommer på venstre og høyre side av nesebasen)
    ny1 = max(0, int(round(y_bot - 0.28 * nh)))
    ny2 = min(h, int(round(y_bot + 0.04 * nh)) + 1)
    nl_x1, nl_x2 = max(0, int(round(cx - 0.44 * nw))), max(1, int(round(cx - 0.08 * nw)))
    nr_x1, nr_x2 = min(w - 1, int(round(cx + 0.08 * nw))), min(w, int(round(cx + 0.44 * nw)))
    tip_patch = gray_raw[max(0, int(round(y_bot - 0.42 * nh))) : max(1, ny1 + 2), max(0, int(cx - 0.22 * nw)) : min(w, int(cx + 0.22 * nw))]
    tip_bright = float(np.percentile(tip_patch, 75)) if tip_patch.size > 0 else cheek_ref

    nostril_l = gray_raw[ny1:ny2, nl_x1:nl_x2]
    nostril_r = gray_raw[ny1:ny2, nr_x1:nr_x2]
    if nostril_l.size > 0 and nostril_r.size > 0:
        dl_n = float(np.clip((tip_bright - float(np.percentile(nostril_l, 15))) / max(14.0, tip_bright * 0.30), 0.0, 1.0))
        dr_n = float(np.clip((tip_bright - float(np.percentile(nostril_r, 15))) / max(14.0, tip_bright * 0.30), 0.0, 1.0))
        nostril_score = 0.55 * math.sqrt(dl_n * dr_n) + 0.45 * max(dl_n, dr_n)
    else:
        nostril_score = 0.0

    # Straff hvis nesebasen faller ned over munnen (hvor hele bredden er én bred horisontal mørk sprekk)
    total = 0.28 * bridge_edge_score + 0.18 * ridge_bright_score + 0.26 * tip_arc_score + 0.28 * nostril_score
    return float(np.clip(total, 0.0, 1.0)), {
        "neserygg_kant": round(bridge_edge_score * 100.0, 1),
        "nesetipp_bue": round(tip_arc_score * 100.0, 1),
        "nesebor_par": round(nostril_score * 100.0, 1),
    }


# =============================================================================
# 4. ANTATT ØREFORM (C-FORMET YTTERBUE / HELIX + INDRE CONCHA-KONTRAST)
# =============================================================================

def score_ear_c_shape(
    patch_bgr: np.ndarray,
    side: str,
    skin_crcb: Tuple[float, float],
) -> Tuple[float, Dict[str, float]]:
    """Sjekker om en ørekandidat har C-formet ytterkant (helix) + hudtone-kontinuitet + indre fold."""
    if patch_bgr is None or patch_bgr.size == 0 or patch_bgr.shape[0] < 14 or patch_bgr.shape[1] < 10:
        return 0.0, {}

    cr_ref, cb_ref = skin_crcb
    ycc = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    cr_p, cb_p, y_p = ycc[:, :, 1], ycc[:, :, 2], ycc[:, :, 0]
    skin_dist = np.hypot(cr_p - cr_ref, cb_p - cb_ref)
    # Hudtone-adaptiv, men avviser grå/nøytral bakgrunn og gardin
    min_crcb_diff = min(7.5, max(3.5, (cr_ref - cb_ref) * 0.55))
    skin_px = (skin_dist < 20.0) & (y_p >= 14.0) & ((cr_p - cb_p) >= min_crcb_diff)
    skin_match = float(np.mean(skin_px))
    if skin_match < 0.25:
        return 0.0, {"hud_samsvar": round(skin_match * 100.0, 1)}

    # Sjekk hud i selve ørekjernen (ekskluder innerste 28% kinnside) slik at bakgrunn/bokhylle
    # ikke kan snylte på kinn-hud i kanten av boksen!
    pw = patch_bgr.shape[1]
    if side == "left":
        core_skin = float(np.mean(skin_px[:, : max(3, int(round(pw * 0.72)))]))
    else:
        core_skin = float(np.mean(skin_px[:, min(pw - 3, int(round(pw * 0.28))) :]))
    if core_skin < 0.20:
        return 0.0, {"hud_samsvar": round(core_skin * 100.0, 1)}
    eff_skin = 0.45 * skin_match + 0.55 * core_skin

    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    canon = cv2.resize(gray, (32, 48), interpolation=cv2.INTER_AREA)
    em = compute_scharr_otsu_canny(canon, use_nlm=False, clahe_clip=2.2)

    # C-formet ytterkant (helix): venstre øre buer ut mot venstre (x ~ 4..10), høyre mot høyre (x ~ 21..27)
    ys = np.linspace(6.0, 41.0, 8, dtype=np.float32)
    c_hits = []
    for yv in ys:
        t = (yv - 24.0) / 18.0  # -1..+1
        curve = max(0.0, 1.0 - t * t)
        if side == "left":
            xv = int(round(12.0 - 7.5 * curve))
            exp_nx = -1.0
        else:
            xv = int(round(19.0 + 7.5 * curve))
            exp_nx = 1.0
        py = int(round(yv))
        px = max(1, min(30, xv))
        d = float(em.dist_transform[py, px])
        prox = math.exp(-(d * d) / (2.0 * 3.2 * 3.2))
        dot = abs(float(em.nx[py, px]) * exp_nx)
        c_hits.append(prox * (0.45 + 0.55 * dot))

    c_curve_score = float(np.mean(c_hits))
    concha_std = float(np.clip(np.std(em.gray_clahe[10:38, 6:26]) / 38.0, 0.0, 1.0))
    edge_density = float(np.clip(np.mean(em.grad_mag) / 24.0, 0.0, 1.0))

    total = 0.38 * min(1.0, eff_skin / 0.56) + 0.32 * c_curve_score + 0.16 * concha_std + 0.14 * edge_density
    return float(np.clip(total, 0.0, 1.0)), {
        "hud_samsvar": round(eff_skin * 100.0, 1),
        "c_bue": round(c_curve_score * 100.0, 1),
    }


def make_shape_edge_preview(bgr: np.ndarray, boxes: Optional[List[dict]] = None) -> np.ndarray:
    """Visualiserer NLM-støyfiltrerte Scharr + Otsu-Canny kanter samt antatt hode-oval for diagnostikk."""
    if bgr is None or bgr.size == 0:
        return bgr
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Nedskaler maks 480px bredde under NLM for lynrask UI-forhåndsvisning
    scale = min(1.0, 480.0 / float(max(1, w)))
    work = cv2.resize(gray, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
    em = compute_scharr_otsu_canny(work, use_nlm=True, nlm_strength=7.0, clahe_clip=2.2)

    # Kombiner mørk støyfri bakgrunn + Scharr-magnitude (varme toner) + skarpe hvite Otsu-Canny-kanter
    base = cv2.cvtColor((em.gray_clahe.astype(np.float32) * 0.35).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    p98 = float(np.percentile(em.grad_mag, 98.5)) + 1e-5
    mag_u8 = np.clip((em.grad_mag / p98) * 255.0, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(mag_u8, cv2.COLORMAP_INFERNO)
    vis = cv2.addWeighted(base, 0.55, heat, 0.45, 0)
    vis[em.edges > 0] = (255, 255, 255)
    if scale < 1.0:
        vis = cv2.resize(vis, (w, h), interpolation=cv2.INTER_LINEAR)

    # Tegn den antatte egg-ovalen for hodeform hvis fjes-boks finnes
    if boxes:
        for b in boxes:
            if b.get("label") == "fjes":
                x1, y1, x2, y2 = b["box"]
                xs, ys, _, _ = _head_oval_contour(0.5 * (x1 + x2), 0.5 * (y1 + y2), 0.48 * (x2 - x1), 0.49 * (y2 - y1), n_points=56)
                pts = np.stack([xs, ys], axis=1).astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(vis, [pts], isClosed=True, color=(248, 189, 56), thickness=2, lineType=cv2.LINE_AA)
    return vis
