"""Forhåndskunnskap (anatomiske og fotometriske egenskaper) for Fjes, Øye, Nese og Øre.

Erstatter behovet for manuell annotering og eliminerer kaotiske falske funn (som hender
eller bakgrunn) ved å definere eksplisitte, transparente strukturegenskaper uten
ferdigtrente nevrale nettverk:

1. Fjes:
   - Kompakt hodesilhuett (flernivå hudkrominans + LAB-forgrunn, hals trimmet bort)
   - Belysningsinvariant bilateral symmetri på kantenergi (tåler sidelys og skygger!)
   - Indre T-sone-kadens: parvise mørke øyne i øvre halvdel + horisontale øyekanter +
     vertikal neserygg + munnlinje under
   - Avviser hender, armer og vegg/sofa som mangler ansiktets symmetriske delstruktur

2. Øyne (parvis):
   - Horisontalt paret i øvre ansiktsbånd (v ~ 24%–49%), symmetrisk om midtlinjen
   - Mørk iris/vippekjerne relativt til kinn-hud og sterk horisontal kantenergi (|gy| > |gx|)
   - Parvis samsvar: jevn høyde, anatomisk øyeavstand og positiv speilkorrelasjon

3. Nese:
   - Sentrert mellom øyeparet rett under øyelinjen
   - Vertikal neserygg (|gx|) + mørkere nesebor-/tippskygge nederst

4. Ører:
   - Forankret langs hodets venstre/høyre ytterkant i øye-til-nese-høyde (v ~ 34%–68%)
   - Hudtone-kontinuitet mot kinnet (avviser sofa/vegg) og C-formet indre øre-kontrast
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .detector import compute_iou


@dataclass
class PartAnatomyScore:
    label: str
    box: List[int]
    score: float
    passed: bool
    reasons: List[str] = field(default_factory=list)
    side: Optional[str] = None


@dataclass
class FaceDiscoveryResult:
    """Resultat av automatisk anatomibasert oppdaging i ett bilde (uten manuell merking)."""

    found: bool
    face_score: float
    boxes: List[dict] = field(default_factory=list)
    parts: List[PartAnatomyScore] = field(default_factory=list)
    face_metrics: Dict[str, float] = field(default_factory=dict)
    summary: str = ""


# Eksplisitte menneskelige anatomibegrensninger per ansikt (håndheves ALLTID ved auto-detektering)
HUMAN_PART_LIMITS = {
    "oye": {"max_total": 2, "max_left": 1, "max_right": 1},
    "nese": {"max_total": 1},
    "ore": {"max_total": 2, "max_left": 1, "max_right": 1},
}


def enforce_human_anatomy_limits(
    face_box: List[int],
    parts: List[dict],
) -> List[dict]:
    """Håndhever streng menneskelig anatomi per fjes:
    - Maks 2 øyne (maks 1 venstre + maks 1 høyre, ikke-overlappende, plausibel avstand/høyde)
    - Maks 1 nese (høyest rangering, under øyelinjen)
    - Maks 2 ører (maks 1 venstre + maks 1 høyre, ikke overlappende med øyne eller nese)
    """
    fx1, fy1, fx2, fy2 = [float(v) for v in face_box]
    fw = max(16.0, fx2 - fx1)
    fh = max(16.0, fy2 - fy1)
    face_mid_x = 0.5 * (fx1 + fx2)

    eyes_in = [dict(p, box=list(p["box"])) for p in parts if p.get("label") == "oye"]
    noses_in = [dict(p, box=list(p["box"])) for p in parts if p.get("label") == "nese"]
    ears_in = [dict(p, box=list(p["box"])) for p in parts if p.get("label") == "ore"]

    # --- 1. ØYNE: maks 1 venstre + maks 1 høyre (maks 2 totalt) ---
    left_eyes = sorted(
        [e for e in eyes_in if 0.5 * (e["box"][0] + e["box"][2]) <= face_mid_x],
        key=lambda d: float(d.get("score", 0.0)),
        reverse=True,
    )
    right_eyes = sorted(
        [e for e in eyes_in if 0.5 * (e["box"][0] + e["box"][2]) > face_mid_x],
        key=lambda d: float(d.get("score", 0.0)),
        reverse=True,
    )

    chosen_eyes: List[dict] = []
    if left_eyes and right_eyes:
        best_pair: Optional[Tuple[dict, dict]] = None
        best_pair_score = -1.0
        for le in left_eyes[:3]:
            lcx = 0.5 * (le["box"][0] + le["box"][2])
            lcy = 0.5 * (le["box"][1] + le["box"][3])
            for re in right_eyes[:3]:
                rcx = 0.5 * (re["box"][0] + re["box"][2])
                rcy = 0.5 * (re["box"][1] + re["box"][3])
                if compute_iou(tuple(le["box"]), tuple(re["box"])) > 0.12:
                    continue
                if (rcx - lcx) < fw * 0.14:
                    continue
                if abs(lcy - rcy) > fh * 0.24:
                    continue
                sc = float(le.get("score", 0.0)) + float(re.get("score", 0.0)) - 0.8 * (abs(lcy - rcy) / fh)
                if sc > best_pair_score:
                    best_pair_score = sc
                    best_pair = (le, re)
        if best_pair is not None:
            le, re = best_pair
            le["side"] = "left"
            re["side"] = "right"
            chosen_eyes = [le, re]
        else:
            best_single = max(left_eyes[0], right_eyes[0], key=lambda d: float(d.get("score", 0.0)))
            best_single["side"] = "left" if 0.5 * (best_single["box"][0] + best_single["box"][2]) <= face_mid_x else "right"
            chosen_eyes = [best_single]
    elif left_eyes:
        le = left_eyes[0]
        le["side"] = "left"
        chosen_eyes = [le]
    elif right_eyes:
        re = right_eyes[0]
        re["side"] = "right"
        chosen_eyes = [re]

    # --- 2. NESE: maks 1 totalt (høyest rangering, anatomisk under øyelinjen) ---
    eye_min_y = min(0.5 * (e["box"][1] + e["box"][3]) for e in chosen_eyes) if chosen_eyes else (fy1 + fh * 0.28)
    valid_noses: List[Tuple[float, dict]] = []
    for n in sorted(noses_in, key=lambda d: float(d.get("score", 0.0)), reverse=True):
        ncx = 0.5 * (n["box"][0] + n["box"][2])
        ncy = 0.5 * (n["box"][1] + n["box"][3])
        if ncy < eye_min_y - fh * 0.04:
            continue
        if any(compute_iou(tuple(n["box"]), tuple(e["box"])) > 0.35 for e in chosen_eyes):
            continue
        n_rank = float(n.get("score", 0.0)) - 0.25 * (abs(ncx - face_mid_x) / fw)
        valid_noses.append((n_rank, n))
    chosen_nose: List[dict] = [max(valid_noses, key=lambda item: item[0])[1]] if valid_noses else []

    # --- 3. ØRER: maks 1 venstre + maks 1 høyre (maks 2 totalt, aldri over øyne/nese) ---
    left_ears: List[dict] = []
    right_ears: List[dict] = []
    for er in sorted(ears_in, key=lambda d: float(d.get("score", 0.0)), reverse=True):
        if any(compute_iou(tuple(er["box"]), tuple(e["box"])) > 0.18 for e in chosen_eyes):
            continue
        if any(compute_iou(tuple(er["box"]), tuple(n["box"])) > 0.18 for n in chosen_nose):
            continue
        ecx = 0.5 * (er["box"][0] + er["box"][2])
        if ecx <= face_mid_x:
            er["side"] = "left"
            left_ears.append(er)
        else:
            er["side"] = "right"
            right_ears.append(er)

    chosen_ears: List[dict] = []
    if left_ears:
        chosen_ears.append(left_ears[0])
    if right_ears:
        if not chosen_ears or compute_iou(tuple(chosen_ears[0]["box"]), tuple(right_ears[0]["box"])) <= 0.10:
            chosen_ears.append(right_ears[0])

    return chosen_eyes[:2] + chosen_nose[:1] + chosen_ears[:2]


class AnatomicalPriorEngine:
    """Regel- og egenskapssjekker for Fjes, Øyne, Nese og Øre (0 ferdigtrente modeller)."""

    def __init__(self) -> None:
        self._clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(6, 6))

    # =========================================================================
    # 1. FLERNIVÅ KANDIDAT-FINNING FOR HODE / FJES
    # =========================================================================

    def _find_head_candidates(
        self,
        bgr: np.ndarray,
        max_candidates: int = 8,
    ) -> List[Tuple[List[int], Tuple[float, float]]]:
        """Samler unike hodekandidater på tvers av flere hudterskler + LAB-fallback."""
        h_orig, w_orig = bgr.shape[:2]
        work_w = 320
        work_h = max(120, min(320, int(round(320 * (h_orig / float(max(1, w_orig)))))))
        small = cv2.resize(bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
        denoised = cv2.GaussianBlur(small, (5, 5), 0.9)

        ycrcb = cv2.cvtColor(denoised, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        y_ch, cr, cb = cv2.split(ycrcb)
        gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
        clahe_g = self._clahe.apply(gray)
        grad = np.hypot(cv2.Sobel(clahe_g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(clahe_g, cv2.CV_32F, 0, 1, ksize=3))

        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))

        raw_cands: List[Tuple[float, List[int], Tuple[float, float]]] = []
        sx = w_orig / float(work_w)
        sy = h_orig / float(work_h)

        # Samle kandidater fra ALLE hudterskler (håndterer både kalde webkameraer og varme vegger/lamper!)
        for boost in (0.0, 5.0, 10.0, 14.0):
            skin = (
                (y_ch >= 22)
                & (cr >= 133.0 + boost) & (cr <= 184.0)
                & (cb >= 74.0) & (cb <= 130.0)
                & ((cr - cb) >= 10.5 + boost)
            ).astype(np.uint8) * 255
            mask = cv2.morphologyEx(skin, cv2.MORPH_OPEN, k_open)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
            if np.count_nonzero(mask) > 0.62 * work_h * work_w:
                continue
            for sc, (x1, y1, x2, y2), crcb in self._extract_components(mask, grad, cr, cb, work_w, work_h):
                bh, bw = y2 - y1, x2 - x1
                fx1 = max(0, int(round((x1 - bw * 0.03) * sx)))
                fy1 = max(0, int(round((y1 - bh * 0.14) * sy)))
                fx2 = min(w_orig, int(round((x2 + bw * 0.03) * sx)))
                fy2 = min(h_orig, int(round((y2 + bh * 0.04) * sy)))
                raw_cands.append((sc, [fx1, fy1, fx2, fy2], crcb))

        # LAB-forgrunnsfallback (for veldig mørke / fargefattige bilder)
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB).astype(np.float32)
        border = np.concatenate(
            [
                lab[0:10, :, :].reshape(-1, 3),
                lab[0 : int(work_h * 0.65), 0:10, :].reshape(-1, 3),
                lab[0 : int(work_h * 0.65), -10:, :].reshape(-1, 3),
            ],
            axis=0,
        )
        bg_med = np.median(border, axis=0)
        bg_mad = np.maximum(6.0, np.median(np.abs(border - bg_med), axis=0) * 1.4826)
        dist = np.sqrt(np.sum(((lab - bg_med) / (bg_mad + 5.0)) ** 2, axis=2))
        fg = (dist > 2.6).astype(np.uint8) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_close)
        for sc, (x1, y1, x2, y2), crcb in self._extract_components(fg, grad, cr, cb, work_w, work_h):
            bh, bw = y2 - y1, x2 - x1
            fx1 = max(0, int(round((x1 - bw * 0.03) * sx)))
            fy1 = max(0, int(round((y1 - bh * 0.10) * sy)))
            fx2 = min(w_orig, int(round((x2 + bw * 0.03) * sx)))
            fy2 = min(h_orig, int(round((y2 + bh * 0.04) * sy)))
            raw_cands.append((sc * 0.85, [fx1, fy1, fx2, fy2], crcb))

        # Dedupliser nesten identiske bokser (IoU > 0.78)
        raw_cands.sort(key=lambda item: item[0], reverse=True)
        unique: List[Tuple[List[int], Tuple[float, float]]] = []
        for _, box, crcb in raw_cands:
            if all(compute_iou(tuple(box), tuple(ub)) < 0.78 for ub, _ in unique):
                unique.append((box, crcb))
                if len(unique) >= max_candidates:
                    break
        return unique

    @staticmethod
    def _extract_components(
        mask: np.ndarray,
        grad: np.ndarray,
        cr: np.ndarray,
        cb: np.ndarray,
        w: int,
        h: int,
    ) -> List[Tuple[float, Tuple[int, int, int, int], Tuple[float, float]]]:
        frame_area = float(w * h)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out = []
        for lbl in range(1, num_labels):
            x, y, bw, bh, area = stats[lbl]
            af = area / frame_area
            if af < 0.025 or af > 0.62 or bw < 26 or bh < 30 or bw > w * 0.85:
                continue
            cx_n = centroids[lbl][0] / float(w)
            cy_n = centroids[lbl][1] / float(h)
            if cy_n > 0.86 or cy_n < 0.10:
                continue
            aspect = bh / float(max(1, bw))
            if aspect < 0.55 or aspect > 2.6:
                continue

            comp = (labels == lbl).astype(np.uint8) * 255
            ys = np.where(np.any(comp > 0, axis=1))[0]
            if len(ys) == 0:
                continue
            yt, yb = int(ys[0]), int(ys[-1])
            row_w = np.sum(comp > 0, axis=1)
            mid_end = min(h, yt + max(16, int((yb - yt) * 0.55)))
            face_w = float(np.percentile(row_w[yt:mid_end], 85))
            max_h = int(round(max(32.0, face_w * 1.38)))
            s_lo = min(yb, yt + int(face_w * 0.88))
            s_hi = min(yb, yt + int(face_w * 1.45))
            cut_y = min(yb + 1, yt + max_h)
            if s_hi > s_lo + 4:
                neck_rel = int(np.argmin(row_w[s_lo:s_hi]))
                if row_w[s_lo + neck_rel] < face_w * 0.74:
                    cut_y = min(cut_y, s_lo + neck_rel)
            comp[cut_y:, :] = 0

            ys2, xs2 = np.where(comp > 0)
            if len(xs2) < 120:
                continue
            x1, x2 = int(xs2.min()), int(xs2.max()) + 1
            y1, y2 = int(ys2.min()), int(ys2.max()) + 1
            bw2, bh2 = x2 - x1, y2 - y1
            if bw2 < 24 or bh2 < 28:
                continue

            sub_m = comp[y1:y2, x1:x2] > 0
            inner = cv2.erode(sub_m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
            edge_e = float(np.mean(grad[y1:y2, x1:x2][inner])) if np.count_nonzero(inner) > 40 else float(np.mean(grad[y1:y2, x1:x2][sub_m]))
            cr_med = float(np.median(cr[y1:y2, x1:x2][sub_m]))
            cb_med = float(np.median(cb[y1:y2, x1:x2][sub_m]))

            fill = np.count_nonzero(sub_m) / float(max(1, bw2 * bh2))
            center_b = 1.0 - 0.45 * abs(cx_n - 0.5) - 0.40 * abs(cy_n - 0.46)
            score = (af ** 0.55) * max(0.2, center_b) * max(0.3, fill) * float(np.clip(edge_e / 30.0, 0.25, 2.2))
            out.append((score, (x1, y1, x2, y2), (cr_med, cb_med)))
        return out

    # =========================================================================
    # 2. EGENSKAPSSJEKK FOR FJES (AVVISER HENDER, ARMER OG BAKGRUNN!)
    # =========================================================================

    def score_face_anatomy(
        self,
        bgr: np.ndarray,
        box: List[int],
    ) -> Tuple[float, Dict[str, float], List[str]]:
        """Vurderer om en boks faktisk har egenskapene til et menneskefjes (og ikke f.eks. en hånd)."""
        h_img, w_img = bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw < 32 or bh < 36:
            return 0.0, {}, ["For liten boks"]

        aspect = bh / float(bw)
        if aspect < 0.70 or aspect > 1.80:
            return 0.05, {"aspect": aspect}, [f"Urealistisk formforhold ({aspect:.2f})"]

        roi_bgr = bgr[y1:y2, x1:x2]
        canon_w, canon_h = 96, 112
        roi_small = cv2.resize(roi_bgr, (canon_w, canon_h), interpolation=cv2.INTER_AREA)
        gray_raw = cv2.cvtColor(roi_small, cv2.COLOR_BGR2GRAY)
        gray = self._clahe.apply(gray_raw)

        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        abs_gx = np.abs(gx)
        abs_gy = np.abs(gy)
        grad_mag = cv2.GaussianBlur(np.hypot(gx, gy), (7, 7), 1.6)

        # Egenskap A: Belysningsinvariant bilateral symmetri på kantenergi (tåler sidelys og skygge!)
        g_inner = grad_mag[int(canon_h * 0.20) : int(canon_h * 0.84), int(canon_w * 0.14) : int(canon_w * 0.86)]
        g_flip = cv2.flip(g_inner, 1)
        g_std = float(np.std(g_inner))
        if g_std > 2.0:
            sym_corr = float(np.mean((g_inner - np.mean(g_inner)) * (g_flip - np.mean(g_flip))) / (g_std * g_std + 1e-5))
        else:
            sym_corr = 0.0
        sym_score = float(np.clip((sym_corr - 0.12) / 0.55, 0.0, 1.0))

        # Egenskap B: Parvis mørk øye-kontrast relativt til kinn-hud (hver halvdel mot sin egen kinn-referanse -> tåler sidelys!)
        cheek_l = gray_raw[int(canon_h * 0.48) : int(canon_h * 0.66), int(canon_w * 0.16) : int(canon_w * 0.48)]
        cheek_r = gray_raw[int(canon_h * 0.48) : int(canon_h * 0.66), int(canon_w * 0.52) : int(canon_w * 0.84)]
        skin_l = float(np.percentile(cheek_l, 70))
        skin_r = float(np.percentile(cheek_r, 70))

        eye_l = gray_raw[int(canon_h * 0.24) : int(canon_h * 0.48), int(canon_w * 0.16) : int(canon_w * 0.46)]
        eye_r = gray_raw[int(canon_h * 0.24) : int(canon_h * 0.48), int(canon_w * 0.54) : int(canon_w * 0.84)]
        # Tåler også 15–35° hodesving (hvor ett øye er sterkere synlig enn det bakerste):
        dark_l = max(0.0, skin_l - float(np.percentile(eye_l, 10))) / max(22.0, skin_l * 0.50)
        dark_r = max(0.0, skin_r - float(np.percentile(eye_r, 10))) / max(22.0, skin_r * 0.50)
        pair_dark = math.sqrt(dark_l * dark_r)
        single_dark = 0.72 * max(dark_l, dark_r) + 0.28 * min(dark_l, dark_r)
        eye_dark_score = float(np.clip(max(pair_dark, single_dark * 0.88), 0.0, 1.0))

        # Egenskap C: Horisontale øyekanter (|gy| > |gx|) i øyebåndet (skiller øyne fra vertikale fingre/vegg!)
        eye_gy = float(np.mean(abs_gy[int(canon_h * 0.24) : int(canon_h * 0.48), int(canon_w * 0.16) : int(canon_w * 0.84)]))
        eye_gx = float(np.mean(abs_gx[int(canon_h * 0.24) : int(canon_h * 0.48), int(canon_w * 0.16) : int(canon_w * 0.84)]))
        eye_horiz_ratio = eye_gy / max(1.0, eye_gx)
        eye_edge_score = float(np.clip((eye_gy / 40.0) * np.clip((eye_horiz_ratio - 0.52) / 0.62, 0.12, 1.35), 0.0, 1.0))

        # Egenskap D: Vertikal T-sone-kadens (neserygg + munnlinje under øynene)
        nose_gx = float(np.mean(abs_gx[int(canon_h * 0.40) : int(canon_h * 0.66), int(canon_w * 0.34) : int(canon_w * 0.66)]))
        mouth_gy = float(np.mean(abs_gy[int(canon_h * 0.66) : int(canon_h * 0.88), int(canon_w * 0.24) : int(canon_w * 0.76)]))
        cadence_score = float(np.clip((min(nose_gx, 50.0) / 32.0) * 0.45 + (min(mouth_gy, 55.0) / 34.0) * 0.55, 0.0, 1.0))

        # Egenskap E: Indre luminans-kontrast (avviser glatte flater / ensfargede hender)
        inner_std = float(np.std(gray_raw[int(canon_h * 0.20) : int(canon_h * 0.82), int(canon_w * 0.16) : int(canon_w * 0.84)]))
        texture_score = float(np.clip((inner_std - 11.0) / 26.0, 0.0, 1.0))

        # Egenskap F: Hudtone-støtte (gir ekstra beskyttelse mot ren bakgrunn, men tillater gråtone)
        ycrcb = cv2.cvtColor(roi_small, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        cr_c, cb_c = ycrcb[:, :, 1], ycrcb[:, :, 2]
        center_skin = (
            (cr_c[20:92, 18:78] >= 131)
            & (cr_c[20:92, 18:78] <= 185)
            & (cb_c[20:92, 18:78] >= 74)
            & (cb_c[20:92, 18:78] <= 132)
            & ((cr_c[20:92, 18:78] - cb_c[20:92, 18:78]) >= 8.0)
        )
        skin_frac = float(np.mean(center_skin))
        skin_mult = 0.72 + 0.28 * float(np.clip(skin_frac / 0.45, 0.0, 1.0))

        # Lavere vekt på speilsymmetri (12%) så 15–35° hodesving godkjennes,
        # men høy vekt på horisontale øyekanter + øyekontrast + T-sone (som hender mangler!)
        total = (
            0.12 * sym_score
            + 0.30 * eye_dark_score
            + 0.28 * eye_edge_score
            + 0.18 * cadence_score
            + 0.12 * texture_score
        ) * skin_mult

        # Straff hardt hvis øyebåndet mangler horisontale øyekanter (skiller ekte ansikt fra hender/vegg!)
        if eye_edge_score < 0.36:
            total *= 0.45
        elif eye_dark_score < 0.22 and eye_edge_score < 0.60:
            total *= 0.55
        if eye_dark_score < 0.40 and eye_edge_score < 0.48:
            total *= 0.58

        metrics = {
            "symmetri": round(sym_score * 100.0, 1),
            "oyepar_kontrast": round(eye_dark_score * 100.0, 1),
            "oyelinje_kant": round(eye_edge_score * 100.0, 1),
            "t_sone": round(cadence_score * 100.0, 1),
            "hud_andel": round(skin_frac * 100.0, 1),
        }
        reasons = [
            f"Symmetri {metrics['symmetri']:.0f}%",
            f"Øyepar {metrics['oyepar_kontrast']:.0f}%",
            f"Øyekant {metrics['oyelinje_kant']:.0f}%",
        ]
        return float(np.clip(total, 0.0, 1.0)), metrics, reasons

    # =========================================================================
    # 3. OPPDAGING AV ØYNE, NESE OG ØRER UT FRA ANATOMISKE EGENSKAPER
    # =========================================================================

    def _discover_eye_pair(
        self,
        gray_raw: np.ndarray,
        gray_clahe: np.ndarray,
        face_box: List[int],
    ) -> Tuple[Optional[PartAnatomyScore], Optional[PartAnatomyScore]]:
        fx1, fy1, fx2, fy2 = face_box
        fw, fh = float(fx2 - fx1), float(fy2 - fy1)
        ch, cw = gray_clahe.shape[:2]

        gx = np.abs(cv2.Sobel(gray_clahe, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(gray_clahe, cv2.CV_32F, 0, 1, ksize=3))

        # Separat kinn-referanse per side så sidelys ikke demper skyggesidens øye!
        skin_l = float(np.percentile(gray_raw[int(ch * 0.48) : int(ch * 0.66), int(cw * 0.16) : int(cw * 0.48)], 68))
        skin_r = float(np.percentile(gray_raw[int(ch * 0.48) : int(ch * 0.66), int(cw * 0.52) : int(cw * 0.84)], 68))
        dark = np.zeros_like(gray_raw, dtype=np.float32)
        half = cw // 2
        dark[:, :half] = np.clip((skin_l - gray_raw[:, :half].astype(np.float32)) / max(22.0, skin_l * 0.50), 0.0, 1.4)
        dark[:, half:] = np.clip((skin_r - gray_raw[:, half:].astype(np.float32)) / max(22.0, skin_r * 0.50), 0.0, 1.4)

        eye_map = (
            np.maximum(0.0, gy - 0.35 * gx) / 60.0
            + 1.35 * (np.maximum(0.0, dark - 0.15) ** 1.4)
        )
        kw = max(9, int(round(cw * 0.22)) | 1)
        kh = max(7, int(round(ch * 0.11)) | 1)
        eye_resp = cv2.boxFilter(eye_map.astype(np.float32), -1, (kw, kh), normalize=True)

        y_lo, y_hi = int(ch * 0.24), int(ch * 0.49)
        lx_lo, lx_hi = int(cw * 0.16), int(cw * 0.45)
        rx_lo, rx_hi = int(cw * 0.55), int(cw * 0.84)

        def top_peaks(x_a: int, x_b: int, n_keep: int = 4) -> List[Tuple[float, int, int]]:
            sub = eye_resp[y_lo:y_hi, x_a:x_b].copy()
            peaks = []
            for _ in range(n_keep):
                _, mv, _, ml = cv2.minMaxLoc(sub)
                if mv <= 0.05:
                    break
                px, py = ml[0] + x_a, ml[1] + y_lo
                peaks.append((float(mv), px, py))
                cv2.rectangle(sub, (max(0, ml[0] - 6), max(0, ml[1] - 5)), (min(sub.shape[1] - 1, ml[0] + 6), min(sub.shape[0] - 1, ml[1] + 5)), 0.0, -1)
            return peaks

        l_peaks = top_peaks(lx_lo, lx_hi)
        r_peaks = top_peaks(rx_lo, rx_hi)
        if not l_peaks or not r_peaks:
            return None, None

        ew = int(round(cw * 0.24))
        eh = int(round(ch * 0.14))
        best_pair_score = -1.0
        best_l = None
        best_r = None

        for ls, lx, ly in l_peaks:
            for rs, rx, ry in r_peaks:
                dy_frac = abs(ly - ry) / float(ch)
                if dy_frac > 0.11:
                    continue
                dx_frac = (rx - lx) / float(cw)
                if dx_frac < 0.24 or dx_frac > 0.62:
                    continue

                lp = gray_clahe[max(0, ly - eh // 2) : min(ch, ly + eh // 2), max(0, lx - ew // 2) : min(cw, lx + ew // 2)]
                rp = gray_clahe[max(0, ry - eh // 2) : min(ch, ry + eh // 2), max(0, rx - ew // 2) : min(cw, rx + ew // 2)]
                pair_corr = 0.35
                if lp.size > 20 and rp.size > 20:
                    rp_f = cv2.flip(cv2.resize(rp, (lp.shape[1], lp.shape[0])), 1).astype(np.float32)
                    lp_f = lp.astype(np.float32)
                    denom = float(np.std(lp_f) * np.std(rp_f)) + 1e-5
                    if denom > 25.0:
                        pair_corr = float(np.mean((lp_f - np.mean(lp_f)) * (rp_f - np.mean(rp_f))) / denom)

                level_bonus = 1.0 - 4.0 * dy_frac
                spacing_bonus = 1.0 - 1.5 * abs(dx_frac - 0.40)
                corr_bonus = 0.55 + 0.45 * float(np.clip(pair_corr, 0.0, 1.0))
                score = (0.5 * (ls + rs)) * max(0.35, level_bonus) * max(0.45, spacing_bonus) * corr_bonus
                if score > best_pair_score:
                    best_pair_score = score
                    best_l = (ls, lx, ly, pair_corr)
                    best_r = (rs, rx, ry, pair_corr)

        if best_l is None or best_r is None:
            return None, None

        def to_eye_score(item: Tuple[float, int, int, float], side: str) -> PartAnatomyScore:
            raw_s, cx_c, cy_c, p_corr = item
            box_w = fw * 0.25
            box_h = fh * 0.145
            cx_o = fx1 + (cx_c / float(cw)) * fw
            cy_o = fy1 + (cy_c / float(ch)) * fh
            box = [
                int(round(cx_o - box_w * 0.5)),
                int(round(cy_o - box_h * 0.5)),
                int(round(cx_o + box_w * 0.5)),
                int(round(cy_o + box_h * 0.5)),
            ]
            conf = float(np.clip(0.35 + 0.42 * min(1.3, raw_s) + 0.22 * max(0.0, p_corr), 0.0, 0.99))
            return PartAnatomyScore(
                label="oye",
                box=box,
                score=conf,
                passed=conf >= 0.46,
                reasons=[f"Øyekontrast {min(100, int(raw_s * 75))}%", f"Par-samsvar {int(max(0, p_corr) * 100)}%"],
                side=side,
            )

        return to_eye_score(best_l, "left"), to_eye_score(best_r, "right")

    def _discover_nose(
        self,
        gray_raw: np.ndarray,
        gray_clahe: np.ndarray,
        face_box: List[int],
        left_eye: Optional[PartAnatomyScore],
        right_eye: Optional[PartAnatomyScore],
    ) -> Optional[PartAnatomyScore]:
        fx1, fy1, fx2, fy2 = face_box
        fw, fh = float(fx2 - fx1), float(fy2 - fy1)
        ch, cw = gray_clahe.shape[:2]

        gx = np.abs(cv2.Sobel(gray_clahe, cv2.CV_32F, 1, 0, ksize=3))
        gy = cv2.Sobel(gray_clahe, cv2.CV_32F, 0, 1, ksize=3)

        if left_eye and right_eye:
            eye_mid_u = (0.5 * (left_eye.box[0] + left_eye.box[2] + right_eye.box[0] + right_eye.box[2]) * 0.5 - fx1) / fw
            eye_mid_v = (0.5 * (left_eye.box[1] + left_eye.box[3] + right_eye.box[1] + right_eye.box[3]) * 0.5 - fy1) / fh
        else:
            eye_mid_u, eye_mid_v = 0.50, 0.37

        cx_lo = max(int(cw * 0.30), int(round((eye_mid_u - 0.11) * cw)))
        cx_hi = min(int(cw * 0.70), int(round((eye_mid_u + 0.11) * cw)))
        yb_lo = max(int(ch * 0.48), int(round((eye_mid_v + 0.15) * ch)))
        yb_hi = min(int(ch * 0.76), int(round((eye_mid_v + 0.34) * ch)))
        if cx_hi <= cx_lo + 2 or yb_hi <= yb_lo + 2:
            return None

        cheek = gray_raw[int(ch * 0.48) : int(ch * 0.66), int(cw * 0.16) : int(cw * 0.84)]
        skin_med = float(np.percentile(cheek, 65))
        dark_nostril = np.clip((skin_med - gray_raw.astype(np.float32)) / max(22.0, skin_med * 0.5), 0.0, 1.3)
        nostril_map = dark_nostril * 1.1 + np.abs(gy) / 65.0
        n_resp = cv2.boxFilter(nostril_map.astype(np.float32), -1, (15, 7), normalize=True)

        best_s = -1.0
        best_xy = (int(round(eye_mid_u * cw)), int(round((eye_mid_v + 0.25) * ch)))
        ridge_energy = 0.0

        for cy_b in range(yb_lo, yb_hi, 2):
            for cx_n in range(cx_lo, cx_hi, 2):
                tip_s = float(n_resp[cy_b, cx_n])
                rt_y1 = max(int(ch * 0.30), cy_b - int(ch * 0.22))
                rt_x1 = max(2, cx_n - 9)
                rt_x2 = min(cw - 2, cx_n + 10)
                r_gx = float(np.mean(gx[rt_y1:cy_b, rt_x1:rt_x2])) / 45.0
                u_dist = abs((cx_n / float(cw)) - eye_mid_u)
                cent_bonus = 1.0 - 2.4 * u_dist
                comb = (0.58 * tip_s + 0.42 * min(1.2, r_gx)) * max(0.5, cent_bonus)
                if comb > best_s:
                    best_s = comb
                    best_xy = (cx_n, cy_b)
                    ridge_energy = r_gx

        nx_c, ny_bot = best_xy
        ny_top = max(int(ch * 0.30), int(round(eye_mid_v * ch)))
        nose_h_px = max(fh * 0.20, ((ny_bot - ny_top) / float(ch)) * fh + fh * 0.05)
        nose_w_px = fw * 0.22
        cx_o = fx1 + (nx_c / float(cw)) * fw
        y_top_o = fy1 + (ny_top / float(ch)) * fh
        y_bot_o = min(fy2 - 4.0, y_top_o + nose_h_px)

        box = [
            int(round(cx_o - nose_w_px * 0.5)),
            int(round(y_top_o)),
            int(round(cx_o + nose_w_px * 0.5)),
            int(round(y_bot_o)),
        ]
        conf = float(np.clip(0.38 + 0.48 * min(1.2, best_s), 0.0, 0.98))
        return PartAnatomyScore(
            label="nese",
            box=box,
            score=conf,
            passed=conf >= 0.46,
            reasons=[f"Neserygg {min(100, int(ridge_energy * 85))}%", f"Nesetipp/bor {min(100, int(best_s * 75))}%"],
        )

    def _discover_ears(
        self,
        bgr: np.ndarray,
        face_box: List[int],
        skin_crcb: Tuple[float, float],
        left_eye: Optional[PartAnatomyScore],
        right_eye: Optional[PartAnatomyScore],
        nose: Optional[PartAnatomyScore],
    ) -> List[PartAnatomyScore]:
        h_img, w_img = bgr.shape[:2]
        fx1, fy1, fx2, fy2 = face_box
        fw, fh = float(fx2 - fx1), float(fy2 - fy1)
        cr_ref, cb_ref = skin_crcb

        if left_eye and right_eye:
            ear_top_y = int(round(0.5 * (left_eye.box[1] + right_eye.box[1])))
        else:
            ear_top_y = int(round(fy1 + fh * 0.34))
        if nose:
            ear_bot_y = int(round(nose.box[3] + fh * 0.04))
        else:
            ear_bot_y = int(round(fy1 + fh * 0.68))

        ear_h = int(round(np.clip(ear_bot_y - ear_top_y, fh * 0.22, fh * 0.33)))
        ear_w = int(round(np.clip(ear_h * 0.56, fw * 0.14, fw * 0.22)))
        ear_cy_ref = int(round(0.5 * (ear_top_y + ear_bot_y)))

        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        ears: List[PartAnatomyScore] = []
        for side in ("left", "right"):
            if side == "left":
                x_centers = [int(round(fx1 + fw * off)) for off in (-0.05, -0.01, 0.03)]
            else:
                x_centers = [int(round(fx2 + fw * off)) for off in (-0.03, 0.01, 0.05)]
            y_centers = [ear_cy_ref + int(round(fh * dy)) for dy in (-0.03, 0.0, 0.03)]

            best_score = -1.0
            best_box = None
            best_reasons: List[str] = []

            for ecx in x_centers:
                for ecy in y_centers:
                    ex1 = max(0, ecx - ear_w // 2)
                    ey1 = max(0, ecy - ear_h // 2)
                    ex2 = min(w_img, ecx + ear_w // 2)
                    ey2 = min(h_img, ecy + ear_h // 2)
                    if (ex2 - ex1) < 10 or (ey2 - ey1) < 16:
                        continue

                    patch_ycc = ycrcb[ey1:ey2, ex1:ex2]
                    cr_p, cb_p, y_p = patch_ycc[:, :, 1], patch_ycc[:, :, 2], patch_ycc[:, :, 0]
                    skin_dist = np.hypot(cr_p - cr_ref, cb_p - cb_ref)
                    skin_match = float(np.mean((skin_dist < 20.0) & (y_p >= 22.0) & ((cr_p - cb_p) >= 8.0)))
                    if skin_match < 0.22:
                        continue

                    ep_gray = self._clahe.apply(gray_full[ey1:ey2, ex1:ex2])
                    egx = np.abs(cv2.Sobel(ep_gray, cv2.CV_32F, 1, 0, ksize=3))
                    egy = np.abs(cv2.Sobel(ep_gray, cv2.CV_32F, 0, 1, ksize=3))
                    helix_score = float(np.clip(np.mean(egx) / 36.0, 0.0, 1.0))
                    curve_score = float(np.clip(np.mean(egy) / 34.0, 0.0, 1.0))
                    std_score = float(np.clip(np.std(ep_gray) / 36.0, 0.0, 1.0))

                    cand_box = [ex1, ey1, ex2, ey2]
                    eye_ref = left_eye if side == "left" else right_eye
                    if eye_ref is not None and compute_iou(tuple(cand_box), tuple(eye_ref.box)) > 0.08:
                        continue

                    score = 0.42 * min(1.0, skin_match / 0.60) + 0.28 * helix_score + 0.15 * curve_score + 0.15 * std_score
                    if score > best_score:
                        best_score = score
                        best_box = cand_box
                        best_reasons = [
                            f"Hud-samsvar {int(skin_match * 100)}%",
                            f"Ørekontur {int(helix_score * 100)}%",
                        ]

            if best_box is not None and best_score >= 0.44:
                ears.append(
                    PartAnatomyScore(
                        label="ore",
                        box=best_box,
                        score=float(np.clip(best_score, 0.0, 0.96)),
                        passed=True,
                        reasons=best_reasons,
                        side=side,
                    )
                )

        return ears

    # =========================================================================
    # 4. FULL AUTOMATISK OPPDAGING (NULL MANUELL ANNOTERING!)
    # =========================================================================

    def discover_in_image(self, bgr: np.ndarray, min_face_score: float = 0.45) -> FaceDiscoveryResult:
        """Oppdager Fjes, Øyne, Nese og Ører automatisk ut fra anatomiske forhåndskrav."""
        if bgr is None or bgr.size == 0:
            return FaceDiscoveryResult(found=False, face_score=0.0, summary="Tomt bilde")

        cands = self._find_head_candidates(bgr, max_candidates=8)
        if not cands:
            return FaceDiscoveryResult(found=False, face_score=0.0, summary="Fant ingen hodekandidat")

        best_face = None
        best_score = -1.0
        best_metrics: Dict[str, float] = {}
        best_reasons: List[str] = []
        best_crcb = (146.0, 114.0)

        for fbox, crcb in cands:
            fscore, fmetrics, freasons = self.score_face_anatomy(bgr, fbox)
            if fscore > best_score:
                best_score = fscore
                best_face = fbox
                best_metrics = fmetrics
                best_reasons = freasons
                best_crcb = crcb

        if best_face is None or best_score < min_face_score:
            return FaceDiscoveryResult(
                found=False,
                face_score=max(0.0, best_score),
                face_metrics=best_metrics,
                summary=f"Ingen kandidat besto anatomisjekk for Fjes (beste: {int(max(0, best_score)*100)}% < {int(min_face_score*100)}%)",
            )

        fx1, fy1, fx2, fy2 = best_face
        roi_bgr = bgr[fy1:fy2, fx1:fx2]
        roi_small = cv2.resize(roi_bgr, (96, 112), interpolation=cv2.INTER_AREA)
        gray_raw = cv2.cvtColor(roi_small, cv2.COLOR_BGR2GRAY)
        gray_clahe = self._clahe.apply(gray_raw)

        parts: List[PartAnatomyScore] = [
            PartAnatomyScore(label="fjes", box=best_face, score=best_score, passed=True, reasons=best_reasons)
        ]

        eye_l, eye_r = self._discover_eye_pair(gray_raw, gray_clahe, best_face)
        if eye_l and eye_l.passed:
            parts.append(eye_l)
        if eye_r and eye_r.passed:
            parts.append(eye_r)

        nose = self._discover_nose(gray_raw, gray_clahe, best_face, eye_l, eye_r)
        if nose and nose.passed:
            parts.append(nose)

        ears = self._discover_ears(bgr, best_face, best_crcb, eye_l, eye_r, nose)
        parts.extend(ears)

        raw_part_dicts = [
            {
                "label": p.label,
                "box": list(p.box),
                "score": round(p.score, 3),
                "auto": True,
                "side": p.side,
                "reasons": list(p.reasons),
            }
            for p in parts
            if p.label != "fjes"
        ]
        enforced_parts = enforce_human_anatomy_limits(best_face, raw_part_dicts)
        face_dict = {
            "label": "fjes",
            "box": list(best_face),
            "score": round(best_score, 3),
            "auto": True,
            "side": None,
            "reasons": list(best_reasons),
        }
        boxes = [face_dict] + enforced_parts
        parts = [
            PartAnatomyScore(
                label=b["label"],
                box=list(b["box"]),
                score=float(b["score"]),
                passed=True,
                reasons=list(b.get("reasons", [])),
                side=b.get("side"),
            )
            for b in boxes
        ]
        summary = (
            f"Auto-verifisert Fjes ({int(best_score*100)}%) • "
            f"Øyne: {sum(1 for b in enforced_parts if b['label']=='oye')}/2 • "
            f"Nese: {sum(1 for b in enforced_parts if b['label']=='nese')}/1 • "
            f"Ører: {sum(1 for b in enforced_parts if b['label']=='ore')}/2"
        )
        return FaceDiscoveryResult(
            found=True,
            face_score=best_score,
            boxes=boxes,
            parts=parts,
            face_metrics=best_metrics,
            summary=summary,
        )

    # =========================================================================
    # 5. KRYSS-SJEKK AV HOG-DETEKSJONER MOT ANATOMISKE EGENSKAPER (LIVE & VERIFISERING)
    # =========================================================================

    def _score_part_candidate(
        self,
        bgr: np.ndarray,
        part_det: dict,
        face_box: List[int],
        skin_crcb: Tuple[float, float],
    ) -> float:
        h_img, w_img = bgr.shape[:2]
        lbl = part_det["label"]
        x1, y1, x2, y2 = [int(v) for v in part_det["box"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw < 8 or bh < 8:
            return 0.0

        fx1, fy1, fx2, fy2 = face_box
        fw = max(16.0, float(fx2 - fx1))
        fh = max(16.0, float(fy2 - fy1))
        u = (0.5 * (x1 + x2) - fx1) / fw
        v = (0.5 * (y1 + y2) - fy1) / fh

        patch_bgr = bgr[y1:y2, x1:x2]
        patch_gray = self._clahe.apply(cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY))
        gx = float(np.mean(np.abs(cv2.Sobel(patch_gray, cv2.CV_32F, 1, 0, ksize=3))))
        gy = float(np.mean(np.abs(cv2.Sobel(patch_gray, cv2.CV_32F, 0, 1, ksize=3))))
        std_g = float(np.std(patch_gray))

        if lbl == "oye":
            if not (0.08 <= u <= 0.92 and 0.16 <= v <= 0.56):
                return 0.10
            horiz = float(np.clip((gy / max(1.0, gx)) / 1.05, 0.25, 1.2))
            contrast = float(np.clip(std_g / 30.0, 0.0, 1.0))
            return float(np.clip(0.55 * contrast + 0.45 * min(1.0, horiz * (gy / 32.0)), 0.0, 1.0))

        if lbl == "nese":
            if not (0.24 <= u <= 0.76 and 0.34 <= v <= 0.78):
                return 0.10
            cent = 1.0 - min(1.0, abs(u - 0.50) * 3.0)
            edge_s = float(np.clip((gx + gy) / 68.0, 0.0, 1.0))
            return float(np.clip(0.50 * cent + 0.50 * edge_s, 0.0, 1.0))

        if lbl == "ore":
            side = part_det.get("side")
            if side == "left" and not (-0.25 <= u <= 0.24):
                return 0.08
            if side == "right" and not (0.76 <= u <= 1.25):
                return 0.08
            if not (0.26 <= v <= 0.74):
                return 0.10
            cr_ref, cb_ref = skin_crcb
            ycc = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
            cr_p, cb_p, y_p = ycc[:, :, 1], ycc[:, :, 2], ycc[:, :, 0]
            skin_match = float(np.mean((np.hypot(cr_p - cr_ref, cb_p - cb_ref) < 22.0) & (y_p >= 20.0)))
            contour = float(np.clip(gx / 34.0, 0.0, 1.0))
            return float(np.clip(0.55 * min(1.0, skin_match / 0.50) + 0.45 * contour, 0.0, 1.0))

        return 0.5

    def verify_faces(
        self,
        bgr: np.ndarray,
        face_detections: List[dict],
        strict_face_check: bool = True,
        max_faces: int = 1,
        min_face_anatomy: float = 0.45,
    ) -> List[dict]:
        """Verifiserer og velger ut gyldige fjes-bokser FØR del-deteksjon (hindrer del-lekkasje og sparer CPU)."""
        if not face_detections or bgr is None or bgr.size == 0:
            return []

        verified_faces: List[dict] = []
        for f in face_detections:
            if f.get("label") != "fjes":
                continue
            anat_score, metrics, _ = self.score_face_anatomy(bgr, f["box"])
            if strict_face_check and anat_score < min_face_anatomy:
                continue
            combined = 0.62 * float(f["score"]) + 0.38 * anat_score if strict_face_check else float(f["score"])
            vf = dict(f)
            vf["score"] = float(np.clip(combined, 0.0, 0.99))
            vf["anatomy_score"] = round(anat_score, 3)
            vf["anatomy_metrics"] = metrics
            verified_faces.append(vf)

        verified_faces.sort(key=lambda d: d["score"], reverse=True)
        if max_faces > 0:
            verified_faces = verified_faces[:max_faces]
        for fi, vf in enumerate(verified_faces):
            vf["face_id"] = fi
        return verified_faces

    def verify_detections(
        self,
        bgr: np.ndarray,
        hog_detections: List[dict],
        strict_face_check: bool = True,
        max_faces: int = 1,
        min_face_anatomy: float = 0.45,
        min_part_anatomy: float = 0.34,
    ) -> List[dict]:
        """Kryss-sjekker HOG-deteksjoner mot anatomi og håndhever ALLTID: maks 2 øyne, 1 nese, 2 ører per fjes."""
        if not hog_detections or bgr is None or bgr.size == 0:
            return []

        faces = [d for d in hog_detections if d["label"] == "fjes"]
        parts = [d for d in hog_detections if d["label"] != "fjes"]

        verified_faces = self.verify_faces(
            bgr,
            faces,
            strict_face_check=strict_face_check,
            max_faces=max_faces,
            min_face_anatomy=min_face_anatomy,
        )
        if not verified_faces:
            return []

        h_img, w_img = bgr.shape[:2]
        ycrcb_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)

        # Tilordne hver del til KUN nærmeste verifiserte fjes (aldri dupliser deler mellom fjes)
        parts_by_face: List[List[dict]] = [[] for _ in verified_faces]
        for p in parts:
            px1, py1, px2, py2 = p["box"]
            pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
            best_fi = None
            best_dist = float("inf")
            for fi, vf in enumerate(verified_faces):
                fx1, fy1, fx2, fy2 = vf["box"]
                fw, fh = max(16.0, float(fx2 - fx1)), max(16.0, float(fy2 - fy1))
                if fx1 - fw * 0.35 <= pcx <= fx2 + fw * 0.35 and fy1 - fh * 0.15 <= pcy <= fy2 + fh * 0.15:
                    d_norm = math.hypot((pcx - 0.5 * (fx1 + fx2)) / fw, (pcy - 0.5 * (fy1 + fy2)) / fh)
                    if d_norm < best_dist:
                        best_dist = d_norm
                        best_fi = fi
            if best_fi is not None:
                parts_by_face[best_fi].append(p)

        final_dets: List[dict] = []
        for fi, vf in enumerate(verified_faces):
            final_dets.append(vf)
            fx1, fy1, fx2, fy2 = [int(v) for v in vf["box"]]
            fw, fh = max(16.0, float(fx2 - fx1)), max(16.0, float(fy2 - fy1))
            cx1 = max(0, int(fx1 + fw * 0.25))
            cx2 = min(w_img, int(fx2 - fw * 0.25))
            cy1 = max(0, int(fy1 + fh * 0.30))
            cy2 = min(h_img, int(fy2 - fh * 0.25))
            if cx2 > cx1 and cy2 > cy1:
                sub_ycc = ycrcb_full[cy1:cy2, cx1:cx2]
                skin_crcb = (float(np.median(sub_ycc[:, :, 1])), float(np.median(sub_ycc[:, :, 2])))
            else:
                skin_crcb = (146.0, 114.0)

            scored_parts: List[dict] = []
            for p in parts_by_face[fi]:
                p_anat = self._score_part_candidate(bgr, p, vf["box"], skin_crcb)
                if strict_face_check and p_anat < min_part_anatomy:
                    continue
                vp = dict(p)
                vp["score"] = float(np.clip(0.70 * float(p["score"]) + 0.30 * p_anat, 0.0, 0.99)) if strict_face_check else float(p["score"])
                vp["anatomy_score"] = round(p_anat, 3)
                vp["face_id"] = fi
                scored_parts.append(vp)

            # ALLTID håndhev menneskelig anatomi per fjes: maks 2 øyne (1V+1H), maks 1 nese, maks 2 ører (1V+1H)
            enforced = enforce_human_anatomy_limits(vf["box"], scored_parts)
            for ep in enforced:
                ep["face_id"] = fi
            final_dets.extend(enforced)

        return final_dets
