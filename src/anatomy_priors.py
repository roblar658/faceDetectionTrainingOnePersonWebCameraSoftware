"""Forhåndskunnskap & form-verifisering (NLM + Scharr/Otsu-Canny) for Fjes, Øye, Nese og Øre.

Bruker kantbevarende støyfjerning (bedre enn Rudin-Osher-Fatemi TV) + Scharr/Otsu-Canny
kantdeteksjon (bedre enn ren Otsu) til å sjekke kandidater eksplisitt mot:
1. Antatt hodeform: Menneskelig egg-/oval-kontur (bredere ved tinning, smalere mot hake)
   + belysningsinvariant bilateral kant-symmetri og T-sone-kadens (avviser hender, bokhyller og vegg).
2. Antatt øyeform: Mandelformet øyelokkåpning (øvre + nedre bue) + sirkulær mørk iris/pupill
   + parvis øyesymmetri (maks 2 øyne: 1 venstre + 1 høyre).
3. Antatt neseform: Konvergerende/vertikale neserygg-kanter + lys rygg + buet nesetipp +
   to symmetriske nesebor rett under øyelinjen (maks 1 nese).
4. Antatt øreform: C-formet ytterbue (helix) + indre concha-kontrast + hudkontinuitet
   langs hodeovalens ytterkant (maks 2 ører: 1 venstre + 1 høyre).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .detector import compute_iou
from .shape_edge_engine import (
    DenoisedEdgeMaps,
    compute_scharr_otsu_canny,
    denoise_color_edge_preserving,
    match_head_shape,
    refine_head_box_by_oval,
    score_ear_c_shape,
    score_eye_almond_shape,
    score_nose_geometry_shape,
)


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
    """Resultat av automatisk form- og kantbasert oppdaging i ett bilde (0 manuell merking)."""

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
    profile_dir: str = "frontal",
) -> List[dict]:
    """Håndhever streng menneskelig anatomi per fjes (både front og profil):
    - Maks 2 øyne (1V+1H i front, eller 1–2 på ansiktsfronten i sideprofil)
    - Maks 1 nese (høyest rangering, under øyelinjen)
    - Maks 2 ører (aldri på nesesiden i sideprofil, aldri oppå øyne eller nese)
    """
    fx1, fy1, fx2, fy2 = [float(v) for v in face_box]
    fw = max(16.0, fx2 - fx1)
    fh = max(16.0, fy2 - fy1)
    face_mid_x = 0.5 * (fx1 + fx2)

    eyes_in = [dict(p, box=list(p["box"])) for p in parts if p.get("label") == "oye"]
    noses_in = [dict(p, box=list(p["box"])) for p in parts if p.get("label") == "nese"]
    ears_in = [dict(p, box=list(p["box"])) for p in parts if p.get("label") == "ore"]

    # --- 1. ØYNE: maks 2, ikke-overlappende, plausibel høyde og avstand ---
    chosen_eyes: List[dict] = []
    if profile_dir in ("profile_left", "profile_right"):
        # På profil ligger 1–2 ekte øyne på ansiktsfronten (aldri på bakhodet/øret!)
        front_eyes = []
        for e in sorted(eyes_in, key=lambda d: float(d.get("score", 0.0)), reverse=True):
            eu = (0.5 * (e["box"][0] + e["box"][2]) - fx1) / fw
            if profile_dir == "profile_left" and eu > 0.58:
                continue
            if profile_dir == "profile_right" and eu < 0.42:
                continue
            front_eyes.append(e)
        if front_eyes:
            chosen_eyes.append(front_eyes[0])
            c0x = 0.5 * (front_eyes[0]["box"][0] + front_eyes[0]["box"][2])
            c0y = 0.5 * (front_eyes[0]["box"][1] + front_eyes[0]["box"][3])
            for e2 in front_eyes[1:]:
                c2x = 0.5 * (e2["box"][0] + e2["box"][2])
                c2y = 0.5 * (e2["box"][1] + e2["box"][3])
                if (
                    compute_iou(tuple(front_eyes[0]["box"]), tuple(e2["box"])) <= 0.12
                    and abs(c2x - c0x) >= fw * 0.14
                    and abs(c2y - c0y) <= fh * 0.18
                ):
                    chosen_eyes.append(e2)
                    break
            chosen_eyes.sort(key=lambda d: 0.5 * (d["box"][0] + d["box"][2]))
            if len(chosen_eyes) == 2:
                chosen_eyes[0]["side"] = "left"
                chosen_eyes[1]["side"] = "right"
            else:
                chosen_eyes[0]["side"] = "left" if profile_dir == "profile_left" else "right"
    else:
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
        nu = (ncx - fx1) / fw
        if profile_dir == "profile_left" and nu > 0.55:
            continue
        if profile_dir == "profile_right" and nu < 0.45:
            continue
        cent_pen = 0.0 if profile_dir != "frontal" else 0.25 * (abs(ncx - face_mid_x) / fw)
        n_rank = float(n.get("score", 0.0)) - cent_pen
        valid_noses.append((n_rank, n))
    chosen_nose: List[dict] = [max(valid_noses, key=lambda item: item[0])[1]] if valid_noses else []

    # --- 3. ØRER: maks 1V + 1H (aldri på nesesiden i profil, aldri oppå øyne/nese) ---
    left_eye = next((e for e in chosen_eyes if e.get("side") == "left"), None)
    right_eye = next((e for e in chosen_eyes if e.get("side") == "right"), None)
    left_ears: List[dict] = []
    right_ears: List[dict] = []
    for er in sorted(ears_in, key=lambda d: float(d.get("score", 0.0)), reverse=True):
        if any(compute_iou(tuple(er["box"]), tuple(e["box"])) > 0.15 for e in chosen_eyes):
            continue
        if any(compute_iou(tuple(er["box"]), tuple(n["box"])) > 0.15 for n in chosen_nose):
            continue
        ex1, ey1, ex2, ey2 = [float(v) for v in er["box"]]
        ecx = 0.5 * (ex1 + ex2)
        if ecx <= face_mid_x:
            if profile_dir == "profile_left":
                continue  # Venstre kant er nesen i venstre-profil!
            if profile_dir == "frontal" and left_eye is not None:
                lex1, _, lex2, _ = [float(v) for v in left_eye["box"]]
                le_cx = 0.5 * (lex1 + lex2)
                if ecx > lex1 + fw * 0.04 or ex2 > le_cx + fw * 0.04:
                    continue
            er["side"] = "left"
            left_ears.append(er)
        else:
            if profile_dir == "profile_right":
                continue  # Høyre kant er nesen i høyre-profil!
            if profile_dir == "frontal" and right_eye is not None:
                rex1, _, rex2, _ = [float(v) for v in right_eye["box"]]
                re_cx = 0.5 * (rex1 + rex2)
                if ecx < rex2 - fw * 0.04 or ex1 < re_cx - fw * 0.04:
                    continue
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
    """Kant- og formbasert oppdaging og kryss-verifisering (NLM + Scharr/Otsu-Canny, 0 ferdigtrente modeller)."""

    def __init__(self) -> None:
        self._clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 6))

    @staticmethod
    def _compute_face_skin_prob(roi_small: np.ndarray) -> np.ndarray:
        """Beregner adaptivt hud-sannsynlighetskart (0..1) fra ansiktets egen kinn-/nesebro-farge.

        Fungerer på tvers av ALLE hudtoner (lys til svært mørk hud) fordi den sammenligner
        hver piksel mot selve ansiktets midtre kinn-hud fremfor faste hudterskler.
        """
        h, w = roi_small.shape[:2]
        work = roi_small
        gray_chk = cv2.cvtColor(roi_small, cv2.COLOR_BGR2GRAY)
        if float(np.mean(gray_chk)) < 68.0:
            lab_l = cv2.cvtColor(roi_small, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab_l)
            l_eq = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(4, 4)).apply(l_ch)
            work = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        ycc = cv2.cvtColor(work, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB).astype(np.float32)

        # Sample kinn- og nesebro-område (unngår hår, munn og øyne)
        y1, y2 = int(h * 0.44), int(h * 0.72)
        x1, x2 = int(w * 0.22), int(w * 0.78)
        sub_y = ycc[y1:y2, x1:x2, 0]
        sub_cr = ycc[y1:y2, x1:x2, 1]
        sub_cb = ycc[y1:y2, x1:x2, 2]
        sub_a = lab[y1:y2, x1:x2, 1]
        sub_b = lab[y1:y2, x1:x2, 2]

        # Filtrer vekk de mørkeste pikslene (nesebor/skjegg/skygge)
        y_thr = float(np.percentile(sub_y, 35))
        valid = sub_y >= y_thr
        if np.count_nonzero(valid) < 25:
            valid = np.ones_like(sub_y, dtype=bool)

        cr_med = float(np.median(sub_cr[valid]))
        cb_med = float(np.median(sub_cb[valid]))
        a_med = float(np.median(sub_a[valid]))
        b_med = float(np.median(sub_b[valid]))
        y_med = float(np.median(sub_y[valid]))

        cr_mad = max(4.5, float(np.median(np.abs(sub_cr[valid] - cr_med))) * 1.4826)
        cb_mad = max(4.5, float(np.median(np.abs(sub_cb[valid] - cb_med))) * 1.4826)
        a_mad = max(4.0, float(np.median(np.abs(sub_a[valid] - a_med))) * 1.4826)
        b_mad = max(4.5, float(np.median(np.abs(sub_b[valid] - b_med))) * 1.4826)

        d2 = (
            ((ycc[:, :, 1] - cr_med) / (cr_mad * 2.6 + 5.0)) ** 2
            + ((ycc[:, :, 2] - cb_med) / (cb_mad * 2.6 + 5.0)) ** 2
            + 0.6 * ((lab[:, :, 1] - a_med) / (a_mad * 2.6 + 4.5)) ** 2
            + 0.6 * ((lab[:, :, 2] - b_med) / (b_mad * 2.6 + 5.0)) ** 2
        )
        # Svært mørkt hår har mye lavere luminans enn kinn-hud
        lum_ratio = ycc[:, :, 0] / max(22.0, y_med)
        dark_pen = np.where(lum_ratio < 0.42, (0.42 - lum_ratio) * 4.5, 0.0)
        prob = np.exp(-0.5 * (d2 + dark_pen * dark_pen)).astype(np.float32)
        return cv2.GaussianBlur(prob, (3, 3), 0.7)

    @staticmethod
    def _estimate_profile_direction(roi_small: np.ndarray) -> Tuple[str, np.ndarray, Dict[str, float]]:
        """Skiller ekte sideprofil (45–75° vridning) fra front/3/4 ved akromatisk bakhodehår vs. varm hud.

        Skyggelagt hud i sidelys beholder varm krominans (`Cr - Cb`), mens mørkt bakhodehår er
        akromatisk (`Cr - Cb` lav) og mørkt – gir rent skille uten falske utslag i sidelys.
        """
        ycc = cv2.cvtColor(roi_small, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        y_c, cr_c, cb_c = ycc[:, :, 0], ycc[:, :, 1], ycc[:, :, 2]
        mid_diff = float(np.median((cr_c - cb_c)[42:82, 24:72]))
        mid_y = float(np.percentile(y_c[42:82, 24:72], 65))
        diff_thr = max(4.5, mid_diff * 0.55)

        hair_mask = ((((cr_c - cb_c) < diff_thr) & (y_c < mid_y * 0.85)) | (y_c < mid_y * 0.42)).astype(np.float32)
        hr_l = float(np.mean(hair_mask[18:68, 2:26]))
        hr_r = float(np.mean(hair_mask[18:68, 70:94]))
        h_dif = hr_r - hr_l
        # Indre kinn/bakhode-bånd (unngår at bakgrunn helt langs bokskanten maskerer en 60–80° profil)
        in_l = float(np.mean(hair_mask[22:72, 14:34]))
        in_r = float(np.mean(hair_mask[22:72, 62:82]))
        in_dif = in_r - in_l

        if (hr_r >= 0.56 and h_dif >= 0.35) or (hr_r >= 0.68 and h_dif >= 0.23 and in_dif >= 0.32):
            pdir = "profile_left"
        elif (hr_l >= 0.56 and h_dif <= -0.35) or (hr_l >= 0.68 and h_dif <= -0.23 and in_dif <= -0.32):
            pdir = "profile_right"
        else:
            pdir = "frontal"
        return pdir, hair_mask, {
            "hr_l": round(hr_l, 2),
            "hr_r": round(hr_r, 2),
            "h_dif": round(h_dif, 2),
            "in_dif": round(in_dif, 2),
        }

    # =========================================================================
    # 1. KANTBEVARENDE STØYFJERNING + HODE-OVAL KANDIDATFINNING & RAFFINERING
    # =========================================================================

    def _find_head_candidates(
        self,
        bgr: np.ndarray,
        max_candidates: int = 10,
    ) -> Tuple[List[Tuple[List[int], Tuple[float, float], float, Dict[str, float]]], DenoisedEdgeMaps, float, float]:
        """Finner og raffinerer hodekandidater mot antatt hode-oval på NLM/EPF + Scharr/Otsu-Canny."""
        h_orig, w_orig = bgr.shape[:2]
        work_w = 320
        work_h = max(120, min(320, int(round(320 * (h_orig / float(max(1, w_orig)))))))
        small = cv2.resize(bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)

        # Kantbevarende domene-transform på fargebilde (ingen ROF-staircasing, bevarer hodekanten skarpt!)
        denoised_col = denoise_color_edge_preserving(small)
        gray_small = cv2.cvtColor(denoised_col, cv2.COLOR_BGR2GRAY)

        # Ved dempet lys eller lav kontrast: normaliser L-kanalen varsomt før hudsegmentering
        seg_col = denoised_col
        if float(np.mean(gray_small)) < 82.0 or float(np.std(gray_small)) < 30.0:
            lab_norm = cv2.cvtColor(denoised_col, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab_norm)
            l_eq = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(6, 6)).apply(l_ch)
            seg_col = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

        # Scharr + Otsu-kalibrert Canny på hele rammen for egg-/oval-hodeform-matching
        frame_edges = compute_scharr_otsu_canny(gray_small, use_nlm=False, clahe_clip=2.2)

        ycrcb = cv2.cvtColor(seg_col, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        y_ch, cr, cb = cv2.split(ycrcb)
        grad = frame_edges.grad_mag

        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))

        raw_small_cands: List[Tuple[float, List[int], Tuple[float, float], np.ndarray]] = []
        sx = w_orig / float(work_w)
        sy = h_orig / float(work_h)

        for boost in (-2.0, 2.0, 7.0, 12.0):
            skin = (
                (y_ch >= 14)
                & (cr >= 130.0 + boost) & (cr <= 186.0)
                & (cb >= 72.0) & (cb <= 132.0)
                & ((cr - cb) >= max(5.0, 8.5 + boost))
            ).astype(np.uint8) * 255
            mask = cv2.morphologyEx(skin, cv2.MORPH_OPEN, k_open)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
            if np.count_nonzero(mask) > 0.65 * work_h * work_w:
                continue
            for sc, (x1, y1, x2, y2), crcb in self._extract_components(mask, grad, cr, cb, work_w, work_h):
                bh, bw = y2 - y1, x2 - x1
                # Stram panne-til-hake-margin (unngår å dra masse mørkt hår inn øverst i Fjes-boksen!)
                bx1 = max(0, int(round(x1 - bw * 0.03)))
                by1 = max(0, int(round(y1 - bh * 0.06)))
                bx2 = min(work_w, int(round(x2 + bw * 0.03)))
                by2 = min(work_h, int(round(y2 + bh * 0.04)))
                raw_small_cands.append((sc, [bx1, by1, bx2, by2], crcb, mask))
                # Hvis haken ble kuttet av skygge (for flat boks), foreslå også full hodeproporsjon nedover
                if (by2 - by1) < (bx2 - bx1) * 1.10:
                    ext_y2 = min(work_h, int(round(by1 + (bx2 - bx1) * 1.28)))
                    if ext_y2 > by2 + 6:
                        raw_small_cands.append((sc * 0.96, [bx1, by1, bx2, ext_y2], crcb, mask))

        # LAB-forgrunnsfallback (for veldig mørke rom / fargefattige bilder)
        lab = cv2.cvtColor(seg_col, cv2.COLOR_BGR2LAB).astype(np.float32)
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
        fg = (dist > 2.4).astype(np.uint8) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_close)
        for sc, (x1, y1, x2, y2), crcb in self._extract_components(fg, grad, cr, cb, work_w, work_h):
            bh, bw = y2 - y1, x2 - x1
            bx1 = max(0, int(round(x1 - bw * 0.02)))
            by1 = max(0, int(round(y1 - bh * 0.03)))
            bx2 = min(work_w, int(round(x2 + bw * 0.02)))
            by2 = min(work_h, int(round(y2 + bh * 0.04)))
            raw_small_cands.append((sc * 0.88, [bx1, by1, bx2, by2], crcb, fg))

        # Dedupliser grovkandidater før oval-raffinering
        raw_small_cands.sort(key=lambda item: item[0], reverse=True)
        dedup_small: List[Tuple[List[int], Tuple[float, float], np.ndarray]] = []
        for _, box_s, crcb, m_s in raw_small_cands:
            if all(compute_iou(tuple(box_s), tuple(ub)) < 0.72 for ub, _, _ in dedup_small):
                dedup_small.append((box_s, crcb, m_s))
                if len(dedup_small) >= max_candidates:
                    break

        # Raffiner hver kandidat mot antatt hode-oval (egg-kontur) på Scharr + Otsu-Canny!
        refined_orig: List[Tuple[List[int], Tuple[float, float], float, Dict[str, float]]] = []
        for box_s, crcb, m_s in dedup_small:
            ref_s, oval_sc, oval_met = refine_head_box_by_oval(frame_edges, box_s, skin_mask_small=m_s)
            orig_box = [
                max(0, int(round(ref_s[0] * sx))),
                max(0, int(round(ref_s[1] * sy))),
                min(w_orig, int(round(ref_s[2] * sx))),
                min(h_orig, int(round(ref_s[3] * sy))),
            ]
            if all(compute_iou(tuple(orig_box), tuple(eb)) < 0.80 for eb, _, _, _ in refined_orig):
                refined_orig.append((orig_box, crcb, oval_sc, oval_met))

        return refined_orig, frame_edges, sx, sy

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
            if af < 0.020 or af > 0.68 or bw < 22 or bh < 26 or bw > w * 0.88:
                continue
            cx_n = centroids[lbl][0] / float(w)
            cy_n = centroids[lbl][1] / float(h)
            if cy_n > 0.88 or cy_n < 0.08:
                continue
            aspect = bh / float(max(1, bw))
            if aspect < 0.52 or aspect > 2.8:
                continue

            # Avvis rektangulære kant-artefakter som kliner seg helt inntil venstre/høyre skjermkant (f.eks. bokhylle/bord)
            if (x <= 1 or (x + bw) >= w - 1) and (cx_n < 0.22 or cx_n > 0.78):
                continue

            comp = (labels == lbl).astype(np.uint8) * 255
            ys = np.where(np.any(comp > 0, axis=1))[0]
            if len(ys) == 0:
                continue
            yt, yb = int(ys[0]), int(ys[-1])
            row_w = np.sum(comp > 0, axis=1)
            mid_start = min(yb, yt + max(4, int((yb - yt) * 0.12)))
            mid_end = min(h, yt + max(18, int((yb - yt) * 0.60)))
            face_w = float(np.percentile(row_w[mid_start:mid_end], 85)) if mid_end > mid_start else float(bw)
            max_h = int(round(max(34.0, face_w * 1.42)))
            # Kutt KUN hals under haken (>= 1.12 * ansiktsbredde) – kutt aldri over munn/kinn!
            s_lo = min(yb, yt + int(face_w * 1.12))
            s_hi = min(yb, yt + int(face_w * 1.52))
            cut_y = min(yb + 1, yt + max_h)
            if s_hi > s_lo + 4:
                neck_rel = int(np.argmin(row_w[s_lo:s_hi]))
                if row_w[s_lo + neck_rel] < face_w * 0.72:
                    cut_y = min(cut_y, s_lo + neck_rel)
            comp[cut_y:, :] = 0

            ys2, xs2 = np.where(comp > 0)
            if len(xs2) < 100:
                continue
            x1, x2 = int(xs2.min()), int(xs2.max()) + 1
            y1, y2 = int(ys2.min()), int(ys2.max()) + 1
            bw2, bh2 = x2 - x1, y2 - y1
            if bw2 < 20 or bh2 < 24:
                continue

            sub_m = comp[y1:y2, x1:x2] > 0
            inner = cv2.erode(sub_m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
            edge_e = float(np.mean(grad[y1:y2, x1:x2][inner])) if np.count_nonzero(inner) > 40 else float(np.mean(grad[y1:y2, x1:x2][sub_m]))
            cr_med = float(np.median(cr[y1:y2, x1:x2][sub_m]))
            cb_med = float(np.median(cb[y1:y2, x1:x2][sub_m]))

            fill = np.count_nonzero(sub_m) / float(max(1, bw2 * bh2))
            center_b = 1.0 - 0.50 * abs(cx_n - 0.5) - 0.40 * abs(cy_n - 0.46)
            score = (af ** 0.55) * max(0.2, center_b) * max(0.3, fill) * float(np.clip(edge_e / 22.0, 0.25, 2.2))
            out.append((score, (x1, y1, x2, y2), (cr_med, cb_med)))
        return out

    # =========================================================================
    # 2. EGENSKAPSSJEKK FOR FJES (NLM + SCHARR/OTSU + HODE-OVAL + INDRE STRUKTUR)
    # =========================================================================

    def score_face_anatomy(
        self,
        bgr: np.ndarray,
        box: List[int],
        head_oval_score: Optional[float] = None,
        use_nlm: bool = True,
    ) -> Tuple[float, Dict[str, float], List[str]]:
        """Vurderer om en boks oppfyller antatt hodeform og ansiktsegenskaper (avviser hender, bokhyller, vegg)."""
        h_img, w_img = bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw < 32 or bh < 36:
            return 0.0, {}, ["For liten boks"]

        aspect = bh / float(bw)
        if aspect < 0.70 or aspect > 1.85:
            return 0.05, {"aspect": aspect}, [f"Urealistisk formforhold ({aspect:.2f})"]

        roi_bgr = bgr[y1:y2, x1:x2]
        canon_w, canon_h = 96, 112
        roi_small = cv2.resize(roi_bgr, (canon_w, canon_h), interpolation=cv2.INTER_AREA)
        gray_in = cv2.cvtColor(roi_small, cv2.COLOR_BGR2GRAY)

        # NLM støyfjerning + Scharr + Otsu-kalibrert Canny (overlegen ROF + vanlig Otsu)
        fmaps = compute_scharr_otsu_canny(gray_in, use_nlm=use_nlm, nlm_strength=7.0, clahe_clip=2.2)
        gray_raw = fmaps.gray_denoised
        abs_gx = np.abs(fmaps.gx)
        abs_gy = np.abs(fmaps.gy)
        grad_mag = cv2.GaussianBlur(fmaps.grad_mag, (7, 7), 1.5)

        # Egenskap A: Antatt hodeform (oval-kontur hvis ikke allerede beregnet på fullramme)
        if head_oval_score is None:
            # Beregn lokal oval-match inne i en lett utvidet ROI rundt boksen
            pad_x, pad_y = int(bw * 0.14), int(bh * 0.14)
            ex1, ey1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            ex2, ey2 = min(w_img, x2 + pad_x), min(h_img, y2 + pad_y)
            ext_gray = cv2.cvtColor(cv2.resize(bgr[ey1:ey2, ex1:ex2], (120, 140), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            ext_maps = compute_scharr_otsu_canny(ext_gray, use_nlm=False, clahe_clip=2.2)
            sx_e = 120.0 / max(1.0, float(ex2 - ex1))
            sy_e = 140.0 / max(1.0, float(ey2 - ey1))
            local_box = [int((x1 - ex1) * sx_e), int((y1 - ey1) * sy_e), int((x2 - ex1) * sx_e), int((y2 - ey1) * sy_e)]
            head_oval_score, _ = match_head_shape(ext_maps, local_box)

        # Egenskap B: Belysningsinvariant bilateral kant-symmetri
        g_inner = grad_mag[int(canon_h * 0.20) : int(canon_h * 0.84), int(canon_w * 0.14) : int(canon_w * 0.86)]
        g_flip = cv2.flip(g_inner, 1)
        g_std = float(np.std(g_inner))
        sym_corr = (
            float(np.mean((g_inner - np.mean(g_inner)) * (g_flip - np.mean(g_flip))) / (g_std * g_std + 1e-5))
            if g_std > 1.5
            else 0.0
        )
        sym_score = float(np.clip((sym_corr - 0.10) / 0.55, 0.0, 1.0))

        # Egenskap C & D: Adaptivt øyebånd (tåler haken opp, nøytral, haken ned, skrå vinkel og lav kontrast!)
        # Bruker CLAHE-støtte ved dempet lys (< 92) ELLER lav kontrast (std < 38).
        use_clahe_lum = (float(np.mean(gray_raw)) < 92.0) or (float(np.std(gray_raw)) < 38.0)
        lum_eval = fmaps.gray_clahe if use_clahe_lum else gray_raw
        cheek_l = lum_eval[int(canon_h * 0.52) : int(canon_h * 0.74), int(canon_w * 0.16) : int(canon_w * 0.48)]
        cheek_r = lum_eval[int(canon_h * 0.52) : int(canon_h * 0.74), int(canon_w * 0.52) : int(canon_w * 0.84)]
        skin_l = float(np.percentile(cheek_l, 72))
        skin_r = float(np.percentile(cheek_r, 72))

        best_eye_dark = 0.0
        best_eye_edge = 0.0
        best_band_comb = -1.0
        for b_lo, b_hi in ((0.22, 0.44), (0.29, 0.51), (0.36, 0.58), (0.43, 0.65)):
            ya, yb = int(canon_h * b_lo), int(canon_h * b_hi)
            eye_l = lum_eval[ya:yb, int(canon_w * 0.14) : int(canon_w * 0.46)]
            eye_r = lum_eval[ya:yb, int(canon_w * 0.54) : int(canon_w * 0.86)]
            dark_l = max(0.0, skin_l - float(np.percentile(eye_l, 10))) / max(18.0, skin_l * 0.46)
            dark_r = max(0.0, skin_r - float(np.percentile(eye_r, 10))) / max(18.0, skin_r * 0.46)
            pair_dark = math.sqrt(dark_l * dark_r)
            single_dark = 0.74 * max(dark_l, dark_r) + 0.26 * min(dark_l, dark_r)
            d_sc = float(np.clip(max(pair_dark, single_dark * 0.90), 0.0, 1.0))

            e_gy = float(np.mean(abs_gy[ya:yb, int(canon_w * 0.16) : int(canon_w * 0.84)]))
            e_gx = float(np.mean(abs_gx[ya:yb, int(canon_w * 0.16) : int(canon_w * 0.84)]))
            e_ratio = e_gy / max(0.8, e_gx)
            e_sc = float(np.clip((e_gy / 7.8) * np.clip((e_ratio - 0.50) / 0.58, 0.10, 1.35), 0.0, 1.0))
            if (d_sc + e_sc) > best_band_comb:
                best_band_comb = d_sc + e_sc
                best_eye_dark = d_sc
                best_eye_edge = e_sc

        eye_dark_score = best_eye_dark
        eye_edge_score = best_eye_edge

        # Egenskap E: T-sone-kadens (neserygg + munnlinje under øynene)
        nose_gx = float(np.mean(abs_gx[int(canon_h * 0.40) : int(canon_h * 0.68), int(canon_w * 0.34) : int(canon_w * 0.66)]))
        mouth_gy = float(np.mean(abs_gy[int(canon_h * 0.66) : int(canon_h * 0.90), int(canon_w * 0.24) : int(canon_w * 0.76)]))
        cadence_score = float(np.clip((min(nose_gx, 14.0) / 8.0) * 0.45 + (min(mouth_gy, 15.0) / 8.5) * 0.55, 0.0, 1.0))

        # Egenskap F: Indre kontrast og hud-støtte (kontrast- og hudtone-adaptiv)
        inner_std = float(np.std(lum_eval[int(canon_h * 0.20) : int(canon_h * 0.82), int(canon_w * 0.16) : int(canon_w * 0.84)]))
        texture_score = float(np.clip((inner_std - 10.0) / 24.0, 0.0, 1.0))

        ycrcb = cv2.cvtColor(roi_small, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        cr_c, cb_c = ycrcb[:, :, 1], ycrcb[:, :, 2]
        center_skin = (
            (cr_c[20:92, 18:78] >= 127)
            & (cr_c[20:92, 18:78] <= 187)
            & (cb_c[20:92, 18:78] >= 72)
            & (cb_c[20:92, 18:78] <= 135)
            & ((cr_c[20:92, 18:78] - cb_c[20:92, 18:78]) >= 5.0)
        )
        skin_frac = float(np.mean(center_skin))
        skin_mult = 0.72 + 0.28 * float(np.clip(skin_frac / 0.42, 0.0, 1.0))

        # Kombiner eksplisitt hodeform (egg-oval) + øye-/T-sone-/symmetristruktur
        total = (
            0.22 * float(head_oval_score)
            + 0.07 * sym_score
            + 0.26 * eye_dark_score
            + 0.25 * eye_edge_score
            + 0.12 * cadence_score
            + 0.08 * texture_score
        ) * skin_mult

        # Hard avvisning av hender, vegger og rette bokhyller (hånd har svært lav eye_edge_score OG lav hodeform/øyekontrast)
        if eye_edge_score < 0.20:
            total *= 0.38
        elif eye_edge_score < 0.32 and eye_dark_score < 0.62:
            total *= 0.54
        if head_oval_score < 0.22 and eye_edge_score < 0.65:
            total *= 0.58
        if eye_dark_score < 0.30 and eye_edge_score < 0.45:
            total *= 0.56

        metrics = {
            "hodeform_oval": round(float(head_oval_score) * 100.0, 1),
            "symmetri": round(sym_score * 100.0, 1),
            "oyepar_kontrast": round(eye_dark_score * 100.0, 1),
            "oyelinje_kant": round(eye_edge_score * 100.0, 1),
            "t_sone": round(cadence_score * 100.0, 1),
            "hud_andel": round(skin_frac * 100.0, 1),
            "otsu_terskel": round(fmaps.otsu_threshold, 1),
        }
        reasons = [
            f"Hode-oval {metrics['hodeform_oval']:.0f}%",
            f"Øyepar {metrics['oyepar_kontrast']:.0f}%",
            f"Øyekant {metrics['oyelinje_kant']:.0f}%",
        ]
        return float(np.clip(total, 0.0, 1.0)), metrics, reasons

    # =========================================================================
    # 3. FORMBASERT OPPDAGING AV ØYNE (MANDELFORM), NESE (RYGG+TIPP+BOR) OG ØRER (C-BUE)
    # =========================================================================

    def _discover_eye_pair(
        self,
        face_maps: DenoisedEdgeMaps,
        face_box: List[int],
        skin_prob: Optional[np.ndarray] = None,
        profile_dir: str = "frontal",
        hair_mask: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[PartAnatomyScore], Optional[PartAnatomyScore]]:
        """Finner øye(r) med hårlinje-sikkert mørk-dal-filter + profilretning (1–2 øyne kun på ansiktsfronten)."""
        fx1, fy1, fx2, fy2 = face_box
        fw, fh = float(fx2 - fx1), float(fy2 - fy1)
        gray_raw = face_maps.gray_denoised
        gray_c = face_maps.gray_clahe
        ch, cw = gray_c.shape[:2]  # 112 x 96

        use_clahe_lum = (float(np.mean(gray_raw)) < 90.0) or (float(np.std(gray_raw)) < 36.0)
        lum = (gray_c if use_clahe_lum else gray_raw).astype(np.float32)
        lum_s = cv2.GaussianBlur(lum, (5, 5), 1.0)

        gx = np.abs(face_maps.gx)
        gy = np.abs(face_maps.gy)
        gy_signed = face_maps.gy

        skin_l = float(np.percentile(lum[int(ch * 0.48) : int(ch * 0.70), int(cw * 0.16) : int(cw * 0.48)], 70))
        skin_r = float(np.percentile(lum[int(ch * 0.48) : int(ch * 0.70), int(cw * 0.52) : int(cw * 0.84)], 70))
        cheek_ref = 0.5 * (skin_l + skin_r)

        # 1. Vertikal mørk-dal (dark valley): dreper hårlinjer 100%
        vert_valley = np.zeros((ch, cw), dtype=np.float32)
        for dy in (6, 10):
            up = np.zeros_like(lum_s)
            dn = np.zeros_like(lum_s)
            up[dy:, :] = lum_s[:-dy, :]
            up[:dy, :] = lum_s[0:1, :]
            dn[:-dy, :] = lum_s[dy:, :]
            dn[-dy:, :] = lum_s[-1:, :]
            v_up = up - lum_s
            v_dn = dn - lum_s
            vv = np.maximum(0.0, np.minimum(v_up, v_dn))
            vert_valley = np.maximum(vert_valley, vv)

        # 2. Horisontal iris-dal
        horiz_valley = np.zeros((ch, cw), dtype=np.float32)
        for dx in (5, 8):
            lf = np.zeros_like(lum_s)
            rt = np.zeros_like(lum_s)
            lf[:, dx:] = lum_s[:, :-dx]
            lf[:, :dx] = lum_s[:, 0:1]
            rt[:, :-dx] = lum_s[:, dx:]
            rt[:, -dx:] = lum_s[:, -1:]
            hv = np.maximum(0.0, 0.55 * np.minimum(lf - lum_s, rt - lum_s) + 0.45 * 0.5 * ((lf - lum_s) + (rt - lum_s)))
            horiz_valley = np.maximum(horiz_valley, hv)

        # 3. Polaritetsbevarende øyelokk-par
        up_lid = np.zeros_like(gy_signed)
        dn_lid = np.zeros_like(gy_signed)
        up_lid[4:, :] = np.maximum(0.0, -gy_signed[:-4, :])
        dn_lid[:-4, :] = np.maximum(0.0, gy_signed[4:, :])
        lid_pair = np.sqrt(up_lid * dn_lid + 0.25 * up_lid * up_lid)

        eye_map = (
            (vert_valley / max(18.0, cheek_ref * 0.16)) * 1.15
            + (horiz_valley / max(16.0, cheek_ref * 0.14)) * 0.85
            + (lid_pair / 20.0) * 0.70
            + (np.maximum(0.0, gy - 0.40 * gx) / 28.0) * 0.35
        )

        if skin_prob is not None and skin_prob.shape[:2] == (ch, cw):
            sp_below = np.zeros_like(skin_prob)
            sp_below[:-10, :] = cv2.boxFilter(skin_prob, -1, (9, 7))[10:, :]
            sp_above = np.zeros_like(skin_prob)
            sp_above[10:, :] = cv2.boxFilter(skin_prob, -1, (9, 9))[:-10, :]
            skin_gate = np.clip(sp_below / 0.35, 0.08, 1.0) * np.clip((sp_above + 0.12) / 0.35, 0.12, 1.0)
            eye_map = eye_map * skin_gate

        if hair_mask is not None and hair_mask.shape[:2] == (ch, cw):
            hair_local = cv2.boxFilter(hair_mask, -1, (11, 9))
            damp = 1.15 if profile_dir != "frontal" else 0.55
            eye_map = eye_map * np.clip(1.0 - hair_local * damp, 0.15, 1.0)

        kw = max(9, int(round(cw * 0.19)) | 1)
        kh = max(5, int(round(ch * 0.09)) | 1)
        eye_resp = cv2.boxFilter(eye_map.astype(np.float32), -1, (kw, kh), normalize=True)

        y_lo, y_hi = int(ch * 0.29), int(ch * 0.60)
        ew_c = cw * 0.24
        eh_c = ch * 0.14

        def get_scored_candidates(x_a: int, x_b: int, c_ref: float, n_keep: int = 7) -> List[Tuple[float, int, int, Dict[str, float]]]:
            if x_b <= x_a + 3:
                return []
            sub = eye_resp[y_lo:y_hi, x_a:x_b].copy()
            cands = []
            for _ in range(n_keep):
                _, mv, _, ml = cv2.minMaxLoc(sub)
                if mv <= 0.04:
                    break
                px0, py0 = ml[0] + x_a, ml[1] + y_lo
                best_loc = (0.0, px0, py0, {})
                for dy in (-3, 0, 3):
                    for dx in (-3, 0, 3):
                        px, py = px0 + dx, py0 + dy
                        if x_a <= px < x_b and y_lo <= py < y_hi:
                            if hair_mask is not None:
                                hf = float(np.mean(hair_mask[max(0, py - 6) : min(ch, py + 7), max(0, px - 8) : min(cw, px + 9)]))
                                max_hf = 0.50 if profile_dir != "frontal" else 0.68
                                if hf > max_hf:
                                    continue
                            almond_s, amet = score_eye_almond_shape(
                                face_maps, px, py, ew_c, eh_c, c_ref, skin_prob_map=skin_prob
                            )
                            comb = 0.66 * almond_s + 0.34 * min(1.0, float(eye_resp[py, px]) * 0.55)
                            if comb > best_loc[0]:
                                best_loc = (comb, px, py, amet)
                if best_loc[0] > 0.14:
                    cands.append(best_loc)
                cv2.rectangle(
                    sub,
                    (max(0, ml[0] - 7), max(0, ml[1] - 5)),
                    (min(sub.shape[1] - 1, ml[0] + 7), min(sub.shape[0] - 1, ml[1] + 5)),
                    0.0,
                    -1,
                )
            cands.sort(key=lambda item: item[0], reverse=True)
            return cands

        def to_eye_part(item: Tuple[float, int, int, float, Dict[str, float]], side: str, box_w_scale: float = 0.25) -> PartAnatomyScore:
            raw_s, cx_c, cy_c, p_corr, amet = item
            ix1, ix2 = max(0, cx_c - 4), min(cw, cx_c + 5)
            iy1, iy2 = max(y_lo, cy_c - 2), min(y_hi, cy_c + 5)
            if iy2 > iy1 + 1 and ix2 > ix1 + 1:
                sub_iris = lum_s[iy1:iy2, ix1:ix2]
                min_loc = np.unravel_index(int(np.argmin(sub_iris)), sub_iris.shape)
                iris_y = iy1 + int(min_loc[0])
                iris_x = ix1 + int(min_loc[1])
                cy_c = int(round(0.45 * cy_c + 0.55 * iris_y))
                cx_c = int(round(0.65 * cx_c + 0.35 * iris_x))

            box_w = fw * box_w_scale
            box_h = fh * 0.145
            cx_o = fx1 + (cx_c / float(cw)) * fw
            cy_o = fy1 + (cy_c / float(ch)) * fh
            box = [
                int(round(cx_o - box_w * 0.5)),
                int(round(cy_o - box_h * 0.5)),
                int(round(cx_o + box_w * 0.5)),
                int(round(cy_o + box_h * 0.5)),
            ]
            conf = float(np.clip(0.28 + 0.55 * raw_s + 0.17 * max(0.0, p_corr), 0.0, 0.99))
            return PartAnatomyScore(
                label="oye",
                box=box,
                score=conf,
                passed=conf >= 0.42,
                reasons=[
                    f"Mandelbue {amet.get('mandelbue', 0):.0f}%",
                    f"Iris {amet.get('iris_sirkel', 0):.0f}%",
                    f"Par {int(max(0, p_corr) * 100)}%",
                ],
                side=side,
            )

        # --- PROFILMODUS (45–75° sideprofil): søk KUN på ansiktsfronten, ALDRI på øret/bakhodet! ---
        if profile_dir in ("profile_left", "profile_right"):
            if profile_dir == "profile_left":
                near_cands = get_scored_candidates(int(cw * 0.18), int(cw * 0.54), skin_l, n_keep=6)
                if not near_cands:
                    return None, None
                ns, nx, ny, nm = near_cands[0]
                near_part = to_eye_part((ns, nx, ny, 0.55, nm), side="right", box_w_scale=0.22)
                # Sjekk om et ekte bortre øye også er tydelig synlig til VENSTRE for det nære øyet (45° 3/4-profil)
                far_x_hi = max(int(cw * 0.08), nx - int(cw * 0.16))
                far_cands = get_scored_candidates(int(cw * 0.05), far_x_hi, skin_l, n_keep=3)
                far_part = None
                for fs, fx_c, fy_c, fm in far_cands:
                    if abs(fy_c - ny) <= int(ch * 0.08) and fs >= max(0.42, ns * 0.62):
                        far_part = to_eye_part((fs, fx_c, fy_c, 0.45, fm), side="left", box_w_scale=0.18)
                        break
                if far_part is not None and far_part.passed:
                    return far_part, near_part
                near_part.side = "left"
                return near_part, None
            else:
                near_cands = get_scored_candidates(int(cw * 0.46), int(cw * 0.82), skin_r, n_keep=6)
                if not near_cands:
                    return None, None
                ns, nx, ny, nm = near_cands[0]
                near_part = to_eye_part((ns, nx, ny, 0.55, nm), side="left", box_w_scale=0.22)
                far_x_lo = min(int(cw * 0.92), nx + int(cw * 0.16))
                far_cands = get_scored_candidates(far_x_lo, int(cw * 0.95), skin_r, n_keep=3)
                far_part = None
                for fs, fx_c, fy_c, fm in far_cands:
                    if abs(fy_c - ny) <= int(ch * 0.08) and fs >= max(0.42, ns * 0.62):
                        far_part = to_eye_part((fs, fx_c, fy_c, 0.45, fm), side="right", box_w_scale=0.18)
                        break
                if far_part is not None and far_part.passed:
                    return near_part, far_part
                near_part.side = "right"
                return None, near_part

        # --- FRONTAL / STANDARD 3/4-MODUS ---
        lx_lo, lx_hi = int(cw * 0.14), int(cw * 0.48)
        rx_lo, rx_hi = int(cw * 0.52), int(cw * 0.86)

        l_cands = get_scored_candidates(lx_lo, lx_hi, skin_l)
        r_cands = get_scored_candidates(rx_lo, rx_hi, skin_r)
        if not l_cands or not r_cands:
            return None, None

        ew_i = int(round(ew_c))
        eh_i = int(round(eh_c))
        best_pair_score = -1.0
        best_l = None
        best_r = None

        for ls, lx, ly, lm in l_cands:
            for rs, rx, ry, rm in r_cands:
                dy_frac = abs(ly - ry) / float(ch)
                if dy_frac > 0.13:
                    continue
                dx_frac = (rx - lx) / float(cw)
                if dx_frac < 0.22 or dx_frac > 0.58:
                    continue
                if skin_prob is not None:
                    l_sk = float(np.mean(skin_prob[max(0, ly - 8) : min(ch, ly + 10), max(0, lx - 8) : min(cw, lx + 8)]))
                    r_sk = float(np.mean(skin_prob[max(0, ry - 8) : min(ch, ry + 10), max(0, rx - 8) : min(cw, rx + 8)]))
                    if min(l_sk, r_sk) < 0.25:
                        continue

                mid_x = 0.5 * (lx + rx)
                mid_y = 0.5 * (ly + ry)
                mid_v = mid_y / float(ch)
                bx1 = max(0, int(round(mid_x - 0.16 * (rx - lx))))
                bx2 = min(cw, int(round(mid_x + 0.16 * (rx - lx))) + 1)
                by1 = max(0, int(round(mid_y - 3)))
                by2 = min(ch, int(round(mid_y + 4)))
                bridge_bonus = 1.0
                if skin_prob is not None and by2 > by1 and bx2 > bx1:
                    bridge_skin = float(np.mean(skin_prob[by1:by2, bx1:bx2]))
                    if bridge_skin < 0.22:
                        bridge_bonus = 0.35
                    else:
                        bridge_bonus = 0.72 + 0.28 * min(1.0, bridge_skin / 0.55)

                triad_bonus = 1.0
                if mid_v <= 0.56:
                    ny_t = min(ch - 14, int(round(mid_y + 0.02 * ch)))
                    ny_b = min(ch - 4, int(round(mid_y + 0.25 * ch)))
                    nw_est = max(12.0, (rx - lx) * 0.58)
                    nose_s, _ = score_nose_geometry_shape(face_maps, mid_x, ny_t, ny_b, nw_est, cheek_ref)
                    my1 = min(ch - 4, int(round(mid_y + 0.30 * ch)))
                    my2 = min(ch, int(round(mid_y + 0.46 * ch)))
                    mx1 = max(0, int(round(mid_x - 0.52 * (rx - lx))))
                    mx2 = min(cw, int(round(mid_x + 0.52 * (rx - lx))))
                    mouth_e = float(np.mean(gy[my1:my2, mx1:mx2])) if (my2 > my1 + 2 and mx2 > mx1 + 4) else 0.0
                    mouth_s = float(np.clip(mouth_e / 12.0, 0.0, 1.0))
                    triad_bonus = 0.65 + 0.25 * nose_s + 0.15 * mouth_s
                else:
                    triad_bonus = 0.62

                lp = gray_c[max(0, ly - eh_i // 2) : min(ch, ly + eh_i // 2), max(0, lx - ew_i // 2) : min(cw, lx + ew_i // 2)]
                rp = gray_c[max(0, ry - eh_i // 2) : min(ch, ry + eh_i // 2), max(0, rx - ew_i // 2) : min(cw, rx + ew_i // 2)]
                pair_corr = 0.35
                if lp.size > 20 and rp.size > 20:
                    rp_f = cv2.flip(cv2.resize(rp, (lp.shape[1], lp.shape[0])), 1).astype(np.float32)
                    lp_f = lp.astype(np.float32)
                    denom = float(np.std(lp_f) * np.std(rp_f)) + 1e-5
                    if denom > 20.0:
                        pair_corr = float(np.mean((lp_f - np.mean(lp_f)) * (rp_f - np.mean(rp_f))) / denom)

                level_bonus = 1.0 - 3.6 * dy_frac
                spacing_bonus = 1.0 - 1.5 * abs(dx_frac - 0.39)
                v_prior = math.exp(-((mid_v - 0.41) ** 2) / (2.0 * 0.13 * 0.13))
                corr_bonus = 0.58 + 0.42 * float(np.clip(pair_corr, 0.0, 1.0))
                score = (
                    (0.5 * (ls + rs))
                    * max(0.35, level_bonus)
                    * max(0.45, spacing_bonus)
                    * corr_bonus
                    * bridge_bonus
                    * triad_bonus
                    * (0.65 + 0.35 * v_prior)
                )
                if score > best_pair_score:
                    best_pair_score = score
                    best_l = (ls, lx, ly, pair_corr, lm)
                    best_r = (rs, rx, ry, pair_corr, rm)

        if best_l is None or best_r is None:
            return None, None

        return to_eye_part(best_l, "left"), to_eye_part(best_r, "right")

    def _discover_nose(
        self,
        face_maps: DenoisedEdgeMaps,
        face_box: List[int],
        left_eye: Optional[PartAnatomyScore],
        right_eye: Optional[PartAnatomyScore],
        profile_dir: str = "frontal",
    ) -> Optional[PartAnatomyScore]:
        """Finner nesen ved eksplisitt form-sjekk (både front-nese og utstikkende profilnese)."""
        fx1, fy1, fx2, fy2 = face_box
        fw, fh = float(fx2 - fx1), float(fy2 - fy1)
        ch, cw = face_maps.gray_clahe.shape[:2]

        cheek = face_maps.gray_denoised[int(ch * 0.48) : int(ch * 0.66), int(cw * 0.16) : int(cw * 0.84)]
        cheek_ref = float(np.percentile(cheek, 68))

        # --- PROFILNESE: stikker ut på ansiktsfronten foran det synlige øyet (ALDRI på glatt bakkinn!) ---
        if profile_dir in ("profile_left", "profile_right"):
            ref_eyes = [e for e in (left_eye, right_eye) if e is not None]
            if ref_eyes:
                eye_v = float(np.mean([(0.5 * (e.box[1] + e.box[3]) - fy1) / fh for e in ref_eyes]))
                if profile_dir == "profile_left":
                    # Nærmeste synlige øye (høyre-liggende av frontøynene); nesen ligger alltid til VENSTRE for det!
                    near_u = max((0.5 * (e.box[0] + e.box[2]) - fx1) / fw for e in ref_eyes)
                    if len(ref_eyes) == 2:
                        far_u = min((0.5 * (e.box[0] + e.box[2]) - fx1) / fw for e in ref_eyes)
                        target_u = float(np.clip(0.55 * far_u + 0.45 * near_u - 0.03, 0.08, near_u - 0.08))
                    else:
                        target_u = float(np.clip(near_u - 0.18, 0.07, max(0.09, near_u - 0.09)))
                    cx_lo = max(5, int(round((target_u - 0.09) * cw)))
                    cx_hi = max(cx_lo + 4, min(int(round((near_u - 0.05) * cw)), int(round((target_u + 0.08) * cw))))
                else:
                    near_u = min((0.5 * (e.box[0] + e.box[2]) - fx1) / fw for e in ref_eyes)
                    if len(ref_eyes) == 2:
                        far_u = max((0.5 * (e.box[0] + e.box[2]) - fx1) / fw for e in ref_eyes)
                        target_u = float(np.clip(0.55 * far_u + 0.45 * near_u + 0.03, near_u + 0.08, 0.92))
                    else:
                        target_u = float(np.clip(near_u + 0.18, min(0.91, near_u + 0.09), 0.93))
                    cx_lo = min(cw - 9, max(int(round((near_u + 0.05) * cw)), int(round((target_u - 0.08) * cw))))
                    cx_hi = min(cw - 5, max(cx_lo + 4, int(round((target_u + 0.09) * cw))))
            else:
                eye_v = 0.41
                target_u = 0.16 if profile_dir == "profile_left" else 0.84
                cx_lo = int(round((target_u - 0.08) * cw))
                cx_hi = int(round((target_u + 0.08) * cw))

            nw_c = cw * 0.21
            ny_top = max(int(ch * 0.32), int(round((eye_v + 0.01) * ch)))
            yb_lo = max(ny_top + 14, int(round((eye_v + 0.17) * ch)))
            yb_hi = min(int(ch * 0.74), int(round((eye_v + 0.29) * ch)))
            if cx_hi <= cx_lo + 1 or yb_hi <= yb_lo + 1:
                return None

            gray_eval = face_maps.gray_clahe
            abs_gx = np.abs(face_maps.gx)
            gy_s = face_maps.gy

            best_obj = -1.0
            best_xy = (int(round(target_u * cw)), int(round((eye_v + 0.23) * ch)))
            for cy_b in range(yb_lo, yb_hi + 1, 2):
                for cx_n in range(cx_lo, cx_hi + 1, 2):
                    hw = int(round(nw_c * 0.5))
                    xa, xb = max(0, cx_n - hw), min(cw, cx_n + hw + 1)
                    if xb - xa < 6 or cy_b - ny_top < 10:
                        continue
                    # Profilnesekant (|gx|) + mørk skygge/nesebor under nesetippen (gy < 0)
                    bridge_e = float(np.mean(abs_gx[ny_top : cy_b - 3, xa:xb])) / 14.0
                    under_patch = gray_eval[max(0, cy_b - 6) : min(ch, cy_b + 2), xa:xb]
                    tip_patch = gray_eval[max(0, cy_b - 13) : max(1, cy_b - 5), xa:xb]
                    tip_c = float(np.percentile(tip_patch, 75)) - float(np.percentile(under_patch, 15)) if (tip_patch.size and under_patch.size) else 0.0
                    nostril_s = float(np.clip(tip_c / 38.0, 0.0, 1.0))
                    under_gy = float(np.mean(np.maximum(0.0, -gy_s[max(0, cy_b - 5) : min(ch, cy_b + 2), xa:xb]))) / 14.0
                    raw_p = float(np.clip(0.38 * min(1.0, bridge_e) + 0.34 * nostril_s + 0.28 * min(1.0, under_gy), 0.0, 1.0))
                    u_dist = abs((cx_n / float(cw)) - target_u)
                    h_frac = (cy_b - ny_top) / float(ch)
                    obj = raw_p * max(0.55, 1.0 - 2.4 * u_dist) * max(0.65, 1.0 - 1.6 * abs(h_frac - 0.22))
                    if obj > best_obj:
                        best_obj = obj
                        best_xy = (cx_n, cy_b)

            nx_c, ny_bot = best_xy
            nose_w_px = (nw_c / float(cw)) * fw
            y_top_o = fy1 + (ny_top / float(ch)) * fh
            y_bot_o = min(fy2 - 4.0, fy1 + ((ny_bot + 2) / float(ch)) * fh)
            cx_o = fx1 + (nx_c / float(cw)) * fw
            box = [
                int(max(0, round(cx_o - nose_w_px * 0.5))),
                int(round(y_top_o)),
                int(round(cx_o + nose_w_px * 0.5)),
                int(round(y_bot_o)),
            ]
            conf = float(np.clip(0.38 + 0.56 * best_obj, 0.0, 0.95))
            return PartAnatomyScore(
                label="nese",
                box=box,
                score=conf,
                passed=conf >= 0.44,
                reasons=[f"Profilnese {int(best_obj * 100)}%"],
            )

        # --- FRONTAL / STANDARD 3/4-NESE ---
        if left_eye and right_eye:
            eye_mid_u = (0.5 * (left_eye.box[0] + left_eye.box[2] + right_eye.box[0] + right_eye.box[2]) * 0.5 - fx1) / fw
            eye_mid_v = (0.5 * (left_eye.box[1] + left_eye.box[3] + right_eye.box[1] + right_eye.box[3]) * 0.5 - fy1) / fh
            eye_sep_u = abs(0.5 * (right_eye.box[0] + right_eye.box[2]) - 0.5 * (left_eye.box[0] + left_eye.box[2])) / fw
        else:
            eye_mid_u, eye_mid_v, eye_sep_u = 0.50, 0.40, 0.39

        nw_c = float(np.clip(eye_sep_u * 0.58, 0.18, 0.27)) * cw
        ny_top = max(int(ch * 0.30), int(round((eye_mid_v + 0.02) * ch)))
        cx_lo = max(int(cw * 0.28), int(round((eye_mid_u - 0.09) * cw)))
        cx_hi = min(int(cw * 0.72), int(round((eye_mid_u + 0.09) * cw)))
        yb_lo = max(ny_top + 14, int(round((eye_mid_v + 0.18) * ch)))
        yb_hi = min(int(ch * 0.75), int(round((eye_mid_v + 0.33) * ch)))
        if cx_hi <= cx_lo + 2 or yb_hi <= yb_lo + 2:
            return None

        best_obj = -1.0
        best_shape_s = 0.0
        best_xy = (int(round(eye_mid_u * cw)), int(round((eye_mid_v + 0.25) * ch)))
        best_nmet: Dict[str, float] = {}

        for cy_b in range(yb_lo, yb_hi + 1, 2):
            for cx_n in range(cx_lo, cx_hi + 1, 2):
                shape_s, nmet = score_nose_geometry_shape(face_maps, cx_n, ny_top, cy_b, nw_c, cheek_ref)
                u_dist = abs((cx_n / float(cw)) - eye_mid_u)
                h_frac = (cy_b - ny_top) / float(ch)
                cent_bonus = 1.0 - 2.6 * u_dist
                len_bonus = 1.0 - 1.5 * abs(h_frac - 0.24)
                obj = shape_s * max(0.55, cent_bonus) * max(0.65, len_bonus)
                if obj > best_obj:
                    best_obj = obj
                    best_shape_s = shape_s
                    best_xy = (cx_n, cy_b)
                    best_nmet = nmet

        nx_c, ny_bot = best_xy
        nose_w_px = (nw_c / float(cw)) * fw
        y_top_o = fy1 + (ny_top / float(ch)) * fh
        y_bot_o = min(fy2 - 4.0, fy1 + ((ny_bot + 3) / float(ch)) * fh)
        cx_o = fx1 + (nx_c / float(cw)) * fw

        box = [
            int(round(cx_o - nose_w_px * 0.5)),
            int(round(y_top_o)),
            int(round(cx_o + nose_w_px * 0.5)),
            int(round(y_bot_o)),
        ]
        conf = float(np.clip(0.32 + 0.65 * best_shape_s, 0.0, 0.98))
        return PartAnatomyScore(
            label="nese",
            box=box,
            score=conf,
            passed=conf >= 0.44,
            reasons=[
                f"Neserygg {best_nmet.get('neserygg_kant', 0):.0f}%",
                f"Tipp {best_nmet.get('nesetipp_bue', 0):.0f}%",
                f"Nesebor {best_nmet.get('nesebor_par', 0):.0f}%",
            ],
        )

    def _discover_ears(
        self,
        bgr: np.ndarray,
        face_box: List[int],
        skin_crcb: Tuple[float, float],
        left_eye: Optional[PartAnatomyScore],
        right_eye: Optional[PartAnatomyScore],
        nose: Optional[PartAnatomyScore],
        profile_dir: str = "frontal",
    ) -> List[PartAnatomyScore]:
        """Finner synlige ører langs hodekant / bakhode i profil sjekket mot C-bue + hodevinkel."""
        h_img, w_img = bgr.shape[:2]
        fx1, fy1, fx2, fy2 = face_box
        fw, fh = float(fx2 - fx1), float(fy2 - fy1)

        eye_mid_u = 0.50
        left_margin = 0.16
        right_margin = 0.16
        vis_eyes = [e for e in (left_eye, right_eye) if e is not None]
        if len(vis_eyes) == 2:
            eye_cy = 0.5 * (0.5 * (left_eye.box[1] + left_eye.box[3]) + 0.5 * (right_eye.box[1] + right_eye.box[3]))
            ear_top_y = int(round(eye_cy - fh * 0.02))
            l_cx = 0.5 * (left_eye.box[0] + left_eye.box[2])
            r_cx = 0.5 * (right_eye.box[0] + right_eye.box[2])
            eye_mid_u = (0.5 * (l_cx + r_cx) - fx1) / max(1.0, fw)
            left_margin = (left_eye.box[0] - fx1) / max(1.0, fw)
            right_margin = (fx2 - right_eye.box[2]) / max(1.0, fw)
        elif len(vis_eyes) == 1:
            eye_cy = 0.5 * (vis_eyes[0].box[1] + vis_eyes[0].box[3])
            ear_top_y = int(round(eye_cy - fh * 0.01))
        else:
            ear_top_y = int(round(fy1 + fh * 0.40))

        if nose:
            ear_bot_y = int(round(nose.box[3] + fh * 0.04))
        else:
            ear_bot_y = int(round(fy1 + fh * 0.68))

        ear_h = int(round(np.clip(ear_bot_y - ear_top_y, fh * 0.21, fh * 0.29)))
        ear_w = int(round(np.clip(ear_h * 0.50, fw * 0.12, fw * 0.18)))
        ear_cy_ref = int(round(0.5 * (ear_top_y + ear_bot_y)))

        ears: List[PartAnatomyScore] = []
        for side in ("left", "right"):
            # Profilsperre: på venstre-profil er venstre side NESEN (kun høyre øre synlig!), og omvendt!
            if profile_dir == "profile_left" and side == "left":
                continue
            if profile_dir == "profile_right" and side == "right":
                continue

            if profile_dir == "frontal":
                if side == "left" and (
                    eye_mid_u < 0.43
                    or left_margin < 0.08
                    or (left_margin < 0.11 and right_margin > left_margin * 1.75)
                ):
                    continue
                if side == "right" and (
                    eye_mid_u > 0.57
                    or right_margin < 0.08
                    or (right_margin < 0.11 and left_margin > right_margin * 1.75)
                ):
                    continue

            if profile_dir == "profile_left":
                # I venstre-profil ligger eksponert høyre øre på baksiden av kinnet (u ~ 0.68..0.96)
                x_centers = [int(round(fx1 + fw * u)) for u in (0.68, 0.74, 0.80, 0.86, 0.92, 0.97)]
            elif profile_dir == "profile_right":
                # I høyre-profil ligger eksponert venstre øre på baksiden av kinnet (u ~ 0.04..0.32)
                x_centers = [int(round(fx1 + fw * u)) for u in (0.03, 0.08, 0.14, 0.20, 0.26, 0.32)]
            elif side == "left":
                x_centers = [int(round(fx1 + fw * off)) for off in (-0.06, -0.02, 0.01, 0.03)]
            else:
                x_centers = [int(round(fx2 + fw * off)) for off in (-0.03, -0.01, 0.02, 0.06)]
            y_centers = [ear_cy_ref + int(round(fh * dy)) for dy in (-0.02, 0.01, 0.04)]

            best_score = -1.0
            best_box = None
            best_reasons: List[str] = []

            for ecx in x_centers:
                if profile_dir == "frontal":
                    if side == "left" and left_eye is not None and ecx > left_eye.box[0] + int(fw * 0.02):
                        continue
                    if side == "right" and right_eye is not None and ecx < right_eye.box[2] - int(fw * 0.02):
                        continue
                for ecy in y_centers:
                    ex1 = max(0, ecx - ear_w // 2)
                    ey1 = max(0, ecy - ear_h // 2)
                    ex2 = min(w_img, ecx + ear_w // 2)
                    ey2 = min(h_img, ecy + ear_h // 2)
                    if (ex2 - ex1) < 10 or (ey2 - ey1) < 16:
                        continue

                    cand_box = [ex1, ey1, ex2, ey2]
                    if any(compute_iou(tuple(cand_box), tuple(e.box)) > 0.05 for e in vis_eyes):
                        continue
                    if nose is not None and compute_iou(tuple(cand_box), tuple(nose.box)) > 0.05:
                        continue

                    sc, emet = score_ear_c_shape(bgr[ey1:ey2, ex1:ex2], side, skin_crcb)
                    if sc > best_score:
                        best_score = sc
                        best_box = cand_box
                        best_reasons = [
                            f"C-bue {emet.get('c_bue', 0):.0f}%",
                            f"Hud {emet.get('hud_samsvar', 0):.0f}%",
                        ]

            if best_box is not None and best_score >= 0.43:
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
    # 4. FULL AUTOMATISK OPPDAGING (NLM + SCHARR/OTSU-CANNY + FORM-MATCHING)
    # =========================================================================

    def discover_in_image(self, bgr: np.ndarray, min_face_score: float = 0.44) -> FaceDiscoveryResult:
        """Oppdager Fjes, Øyne, Nese og Ører automatisk ved å sjekke mot antatt hode-, øye-, nese- og øreform."""
        if bgr is None or bgr.size == 0:
            return FaceDiscoveryResult(found=False, face_score=0.0, summary="Tomt bilde")

        cands, _, _, _ = self._find_head_candidates(bgr, max_candidates=8)
        if not cands:
            return FaceDiscoveryResult(found=False, face_score=0.0, summary="Fant ingen hodekandidat")

        best_face = None
        best_score = -1.0
        best_metrics: Dict[str, float] = {}
        best_reasons: List[str] = []
        best_crcb = (146.0, 114.0)

        for fbox, crcb, oval_sc, oval_met in cands:
            fscore, fmetrics, freasons = self.score_face_anatomy(bgr, fbox, head_oval_score=oval_sc, use_nlm=True)
            fmetrics.update({k: v for k, v in oval_met.items() if k not in fmetrics})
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
                summary=f"Ingen kandidat besto form- og anatomisjekk (beste: {int(max(0, best_score)*100)}% < {int(min_face_score*100)}%)",
            )

        # NLM støyfjerning + Scharr/Otsu-Canny + adaptivt hudkart + profilretning én gang på fjeset
        fx1, fy1, fx2, fy2 = best_face
        roi_bgr = bgr[fy1:fy2, fx1:fx2]
        roi_small = cv2.resize(roi_bgr, (96, 112), interpolation=cv2.INTER_AREA)
        gray_in = cv2.cvtColor(roi_small, cv2.COLOR_BGR2GRAY)
        face_maps = compute_scharr_otsu_canny(gray_in, use_nlm=True, nlm_strength=7.5, clahe_clip=2.2)
        skin_prob = self._compute_face_skin_prob(roi_small)
        profile_dir, hair_mask, _ = self._estimate_profile_direction(roi_small)

        parts: List[PartAnatomyScore] = []
        eye_l, eye_r = self._discover_eye_pair(
            face_maps, best_face, skin_prob=skin_prob, profile_dir=profile_dir, hair_mask=hair_mask
        )
        if eye_l and eye_l.passed:
            parts.append(eye_l)
        if eye_r and eye_r.passed:
            parts.append(eye_r)

        nose = self._discover_nose(face_maps, best_face, eye_l, eye_r, profile_dir=profile_dir)
        if nose and nose.passed:
            parts.append(nose)

        # Del-veiledet finjustering av Fjes-boks (kun i front-modus der begge øyne har bred avstand)
        if profile_dir == "frontal" and eye_l and eye_r and eye_l.passed and eye_r.passed:
            h_img, w_img = bgr.shape[:2]
            eye_y = 0.5 * (0.5 * (eye_l.box[1] + eye_l.box[3]) + 0.5 * (eye_r.box[1] + eye_r.box[3]))
            eye_sep = abs(0.5 * (eye_r.box[0] + eye_r.box[2]) - 0.5 * (eye_l.box[0] + eye_l.box[2]))
            if eye_sep >= 14.0:
                est_fh = eye_sep * 3.10
                if nose and nose.passed:
                    nose_bot_y = float(nose.box[3])
                    est_fh = max(est_fh, (nose_bot_y - eye_y) * 3.85)
                est_y2 = int(round(min(h_img, eye_y + est_fh * 0.60)))
                est_y1 = int(round(max(0, eye_y - est_fh * 0.42)))
                cur_fh = float(best_face[3] - best_face[1])
                if est_y2 > best_face[3] + int(cur_fh * 0.08):
                    best_face[3] = min(h_img, int(round(0.45 * best_face[3] + 0.55 * est_y2)))
                if best_face[1] < est_y1 - int(cur_fh * 0.14):
                    best_face[1] = max(0, int(round(0.50 * best_face[1] + 0.50 * est_y1)))

        ears = self._discover_ears(bgr, best_face, best_crcb, eye_l, eye_r, nose, profile_dir=profile_dir)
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
        ]
        enforced_parts = enforce_human_anatomy_limits(best_face, raw_part_dicts, profile_dir=profile_dir)
        face_dict = {
            "label": "fjes",
            "box": list(best_face),
            "score": round(best_score, 3),
            "auto": True,
            "side": None,
            "reasons": list(best_reasons),
        }
        boxes = [face_dict] + enforced_parts
        all_parts = [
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
            f"Form-verifisert Fjes ({int(best_score*100)}%, oval {best_metrics.get('hodeform_oval', 0):.0f}%) • "
            f"Øyne: {sum(1 for b in enforced_parts if b['label']=='oye')}/2 • "
            f"Nese: {sum(1 for b in enforced_parts if b['label']=='nese')}/1 • "
            f"Ører: {sum(1 for b in enforced_parts if b['label']=='ore')}/2"
        )
        return FaceDiscoveryResult(
            found=True,
            face_score=best_score,
            boxes=boxes,
            parts=all_parts,
            face_metrics=best_metrics,
            summary=summary,
        )

    # =========================================================================
    # 5. KRYSS-SJEKK AV HOG-DETEKSJONER MOT FORM- OG ANATOMIKRAV (LIVE & VERIFISERING)
    # =========================================================================

    def _score_part_candidate(
        self,
        bgr: np.ndarray,
        part_det: dict,
        face_box: List[int],
        skin_crcb: Tuple[float, float],
        face_maps: Optional[DenoisedEdgeMaps] = None,
        cheek_ref: float = 128.0,
        skin_prob: Optional[np.ndarray] = None,
        profile_dir: str = "frontal",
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

        if lbl == "oye":
            if profile_dir == "profile_left" and u > 0.60:
                return 0.05
            if profile_dir == "profile_right" and u < 0.40:
                return 0.05
            if not (0.04 <= u <= 0.96 and 0.22 <= v <= 0.60):
                return 0.08
            if face_maps is not None:
                ch, cw = face_maps.gray_clahe.shape[:2]
                sc_almond, _ = score_eye_almond_shape(
                    face_maps,
                    cx=u * cw,
                    cy=v * ch,
                    ew=max(10.0, (bw / fw) * cw),
                    eh=max(8.0, (bh / fh) * ch),
                    cheek_ref=cheek_ref,
                    skin_prob_map=skin_prob,
                )
                return float(np.clip(0.20 + 0.80 * sc_almond, 0.0, 1.0))

        if lbl == "nese":
            if profile_dir == "profile_left":
                if not (0.03 <= u <= 0.54 and 0.36 <= v <= 0.78):
                    return 0.06
            elif profile_dir == "profile_right":
                if not (0.46 <= u <= 0.97 and 0.36 <= v <= 0.78):
                    return 0.06
            elif not (0.24 <= u <= 0.76 and 0.36 <= v <= 0.78):
                return 0.08
            if face_maps is not None:
                ch, cw = face_maps.gray_clahe.shape[:2]
                y_t = max(2.0, ((y1 - fy1) / fh) * ch)
                y_b = min(ch - 3.0, ((y2 - fy1) / fh) * ch)
                sc_nose, _ = score_nose_geometry_shape(
                    face_maps,
                    cx=u * cw,
                    y_top=y_t,
                    y_bot=y_b,
                    nw=max(12.0, (bw / fw) * cw),
                    cheek_ref=cheek_ref,
                )
                return float(np.clip(0.28 + 0.72 * sc_nose, 0.0, 1.0))

        if lbl == "ore":
            side = part_det.get("side") or ("left" if u <= 0.5 else "right")
            if profile_dir == "profile_left":
                if side == "left" or not (0.62 <= u <= 1.16):
                    return 0.04
            elif profile_dir == "profile_right":
                if side == "right" or not (-0.16 <= u <= 0.38):
                    return 0.04
            else:
                if side == "left" and not (-0.18 <= u <= 0.11):
                    return 0.05
                if side == "right" and not (0.89 <= u <= 1.18):
                    return 0.05
            if not (0.30 <= v <= 0.72):
                return 0.06
            sc_ear, _ = score_ear_c_shape(bgr[y1:y2, x1:x2], side, skin_crcb)
            return sc_ear

        return 0.5

    def verify_faces(
        self,
        bgr: np.ndarray,
        face_detections: List[dict],
        strict_face_check: bool = True,
        max_faces: int = 1,
        min_face_anatomy: float = 0.44,
    ) -> List[dict]:
        """Verifiserer og velger ut gyldige fjes-bokser FØR del-deteksjon."""
        if not face_detections or bgr is None or bgr.size == 0:
            return []

        verified_faces: List[dict] = []
        for f in face_detections:
            if f.get("label") != "fjes":
                continue
            # Bruk rask bilateral i live-verifisering (NLM brukes ved auto-oppdaging) for høy FPS!
            anat_score, metrics, _ = self.score_face_anatomy(bgr, f["box"], use_nlm=False)
            if strict_face_check and anat_score < min_face_anatomy:
                continue
            combined = 0.72 * float(f["score"]) + 0.28 * anat_score if strict_face_check else float(f["score"])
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
        min_face_anatomy: float = 0.44,
        min_part_anatomy: float = 0.34,
    ) -> List[dict]:
        """Kryss-sjekker HOG-deteksjoner mot form- & anatomikrav og håndhever ALLTID: maks 2 øyne, 1 nese, 2 ører."""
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
            fx1, fy1, fx2, fy2 = [max(0, int(v)) for v in vf["box"]]
            fx2, fy2 = min(w_img, fx2), min(h_img, fy2)
            fw, fh = max(16.0, float(fx2 - fx1)), max(16.0, float(fy2 - fy1))

            cx1, cx2 = max(0, int(fx1 + fw * 0.25)), min(w_img, int(fx2 - fw * 0.25))
            cy1, cy2 = max(0, int(fy1 + fh * 0.30)), min(h_img, int(fy2 - fh * 0.25))
            if cx2 > cx1 and cy2 > cy1:
                sub_ycc = ycrcb_full[cy1:cy2, cx1:cx2]
                skin_crcb = (float(np.median(sub_ycc[:, :, 1])), float(np.median(sub_ycc[:, :, 2])))
            else:
                skin_crcb = (146.0, 114.0)

            # Bygg Scharr/Otsu-Canny-kart + adaptivt hudkart + profilretning én gang per ansikt
            face_maps = None
            skin_prob = None
            profile_dir = "frontal"
            cheek_ref = 128.0
            if fx2 > fx1 + 16 and fy2 > fy1 + 16:
                roi_small = cv2.resize(bgr[fy1:fy2, fx1:fx2], (96, 112), interpolation=cv2.INTER_AREA)
                f_roi = cv2.cvtColor(roi_small, cv2.COLOR_BGR2GRAY)
                face_maps = compute_scharr_otsu_canny(f_roi, use_nlm=False, clahe_clip=2.2)
                skin_prob = self._compute_face_skin_prob(roi_small)
                profile_dir, _, _ = self._estimate_profile_direction(roi_small)
                cheek_ref = float(np.percentile(face_maps.gray_denoised[54:74, 16:80], 68))

            scored_parts: List[dict] = []
            for p in parts_by_face[fi]:
                p_anat = self._score_part_candidate(
                    bgr,
                    p,
                    vf["box"],
                    skin_crcb,
                    face_maps=face_maps,
                    cheek_ref=cheek_ref,
                    skin_prob=skin_prob,
                    profile_dir=profile_dir,
                )
                if strict_face_check and p_anat < min_part_anatomy:
                    continue
                vp = dict(p)
                vp["score"] = float(np.clip(0.70 * float(p["score"]) + 0.30 * p_anat, 0.0, 0.99)) if strict_face_check else float(p["score"])
                vp["anatomy_score"] = round(p_anat, 3)
                vp["face_id"] = fi
                scored_parts.append(vp)

            enforced = enforce_human_anatomy_limits(vf["box"], scored_parts, profile_dir=profile_dir)
            for ep in enforced:
                ep["face_id"] = fi
            final_dets.extend(enforced)

        return final_dets
