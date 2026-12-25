"""Automatisk deteksjon og fjerning av allerede påtegnede annoteringsfirkanter og etiketter.

Når et bilde eller skjermbilde allerede har fargede rammer og tekst-etiketter brent inn i
pikslene (f.eks. fra et tidligere kjøringseksempel eller et annet annoteringsverktøy), vil
BoxCleaner:
1. Skille syntetiske overlay-elementer fra naturlige foto per fargetone (0% endring på rene
   portretter – selv med trebord, varm lampe og fargerike klær).
2. Detektere både fylte etikett-piller (flat mettet farge med skarp topp-/bunnkant og mørk
   eller lys tekst inni) og hule akse-justerte firkantrammer + deres svarte dobbeltkonturer.
3. Gjenoppbygge bildet under firkantene med OpenCV Telea-inpainting slik at
   AnatomicalPriorEngine og HOG-detektoren kan finne og korrigere ansiktet og delene på nytt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class BoxCleanResult:
    image: np.ndarray
    had_burned_boxes: bool
    box_count: int = 0
    pill_count: int = 0
    mask_pct: float = 0.0
    mask: np.ndarray = field(default_factory=lambda: np.zeros((1, 1), dtype=np.uint8))

    @property
    def summary(self) -> str:
        if not self.had_burned_boxes:
            return "Ingen brente firkanter funnet (originalbilde uendret)"
        return (
            f"Fjernet {self.box_count} firkantsegment(er) og {self.pill_count} etikett(er) "
            f"({self.mask_pct:.1f}% av bildet restaurert)"
        )


class AnnotationBoxCleaner:
    """Finner og fjerner brente annoteringsbokser og etiketter før analyse/korrigering."""

    def clean(self, bgr: np.ndarray) -> BoxCleanResult:
        if bgr is None or bgr.size == 0:
            return BoxCleanResult(image=bgr, had_burned_boxes=False)

        h, w = bgr.shape[:2]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        H, S, V = cv2.split(hsv)

        # Levende, syntetiske overlay-piksler; strengere krav på varme tre-/hudtoner (H 5..21)
        warm_wood = (H >= 5) & (H <= 21)
        vivid = ((~warm_wood) & (S >= 120) & (V >= 108)) | (warm_wood & (S >= 165) & (V >= 155))
        if np.count_nonzero(vivid) < 100:
            return BoxCleanResult(image=bgr.copy(), had_burned_boxes=False)

        box_mask = np.zeros((h, w), dtype=np.uint8)
        pill_mask = np.zeros((h, w), dtype=np.uint8)
        detected_boxes: List[Tuple[int, int, int, int]] = []
        detected_pills: List[Tuple[int, int, int, int]] = []

        min_side = max(16, int(round(min(h, w) * 0.024)))

        for h_center in range(0, 180, 12):
            dh = np.abs(H.astype(np.int16) - h_center)
            dh = np.minimum(dh, 180 - dh)
            color_m = (vivid & (dh <= 10)).astype(np.uint8) * 255
            if np.count_nonzero(color_m) < 80:
                continue

            # --- A. Fylte etikett-piller (flate rektangler med mørk/lys tekst inni) ---
            closed = cv2.morphologyEx(color_m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 15)))
            opened_p = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (19, 13)))
            np_l, _, p_stats, _ = cv2.connectedComponentsWithStats(opened_p, connectivity=8)

            for lbl in range(1, np_l):
                x, y, bw, bh, area = p_stats[lbl]
                if bw < 26 or bh < 14 or bh > max(64, int(h * 0.11)) or bw > int(w * 0.44):
                    continue
                if bw < bh * 1.15:
                    continue
                fill = area / float(bw * bh)
                if fill < 0.76:
                    continue

                # Skarp horisontal topp- og bunnkant (etiketten er ikke del av en større vegg/genser)
                top_out = color_m[max(0, y - 4) : max(1, y - 1), x : x + bw]
                bot_out = color_m[min(h - 1, y + bh + 1) : min(h, y + bh + 4), x : x + bw]
                if (np.mean(top_out > 0) > 0.25) or (np.mean(bot_out > 0) > 0.25):
                    continue

                sub_c = color_m[y : y + bh, x : x + bw] > 0
                if np.count_nonzero(sub_c) < area * 0.30:
                    continue

                # Syntetisk etikettbakgrunn har ekstremt jevn metning (s_iqr lav) og høy topp-lysstyrke (V p85)
                s_vals = S[y : y + bh, x : x + bw][sub_c]
                v_vals = V[y : y + bh, x : x + bw][sub_c]
                s_iqr = float(np.percentile(s_vals, 75) - np.percentile(s_vals, 25))
                v_p85 = float(np.percentile(v_vals, 85))
                if s_iqr < 25.0 and v_p85 >= 150.0:
                    rx1, ry1 = max(0, x - 4), max(0, y - 4)
                    rx2, ry2 = min(w - 1, x + bw + 4), min(h - 1, y + bh + 4)
                    cv2.rectangle(pill_mask, (rx1, ry1), (rx2, ry2), 255, -1)
                    detected_pills.append((rx1, ry1, rx2, ry2))

            # --- B. Hule firkantrammer i samme fargetone ---
            thick = cv2.morphologyEx(color_m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
            thin = cv2.subtract(color_m, cv2.dilate(thick, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))))
            thin = cv2.subtract(thin, pill_mask)

            horiz = cv2.morphologyEx(thin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (min_side, 1)))
            vert = cv2.morphologyEx(thin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_side)))
            if np.count_nonzero(horiz) < min_side or np.count_nonzero(vert) < min_side:
                continue

            hv = cv2.bitwise_or(horiz, vert)
            hv_dil = cv2.dilate(hv, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
            n_l, lbls, stats, _ = cv2.connectedComponentsWithStats(hv_dil, connectivity=8)

            for lbl in range(1, n_l):
                x, y, bw, bh, _ = stats[lbl]
                if bw < min_side + 4 or bh < min_side + 4:
                    continue
                comp = lbls == lbl
                h_cnt = int(np.count_nonzero((horiz > 0) & comp))
                v_cnt = int(np.count_nonzero((vert > 0) & comp))
                if h_cnt < min_side or v_cnt < min_side:
                    continue

                band = 7
                top_cov = float(np.mean(np.any(horiz[y : min(h, y + band), x : x + bw] > 0, axis=0)))
                bot_cov = float(np.mean(np.any(horiz[max(0, y + bh - band) : y + bh, x : x + bw] > 0, axis=0)))
                left_cov = float(np.mean(np.any(vert[y : y + bh, x : min(w, x + band)] > 0, axis=1)))
                right_cov = float(np.mean(np.any(vert[y : y + bh, max(0, x + bw - band) : x + bw] > 0, axis=1)))
                sides_ok = sum(cov >= 0.42 for cov in (top_cov, bot_cov, left_cov, right_cov))

                dil_h = cv2.dilate(horiz & (comp.astype(np.uint8) * 255), cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
                dil_v = cv2.dilate(vert & (comp.astype(np.uint8) * 255), cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
                n_corners, _ = cv2.connectedComponents(cv2.bitwise_and(dil_h, dil_v))
                n_corners -= 1

                line_px = (hv > 0) & comp
                s_std = float(np.std(S[line_px])) if np.count_nonzero(line_px) > 10 else 99.0

                if (sides_ok >= 3 or (sides_ok >= 2 and n_corners >= 3)) and s_std < 32.0:
                    box_mask[line_px] = 255
                    detected_boxes.append((x, y, x + bw, y + bh))

        # Dedupliser overlappende pille-telling fra nabofarge-vinduer
        n_unique_pills, _ = cv2.connectedComponents(pill_mask)
        n_unique_pills = max(0, n_unique_pills - 1)

        if len(detected_boxes) == 0:
            return BoxCleanResult(image=bgr.copy(), had_burned_boxes=False)

        # --- C. Utvid masken til svarte dobbeltkonturer og JPEG-ringer rett inntil strekene ---
        # Skaler morfologi etter bildestørrelse slik at små bilder (f.eks. 320x240) ikke over-utvides!
        small_img = min(h, w) < 420
        k_near = (5, 5) if small_img else (9, 9)
        k_final = (3, 3) if small_img else (5, 5)
        raw_overlay = cv2.bitwise_or(
            cv2.dilate(box_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))),
            pill_mask,
        )
        near_outline = cv2.dilate(raw_overlay, cv2.getStructuringElement(cv2.MORPH_RECT, k_near))
        dark_outline = ((V < 90) & (near_outline > 0)).astype(np.uint8) * 255

        full_mask = cv2.bitwise_or(raw_overlay, dark_outline)
        full_mask = cv2.dilate(full_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, k_final))

        mask_pct = 100.0 * float(np.mean(full_mask > 0))
        max_pct = 34.0 if (small_img and n_unique_pills >= 2) else 28.0
        if mask_pct < 0.20 or mask_pct > max_pct:
            return BoxCleanResult(
                image=bgr.copy(),
                had_burned_boxes=False,
                box_count=len(detected_boxes),
                pill_count=n_unique_pills,
                mask_pct=round(mask_pct, 2),
            )

        # Telea-inpainting gjenoppbygger hud, øyne, nese, ører og bakgrunn jevnt under firkantene
        cleaned = cv2.inpaint(bgr, full_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        return BoxCleanResult(
            image=cleaned,
            had_burned_boxes=True,
            box_count=len(detected_boxes),
            pill_count=n_unique_pills,
            mask_pct=round(mask_pct, 2),
            mask=full_mask,
        )
