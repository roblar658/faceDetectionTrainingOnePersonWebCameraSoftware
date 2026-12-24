"""Sanntids visuell hode-veiledning og stabil pose-verifisering (v3 – uten ferdigtrente modeller).

Designet for ekte, støyete webkameraer med ujevnt lys, hår, skjegg/bart og mønstret bakgrunn:
1. Stabil hode-sporing: Myk YCrCb-hudkrominans (tilpasset nordisk/blandet belysning) +
   romlig kontinuitetsprior (hindrer at bakgrunnen stjeler boksen) + rullende median (7 rammer)
   + dempet lavpassfilter (EMA).
2. Rolig Pose 1-kalibrering: På Pose 1 kreves kun sentrering i ovalen, riktig avstand og
   rolig bilde – ingen falske vinkeladvarsler før ditt personlige nullpunkt er lagret.
3. Personlig mal-sporing etter Pose 1 (Rotated NCC Template Matching):
   Sammenligner direkte mot DIN egen nøytrale Pose 1 over roterte vinkler (-24°..+24°).
   Hår, bart, øyenbryn og skygger er en del av malen, så rett hode gir alltid ~0° roll/yaw/pitch!
4. Null flimring i beskjeder: Schmitt-trigger hysterese på alle sjekker + minimum 0,85 s
   visningstid per veiledningsbeskjed + myk nedtrapping på auto-opptaksbuen.
"""

from __future__ import annotations

import math
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import DEFAULT_THEME, THEMES


@dataclass(frozen=True)
class PoseSpec:
    """Kravspesifikasjon og visuell veiledning for én opptakspose."""

    index: int
    title: str
    description: str
    target_cx: float = 0.50
    target_cy: float = 0.48
    target_scale: float = 0.48
    scale_tol: float = 0.14
    pos_tol: float = 0.13
    yaw_range: Tuple[float, float] = (-14.0, 14.0)      # Negativ = sving venstre, Positiv = høyre
    pitch_range: Tuple[float, float] = (-15.0, 15.0)    # Positiv = haken opp, Negativ = haken ned
    roll_range: Tuple[float, float] = (-14.0, 14.0)     # Negativ = vipp venstre, Positiv = høyre
    lighting_mode: str = "normal"    # "normal" | "side_light" | "dim"
    expression_mode: str = "any"     # "neutral" | "smile" | "squint" | "any"
    require_novelty: bool = True
    target_yaw_visual: float = 0.0
    target_pitch_visual: float = 0.0
    target_roll_visual: float = 0.0
    ear_side_visual: str = "both"    # "both" | "right" | "left" | "none"


POSE_SPECS: List[PoseSpec] = [
    PoseSpec(
        1, "1. Rett frem – nøytralt",
        "Plasser hodet midt i ovalen, se rett i kamera og hold rolig. Denne posen kalibrerer ditt nullpunkt.",
        target_cx=0.50, target_cy=0.48, target_scale=0.48, scale_tol=0.16, pos_tol=0.14,
        yaw_range=(-14.0, 14.0), pitch_range=(-16.0, 16.0), roll_range=(-14.0, 14.0),
        expression_mode="neutral", require_novelty=False,
        ear_side_visual="both",
    ),
    PoseSpec(
        2, "2. Rett frem – lite smil",
        "Hold hodet rett i ovalen og smil tydelig (endrer kinn- og munnområdet fra nøytral referanse).",
        target_cx=0.50, target_cy=0.48, target_scale=0.48,
        yaw_range=(-18.0, 18.0), pitch_range=(-18.0, 18.0), roll_range=(-16.0, 16.0),
        expression_mode="smile", require_novelty=True,
        ear_side_visual="both",
    ),
    PoseSpec(
        3, "3. Lett sving til venstre (15°)",
        "Snu hodet lett mot venstre (følg pilen) så høyre øre kommer tydelig frem i den markerte sonen.",
        target_cx=0.50, target_cy=0.48, target_scale=0.48,
        yaw_range=(-30.0, -7.0), pitch_range=(-22.0, 22.0), roll_range=(-18.0, 18.0),
        target_yaw_visual=-16.0, ear_side_visual="right",
    ),
    PoseSpec(
        4, "4. Mer sving til venstre (30°)",
        "Snu hodet tydelig mer mot venstre (ca. 30°) for sterk profil på høyre øre og neserygg.",
        target_cx=0.50, target_cy=0.48, target_scale=0.48,
        yaw_range=(-52.0, -14.0), pitch_range=(-24.0, 24.0), roll_range=(-20.0, 20.0),
        target_yaw_visual=-30.0, ear_side_visual="right",
    ),
    PoseSpec(
        5, "5. Lett sving til høyre (15°)",
        "Snu hodet lett mot høyre (følg pilen) så venstre øre kommer tydelig frem i den markerte sonen.",
        target_cx=0.50, target_cy=0.48, target_scale=0.48,
        yaw_range=(7.0, 30.0), pitch_range=(-22.0, 22.0), roll_range=(-18.0, 18.0),
        target_yaw_visual=16.0, ear_side_visual="left",
    ),
    PoseSpec(
        6, "6. Mer sving til høyre (30°)",
        "Snu hodet tydelig mer mot høyre (ca. 30°) for sterk profil på venstre øre og neserygg.",
        target_cx=0.50, target_cy=0.48, target_scale=0.48,
        yaw_range=(14.0, 52.0), pitch_range=(-24.0, 24.0), roll_range=(-20.0, 20.0),
        target_yaw_visual=30.0, ear_side_visual="left",
    ),
    PoseSpec(
        7, "7. Hodet lett opp",
        "Vipp haken oppover slik at øynene stiger mot den øvre hjelpelinjen.",
        target_cx=0.50, target_cy=0.46, target_scale=0.48,
        yaw_range=(-20.0, 20.0), pitch_range=(6.0, 38.0), roll_range=(-18.0, 18.0),
        target_pitch_visual=16.0, ear_side_visual="both",
    ),
    PoseSpec(
        8, "8. Hodet lett ned",
        "Vipp haken nedover slik at øynene senkes mot den nedre hjelpelinjen.",
        target_cx=0.50, target_cy=0.50, target_scale=0.48,
        yaw_range=(-20.0, 20.0), pitch_range=(-38.0, -6.0), roll_range=(-18.0, 18.0),
        target_pitch_visual=-16.0, ear_side_visual="both",
    ),
    PoseSpec(
        9, "9. Nærmere kamera",
        "Len deg nærmere kameraet til hodet fyller den store ovalen.",
        target_cx=0.50, target_cy=0.49, target_scale=0.63, scale_tol=0.13,
        yaw_range=(-20.0, 20.0), pitch_range=(-20.0, 20.0), roll_range=(-18.0, 18.0),
        ear_side_visual="both",
    ),
    PoseSpec(
        10, "10. Lenger unna kamera",
        "Len deg lenger bakover til hodet passer inni den mindre ovalen.",
        target_cx=0.50, target_cy=0.47, target_scale=0.35, scale_tol=0.11,
        yaw_range=(-20.0, 20.0), pitch_range=(-20.0, 20.0), roll_range=(-18.0, 18.0),
        ear_side_visual="both",
    ),
    PoseSpec(
        11, "11. Skrå vinkel venstre + smil",
        "Snu hodet lett mot venstre og smil for å kombinere vinkel og uttrykk.",
        target_cx=0.50, target_cy=0.48, target_scale=0.48,
        yaw_range=(-36.0, -7.0), pitch_range=(-22.0, 22.0), roll_range=(-18.0, 18.0),
        expression_mode="smile", target_yaw_visual=-18.0, ear_side_visual="right",
    ),
    PoseSpec(
        12, "12. Skrå vinkel høyre + nøytralt",
        "Snu hodet lett mot høyre med nøytralt uttrykk.",
        target_cx=0.50, target_cy=0.48, target_scale=0.48,
        yaw_range=(7.0, 36.0), pitch_range=(-22.0, 22.0), roll_range=(-18.0, 18.0),
        expression_mode="any", target_yaw_visual=18.0, ear_side_visual="left",
    ),
    PoseSpec(
        13, "13. Annet lys (sidelys / lampe)",
        "Skap ujevnt sidelys (snu deg mot vindu/lampe eller skygg én side av fjeset).",
        target_cx=0.50, target_cy=0.48, target_scale=0.48,
        yaw_range=(-22.0, 22.0), pitch_range=(-20.0, 20.0), roll_range=(-18.0, 18.0),
        lighting_mode="side_light", ear_side_visual="both",
    ),
    PoseSpec(
        14, "14. Dempet lys / skygge",
        "Demp lyset i rommet eller flytt deg litt i skyggen – tester Auto-CLAHE under mørke forhold.",
        target_cx=0.50, target_cy=0.48, target_scale=0.48,
        yaw_range=(-22.0, 22.0), pitch_range=(-20.0, 20.0), roll_range=(-18.0, 18.0),
        lighting_mode="dim", ear_side_visual="both",
    ),
    PoseSpec(
        15, "15. Hodet på skakke (venstre)",
        "Vipp hodet mot venstre skulder (~10–15°) så det følger den skråstilte ovalen.",
        target_cx=0.50, target_cy=0.48, target_scale=0.48,
        yaw_range=(-22.0, 22.0), pitch_range=(-20.0, 20.0), roll_range=(-30.0, -6.0),
        target_roll_visual=-13.0, ear_side_visual="both",
    ),
    PoseSpec(
        16, "16. Hodet på skakke (høyre)",
        "Vipp hodet mot høyre skulder (~10–15°) så det følger den skråstilte ovalen.",
        target_cx=0.50, target_cy=0.48, target_scale=0.48,
        yaw_range=(-22.0, 22.0), pitch_range=(-20.0, 20.0), roll_range=(6.0, 30.0),
        target_roll_visual=13.0, ear_side_visual="both",
    ),
    PoseSpec(
        17, "17. Øyne halvlukket / mysing",
        "Hold hodet rolig i ovalen og mys / lukk øynene halvt for å gjøre øyedetektoren robust.",
        target_cx=0.50, target_cy=0.48, target_scale=0.48,
        yaw_range=(-18.0, 18.0), pitch_range=(-18.0, 18.0), roll_range=(-16.0, 16.0),
        expression_mode="squint", ear_side_visual="both",
    ),
    PoseSpec(
        18, "18. Flyttet til siden (variert bakgrunn)",
        "Flytt hele hodet inn i den venstre ovalen slik at plassering og bakgrunn varierer.",
        target_cx=0.33, target_cy=0.48, target_scale=0.44, pos_tol=0.14, scale_tol=0.15,
        yaw_range=(-22.0, 22.0), pitch_range=(-20.0, 20.0), roll_range=(-18.0, 18.0),
        ear_side_visual="both",
    ),
]


@dataclass
class CheckItem:
    key: str
    label: str
    passed: bool
    detail: str


@dataclass
class PoseObservation:
    """Målt hodetilstand i nåværende bilde."""

    head_found: bool = False
    cx: float = 0.50
    cy: float = 0.48
    head_w: float = 0.0
    head_h: float = 0.0
    box: Tuple[int, int, int, int] = (0, 0, 0, 0)
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    face_brightness: float = 0.0
    lr_light_asym: float = 0.0
    lower_face_diff: float = 0.0
    eye_band_diff: float = 0.0
    motion_score: float = 0.0
    sharpness: float = 0.0
    novelty_diff: float = 1.0
    tpl_corr: float = 0.0
    canonical_roi: Optional[np.ndarray] = None
    raw_fx: float = 0.50
    raw_fy: float = 0.42
    raw_roll: float = 0.0
    skin_sample_crcb: Optional[Tuple[float, float]] = None


@dataclass
class PoseVerificationResult:
    """Samlet resultat av verifisering mot gjeldende PoseSpec."""

    pose: PoseSpec
    obs: PoseObservation
    checks: List[CheckItem] = field(default_factory=list)
    all_passed: bool = False
    passed_count: int = 0
    total_count: int = 0
    primary_instruction: str = ""
    calibrated: bool = False
    hold_progress: float = 0.0

    def to_telemetry_dict(self) -> dict:
        return {
            "pose_index": self.pose.index,
            "pose_title": self.pose.title,
            "verified": self.all_passed,
            "passed_checks": self.passed_count,
            "total_checks": self.total_count,
            "calibrated": self.calibrated,
            "cx": round(self.obs.cx, 3),
            "cy": round(self.obs.cy, 3),
            "head_scale": round(self.obs.head_h, 3),
            "yaw_deg": round(self.obs.yaw_deg, 1),
            "pitch_deg": round(self.obs.pitch_deg, 1),
            "roll_deg": round(self.obs.roll_deg, 1),
            "face_brightness": round(self.obs.face_brightness, 1),
            "lr_light_asym": round(self.obs.lr_light_asym, 3),
            "tpl_corr": round(self.obs.tpl_corr, 3),
        }


def _rotate_image_center(img: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 1e-2:
        return img
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
    return cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class HeadPoseVerifier:
    """Stabil, sanntids hode-sporer og pose-verifiserer (uten ferdigtrente modeller)."""

    ROLL_ANGLES = (-24.0, -18.0, -12.0, -6.0, 0.0, 6.0, 12.0, 18.0, 24.0)
    MSG_HOLD_SECONDS = 0.85

    def __init__(self) -> None:
        self.calibrated: bool = False
        self.base_fx: float = 0.50
        self.base_fy: float = 0.42
        self.base_roll: float = 0.0
        self.base_brightness: float = 130.0
        self.base_lr_asym: float = 0.0
        self.base_scale: float = 0.48
        self.base_roi: Optional[np.ndarray] = None
        self.skin_cr_mean: Optional[float] = None
        self.skin_cb_mean: Optional[float] = None

        # Personlig rotert mal-bank bygget fra brukerens egen Pose 1 (ingen ferdigtrente modeller!)
        self._rot_templates: Dict[float, np.ndarray] = {}
        self._base_tpl_peak: Tuple[float, float] = (0.50, 0.50)

        # Temporal stabilisering (median-buffer + EMA + romlig anker + hysterese + beskjed-lås)
        self._prev_blur_gray: Optional[np.ndarray] = None
        self._captured_rois: List[np.ndarray] = []
        self._med_buf: Dict[str, Deque[float]] = {
            k: deque(maxlen=7) for k in ("cx", "cy", "head_w", "head_h", "yaw", "pitch", "roll")
        }
        self._smooth: Optional[Dict[str, float]] = None
        self._last_anchor_center: Optional[Tuple[float, float]] = None
        self._miss_streak: int = 0
        self._last_obs: Optional[PoseObservation] = None

        # Hysterese og beskjed-debounce (fjerner flimring i tekst og sjekkliste!)
        self._active_pose_index: int = -1
        self._prev_check_ok: Dict[str, bool] = {}
        self._locked_msg_key: Optional[str] = None
        self._locked_msg_text: str = ""
        self._locked_msg_since: float = 0.0

    def reset_calibration(self) -> None:
        self.calibrated = False
        self.base_fx = 0.50
        self.base_fy = 0.42
        self.base_roll = 0.0
        self.base_brightness = 130.0
        self.base_lr_asym = 0.0
        self.base_scale = 0.48
        self.base_roi = None
        self.skin_cr_mean = None
        self.skin_cb_mean = None
        self._rot_templates.clear()
        self._reset_temporal_state()

    def _reset_temporal_state(self) -> None:
        for dq in self._med_buf.values():
            dq.clear()
        self._smooth = None
        self._prev_check_ok.clear()
        self._locked_msg_key = None
        self._locked_msg_text = ""
        self._locked_msg_since = 0.0

    def reset_pose_ui_state(self) -> None:
        """Kalles når bruker bytter til en ny pose slik at hysterese/beskjed starter friskt."""
        self._prev_check_ok.clear()
        self._locked_msg_key = None
        self._locked_msg_text = ""
        self._locked_msg_since = 0.0

    def clear_captured_history(self) -> None:
        self._captured_rois.clear()

    def _build_personal_templates(self, canon_gray: np.ndarray) -> None:
        """Lager roterte kopier av brukerens egen nøytrale kjerne-ansiktsmal (øyne+nese)."""
        ch, cw = canon_gray.shape[:2]  # 120 x 96
        # Eksakt 1:1 skala kjerne-utsnitt (øyne + nese + overleppe) -> corr=1.00 på nullpunktet!
        ty1, ty2 = int(ch * 0.18), int(ch * 0.18) + 56
        tx1, tx2 = int(cw * 0.21), int(cw * 0.21) + 56
        base_tpl = canon_gray[ty1:ty2, tx1:tx2].copy()

        self._rot_templates = {}
        for ang in self.ROLL_ANGLES:
            # Hvis hodet på skjermen vipper +ang grader (med klokken), skal malen roteres -ang i OpenCV (som roterer mot klokken)
            rot = _rotate_image_center(base_tpl, -ang)
            # Beskjær 4 px ytterkant for å fjerne rotasjonshjørner
            self._rot_templates[ang] = rot[4:-4, 4:-4].copy()

        # Mål eksakt topp-posisjon for 0°-malen på selve referansebildet -> garantert (0,0) nullpunkt!
        res0 = cv2.matchTemplate(canon_gray, self._rot_templates[0.0], cv2.TM_CCOEFF_NORMED)
        _, _, _, max_loc = cv2.minMaxLoc(res0)
        th, tw = self._rot_templates[0.0].shape[:2]
        self._base_tpl_peak = (
            (max_loc[0] + tw * 0.5) / float(cw),
            (max_loc[1] + th * 0.5) / float(ch),
        )

    def calibrate_from_observation(self, obs: Optional[PoseObservation] = None) -> bool:
        """Lagrer gjeldende nøytrale rett-frem-observasjon som personlig nullpunkt og mal."""
        target = obs or self._last_obs
        if target is None or not target.head_found or target.canonical_roi is None:
            return False
        self.base_fx = target.raw_fx
        self.base_fy = target.raw_fy
        self.base_roll = target.raw_roll
        self.base_brightness = max(35.0, target.face_brightness)
        self.base_lr_asym = target.lr_light_asym
        self.base_scale = max(0.25, target.head_h)
        self.base_roi = target.canonical_roi.copy()
        self._build_personal_templates(target.canonical_roi)
        if target.skin_sample_crcb is not None:
            self.skin_cr_mean, self.skin_cb_mean = target.skin_sample_crcb
        self.calibrated = True
        self._reset_temporal_state()
        return True

    def record_captured_frame(self, bgr: np.ndarray, is_baseline_pose: bool = False) -> None:
        obs = self.estimate(bgr, smooth=False)
        if obs.canonical_roi is not None:
            self._captured_rois.append(obs.canonical_roi.copy())
            if len(self._captured_rois) > 25:
                self._captured_rois.pop(0)
        if is_baseline_pose or not self.calibrated:
            self.calibrate_from_observation(obs)

    # ---------- Hode-segmentering med romlig anker ----------

    def _segment_head_mask(self, small_bgr: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Finner hodet stabilt på støyete webkameraer med romlig kontinuitetsprior."""
        h, w = small_bgr.shape[:2]
        # Lett for-glatting fjerner webkamera-ISO-støy FØR fargekonvertering!
        denoised = cv2.GaussianBlur(small_bgr, (5, 5), 0.9)
        ycrcb = cv2.cvtColor(denoised, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        y_ch, cr, cb = cv2.split(ycrcb)

        gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
        clahe_g = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 6)).apply(gray)
        gx = cv2.Sobel(clahe_g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(clahe_g, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)

        # Romslig terskel som ligger midt i gapet mellom nøytral vegg/sofa (Cr~128, Cr-Cb~0..4)
        # og ekte menneskehud på både kalde og varme webkameraer (Cr~134..178, Cr-Cb~11..45)!
        if self.skin_cr_mean is not None and self.skin_cb_mean is not None:
            cr_m, cb_m = self.skin_cr_mean, self.skin_cb_mean
            base_cr_lo = max(131.5, min(134.0, cr_m - 11.0))
            cr_hi = min(182.0, max(175.0, cr_m + 20.0))
            cb_lo = max(75.0, min(85.0, cb_m - 18.0))
            cb_hi = min(131.0, max(126.0, cb_m + 12.0))
            base_diff = max(9.5, min(14.0, (cr_m - cb_m) * 0.48))
        else:
            base_cr_lo, cr_hi = 133.0, 180.0
            cb_lo, cb_hi = 76.0, 130.0
            base_diff = 10.5

        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

        for boost in (0.0, 4.0, 8.0, 12.0):
            skin_raw = (
                (y_ch >= 22)
                & (cr >= base_cr_lo + boost) & (cr <= cr_hi)
                & (cb >= cb_lo) & (cb <= cb_hi)
                & ((cr - cb) >= base_diff + boost)
            ).astype(np.uint8) * 255
            mask = cv2.morphologyEx(skin_raw, cv2.MORPH_OPEN, k_open)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
            if np.count_nonzero(mask) > 0.50 * h * w and boost < 12.0:
                continue
            comp = self._pick_head_component(mask, grad)
            if comp is not None:
                return comp, True

        # Fallback: LAB-forgrunn mot veggkanter (f.eks. veldig mørkt rom / svart-hvitt kamera)
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB).astype(np.float32)
        border = np.concatenate(
            [
                lab[0:10, :, :].reshape(-1, 3),
                lab[0 : int(h * 0.65), 0:10, :].reshape(-1, 3),
                lab[0 : int(h * 0.65), -10:, :].reshape(-1, 3),
            ],
            axis=0,
        )
        bg_med = np.median(border, axis=0)
        bg_mad = np.maximum(6.0, np.median(np.abs(border - bg_med), axis=0) * 1.4826)
        bg_dist = np.sqrt(np.sum(((lab - bg_med) / (bg_mad + 5.0)) ** 2, axis=2))
        fg = (bg_dist > 2.6).astype(np.uint8) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_close)
        comp = self._pick_head_component(fg, grad)
        if comp is not None:
            return comp, False

        return np.zeros((h, w), dtype=np.uint8), False

    def _pick_head_component(self, mask: np.ndarray, grad: np.ndarray) -> Optional[np.ndarray]:
        h, w = mask.shape[:2]
        frame_area = float(h * w)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        best_score = -1.0
        best_lbl = -1

        for lbl in range(1, num_labels):
            x, y, bw, bh, area = stats[lbl]
            af = area / frame_area
            if af < 0.025 or af > 0.62 or bw < 24 or bh < 28 or bw > w * 0.84:
                continue
            cx_n = centroids[lbl][0] / float(w)
            cy_n = centroids[lbl][1] / float(h)
            if cy_n > 0.85 or cy_n < 0.12:
                continue
            aspect = bh / float(max(1, bw))
            if aspect < 0.55 or aspect > 2.5:
                continue

            sub_m = (labels[y : y + bh, x : x + bw] == lbl).astype(np.uint8)
            inner = cv2.erode(sub_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            if np.count_nonzero(inner) > 40:
                edge_energy = float(np.mean(grad[y : y + bh, x : x + bw][inner > 0]))
            else:
                edge_energy = float(np.mean(grad[y : y + bh, x : x + bw][sub_m > 0]))
            texture_bonus = float(np.clip(edge_energy / 32.0, 0.30, 2.2))

            fill = area / float(max(1, bw * bh))
            center_b = 1.0 - 0.50 * abs(cx_n - 0.5) - 0.45 * abs(cy_n - 0.46)
            aspect_b = 1.0 - 0.28 * abs(aspect - 1.25)
            edge_pen = 0.65 if (x <= 1 or (x + bw) >= w - 1) else 1.0

            # Romlig kontinuitetsprior: foretrekker komponenten nærmest forrige rammes hode
            anchor_bonus = 1.0
            if self._last_anchor_center is not None:
                dist = math.hypot(cx_n - self._last_anchor_center[0], cy_n - self._last_anchor_center[1])
                anchor_bonus = 0.45 + 0.85 * math.exp(-(dist * dist) / (2.0 * 0.24 * 0.24))

            score = (
                (af ** 0.65)
                * max(0.15, center_b)
                * max(0.3, aspect_b)
                * max(0.3, fill)
                * texture_bonus
                * edge_pen
                * anchor_bonus
            )
            if score > best_score:
                best_score = score
                best_lbl = lbl

        if best_lbl < 0:
            return None

        comp = (labels == best_lbl).astype(np.uint8) * 255
        ys = np.where(np.any(comp > 0, axis=1))[0]
        if len(ys) > 0:
            yt, yb = int(ys[0]), int(ys[-1])
            row_w = np.sum(comp > 0, axis=1)
            mid_end = min(h, yt + max(16, int((yb - yt) * 0.55)))
            face_w = float(np.percentile(row_w[yt:mid_end], 85))
            max_h = int(round(max(32.0, face_w * 1.42)))
            s_lo = min(yb, yt + int(face_w * 0.90))
            s_hi = min(yb, yt + int(face_w * 1.48))
            cut_y = min(yb + 1, yt + max_h)
            if s_hi > s_lo + 4:
                neck_rel = int(np.argmin(row_w[s_lo:s_hi]))
                if row_w[s_lo + neck_rel] < face_w * 0.74:
                    cut_y = min(cut_y, s_lo + neck_rel)
            comp[cut_y:, :] = 0
        return comp

    # ---------- Rotert personlig mal-matching (etter Pose 1) ----------

    def _match_personal_templates(
        self,
        canon_gray: np.ndarray,
    ) -> Tuple[float, float, float, float]:
        """Matcher brukerens egen Pose 1-mal over roterte vinkler.

        Returnerer (best_roll_deg, peak_cx_norm, peak_cy_norm, best_corr).
        """
        ch, cw = canon_gray.shape[:2]
        angles = self.ROLL_ANGLES
        corrs: List[float] = []
        peaks: List[Tuple[float, float]] = []

        for ang in angles:
            tpl = self._rot_templates[ang]
            th, tw = tpl.shape[:2]
            res = cv2.matchTemplate(canon_gray, tpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            corrs.append(float(max_val))
            peaks.append(((max_loc[0] + tw * 0.5) / float(cw), (max_loc[1] + th * 0.5) / float(ch)))

        best_i = int(np.argmax(corrs))
        best_corr = corrs[best_i]
        best_ang = angles[best_i]

        # Parabolsk 3-punkts sub-graders interpolasjon for silkemyk roll-vinkel!
        if 0 < best_i < len(angles) - 1:
            c_l, c_m, c_r = corrs[best_i - 1], corrs[best_i], corrs[best_i + 1]
            denom = (c_l - 2.0 * c_m + c_r)
            if abs(denom) > 1e-6:
                delta = float(np.clip(0.5 * (c_l - c_r) / denom, -0.5, 0.5))
                step = angles[1] - angles[0]
                best_ang = best_ang + delta * step

        px, py = peaks[best_i]
        return float(best_ang), float(px), float(py), float(best_corr)

    # ---------- Estimering ----------

    def estimate(self, bgr: np.ndarray, smooth: bool = True) -> PoseObservation:
        obs = PoseObservation()
        if bgr is None or bgr.size == 0:
            return obs

        h_orig, w_orig = bgr.shape[:2]
        work_w, work_h = 320, 240
        small_bgr = cv2.resize(bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
        small_gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
        # Gauss-glattet gråtone fjerner webkamera-kornighet fra bevegelsesmålingen!
        blur_gray = cv2.GaussianBlur(small_gray, (7, 7), 1.4)

        if self._prev_blur_gray is not None and self._prev_blur_gray.shape == blur_gray.shape:
            obs.motion_score = float(np.mean(cv2.absdiff(blur_gray, self._prev_blur_gray)))
        self._prev_blur_gray = blur_gray
        obs.sharpness = float(cv2.Laplacian(small_gray, cv2.CV_64F).var())

        head_mask, used_skin = self._segment_head_mask(small_bgr)
        ys, xs = np.where(head_mask > 0)
        if len(xs) < 120:
            self._miss_streak += 1
            if self._miss_streak > 10:
                self._last_anchor_center = None
            self._last_obs = obs
            return obs

        self._miss_streak = 0
        obs.head_found = True
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        bw = max(12, x2 - x1)
        bh = max(12, y2 - y1)

        m = cv2.moments(head_mask, binaryImage=True)
        if m["m00"] > 1e-5:
            cx_px = m["m10"] / m["m00"]
            cy_px = m["m01"] / m["m00"]
            mu20, mu02, mu11 = m["mu20"], m["mu02"], m["mu11"]
            if abs(mu20 - mu02) > 1e-3 or abs(mu11) > 1e-3:
                theta_deg = 0.5 * math.degrees(math.atan2(2.0 * mu11, mu20 - mu02))
                mask_roll = (theta_deg - 90.0) if theta_deg > 0 else (theta_deg + 90.0)
                mask_roll = float(np.clip(mask_roll, -35.0, 35.0))
            else:
                mask_roll = 0.0
        else:
            cx_px = 0.5 * (x1 + x2)
            cy_px = 0.5 * (y1 + y2)
            mask_roll = 0.0

        cx_n = cx_px / float(work_w)
        cy_n = cy_px / float(work_h)
        head_w_n = bw / float(work_w)
        head_h_n = bh / float(work_h)
        self._last_anchor_center = (cx_n, cy_n)

        sx = w_orig / float(work_w)
        sy = h_orig / float(work_h)
        obs.box = (
            int(round(x1 * sx)),
            int(round(y1 * sy)),
            int(round(x2 * sx)),
            int(round(y2 * sy)),
        )

        if used_skin:
            ycrcb = cv2.cvtColor(small_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2YCrCb)
            sub_mask = head_mask[y1:y2, x1:x2] > 0
            if np.count_nonzero(sub_mask) > 50:
                obs.skin_sample_crcb = (
                    float(np.median(ycrcb[:, :, 1][sub_mask])),
                    float(np.median(ycrcb[:, :, 2][sub_mask])),
                )

        roi_raw = small_gray[y1:y2, x1:x2]
        roi_mask = head_mask[y1:y2, x1:x2]
        valid_px = roi_raw[roi_mask > 0]
        obs.face_brightness = float(np.mean(valid_px)) if valid_px.size else float(np.mean(roi_raw))

        mid_x = bw // 2
        left_px = roi_raw[:, :mid_x][roi_mask[:, :mid_x] > 0]
        right_px = roi_raw[:, mid_x:][roi_mask[:, mid_x:] > 0]
        if left_px.size > 20 and right_px.size > 20:
            l_mean = float(np.mean(left_px))
            r_mean = float(np.mean(right_px))
            obs.lr_light_asym = (r_mean - l_mean) / max(20.0, 0.5 * (l_mean + r_mean))

        clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(6, 6))
        canon_w, canon_h = 96, 120
        raw_canon = cv2.resize(roi_raw, (canon_w, canon_h), interpolation=cv2.INTER_AREA)
        canon_gray = clahe.apply(raw_canon)
        canon_mask = cv2.resize(roi_mask, (canon_w, canon_h), interpolation=cv2.INTER_NEAREST)
        obs.canonical_roi = canon_gray

        # Fallback-estimater (mørkhets-/gradient-tyngdepunkt) for før-kalibrering og ekstrem profil
        erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        inner_mask = (cv2.erode(canon_mask, erode_k) > 0).astype(np.float32)
        if np.sum(inner_mask) < 200:
            inner_mask = (canon_mask > 0).astype(np.float32)

        gx = cv2.Sobel(canon_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(canon_gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.hypot(gx, gy)
        dark_map = np.clip(220.0 - canon_gray.astype(np.float32), 0.0, 220.0) / 220.0

        raw_skin_vals = raw_canon[canon_mask > 0]
        raw_med = float(np.median(raw_skin_vals)) if raw_skin_vals.size > 20 else 128.0
        dark_rel = np.clip((raw_med - raw_canon.astype(np.float32)) / max(25.0, raw_med * 0.5), 0.0, 1.5)
        w_dark = (np.maximum(0.0, dark_rel - 0.25) ** 2) * inner_mask

        y_a, y_b = int(canon_h * 0.14), int(canon_h * 0.86)
        xs_grid = np.linspace(0.0, 1.0, canon_w, dtype=np.float32)[None, :]
        sub_dark = w_dark[y_a:y_b, :]
        sum_dark = float(np.sum(sub_dark))
        fx_dark = float(np.sum(sub_dark * xs_grid) / sum_dark) if sum_dark > 1e-4 else 0.50
        feat_w = (grad_mag[y_a:y_b, :] * (0.35 + 0.65 * dark_map[y_a:y_b, :])) * inner_mask[y_a:y_b, :]
        thr_f = float(np.percentile(feat_w[feat_w > 0], 68)) if np.any(feat_w > 0) else 0.0
        strong_f = np.maximum(0.0, feat_w - thr_f)
        sum_f = float(np.sum(strong_f))
        fx_grad = float(np.sum(strong_f * xs_grid) / sum_f) if sum_f > 1e-4 else 0.50
        raw_fx = 0.78 * fx_dark + 0.22 * fx_grad

        py_a, py_b = int(canon_h * 0.10), int(canon_h * 0.65)
        eye_cols = np.zeros((py_b - py_a, canon_w), dtype=np.float32)
        eye_cols[:, int(canon_w * 0.20) : int(canon_w * 0.44)] = 1.0
        eye_cols[:, int(canon_w * 0.56) : int(canon_w * 0.80)] = 1.0
        ys_grid = np.linspace(py_a / canon_h, py_b / canon_h, py_b - py_a, dtype=np.float32)[:, None]
        sub_p_dark = w_dark[py_a:py_b, :] * eye_cols
        sum_p_dark = float(np.sum(sub_p_dark))
        raw_fy = float(np.sum(sub_p_dark * ys_grid) / sum_p_dark) if sum_p_dark > 1e-4 else 0.42

        ey_a, ey_b = int(canon_h * 0.16), int(canon_h * 0.56)
        lx_a, lx_b = int(canon_w * 0.22), int(canon_w * 0.46)
        rx_a, rx_b = int(canon_w * 0.54), int(canon_w * 0.78)
        lp, rp = w_dark[ey_a:ey_b, lx_a:lx_b], w_dark[ey_a:ey_b, rx_a:rx_b]
        eye_roll = None
        if float(np.sum(lp)) > 1e-3 and float(np.sum(rp)) > 1e-3:
            ly_g, lx_g = np.mgrid[ey_a:ey_b, lx_a:lx_b].astype(np.float32)
            ry_g, rx_g = np.mgrid[ey_a:ey_b, rx_a:rx_b].astype(np.float32)
            dx_real = (float(np.sum(rp * rx_g) / np.sum(rp)) - float(np.sum(lp * lx_g) / np.sum(lp))) * (bw / float(canon_w))
            dy_real = (float(np.sum(rp * ry_g) / np.sum(rp)) - float(np.sum(lp * ly_g) / np.sum(lp))) * (bh / float(canon_h))
            if dx_real > 8.0:
                eye_roll = float(np.clip(math.degrees(math.atan2(dy_real, dx_real)), -38.0, 38.0))
        raw_roll = (0.85 * eye_roll + 0.15 * mask_roll) if eye_roll is not None else mask_roll

        obs.raw_fx = raw_fx
        obs.raw_fy = raw_fy
        obs.raw_roll = raw_roll

        fb_yaw = float(np.clip((raw_fx - self.base_fx) * 180.0, -55.0, 55.0))
        fb_pitch = float(np.clip((self.base_fy - raw_fy) * 210.0, -45.0, 45.0))
        fb_roll = float(np.clip(raw_roll - self.base_roll, -40.0, 40.0))

        # Hoved-estimat etter kalibrering: Rotert NCC mot brukerens EGEN Pose 1-mal!
        if self.calibrated and self._rot_templates:
            tpl_roll, peak_x, peak_y, best_corr = self._match_personal_templates(canon_gray)
            obs.tpl_corr = best_corr
            tpl_yaw = float(np.clip((peak_x - self._base_tpl_peak[0]) * 240.0, -55.0, 55.0))
            tpl_pitch = float(np.clip((self._base_tpl_peak[1] - peak_y) * 230.0, -45.0, 45.0))

            # Høy korrelasjon -> stol nesten fullstendig på personlig mal (null skygge/bart-feil!)
            w_tpl = float(np.clip((best_corr - 0.30) / 0.35, 0.0, 1.0))
            yaw_deg = w_tpl * tpl_yaw + (1.0 - w_tpl) * fb_yaw
            pitch_deg = w_tpl * tpl_pitch + (1.0 - w_tpl) * fb_pitch
            roll_deg = w_tpl * tpl_roll + (1.0 - w_tpl) * fb_roll
        else:
            yaw_deg, pitch_deg, roll_deg = fb_yaw, fb_pitch, fb_roll

        # Uttrykks- og øye-endring (justert for liten roll så hodevipp ikke mistolkes som smil)
        if self.base_roi is not None:
            aligned_roi = _rotate_image_center(canon_gray, roll_deg) if abs(roll_deg) > 2.0 else canon_gray
            diff_img = cv2.absdiff(aligned_roi, self.base_roi).astype(np.float32) / 255.0
            obs.lower_face_diff = float(np.mean(diff_img[int(canon_h * 0.58) : int(canon_h * 0.88), int(canon_w * 0.20) : int(canon_w * 0.80)]))
            obs.eye_band_diff = float(np.mean(diff_img[int(canon_h * 0.22) : int(canon_h * 0.48), int(canon_w * 0.15) : int(canon_w * 0.85)]))

        if self._captured_rois:
            diffs = [
                float(np.mean(cv2.absdiff(canon_gray, prev_roi).astype(np.float32) / 255.0))
                for prev_roi in self._captured_rois[-6:]
            ]
            obs.novelty_diff = min(diffs)
        else:
            obs.novelty_diff = 1.0

        # Rullende median (7 rammer) + rolig EMA (alpha=0.22) fjerner all mikro-skjelving!
        if smooth:
            raw_vals = {
                "cx": cx_n, "cy": cy_n, "head_w": head_w_n, "head_h": head_h_n,
                "yaw": yaw_deg, "pitch": pitch_deg, "roll": roll_deg,
            }
            med_vals: Dict[str, float] = {}
            for k, v in raw_vals.items():
                self._med_buf[k].append(v)
                med_vals[k] = float(np.median(self._med_buf[k]))

            alpha = 0.22
            if self._smooth is None:
                self._smooth = dict(med_vals)
            else:
                for k, v in med_vals.items():
                    self._smooth[k] = alpha * v + (1.0 - alpha) * self._smooth[k]

            obs.cx = self._smooth["cx"]
            obs.cy = self._smooth["cy"]
            obs.head_w = self._smooth["head_w"]
            obs.head_h = self._smooth["head_h"]
            obs.yaw_deg = self._smooth["yaw"]
            obs.pitch_deg = self._smooth["pitch"]
            obs.roll_deg = self._smooth["roll"]
        else:
            obs.cx = cx_n
            obs.cy = cy_n
            obs.head_w = head_w_n
            obs.head_h = head_h_n
            obs.yaw_deg = yaw_deg
            obs.pitch_deg = pitch_deg
            obs.roll_deg = roll_deg

        self._last_obs = obs
        return obs

    # ---------- Stabil verifisering med hysterese og beskjed-debounce ----------

    def _in_range_hyst(self, key: str, val: float, lo: float, hi: float, margin: float) -> bool:
        was_ok = self._prev_check_ok.get(key, False)
        pad = margin if was_ok else 0.0
        ok = (lo - pad) <= val <= (hi + pad)
        self._prev_check_ok[key] = ok
        return ok

    def verify(self, bgr: np.ndarray, pose: PoseSpec, smooth: bool = True) -> PoseVerificationResult:
        if pose.index != self._active_pose_index:
            self._active_pose_index = pose.index
            self.reset_pose_ui_state()

        obs = self.estimate(bgr, smooth=smooth)
        checks: List[CheckItem] = []

        if not obs.head_found:
            checks.append(CheckItem("head", "Hode funnet", False, "Ingen hode registrert i bildet"))
            return PoseVerificationResult(
                pose=pose,
                obs=obs,
                checks=checks,
                all_passed=False,
                passed_count=0,
                total_count=1,
                primary_instruction="Plasser hodet tydelig innenfor ovalen",
                calibrated=self.calibrated,
            )

        # 1. Plassering i rammen (med 3% hysterese)
        pos_margin = 0.03 if self._prev_check_ok.get("pos", False) else 0.0
        dx = obs.cx - pose.target_cx
        dy = obs.cy - pose.target_cy
        pos_ok = (abs(dx) <= pose.pos_tol + pos_margin) and (abs(dy) <= pose.pos_tol * 1.15 + pos_margin)
        self._prev_check_ok["pos"] = pos_ok
        if pos_ok:
            pos_detail = "Sentrum innenfor målrammen"
        else:
            hints = []
            if dx < -pose.pos_tol:
                hints.append("flytt mot høyre")
            elif dx > pose.pos_tol:
                hints.append("flytt mot venstre")
            if dy < -pose.pos_tol * 1.15:
                hints.append("flytt litt ned")
            elif dy > pose.pos_tol * 1.15:
                hints.append("flytt litt opp")
            pos_detail = ", ".join(hints).capitalize() if hints else "Sentrer hodet i ovalen"
        checks.append(CheckItem("pos", "Plassering i ovalen", pos_ok, pos_detail))

        # 2. Avstand / skala (med 3.5% hysterese)
        s_lo = pose.target_scale - pose.scale_tol
        s_hi = pose.target_scale + pose.scale_tol
        scale_ok = self._in_range_hyst("scale", obs.head_h, s_lo, s_hi, margin=0.035)
        if scale_ok:
            scale_detail = f"God avstand ({int(obs.head_h * 100)}%)"
        elif obs.head_h < s_lo:
            scale_detail = f"Len deg nærmere ({int(obs.head_h * 100)}% < {int(s_lo * 100)}%)"
        else:
            scale_detail = f"Len deg lenger unna ({int(obs.head_h * 100)}% > {int(s_hi * 100)}%)"
        checks.append(CheckItem("scale", "Avstand / størrelse", scale_ok, scale_detail))

        # 3, 4 & 5. Vinkler (Yaw, Pitch, Roll)
        # På u-kalibrert Pose 1 skal brukeren ALDRI få støyete vinkeladvarsler – Pose 1 setter nullpunktet!
        if not self.calibrated and pose.index == 1:
            checks.append(CheckItem("cal", "Nøytral kalibrering", True, "Se rett frem i kamera – lagrer din referanse"))
        else:
            y_lo, y_hi = pose.yaw_range
            yaw_ok = self._in_range_hyst("yaw", obs.yaw_deg, y_lo, y_hi, margin=3.5)
            if yaw_ok:
                yaw_detail = f"OK ({obs.yaw_deg:+.0f}°)"
            elif obs.yaw_deg > y_hi:
                yaw_detail = f"Snu hodet mot venstre ({obs.yaw_deg:+.0f}°)"
            else:
                yaw_detail = f"Snu hodet mot høyre ({obs.yaw_deg:+.0f}°)"
            checks.append(CheckItem("yaw", "Hodesving (venstre/høyre)", yaw_ok, yaw_detail))

            p_lo, p_hi = pose.pitch_range
            pitch_ok = self._in_range_hyst("pitch", obs.pitch_deg, p_lo, p_hi, margin=3.5)
            if pitch_ok:
                pitch_detail = f"OK ({obs.pitch_deg:+.0f}°)"
            elif obs.pitch_deg < p_lo:
                pitch_detail = f"Vipp haken oppover ({obs.pitch_deg:+.0f}°)"
            else:
                pitch_detail = f"Vipp haken nedover ({obs.pitch_deg:+.0f}°)"
            checks.append(CheckItem("pitch", "Hode opp / ned (pitch)", pitch_ok, pitch_detail))

            r_lo, r_hi = pose.roll_range
            roll_ok = self._in_range_hyst("roll", obs.roll_deg, r_lo, r_hi, margin=3.5)
            if roll_ok:
                roll_detail = f"OK ({obs.roll_deg:+.0f}°)"
            elif obs.roll_deg > r_hi:
                roll_detail = f"Vipp hodet mot venstre skulder ({obs.roll_deg:+.0f}°)"
            else:
                roll_detail = f"Vipp hodet mot høyre skulder ({obs.roll_deg:+.0f}°)"
            checks.append(CheckItem("roll", "Hode på skakke (roll)", roll_ok, roll_detail))

        # 6. Spesifikke lyskrav
        if pose.lighting_mode == "side_light":
            delta_asym = abs(obs.lr_light_asym - self.base_lr_asym)
            abs_asym = abs(obs.lr_light_asym)
            thr = 0.075 if self._prev_check_ok.get("light", False) else 0.10
            side_ok = (delta_asym >= thr) if self.calibrated else (abs_asym >= 0.14)
            self._prev_check_ok["light"] = side_ok
            if side_ok:
                side_detail = f"Sidelys verifisert (kontrast {int(abs_asym * 100)}%)"
            else:
                side_detail = f"Skap sidelys (snu mot vindu/lampe, Δ{int(delta_asym * 100)}%)"
            checks.append(CheckItem("light", "Sidelys-kontrast", side_ok, side_detail))
        elif pose.lighting_mode == "dim":
            dim_target = min(108.0, self.base_brightness - 16.0) if self.calibrated else 105.0
            pad = 6.0 if self._prev_check_ok.get("light", False) else 0.0
            dim_ok = obs.face_brightness <= (dim_target + pad)
            self._prev_check_ok["light"] = dim_ok
            dim_detail = (
                f"Dempet lys verifisert ({obs.face_brightness:.0f}/255)"
                if dim_ok
                else f"Demp lyset / flytt i skyggen ({obs.face_brightness:.0f} > {dim_target:.0f})"
            )
            checks.append(CheckItem("light", "Dempet lys / skygge", dim_ok, dim_detail))

        # 7. Uttrykks- / øye-verifisering
        if pose.expression_mode == "smile" and self.calibrated:
            thr = 0.048 if self._prev_check_ok.get("expr", False) else 0.062
            sm_ok = obs.lower_face_diff >= thr
            self._prev_check_ok["expr"] = sm_ok
            sm_detail = "Smil registrert" if sm_ok else "Smil litt tydeligere"
            checks.append(CheckItem("expr", "Uttrykk (smil)", sm_ok, sm_detail))
        elif pose.expression_mode == "squint" and self.calibrated:
            thr = 0.048 if self._prev_check_ok.get("expr", False) else 0.062
            sq_ok = obs.eye_band_diff >= thr
            self._prev_check_ok["expr"] = sq_ok
            sq_detail = "Mysing / halvlukkede øyne registrert" if sq_ok else "Mys / lukk øynene halvt litt tydeligere"
            checks.append(CheckItem("expr", "Øyne halvlukket / mysing", sq_ok, sq_detail))

        # 8. Skarphet & rolig hode (med hysterese + støyfiltrert bevegelse)
        min_sharp = 16.0 if pose.lighting_mode == "dim" else 22.0
        mot_lim = 12.5 if self._prev_check_ok.get("still", False) else 9.5
        still_ok = (obs.motion_score <= mot_lim) and (obs.sharpness >= min_sharp)
        self._prev_check_ok["still"] = still_ok
        if obs.motion_score > mot_lim:
            still_detail = "Hold hodet rolig et øyeblikk"
        elif obs.sharpness < min_sharp:
            still_detail = f"Litt uskarpt ({obs.sharpness:.0f})"
        else:
            still_detail = "Skarpt og rolig"
        checks.append(CheckItem("still", "Rolig & skarpt bilde", still_ok, still_detail))

        # 9. Anti-duplikat
        if pose.require_novelty and self._captured_rois:
            thr = 0.036 if self._prev_check_ok.get("novelty", False) else 0.045
            nov_ok = obs.novelty_diff >= thr
            self._prev_check_ok["novelty"] = nov_ok
            nov_detail = (
                "Tydelig nytt opptak"
                if nov_ok
                else "For likt forrige bilde – endre vinkel/uttrykk litt"
            )
            checks.append(CheckItem("novelty", "Unikt opptak (ikke duplikat)", nov_ok, nov_detail))

        passed = sum(1 for c in checks if c.passed)
        all_ok = passed == len(checks)

        # Rolig beskjed-velger med debounce (hindrer at teksten nederst hopper frem og tilbake!)
        now = time.perf_counter()
        if all_ok:
            primary = "VERIFISERT! Hold hodet rolig – klar til opptak"
            self._locked_msg_key = None
            self._locked_msg_text = primary
            self._locked_msg_since = now
        else:
            fail_map = {c.key: c for c in checks if not c.passed}
            # Hvis den låste feilmeldingen fortsatt feiler OG ikke har vært vist i 0.85 s -> behold den rolig!
            if (
                smooth
                and self._locked_msg_key in fail_map
                and (now - self._locked_msg_since) < self.MSG_HOLD_SECONDS
            ):
                primary = self._locked_msg_text
            else:
                first_fail = next(c for c in checks if not c.passed)
                primary = first_fail.detail
                self._locked_msg_key = first_fail.key
                self._locked_msg_text = primary
                self._locked_msg_since = now

        return PoseVerificationResult(
            pose=pose,
            obs=obs,
            checks=checks,
            all_passed=all_ok,
            passed_count=passed,
            total_count=len(checks),
            primary_instruction=primary,
            calibrated=self.calibrated,
        )


# =============================================================================
# VISUELL HODE-VEILEDNING (HUD OVERLAY MED NORSK ÆØÅ-STØTTE)
# =============================================================================

_FONT_CACHE: Dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _get_ui_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                f = ImageFont.truetype(path, size)
                _FONT_CACHE[size] = f
                return f
            except OSError:
                continue
    f = ImageFont.load_default()
    _FONT_CACHE[size] = f
    return f


def _hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _rotate_point(px: float, py: float, cx: float, cy: float, angle_deg: float) -> Tuple[int, int]:
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    dx, dy = px - cx, py - cy
    return (int(round(cx + dx * ca - dy * sa)), int(round(cy + dx * sa + dy * ca)))


def draw_pose_guidance_overlay(
    bgr: np.ndarray,
    result: PoseVerificationResult,
    theme_name: str = DEFAULT_THEME,
) -> np.ndarray:
    """Tegner rolig, intuitiv høykontrast hode-veiledning på kamerabildet."""
    out = bgr.copy()
    h, w = out.shape[:2]
    pose = result.pose
    obs = result.obs
    theme = THEMES.get(theme_name, THEMES[DEFAULT_THEME])

    col_ok = _hex_to_bgr(theme["success"])
    col_warn = _hex_to_bgr(theme["warning"])
    col_bad = _hex_to_bgr(theme["danger"])
    col_accent = _hex_to_bgr(theme["accent"])

    if result.all_passed:
        guide_col = col_ok
        badge_hex = theme["success"]
    elif result.passed_count >= max(1, result.total_count - 1):
        guide_col = col_warn
        badge_hex = theme["warning"]
    else:
        guide_col = col_accent if obs.head_found else col_bad
        badge_hex = theme["danger"] if not obs.head_found else theme["accent"]

    tcx = int(round(pose.target_cx * w))
    tcy = int(round(pose.target_cy * h))
    try_r = int(round(0.5 * pose.target_scale * h))
    trx_r = int(round(try_r * 0.76))
    t_roll = pose.target_roll_visual

    mask_oval = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask_oval, (tcx, tcy), (trx_r + 10, try_r + 10), t_roll, 0, 360, 255, -1)
    out[mask_oval == 0] = (out[mask_oval == 0].astype(np.float32) * 0.80).astype(np.uint8)

    cv2.ellipse(out, (tcx, tcy), (trx_r, try_r), t_roll, 0, 360, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.ellipse(out, (tcx, tcy), (trx_r, try_r), t_roll, 0, 360, guide_col, 3, cv2.LINE_AA)

    if result.hold_progress > 0.01:
        end_ang = int(round(360.0 * min(1.0, result.hold_progress)))
        cv2.ellipse(out, (tcx, tcy), (trx_r + 8, try_r + 8), t_roll - 90, 0, end_ang, (0, 0, 0), 8, cv2.LINE_AA)
        cv2.ellipse(out, (tcx, tcy), (trx_r + 8, try_r + 8), t_roll - 90, 0, end_ang, col_ok, 5, cv2.LINE_AA)

    eye_shift_y = -int(round((pose.target_pitch_visual / 35.0) * try_r * 0.42))
    eye_y_unrot = tcy - int(round(try_r * 0.14)) + eye_shift_y
    p_el = _rotate_point(tcx - trx_r * 0.78, eye_y_unrot, tcx, tcy, t_roll)
    p_er = _rotate_point(tcx + trx_r * 0.78, eye_y_unrot, tcx, tcy, t_roll)
    cv2.line(out, p_el, p_er, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.line(out, p_el, p_er, guide_col, 1, cv2.LINE_AA)

    nose_shift_x = int(round((pose.target_yaw_visual / 45.0) * trx_r * 0.62))
    nose_x_unrot = tcx + nose_shift_x
    p_nt = _rotate_point(nose_x_unrot, tcy - try_r * 0.55, tcx, tcy, t_roll)
    p_nb = _rotate_point(nose_x_unrot, tcy + try_r * 0.55, tcx, tcy, t_roll)
    cv2.line(out, p_nt, p_nb, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.line(out, p_nt, p_nb, guide_col, 1, cv2.LINE_AA)

    ear_col = col_ok if result.all_passed else col_warn
    if pose.ear_side_visual in ("both", "left"):
        cv2.ellipse(out, (tcx - trx_r - 2, tcy + 4), (10, int(try_r * 0.30)), t_roll, 90, 270, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.ellipse(out, (tcx - trx_r - 2, tcy + 4), (10, int(try_r * 0.30)), t_roll, 90, 270, ear_col, 2, cv2.LINE_AA)
    if pose.ear_side_visual in ("both", "right"):
        cv2.ellipse(out, (tcx + trx_r + 2, tcy + 4), (10, int(try_r * 0.30)), t_roll, -90, 90, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.ellipse(out, (tcx + trx_r + 2, tcy + 4), (10, int(try_r * 0.30)), t_roll, -90, 90, ear_col, 2, cv2.LINE_AA)

    arrow_col = col_ok if result.all_passed else col_warn
    if pose.target_yaw_visual <= -10.0:
        cv2.arrowedLine(out, (tcx - trx_r - 8, tcy), (max(18, tcx - trx_r - 58), tcy), (0, 0, 0), 7, tipLength=0.38)
        cv2.arrowedLine(out, (tcx - trx_r - 8, tcy), (max(18, tcx - trx_r - 58), tcy), arrow_col, 3, tipLength=0.38)
    elif pose.target_yaw_visual >= 10.0:
        cv2.arrowedLine(out, (tcx + trx_r + 8, tcy), (min(w - 18, tcx + trx_r + 58), tcy), (0, 0, 0), 7, tipLength=0.38)
        cv2.arrowedLine(out, (tcx + trx_r + 8, tcy), (min(w - 18, tcx + trx_r + 58), tcy), arrow_col, 3, tipLength=0.38)

    if pose.target_pitch_visual >= 10.0:
        cv2.arrowedLine(out, (tcx, max(44, tcy - try_r - 6)), (tcx, max(16, tcy - try_r - 48)), (0, 0, 0), 7, tipLength=0.38)
        cv2.arrowedLine(out, (tcx, max(44, tcy - try_r - 6)), (tcx, max(16, tcy - try_r - 48)), arrow_col, 3, tipLength=0.38)
    elif pose.target_pitch_visual <= -10.0:
        cv2.arrowedLine(out, (tcx, min(h - 56, tcy + try_r + 6)), (tcx, min(h - 24, tcy + try_r + 48)), (0, 0, 0), 7, tipLength=0.38)
        cv2.arrowedLine(out, (tcx, min(h - 56, tcy + try_r + 6)), (tcx, min(h - 24, tcy + try_r + 48)), arrow_col, 3, tipLength=0.38)

    if obs.head_found:
        ocx = int(round(obs.cx * w))
        ocy = int(round(obs.cy * h))
        orx = max(12, int(round(0.5 * obs.head_w * w)))
        ory = max(16, int(round(0.5 * obs.head_h * h)))
        vis_roll = obs.roll_deg if result.calibrated else 0.0
        cv2.ellipse(out, (ocx, ocy), (orx, ory), vis_roll, 0, 360, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(out, (ocx, ocy), 6, (0, 0, 0), -1)
        cv2.circle(out, (ocx, ocy), 4, col_ok if result.all_passed else (255, 255, 255), -1)

        if math.hypot(tcx - ocx, tcy - ocy) > max(w, h) * 0.095:
            cv2.arrowedLine(out, (ocx, ocy), (tcx, tcy), (0, 0, 0), 5, tipLength=0.25)
            cv2.arrowedLine(out, (ocx, ocy), (tcx, tcy), col_bad, 2, tipLength=0.25)

    # Vis Yaw-kompass og Pitch-måler KUN når kalibrert (unngår villedende målere på Pose 1!)
    if result.calibrated:
        bar_w = int(w * 0.44)
        bx1 = (w - bar_w) // 2
        bx2 = bx1 + bar_w
        by = 16
        cv2.rectangle(out, (bx1 - 2, by - 6), (bx2 + 2, by + 6), (10, 14, 20), -1)
        cv2.rectangle(out, (bx1 - 2, by - 6), (bx2 + 2, by + 6), (140, 155, 175), 1)
        y_lo, y_hi = pose.yaw_range
        gx1 = int(round(bx1 + np.clip((y_lo + 45.0) / 90.0, 0.0, 1.0) * bar_w))
        gx2 = int(round(bx1 + np.clip((y_hi + 45.0) / 90.0, 0.0, 1.0) * bar_w))
        cv2.rectangle(out, (gx1, by - 4), (gx2, by + 4), col_ok, -1)
        if obs.head_found:
            mx = int(round(bx1 + np.clip((obs.yaw_deg + 45.0) / 90.0, 0.0, 1.0) * bar_w))
            cv2.circle(out, (mx, by), 7, (0, 0, 0), -1)
            cv2.circle(out, (mx, by), 5, (255, 255, 255), -1)

        pbar_h = int(h * 0.42)
        px = w - 20
        py1 = (h - pbar_h) // 2
        py2 = py1 + pbar_h
        cv2.rectangle(out, (px - 6, py1 - 2), (px + 6, py2 + 2), (10, 14, 20), -1)
        cv2.rectangle(out, (px - 6, py1 - 2), (px + 6, py2 + 2), (140, 155, 175), 1)
        p_lo, p_hi = pose.pitch_range
        pgy_top = int(round(py1 + np.clip((35.0 - p_hi) / 70.0, 0.0, 1.0) * pbar_h))
        pgy_bot = int(round(py1 + np.clip((35.0 - p_lo) / 70.0, 0.0, 1.0) * pbar_h))
        cv2.rectangle(out, (px - 4, pgy_top), (px + 4, pgy_bot), col_ok, -1)
        if obs.head_found:
            my = int(round(py1 + np.clip((35.0 - obs.pitch_deg) / 70.0, 0.0, 1.0) * pbar_h))
            cv2.circle(out, (px, my), 7, (0, 0, 0), -1)
            cv2.circle(out, (px, my), 5, (255, 255, 255), -1)

    pil_img = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font_sm = _get_ui_font(13)
    font_md = _get_ui_font(15)

    status_chip = f"Pose {pose.index}/{len(POSE_SPECS)}  •  Krav: {result.passed_count}/{result.total_count}"
    if not result.calibrated and pose.index == 1:
        status_chip += "  •  Kalibrerer nullpunkt"
    elif not result.calibrated:
        status_chip += "  •  Ta Pose 1 (eller C) først"
    elif result.hold_progress > 0.05:
        status_chip += f"  •  Auto-opptak {int(result.hold_progress * 100)}%"
    sb_box = draw.textbbox((14, 28), status_chip, font=font_sm)
    draw.rectangle((sb_box[0] - 6, sb_box[1] - 3, sb_box[2] + 6, sb_box[3] + 3), fill=(10, 14, 20), outline=_hex_to_rgb(badge_hex), width=2)
    draw.text((14, 28), status_chip, fill=(255, 255, 255), font=font_sm)

    msg = result.primary_instruction
    tb = draw.textbbox((0, 0), msg, font=font_md)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    tx = max(12, (w - tw) // 2)
    ty = h - th - 14
    draw.rectangle((tx - 12, ty - 6, tx + tw + 12, ty + th + 6), fill=(10, 14, 20), outline=_hex_to_rgb(badge_hex), width=2)
    draw.text((tx, ty), msg, fill=_hex_to_rgb(badge_hex) if result.all_passed else (255, 255, 255), font=font_md)

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
