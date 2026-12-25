"""Pose-stratifisering etter grad av hoderotasjon (yaw & pitch) med nærmeste-stratum fallback.

Deler treningsbilder og sanntidsprediksjoner inn i 9 rotasjonsstrata:
- `frontal`:       Rett frem (0–15°)
- `yaw_left_20`:   Svak vridning venstre (15–35°) – 2 øyne, lett sideforskyvning
- `yaw_left_45`:   Halvprofil venstre (35–60°) – 1–2 øyne, tydelig profilnese & høyre øre
- `yaw_left_75`:   Full profil venstre (60–90°) – 1 synlig øye, profilnese & eksponert høyre øre
- `yaw_right_20`:  Svak vridning høyre (15–35°)
- `yaw_right_45`:  Halvprofil høyre (35–60°)
- `yaw_right_75`:  Full profil høyre (60–90°)
- `look_up`:       Ser opp (+pitch)
- `look_down`:     Ser ned (−pitch)

Symmetri + Nærmeste-fallback:
1. Speilvendte venstre-/høyre-bilder på samme rotasjonsgrad utveksles eksakt
   (`yaw_left_20 <-> yaw_right_20`, `yaw_left_45 <-> yaw_right_45`, `yaw_left_75 <-> yaw_right_75`).
2. Hvis et rotasjonsstratum helt mangler treningsbilder (selv etter speiling),
   arver/bruker modellen automatisk det nærmeste trente rotasjonsstratumet målt i grader!
"""

from __future__ import annotations

import math
import re
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

POSE_STRATA: List[str] = [
    "frontal",
    "yaw_left_20",
    "yaw_left_45",
    "yaw_left_75",
    "yaw_right_20",
    "yaw_right_45",
    "yaw_right_75",
    "look_up",
    "look_down",
]

# Symmetriske venstre/høyre rotasjons-par (samme absolutt rotasjonsgrad)
YAW_MIRROR_PAIRS: List[Tuple[str, str]] = [
    ("yaw_left_20", "yaw_right_20"),
    ("yaw_left_45", "yaw_right_45"),
    ("yaw_left_75", "yaw_right_75"),
]

# Bakoverkompatibel mapping fra eldre 5-strata-navn
LEGACY_STRATUM_MAP: Dict[str, str] = {
    "side_left": "yaw_left_45",
    "side_right": "yaw_right_45",
}

POSE_STRATUM_META: Dict[str, dict] = {
    "frontal": {
        "label": "Rett frem (0–15°)",
        "short": "0° Frem",
        "mirror": "frontal",
        "yaw_deg": 0.0,
        "pitch_deg": 0.0,
        "eye_v_center": 0.43,
        "eye_u_center": 0.50,
        "profile_tier": "frontal",
    },
    "yaw_left_20": {
        "label": "Venstre lett (15–35°)",
        "short": "V20°",
        "mirror": "yaw_right_20",
        "yaw_deg": -24.0,
        "pitch_deg": 0.0,
        "eye_v_center": 0.43,
        "eye_u_center": 0.41,
        "profile_tier": "mild_left",
    },
    "yaw_left_45": {
        "label": "Venstre halvprofil (35–60°)",
        "short": "V45°",
        "mirror": "yaw_right_45",
        "yaw_deg": -46.0,
        "pitch_deg": 0.0,
        "eye_v_center": 0.44,
        "eye_u_center": 0.25,
        "profile_tier": "profile_left",
    },
    "yaw_left_75": {
        "label": "Venstre profil (60–90°)",
        "short": "V75°",
        "mirror": "yaw_right_75",
        "yaw_deg": -72.0,
        "pitch_deg": 0.0,
        "eye_v_center": 0.41,
        "eye_u_center": 0.28,
        "profile_tier": "deep_left",
    },
    "yaw_right_20": {
        "label": "Høyre lett (15–35°)",
        "short": "H20°",
        "mirror": "yaw_left_20",
        "yaw_deg": 24.0,
        "pitch_deg": 0.0,
        "eye_v_center": 0.43,
        "eye_u_center": 0.59,
        "profile_tier": "mild_right",
    },
    "yaw_right_45": {
        "label": "Høyre halvprofil (35–60°)",
        "short": "H45°",
        "mirror": "yaw_left_45",
        "yaw_deg": 46.0,
        "pitch_deg": 0.0,
        "eye_v_center": 0.44,
        "eye_u_center": 0.75,
        "profile_tier": "profile_right",
    },
    "yaw_right_75": {
        "label": "Høyre profil (60–90°)",
        "short": "H75°",
        "mirror": "yaw_left_75",
        "yaw_deg": 72.0,
        "pitch_deg": 0.0,
        "eye_v_center": 0.41,
        "eye_u_center": 0.72,
        "profile_tier": "deep_right",
    },
    "look_up": {
        "label": "Ser opp (+pitch)",
        "short": "Opp",
        "mirror": "look_up",
        "yaw_deg": 0.0,
        "pitch_deg": 20.0,
        "eye_v_center": 0.36,
        "eye_u_center": 0.50,
        "profile_tier": "frontal",
    },
    "look_down": {
        "label": "Ser ned (−pitch)",
        "short": "Ned",
        "mirror": "look_down",
        "yaw_deg": 0.0,
        "pitch_deg": -20.0,
        "eye_v_center": 0.49,
        "eye_u_center": 0.50,
        "profile_tier": "frontal",
    },
}

# Mapping fra pose-nummer i opptaksguiden (p01..p18) til rotasjonstype (brukes som hint/fallback)
_POSE_CODE_TO_STRATUM: Dict[int, str] = {
    1: "frontal",
    2: "frontal",
    3: "yaw_left_20",
    4: "yaw_left_45",
    5: "yaw_right_20",
    6: "yaw_right_45",
    7: "look_up",
    8: "look_down",
    9: "frontal",
    10: "frontal",
    11: "yaw_left_20",
    12: "yaw_right_20",
    13: "frontal",
    14: "frontal",
    15: "frontal",
    16: "frontal",
    17: "frontal",
    18: "frontal",
}

_POSE_FILE_RE = re.compile(r"_p(\d{2})_", re.IGNORECASE)


def normalize_stratum_name(stratum: str) -> str:
    """Oversetter eventuelle eldre 5-strata-navn (`side_left`/`side_right`) til 9-strata rotasjonsnavn."""
    if stratum in POSE_STRATUM_META:
        return stratum
    return LEGACY_STRATUM_MAP.get(stratum, "frontal")


def is_left_yaw_stratum(stratum: str) -> bool:
    return stratum in ("yaw_left_20", "yaw_left_45", "yaw_left_75", "side_left")


def is_right_yaw_stratum(stratum: str) -> bool:
    return stratum in ("yaw_right_20", "yaw_right_45", "yaw_right_75", "side_right")


def is_side_yaw_stratum(stratum: str) -> bool:
    return is_left_yaw_stratum(stratum) or is_right_yaw_stratum(stratum)


def is_strong_profile_stratum(stratum: str) -> bool:
    return stratum in ("yaw_left_45", "yaw_left_75", "yaw_right_45", "yaw_right_75")


def stratum_to_profile_dir(stratum: Optional[str]) -> str:
    """Konverterer rotasjons-stratum til profilretning for anatomi-reglene (`profile_left`/`profile_right`/`frontal`)."""
    if stratum in ("yaw_left_45", "yaw_left_75"):
        return "profile_left"
    if stratum in ("yaw_right_45", "yaw_right_75"):
        return "profile_right"
    return "frontal"


def stratum_angular_distance(s1: str, s2: str) -> float:
    """Beregner rotasjonsavstand i grader mellom to strata.

    Foretrekker samme side (eller `frontal`) fremfor å hoppe over til motsatt rotasjonsside.
    """
    n1 = normalize_stratum_name(s1)
    n2 = normalize_stratum_name(s2)
    if n1 == n2:
        return 0.0
    m1 = POSE_STRATUM_META[n1]
    m2 = POSE_STRATUM_META[n2]
    y1, p1 = float(m1["yaw_deg"]), float(m1["pitch_deg"])
    y2, p2 = float(m2["yaw_deg"]), float(m2["pitch_deg"])
    dist = math.hypot(y1 - y2, 1.35 * (p1 - p2))
    # Straff sidebytte uten speiling slik at f.eks. V75° heller bruker V45° -> V20° -> 0° enn H20°
    if y1 * y2 < -1e-3:
        dist += 30.0
    return float(dist)


def find_nearest_stratum(
    target: str,
    available: Iterable[str],
    allow_mirror: bool = False,
) -> Optional[Tuple[str, bool, float]]:
    """Finner nærmeste trente rotasjons-stratum til `target`.

    Returnerer `(source_stratum, needs_hflip, angular_distance_deg)` eller `None` hvis `available` er tom:
    1. Eksakt treff i `available` -> `(target, False, 0.0)`
    2. Hvis `allow_mirror=True`: sjekk også speilvendte kandidater i `available` (f.eks. V75° speilet -> H75° har 0° avstand!)
    3. Ellers velges kandidaten med lavest vinkelavstand (f.eks. V75° -> V45° -> V20° -> frontal).
    """
    t_norm = normalize_stratum_name(target)
    avail_list = [normalize_stratum_name(a) for a in available if normalize_stratum_name(a) in POSE_STRATUM_META]
    if not avail_list:
        return None
    if t_norm in avail_list:
        return t_norm, False, 0.0

    best_src = None
    best_flip = False
    best_dist = float("inf")

    for cand in avail_list:
        d_direct = stratum_angular_distance(t_norm, cand)
        if d_direct < best_dist - 1e-6:
            best_dist = d_direct
            best_src = cand
            best_flip = False

        if allow_mirror:
            cand_mir = POSE_STRATUM_META[cand]["mirror"]
            if cand_mir != cand:
                d_mir = stratum_angular_distance(t_norm, cand_mir)
                # Foretrekk direkte ved lik avstand, ellers vinner speil (eks. 0° ved eksakt speilpar!)
                if d_mir < best_dist - 1e-6:
                    best_dist = d_mir
                    best_src = cand
                    best_flip = True

    if best_src is None:
        return None
    return best_src, best_flip, float(best_dist)


def rotation_angles_to_stratum(yaw_deg: float, pitch_deg: float = 0.0) -> str:
    """Kartlegger estimert `(yaw_deg, pitch_deg)` i grader til eksakt rotasjons-stratum."""
    ay = abs(float(yaw_deg))
    if ay >= 57.0:
        return "yaw_left_75" if yaw_deg < 0.0 else "yaw_right_75"
    if ay >= 34.0:
        return "yaw_left_45" if yaw_deg < 0.0 else "yaw_right_45"
    if ay >= 13.5:
        return "yaw_left_20" if yaw_deg < 0.0 else "yaw_right_20"
    if pitch_deg >= 11.0:
        return "look_up"
    if pitch_deg <= -11.0:
        return "look_down"
    return "frontal"


def _stratum_from_metadata(filename: str = "", pose_label: str = "") -> Optional[str]:
    """Utleder pose-stratum fra lagret pose-etikett eller filnavn (`_p03_`, `_p07_`, osv.)."""
    m = _POSE_FILE_RE.search(filename or "")
    if m:
        code = int(m.group(1))
        if code in _POSE_CODE_TO_STRATUM:
            return _POSE_CODE_TO_STRATUM[code]

    lbl = (pose_label or "").lower()
    if lbl:
        if "opp" in lbl:
            return "look_up"
        if "ned" in lbl:
            return "look_down"
        if "venstre" in lbl and "skakke" not in lbl:
            if any(tok in lbl for tok in ("60", "70", "75", "90", "full", "sterk")):
                return "yaw_left_75"
            if any(tok in lbl for tok in ("30", "45", "mer", "halv")):
                return "yaw_left_45"
            return "yaw_left_20"
        if ("høyre" in lbl or "hoyre" in lbl) and "skakke" not in lbl:
            if any(tok in lbl for tok in ("60", "70", "75", "90", "full", "sterk")):
                return "yaw_right_75"
            if any(tok in lbl for tok in ("30", "45", "mer", "halv")):
                return "yaw_right_45"
            return "yaw_right_20"
        if any(tok in lbl for tok in ("rett frem", "nøytral", "smil", "nærmere", "unna", "lys", "skakke", "mysing", "bakgrunn")):
            return "frontal"
    return None


def compute_geometry_pose_cues(
    face_box: List[float],
    parts: List[dict],
    hair_diff: float = 0.0,
) -> Dict[str, float]:
    """Beregner hodeorienterings-signaler (yaw_deg, pitch_deg, marginer) fra fjes-, øye- og nesebokser."""
    fx1, fy1, fx2, fy2 = [float(v) for v in face_box]
    fw = max(16.0, fx2 - fx1)
    fh = max(16.0, fy2 - fy1)

    eyes = sorted([p for p in parts if p.get("label") == "oye"], key=lambda d: 0.5 * (d["box"][0] + d["box"][2]))
    noses = [p for p in parts if p.get("label") == "nese"]

    cues: Dict[str, float] = {
        "has_eyes": 0.0,
        "n_eyes": 0.0,
        "eye_mid_u": 0.50,
        "eye_mid_v": 0.43,
        "left_margin": 0.16,
        "right_margin": 0.16,
        "yaw_asym": 0.0,
        "nose_u": 0.50,
        "nose_v": 0.57,
        "hair_diff": float(hair_diff),
        "yaw_deg": 0.0,
        "pitch_deg": 0.0,
    }

    if len(eyes) >= 2:
        le, re = eyes[0], eyes[-1]
        lcx = 0.5 * (le["box"][0] + le["box"][2])
        rcx = 0.5 * (re["box"][0] + re["box"][2])
        lcy = 0.5 * (le["box"][1] + le["box"][3])
        rcy = 0.5 * (re["box"][1] + re["box"][3])
        lm = max(0.0, (le["box"][0] - fx1) / fw)
        rm = max(0.0, (fx2 - re["box"][2]) / fw)
        cues["has_eyes"] = 1.0
        cues["n_eyes"] = 2.0
        cues["eye_mid_u"] = (0.5 * (lcx + rcx) - fx1) / fw
        cues["eye_mid_v"] = (0.5 * (lcy + rcy) - fy1) / fh
        cues["left_margin"] = lm
        cues["right_margin"] = rm
        cues["yaw_asym"] = (rm - lm) / max(0.06, lm + rm)
    elif len(eyes) == 1:
        ec = eyes[0]
        ecx = 0.5 * (ec["box"][0] + ec["box"][2])
        ecy = 0.5 * (ec["box"][1] + ec["box"][3])
        cues["has_eyes"] = 0.5
        cues["n_eyes"] = 1.0
        cues["eye_mid_u"] = (ecx - fx1) / fw
        cues["eye_mid_v"] = (ecy - fy1) / fh
        cues["left_margin"] = max(0.0, (ec["box"][0] - fx1) / fw)
        cues["right_margin"] = max(0.0, (fx2 - ec["box"][2]) / fw)
        cues["yaw_asym"] = float(np.clip((0.50 - cues["eye_mid_u"]) * 2.5, -1.0, 1.0))

    if noses:
        nb = noses[0]["box"]
        cues["nose_u"] = (0.5 * (nb[0] + nb[2]) - fx1) / fw
        cues["nose_v"] = (0.5 * (nb[1] + nb[3]) - fy1) / fh

    # Kontinuerlig rotasjonsvinkel (yaw_deg i [-85°, +85°], pitch_deg i [-35°, +35°])
    eu = cues["eye_mid_u"]
    ev = cues["eye_mid_v"]
    nu = cues["nose_u"]
    nv = cues["nose_v"]
    yasym = cues["yaw_asym"]
    n_eyes = int(cues["n_eyes"])

    if n_eyes == 1:
        dir_sig = (eu - 0.50) * 1.3 + (nu - 0.50) * 1.8 + (-hair_diff) * 1.0
        sign = -1.0 if dir_sig <= 0.0 else 1.0
        strength = abs(nu - 0.50) * 1.65 + abs(eu - 0.50) * 0.65 + abs(hair_diff) * 0.55
        if strength >= 0.42 or abs(hair_diff) >= 0.34:
            mag = float(np.clip(58.0 + 24.0 * min(1.0, strength), 60.0, 84.0))
        else:
            mag = float(np.clip(36.0 + 38.0 * strength, 36.0, 62.0))
        cues["yaw_deg"] = round(sign * mag, 1)
    elif n_eyes >= 2:
        yaw_eu = (eu - 0.50) * 185.0
        yaw_nu = (nu - 0.50) * 155.0
        yaw_as = (-yasym) * 48.0
        if abs(hair_diff) >= 0.32:
            yaw_hr = (-hair_diff) * 55.0
            yaw_val = 0.38 * yaw_eu + 0.27 * yaw_nu + 0.18 * yaw_as + 0.17 * yaw_hr
        else:
            yaw_val = 0.45 * yaw_eu + 0.30 * yaw_nu + 0.25 * yaw_as
        cues["yaw_deg"] = round(float(np.clip(yaw_val, -60.0, 60.0)), 1)
    elif abs(hair_diff) >= 0.35:
        cues["yaw_deg"] = round(float(np.clip(-hair_diff * 78.0, -75.0, 75.0)), 1)

    if cues["has_eyes"] >= 0.5:
        pitch_val = (0.440 - ev) * 175.0 + (0.580 - nv) * 55.0
        cues["pitch_deg"] = round(float(np.clip(pitch_val, -35.0, 35.0)), 1)

    return cues


def infer_pose_stratum(
    filename: str = "",
    pose_label: str = "",
    boxes: Optional[List[dict]] = None,
    pose_verification: Optional[dict] = None,
    hair_diff: float = 0.0,
) -> Tuple[str, Dict[str, float]]:
    """Bestemmer rotasjons-stratum (`frontal`, `yaw_*_20/45/75`, `look_up`, `look_down`) etter faktisk rotasjonsgrad.

    Bildegeometri (øyne, nese, bakhodehår) styrer både rotasjonsside (speilingssikker!) og
    eksakt rotasjonsgrad (20° vs. 45° vs. 75°), mens opptakstagger (`p07`/`p08`) bevarer
    opp/ned når horisontal rotasjon er liten.
    """
    cues: Dict[str, float] = {}
    if boxes:
        faces = [b["box"] for b in boxes if b.get("label") == "fjes"]
        if faces:
            fmax = max(faces, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            parts = [b for b in boxes if b.get("label") != "fjes"]
            cues = compute_geometry_pose_cues(fmax, parts, hair_diff=hair_diff)

    meta_s = _stratum_from_metadata(filename, pose_label)

    # 1. Hvis bildet har tydelig horisontal rotasjon i geometrien -> klassifiser direkte på målt rotasjonsgrad!
    if cues.get("has_eyes", 0.0) >= 0.5:
        yaw_deg = float(cues.get("yaw_deg", 0.0))
        pitch_deg = float(cues.get("pitch_deg", 0.0))

        # Eksplisitt opp/ned-pose fra opptaksguide bevares når hodet ikke er vridd sterkt til siden
        if meta_s in ("look_up", "look_down") and abs(yaw_deg) < 28.0:
            return meta_s, cues

        # Sterk eller moderat rotasjon: la faktisk bildegeometri bestemme både retning og rotasjonsgrad!
        if abs(yaw_deg) >= 13.5:
            return rotation_angles_to_stratum(yaw_deg, pitch_deg), cues

        # Hvis pose-tag sa side, men geometrien viser bare svak vridning -> gi minst 20°-stratum i riktig retning
        if meta_s is not None and is_side_yaw_stratum(meta_s):
            if abs(yaw_deg) >= 6.0:
                return ("yaw_left_20" if yaw_deg < 0.0 else "yaw_right_20"), cues
            # Nær 0° i faktisk bilde -> ikke forurens 45°/75°-strata med frontale bilder!
            return "frontal", cues

        # Vertikal rotasjon (opp/ned) fra geometri
        if pitch_deg >= 13.0 and abs(yaw_deg) < 16.0:
            return "look_up", cues
        if pitch_deg <= -13.0 and abs(yaw_deg) < 16.0:
            return "look_down", cues

        if meta_s is not None:
            return meta_s, cues
        return "frontal", cues

    # 2. Lagret sanntids-verifisert yaw/pitch fra kameraopptak (hvis deler mangler)
    if pose_verification:
        yaw = float(pose_verification.get("yaw_deg", 0.0))
        pitch = float(pose_verification.get("pitch_deg", 0.0))
        return rotation_angles_to_stratum(yaw, pitch), cues

    if meta_s is not None:
        return meta_s, cues

    return "frontal", cues


def classify_detected_pose(
    face_box: List[float],
    parts: List[dict],
    view_logits: Optional[Dict[str, float]] = None,
    hair_diff: float = 0.0,
) -> Tuple[str, float, Dict[str, float]]:
    """Kombinerer rotasjons-ekspertenes logits og oppdagede øye-/nese-landemerker for eksakt rotasjonsgrad."""
    cues = compute_geometry_pose_cues(face_box, parts, hair_diff=hair_diff)
    scores: Dict[str, float] = {s: 0.0 for s in POSE_STRATA}

    # 1. Utseendebasert bidrag fra rotasjons-stratifiserte Fjes-eksperter
    if view_logits:
        norm_vl: Dict[str, float] = {}
        for k, val in view_logits.items():
            nk = normalize_stratum_name(k)
            norm_vl[nk] = max(norm_vl.get(nk, -1e9), float(val))
        vals = list(norm_vl.values())
        if vals:
            mean_v = float(np.mean(vals))
            for s in POSE_STRATA:
                if s in norm_vl:
                    scores[s] += 0.65 * float(np.clip(norm_vl[s] - mean_v, -2.8, 2.8))

    # 2. Geometrisk bidrag basert på kontinuerlig (yaw_deg, pitch_deg) og antall synlige øyne
    if cues.get("has_eyes", 0.0) >= 0.5:
        yaw_deg = float(cues["yaw_deg"])
        pitch_deg = float(cues["pitch_deg"])
        n_eyes = int(cues["n_eyes"])

        for s in POSE_STRATA:
            meta = POSE_STRATUM_META[s]
            sy = float(meta["yaw_deg"])
            sp = float(meta["pitch_deg"])
            # Gaussisk match i vinkelrom (yaw sigma = 15°, pitch sigma = 12.5°)
            dy = (yaw_deg - sy) / 15.0
            dp = (pitch_deg - sp) / 12.5
            fit = math.exp(-0.5 * (dy * dy + 0.55 * dp * dp))
            scores[s] += 2.35 * fit

        # Anatomisk bonus/straff for antall synlige øyne i ekstreme profiler
        if n_eyes == 1:
            if yaw_deg < 0.0:
                scores["yaw_left_75"] += 0.90
                scores["yaw_left_45"] += 0.35
                scores["frontal"] -= 0.70
            else:
                scores["yaw_right_75"] += 0.90
                scores["yaw_right_45"] += 0.35
                scores["frontal"] -= 0.70
        elif n_eyes >= 2:
            # Med 2 tydelige øyne er ekstrem 75°-profil sjeldnere enn 20°/45°
            scores["yaw_left_75"] -= 0.45
            scores["yaw_right_75"] -= 0.45
            if abs(yaw_deg) < 13.0 and abs(pitch_deg) < 13.5:
                scores["frontal"] += 0.65
    elif abs(hair_diff) >= 0.35:
        if hair_diff > 0.0:
            scores["yaw_left_75"] += 1.2
            scores["yaw_left_45"] += 0.8
        else:
            scores["yaw_right_75"] += 1.2
            scores["yaw_right_45"] += 0.8
    else:
        scores["frontal"] += 0.35

    arr = np.array([scores[s] for s in POSE_STRATA], dtype=np.float32)
    arr = arr - float(np.max(arr))
    probs = np.exp(arr)
    probs = probs / max(1e-6, float(np.sum(probs)))
    best_i = int(np.argmax(probs))
    return POSE_STRATA[best_i], float(probs[best_i]), {s: round(float(probs[i]), 3) for i, s in enumerate(POSE_STRATA)}


def compute_stratum_sample_weights(strata: List[str], power: float = 0.60) -> np.ndarray:
    """Beregner balanserte bildevekter slik at sjeldne rotasjonsgrader ikke drukner i vanlige vinkler."""
    counts: Dict[str, int] = {}
    for s in strata:
        counts[s] = counts.get(s, 0) + 1
    raw = np.array([1.0 / (max(1, counts[s]) ** power) for s in strata], dtype=np.float32)
    mean_w = float(np.mean(raw)) if len(raw) else 1.0
    return (raw / max(1e-6, mean_w)).astype(np.float32)


def make_stratified_group_folds(
    unique_groups: np.ndarray,
    group_to_stratum: Dict[int, str],
    k_folds: int = 3,
) -> Dict[int, int]:
    """Lager bilde-grupperte CV-folder som er stratifisert på rotasjonsgrad (0 lekkasje + lik vinkelfordeling)."""
    by_stratum: Dict[str, List[int]] = {}
    for g in unique_groups:
        gi = int(g)
        st = normalize_stratum_name(group_to_stratum.get(gi, "frontal"))
        by_stratum.setdefault(st, []).append(gi)

    fold_of_group: Dict[int, int] = {}
    fold_loads = [0] * k_folds
    for st in POSE_STRATA:
        grp_list = sorted(by_stratum.get(st, []))
        if not grp_list:
            continue
        start_f = int(np.argmin(fold_loads))
        for idx, gi in enumerate(grp_list):
            fk = (start_f + idx) % k_folds
            fold_of_group[gi] = fk
            fold_loads[fk] += 1
    return fold_of_group
