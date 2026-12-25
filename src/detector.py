"""En-persons trenbar ansikts- og delsdetektor (Fjes, Øyne, Nese, Øre).

v11 – Høypresisjon + Pose-Stratifisert Flervinkel-trening:
- Naturlige kanoniske proporsjoner (64x80 Fjes, 48x30 Øye, 36x42 Nese, 30x48 Øre)
  og 62-kanals Dual Scharr-FHOG (signert + usignert + energi + lokal luminans).
- Pose-stratifisert trening for 5 hoderetninger: `frontal` (rett frem), `side_left` (ser venstre),
  `side_right` (ser høyre), `look_up` (ser opp) og `look_down` (ser ned), med:
  * Stratifisert bilde-gruppert kryssvalidering (0 lekkasje mellom augmenteringer)
  * Balansert vekting og målrettet augmentering for sjeldne hodevinkler (opp/ned/side)
  * Speil-utveksling side_left <-> side_right (dobler treningsgrunnlaget for sideprofiler!)
  * Hierarkiske pose-eksperter regularisert mot global basismodell (`||w_s - w_base||^2`)
  * Pose-spesifikke romlige priorer og live hoderetningsprediksjon.
- Felles 6x6 FHOG-pyramide på tvers av Øye, Nese og Øre (~4-5x raskere inferens!),
  vektet boks-fusjon (WBF-NMS), lokal multi-aspekt ansiktsraffinering og øye-betinget
  Pictorial Structure-kobling med 3D-projektiv øre-synlighetssjekk.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .augmentation import generate_positive_patches
from .config import CLASS_META, CLASSES
from .dataset_guard import DatasetGuard
from .features import (
    compute_hog_block_grid,
    extract_patch_hog,
    flip_hog_weights_horizontally,
    score_hog_grid_sliding,
)
from .pose_strata import (
    POSE_STRATA,
    POSE_STRATUM_META,
    YAW_MIRROR_PAIRS,
    classify_detected_pose,
    compute_geometry_pose_cues,
    compute_stratum_sample_weights,
    find_nearest_stratum,
    infer_pose_stratum,
    is_side_yaw_stratum,
    is_strong_profile_stratum,
    make_stratified_group_folds,
    normalize_stratum_name,
    stratum_to_profile_dir,
)
from .preprocessing import to_normalized_gray


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def compute_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-9 else 0.0


def non_max_suppression(
    detections: List[dict],
    iou_threshold: float = 0.32,
    max_keep: Optional[int] = None,
) -> List[dict]:
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: d["score"], reverse=True)
    kept: List[dict] = []
    for cand in ordered:
        cbox = tuple(cand["box"])
        if all(compute_iou(cbox, tuple(k["box"])) < iou_threshold for k in kept):
            kept.append(cand)
            if max_keep is not None and len(kept) >= max_keep:
                break
    return kept


def weighted_box_nms(
    detections: List[dict],
    iou_threshold: float = 0.32,
    merge_iou: float = 0.45,
    max_keep: Optional[int] = None,
) -> List[dict]:
    """Vektet boks-fusjon (WBF-NMS): slår sammen nabotopper for sub-celle-presis lokalisering."""
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: float(d.get("logit", d["score"])), reverse=True)
    used = [False] * len(ordered)
    kept: List[dict] = []

    for i, seed in enumerate(ordered):
        if used[i]:
            continue
        sbox = tuple(seed["box"])
        if any(compute_iou(sbox, tuple(k["box"])) >= iou_threshold for k in kept):
            used[i] = True
            continue

        cluster = [seed]
        used[i] = True
        seed_logit = float(seed.get("logit", seed["score"]))
        for j in range(i + 1, len(ordered)):
            if used[j]:
                continue
            cand = ordered[j]
            iou_s = compute_iou(sbox, tuple(cand["box"]))
            if iou_s >= merge_iou:
                c_logit = float(cand.get("logit", cand["score"]))
                if c_logit >= seed_logit - 1.5:
                    cluster.append(cand)
                used[j] = True
            elif iou_s >= iou_threshold:
                used[j] = True

        if len(cluster) > 1:
            logits = np.array([float(c.get("logit", c["score"])) for c in cluster], dtype=np.float32)
            wts = np.exp(np.clip((logits - float(np.max(logits))) * 1.4, -8.0, 0.0))
            wts = wts / max(1e-6, float(np.sum(wts)))
            boxes = np.array([c["box"] for c in cluster], dtype=np.float32)
            fused_box = np.sum(boxes * wts[:, None], axis=0)
            merged = dict(seed)
            merged["box"] = [int(round(v)) for v in fused_box]
            kept.append(merged)
        else:
            kept.append(dict(seed))

        if max_keep is not None and len(kept) >= max_keep:
            break
    return kept


def train_l2_logistic(
    X: np.ndarray,
    y: np.ndarray,
    l2_reg: float = 0.015,
    max_iters: int = 240,
    lr: float = 0.11,
    w_init: Optional[np.ndarray] = None,
    b_init: float = 0.0,
    sample_importance: Optional[np.ndarray] = None,
    w_prior: Optional[np.ndarray] = None,
    prior_reg: float = 0.0,
) -> Tuple[np.ndarray, float, float]:
    """Trener balansert L2-regularisert (evt. hierarkisk pose-tilpasset) logistisk regresjon i ren float32 BLAS."""
    n, d = X.shape
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.ascontiguousarray(y, dtype=np.float32)

    pos_mask = y > 0.5
    neg_mask = ~pos_mask
    if sample_importance is not None and len(sample_importance) == n:
        imp = np.ascontiguousarray(sample_importance, dtype=np.float32)
        pos_sum = max(1e-6, float(np.sum(imp[pos_mask])))
        neg_sum = max(1e-6, float(np.sum(imp[neg_mask])))
        sample_w = np.where(pos_mask, 0.5 * imp / pos_sum, 0.5 * imp / neg_sum).astype(np.float32)
    else:
        n_pos = max(1.0, float(np.sum(pos_mask)))
        n_neg = max(1.0, float(np.sum(neg_mask)))
        sample_w = np.where(pos_mask, 0.5 / n_pos, 0.5 / n_neg).astype(np.float32)

    w = w_init.astype(np.float32, copy=True) if w_init is not None else np.zeros(d, dtype=np.float32)
    b = np.float32(b_init)
    wp = w_prior.astype(np.float32, copy=False) if (w_prior is not None and prior_reg > 0.0) else None

    m_w = np.zeros(d, dtype=np.float32)
    v_w = np.zeros(d, dtype=np.float32)
    m_b = np.float32(0.0)
    v_b = np.float32(0.0)
    beta1 = np.float32(0.9)
    beta2 = np.float32(0.999)
    one_m_b1 = np.float32(0.1)
    one_m_b2 = np.float32(0.001)
    eps = np.float32(1e-8)
    reg32 = np.float32(l2_reg)
    preg32 = np.float32(prior_reg)

    for t in range(1, max_iters + 1):
        logits = X @ w + b
        z_clip = np.clip(logits, np.float32(-30.0), np.float32(30.0))
        probs = np.float32(1.0) / (np.float32(1.0) + np.exp(-z_clip))
        err = (probs - y) * sample_w

        # Ren float32 BLAS SGEMV + evt. hierarkisk prior-regularisering mot global modell
        grad_w = (err @ X) + (reg32 * w)
        if wp is not None:
            grad_w = grad_w + preg32 * (w - wp)
        grad_b = np.float32(np.sum(err))

        m_w = beta1 * m_w + one_m_b1 * grad_w
        v_w = beta2 * v_w + one_m_b2 * (grad_w * grad_w)
        m_b = beta1 * m_b + one_m_b1 * grad_b
        v_b = beta2 * v_b + one_m_b2 * (grad_b * grad_b)

        inv_bc1 = np.float32(1.0 / (1.0 - 0.9 ** t))
        inv_bc2 = np.float32(1.0 / (1.0 - 0.999 ** t))
        step_lr = np.float32(lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / max(1, max_iters)))))
        w -= step_lr * (m_w * inv_bc1) / (np.sqrt(v_w * inv_bc2) + eps)
        b -= step_lr * (m_b * inv_bc1) / (np.sqrt(v_b * inv_bc2) + eps)

    preds = (X @ w + b) >= np.float32(0.0)
    pos_acc = float(np.mean(preds[pos_mask])) if np.any(pos_mask) else 0.0
    neg_acc = float(np.mean(~preds[neg_mask])) if np.any(neg_mask) else 0.0
    bal_acc = 0.5 * (pos_acc + neg_acc)
    return w.astype(np.float32), float(b), bal_acc


def _fit_platt_calibration(logits: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Tilpasser skalar Platt-kalibrering (a, c) på ut-av-fold-logits for realistiske sannsynligheter."""
    z = logits.astype(np.float64)
    yf = y.astype(np.float64)
    n_pos = max(1.0, float(np.sum(yf > 0.5)))
    n_neg = max(1.0, float(np.sum(yf <= 0.5)))
    sw = np.where(yf > 0.5, 0.5 / n_pos, 0.5 / n_neg)

    t_pos = (n_pos + 1.0) / (n_pos + 2.0)
    t_neg = 1.0 / (n_neg + 2.0)
    yt = np.where(yf > 0.5, t_pos, t_neg)

    a, c = 1.0, 0.0
    for _ in range(120):
        p = 1.0 / (1.0 + np.exp(-np.clip(a * z + c, -25.0, 25.0)))
        err = (p - yt) * sw
        ga = float(np.sum(err * z)) + 0.02 * (a - 1.0)
        gc = float(np.sum(err)) + 0.01 * c
        a -= 0.15 * ga
        c -= 0.15 * gc
        a = float(np.clip(a, 0.35, 1.50))
        c = float(np.clip(c, -1.25, 1.25))
    return a, c


def _select_l2_and_calibrate_grouped(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    group_to_stratum: Optional[Dict[int, str]] = None,
    sample_importance: Optional[np.ndarray] = None,
    candidate_regs: Tuple[float, ...] = (0.005, 0.016, 0.048),
) -> Tuple[float, float, float, float]:
    """Velger optimal L2-regularisering via pose-stratifisert, bilde-gruppert 3-fold CV (0 datalekkasje!)."""
    unique_g = np.unique(groups)
    n_groups = len(unique_g)
    if n_groups < 8:
        return 0.014, -1.0, 1.0, 0.0

    if len(y) > 2800:
        stride = max(2, len(y) // 2500)
        X_cv = np.ascontiguousarray(X[::stride])
        y_cv = np.ascontiguousarray(y[::stride])
        g_cv = groups[::stride]
        imp_cv = np.ascontiguousarray(sample_importance[::stride]) if sample_importance is not None else None
    else:
        X_cv, y_cv, g_cv, imp_cv = X, y, groups, sample_importance

    k_folds = 3
    if group_to_stratum:
        fold_of_group = make_stratified_group_folds(unique_g, group_to_stratum, k_folds=k_folds)
    else:
        fold_of_group = {int(g): int((i * k_folds) // n_groups) for i, g in enumerate(unique_g)}
    fold_ids = np.array([fold_of_group[int(g)] for g in g_cv], dtype=np.int32)

    best_reg = 0.016
    best_obj = -1e9
    best_val_acc = 0.0
    best_oof = np.zeros(len(y_cv), dtype=np.float32)

    prev_w: Dict[int, np.ndarray] = {}
    prev_b: Dict[int, float] = {}
    for reg in sorted(candidate_regs, reverse=True):
        oof_logits = np.zeros(len(y_cv), dtype=np.float32)
        valid_mask = np.zeros(len(y_cv), dtype=bool)

        for fk in range(k_folds):
            val_m = fold_ids == fk
            tr_m = ~val_m
            if not np.any(y_cv[tr_m] > 0.5) or not np.any(y_cv[val_m] > 0.5):
                continue
            wk, bk, _ = train_l2_logistic(
                X_cv[tr_m],
                y_cv[tr_m],
                l2_reg=reg,
                max_iters=90 if fk in prev_w else 130,
                lr=0.12,
                w_init=prev_w.get(fk),
                b_init=prev_b.get(fk, 0.0),
                sample_importance=imp_cv[tr_m] if imp_cv is not None else None,
            )
            prev_w[fk] = wk
            prev_b[fk] = bk
            oof_logits[val_m] = X_cv[val_m] @ wk + bk
            valid_mask[val_m] = True

        if not np.any(valid_mask):
            continue
        yv = y_cv[valid_mask]
        zv = oof_logits[valid_mask]
        pv = sigmoid(zv)
        preds = pv >= 0.5
        pos_acc = float(np.mean(preds[yv > 0.5])) if np.any(yv > 0.5) else 0.0
        neg_acc = float(np.mean(~preds[yv <= 0.5])) if np.any(yv <= 0.5) else 0.0
        val_bal = 0.5 * (pos_acc + neg_acc)

        eps = 1e-6
        pos_ll = float(-np.mean(np.log(np.clip(pv[yv > 0.5], eps, 1.0)))) if np.any(yv > 0.5) else 1.0
        neg_ll = float(-np.mean(np.log(np.clip(1.0 - pv[yv <= 0.5], eps, 1.0)))) if np.any(yv <= 0.5) else 1.0
        bal_ll = 0.5 * (pos_ll + neg_ll)

        obj = val_bal - 0.14 * bal_ll
        if obj > best_obj:
            best_obj = obj
            best_reg = reg
            best_val_acc = val_bal
            best_oof = oof_logits.copy()

    platt_a, platt_c = _fit_platt_calibration(best_oof, y_cv)
    return best_reg, best_val_acc, platt_a, platt_c


@dataclass
class TrainingConfig:
    strong_augmentation: bool = True
    use_clahe: bool = True
    clahe_clip: float = 2.6
    hard_negative_mining: bool = True
    stratified_pose_training: bool = True
    l2_reg: float = 0.012
    auto_tune_reg: bool = True
    hnm_rounds: int = 2
    augments_per_box: int = 22
    negatives_per_image: int = 46
    clean_burned_boxes: bool = True
    force_re_discover: bool = False
    seed: int = 42


class SinglePersonFaceDetector:
    """Flerskala Dual-FHOG + Pose-Stratifisert Pictorial Structure detektor trent på 1 person."""

    def __init__(self) -> None:
        self.weights: Dict[str, np.ndarray] = {}
        self.biases: Dict[str, float] = {}
        self.spatial_priors: Dict[str, dict] = {}
        # Pose-stratifiserte delmodeller og romlige priorer: {stratum: {cls: w/b/prior}}
        self.pose_weights: Dict[str, Dict[str, np.ndarray]] = {}
        self.pose_biases: Dict[str, Dict[str, float]] = {}
        self.pose_spatial_priors: Dict[str, Dict[str, dict]] = {}
        # Fallback-tabell for rotasjonsstrata uten egne treningsbilder -> nærmeste trente stratum
        self.pose_strata_fallback: Dict[str, dict] = {}
        self.use_clahe: bool = True
        self.clahe_clip: float = 2.6
        self.metadata: dict = {}

    @property
    def is_trained(self) -> bool:
        return "fjes" in self.weights and len(self.weights) > 0

    def trained_classes(self) -> List[str]:
        return [c for c in CLASSES if c in self.weights]

    def trained_pose_strata(self) -> List[str]:
        return [s for s in POSE_STRATA if s in self.pose_weights and "fjes" in self.pose_weights[s]]

    def resolve_pose_stratum(
        self,
        target_stratum: Optional[str],
        cls_name: Optional[str] = None,
        for_priors: bool = False,
    ) -> Optional[Tuple[str, bool, float]]:
        """Slår opp eksakt eller nærmeste trente rotasjons-stratum (ved 0 treningsbilder i `target_stratum`)."""
        if not target_stratum:
            return None
        if for_priors:
            avail = [
                s for s in self.pose_spatial_priors
                if cls_name is None or cls_name in self.pose_spatial_priors[s]
            ]
        else:
            avail = [
                s for s in self.pose_weights
                if cls_name is None or cls_name in self.pose_weights[s]
            ]
        return find_nearest_stratum(target_stratum, avail, allow_mirror=True)

    @staticmethod
    def _sample_random_negatives(
        gray: np.ndarray,
        cls_name: str,
        gt_boxes: List[Tuple[int, int, int, int]],
        canonical_size: Tuple[int, int],
        n_samples: int,
        rng: np.random.Generator,
        other_class_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
        face_box: Optional[Tuple[int, int, int, int]] = None,
        search_roi: Optional[Tuple[int, int, int, int]] = None,
        eye_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> List[np.ndarray]:
        """Samler både tilfeldige bakgrunns-negativer OG strukturerte forvekslings-negativer."""
        h, w = gray.shape[:2]
        rx1, ry1, rx2, ry2 = search_roi if search_roi else (0, 0, w, h)
        rx1, ry1 = max(0, rx1), max(0, ry1)
        rx2, ry2 = min(w, rx2), min(h, ry2)
        rw, rh = rx2 - rx1, ry2 - ry1
        if rw < 16 or rh < 16:
            return []

        cw, ch = canonical_size
        aspect = cw / float(ch)
        patches: List[np.ndarray] = []

        def _add_crop(x1: int, y1: int, x2: int, y2: int, max_iou: float = 0.14) -> None:
            x1c, y1c = max(0, x1), max(0, y1)
            x2c, y2c = min(w, x2), min(h, y2)
            if x2c - x1c < 10 or y2c - y1c < 10:
                return
            if all(compute_iou((x1c, y1c, x2c, y2c), gb) < max_iou for gb in gt_boxes):
                patches.append(gray[y1c:y2c, x1c:x2c])

        # 1. Andre klassers bokser (+ lett jitter) slik at øyne/nese/øre aldri forveksles!
        if other_class_boxes:
            for ob in other_class_boxes:
                ox1, oy1, ox2, oy2 = ob
                ow, oh = max(8, ox2 - ox1), max(8, oy2 - oy1)
                _add_crop(ox1, oy1, ox2, oy2, max_iou=0.18)
                for _ in range(2):
                    jx = int(round(rng.uniform(-0.14, 0.14) * ow))
                    jy = int(round(rng.uniform(-0.14, 0.14) * oh))
                    _add_crop(ox1 + jx, oy1 + jy, ox2 + jx, oy2 + jy, max_iou=0.16)

        # 2. Klasse-spesifikke strukturerte forvekslings-negativer
        if cls_name == "fjes" and gt_boxes:
            fx1, fy1, fx2, fy2 = gt_boxes[0]
            fw, fh = max(20, fx2 - fx1), max(24, fy2 - fy1)
            for dx_f, dy_f, sc_f in [
                (0.0, -0.45, 1.0),
                (0.0, 0.45, 1.0),
                (-0.48, 0.0, 1.0),
                (0.48, 0.0, 1.0),
                (0.0, -0.32, 0.72),
                (0.0, 0.25, 0.72),
                (0.0, 0.0, 1.65),
            ]:
                nw_f = int(round(fw * sc_f * float(rng.uniform(0.92, 1.08))))
                nh_f = int(round(fh * sc_f * float(rng.uniform(0.92, 1.08))))
                ncx = int(round(0.5 * (fx1 + fx2) + dx_f * fw))
                ncy = int(round(0.5 * (fy1 + fy2) + dy_f * fh))
                _add_crop(ncx - nw_f // 2, ncy - nh_f // 2, ncx + nw_f // 2, ncy + nh_f // 2, max_iou=0.34)

        elif face_box is not None:
            fx1, fy1, fx2, fy2 = face_box
            fw, fh = max(20, fx2 - fx1), max(24, fy2 - fy1)

            if cls_name == "oye":
                ew = int(round(fw * 0.25))
                eh = int(round(fh * 0.15))
                for u_c in (0.26, 0.50, 0.74):
                    for v_c in (0.09, 0.17):
                        cx_n = int(round(fx1 + u_c * fw))
                        cy_n = int(round(fy1 + v_c * fh))
                        _add_crop(cx_n - ew // 2, cy_n - eh // 2, cx_n + ew // 2, cy_n + eh // 2, max_iou=0.10)
                for eb in gt_boxes:
                    ex1, ey1, ex2, ey2 = eb
                    ebh = max(8, ey2 - ey1)
                    _add_crop(ex1, ey1 - int(ebh * 0.95), ex2, ey2 - int(ebh * 0.95), max_iou=0.14)
                    _add_crop(ex1, ey1 + int(ebh * 1.15), ex2, ey2 + int(ebh * 1.15), max_iou=0.10)
                mx = int(round(fx1 + 0.50 * fw))
                my = int(round(fy1 + 0.78 * fh))
                _add_crop(mx - int(ew * 0.65), my - eh // 2, mx + int(ew * 0.65), my + eh // 2, max_iou=0.08)

            elif cls_name == "nese":
                nw_n = int(round(fw * 0.24))
                nh_n = int(round(fh * 0.26))
                for u_c, v_c in [(0.50, 0.20), (0.50, 0.80), (0.24, 0.56), (0.76, 0.56)]:
                    cx_n = int(round(fx1 + u_c * fw))
                    cy_n = int(round(fy1 + v_c * fh))
                    _add_crop(cx_n - nw_n // 2, cy_n - nh_n // 2, cx_n + nw_n // 2, cy_n + nh_n // 2, max_iou=0.12)

            elif cls_name == "ore":
                if eye_boxes:
                    for eb in eye_boxes:
                        ex1, ey1, ex2, ey2 = eb
                        ecx, ecy = int(round(0.5 * (ex1 + ex2))), int(round(0.5 * (ey1 + ey2)))
                        er_w = int(round(fw * 0.16))
                        er_h = int(round(fh * 0.26))
                        _add_crop(ecx - er_w // 2, ecy - er_h // 2, ecx + er_w // 2, ecy + er_h // 2, max_iou=0.10)
                        _add_crop(ecx - er_w // 2, ecy - int(er_h * 0.3), ecx + er_w // 2, ecy + int(er_h * 0.7), max_iou=0.10)
                # Tinning/sidehår over øret, kinn inni ansiktet, og ren bakgrunn utenfor hodet
                er_w = int(round(fw * 0.15))
                er_h = int(round(fh * 0.26))
                for u_c, v_c in [
                    (0.02, 0.26), (0.98, 0.26),  # Tinning/hår OVER øret (hindrer at øre glir opp!)
                    (0.22, 0.54), (0.78, 0.54),  # Kinn inni ansiktet
                    (0.50, 0.54), (-0.28, 0.52), (1.28, 0.52),  # Bakgrunn/vegg/bokhylle
                ]:
                    cx_n = int(round(fx1 + u_c * fw))
                    cy_n = int(round(fy1 + v_c * fh))
                    _add_crop(cx_n - er_w // 2, cy_n - er_h // 2, cx_n + er_w // 2, cy_n + er_h // 2, max_iou=0.10)

        # 3. Nær-bom-negativer rundt hver sann boks
        for gb in gt_boxes:
            gx1, gy1, gx2, gy2 = gb
            gw, gh = max(8, gx2 - gx1), max(8, gy2 - gy1)
            for _ in range(4):
                dx = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 1.15)) * gw
                dy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 1.15)) * gh
                _add_crop(int(round(gx1 + dx)), int(round(gy1 + dy)), int(round(gx1 + dx)) + gw, int(round(gy1 + dy)) + gh, max_iou=0.10)

        # 4. Tilfeldige bakgrunns-utsnitt
        attempts = 0
        max_attempts = n_samples * 10
        while len(patches) < n_samples and attempts < max_attempts:
            attempts += 1
            max_bh = max(16, int(min(rh, rw / max(0.3, aspect)) * 0.85))
            min_bh = min(max_bh, max(16, int(rh * 0.14)))
            bh = int(rng.integers(min_bh, max_bh + 1))
            bw = int(round(bh * aspect * float(rng.uniform(0.85, 1.15))))
            bw = max(14, min(rw - 1, bw))
            bh = max(14, min(rh - 1, bh))
            if rw <= bw or rh <= bh:
                continue
            x1 = int(rng.integers(rx1, rx2 - bw))
            y1 = int(rng.integers(ry1, ry2 - bh))
            _add_crop(x1, y1, x1 + bw, y1 + bh, max_iou=0.10)

        return patches

    @staticmethod
    def _learn_spatial_priors(
        samples: List[Tuple[np.ndarray, List[dict]]],
        fallback: Optional[Dict[str, dict]] = None,
    ) -> Dict[str, dict]:
        defaults = fallback or {
            "oye": {"u_dist_mean": 0.20, "u_dist_std": 0.09, "v_mean": 0.42, "v_std": 0.09,
                    "rw_mean": 0.25, "rw_std": 0.08, "rh_mean": 0.145, "rh_std": 0.06, "symmetric_x": True},
            "nese": {"u_mean": 0.50, "u_std": 0.10, "v_mean": 0.57, "v_std": 0.09,
                     "rw_mean": 0.23, "rw_std": 0.08, "rh_mean": 0.24, "rh_std": 0.08, "symmetric_x": False},
            "ore": {"u_dist_mean": 0.51, "u_dist_std": 0.09, "v_mean": 0.54, "v_std": 0.09,
                    "rw_mean": 0.145, "rw_std": 0.06, "rh_mean": 0.255, "rh_std": 0.07, "symmetric_x": True},
        }
        collected: Dict[str, Dict[str, List[float]]] = {
            c: {"u": [], "u_dist": [], "v": [], "rw": [], "rh": []} for c in ("oye", "nese", "ore")
        }

        for _, boxes in samples:
            faces = [b["box"] for b in boxes if b.get("label") == "fjes"]
            if not faces:
                continue
            fx1, fy1, fx2, fy2 = max(faces, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            fw = max(1.0, float(fx2 - fx1))
            fh = max(1.0, float(fy2 - fy1))

            for b in boxes:
                lbl = b.get("label")
                if lbl not in collected:
                    continue
                px1, py1, px2, py2 = b["box"]
                u = (0.5 * (px1 + px2) - fx1) / fw
                v = (0.5 * (py1 + py2) - fy1) / fh
                rw = (px2 - px1) / fw
                rh = (py2 - py1) / fh
                if -0.35 <= u <= 1.35 and -0.15 <= v <= 1.15 and 0.04 <= rw <= 0.70 and 0.04 <= rh <= 0.70:
                    collected[lbl]["u"].append(u)
                    collected[lbl]["u_dist"].append(abs(u - 0.5))
                    collected[lbl]["v"].append(v)
                    collected[lbl]["rw"].append(rw)
                    collected[lbl]["rh"].append(rh)

        priors: Dict[str, dict] = {}
        for lbl, dflt in defaults.items():
            vals = collected[lbl]
            n = len(vals["v"])
            if n < 2:
                priors[lbl] = dict(dflt)
                priors[lbl]["n_samples"] = n
                continue

            p = dict(dflt)
            p["n_samples"] = n
            v_med = float(np.median(vals["v"]))
            v_mad = float(np.median(np.abs(np.array(vals["v"]) - v_med))) * 1.4826
            p["v_mean"] = v_med
            p["v_std"] = float(np.clip(max(dflt["v_std"] * 0.75, v_mad * 1.65 + 0.035), 0.06, 0.16))

            rw_med = float(np.median(vals["rw"]))
            rw_mad = float(np.median(np.abs(np.array(vals["rw"]) - rw_med))) * 1.4826
            p["rw_mean"] = rw_med
            p["rw_std"] = float(np.clip(max(0.06, rw_mad * 1.65 + 0.025), 0.06, 0.14))

            rh_med = float(np.median(vals["rh"]))
            rh_mad = float(np.median(np.abs(np.array(vals["rh"]) - rh_med))) * 1.4826
            p["rh_mean"] = rh_med
            p["rh_std"] = float(np.clip(max(0.06, rh_mad * 1.65 + 0.025), 0.06, 0.14))

            if dflt["symmetric_x"]:
                ud_med = float(np.median(vals["u_dist"]))
                ud_mad = float(np.median(np.abs(np.array(vals["u_dist"]) - ud_med))) * 1.4826
                min_ud_std = 0.105 if lbl == "ore" else 0.075
                p["u_dist_mean"] = ud_med
                p["u_dist_std"] = float(np.clip(max(min_ud_std, ud_mad * 1.65 + 0.035), min_ud_std, 0.17))
            else:
                u_med = float(np.median(vals["u"]))
                u_mad = float(np.median(np.abs(np.array(vals["u"]) - u_med))) * 1.4826
                p["u_mean"] = u_med
                p["u_std"] = float(np.clip(max(0.085, u_mad * 1.65 + 0.03), 0.085, 0.16))
            priors[lbl] = p

        return priors

    @staticmethod
    def _mirror_spatial_priors_x(priors: Dict[str, dict]) -> Dict[str, dict]:
        """Speiler romlige priorer horisontalt (`side_left <-> side_right`)."""
        mirrored: Dict[str, dict] = {}
        for lbl, pr in priors.items():
            mp = dict(pr)
            if not mp.get("symmetric_x") and "u_mean" in mp:
                mp["u_mean"] = float(1.0 - mp["u_mean"])
            mirrored[lbl] = mp
        return mirrored

    def _mine_hard_negatives(
        self,
        cls_name: str,
        w: np.ndarray,
        b: float,
        samples: List[Tuple[np.ndarray, List[dict]]],
        max_per_image: int = 9,
    ) -> List[Tuple[int, np.ndarray]]:
        """Henter de sterkeste falske positivene per bilde (inkl. bilde-ID for lekkasjefri CV)."""
        meta = CLASS_META[cls_name]
        csize = meta["canonical_size"]
        cell = meta["cell_size"]
        hard_patches: List[Tuple[int, np.ndarray]] = []
        w_flip = flip_hog_weights_horizontally(w, csize, cell) if cls_name == "ore" else None
        max_iou_neg = 0.28 if cls_name == "fjes" else 0.12

        for img_idx, (gray, boxes) in enumerate(samples):
            gt_boxes = [tuple(x["box"]) for x in boxes if x.get("label") == cls_name]
            faces = [tuple(x["box"]) for x in boxes if x.get("label") == "fjes"]

            if cls_name == "fjes":
                roi = gray
                ox, oy = 0, 0
                scale_list = [0.34, 0.48, 0.66, 0.88]
            else:
                if not faces:
                    continue
                fx1, fy1, fx2, fy2 = max(faces, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
                fw, fh = fx2 - fx1, fy2 - fy1
                pad_x = int(fw * (0.32 if cls_name == "ore" else 0.10))
                pad_y = int(fh * 0.14)
                h_img, w_img = gray.shape[:2]
                ox = max(0, int(fx1 - pad_x))
                oy = max(0, int(fy1 - pad_y))
                rx2 = min(w_img, int(fx2 + pad_x))
                ry2 = min(h_img, int(fy2 + pad_y))
                roi = gray[oy:ry2, ox:rx2]
                if roi.size == 0:
                    continue
                target_w = 170.0
                base_s = target_w / max(40.0, float(roi.shape[1]))
                scale_list = [base_s * m for m in (0.76, 1.0, 1.28)]

            cands = []
            for s in scale_list:
                nw = int(round(roi.shape[1] * s))
                nh = int(round(roi.shape[0] * s))
                if nw < csize[0] + cell or nh < csize[1] + cell or nw > 520 or nh > 520:
                    continue
                scaled = cv2.resize(roi, (nw, nh), interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR)
                grid = compute_hog_block_grid(scaled, cell_size=cell)
                if grid.size == 0:
                    continue

                score_maps = [(score_hog_grid_sliding(grid, w, b, csize, cell), False)]
                if w_flip is not None:
                    score_maps.append((score_hog_grid_sliding(grid, w_flip, b, csize, cell), True))

                for smap, is_flipped in score_maps:
                    if smap.size == 0:
                        continue
                    ys, xs = np.where(smap > -0.45)
                    for gy, gx in zip(ys, xs):
                        px1 = int(round(ox + (gx * cell) / s))
                        py1 = int(round(oy + (gy * cell) / s))
                        px2 = int(round(ox + (gx * cell + csize[0]) / s))
                        py2 = int(round(oy + (gy * cell + csize[1]) / s))
                        if all(compute_iou((px1, py1, px2, py2), gb) < max_iou_neg for gb in gt_boxes):
                            cands.append((float(smap[gy, gx]), (px1, py1, px2, py2), is_flipped))

            cands.sort(key=lambda item: item[0], reverse=True)
            picked_boxes: List[Tuple[int, int, int, int]] = []
            h_img, w_img = gray.shape[:2]
            for _, (x1, y1, x2, y2), is_flipped in cands:
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w_img, x2), min(h_img, y2)
                if x2 - x1 < 12 or y2 - y1 < 12:
                    continue
                if any(compute_iou((x1, y1, x2, y2), pb) > 0.45 for pb in picked_boxes):
                    continue
                patch = gray[y1:y2, x1:x2]
                if is_flipped:
                    patch = cv2.flip(patch, 1)
                hard_patches.append((img_idx, patch))
                picked_boxes.append((x1, y1, x2, y2))
                if len(picked_boxes) >= max_per_image:
                    break

        return hard_patches

    def train_from_guard(
        self,
        guard: DatasetGuard,
        config: Optional[TrainingConfig] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> dict:
        cfg = config or TrainingConfig()
        t0 = time.perf_counter()

        def report(pct: float, msg: str) -> None:
            if progress_cb:
                progress_cb(pct, msg)

        from .anatomy_priors import AnatomicalPriorEngine
        from .box_cleaner import AnnotationBoxCleaner

        report(0.02, "Kjører Datavern-vakt (verifiserer at 0 AI-bilder er i treningssettet)...")
        anatomy = AnatomicalPriorEngine()
        cleaner = AnnotationBoxCleaner()
        all_train_imgs = guard.list_train_images()
        ann_data = guard.load_train_annotations().get("images", {})
        auto_discovered_count = 0
        auto_skipped_count = 0
        cleaned_burned_count = 0

        for idx_i, img_path in enumerate(all_train_imgs):
            meta_i = ann_data.get(img_path.name, {})
            if meta_i.get("excluded_from_training"):
                continue
            try:
                guard.assert_training_allowed(img_path, meta_i)
            except Exception:
                continue

            bgr_i = cv2.imread(str(img_path))
            if bgr_i is None:
                continue

            burned_cleaned = False
            if cfg.clean_burned_boxes:
                c_res = cleaner.clean(bgr_i)
                if c_res.had_burned_boxes:
                    bgr_i = c_res.image
                    cv2.imwrite(str(img_path), bgr_i, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    burned_cleaned = True
                    cleaned_burned_count += 1

            has_edited = any(bool(b.get("edited")) for b in meta_i.get("boxes", []))
            need_discover = (cfg.force_re_discover and not has_edited) or burned_cleaned or (not meta_i.get("boxes"))
            if need_discover:
                report(
                    0.03 + 0.06 * (idx_i / max(1, len(all_train_imgs))),
                    f"Rens/Auto-anatomi ({img_path.name})...",
                )
                disc = anatomy.discover_in_image(bgr_i)
                if disc.found and disc.boxes:
                    guard.set_train_boxes(img_path.name, disc.boxes)
                    auto_discovered_count += 1
                else:
                    if cfg.force_re_discover or burned_cleaned:
                        guard.set_train_boxes(img_path.name, [])
                    auto_skipped_count += 1

        valid_pairs, blocked_warnings = guard.validate_all_training_data()
        ann_after = guard.load_train_annotations().get("images", {})
        valid_pairs = [
            (p, b) for p, b in valid_pairs
            if not ann_after.get(p.name, {}).get("excluded_from_training", False)
        ]
        if len(valid_pairs) < 2:
            raise ValueError(
                f"For få godkjente treningsbilder ({len(valid_pairs)}). "
                "Ta minst 2 (anbefalt 12–18) bilder av én person i fane 1 – ingen manuell merking trengs!"
            )

        samples: List[Tuple[np.ndarray, List[dict]]] = []
        sample_strata: List[str] = []
        for img_path, boxes in valid_pairs:
            guard.assert_training_allowed(img_path)
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            gray = to_normalized_gray(bgr, use_clahe=cfg.use_clahe, clahe_clip=cfg.clahe_clip)
            meta_entry = ann_after.get(img_path.name, {})
            hair_diff_i = 0.0
            faces_i = [b["box"] for b in boxes if b.get("label") == "fjes"]
            if faces_i:
                fx1_i, fy1_i, fx2_i, fy2_i = [max(0, int(v)) for v in faces_i[0]]
                fx2_i = min(bgr.shape[1], fx2_i)
                fy2_i = min(bgr.shape[0], fy2_i)
                if fx2_i > fx1_i + 16 and fy2_i > fy1_i + 16:
                    roi_p = cv2.resize(bgr[fy1_i:fy2_i, fx1_i:fx2_i], (96, 112), interpolation=cv2.INTER_AREA)
                    _, _, pinfo_i = anatomy._estimate_profile_direction(roi_p)
                    hair_diff_i = float(pinfo_i.get("h_dif", 0.0))
            st, _ = infer_pose_stratum(
                filename=img_path.name,
                pose_label=str(meta_entry.get("pose", "")),
                boxes=boxes,
                pose_verification=meta_entry.get("pose_verification"),
                hair_diff=hair_diff_i,
            )
            samples.append((gray, boxes))
            sample_strata.append(st)

        if not samples:
            raise ValueError("Kunne ikke lese noen gyldige treningsbilder.")

        # Beregn pose-stratifisering etter grad av rotasjon og balanserte bildevekter
        stratum_counts = {s: sum(1 for st in sample_strata if st == s) for s in POSE_STRATA}
        group_to_stratum = {i: st for i, st in enumerate(sample_strata)}
        img_weights = (
            compute_stratum_sample_weights(sample_strata, power=0.60)
            if cfg.stratified_pose_training
            else np.ones(len(samples), dtype=np.float32)
        )

        st_summary = ", ".join(
            f"{POSE_STRATUM_META[s]['short']}={stratum_counts[s]}" for s in POSE_STRATA if stratum_counts[s] > 0
        )
        report(0.10, f"Lastet {len(samples)} bilder (rotasjonsstrata: {st_summary}). Lærer pose-geometri...")

        self.spatial_priors = self._learn_spatial_priors(samples)
        self.pose_spatial_priors = {}
        self.pose_weights = {}
        self.pose_biases = {}
        self.pose_strata_fallback = {}

        # Lær pose-spesifikke romlige priorer per rotasjonsgrad (inkl. speil-utveksling per vinkelnivå!)
        if cfg.stratified_pose_training:
            for st in ("frontal", "look_up", "look_down"):
                st_samples = [samples[i] for i, s in enumerate(sample_strata) if s == st]
                if len(st_samples) >= 2:
                    self.pose_spatial_priors[st] = self._learn_spatial_priors(st_samples, fallback=self.spatial_priors)

            for left_st, right_st in YAW_MIRROR_PAIRS:
                pair_left_samples: List[Tuple[np.ndarray, List[dict]]] = []
                for i, st in enumerate(sample_strata):
                    if st == left_st:
                        pair_left_samples.append(samples[i])
                    elif st == right_st:
                        g_img, bxs = samples[i]
                        w_i = g_img.shape[1]
                        flipped_bxs = []
                        for b in bxs:
                            bx1, by1, bx2, by2 = b["box"]
                            nb = dict(b)
                            nb["box"] = [w_i - bx2, by1, w_i - bx1, by2]
                            if nb.get("side") == "left":
                                nb["side"] = "right"
                            elif nb.get("side") == "right":
                                nb["side"] = "left"
                            flipped_bxs.append(nb)
                        pair_left_samples.append((cv2.flip(g_img, 1), flipped_bxs))

                if len(pair_left_samples) >= 2:
                    sl_priors = self._learn_spatial_priors(pair_left_samples, fallback=self.spatial_priors)
                    self.pose_spatial_priors[left_st] = sl_priors
                    self.pose_spatial_priors[right_st] = self._mirror_spatial_priors_x(sl_priors)

        self.use_clahe = cfg.use_clahe
        self.clahe_clip = cfg.clahe_clip
        self.weights = {}
        self.biases = {}

        rng = np.random.default_rng(cfg.seed)
        class_reports: Dict[str, dict] = {}
        pose_class_reports: Dict[str, Dict[str, float]] = {s: {} for s in POSE_STRATA}

        for idx, cls_name in enumerate(CLASSES):
            base_pct = 0.14 + (idx / len(CLASSES)) * 0.82
            meta = CLASS_META[cls_name]
            csize = meta["canonical_size"]
            cell = meta["cell_size"]
            allow_hflip = meta["symmetric_flip"]

            pos_feats: List[np.ndarray] = []
            pos_groups: List[int] = []
            pos_imp: List[float] = []
            # Samle også retningsbevarende positive trekk per pose-stratum (uten å blande venstre/høyre speiling)
            stratum_pos_feats: Dict[str, List[np.ndarray]] = {s: [] for s in POSE_STRATA}
            neg_feats: List[np.ndarray] = []
            neg_groups: List[int] = []
            neg_imp: List[float] = []
            raw_box_count = 0

            report(base_pct, f"[{meta['label']}] Genererer pose-stratifiserte augmenteringer...")

            for img_idx, (gray, boxes) in enumerate(samples):
                st = sample_strata[img_idx]
                w_img_imp = float(img_weights[img_idx])
                cls_boxes = [tuple(b["box"]) for b in boxes if b.get("label") == cls_name]
                other_boxes = [tuple(b["box"]) for b in boxes if b.get("label") != cls_name]
                eye_boxes = [tuple(b["box"]) for b in boxes if b.get("label") == "oye"]
                face_boxes = [tuple(b["box"]) for b in boxes if b.get("label") == "fjes"]
                face_cx = None
                fmax = None
                search_roi = None
                if face_boxes:
                    fmax = max(face_boxes, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
                    face_cx = 0.5 * (fmax[0] + fmax[2])
                    if cls_name != "fjes":
                        fw, fh = fmax[2] - fmax[0], fmax[3] - fmax[1]
                        px = int(fw * (0.34 if cls_name == "ore" else 0.15))
                        py = int(fh * 0.15)
                        search_roi = (int(fmax[0] - px), int(fmax[1] - py), int(fmax[2] + px), int(fmax[3] + py))

                # Gi sjeldne hoderetninger (f.eks. look_up / look_down) ekstra augmenteringer så de får et rikt grunnlagsdatasett!
                st_aug_mult = float(np.clip(w_img_imp, 0.85, 2.2)) if cfg.stratified_pose_training else 1.0
                n_aug_box = max(4, int(round(cfg.augments_per_box * st_aug_mult)))

                for box in cls_boxes:
                    raw_box_count += 1
                    force_flip = False
                    if cls_name == "ore" and face_cx is not None:
                        ear_cx = 0.5 * (box[0] + box[2])
                        if ear_cx > face_cx:
                            force_flip = True

                    # For horisontale rotasjonsstrata (20°/45°/75°): generer retningsbevarende patcher,
                    # og utveksle speilvendte kopier til speilpartneren på SAMME rotasjonsgrad!
                    is_side_asym = cfg.stratified_pose_training and is_side_yaw_stratum(st) and (cls_name != "ore")
                    patches = generate_positive_patches(
                        gray=gray,
                        box=box,
                        n_augments=n_aug_box,
                        rng=rng,
                        allow_hflip=(allow_hflip and not is_side_asym),
                        force_flip=force_flip,
                        strong=cfg.strong_augmentation,
                        border_bg_jitter=(cls_name == "fjes"),
                    )
                    for p in patches:
                        feat = extract_patch_hog(p, csize, cell)
                        pos_feats.append(feat)
                        pos_groups.append(img_idx)
                        pos_imp.append(w_img_imp)
                        stratum_pos_feats[st].append(feat)

                        # Speil-utveksling per rotasjonsgrad (V20°<->H20°, V45°<->H45°, V75°<->H75°):
                        if is_side_asym:
                            p_mir = cv2.flip(p, 1)
                            f_mir = extract_patch_hog(p_mir, csize, cell)
                            mir_st = POSE_STRATUM_META[st]["mirror"]
                            pos_feats.append(f_mir)
                            pos_groups.append(img_idx)
                            pos_imp.append(w_img_imp)
                            stratum_pos_feats[mir_st].append(f_mir)
                        elif cfg.stratified_pose_training and cls_name == "ore" and is_side_yaw_stratum(st):
                            mir_st = POSE_STRATUM_META[st]["mirror"]
                            stratum_pos_feats[mir_st].append(feat)

                neg_patches = self._sample_random_negatives(
                    gray=gray,
                    cls_name=cls_name,
                    gt_boxes=cls_boxes,
                    canonical_size=csize,
                    n_samples=cfg.negatives_per_image,
                    rng=rng,
                    other_class_boxes=other_boxes if cls_name != "fjes" else None,
                    face_box=fmax,
                    search_roi=search_roi,
                    eye_boxes=eye_boxes,
                )
                for npatch in neg_patches:
                    neg_feats.append(extract_patch_hog(npatch, csize, cell))
                    neg_groups.append(img_idx)
                    neg_imp.append(w_img_imp)

            if raw_box_count == 0 or not pos_feats:
                report(base_pct + 0.15, f"[{meta['label']}] Ingen annoteringer funnet – hopper over.")
                class_reports[cls_name] = {"trained": False, "raw_boxes": 0}
                continue

            X_pos = np.vstack(pos_feats)
            g_pos = np.array(pos_groups, dtype=np.int32)
            imp_pos = np.array(pos_imp, dtype=np.float32)
            X_neg = np.vstack(neg_feats) if neg_feats else np.zeros((1, X_pos.shape[1]), dtype=np.float32)
            g_neg = np.array(neg_groups, dtype=np.int32) if neg_feats else np.zeros(1, dtype=np.int32)
            imp_neg = np.array(neg_imp, dtype=np.float32) if neg_feats else np.ones(1, dtype=np.float32)

            X_all = np.vstack([X_pos, X_neg])
            y_all = np.concatenate([np.ones(len(X_pos), dtype=np.float32), np.zeros(len(X_neg), dtype=np.float32)])
            g_all = np.concatenate([g_pos, g_neg])
            imp_all = np.concatenate([imp_pos, imp_neg])

            report(base_pct + 0.05, f"[{meta['label']}] Trener global basismodell ({len(X_pos)} pos / {len(X_neg)} neg)...")
            w, b, acc_cur = train_l2_logistic(
                X_all, y_all, l2_reg=cfg.l2_reg, max_iters=180, lr=0.11, sample_importance=imp_all
            )

            hard_count = 0
            if cfg.hard_negative_mining:
                n_rounds = max(1, int(cfg.hnm_rounds))
                for r_idx in range(n_rounds):
                    report(
                        base_pct + 0.08 + 0.03 * r_idx,
                        f"[{meta['label']}] Hard Negative Mining runde {r_idx + 1}/{n_rounds}...",
                    )
                    hard_items = self._mine_hard_negatives(cls_name, w, b, samples, max_per_image=9)
                    if not hard_items:
                        break
                    hard_feats = np.vstack([extract_patch_hog(hp, csize, cell) for _, hp in hard_items])
                    hard_grps = np.array([gi for gi, _ in hard_items], dtype=np.int32)
                    hard_imps = np.array([float(img_weights[gi]) for gi, _ in hard_items], dtype=np.float32)
                    hard_count += len(hard_feats)
                    X_all = np.vstack([X_all, hard_feats])
                    y_all = np.concatenate([y_all, np.zeros(len(hard_feats), dtype=np.float32)])
                    g_all = np.concatenate([g_all, hard_grps])
                    imp_all = np.concatenate([imp_all, hard_imps])
                    w, b, acc_cur = train_l2_logistic(
                        X_all, y_all, l2_reg=cfg.l2_reg, max_iters=200, lr=0.11, w_init=w, b_init=b, sample_importance=imp_all
                    )

            chosen_reg = cfg.l2_reg
            val_bal_acc = -1.0
            platt_a, platt_c = 1.0, 0.0
            if cfg.auto_tune_reg and len(samples) >= 8:
                report(base_pct + 0.14, f"[{meta['label']}] Pose-stratifisert kryssvalidering & kalibrering...")
                chosen_reg, val_bal_acc, platt_a, platt_c = _select_l2_and_calibrate_grouped(
                    X_all, y_all, g_all, group_to_stratum=group_to_stratum, sample_importance=imp_all
                )
                w, b, acc_cur = train_l2_logistic(
                    X_all, y_all, l2_reg=chosen_reg, max_iters=220, lr=0.10, w_init=w, b_init=b, sample_importance=imp_all
                )

            # Lagre ukalibrert basis for hierarkiske pose-eksperter, og kalibrer global (w, b)
            w_base_raw = w.copy()
            b_base_raw = float(b)
            w_cal = (w_base_raw * float(platt_a)).astype(np.float32)
            b_cal = float(b_base_raw * platt_a + platt_c)
            self.weights[cls_name] = w_cal
            self.biases[cls_name] = b_cal

            # --- STRATIFISERTE HIERARKISKE ROTASJONS-EKSPERTER (0°, ±20°, ±45°, ±75°, opp, ned) ---
            if cfg.stratified_pose_training and len(samples) >= 6:
                report(base_pct + 0.18, f"[{meta['label']}] Trener rotasjons-eksperter (0° / 20° / 45° / 75° / opp / ned)...")
                X_neg_all = X_all[y_all <= 0.5]
                if len(X_neg_all) > 1800:
                    neg_stride = max(1, len(X_neg_all) // 1600)
                    X_neg_sub = np.ascontiguousarray(X_neg_all[::neg_stride])
                else:
                    X_neg_sub = X_neg_all

                # Tren frontal, venstre rotasjonsgrader (20°/45°/75°), opp, ned – og speil venstre -> høyre eksakt!
                left_to_right = dict(YAW_MIRROR_PAIRS)
                train_strata_list = ["frontal", "yaw_left_20", "yaw_left_45", "yaw_left_75", "look_up", "look_down"]
                for st in train_strata_list:
                    sp_list = stratum_pos_feats.get(st, [])
                    if len(sp_list) < 12:
                        continue
                    X_sp = np.vstack(sp_list)
                    X_st = np.vstack([X_sp, X_neg_sub])
                    y_st = np.concatenate([np.ones(len(X_sp), dtype=np.float32), np.zeros(len(X_neg_sub), dtype=np.float32)])

                    mir_r = left_to_right.get(st)
                    n_st_imgs = stratum_counts.get(st, 0) + (stratum_counts.get(mir_r, 0) if mir_r else 0)
                    prior_reg = 0.14 if n_st_imgs <= 5 else (0.08 if n_st_imgs <= 14 else 0.05)

                    w_st, b_st, st_acc = train_l2_logistic(
                        X_st,
                        y_st,
                        l2_reg=chosen_reg * 0.5,
                        max_iters=90,
                        lr=0.07,
                        w_init=w_base_raw,
                        b_init=b_base_raw,
                        w_prior=w_base_raw,
                        prior_reg=prior_reg,
                    )
                    w_st_cal = (w_st * float(platt_a)).astype(np.float32)
                    b_st_cal = float(b_st * platt_a + platt_c)
                    if cls_name == "fjes":
                        base_pos_med = float(np.median(X_sp @ w_cal + b_cal))
                        st_pos_med = float(np.median(X_sp @ w_st_cal + b_st_cal))
                        b_st_cal += float(np.clip(base_pos_med - st_pos_med, -1.2, 1.2))

                    self.pose_weights.setdefault(st, {})[cls_name] = w_st_cal
                    self.pose_biases.setdefault(st, {})[cls_name] = b_st_cal
                    pose_class_reports[st][cls_name] = round(st_acc * 100.0, 1)

                    if mir_r:
                        w_sr = (
                            w_st_cal.copy()
                            if cls_name == "ore"
                            else flip_hog_weights_horizontally(w_st_cal, csize, cell)
                        )
                        self.pose_weights.setdefault(mir_r, {})[cls_name] = w_sr
                        self.pose_biases.setdefault(mir_r, {})[cls_name] = b_st_cal
                        pose_class_reports[mir_r][cls_name] = round(st_acc * 100.0, 1)

            class_reports[cls_name] = {
                "trained": True,
                "raw_boxes": raw_box_count,
                "pos_samples": int(len(X_pos)),
                "neg_samples": int(len(X_neg)),
                "hard_negatives": int(hard_count),
                "balanced_acc": round((val_bal_acc if val_bal_acc > 0 else acc_cur) * 100.0, 2),
                "train_balanced_acc": round(acc_cur * 100.0, 2),
                "l2_reg": chosen_reg,
                "platt_scale": round(platt_a, 3),
                "feature_dim": int(w_cal.shape[0]),
            }

        # Bygg nærmeste-stratum fallback-tabell for eventuelle rotasjonsstrata uten treningsdata!
        trained_fjes_st = self.trained_pose_strata()
        self.pose_strata_fallback = {}
        if cfg.stratified_pose_training and trained_fjes_st:
            for st in POSE_STRATA:
                if st not in trained_fjes_st:
                    fb_res = find_nearest_stratum(st, trained_fjes_st, allow_mirror=True)
                    if fb_res is not None:
                        src_st, needs_flip, dist_deg = fb_res
                        self.pose_strata_fallback[st] = {
                            "source": src_st,
                            "mirrored": bool(needs_flip),
                            "angle_diff_deg": round(float(dist_deg), 1),
                        }

        elapsed = time.perf_counter() - t0
        self.metadata = {
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "training_images_used": len(samples),
            "auto_discovered_images": auto_discovered_count,
            "auto_skipped_images": auto_skipped_count,
            "cleaned_burned_images": cleaned_burned_count,
            "ai_images_used": 0,
            "policy_enforced": "single_person_only_no_ai_in_training",
            "blocked_warnings": blocked_warnings,
            "use_clahe": cfg.use_clahe,
            "clahe_clip": cfg.clahe_clip,
            "strong_augmentation": cfg.strong_augmentation,
            "hard_negative_mining": cfg.hard_negative_mining,
            "stratified_pose_training": cfg.stratified_pose_training,
            "pose_strata_counts": stratum_counts,
            "pose_strata_acc": pose_class_reports,
            "pose_strata_fallback": self.pose_strata_fallback,
            "elapsed_sec": round(elapsed, 2),
            "classes": class_reports,
        }
        report(1.0, f"Rotasjons-stratifisert trening fullført på {elapsed:.1f} s! ({st_summary} | 0 AI-bilder)")
        return self.metadata

    def _detect_faces_pyramid(
        self,
        gray: np.ndarray,
        threshold: float = 0.55,
        work_max_width: int = 384,
        scale_step: float = 1.12,
    ) -> List[dict]:
        """Flerskala + flervinkel Fjes-deteksjon (global basis + pose-eksperter på samme FHOG-grid)."""
        if "fjes" not in self.weights:
            return []

        h_orig, w_orig = gray.shape[:2]
        base_scale = min(1.0, work_max_width / float(max(1, w_orig)))
        work_w = max(64, int(round(w_orig * base_scale)))
        work_h = max(64, int(round(h_orig * base_scale)))
        work_img = cv2.resize(gray, (work_w, work_h), interpolation=cv2.INTER_AREA) if base_scale < 1.0 else gray

        meta = CLASS_META["fjes"]
        csize = meta["canonical_size"]
        cell = meta["cell_size"]
        w_vec = self.weights["fjes"]
        b_val = self.biases["fjes"]
        active_strata = self.trained_pose_strata()
        logit_thresh = float(np.log(np.clip(threshold, 1e-4, 1 - 1e-4) / (1.0 - np.clip(threshold, 1e-4, 1 - 1e-4))))

        raw_dets: List[dict] = []
        pyr_scale = 1.0

        while True:
            sw = int(round(work_w / pyr_scale))
            sh = int(round(work_h / pyr_scale))
            if sw < csize[0] + cell or sh < csize[1] + cell:
                break
            scaled = (
                work_img
                if abs(pyr_scale - 1.0) < 1e-3
                else cv2.resize(work_img, (sw, sh), interpolation=cv2.INTER_AREA)
            )
            grid = compute_hog_block_grid(scaled, cell_size=cell)
            if grid.size > 0:
                base_smap = score_hog_grid_sliding(grid, w_vec, b_val, csize, cell)
                if base_smap.size > 0:
                    # Evaluer pose-eksperter på samme ferdigberegnede FHOG-grid (bare ~2 ms ekstra!)
                    view_maps: Dict[str, np.ndarray] = {}
                    if active_strata:
                        max_view = None
                        for st in active_strata:
                            vm = score_hog_grid_sliding(
                                grid, self.pose_weights[st]["fjes"], self.pose_biases[st]["fjes"], csize, cell
                            )
                            view_maps[st] = vm
                            max_view = vm if max_view is None else np.maximum(max_view, vm)
                        eff_smap = np.maximum(base_smap, 0.55 * base_smap + 0.45 * max_view)
                    else:
                        eff_smap = base_smap

                    ys, xs = np.where(eff_smap >= logit_thresh)
                    total_scale = base_scale / pyr_scale
                    for gy, gx in zip(ys, xs):
                        logit = float(eff_smap[gy, gx])
                        x1 = int(round((gx * cell) / total_scale))
                        y1 = int(round((gy * cell) / total_scale))
                        x2 = int(round((gx * cell + csize[0]) / total_scale))
                        y2 = int(round((gy * cell + csize[1]) / total_scale))
                        v_logits = {st: float(vm[gy, gx]) for st, vm in view_maps.items()}
                        raw_dets.append({
                            "label": "fjes",
                            "box": [max(0, x1), max(0, y1), min(w_orig, x2), min(h_orig, y2)],
                            "score": float(sigmoid(np.array(logit))),
                            "logit": logit,
                            "view_logits": v_logits,
                        })
            pyr_scale *= scale_step
            if csize[0] * pyr_scale > work_w * 1.15 or csize[1] * pyr_scale > work_h * 1.18:
                break

        return weighted_box_nms(raw_dets, iou_threshold=0.32, merge_iou=0.45, max_keep=12)

    def _refine_face_box(self, gray: np.ndarray, face_det: dict) -> dict:
        """Lynrask lokal multi-aspekt-raffinering av verifisert fjesboks (pose-tilpasset)."""
        if "fjes" not in self.weights:
            return face_det
        h_img, w_img = gray.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in face_det["box"]]
        bw0, bh0 = max(24.0, x2 - x1), max(30.0, y2 - y1)
        cx0, cy0 = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

        meta = CLASS_META["fjes"]
        csize = meta["canonical_size"]
        cell = meta["cell_size"]
        w_vec = self.weights["fjes"]
        b_val = self.biases["fjes"]

        # Bland med sterkeste pose-ekspert dersom flervinkelmodell er aktiv
        v_logits = face_det.get("view_logits") or {}
        if v_logits:
            best_st = max(v_logits.items(), key=lambda kv: kv[1])[0]
            if best_st in self.pose_weights and "fjes" in self.pose_weights[best_st]:
                w_vec = (0.55 * w_vec + 0.45 * self.pose_weights[best_st]["fjes"]).astype(np.float32)
                b_val = 0.55 * b_val + 0.45 * self.pose_biases[best_st]["fjes"]

        def _eval(cx: float, cy: float, bw: float, bh: float) -> Tuple[float, List[int], Dict[str, float]]:
            bx1 = max(0, int(round(cx - 0.5 * bw)))
            by1 = max(0, int(round(cy - 0.5 * bh)))
            bx2 = min(w_img, int(round(cx + 0.5 * bw)))
            by2 = min(h_img, int(round(cy + 0.5 * bh)))
            if bx2 - bx1 < 20 or by2 - by1 < 24:
                return -1e9, [bx1, by1, bx2, by2], {}
            feat = extract_patch_hog(gray[by1:by2, bx1:bx2], csize, cell)
            vl = {
                st: float(np.dot(self.pose_weights[st]["fjes"], feat) + self.pose_biases[st]["fjes"])
                for st in self.trained_pose_strata()
            }
            return float(np.dot(w_vec, feat) + b_val), [bx1, by1, bx2, by2], vl

        best_logit, best_box, best_vl = _eval(cx0, cy0, bw0, bh0)
        for dy in (-0.05, 0.0, 0.05):
            for dx in (-0.05, 0.0, 0.05):
                if dx == 0.0 and dy == 0.0:
                    continue
                lg, bx, vl = _eval(cx0 + dx * bw0, cy0 + dy * bh0, bw0, bh0)
                if lg > best_logit:
                    best_logit, best_box, best_vl = lg, bx, vl

        cx1 = 0.5 * (best_box[0] + best_box[2])
        cy1 = 0.5 * (best_box[1] + best_box[3])
        bw1 = float(best_box[2] - best_box[0])
        bh1 = float(best_box[3] - best_box[1])
        for dw in (-0.06, 0.0, 0.06):
            for dh in (-0.06, 0.0, 0.08):
                if dw == 0.0 and dh == 0.0:
                    continue
                lg, bx, vl = _eval(cx1, cy1, bw1 * (1.0 + dw), bh1 * (1.0 + dh))
                if lg > best_logit + 0.05:
                    best_logit, best_box, best_vl = lg, bx, vl

        out = dict(face_det)
        out["box"] = best_box
        out["logit"] = best_logit
        if best_vl:
            out["view_logits"] = best_vl
        return out

    def _get_blended_part_weights(
        self,
        cls_name: str,
        pose_stratum: Optional[str],
        pose_conf: float = 0.0,
    ) -> Tuple[np.ndarray, float]:
        """Blander global basisvekt med eksakt eller nærmeste trente rotasjons-ekspert (automatisk fallback)."""
        w_base = self.weights[cls_name]
        b_base = self.biases[cls_name]
        resolved = self.resolve_pose_stratum(pose_stratum, cls_name=cls_name, for_priors=False)
        if resolved is not None:
            src_st, needs_flip, dist_deg = resolved
            w_exp = self.pose_weights[src_st][cls_name]
            b_exp = self.pose_biases[src_st][cls_name]
            if needs_flip and cls_name != "ore":
                meta = CLASS_META[cls_name]
                w_exp = flip_hog_weights_horizontally(w_exp, meta["canonical_size"], meta["cell_size"])
            # Mykere blandingsvekt jo lenger unna nærmeste trente vinkel er
            dist_damp = math.exp(-0.5 * (dist_deg / 38.0) ** 2)
            alpha = float(np.clip((0.20 + 0.35 * pose_conf) * dist_damp, 0.14, 0.50))
            w_mix = ((1.0 - alpha) * w_base + alpha * w_exp).astype(np.float32)
            b_mix = float((1.0 - alpha) * b_base + alpha * b_exp)
            return w_mix, b_mix
        return w_base, b_base

    def _spatial_log_prior(
        self,
        cls_name: str,
        u: float,
        v: float,
        rw: float,
        rh: float,
        side: Optional[str] = None,
        pose_stratum: Optional[str] = None,
    ) -> float:
        prior = None
        resolved = self.resolve_pose_stratum(pose_stratum, cls_name=cls_name, for_priors=True)
        if resolved is not None:
            src_st, needs_flip, _ = resolved
            cand_p = self.pose_spatial_priors[src_st].get(cls_name)
            if cand_p is not None:
                prior = dict(cand_p)
                if needs_flip and not prior.get("symmetric_x") and "u_mean" in prior:
                    prior["u_mean"] = float(1.0 - prior["u_mean"])
        if not prior:
            prior = self.spatial_priors.get(cls_name)
        if not prior:
            return 0.0

        if cls_name == "ore" and side is not None:
            if side == "left" and u > 0.45:
                return -6.0
            if side == "right" and u < 0.55:
                return -6.0

        if prior.get("symmetric_x"):
            du = (abs(u - 0.5) - prior["u_dist_mean"]) / max(0.05, prior["u_dist_std"])
        else:
            du = (u - prior["u_mean"]) / max(0.05, prior["u_std"])
        dv = (v - prior["v_mean"]) / max(0.05, prior["v_std"])
        drw = (rw - prior["rw_mean"]) / max(0.05, prior["rw_std"])
        drh = (rh - prior["rh_mean"]) / max(0.05, prior["rh_std"])

        penalty = -0.5 * (du * du + dv * dv + 0.45 * (drw * drw + drh * drh))
        return float(np.clip(penalty + 0.55, -8.0, 0.55))

    def _detect_parts_in_face(
        self,
        gray: np.ndarray,
        face_box: List[int],
        part_threshold: float = 0.52,
        geom_weight: float = 0.45,
        bgr: Optional[np.ndarray] = None,
        strict_anatomy: bool = True,
        view_logits: Optional[Dict[str, float]] = None,
    ) -> List[dict]:
        """Finner Øyne, Nese og Ører med felles rask 6x6 FHOG-pyramide og pose-stratifisert Pictorial Structure."""
        h_img, w_img = gray.shape[:2]
        fx1, fy1, fx2, fy2 = face_box
        fw = max(16.0, float(fx2 - fx1))
        fh = max(16.0, float(fy2 - fy1))

        pad_x = int(round(fw * 0.30))
        pad_y = int(round(fh * 0.14))
        rx1 = max(0, fx1 - pad_x)
        ry1 = max(0, fy1 - pad_y)
        rx2 = min(w_img, fx2 + pad_x)
        ry2 = min(h_img, fy2 + pad_y)
        roi = gray[ry1:ry2, rx1:rx2]
        if roi.size == 0:
            return []

        # Bygg FELLES 6x6 FHOG-pyramide ÉN gang på tvers av Øye, Nese og Øre (~4-5x raskere inferens!)
        part_cell = 6
        base_s = 172.0 / fw
        shared_grids: List[Tuple[float, np.ndarray]] = []
        for mult in (0.62, 0.76, 0.92, 1.12, 1.36):
            s = base_s * mult
            sw = int(round(roi.shape[1] * s))
            sh = int(round(roi.shape[0] * s))
            # Begrens arbeids-ROI til maks 285px per side (bevarer full 6x6-detalj for øye/nese/øre)
            if max(sw, sh) > 285:
                cap = 285.0 / float(max(sw, sh))
                s *= cap
                sw = int(round(roi.shape[1] * s))
                sh = int(round(roi.shape[0] * s))
            if sw < 54 or sh < 54:
                continue
            if any(abs(s - prev_s) / max(1e-4, prev_s) < 0.06 for prev_s, _ in shared_grids):
                continue
            interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
            scaled = cv2.resize(roi, (sw, sh), interpolation=interp)
            grid = compute_hog_block_grid(scaled, cell_size=part_cell)
            if grid.size > 0:
                shared_grids.append((s, grid))

        if not shared_grids:
            return []

        # Initialt pose-hint fra flervinkel Fjes-eksperter
        active_pose: Optional[str] = None
        active_pose_conf: float = 0.0
        if view_logits:
            active_pose, active_pose_conf, _ = classify_detected_pose(face_box, [], view_logits=view_logits)

        skin_prob = None
        profile_dir = "frontal"
        hair_diff = 0.0
        pinfo: Dict[str, float] = {}
        if strict_anatomy and bgr is not None and fx2 > fx1 + 16 and fy2 > fy1 + 16:
            from .anatomy_priors import AnatomicalPriorEngine

            f_small = cv2.resize(bgr[max(0, fy1) : min(h_img, fy2), max(0, fx1) : min(w_img, fx2)], (96, 112), interpolation=cv2.INTER_AREA)
            skin_prob = AnatomicalPriorEngine._compute_face_skin_prob(f_small)
            profile_dir, _, pinfo = AnatomicalPriorEngine._estimate_profile_direction(f_small)
            hair_diff = float(pinfo.get("h_dif", 0.0))
            # Hvis flervinkel Fjes-eksperten allerede indikerer 45–75° profil OG bakhodehåret bekrefter siden
            if profile_dir == "frontal" and active_pose in ("yaw_left_45", "yaw_left_75") and pinfo.get("hr_r", 0.0) >= 0.62 and hair_diff >= 0.18:
                profile_dir = "profile_left"
            elif profile_dir == "frontal" and active_pose in ("yaw_right_45", "yaw_right_75") and pinfo.get("hr_l", 0.0) >= 0.62 and hair_diff <= -0.18:
                profile_dir = "profile_right"

            if profile_dir == "profile_left" and active_pose not in ("yaw_left_45", "yaw_left_75"):
                active_pose = "yaw_left_75" if hair_diff >= 0.50 else "yaw_left_45"
                active_pose_conf = max(active_pose_conf, 0.72)
            elif profile_dir == "profile_right" and active_pose not in ("yaw_right_45", "yaw_right_75"):
                active_pose = "yaw_right_75" if hair_diff <= -0.50 else "yaw_right_45"
                active_pose_conf = max(active_pose_conf, 0.72)

        part_results: List[dict] = []
        eye_anchor: Optional[Dict[str, float]] = None
        nose_anchor: Optional[Dict[str, float]] = None

        for cls_name in ("oye", "nese", "ore"):
            if cls_name not in self.weights:
                continue

            meta = CLASS_META[cls_name]
            csize = meta["canonical_size"]
            cell = meta["cell_size"]
            w_vec, b_val = self._get_blended_part_weights(cls_name, active_pose, active_pose_conf)
            w_flip = flip_hog_weights_horizontally(w_vec, csize, cell) if cls_name == "ore" else None
            cands: List[dict] = []

            for s, grid in shared_grids:
                variants = [(score_hog_grid_sliding(grid, w_vec, b_val, csize, cell), "left" if cls_name == "ore" else None)]
                if w_flip is not None:
                    variants.append((score_hog_grid_sliding(grid, w_flip, b_val, csize, cell), "right"))

                for smap, side in variants:
                    if smap.size == 0:
                        continue
                    ys, xs = np.where(smap >= -1.4)
                    for gy, gx in zip(ys, xs):
                        app_logit = float(smap[gy, gx])
                        px1 = rx1 + (gx * cell) / s
                        py1 = ry1 + (gy * cell) / s
                        px2 = rx1 + (gx * cell + csize[0]) / s
                        py2 = ry1 + (gy * cell + csize[1]) / s

                        u = (0.5 * (px1 + px2) - fx1) / fw
                        v = (0.5 * (py1 + py2) - fy1) / fh
                        rw = (px2 - px1) / fw
                        rh = (py2 - py1) / fh

                        # Strenge anatomiske søkesoner per del (tilpasset både front, opp/ned og skarpe sideprofiler!)
                        if cls_name == "oye":
                            v_lo_e = 0.19 if active_pose == "look_up" else 0.23
                            v_hi_e = 0.64 if active_pose == "look_down" else 0.59
                            if not (v_lo_e <= v <= v_hi_e):
                                continue
                            if profile_dir == "profile_left" and not (0.04 <= u <= 0.58):
                                continue
                            elif profile_dir == "profile_right" and not (0.42 <= u <= 0.96):
                                continue
                            elif profile_dir == "frontal" and not (0.08 <= u <= 0.92):
                                continue
                            if skin_prob is not None and v < 0.34:
                                sx_a = max(0, int(round((u - 0.10) * 96)))
                                sx_b = min(96, int(round((u + 0.10) * 96)) + 1)
                                sy_up1 = max(0, int(round((v - 0.14) * 112)))
                                sy_up2 = max(sy_up1 + 1, int(round((v - 0.03) * 112)))
                                if float(np.percentile(skin_prob[sy_up1:sy_up2, sx_a:sx_b], 75)) < 0.18:
                                    app_logit -= 2.4
                        elif cls_name == "nese":
                            if not (0.34 <= v <= 0.80):
                                continue
                            if profile_dir == "profile_left" and not (0.03 <= u <= 0.54):
                                continue
                            elif profile_dir == "profile_right" and not (0.46 <= u <= 0.97):
                                continue
                            elif profile_dir == "frontal" and not (0.20 <= u <= 0.80):
                                continue
                        elif cls_name == "ore":
                            max_ore_rw = max(0.22, float(self.spatial_priors.get("ore", {}).get("rw_mean", 0.15)) * 1.45)
                            if not (0.28 <= v <= 0.74 and rw <= max_ore_rw):
                                continue
                            if profile_dir == "profile_left":
                                if side == "left" or not (0.64 <= u <= 1.16):
                                    continue
                            elif profile_dir == "profile_right":
                                if side == "right" or not (-0.16 <= u <= 0.36):
                                    continue
                            else:
                                if side == "left" and not (-0.18 <= u <= 0.12):
                                    continue
                                if side == "right" and not (0.88 <= u <= 1.18):
                                    continue

                        g_prior = (
                            self._spatial_log_prior(cls_name, u, v, rw, rh, side=side, pose_stratum=active_pose)
                            if geom_weight > 0
                            else 0.0
                        )

                        ps_bonus = 0.0
                        if cls_name == "nese" and eye_anchor is not None and geom_weight > 0:
                            em_u = eye_anchor["mid_u"]
                            em_v = eye_anchor["mid_v"]
                            esep = eye_anchor["sep_u"]
                            if eye_anchor.get("single_eye") and profile_dir == "profile_left":
                                # I 1-øyes venstreprofil MÅ nesen ligge FORAN (til venstre for) øyet og rett under – aldri på kinn/hake!
                                if u > em_u + 0.04 or v > em_v + 0.28 or v < em_v + 0.03:
                                    continue
                                target_nu = max(0.08, em_u - 0.11)
                                du_n = (u - target_nu) / 0.10
                                dv_n = (v - (em_v + 0.145)) / 0.08
                                ps_bonus = float(np.clip(-0.5 * (du_n * du_n + dv_n * dv_n) + 0.55, -5.0, 0.55))
                            elif eye_anchor.get("single_eye") and profile_dir == "profile_right":
                                # I 1-øyes høyreprofil MÅ nesen ligge FORAN (til høyre for) øyet og rett under!
                                if u < em_u - 0.04 or v > em_v + 0.28 or v < em_v + 0.03:
                                    continue
                                target_nu = min(0.92, em_u + 0.11)
                                du_n = (u - target_nu) / 0.10
                                dv_n = (v - (em_v + 0.145)) / 0.08
                                ps_bonus = float(np.clip(-0.5 * (du_n * du_n + dv_n * dv_n) + 0.55, -5.0, 0.55))
                            else:
                                if v > em_v + 0.30:
                                    continue
                                du_n = (u - em_u) / 0.09
                                dv_n = (v - (em_v + 0.165)) / 0.085
                                top_v = (py1 - fy1) / fh
                                top_pen = -2.5 * max(0.0, (em_v - 0.06) - top_v)
                                exp_rw = float(np.clip(esep * 0.62, 0.17, 0.30))
                                drw_n = (rw - exp_rw) / 0.09
                                ps_bonus = float(np.clip(-0.5 * (du_n * du_n + dv_n * dv_n + 0.35 * drw_n * drw_n) + 0.45 + top_pen, -5.0, 0.45))

                        elif cls_name == "ore" and eye_anchor is not None and geom_weight > 0:
                            if profile_dir == "frontal":
                                # Øre MÅ ligge på utsiden av ytre øyekrok
                                if side == "left" and (0.5 * (px1 + px2) > eye_anchor["left_x1"] + 0.02 * fw):
                                    continue
                                if side == "right" and (0.5 * (px1 + px2) < eye_anchor["right_x2"] - 0.02 * fw):
                                    continue

                                # 3D-projektiv hodevinkel-sjekk: bortvendt øre på skrå vinkel er skjult bak kinnet!
                                em_u = eye_anchor["mid_u"]
                                lm = eye_anchor["left_margin"]
                                rm = eye_anchor["right_margin"]
                                if side == "left" and (
                                    em_u < 0.43
                                    or lm < 0.082
                                    or (lm < 0.115 and rm > lm * 1.75)
                                ):
                                    ps_bonus -= 3.2
                                if side == "right" and (
                                    em_u > 0.57
                                    or rm < 0.082
                                    or (rm < 0.115 and lm > rm * 1.75)
                                ):
                                    ps_bonus -= 3.2

                            # Topp av øre = øyesenter, bunn av øre = nesebunn (+0.03)
                            target_v = (
                                0.5 * (eye_anchor["mid_v"] + nose_anchor["bot_v"]) + 0.03
                                if nose_anchor is not None
                                else (eye_anchor["mid_v"] + 0.14)
                            )
                            dv_e = (v - target_v) / 0.095
                            top_ear_v = (py1 - fy1) / fh
                            # Straff hvis øreboksen klatrer over øyelinjen (opp på tinninghår!)
                            high_pen = -3.0 * max(0.0, (eye_anchor["mid_v"] - 0.06) - top_ear_v)
                            ps_bonus += float(np.clip(-0.55 * dv_e * dv_e + 0.30 + high_pen, -4.5, 0.30))

                        comb_logit = app_logit + geom_weight * (g_prior + 0.90 * ps_bonus)
                        prob = float(sigmoid(np.array(comb_logit)))
                        if prob >= part_threshold:
                            cands.append({
                                "label": cls_name,
                                "box": [
                                    int(max(0, round(px1))),
                                    int(max(0, round(py1))),
                                    int(min(w_img, round(px2))),
                                    int(min(h_img, round(py2))),
                                ],
                                "score": prob,
                                "logit": comb_logit,
                                "app_score": float(sigmoid(np.array(app_logit))),
                                "side": side,
                            })

            if cls_name == "oye":
                face_mid_x = 0.5 * (fx1 + fx2)
                left_cands = [c for c in cands if 0.5 * (c["box"][0] + c["box"][2]) <= face_mid_x]
                right_cands = [c for c in cands if 0.5 * (c["box"][0] + c["box"][2]) > face_mid_x]
                kept_l = weighted_box_nms(left_cands, iou_threshold=0.28, merge_iou=0.40, max_keep=3)
                kept_r = weighted_box_nms(right_cands, iou_threshold=0.28, merge_iou=0.40, max_keep=3)

                # Varsom iris-sentrering innenfor øyeboksen (hindrer oppover-drift mot øyenbryn)
                for ec in kept_l + kept_r:
                    ex1, ey1, ex2, ey2 = ec["box"]
                    eh_px = ey2 - ey1
                    ew_px = ex2 - ex1
                    if eh_px >= 12 and ew_px >= 16:
                        # Søk i nedre/midtre 65% av boksen etter mørkeste iris-rad
                        sub_e = gray[ey1 + eh_px // 5 : min(h_img, ey2 + eh_px // 6), ex1 + ew_px // 4 : ex2 - ew_px // 4]
                        if sub_e.size > 16:
                            row_min = np.percentile(sub_e, 15, axis=1)
                            best_ry = int(np.argmin(row_min))
                            iris_y = (ey1 + eh_px // 5) + best_ry
                            cur_cy = 0.5 * (ey1 + ey2)
                            shift_y = int(round(np.clip((iris_y - cur_cy) * 0.45, -eh_px * 0.14, eh_px * 0.18)))
                            if abs(shift_y) >= 1 and 0 <= ey1 + shift_y and ey2 + shift_y <= h_img:
                                ec["box"] = [ex1, ey1 + shift_y, ex2, ey2 + shift_y]

                if kept_l and kept_r:
                    best_pair = None
                    best_ps = -1e9
                    for le in kept_l:
                        lcx = 0.5 * (le["box"][0] + le["box"][2])
                        lcy = 0.5 * (le["box"][1] + le["box"][3])
                        for re in kept_r:
                            rcx = 0.5 * (re["box"][0] + re["box"][2])
                            rcy = 0.5 * (re["box"][1] + re["box"][3])
                            dx_u = (rcx - lcx) / fw
                            dy_v = abs(rcy - lcy) / fh
                            if dx_u < 0.20 or dx_u > 0.62 or dy_v > 0.16:
                                continue
                            lp = gray[le["box"][1] : le["box"][3], le["box"][0] : le["box"][2]]
                            rp = gray[re["box"][1] : re["box"][3], re["box"][0] : re["box"][2]]
                            corr_b = 0.0
                            if lp.size > 20 and rp.size > 20:
                                rp_f = cv2.flip(cv2.resize(rp, (lp.shape[1], lp.shape[0])), 1).astype(np.float32)
                                lp_f = lp.astype(np.float32)
                                denom = float(np.std(lp_f) * np.std(rp_f)) + 1e-5
                                if denom > 15.0:
                                    corr_b = float(np.clip(np.mean((lp_f - np.mean(lp_f)) * (rp_f - np.mean(rp_f))) / denom, -0.3, 1.0))
                            pair_s = le["score"] + re["score"] - 2.2 * dy_v - 0.8 * abs(dx_u - 0.39) + 0.25 * corr_b
                            if pair_s > best_ps:
                                best_ps = pair_s
                                best_pair = (le, re)
                    if best_pair is not None:
                        le, re = best_pair
                        lcx = 0.5 * (le["box"][0] + le["box"][2])
                        rcx = 0.5 * (re["box"][0] + re["box"][2])
                        lcy = 0.5 * (le["box"][1] + le["box"][3])
                        rcy = 0.5 * (re["box"][1] + re["box"][3])
                        eye_anchor = {
                            "mid_u": (0.5 * (lcx + rcx) - fx1) / fw,
                            "mid_v": (0.5 * (lcy + rcy) - fy1) / fh,
                            "sep_u": (rcx - lcx) / fw,
                            "single_eye": False,
                            "left_x1": float(le["box"][0]),
                            "right_x2": float(re["box"][2]),
                            "left_margin": max(0.0, (le["box"][0] - fx1) / fw),
                            "right_margin": max(0.0, (fx2 - re["box"][2]) / fw),
                        }
                        # Oppdater aktiv rotasjonsgrad fra de faktiske øyeposisjonene før Nese & Øre!
                        active_pose, active_pose_conf, _ = classify_detected_pose(
                            face_box, [le, re], view_logits=view_logits, hair_diff=hair_diff
                        )
                elif kept_l or kept_r:
                    # 1-øyes anker for sterke 60–90° sideprofiler (hindrer at Nese sklir til kinn/hake og ankrer Øre!)
                    e0 = max(kept_l + kept_r, key=lambda d: d["score"])
                    e0_cx = 0.5 * (e0["box"][0] + e0["box"][2])
                    e0_cy = 0.5 * (e0["box"][1] + e0["box"][3])
                    eye_anchor = {
                        "mid_u": (e0_cx - fx1) / fw,
                        "mid_v": (e0_cy - fy1) / fh,
                        "sep_u": 0.34,
                        "single_eye": True,
                        "left_x1": float(e0["box"][0]),
                        "right_x2": float(e0["box"][2]),
                        "left_margin": max(0.0, (e0["box"][0] - fx1) / fw),
                        "right_margin": max(0.0, (fx2 - e0["box"][2]) / fw),
                    }
                    active_pose, active_pose_conf, _ = classify_detected_pose(
                        face_box, [e0], view_logits=view_logits, hair_diff=hair_diff
                    )
                part_results.extend(kept_l + kept_r)

            elif cls_name == "nese":
                kept_n = weighted_box_nms(cands, iou_threshold=0.28, merge_iou=0.40, max_keep=3)
                if kept_n:
                    top_n = kept_n[0]
                    nose_anchor = {
                        "bot_v": (top_n["box"][3] - fy1) / fh,
                        "mid_u": (0.5 * (top_n["box"][0] + top_n["box"][2]) - fx1) / fw,
                    }
                part_results.extend(kept_n)

            else:  # ore
                face_mid_x = 0.5 * (fx1 + fx2)
                left_cands = [c for c in cands if 0.5 * (c["box"][0] + c["box"][2]) <= face_mid_x]
                right_cands = [c for c in cands if 0.5 * (c["box"][0] + c["box"][2]) > face_mid_x]
                kept_l = weighted_box_nms(left_cands, iou_threshold=0.28, merge_iou=0.40, max_keep=2)
                kept_r = weighted_box_nms(right_cands, iou_threshold=0.28, merge_iou=0.40, max_keep=2)
                part_results.extend(kept_l + kept_r)

        return part_results

    @staticmethod
    def _align_face_box_with_parts(
        face_box: List[int],
        parts: List[dict],
        img_w: int,
        img_h: int,
    ) -> List[int]:
        """Skånsom del-veiledet sluttjustering av Fjes-boksen hvis haken ble litt kuttet eller pannen for høy."""
        eyes = [p for p in parts if p["label"] == "oye"]
        noses = [p for p in parts if p["label"] == "nese"]
        if len(eyes) < 2:
            return face_box

        eyes_sorted = sorted(eyes, key=lambda d: 0.5 * (d["box"][0] + d["box"][2]))
        lcx = 0.5 * (eyes_sorted[0]["box"][0] + eyes_sorted[0]["box"][2])
        rcx = 0.5 * (eyes_sorted[1]["box"][0] + eyes_sorted[1]["box"][2])
        eye_y = 0.5 * (
            0.5 * (eyes_sorted[0]["box"][1] + eyes_sorted[0]["box"][3])
            + 0.5 * (eyes_sorted[1]["box"][1] + eyes_sorted[1]["box"][3])
        )
        eye_sep = rcx - lcx
        if eye_sep < 12.0:
            return face_box

        fx1, fy1, fx2, fy2 = [float(v) for v in face_box]
        fh = max(16.0, fy2 - fy1)
        est_fh = eye_sep * 3.05
        if noses:
            nose_bot = float(noses[0]["box"][3])
            if nose_bot > eye_y + 8.0:
                est_fh = 0.5 * est_fh + 0.5 * ((nose_bot - eye_y) * 3.85)

        est_y1 = max(0.0, eye_y - est_fh * 0.42)
        est_y2 = min(float(img_h), eye_y + est_fh * 0.60)
        ny1 = fy1
        ny2 = fy2
        if est_y2 > fy2 + fh * 0.08:
            ny2 = min(float(img_h), 0.55 * fy2 + 0.45 * est_y2)
        if fy1 < est_y1 - fh * 0.14:
            ny1 = max(0.0, 0.60 * fy1 + 0.40 * est_y1)
        return [int(round(fx1)), int(round(ny1)), int(round(fx2)), int(round(ny2))]

    def detect(
        self,
        bgr: np.ndarray,
        face_threshold: float = 0.55,
        part_threshold: float = 0.52,
        geom_weight: float = 0.45,
        use_clahe: Optional[bool] = None,
        clahe_clip: Optional[float] = None,
        work_max_width: int = 384,
        strict_anatomy: bool = True,
        max_faces: int = 1,
        auto_clean_boxes: bool = False,
    ) -> List[dict]:
        if not self.is_trained or bgr is None or bgr.size == 0:
            return []

        if auto_clean_boxes:
            from .box_cleaner import AnnotationBoxCleaner

            bgr = AnnotationBoxCleaner().clean(bgr).image

        do_clahe = self.use_clahe if use_clahe is None else use_clahe
        clip = self.clahe_clip if clahe_clip is None else clahe_clip
        gray = to_normalized_gray(bgr, use_clahe=do_clahe, clahe_clip=clip)
        h_img, w_img = gray.shape[:2]

        from .anatomy_priors import AnatomicalPriorEngine, enforce_human_anatomy_limits

        anatomy = AnatomicalPriorEngine()
        raw_faces = self._detect_faces_pyramid(
            gray,
            threshold=face_threshold,
            work_max_width=work_max_width,
        )
        verified_faces = anatomy.verify_faces(
            bgr,
            raw_faces,
            strict_face_check=strict_anatomy,
            max_faces=max_faces,
        )
        if not verified_faces:
            return []

        all_dets: List[dict] = []
        for fi, vf in enumerate(verified_faces):
            vf_ref = self._refine_face_box(gray, vf)
            raw_parts = self._detect_parts_in_face(
                gray,
                face_box=vf_ref["box"],
                part_threshold=part_threshold,
                geom_weight=geom_weight,
                bgr=bgr,
                strict_anatomy=strict_anatomy,
                view_logits=vf_ref.get("view_logits"),
            )
            for p in raw_parts:
                p["face_id"] = fi
            verified_single = anatomy.verify_detections(
                bgr,
                [vf_ref] + raw_parts,
                strict_face_check=strict_anatomy,
                max_faces=1,
            )
            f_entry = [d for d in verified_single if d["label"] == "fjes"]
            p_entries = [d for d in verified_single if d["label"] != "fjes"]
            if f_entry:
                p_dir = "frontal"
                hair_diff_f = 0.0
                if strict_anatomy:
                    ex1, ey1, ex2, ey2 = [max(0, int(v)) for v in f_entry[0]["box"]]
                    ex2, ey2 = min(w_img, ex2), min(h_img, ey2)
                    if ex2 > ex1 + 16 and ey2 > ey1 + 16:
                        p_dir, _, pinfo_f = anatomy._estimate_profile_direction(
                            cv2.resize(bgr[ey1:ey2, ex1:ex2], (96, 112), interpolation=cv2.INTER_AREA)
                        )
                        hair_diff_f = float(pinfo_f.get("h_dif", 0.0))
                enforced_p = enforce_human_anatomy_limits(f_entry[0]["box"], p_entries, profile_dir=p_dir)
                # Klassifiser rotasjonsgrad FØR vertikal justering (bevarer ekte pitch-signal for opp/ned!)
                cues_f = compute_geometry_pose_cues(vf_ref["box"], enforced_p, hair_diff=hair_diff_f)
                pose_s, pose_c, pose_probs = classify_detected_pose(
                    vf_ref["box"], enforced_p, view_logits=vf_ref.get("view_logits"), hair_diff=hair_diff_f
                )
                n_vis_eyes = sum(1 for ep in enforced_p if ep["label"] == "oye")
                if p_dir == "profile_left" and pose_s not in ("yaw_left_45", "yaw_left_75"):
                    pose_s = "yaw_left_75" if n_vis_eyes <= 1 else "yaw_left_45"
                    pose_c = max(pose_c, 0.78)
                elif p_dir == "profile_right" and pose_s not in ("yaw_right_45", "yaw_right_75"):
                    pose_s = "yaw_right_75" if n_vis_eyes <= 1 else "yaw_right_45"
                    pose_c = max(pose_c, 0.78)
                if p_dir == "frontal" and not is_strong_profile_stratum(pose_s):
                    f_entry[0]["box"] = self._align_face_box_with_parts(f_entry[0]["box"], enforced_p, w_img, h_img)
                f_entry[0]["pose_stratum"] = pose_s
                f_entry[0]["pose_label"] = POSE_STRATUM_META[pose_s]["label"]
                f_entry[0]["yaw_deg"] = cues_f["yaw_deg"]
                f_entry[0]["pitch_deg"] = cues_f["pitch_deg"]
                f_entry[0]["pose_confidence"] = round(pose_c, 3)
                f_entry[0]["pose_probs"] = pose_probs
                if pose_s in self.pose_strata_fallback:
                    f_entry[0]["pose_fallback_source"] = self.pose_strata_fallback[pose_s]["source"]
                f_entry[0]["face_id"] = fi
                for ep in enforced_p:
                    ep["face_id"] = fi
                all_dets.append(f_entry[0])
                all_dets.extend(enforced_p)

        return all_dets

    def save(self, model_path: Path) -> Path:
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {}
        for c, w in self.weights.items():
            payload[f"w_{c}"] = w.astype(np.float32)
            payload[f"b_{c}"] = np.array([self.biases[c]], dtype=np.float32)
        for st, cls_map in self.pose_weights.items():
            for c, w in cls_map.items():
                payload[f"w_{c}__{st}"] = w.astype(np.float32)
                payload[f"b_{c}__{st}"] = np.array([self.pose_biases[st][c]], dtype=np.float32)
        payload["meta_json"] = np.array(
            json.dumps(
                {
                    "use_clahe": self.use_clahe,
                    "clahe_clip": self.clahe_clip,
                    "spatial_priors": self.spatial_priors,
                    "pose_spatial_priors": self.pose_spatial_priors,
                    "pose_strata_fallback": self.pose_strata_fallback,
                    "metadata": self.metadata,
                },
                ensure_ascii=False,
            )
        )
        np.savez_compressed(model_path, **payload)
        return model_path

    def load(self, model_path: Path) -> dict:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Fant ikke modellfil: {model_path}")
        data = np.load(model_path, allow_pickle=False)
        self.weights = {}
        self.biases = {}
        self.pose_weights = {}
        self.pose_biases = {}
        load_strata = list(POSE_STRATA) + ["side_left", "side_right"]
        for c in CLASSES:
            wk, bk = f"w_{c}", f"b_{c}"
            if wk in data and bk in data:
                self.weights[c] = data[wk].astype(np.float32)
                self.biases[c] = float(data[bk][0])
            for raw_st in load_strata:
                swk, sbk = f"w_{c}__{raw_st}", f"b_{c}__{raw_st}"
                if swk in data and sbk in data:
                    st = normalize_stratum_name(raw_st)
                    self.pose_weights.setdefault(st, {})[c] = data[swk].astype(np.float32)
                    self.pose_biases.setdefault(st, {})[c] = float(data[sbk][0])
        meta_obj = json.loads(str(data["meta_json"]))
        self.use_clahe = bool(meta_obj.get("use_clahe", True))
        self.clahe_clip = float(meta_obj.get("clahe_clip", 2.6))
        self.spatial_priors = meta_obj.get("spatial_priors", {})
        raw_psp = meta_obj.get("pose_spatial_priors", {})
        self.pose_spatial_priors = {normalize_stratum_name(k): v for k, v in raw_psp.items()}
        self.pose_strata_fallback = meta_obj.get("pose_strata_fallback", {})
        self.metadata = meta_obj.get("metadata", {})
        return self.metadata
