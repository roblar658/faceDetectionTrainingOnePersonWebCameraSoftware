"""Evaluering og kontrast-stresstest på verifiseringsbilder (AI / andre personer)."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from .config import CLASSES
from .detector import SinglePersonFaceDetector, compute_iou
from .preprocessing import simulate_lighting_conditions


def evaluate_predictions(
    predictions: List[dict],
    ground_truth: List[dict],
    iou_threshold: float = 0.35,
) -> Dict[str, dict]:
    """Beregner TP, FP, FN, Precision, Recall, F1 og snitt-IoU per klasse."""
    report: Dict[str, dict] = {}
    for cls in CLASSES:
        preds_c = sorted([p for p in predictions if p["label"] == cls], key=lambda d: d["score"], reverse=True)
        gts_c = [g for g in ground_truth if g["label"] == cls]
        matched_gt = set()
        tp = 0
        ious: List[float] = []

        for p in preds_c:
            best_iou = 0.0
            best_idx = -1
            for i, g in enumerate(gts_c):
                if i in matched_gt:
                    continue
                iou = compute_iou(tuple(p["box"]), tuple(g["box"]))
                if iou > best_iou:
                    best_iou = iou
                    best_idx = i
            if best_iou >= iou_threshold and best_idx >= 0:
                matched_gt.add(best_idx)
                tp += 1
                ious.append(best_iou)

        fp = len(preds_c) - tp
        fn = len(gts_c) - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        mean_iou = float(np.mean(ious)) if ious else 0.0

        report[cls] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "gt_count": len(gts_c),
            "pred_count": len(preds_c),
            "precision": round(prec * 100.0, 1),
            "recall": round(rec * 100.0, 1),
            "f1": round(f1 * 100.0, 1),
            "mean_iou": round(mean_iou, 3),
        }
    return report


def run_contrast_stress_test(
    detector: SinglePersonFaceDetector,
    bgr: np.ndarray,
    face_threshold: float = 0.55,
    part_threshold: float = 0.52,
    geom_weight: float = 0.45,
) -> List[dict]:
    """Tester detektoren på 5 lys-/kontrastforhold med og uten Auto-CLAHE."""
    variants = simulate_lighting_conditions(bgr)
    rows: List[dict] = []

    for cond_name, img in variants.items():
        for use_clahe in (False, True):
            dets = detector.detect(
                img,
                face_threshold=face_threshold,
                part_threshold=part_threshold,
                geom_weight=geom_weight,
                use_clahe=use_clahe,
            )
            counts = {c: 0 for c in CLASSES}
            scores = []
            for d in dets:
                counts[d["label"]] += 1
                scores.append(d["score"])
            rows.append({
                "condition": cond_name,
                "clahe": "PÅ" if use_clahe else "AV",
                "fjes": counts["fjes"],
                "oye": counts["oye"],
                "nese": counts["nese"],
                "ore": counts["ore"],
                "avg_conf": round(float(np.mean(scores)) * 100.0, 1) if scores else 0.0,
            })
    return rows
