"""En-persons trenbar ansikts- og delsdetektor (Fjes, Øyne, Nese, Øre)."""

from __future__ import annotations

import json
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


def train_l2_logistic(
    X: np.ndarray,
    y: np.ndarray,
    l2_reg: float = 0.08,
    max_iters: int = 240,
    lr: float = 0.12,
) -> Tuple[np.ndarray, float, float]:
    """Trener balansert L2-regularisert logistisk regresjon med Adam (ren NumPy)."""
    n, d = X.shape
    X = X.astype(np.float32, copy=False)
    y = y.astype(np.float32, copy=False)

    n_pos = max(1.0, float(np.sum(y > 0.5)))
    n_neg = max(1.0, float(np.sum(y <= 0.5)))
    sample_w = np.where(y > 0.5, 0.5 / n_pos, 0.5 / n_neg).astype(np.float32)

    w = np.zeros(d, dtype=np.float32)
    b = 0.0
    m_w = np.zeros(d, dtype=np.float32)
    v_w = np.zeros(d, dtype=np.float32)
    m_b = 0.0
    v_b = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for t in range(1, max_iters + 1):
        logits = X @ w + b
        probs = sigmoid(logits)
        err = (probs - y) * sample_w

        grad_w = (X.T @ err) + (l2_reg * w)
        grad_b = float(np.sum(err))

        m_w = beta1 * m_w + (1.0 - beta1) * grad_w
        v_w = beta2 * v_w + (1.0 - beta2) * (grad_w * grad_w)
        m_b = beta1 * m_b + (1.0 - beta1) * grad_b
        v_b = beta2 * v_b + (1.0 - beta2) * (grad_b * grad_b)

        m_w_hat = m_w / (1.0 - beta1 ** t)
        v_w_hat = v_w / (1.0 - beta2 ** t)
        m_b_hat = m_b / (1.0 - beta1 ** t)
        v_b_hat = v_b / (1.0 - beta2 ** t)

        w -= lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
        b -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)

    preds = sigmoid(X @ w + b) >= 0.5
    pos_acc = float(np.mean(preds[y > 0.5])) if np.any(y > 0.5) else 0.0
    neg_acc = float(np.mean(~preds[y <= 0.5])) if np.any(y <= 0.5) else 0.0
    bal_acc = 0.5 * (pos_acc + neg_acc)
    return w.astype(np.float32), float(b), bal_acc


@dataclass
class TrainingConfig:
    strong_augmentation: bool = True
    use_clahe: bool = True
    clahe_clip: float = 2.6
    hard_negative_mining: bool = True
    l2_reg: float = 0.008
    augments_per_box: int = 24
    negatives_per_image: int = 45
    clean_burned_boxes: bool = True
    force_re_discover: bool = False
    seed: int = 42


class SinglePersonFaceDetector:
    """Flerskala HOG-detektor for Fjes, Øyne, Nese og Øre trent på kun 1 person."""

    def __init__(self) -> None:
        self.weights: Dict[str, np.ndarray] = {}
        self.biases: Dict[str, float] = {}
        self.spatial_priors: Dict[str, dict] = {}
        self.use_clahe: bool = True
        self.clahe_clip: float = 2.6
        self.metadata: dict = {}

    @property
    def is_trained(self) -> bool:
        return "fjes" in self.weights and len(self.weights) > 0

    def trained_classes(self) -> List[str]:
        return [c for c in CLASSES if c in self.weights]

    @staticmethod
    def _sample_random_negatives(
        gray: np.ndarray,
        gt_boxes: List[Tuple[int, int, int, int]],
        canonical_size: Tuple[int, int],
        n_samples: int,
        rng: np.random.Generator,
        other_class_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
        search_roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> List[np.ndarray]:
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

        if other_class_boxes:
            for ob in other_class_boxes:
                if all(compute_iou(ob, gb) < 0.22 for gb in gt_boxes):
                    ox1, oy1, ox2, oy2 = ob
                    ox1, oy1 = max(0, ox1), max(0, oy1)
                    ox2, oy2 = min(w, ox2), min(h, oy2)
                    if ox2 - ox1 >= 10 and oy2 - oy1 >= 10:
                        patches.append(gray[oy1:oy2, ox1:ox2])

        for gb in gt_boxes:
            gx1, gy1, gx2, gy2 = gb
            gw, gh = max(8, gx2 - gx1), max(8, gy2 - gy1)
            for _ in range(4):
                dx = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 1.15)) * gw
                dy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 1.15)) * gh
                nx1 = int(round(gx1 + dx))
                ny1 = int(round(gy1 + dy))
                nx2 = nx1 + gw
                ny2 = ny1 + gh
                if nx1 >= 0 and ny1 >= 0 and nx2 <= w and ny2 <= h:
                    if all(compute_iou((nx1, ny1, nx2, ny2), b) < 0.22 for b in gt_boxes):
                        patches.append(gray[ny1:ny2, nx1:nx2])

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
            cand = (x1, y1, x1 + bw, y1 + bh)
            if all(compute_iou(cand, gb) < 0.18 for gb in gt_boxes):
                patches.append(gray[y1 : y1 + bh, x1 : x1 + bw])

        return patches

    @staticmethod
    def _learn_spatial_priors(samples: List[Tuple[np.ndarray, List[dict]]]) -> Dict[str, dict]:
        defaults = {
            "oye": {"u_dist_mean": 0.20, "u_dist_std": 0.10, "v_mean": 0.39, "v_std": 0.12,
                    "rw_mean": 0.26, "rw_std": 0.10, "rh_mean": 0.16, "rh_std": 0.08, "symmetric_x": True},
            "nese": {"u_mean": 0.50, "u_std": 0.12, "v_mean": 0.57, "v_std": 0.13,
                     "rw_mean": 0.23, "rw_std": 0.10, "rh_mean": 0.26, "rh_std": 0.10, "symmetric_x": False},
            "ore": {"u_dist_mean": 0.53, "u_dist_std": 0.14, "v_mean": 0.52, "v_std": 0.15,
                    "rw_mean": 0.18, "rw_std": 0.09, "rh_mean": 0.29, "rh_std": 0.12, "symmetric_x": True},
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
                if -0.45 <= u <= 1.45 and -0.25 <= v <= 1.25 and 0.04 <= rw <= 0.8 and 0.04 <= rh <= 0.8:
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
            p["v_mean"] = float(np.mean(vals["v"]))
            p["v_std"] = float(max(dflt["v_std"] * 0.85, np.std(vals["v"]) * 1.65 + 0.04))
            p["rw_mean"] = float(np.mean(vals["rw"]))
            p["rw_std"] = float(max(0.08, np.std(vals["rw"]) * 1.65 + 0.03))
            p["rh_mean"] = float(np.mean(vals["rh"]))
            p["rh_std"] = float(max(0.08, np.std(vals["rh"]) * 1.65 + 0.03))
            if dflt["symmetric_x"]:
                p["u_dist_mean"] = float(np.mean(vals["u_dist"]))
                p["u_dist_std"] = float(max(0.09, np.std(vals["u_dist"]) * 1.65 + 0.04))
            else:
                p["u_mean"] = float(np.mean(vals["u"]))
                p["u_std"] = float(max(0.10, np.std(vals["u"]) * 1.65 + 0.04))
            priors[lbl] = p

        return priors

    def _mine_hard_negatives(
        self,
        cls_name: str,
        w: np.ndarray,
        b: float,
        samples: List[Tuple[np.ndarray, List[dict]]],
        max_per_image: int = 12,
    ) -> List[np.ndarray]:
        meta = CLASS_META[cls_name]
        csize = meta["canonical_size"]
        cell = meta["cell_size"]
        hard_patches: List[np.ndarray] = []
        w_flip = flip_hog_weights_horizontally(w, csize, cell) if cls_name == "ore" else None

        for gray, boxes in samples:
            gt_boxes = [tuple(x["box"]) for x in boxes if x.get("label") == cls_name]
            faces = [tuple(x["box"]) for x in boxes if x.get("label") == "fjes"]

            if cls_name == "fjes":
                roi = gray
                ox, oy = 0, 0
                scale_list = [0.35, 0.48, 0.65, 0.85, 1.0]
            else:
                if not faces:
                    continue
                fx1, fy1, fx2, fy2 = max(faces, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
                fw, fh = fx2 - fx1, fy2 - fy1
                pad_x = int(fw * (0.30 if cls_name == "ore" else 0.08))
                pad_y = int(fh * 0.12)
                h_img, w_img = gray.shape[:2]
                ox = max(0, int(fx1 - pad_x))
                oy = max(0, int(fy1 - pad_y))
                rx2 = min(w_img, int(fx2 + pad_x))
                ry2 = min(h_img, int(fy2 + pad_y))
                roi = gray[oy:ry2, ox:rx2]
                if roi.size == 0:
                    continue
                target_w = 180.0
                base_s = target_w / max(40.0, float(roi.shape[1]))
                scale_list = [base_s * m for m in (0.75, 1.0, 1.3)]

            cands = []
            for s in scale_list:
                nw = int(round(roi.shape[1] * s))
                nh = int(round(roi.shape[0] * s))
                if nw < csize[0] + 8 or nh < csize[1] + 8 or nw > 640 or nh > 640:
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
                    ys, xs = np.where(smap > -0.35)
                    for gy, gx in zip(ys, xs):
                        px1 = int(round(ox + (gx * cell) / s))
                        py1 = int(round(oy + (gy * cell) / s))
                        px2 = int(round(ox + (gx * cell + csize[0]) / s))
                        py2 = int(round(oy + (gy * cell + csize[1]) / s))
                        if all(compute_iou((px1, py1, px2, py2), gb) < 0.25 for gb in gt_boxes):
                            cands.append((float(smap[gy, gx]), (px1, py1, px2, py2), is_flipped))

            cands.sort(key=lambda item: item[0], reverse=True)
            picked = 0
            h_img, w_img = gray.shape[:2]
            for _, (x1, y1, x2, y2), is_flipped in cands:
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w_img, x2), min(h_img, y2)
                if x2 - x1 < 12 or y2 - y1 < 12:
                    continue
                patch = gray[y1:y2, x1:x2]
                if is_flipped:
                    patch = cv2.flip(patch, 1)
                hard_patches.append(patch)
                picked += 1
                if picked >= max_per_image:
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

        # Null manuell annotering + automatisk fjerning av brente firkanter og korrigering!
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
        # Filtrer ut bilder som brukeren eventuelt har haket av som ekskludert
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
        for img_path, boxes in valid_pairs:
            guard.assert_training_allowed(img_path)
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            gray = to_normalized_gray(bgr, use_clahe=cfg.use_clahe, clahe_clip=cfg.clahe_clip)
            samples.append((gray, boxes))

        if not samples:
            raise ValueError("Kunne ikke lese noen gyldige treningsbilder.")

        report(0.10, f"Lastet {len(samples)} godkjente treningsbilder (1 person). Lærer ansiktsgeometri...")
        self.spatial_priors = self._learn_spatial_priors(samples)
        self.use_clahe = cfg.use_clahe
        self.clahe_clip = cfg.clahe_clip
        self.weights = {}
        self.biases = {}

        rng = np.random.default_rng(cfg.seed)
        class_reports: Dict[str, dict] = {}

        for idx, cls_name in enumerate(CLASSES):
            base_pct = 0.14 + (idx / len(CLASSES)) * 0.82
            meta = CLASS_META[cls_name]
            csize = meta["canonical_size"]
            cell = meta["cell_size"]
            allow_hflip = meta["symmetric_flip"]

            pos_feats: List[np.ndarray] = []
            neg_feats: List[np.ndarray] = []
            raw_box_count = 0

            report(base_pct, f"[{meta['label']}] Genererer identitetsbrytende augmenteringer...")

            for gray, boxes in samples:
                cls_boxes = [tuple(b["box"]) for b in boxes if b.get("label") == cls_name]
                other_boxes = [tuple(b["box"]) for b in boxes if b.get("label") != cls_name]
                face_boxes = [tuple(b["box"]) for b in boxes if b.get("label") == "fjes"]
                face_cx = None
                search_roi = None
                if face_boxes:
                    fmax = max(face_boxes, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
                    face_cx = 0.5 * (fmax[0] + fmax[2])
                    if cls_name != "fjes":
                        fw, fh = fmax[2] - fmax[0], fmax[3] - fmax[1]
                        px = int(fw * (0.35 if cls_name == "ore" else 0.15))
                        py = int(fh * 0.15)
                        search_roi = (int(fmax[0] - px), int(fmax[1] - py), int(fmax[2] + px), int(fmax[3] + py))

                for box in cls_boxes:
                    raw_box_count += 1
                    force_flip = False
                    if cls_name == "ore" and face_cx is not None:
                        ear_cx = 0.5 * (box[0] + box[2])
                        if ear_cx > face_cx:
                            force_flip = True

                    patches = generate_positive_patches(
                        gray=gray,
                        box=box,
                        n_augments=cfg.augments_per_box,
                        rng=rng,
                        allow_hflip=allow_hflip,
                        force_flip=force_flip,
                        strong=cfg.strong_augmentation,
                    )
                    for p in patches:
                        pos_feats.append(extract_patch_hog(p, csize, cell))

                neg_patches = self._sample_random_negatives(
                    gray=gray,
                    gt_boxes=cls_boxes,
                    canonical_size=csize,
                    n_samples=cfg.negatives_per_image,
                    rng=rng,
                    other_class_boxes=other_boxes if cls_name != "fjes" else None,
                    search_roi=search_roi,
                )
                for npatch in neg_patches:
                    neg_feats.append(extract_patch_hog(npatch, csize, cell))

            if raw_box_count == 0 or not pos_feats:
                report(base_pct + 0.15, f"[{meta['label']}] Ingen annoteringer funnet – hopper over.")
                class_reports[cls_name] = {"trained": False, "raw_boxes": 0}
                continue

            X_pos = np.vstack(pos_feats)
            X_neg = np.vstack(neg_feats) if neg_feats else np.zeros((1, X_pos.shape[1]), dtype=np.float32)
            X = np.vstack([X_pos, X_neg])
            y = np.concatenate([np.ones(len(X_pos), dtype=np.float32), np.zeros(len(X_neg), dtype=np.float32)])

            report(base_pct + 0.08, f"[{meta['label']}] Trener runde 1 ({len(X_pos)} pos / {len(X_neg)} neg)...")
            w, b, acc1 = train_l2_logistic(X, y, l2_reg=cfg.l2_reg, max_iters=220)

            hard_count = 0
            acc_final = acc1
            if cfg.hard_negative_mining:
                report(base_pct + 0.13, f"[{meta['label']}] Kjører Hard Negative Mining (runde 2)...")
                hard_patches = self._mine_hard_negatives(cls_name, w, b, samples, max_per_image=12)
                if hard_patches:
                    hard_feats = np.vstack([extract_patch_hog(hp, csize, cell) for hp in hard_patches])
                    hard_count = len(hard_feats)
                    X2 = np.vstack([X_pos, X_neg, hard_feats])
                    y2 = np.concatenate([
                        np.ones(len(X_pos), dtype=np.float32),
                        np.zeros(len(X_neg) + hard_count, dtype=np.float32),
                    ])
                    w, b, acc_final = train_l2_logistic(X2, y2, l2_reg=cfg.l2_reg, max_iters=240)

            self.weights[cls_name] = w
            self.biases[cls_name] = b
            class_reports[cls_name] = {
                "trained": True,
                "raw_boxes": raw_box_count,
                "pos_samples": int(len(X_pos)),
                "neg_samples": int(len(X_neg)),
                "hard_negatives": int(hard_count),
                "balanced_acc": round(acc_final * 100.0, 2),
                "feature_dim": int(w.shape[0]),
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
            "elapsed_sec": round(elapsed, 2),
            "classes": class_reports,
        }
        report(1.0, f"Trening fullført på {elapsed:.1f} s! (0 AI-bilder brukt i trening)")
        return self.metadata

    def _detect_faces_pyramid(
        self,
        gray: np.ndarray,
        threshold: float = 0.55,
        work_max_width: int = 384,
        scale_step: float = 1.18,
    ) -> List[dict]:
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
        logit_thresh = float(np.log(np.clip(threshold, 1e-4, 1 - 1e-4) / (1.0 - np.clip(threshold, 1e-4, 1 - 1e-4))))

        raw_dets: List[dict] = []
        pyr_scale = 1.0
        min_dim = min(work_h, work_w)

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
                smap = score_hog_grid_sliding(grid, w_vec, b_val, csize, cell)
                if smap.size > 0:
                    ys, xs = np.where(smap >= logit_thresh)
                    total_scale = base_scale / pyr_scale
                    for gy, gx in zip(ys, xs):
                        logit = float(smap[gy, gx])
                        x1 = int(round((gx * cell) / total_scale))
                        y1 = int(round((gy * cell) / total_scale))
                        x2 = int(round((gx * cell + csize[0]) / total_scale))
                        y2 = int(round((gy * cell + csize[1]) / total_scale))
                        raw_dets.append({
                            "label": "fjes",
                            "box": [max(0, x1), max(0, y1), min(w_orig, x2), min(h_orig, y2)],
                            "score": float(sigmoid(np.array(logit))),
                            "logit": logit,
                        })
            pyr_scale *= scale_step
            if csize[0] * pyr_scale > min_dim * 1.15:
                break

        return non_max_suppression(raw_dets, iou_threshold=0.28, max_keep=3)

    def _spatial_log_prior(
        self,
        cls_name: str,
        u: float,
        v: float,
        rw: float,
        rh: float,
        side: Optional[str] = None,
    ) -> float:
        prior = self.spatial_priors.get(cls_name)
        if not prior:
            return 0.0

        if cls_name == "ore" and side is not None:
            if side == "left" and u > 0.48:
                return -6.0
            if side == "right" and u < 0.52:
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
    ) -> List[dict]:
        h_img, w_img = gray.shape[:2]
        fx1, fy1, fx2, fy2 = face_box
        fw = max(16.0, float(fx2 - fx1))
        fh = max(16.0, float(fy2 - fy1))

        pad_x = int(round(fw * 0.34))
        pad_y = int(round(fh * 0.14))
        rx1 = max(0, fx1 - pad_x)
        ry1 = max(0, fy1 - pad_y)
        rx2 = min(w_img, fx2 + pad_x)
        ry2 = min(h_img, fy2 + pad_y)
        roi = gray[ry1:ry2, rx1:rx2]
        if roi.size == 0:
            return []

        part_results: List[dict] = []

        for cls_name in ("oye", "nese", "ore"):
            if cls_name not in self.weights:
                continue

            meta = CLASS_META[cls_name]
            csize = meta["canonical_size"]
            cell = meta["cell_size"]
            w_vec = self.weights[cls_name]
            b_val = self.biases[cls_name]
            prior = self.spatial_priors.get(cls_name, {})

            target_part_w = max(14.0, fw * prior.get("rw_mean", 0.24))
            base_s = csize[0] / target_part_w
            scales = [base_s * mult for mult in (0.76, 0.90, 1.05, 1.22, 1.40)]

            w_flip = flip_hog_weights_horizontally(w_vec, csize, cell) if cls_name == "ore" else None
            cands: List[dict] = []

            for s in scales:
                sw = int(round(roi.shape[1] * s))
                sh = int(round(roi.shape[0] * s))
                if sw < csize[0] + cell or sh < csize[1] + cell or sw > 420 or sh > 420:
                    continue
                interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
                scaled = cv2.resize(roi, (sw, sh), interpolation=interp)
                grid = compute_hog_block_grid(scaled, cell_size=cell)
                if grid.size == 0:
                    continue

                variants = [(score_hog_grid_sliding(grid, w_vec, b_val, csize, cell), "left" if cls_name == "ore" else None)]
                if w_flip is not None:
                    variants.append((score_hog_grid_sliding(grid, w_flip, b_val, csize, cell), "right"))

                for smap, side in variants:
                    if smap.size == 0:
                        continue
                    ys, xs = np.where(smap >= -1.2)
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

                        # Anatomiske søkesoner per del (et menneske har aldri øyne i håret eller nese ved øret!)
                        if cls_name == "oye" and not (0.08 <= u <= 0.92 and 0.16 <= v <= 0.56):
                            continue
                        if cls_name == "nese" and not (0.24 <= u <= 0.76 and 0.34 <= v <= 0.78):
                            continue
                        if cls_name == "ore":
                            if not (0.24 <= v <= 0.76):
                                continue
                            if side == "left" and not (-0.24 <= u <= 0.24):
                                continue
                            if side == "right" and not (0.76 <= u <= 1.24):
                                continue

                        g_prior = self._spatial_log_prior(cls_name, u, v, rw, rh, side=side) if geom_weight > 0 else 0.0
                        comb_logit = app_logit + geom_weight * g_prior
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
                                "app_score": float(sigmoid(np.array(app_logit))),
                                "side": side,
                            })

            if cls_name in ("oye", "ore"):
                face_mid_x = 0.5 * (fx1 + fx2)
                left_cands = [c for c in cands if 0.5 * (c["box"][0] + c["box"][2]) <= face_mid_x]
                right_cands = [c for c in cands if 0.5 * (c["box"][0] + c["box"][2]) > face_mid_x]
                kept_l = non_max_suppression(left_cands, iou_threshold=0.25, max_keep=3)
                kept_r = non_max_suppression(right_cands, iou_threshold=0.25, max_keep=3)
                part_results.extend(kept_l + kept_r)
            else:
                part_results.extend(non_max_suppression(cands, iou_threshold=0.25, max_keep=3))

        return part_results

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

        from .anatomy_priors import AnatomicalPriorEngine, enforce_human_anatomy_limits

        anatomy = AnatomicalPriorEngine()
        raw_faces = self._detect_faces_pyramid(
            gray,
            threshold=face_threshold,
            work_max_width=work_max_width,
        )
        # 1. Verifiser og begrens fjes FØRST (hindrer at deler fra forkastede fjes lekker inn i hovedfjeset!)
        verified_faces = anatomy.verify_faces(
            bgr,
            raw_faces,
            strict_face_check=strict_anatomy,
            max_faces=max_faces,
        )
        if not verified_faces:
            return []

        # 2. Kjør del-deteksjon kun på verifiserte fjes og håndhev ALLTID maks 2 øyne, 1 nese, 2 ører per fjes!
        all_dets: List[dict] = []
        for fi, vf in enumerate(verified_faces):
            raw_parts = self._detect_parts_in_face(
                gray,
                face_box=vf["box"],
                part_threshold=part_threshold,
                geom_weight=geom_weight,
            )
            for p in raw_parts:
                p["face_id"] = fi
            verified_single = anatomy.verify_detections(
                bgr,
                [vf] + raw_parts,
                strict_face_check=strict_anatomy,
                max_faces=1,
            )
            # Sikre eksakt face_id og harde menneskelige antallsgrenser per fjes
            f_entry = [d for d in verified_single if d["label"] == "fjes"]
            p_entries = [d for d in verified_single if d["label"] != "fjes"]
            if f_entry:
                f_entry[0]["face_id"] = fi
                enforced_p = enforce_human_anatomy_limits(f_entry[0]["box"], p_entries)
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
        payload["meta_json"] = np.array(
            json.dumps(
                {
                    "use_clahe": self.use_clahe,
                    "clahe_clip": self.clahe_clip,
                    "spatial_priors": self.spatial_priors,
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
        for c in CLASSES:
            wk, bk = f"w_{c}", f"b_{c}"
            if wk in data and bk in data:
                self.weights[c] = data[wk].astype(np.float32)
                self.biases[c] = float(data[bk][0])
        meta_obj = json.loads(str(data["meta_json"]))
        self.use_clahe = bool(meta_obj.get("use_clahe", True))
        self.clahe_clip = float(meta_obj.get("clahe_clip", 2.6))
        self.spatial_priors = meta_obj.get("spatial_priors", {})
        self.metadata = meta_obj.get("metadata", {})
        return self.metadata
