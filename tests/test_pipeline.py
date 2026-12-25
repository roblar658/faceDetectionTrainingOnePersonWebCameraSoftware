"""Automatiske enhets- og integrasjonstester for 1-person ansiktsdetektor og pose-verifisering."""

from __future__ import annotations

import shutil
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.anatomy_priors import AnatomicalPriorEngine, enforce_human_anatomy_limits
from src.shape_edge_engine import compute_scharr_otsu_canny, make_shape_edge_preview, match_head_shape, score_eye_almond_shape, score_nose_geometry_shape
from src.box_cleaner import AnnotationBoxCleaner
from src.dataset_guard import DatasetGuard, TrainingDataPolicyError
from src.detector import SinglePersonFaceDetector, TrainingConfig
from src.evaluation import evaluate_predictions, run_contrast_stress_test
from src.features import BLOCK_CHANNELS, extract_patch_hog, flip_hog_weights_horizontally
from src.pose_guidance import HeadPoseVerifier, POSE_SPECS, draw_pose_guidance_overlay
from src.preprocessing import ContrastSettings, analyze_image_quality, apply_contrast_pipeline
from src.ui.widgets import compute_moved_box, compute_resized_box, find_best_box_at_point, sync_ear_sides


def _make_synthetic_person(
    seed: int,
    skin_val: int = 175,
    bg_val: int = 70,
    face_scale: float = 1.0,
    shift_x: int = 0,
    shift_y: int = 0,
    aspect_x: float = 1.0,
    feature_shift_x: int = 0,
    feature_shift_y: int = 0,
    roll_deg: float = 0.0,
    side_light: float = 0.0,
    smile_strong: bool = False,
) -> tuple[np.ndarray, list[dict]]:
    rng = np.random.default_rng(seed)
    h, w = 240, 320
    img = np.full((h, w, 3), bg_val, dtype=np.uint8)
    noise = rng.integers(-8, 9, size=(h, w, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    cx = 160 + shift_x
    cy = 115 + shift_y
    rx = int(round(44 * face_scale * aspect_x))
    ry = int(round(56 * face_scale))

    skin_bgr = (
        int(np.clip(skin_val * 0.72, 25, 235)),
        int(np.clip(skin_val * 0.88, 30, 245)),
        int(np.clip(skin_val * 1.12, 40, 255)),
    )
    edge_col = tuple(max(15, c - 60) for c in skin_bgr)

    head_layer = np.zeros((h, w, 3), dtype=np.uint8)
    mask_layer = np.zeros((h, w), dtype=np.uint8)

    cv2.ellipse(head_layer, (cx, cy), (rx, ry), 0, 0, 360, skin_bgr, -1)
    cv2.ellipse(head_layer, (cx, cy), (rx, ry), 0, 0, 360, edge_col, 2)
    cv2.ellipse(mask_layer, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)

    ear_w = max(8, int(round(rx * 0.24)))
    ear_h = max(14, int(round(ry * 0.34)))
    l_ear_cx, l_ear_cy = cx - rx - ear_w // 3, cy + int(ry * 0.04)
    r_ear_cx, r_ear_cy = cx + rx + ear_w // 3, cy + int(ry * 0.04)

    for ecx, ecy, side in [(l_ear_cx, l_ear_cy, -1), (r_ear_cx, r_ear_cy, 1)]:
        cv2.ellipse(head_layer, (ecx, ecy), (ear_w, ear_h), 0, 0, 360, skin_bgr, -1)
        cv2.ellipse(head_layer, (ecx, ecy), (ear_w, ear_h), 0, 0, 360, edge_col, 2)
        cv2.ellipse(head_layer, (ecx - side * 2, ecy), (max(3, ear_w // 2), max(5, ear_h // 2)), 0, 0, 360, edge_col, 2)
        cv2.ellipse(mask_layer, (ecx, ecy), (ear_w, ear_h), 0, 0, 360, 255, -1)

    fx = cx + feature_shift_x
    fy = cy + feature_shift_y

    eye_dx = int(round(rx * 0.42))
    eye_y = fy - int(round(ry * 0.18))
    eye_rx = max(7, int(round(rx * 0.23)))
    eye_ry = max(4, int(round(ry * 0.11)))
    boxes = [{"label": "fjes", "box": [cx - rx, cy - ry, cx + rx, cy + ry]}]

    for ex in (fx - eye_dx, fx + eye_dx):
        cv2.ellipse(head_layer, (ex, eye_y), (eye_rx, eye_ry), 0, 0, 360, (235, 235, 235), -1)
        cv2.ellipse(head_layer, (ex, eye_y), (eye_rx, eye_ry), 0, 0, 360, (25, 25, 25), 2)
        cv2.circle(head_layer, (ex, eye_y), max(3, eye_ry - 1), (20, 20, 20), -1)
        cv2.line(head_layer, (ex - eye_rx, eye_y - eye_ry - 4), (ex + eye_rx, eye_y - eye_ry - 4), (30, 30, 30), 2)
        boxes.append({"label": "oye", "box": [ex - eye_rx - 4, eye_y - eye_ry - 6, ex + eye_rx + 4, eye_y + eye_ry + 4]})

    nose_top = fy - int(round(ry * 0.10))
    nose_bot = fy + int(round(ry * 0.28))
    nose_hw = max(6, int(round(rx * 0.20)))
    cv2.line(head_layer, (fx - 2, nose_top), (fx - nose_hw // 2, nose_bot - 3), edge_col, 2)
    cv2.line(head_layer, (fx + 2, nose_top), (fx + nose_hw // 2, nose_bot - 3), edge_col, 2)
    cv2.circle(head_layer, (fx - nose_hw // 2, nose_bot), 3, (25, 25, 25), -1)
    cv2.circle(head_layer, (fx + nose_hw // 2, nose_bot), 3, (25, 25, 25), -1)
    boxes.append({"label": "nese", "box": [fx - nose_hw - 3, nose_top - 3, fx + nose_hw + 3, nose_bot + 5]})

    for ecx, ecy in [(l_ear_cx, l_ear_cy), (r_ear_cx, r_ear_cy)]:
        boxes.append({"label": "ore", "box": [ecx - ear_w - 3, ecy - ear_h - 3, ecx + ear_w + 3, ecy + ear_h + 3]})

    mouth_y = fy + int(round(ry * 0.52))
    if smile_strong:
        cv2.ellipse(head_layer, (fx, mouth_y), (int(rx * 0.44), max(6, int(ry * 0.16))), 0, 0, 180, (240, 240, 240), -1)
        cv2.ellipse(head_layer, (fx, mouth_y), (int(rx * 0.44), max(6, int(ry * 0.16))), 0, 0, 180, (35, 25, 70), 3)
    else:
        cv2.ellipse(head_layer, (fx, mouth_y), (int(rx * 0.30), max(3, int(ry * 0.06))), 0, 0, 180, (60, 45, 110), 2)

    if abs(roll_deg) > 0.1:
        mat = cv2.getRotationMatrix2D((cx, cy), -roll_deg, 1.0)
        head_layer = cv2.warpAffine(head_layer, mat, (w, h), flags=cv2.INTER_LINEAR)
        mask_layer = cv2.warpAffine(mask_layer, mat, (w, h), flags=cv2.INTER_NEAREST)

    img[mask_layer > 0] = head_layer[mask_layer > 0]

    if abs(side_light) > 1e-3:
        ramp = np.linspace(1.0 - side_light, 1.0 + side_light, w, dtype=np.float32)[None, :, None]
        img = np.clip(img.astype(np.float32) * ramp, 0, 255).astype(np.uint8)

    img = cv2.GaussianBlur(img, (3, 3), 0.6)
    return img, boxes


class TestFaceDetectorPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="face_test_"))
        self.train_dir = self.tmp / "train_person"
        self.verify_dir = self.tmp / "verification_ai"
        self.guard = DatasetGuard(self.train_dir, self.verify_dir)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_hog_horizontal_weight_flip_symmetry(self) -> None:
        rng = np.random.default_rng(123)
        patch = rng.integers(0, 255, size=(48, 30), dtype=np.uint8)
        patch = cv2.GaussianBlur(patch, (5, 5), 1.0)
        w = rng.normal(0.0, 1.0, size=(7 * 4 * BLOCK_CHANNELS,)).astype(np.float32)

        f_orig = extract_patch_hog(patch, (30, 48), cell_size=6)
        f_flip = extract_patch_hog(cv2.flip(patch, 1), (30, 48), cell_size=6)
        w_flip = flip_hog_weights_horizontally(w, (30, 48), cell_size=6)

        self.assertAlmostEqual(float(np.dot(w, f_orig)), float(np.dot(w_flip, f_flip)), delta=0.15)

    def test_dataset_guard_blocks_ai_images_and_duplicates(self) -> None:
        img, _ = _make_synthetic_person(seed=99, skin_val=140)
        ai_src = self.tmp / "gemini_portrait.jpg"
        cv2.imwrite(str(ai_src), img)
        imported = self.guard.import_verification_image(ai_src, source_tag="ai_generated_gemini")

        with self.assertRaises(TrainingDataPolicyError):
            self.guard.assert_training_allowed(imported)

        sneaky_copy = self.train_dir / "usynlig_kopi.jpg"
        shutil.copy2(imported, sneaky_copy)
        with self.assertRaises(TrainingDataPolicyError):
            self.guard.assert_training_allowed(sneaky_copy)

        valid, warnings = self.guard.validate_all_training_data()
        self.assertEqual(len(valid), 0)
        self.assertEqual(len(warnings), 1)

    def test_contrast_preprocessing_and_quality(self) -> None:
        img, _ = _make_synthetic_person(seed=7, skin_val=95, bg_val=35)
        low_contrast = cv2.convertScaleAbs(img, alpha=0.4, beta=40)
        q_before = analyze_image_quality(low_contrast)
        enhanced = apply_contrast_pipeline(low_contrast, ContrastSettings(use_clahe=True, clahe_clip=3.0))
        q_after = analyze_image_quality(enhanced)
        self.assertGreater(q_after["contrast"], q_before["contrast"])

    def test_pose_guidance_verification_and_overlay(self) -> None:
        """Verifiserer at hodebevegelser (yaw, pitch, roll, skala, lys, uttrykk, anti-duplikat) oppdages korrekt."""
        verifier = HeadPoseVerifier()

        # 1. Nøytral Pose 1 -> kalibrerer og godkjennes
        img_neutral, _ = _make_synthetic_person(seed=1, skin_val=170, face_scale=1.0)
        verifier.estimate(img_neutral, smooth=False)
        res_p1 = verifier.verify(img_neutral, POSE_SPECS[0], smooth=False)
        self.assertTrue(res_p1.obs.head_found)
        self.assertTrue(res_p1.all_passed, f"Pose 1 feilet: {[(c.label, c.passed, c.detail) for c in res_p1.checks]}")
        verifier.record_captured_frame(img_neutral, is_baseline_pose=True)
        self.assertTrue(verifier.calibrated)

        # 2. Samme nøytrale bilde på Pose 3 (Sving til venstre) -> MÅ feile på yaw & anti-duplikat!
        res_wrong = verifier.verify(img_neutral, POSE_SPECS[2], smooth=False)
        self.assertFalse(res_wrong.all_passed)
        failed_keys = {c.key for c in res_wrong.checks if not c.passed}
        self.assertIn("yaw", failed_keys)
        self.assertIn("novelty", failed_keys)

        # 3. Faktisk venstresving (Pose 3)
        img_left, _ = _make_synthetic_person(seed=2, skin_val=170, face_scale=1.0, feature_shift_x=-12)
        verifier.estimate(img_left, smooth=False)
        res_left = verifier.verify(img_left, POSE_SPECS[2], smooth=False)
        self.assertLess(res_left.obs.yaw_deg, -7.0)
        self.assertTrue(next(c for c in res_left.checks if c.key == "yaw").passed)

        # 4. Pitch opp (Pose 7) og Pitch ned (Pose 8)
        img_up, _ = _make_synthetic_person(seed=3, skin_val=170, face_scale=1.0, feature_shift_y=-11)
        verifier.estimate(img_up, smooth=False)
        res_up = verifier.verify(img_up, POSE_SPECS[6], smooth=False)
        self.assertGreater(res_up.obs.pitch_deg, 6.0)
        self.assertTrue(next(c for c in res_up.checks if c.key == "pitch").passed)

        img_down, _ = _make_synthetic_person(seed=13, skin_val=170, face_scale=1.0, feature_shift_y=+11)
        verifier.estimate(img_down, smooth=False)
        res_down = verifier.verify(img_down, POSE_SPECS[7], smooth=False)
        self.assertLess(res_down.obs.pitch_deg, -6.0)
        self.assertTrue(next(c for c in res_down.checks if c.key == "pitch").passed)

        # 5. Roll på skakke mot høyre (Pose 16) og venstre (Pose 15)
        img_roll_r, _ = _make_synthetic_person(seed=4, skin_val=170, face_scale=1.0, roll_deg=15.0)
        verifier.estimate(img_roll_r, smooth=False)
        res_roll_r = verifier.verify(img_roll_r, POSE_SPECS[15], smooth=False)
        self.assertGreater(res_roll_r.obs.roll_deg, 6.0)
        self.assertTrue(next(c for c in res_roll_r.checks if c.key == "roll").passed)

        img_roll_l, _ = _make_synthetic_person(seed=14, skin_val=170, face_scale=1.0, roll_deg=-15.0)
        verifier.estimate(img_roll_l, smooth=False)
        res_roll_l = verifier.verify(img_roll_l, POSE_SPECS[14], smooth=False)
        self.assertLess(res_roll_l.obs.roll_deg, -6.0)
        self.assertTrue(next(c for c in res_roll_l.checks if c.key == "roll").passed)

        # 6. Nærmere kamera (Pose 9) og Lenger unna (Pose 10)
        img_close, _ = _make_synthetic_person(seed=5, skin_val=170, face_scale=1.35)
        verifier.estimate(img_close, smooth=False)
        res_close = verifier.verify(img_close, POSE_SPECS[8], smooth=False)
        self.assertTrue(next(c for c in res_close.checks if c.key == "scale").passed)

        img_far, _ = _make_synthetic_person(seed=6, skin_val=170, face_scale=0.72)
        verifier.estimate(img_far, smooth=False)
        res_far = verifier.verify(img_far, POSE_SPECS[9], smooth=False)
        self.assertTrue(next(c for c in res_far.checks if c.key == "scale").passed)

        # 7. Sidelys (Pose 13) og Dempet lys (Pose 14)
        img_side, _ = _make_synthetic_person(seed=7, skin_val=170, face_scale=1.0, side_light=0.45)
        verifier.estimate(img_side, smooth=False)
        res_side = verifier.verify(img_side, POSE_SPECS[12], smooth=False)
        self.assertTrue(next(c for c in res_side.checks if c.key == "light").passed)

        img_dim, _ = _make_synthetic_person(seed=8, skin_val=82, bg_val=30, face_scale=1.0)
        verifier.estimate(img_dim, smooth=False)
        res_dim = verifier.verify(img_dim, POSE_SPECS[13], smooth=False)
        self.assertTrue(next(c for c in res_dim.checks if c.key == "light").passed)

        # 8. Smil-uttrykk (Pose 2)
        img_smile, _ = _make_synthetic_person(seed=9, skin_val=170, face_scale=1.0, smile_strong=True)
        verifier.estimate(img_smile, smooth=False)
        res_smile = verifier.verify(img_smile, POSE_SPECS[1], smooth=False)
        self.assertTrue(next(c for c in res_smile.checks if c.key == "expr").passed)

        # 9. Visuell overlay tegnes rent i 640x480 uten feil
        frame_640 = cv2.resize(img_left, (640, 480))
        res_left.hold_progress = 0.65
        overlay = draw_pose_guidance_overlay(frame_640, res_left)
        self.assertEqual(overlay.shape, frame_640.shape)
        self.assertEqual(overlay.dtype, np.uint8)

    def test_end_to_end_one_person_train_and_other_person_verify(self) -> None:
        for i in range(6):
            img, boxes = _make_synthetic_person(
                seed=10 + i,
                skin_val=190 - i * 4,
                bg_val=65 + i * 5,
                face_scale=0.92 + (i % 3) * 0.08,
                shift_x=(i - 3) * 8,
                shift_y=((i % 3) - 1) * 6,
                aspect_x=0.98,
            )
            p = self.train_dir / f"personA_{i}.jpg"
            cv2.imwrite(str(p), img)
            self.guard.register_train_image(p, pose_label=f"Pose {i}")
            self.guard.set_train_boxes(p.name, boxes)

        img_b, boxes_b = _make_synthetic_person(
            seed=999, skin_val=115, bg_val=195, face_scale=1.04, shift_x=10, shift_y=-4, aspect_x=1.08
        )
        p_b = self.tmp / "personB_gemini_verify.jpg"
        cv2.imwrite(str(p_b), img_b)
        self.guard.import_verification_image(p_b, source_tag="ai_generated_gemini")

        det = SinglePersonFaceDetector()
        cfg = TrainingConfig(
            strong_augmentation=True,
            use_clahe=True,
            hard_negative_mining=True,
            augments_per_box=14,
            negatives_per_image=30,
        )
        meta = det.train_from_guard(self.guard, config=cfg)
        self.assertEqual(meta["ai_images_used"], 0)
        self.assertTrue(det.is_trained)

        model_file = self.tmp / "test_model.npz"
        det.save(model_file)
        det2 = SinglePersonFaceDetector()
        det2.load(model_file)

        t0 = time.perf_counter()
        preds = det2.detect(img_b, face_threshold=0.50, part_threshold=0.45, geom_weight=0.45)
        self.assertLess((time.perf_counter() - t0) * 1000.0, 1500.0)

        ev = evaluate_predictions(preds, boxes_b, iou_threshold=0.30)
        self.assertGreaterEqual(ev["fjes"]["tp"], 1)
        self.assertGreaterEqual(ev["oye"]["tp"], 1)
        self.assertGreaterEqual(ev["nese"]["tp"], 1)
        self.assertGreaterEqual(ev["ore"]["tp"], 1)

        stress = run_contrast_stress_test(det2, img_b, face_threshold=0.50, part_threshold=0.45)
        self.assertEqual(len(stress), 10)



    def test_webcam_noise_stability_and_message_debounce(self) -> None:
        """Verifiserer at ISO-støy på webkamera ikke gir hoppende ramme eller flimrende beskjeder."""
        verifier = HeadPoseVerifier()
        base_img, _ = _make_synthetic_person(seed=42, skin_val=158, bg_val=108, face_scale=1.0)
        rng = np.random.default_rng(2026)

        cxs, hs = [], []
        for _ in range(15):
            noisy = np.clip(base_img.astype(np.int16) + rng.integers(-7, 8, size=base_img.shape), 0, 255).astype(np.uint8)
            r = verifier.verify(noisy, POSE_SPECS[0], smooth=True)
            cxs.append(r.obs.cx)
            hs.append(r.obs.head_h)
            self.assertNotIn("roll", {c.key for c in r.checks if not c.passed})

        self.assertLess(float(np.std(cxs)), 0.015)
        self.assertLess(float(np.std(hs)), 0.020)

        verifier.record_captured_frame(base_img, is_baseline_pose=True)
        noisy_neutral = np.clip(base_img.astype(np.int16) + rng.integers(-6, 7, size=base_img.shape), 0, 255).astype(np.uint8)
        r_after = verifier.verify(noisy_neutral, POSE_SPECS[0], smooth=False)
        self.assertLess(abs(r_after.obs.roll_deg), 4.0)
        self.assertLess(abs(r_after.obs.yaw_deg), 6.0)
        self.assertLess(abs(r_after.obs.pitch_deg), 6.0)

        r_m1 = verifier.verify(base_img, POSE_SPECS[2], smooth=True)
        r_m2 = verifier.verify(noisy_neutral, POSE_SPECS[2], smooth=True)
        self.assertEqual(r_m1.primary_instruction, r_m2.primary_instruction)



    def test_zero_annotation_auto_discovery_and_hand_rejection(self) -> None:
        """Verifiserer 0-annoterings trening og at en hånd-kandidat ved siden av ansiktet avvises."""
        anatomy = AnatomicalPriorEngine()

        # Lag 5 bilder av Person A UTEN å kalle set_train_boxes (null manuell annotering!)
        for i in range(5):
            img, _ = _make_synthetic_person(
                seed=50 + i,
                skin_val=178 - i * 4,
                bg_val=68 + i * 5,
                face_scale=0.95 + (i % 3) * 0.06,
                shift_x=(i - 2) * 8,
                shift_y=((i % 3) - 1) * 5,
            )
            p = self.train_dir / f"auto_personA_{i}.jpg"
            cv2.imwrite(str(p), img)
            self.guard.register_train_image(p, pose_label=f"AutoPose {i}")

        # Tren direkte – train_from_guard skal auto-oppdage Fjes, Øyne, Nese og Ører!
        det = SinglePersonFaceDetector()
        cfg = TrainingConfig(
            strong_augmentation=True,
            use_clahe=True,
            hard_negative_mining=True,
            augments_per_box=12,
            negatives_per_image=25,
        )
        meta = det.train_from_guard(self.guard, config=cfg)
        self.assertEqual(meta["ai_images_used"], 0)
        self.assertGreaterEqual(meta["auto_discovered_images"], 4)
        self.assertTrue(det.is_trained)

        # Test på et bilde som har BÅDE et ekte ansikt OG en hudfarget "hånd" til venstre!
        scene, boxes_b = _make_synthetic_person(seed=303, skin_val=160, bg_val=80, shift_x=42, face_scale=0.95)
        # Tegn en ensartet hudfarget hånd-blob med svake vertikale fingerlinjer på venstre side
        skin_hand = (115, 140, 178)
        cv2.ellipse(scene, (55, 155), (34, 44), 0, 0, 360, skin_hand, -1)
        for fx in (38, 48, 58, 68):
            cv2.line(scene, (fx, 118), (fx, 145), (95, 118, 150), 1)

        hand_box = [18, 108, 92, 202]
        face_box = boxes_b[0]["box"]
        hand_score, _, _ = anatomy.score_face_anatomy(scene, hand_box)
        face_score, _, _ = anatomy.score_face_anatomy(scene, face_box)
        self.assertLess(hand_score, 0.45, f"Hånd fikk for høy anatomiscore: {hand_score}")
        self.assertGreater(face_score, 0.50, f"Ansikt fikk for lav anatomiscore: {face_score}")

        # Kryss-sjekk: selv om en falsk HOG-deteksjon foreslår hånden som Fjes 55%, skal den avvises!
        fake_hog = [
            {"label": "fjes", "box": face_box, "score": 0.90},
            {"label": "fjes", "box": hand_box, "score": 0.56},
            {"label": "ore", "box": [22, 140, 42, 175], "score": 0.60, "side": "left"},
        ]
        cleaned = anatomy.verify_detections(scene, fake_hog, strict_face_check=True, max_faces=3)
        cleaned_faces = [d for d in cleaned if d["label"] == "fjes"]
        self.assertEqual(len(cleaned_faces), 1, f"Hånd-falsk-positiv ble ikke filtrert bort: {cleaned}")
        self.assertEqual(cleaned_faces[0]["box"], face_box)

        # Verifiser kollisjonsfri tegning av etiketter
        from src.ui.theme import draw_detections_bgr
        rendered = draw_detections_bgr(scene, cleaned)
        self.assertEqual(rendered.shape, scene.shape)



    def test_remove_burned_boxes_and_correct_annotations(self) -> None:
        """Verifiserer at brente firkanter + etiketter fjernes og erstattes med korrigerte deler, mens rene foto forblir urørt."""
        cleaner = AnnotationBoxCleaner()
        anatomy = AnatomicalPriorEngine()
        from src.ui.theme import draw_detections_bgr

        # 1. Rent portrett skal IKKE endres (0% falsk deteksjon)
        clean_scene, gt_boxes = _make_synthetic_person(seed=404, skin_val=172, bg_val=85, shift_x=38, face_scale=0.96)
        skin_hand = (115, 140, 178)
        cv2.ellipse(clean_scene, (55, 155), (34, 44), 0, 0, 360, skin_hand, -1)
        clean_res = cleaner.clean(clean_scene)
        self.assertFalse(clean_res.had_burned_boxes)

        # 2. Brenn inn kaotiske, feilaktige bokser og etiketter (både på ansiktet og falsk hånd-boks!)
        chaotic_boxes = [
            {"label": "fjes", "box": gt_boxes[0]["box"], "score": 0.96},
            {"label": "fjes", "box": [18, 108, 92, 202], "score": 0.55},
            {"label": "oye", "box": [28, 130, 52, 148], "score": 0.62},
            {"label": "ore", "box": [14, 135, 34, 170], "score": 0.60, "side": "left"},
            {"label": "nese", "box": [185, 105, 215, 145], "score": 0.68},
        ]
        burned_img = draw_detections_bgr(clean_scene, chaotic_boxes)

        # 3. Kjør AnnotationBoxCleaner -> må fjerne brente firkanter & etiketter!
        removed = cleaner.clean(burned_img)
        self.assertTrue(removed.had_burned_boxes, f"Oppdaget ikke brente firkanter: {removed.summary}")
        self.assertGreaterEqual(removed.box_count, 1)

        # 4. Kjør korrigert Auto-Anatomi på det rensede bildet -> skal kun finne det ekte ansiktet (avvise hånden!)
        corrected = anatomy.discover_in_image(removed.image)
        self.assertTrue(corrected.found, f"Fant ikke ansikt etter fjerning av firkanter: {corrected.summary}")
        faces = [p for p in corrected.parts if p.label == "fjes"]
        self.assertEqual(len(faces), 1)
        # Senteret til korrigert fjes skal ligge over det ekte ansiktet (x > 140), IKKE hånden (x ~ 55)!
        fcx = 0.5 * (faces[0].box[0] + faces[0].box[2])
        self.assertGreater(fcx, 140.0)



    def test_clear_annotations_and_delete_all_images(self) -> None:
        """Verifiserer sletting av annoteringer (ett bilde / alle bilder) og sletting av alle bilder."""
        # Opprett 3 treningsbilder med annoteringer + 1 verifiseringsbilde med fasit
        for i in range(3):
            img, boxes = _make_synthetic_person(seed=700 + i, skin_val=175)
            p = self.train_dir / f"del_test_{i}.jpg"
            cv2.imwrite(str(p), img)
            self.guard.register_train_image(p, pose_label=f"Pose {i + 1}")
            self.guard.set_train_boxes(p.name, boxes)

        v_img, v_boxes = _make_synthetic_person(seed=799, skin_val=145)
        v_src = self.tmp / "ver_keep.jpg"
        cv2.imwrite(str(v_src), v_img)
        v_imp = self.guard.import_verification_image(v_src, source_tag="ai_generated_gemini")
        self.guard.set_verification_boxes(v_imp.name, v_boxes)

        # 1. Slett annoteringer fra ETT enkelt bilde -> kun det bildet skal bli tomt, de 2 andre urørt
        removed_one = self.guard.clear_train_boxes("del_test_0.jpg")
        self.assertGreater(removed_one, 0)
        stats1 = self.guard.get_training_stats()
        self.assertEqual(stats1["total_images"], 3)
        self.assertEqual(stats1["annotated_images"], 2)

        # 2. Slett ALLE annoteringer fra alle treningsbildene -> 0 annoterte, men fortsatt 3 bildefiler
        img_cnt, box_cnt = self.guard.clear_all_train_boxes()
        self.assertEqual(img_cnt, 2)
        self.assertGreater(box_cnt, 0)
        stats2 = self.guard.get_training_stats()
        self.assertEqual(stats2["total_images"], 3)
        self.assertEqual(stats2["annotated_images"], 0)
        self.assertEqual(sum(stats2["class_counts"].values()), 0)

        # 3. Slett ALLE treningsbilder -> 0 treningsbilder igjen, men verifiseringsbildet i verification_ai er urørt!
        deleted = self.guard.delete_all_train_images()
        self.assertEqual(deleted, 3)
        stats3 = self.guard.get_training_stats()
        self.assertEqual(stats3["total_images"], 0)
        self.assertEqual(stats3["annotated_images"], 0)
        self.assertEqual(stats3["verification_images"], 1)

        # 4. Slett all verifiseringsfasit og deretter alle verifiseringsbilder
        v_ic, v_bc = self.guard.clear_all_verification_boxes()
        self.assertEqual(v_ic, 1)
        self.assertGreater(v_bc, 0)
        self.assertEqual(self.guard.delete_all_verification_images(), 1)
        self.assertEqual(len(self.guard.list_verification_images()), 0)



    def test_move_resize_hit_priority_and_preserve_edited_boxes(self) -> None:
        """Verifiserer flytting, skalering, treff-prioritet (del over fjes) og at justerte bokser bevares ved trening."""
        # 1. Flytting bevarer eksakt bredde/høyde og holder seg innenfor bildekantene
        moved = compute_moved_box([50, 60, 110, 100], dx=25, dy=-15, img_w=320, img_h=240)
        self.assertEqual(moved, [75, 45, 135, 85])
        clamped = compute_moved_box([280, 210, 310, 235], dx=50, dy=40, img_w=320, img_h=240)
        self.assertEqual(clamped, [290, 215, 320, 240])
        self.assertEqual(clamped[2] - clamped[0], 30)
        self.assertEqual(clamped[3] - clamped[1], 25)

        # 2. Skalering fra hjørner/kanter respekterer minste størrelse og bildegrenser
        resized_se = compute_resized_box([50, 60, 110, 100], "se", ix=130, iy=120, img_w=320, img_h=240)
        self.assertEqual(resized_se, [50, 60, 130, 120])
        resized_nw = compute_resized_box([50, 60, 110, 100], "nw", ix=35, iy=42, img_w=320, img_h=240)
        self.assertEqual(resized_nw, [35, 42, 110, 100])
        resized_min = compute_resized_box([50, 60, 110, 100], "w", ix=109, iy=80, img_w=320, img_h=240)
        self.assertEqual(resized_min[2] - resized_min[0], 10)

        # 3. Treff-prioritet: klikk på Øye inni Fjes skal velge Øye (ikke Fjes), klikk på panne velger Fjes
        sample_boxes = [
            {"label": "fjes", "box": [100, 40, 220, 190]},
            {"label": "oye", "box": [125, 85, 155, 105]},
            {"label": "ore", "box": [88, 95, 108, 135], "side": "left"},
        ]
        self.assertEqual(find_best_box_at_point(sample_boxes, 140, 95), 1)   # Øye
        self.assertEqual(find_best_box_at_point(sample_boxes, 160, 55), 0)   # Panne -> Fjes
        self.assertIsNone(find_best_box_at_point(sample_boxes, 10, 10))      # Bakgrunn

        # 4. Flytting av øre over til høyre side av ansiktet oppdaterer side='right' automatisk
        sample_boxes[2]["box"] = [212, 95, 232, 135]
        sync_ear_sides(sample_boxes)
        self.assertEqual(sample_boxes[2]["side"], "right")

        # 5. Manuelt flyttet boks (edited=True) skal IKKE overskrives når trening kjøres!
        for i in range(3):
            img, boxes = _make_synthetic_person(seed=810 + i, skin_val=175)
            p = self.train_dir / f"edit_keep_{i}.jpg"
            cv2.imwrite(str(p), img)
            self.guard.register_train_image(p, pose_label=f"Pose {i}")
            if i == 0:
                boxes[0]["box"] = compute_moved_box(boxes[0]["box"], 6, -4, 320, 240)
                boxes[0]["edited"] = True
                expected_box = list(boxes[0]["box"])
            self.guard.set_train_boxes(p.name, boxes)

        det = SinglePersonFaceDetector()
        cfg = TrainingConfig(
            strong_augmentation=False,
            use_clahe=True,
            hard_negative_mining=False,
            augments_per_box=6,
            negatives_per_image=15,
            clean_burned_boxes=True,
            force_re_discover=True,
        )
        det.train_from_guard(self.guard, config=cfg)
        saved_after = self.guard.load_train_annotations()["images"]["edit_keep_0.jpg"]["boxes"]
        self.assertEqual(saved_after[0]["box"], expected_box)
        self.assertTrue(saved_after[0].get("edited"))



    def test_human_anatomy_cardinality_limits_per_face(self) -> None:
        """Garanterer at auto-detektering alltid overholder maks 2 øyne (1V+1H), 1 nese og 2 ører (1V+1H) per fjes."""
        face_box = [100, 40, 220, 190]  # mid_x = 160
        noisy_parts = [
            # 5 øyekandidater (3 venstre, 2 høyre)
            {"label": "oye", "box": [118, 86, 146, 104], "score": 0.91},
            {"label": "oye", "box": [122, 92, 148, 108], "score": 0.72},
            {"label": "oye", "box": [114, 118, 142, 134], "score": 0.65},
            {"label": "oye", "box": [174, 88, 202, 106], "score": 0.89},
            {"label": "oye", "box": [178, 118, 204, 134], "score": 0.60},
            # 3 nesekandidater (1 oppe i pannen over øynene, 2 under øynene)
            {"label": "nese", "box": [148, 52, 172, 74], "score": 0.99},   # Ugyldig: over øyelinjen!
            {"label": "nese", "box": [146, 106, 174, 142], "score": 0.86}, # Gyldig beste
            {"label": "nese", "box": [132, 112, 158, 146], "score": 0.70}, # Ekstra duplikat
            # 5 ørekandidater (2 venstre, 2 høyre, 1 oppå høyre øye)
            {"label": "ore", "box": [84, 96, 104, 138], "score": 0.84, "side": "left"},
            {"label": "ore", "box": [86, 104, 106, 146], "score": 0.61, "side": "left"},
            {"label": "ore", "box": [216, 98, 236, 140], "score": 0.82, "side": "right"},
            {"label": "ore", "box": [212, 108, 232, 148], "score": 0.59, "side": "right"},
            {"label": "ore", "box": [174, 88, 202, 106], "score": 0.95, "side": "right"},  # Overlapper øye -> må vekk!
        ]
        enforced = enforce_human_anatomy_limits(face_box, noisy_parts)
        eyes = [p for p in enforced if p["label"] == "oye"]
        noses = [p for p in enforced if p["label"] == "nese"]
        ears = [p for p in enforced if p["label"] == "ore"]

        self.assertLessEqual(len(eyes), 2)
        self.assertEqual(len(eyes), 2)
        self.assertEqual({e["side"] for e in eyes}, {"left", "right"})
        self.assertEqual(len(noses), 1)
        self.assertEqual(noses[0]["box"], [146, 106, 174, 142])  # Pannenese avvist!
        self.assertLessEqual(len(ears), 2)
        self.assertEqual(len(ears), 2)
        self.assertEqual({e["side"] for e in ears}, {"left", "right"})
        self.assertNotEqual(ears[0]["box"], [174, 88, 202, 106])
        self.assertNotEqual(ears[1]["box"], [174, 88, 202, 106])



    def test_nlm_scharr_otsu_and_explicit_shape_matching(self) -> None:
        """Verifiserer NLM-støyfjerning, Scharr+Otsu-Canny og form-matching mot hode-, øye- og neseform."""
        img, gt_boxes = _make_synthetic_person(seed=909, skin_val=175, bg_val=75, face_scale=1.0)
        rng = np.random.default_rng(909)
        noisy = np.clip(img.astype(np.int16) + rng.normal(0, 11.0, size=img.shape), 0, 255).astype(np.uint8)
        gray_noisy = cv2.cvtColor(noisy, cv2.COLOR_BGR2GRAY)

        # 1. NLM skal dempe støy i flate bakgrunnsområder samtidig som Otsu-kalibrert Canny bevarer hodekantene
        em = compute_scharr_otsu_canny(gray_noisy, use_nlm=True, nlm_strength=8.0)
        self.assertLess(float(np.std(em.gray_denoised[5:45, 5:45])), float(np.std(gray_noisy[5:45, 5:45])))
        self.assertGreater(em.otsu_threshold, 10.0)
        self.assertGreater(int(np.count_nonzero(em.edges)), 150)

        # 2. Antatt hodeform (egg-oval): ekte hodeboks må skåre klart høyere enn en flat bakgrunnsboks
        face_box = gt_boxes[0]["box"]
        sc_head, met_head = match_head_shape(em, face_box)
        sc_bg, _ = match_head_shape(em, [10, 10, 95, 120])
        self.assertGreater(sc_head, 0.50, f"Hode-oval score for lav: {sc_head} ({met_head})")
        self.assertGreater(sc_head, sc_bg + 0.20)

        # 3. Antatt øyeform (mandelbue + iris) og neseform (rygg + tipp + nesebor) i kanonisk ansikt
        fx1, fy1, fx2, fy2 = face_box
        f_roi = cv2.cvtColor(cv2.resize(noisy[fy1:fy2, fx1:fx2], (96, 112), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        f_maps = compute_scharr_otsu_canny(f_roi, use_nlm=True, nlm_strength=7.5)
        cheek_ref = float(np.percentile(f_maps.gray_denoised[54:74, 16:80], 68))

        eye_box = [b["box"] for b in gt_boxes if b["label"] == "oye"][0]
        eu = (0.5 * (eye_box[0] + eye_box[2]) - fx1) / float(fx2 - fx1)
        ev = (0.5 * (eye_box[1] + eye_box[3]) - fy1) / float(fy2 - fy1)
        sc_eye_true, _ = score_eye_almond_shape(f_maps, eu * 96.0, ev * 112.0, 24.0, 16.0, cheek_ref)
        sc_eye_cheek, _ = score_eye_almond_shape(f_maps, 26.0, 72.0, 24.0, 16.0, cheek_ref)
        self.assertGreater(sc_eye_true, sc_eye_cheek + 0.15)

        nose_box = [b["box"] for b in gt_boxes if b["label"] == "nese"][0]
        nu = (0.5 * (nose_box[0] + nose_box[2]) - fx1) / float(fx2 - fx1)
        ny1 = ((nose_box[1] - fy1) / float(fy2 - fy1)) * 112.0
        ny2 = ((nose_box[3] - fy1) / float(fy2 - fy1)) * 112.0
        sc_nose_true, _ = score_nose_geometry_shape(f_maps, nu * 96.0, ny1, ny2, 22.0, cheek_ref)
        self.assertGreater(sc_nose_true, 0.30)

        # 4. Diagnostikk-forhåndsvisning tegnes rent med samme dimensjon
        vis = make_shape_edge_preview(noisy, boxes=gt_boxes)
        self.assertEqual(vis.shape, noisy.shape)

    def test_stratified_pose_training_and_pose_inference(self) -> None:
        """Verifiserer rotasjons-stratifisert trening (0°/20°/45°/75°/opp/ned), speiling og nærmeste-fallback."""
        from src.pose_strata import POSE_STRATA, find_nearest_stratum, infer_pose_stratum, is_right_yaw_stratum

        # Lag et syntetisk 1-person-treningssett med frontal, 20°-vridning, opp og ned (bevisst 0 bilder i 45°/75° for å teste nærmeste-fallback!)
        pose_defs = [
            ("p01_frontal_a", 0, 0),
            ("p01_frontal_b", 0, 0),
            ("p03_left_a", -12, 0),
            ("p03_left_b", -14, 0),
            ("p05_right_a", 12, 0),
            ("p05_right_b", 14, 0),
            ("p07_up_a", 0, -11),
            ("p07_up_b", 0, -10),
            ("p08_down_a", 0, 11),
            ("p08_down_b", 0, 10),
        ]
        for idx, (tag, fx_sh, fy_sh) in enumerate(pose_defs):
            img, boxes = _make_synthetic_person(
                seed=600 + idx,
                skin_val=172 - (idx % 3) * 6,
                bg_val=72 + (idx % 4) * 5,
                feature_shift_x=fx_sh,
                feature_shift_y=fy_sh,
            )
            p = self.train_dir / f"person1_{tag}.jpg"
            cv2.imwrite(str(p), img)
            self.guard.register_train_image(p, pose_label=tag)
            self.guard.set_train_boxes(p.name, boxes)

            st_meta, _ = infer_pose_stratum(filename=p.name, boxes=boxes)
            self.assertIn(st_meta, POSE_STRATA)

        det = SinglePersonFaceDetector()
        cfg = TrainingConfig(
            strong_augmentation=False,
            use_clahe=True,
            hard_negative_mining=False,
            stratified_pose_training=True,
            auto_tune_reg=False,
            augments_per_box=6,
            negatives_per_image=16,
        )
        meta = det.train_from_guard(self.guard, config=cfg)
        self.assertTrue(meta["stratified_pose_training"])
        counts = meta["pose_strata_counts"]
        self.assertGreaterEqual(counts["frontal"], 2)
        self.assertGreaterEqual(counts["look_up"], 2)
        self.assertGreaterEqual(counts["look_down"], 2)
        self.assertGreaterEqual(counts["yaw_left_20"] + counts["yaw_left_45"], 2)
        self.assertGreaterEqual(counts["yaw_right_20"] + counts["yaw_right_45"], 2)

        # Verifiser nærmeste-fallback: tomme 75°-strata skal automatisk arve nærmeste trente rotasjonsgrad!
        self.assertEqual(counts["yaw_left_75"], 0)
        self.assertIn("yaw_left_75", meta["pose_strata_fallback"])
        fb_l75 = meta["pose_strata_fallback"]["yaw_left_75"]
        self.assertIn(fb_l75["source"], ("yaw_left_45", "yaw_left_20"))
        res_l75 = det.resolve_pose_stratum("yaw_left_75", cls_name="fjes")
        self.assertIsNotNone(res_l75)
        self.assertEqual(res_l75[0], fb_l75["source"])

        # Verifiser ren nærmeste-søkelogikk på tynt sett (kun frontal + V20°)
        self.assertEqual(find_nearest_stratum("yaw_right_75", ["frontal", "yaw_left_20"], allow_mirror=True)[:2], ("yaw_left_20", True))
        self.assertEqual(find_nearest_stratum("look_up", ["frontal", "yaw_left_20"], allow_mirror=True)[:2], ("frontal", False))

        # Lagre og last inn igjen – pose-eksperter, priorer og fallback-tabell må overleve serialisering!
        model_path = self.tmp / "stratified_model.npz"
        det.save(model_path)
        det2 = SinglePersonFaceDetector()
        det2.load(model_path)
        self.assertEqual(set(det2.trained_pose_strata()), set(det.trained_pose_strata()))
        self.assertIn("look_up", det2.pose_spatial_priors)
        self.assertIn("look_down", det2.pose_spatial_priors)
        self.assertIn("yaw_left_75", det2.pose_strata_fallback)

        # Test prediksjon på høyre-vridd ansikt (skal velge høyre rotasjons-stratum og positiv yaw_deg)
        img_right, _ = _make_synthetic_person(seed=699, skin_val=135, bg_val=180, feature_shift_x=13)
        preds_r = det2.detect(img_right, face_threshold=0.45, part_threshold=0.42, strict_anatomy=False)
        faces_r = [d for d in preds_r if d["label"] == "fjes"]
        self.assertEqual(len(faces_r), 1)
        self.assertTrue(
            is_right_yaw_stratum(str(faces_r[0].get("pose_stratum"))),
            f"Forventet høyre rotasjons-stratum, fikk {faces_r[0].get('pose_stratum')}",
        )
        self.assertGreater(float(faces_r[0].get("yaw_deg", 0.0)), 8.0)


if __name__ == "__main__":
    unittest.main()
