"""Hovedapplikasjon i Tkinter for 1-person trenbar ansikts- og delsdetektor (v4).

Null manuell annotering:
- Bruker innebygd forhåndskunnskap (AnatomicalPriorEngine) om fysiske og fotometriske
  egenskaper ved Fjes, Øyne, Nese og Øre for å oppdage treningsdelene automatisk.
- Kryss-sjekker HOG-deteksjoner mot de samme anatomiske egenskapene under Live Deteksjon
  og Verifisering for å avvise hender, armer og bakgrunnsstøy.
- Kollisjonsfri, ryddig etikettplassering og WCAG AAA-kontrasttemaer.
"""

from __future__ import annotations

import os
import platform
import subprocess
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional, Set

import cv2
import numpy as np
from PIL import Image, ImageTk

from ..anatomy_priors import AnatomicalPriorEngine
from ..shape_edge_engine import make_shape_edge_preview
from ..box_cleaner import AnnotationBoxCleaner
from ..camera import WebcamManager
from ..config import (
    CLASS_META,
    CLASSES,
    DEFAULT_MODEL_PATH,
    DEFAULT_THEME,
    MODELS_DIR,
    THEMES,
    TRAIN_DIR,
    VERIFY_DIR,
)
from ..dataset_guard import DatasetGuard, TrainingDataPolicyError
from ..detector import SinglePersonFaceDetector, TrainingConfig
from ..evaluation import evaluate_predictions, run_contrast_stress_test
from ..pose_guidance import (
    POSE_SPECS,
    HeadPoseVerifier,
    PoseVerificationResult,
    draw_pose_guidance_overlay,
)
from ..preprocessing import (
    ContrastSettings,
    analyze_image_quality,
    apply_contrast_pipeline,
    make_gradient_contrast_view,
    make_split_comparison,
)
from .theme import ThemeManager, draw_detections_bgr
from .widgets import AnnotationCanvas, QualityMeter, ScrollableFrame


class FaceTrainerApp:
    """Hovedvindu for Ansikts- og Delsdetektor (1 person -> generalisering, null manuell merking)."""

    AUTO_HOLD_SECONDS = 0.85
    AUTO_COOLDOWN_SECONDS = 1.8

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Ansikts- og Delsdetektor (1 Person -> Generalisering, Auto-Anatomi)")
        self.root.geometry("1200x745")
        self.root.minsize(980, 630)

        self.guard = DatasetGuard()
        self.detector = SinglePersonFaceDetector()
        self.webcam = WebcamManager()
        self.pose_verifier = HeadPoseVerifier()
        self.anatomy = AnatomicalPriorEngine()
        self.box_cleaner = AnnotationBoxCleaner()
        self.theme_mgr = ThemeManager(self.root, theme_name=DEFAULT_THEME, large_text=False)

        self.theme_var = tk.StringVar(value=DEFAULT_THEME)
        self.large_text_var = tk.BooleanVar(value=False)

        # Kontrast- & kamerainnstillinger
        self.use_clahe_var = tk.BooleanVar(value=True)
        self.clahe_clip_var = tk.DoubleVar(value=2.6)
        self.gamma_var = tk.DoubleVar(value=1.0)
        self.alpha_var = tk.DoubleVar(value=1.0)
        self.beta_var = tk.DoubleVar(value=0.0)
        self.mirror_var = tk.BooleanVar(value=True)
        self.cam_index_var = tk.IntVar(value=0)
        self.cam_view_mode = tk.StringVar(value="Forbehandlet (Kontrast)")

        # Pose-veiledning og verifisering
        self.show_guide_var = tk.BooleanVar(value=True)
        self.require_verified_var = tk.BooleanVar(value=True)
        self.auto_capture_var = tk.BooleanVar(value=True)
        self.pose_idx = 0
        self.completed_poses: Set[int] = set()
        self._countdown_active = False
        self._last_raw_frame: Optional[np.ndarray] = None
        self._last_quality: dict = {}
        self._last_pose_result: Optional[PoseVerificationResult] = None
        self._hold_accum: float = 0.0
        self._last_tick_at: float = time.perf_counter()
        self._last_auto_capture_at: float = 0.0
        self._capture_flash_until: float = 0.0

        # Auto-oppdaging & Trening (Fane 2)
        self.train_files: List[Path] = []
        self.train_current_name: Optional[str] = None
        self.train_current_bgr: Optional[np.ndarray] = None
        self.train_clahe_preview_var = tk.BooleanVar(value=True)
        self.train_edge_shape_preview_var = tk.BooleanVar(value=False)
        self.train_edit_mode_var = tk.StringVar(value="move")
        self.train_draw_class_var = tk.StringVar(value="oye")
        self.train_strong_aug_var = tk.BooleanVar(value=True)
        self.train_clahe_var = tk.BooleanVar(value=True)
        self.train_hnm_var = tk.BooleanVar(value=True)
        self.train_stratified_var = tk.BooleanVar(value=True)
        self.train_clean_correct_var = tk.BooleanVar(value=True)
        self._training_in_progress = False

        # Live deteksjon (Fane 3)
        self.live_face_thr_var = tk.DoubleVar(value=0.58)
        self.live_part_thr_var = tk.DoubleVar(value=0.54)
        self.live_geom_w_var = tk.DoubleVar(value=0.50)
        self.live_clahe_var = tk.BooleanVar(value=True)
        self.live_strict_anatomy_var = tk.BooleanVar(value=True)
        self.live_compact_labels_var = tk.BooleanVar(value=False)
        self.live_max_faces_var = tk.IntVar(value=1)
        self.live_view_mode = tk.StringVar(value="Vanlig")
        self._live_detect_busy = False
        self._live_last_dets: List[dict] = []
        self._live_last_ms: float = 0.0
        self._live_display_bgr: Optional[np.ndarray] = None

        # Verifisering (Fane 4 – AI-bilder)
        self.ver_files: List[Path] = []
        self.ver_current_name: Optional[str] = None
        self.ver_current_bgr: Optional[np.ndarray] = None
        self.ver_class_var = tk.StringVar(value="fjes")
        self.ver_clahe_var = tk.BooleanVar(value=True)
        self.ver_strict_anatomy_var = tk.BooleanVar(value=True)
        self.ver_auto_clean_boxes_var = tk.BooleanVar(value=True)
        self.ver_face_thr_var = tk.DoubleVar(value=0.55)
        self.ver_part_thr_var = tk.DoubleVar(value=0.52)
        self.ver_geom_w_var = tk.DoubleVar(value=0.50)

        self._cam_photo: Optional[ImageTk.PhotoImage] = None
        self._live_photo: Optional[ImageTk.PhotoImage] = None
        self._train_photo: Optional[ImageTk.PhotoImage] = None
        self._theme_widgets: List[tuple] = []
        self._check_row_labels: List[ttk.Label] = []

        if DEFAULT_MODEL_PATH.exists():
            try:
                self.detector.load(DEFAULT_MODEL_PATH)
            except Exception:
                pass

        self._build_ui()
        self._bind_shortcuts()
        self._apply_all_themes()
        self._refresh_all_lists()
        self._update_status_badges()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._ui_tick()

    # =========================================================================
    # UI-OPPBYGGING (4 RYDDIGE FANER – INGEN MANUELL ANNOTERING!)
    # =========================================================================

    def _build_ui(self) -> None:
        topbar = ttk.Frame(self.root, style="Panel.TFrame", padding=(12, 8))
        topbar.pack(fill="x", side="top")

        left_tb = ttk.Frame(topbar, style="Panel.TFrame")
        left_tb.pack(side="left", fill="x", expand=True)
        ttk.Label(
            left_tb,
            text="Ansikts- & Delsdetektor (Auto-Anatomi, 1 Person)",
            style="Title.TLabel",
        ).pack(side="left")

        self.guard_badge = ttk.Label(left_tb, text="", style="Success.TLabel")
        self.guard_badge.pack(side="left", padx=(16, 8))

        self.model_badge = ttk.Label(left_tb, text="", style="Warning.TLabel")
        self.model_badge.pack(side="left", padx=(8, 8))

        right_tb = ttk.Frame(topbar, style="Panel.TFrame")
        right_tb.pack(side="right")

        ttk.Label(right_tb, text="Kontrasttema:", style="Panel.TLabel").pack(side="left", padx=(0, 6))
        theme_combo = ttk.Combobox(
            right_tb,
            textvariable=self.theme_var,
            values=list(THEMES.keys()),
            state="readonly",
            width=20,
        )
        theme_combo.pack(side="left", padx=(0, 10))
        theme_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_theme_change())

        ttk.Checkbutton(
            right_tb,
            text="Stor tekst",
            variable=self.large_text_var,
            command=self._on_theme_change,
        ).pack(side="left")

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=(6, 4))
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        self.tab_capture = ttk.Frame(self.notebook)
        self.tab_train = ttk.Frame(self.notebook)
        self.tab_live = ttk.Frame(self.notebook)
        self.tab_verify = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_capture, text="1. Kamera & Opptak")
        self.notebook.add(self.tab_train, text="2. Auto-Anatomi & Trening")
        self.notebook.add(self.tab_live, text="3. Live Deteksjon")
        self.notebook.add(self.tab_verify, text="4. Verifisering (AI-bilder)")

        self._build_capture_tab()
        self._build_train_tab()
        self._build_live_tab()
        self._build_verify_tab()

        status_bar = ttk.Frame(self.root, style="Panel.TFrame", padding=(12, 4))
        status_bar.pack(fill="x", side="bottom")
        self.status_var = tk.StringVar(
            value="Klar. Ta 12–18 bilder av deg selv i fane 1 – deler oppdages automatisk uten manuell tegning!"
        )
        ttk.Label(status_bar, textvariable=self.status_var, style="Muted.TLabel").pack(side="left")

    # ---------- FANE 1: KAMERA, VISUELL VEILEDNING & POSE-VERIFISERING ----------

    def _build_capture_tab(self) -> None:
        container = ttk.Frame(self.tab_capture, padding=8)
        container.pack(fill="both", expand=True)

        left = ttk.Frame(container, style="Panel.TFrame", padding=8)
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))

        self.cam_canvas = tk.Canvas(left, highlightthickness=2)
        self.cam_canvas.pack(fill="both", expand=True)
        self._theme_widgets.append(("canvas", self.cam_canvas))

        pose_box = ttk.LabelFrame(left, text="Visuell Posingsguide & Verifisering (samme 1 person)", padding=8)
        pose_box.pack(fill="x", pady=(8, 6))

        p_top = ttk.Frame(pose_box, style="Panel.TFrame")
        p_top.pack(fill="x")
        self.pose_title_lbl = ttk.Label(p_top, text="", style="Title.TLabel")
        self.pose_title_lbl.pack(side="left")

        ttk.Button(p_top, text="Neste ->", command=lambda: self._step_pose(1)).pack(side="right", padx=(4, 0))
        ttk.Button(p_top, text="<- Forrige", command=lambda: self._step_pose(-1)).pack(side="right", padx=(4, 0))
        self.pose_done_lbl = ttk.Label(p_top, text="", style="Success.TLabel")
        self.pose_done_lbl.pack(side="right", padx=(0, 10))

        self.pose_desc_lbl = ttk.Label(pose_box, text="", style="Muted.TLabel", wraplength=700)
        self.pose_desc_lbl.pack(anchor="w", pady=(4, 0))

        btn_row = ttk.Frame(left, style="Panel.TFrame")
        btn_row.pack(fill="x", pady=(4, 0))

        self.btn_cam_toggle = ttk.Button(btn_row, text="Start Webkamera", style="Accent.TButton", command=self._toggle_camera)
        self.btn_cam_toggle.pack(side="left", padx=(0, 6))

        self.btn_snap = ttk.Button(btn_row, text="Ta bilde (Mellomrom)", style="Accent.TButton", command=self._capture_snapshot)
        self.btn_snap.pack(side="left", padx=(0, 6))

        self.btn_timer_snap = ttk.Button(btn_row, text="3 sek nedtelling", command=self._capture_with_countdown)
        self.btn_timer_snap.pack(side="left", padx=(0, 6))

        ttk.Button(btn_row, text="Kalibrer nøytral (C)", command=self._manual_calibrate).pack(side="left", padx=(0, 6))
        ttk.Button(btn_row, text="Importer eget bilde...", command=self._import_train_image).pack(side="right")

        self.cap_sidebar = ScrollableFrame(container, width=360)
        self.cap_sidebar.pack(side="right", fill="y")
        sb = self.cap_sidebar.inner

        f_pose_ver = ttk.LabelFrame(sb, text="Sanntids Pose-verifisering", padding=8)
        f_pose_ver.pack(fill="x", padx=6, pady=(4, 8))

        self.pose_ver_banner = ttk.Label(
            f_pose_ver,
            text="Start webkameraet for live pose-sjekk.",
            style="Warning.TLabel",
            wraplength=310,
        )
        self.pose_ver_banner.pack(anchor="w", pady=(0, 4))

        self.pose_cal_lbl = ttk.Label(
            f_pose_ver,
            text="Referanse: Ikke kalibrert (ta Pose 1 eller trykk C)",
            style="Muted.TLabel",
            wraplength=310,
        )
        self.pose_cal_lbl.pack(anchor="w", pady=(0, 4))

        self.pose_telemetry_lbl = ttk.Label(
            f_pose_ver,
            text="Skala: –  |  Senter: –",
            style="Muted.TLabel",
        )
        self.pose_telemetry_lbl.pack(anchor="w", pady=(0, 6))

        self.checks_frame = ttk.Frame(f_pose_ver, style="Panel.TFrame")
        self.checks_frame.pack(fill="x", pady=(0, 6))

        ttk.Checkbutton(f_pose_ver, text="Vis visuell hode-veiledning (oval, piler)", variable=self.show_guide_var).pack(anchor="w", pady=1)
        ttk.Checkbutton(f_pose_ver, text="Auto-opptak når verifisert pose holdes (0,85 s)", variable=self.auto_capture_var).pack(anchor="w", pady=1)
        ttk.Checkbutton(f_pose_ver, text="Krev verifisert pose før manuelt opptak", variable=self.require_verified_var).pack(anchor="w", pady=1)

        f_cam = ttk.LabelFrame(sb, text="Kamera & Visning", padding=8)
        f_cam.pack(fill="x", padx=6, pady=(0, 8))

        row_dev = ttk.Frame(f_cam, style="Panel.TFrame")
        row_dev.pack(fill="x", pady=2)
        ttk.Label(row_dev, text="Kamera-ID:", style="Panel.TLabel").pack(side="left")
        ttk.Combobox(row_dev, textvariable=self.cam_index_var, values=[0, 1, 2, 3], state="readonly", width=5).pack(side="left", padx=6)
        ttk.Checkbutton(row_dev, text="Speilvend", variable=self.mirror_var).pack(side="right")

        ttk.Label(f_cam, text="Visningsmodus (kontrastinnsyn):", style="Panel.TLabel").pack(anchor="w", pady=(6, 2))
        ttk.Combobox(
            f_cam,
            textvariable=self.cam_view_mode,
            values=["Original", "Forbehandlet (Kontrast)", "Split Før/Etter", "HOG / Kant-kontrast"],
            state="readonly",
        ).pack(fill="x")

        f_qual = ttk.LabelFrame(sb, text="Sanntids Bildekvalitet & Kontrast", padding=8)
        f_qual.pack(fill="x", padx=6, pady=(0, 8))

        self.meter_bright = QualityMeter(f_qual, "Lysstyrke")
        self.meter_bright.pack(fill="x", pady=(0, 6))
        self.meter_contrast = QualityMeter(f_qual, "Kontrast (RMS)")
        self.meter_contrast.pack(fill="x", pady=(0, 6))
        self.meter_sharp = QualityMeter(f_qual, "Skarphet")
        self.meter_sharp.pack(fill="x")

        f_con = ttk.LabelFrame(sb, text="Kontrast- & Lysforbedring", padding=8)
        f_con.pack(fill="x", padx=6, pady=(0, 8))

        ttk.Checkbutton(f_con, text="Auto-CLAHE (anbefalt i ujevnt lys)", variable=self.use_clahe_var).pack(anchor="w")
        self._add_slider(f_con, "CLAHE-styrke:", self.clahe_clip_var, 1.0, 5.0, "{:.1f}")
        self._add_slider(f_con, "Gamma (skyggeløft):", self.gamma_var, 0.45, 2.20, "{:.2f}")
        self._add_slider(f_con, "Kontrast (alpha):", self.alpha_var, 0.50, 2.00, "{:.2f}")
        self._add_slider(f_con, "Lysstyrke (beta):", self.beta_var, -60.0, 60.0, "{:+.0f}")
        ttk.Button(f_con, text="Tilbakestill kontrast", command=self._reset_contrast).pack(fill="x", pady=(6, 0))

        f_cnt = ttk.LabelFrame(sb, text="Opptaksstatus (kun 1 person)", padding=8)
        f_cnt.pack(fill="x", padx=6, pady=(0, 6))
        self.cap_count_lbl = ttk.Label(f_cnt, text="", style="Panel.TLabel", wraplength=310)
        self.cap_count_lbl.pack(anchor="w")

        self._update_pose_ui()

    # ---------- FANE 2: AUTO-ANATOMI & TRENING (NULL MANUELL MERKING!) ----------

    def _build_train_tab(self) -> None:
        container = ttk.Frame(self.tab_train, padding=8)
        container.pack(fill="both", expand=True)

        # Venstre: Liste over opptak (1 person) + auto-oppdaging + sletting av annoteringer/bilder
        left = ttk.Frame(container, style="Panel.TFrame", padding=8, width=270)
        left.pack(side="left", fill="y", padx=(0, 8))
        left.pack_propagate(False)

        ttk.Label(left, text="Opptak (1 person)", style="Title.TLabel").pack(anchor="w", pady=(0, 4))
        ttk.Label(
            left,
            text="Ingen manuell merking! Appen sjekker fjes, øyne, nese og ører automatisk.",
            style="Muted.TLabel",
            wraplength=245,
        ).pack(anchor="w", pady=(0, 6))

        ttk.Button(
            left,
            text="Auto-Anatomi & korriger alle",
            style="Accent.TButton",
            command=self._run_auto_discover_all,
        ).pack(fill="x", pady=(0, 6))

        lw = ttk.Frame(left, style="Panel.TFrame")
        lw.pack(fill="both", expand=True)
        self.train_listbox = tk.Listbox(lw, exportselection=False, activestyle="none", borderwidth=1)
        tsb = ttk.Scrollbar(lw, orient="vertical", command=self.train_listbox.yview)
        self.train_listbox.configure(yscrollcommand=tsb.set)
        self.train_listbox.pack(side="left", fill="both", expand=True)
        tsb.pack(side="right", fill="y")
        self.train_listbox.bind("<<ListboxSelect>>", self._on_train_img_select)
        self._theme_widgets.append(("listbox", self.train_listbox))

        ttk.Button(left, text="Rens & korriger valgt bilde", command=self._clean_and_correct_selected_train).pack(fill="x", pady=(6, 3))
        ttk.Button(left, text="Hopp over / Ta med i trening", command=self._toggle_exclude_train_img).pack(fill="x", pady=(0, 6))

        f_del = ttk.LabelFrame(left, text="Sletting & Nullstilling", padding=6)
        f_del.pack(fill="x", pady=(0, 2))
        ttk.Button(f_del, text="Slett annoteringer (valgt bilde)", command=self._clear_selected_train_annotations).pack(fill="x", pady=2)
        ttk.Button(f_del, text="Slett ALLE annoteringer", command=self._clear_all_train_annotations).pack(fill="x", pady=2)
        row_del_img = ttk.Frame(f_del, style="Panel.TFrame")
        row_del_img.pack(fill="x", pady=(4, 0))
        ttk.Button(row_del_img, text="Slett bilde", style="Danger.TButton", command=self._delete_train_image).pack(side="left", expand=True, fill="x", padx=(0, 3))
        ttk.Button(row_del_img, text="Slett ALLE bilder", style="Danger.TButton", command=self._delete_all_train_images).pack(side="right", expand=True, fill="x", padx=(3, 0))

        # Midt: Forhåndsvisning av auto-oppdagede anatomiske deler + logg
        mid = ttk.Frame(container, style="Panel.TFrame", padding=8)
        mid.pack(side="left", fill="both", expand=True, padx=(0, 8))

        prev_top = ttk.Frame(mid, style="Panel.TFrame")
        prev_top.pack(fill="x", pady=(0, 4))
        self.train_preview_title = ttk.Label(prev_top, text="Forhåndsvisning av Auto-Anatomi", style="Title.TLabel")
        self.train_preview_title.pack(side="left")
        ttk.Checkbutton(
            prev_top,
            text="Kant/Form (NLM + Scharr/Otsu)",
            variable=self.train_edge_shape_preview_var,
            command=self._render_train_preview,
        ).pack(side="right", padx=(8, 0))
        ttk.Checkbutton(
            prev_top,
            text="CLAHE-visning",
            variable=self.train_clahe_preview_var,
            command=self._render_train_preview,
        ).pack(side="right")

        self.train_preview_canvas = AnnotationCanvas(
            mid,
            on_boxes_changed=self._on_train_boxes_changed,
            allow_drawing=False,
            allow_editing=True,
            empty_text="Ta bilder i fane 1 – Auto-Anatomi merker dem automatisk her.\nDeretter kan du dra i boksene for å flytte eller endre størrelse.",
        )
        self.train_preview_canvas.pack(fill="both", expand=True)

        # Kompakt verktøylinje for å flytte, skalere eller legge til manglende boks i etterkant
        edit_bar = ttk.Frame(mid, style="Panel.TFrame")
        edit_bar.pack(fill="x", pady=(6, 2))
        ttk.Radiobutton(
            edit_bar,
            text="Flytt / Juster",
            variable=self.train_edit_mode_var,
            value="move",
            command=self._on_train_edit_mode_change,
        ).pack(side="left", padx=(0, 8))
        ttk.Radiobutton(
            edit_bar,
            text="Tegn ny:",
            variable=self.train_edit_mode_var,
            value="draw",
            command=self._on_train_edit_mode_change,
        ).pack(side="left", padx=(0, 4))
        for cls in CLASSES:
            ttk.Radiobutton(
                edit_bar,
                text=CLASS_META[cls]["label"],
                variable=self.train_draw_class_var,
                value=cls,
                command=self._on_train_draw_class_change,
            ).pack(side="left", padx=2)
        ttk.Button(edit_bar, text="Slett boks", command=self.train_preview_canvas.delete_selected).pack(side="right", padx=(4, 0))
        ttk.Button(edit_bar, text="Angre (Ctrl+Z)", command=self.train_preview_canvas.undo_last).pack(side="right")

        ttk.Label(
            mid,
            text="Dra i en boks for å flytte • Dra i hjørner/kanter for å endre størrelse • Piltaster: finjuster (Shift=10px) • Høyreklikk/Del: slett",
            style="Muted.TLabel",
            wraplength=600,
        ).pack(anchor="w", pady=(2, 2))

        self.train_anatomy_summary = ttk.Label(
            mid,
            text="Velg et opptak til venstre for å se eller justere fjes, øyne, nese og øre.",
            style="Muted.TLabel",
            wraplength=580,
        )
        self.train_anatomy_summary.pack(anchor="w", pady=(2, 6))

        ttk.Label(mid, text="Treningslogg & Rapport", style="Panel.TLabel").pack(anchor="w")
        self.train_log = tk.Text(mid, height=10, wrap="word", state="disabled", borderwidth=1, relief="solid")
        log_sb = ttk.Scrollbar(mid, orient="vertical", command=self.train_log.yview)
        self.train_log.configure(yscrollcommand=log_sb.set)
        self.train_log.pack(side="left", fill="both", expand=True)
        log_sb.pack(side="right", fill="y")
        self._theme_widgets.append(("text", self.train_log))

        # Høyre: Trening, Datavakt og Modell
        self.train_sidebar = ScrollableFrame(container, width=340)
        self.train_sidebar.pack(side="right", fill="y")
        sb = self.train_sidebar.inner

        f_guard = ttk.LabelFrame(sb, text="Datavern-vakt (1-person regel)", padding=8)
        f_guard.pack(fill="x", padx=6, pady=(4, 8))
        self.train_guard_lbl = ttk.Label(f_guard, text="", style="Success.TLabel", wraplength=295)
        self.train_guard_lbl.pack(anchor="w")
        ttk.Label(
            f_guard,
            text="AI-bilder fra Gemini er låst i data/verification_ai/ og kan ALDRI inngå i trening.",
            style="Muted.TLabel",
            wraplength=295,
        ).pack(anchor="w", pady=(4, 0))

        f_ready = ttk.LabelFrame(sb, text="Auto-oppdaget treningsstatus", padding=8)
        f_ready.pack(fill="x", padx=6, pady=(0, 8))
        self.train_ready_lbl = ttk.Label(f_ready, text="", style="Panel.TLabel", justify="left", wraplength=295)
        self.train_ready_lbl.pack(anchor="w")

        f_opts = ttk.LabelFrame(sb, text="Treningsinnstillinger", padding=8)
        f_opts.pack(fill="x", padx=6, pady=(0, 8))
        ttk.Checkbutton(f_opts, text="Sterk identitetsbrytende augmentering", variable=self.train_strong_aug_var).pack(anchor="w", pady=2)
        ttk.Checkbutton(f_opts, text="Auto-CLAHE kontrastnormalisering", variable=self.train_clahe_var).pack(anchor="w", pady=2)
        ttk.Checkbutton(f_opts, text="Hard Negative Mining (2 runder)", variable=self.train_hnm_var).pack(anchor="w", pady=2)
        ttk.Checkbutton(
            f_opts,
            text="Rotasjons-stratifisert trening (0° / 20° / 45° / 75° / opp / ned)",
            variable=self.train_stratified_var,
        ).pack(anchor="w", pady=2)
        ttk.Checkbutton(
            f_opts,
            text="Rens brente firkanter (bevarer dine flyttede bokser)",
            variable=self.train_clean_correct_var,
        ).pack(anchor="w", pady=2)

        self.btn_start_train = ttk.Button(
            sb,
            text="Start trening (0 manuell merking!)",
            style="Accent.TButton",
            command=self._start_training,
        )
        self.btn_start_train.pack(fill="x", padx=6, pady=(2, 6))

        self.train_progress = ttk.Progressbar(sb, mode="determinate", maximum=100)
        self.train_progress.pack(fill="x", padx=6, pady=(0, 4))
        self.train_prog_lbl = ttk.Label(sb, text="Klar til trening.", style="Muted.TLabel", wraplength=300)
        self.train_prog_lbl.pack(anchor="w", padx=6, pady=(0, 8))

        mod_row = ttk.Frame(sb, style="Panel.TFrame")
        mod_row.pack(fill="x", padx=6, pady=(0, 6))
        ttk.Button(mod_row, text="Lagre modell...", command=self._save_model_dialog).pack(side="left", expand=True, fill="x", padx=(0, 4))
        ttk.Button(mod_row, text="Last modell...", command=self._load_model_dialog).pack(side="right", expand=True, fill="x", padx=(4, 0))

        self._append_train_log(
            "Null-annoterings arbeidsflyt:\n"
            "1. Ta 12–18 bilder av deg selv i Fane 1 (visuell oval + auto-opptak).\n"
            "2. Appen sjekker automatisk hvert bilde mot anatomiske egenskaper for Fjes, Øye, Nese og Øre.\n"
            "3. Klikk 'Start trening' her – ingen bokser trenger å tegnes manuelt!\n"
            "4. Test modellen i Fane 3 (Live) og Fane 4 (4 medfølgende Gemini AI-bilder).\n"
        )

    # ---------- FANE 3: LIVE DETEKSJON (RYDDIG + ANATOMI-KRYSSJEKK) ----------

    def _build_live_tab(self) -> None:
        container = ttk.Frame(self.tab_live, padding=8)
        container.pack(fill="both", expand=True)

        left = ttk.Frame(container, style="Panel.TFrame", padding=8)
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))

        self.live_canvas = tk.Canvas(left, highlightthickness=2)
        self.live_canvas.pack(fill="both", expand=True)
        self._theme_widgets.append(("canvas", self.live_canvas))

        bar = ttk.Frame(left, style="Panel.TFrame")
        bar.pack(fill="x", pady=(8, 0))
        self.btn_live_cam = ttk.Button(bar, text="Start Webkamera", style="Accent.TButton", command=self._toggle_camera)
        self.btn_live_cam.pack(side="left", padx=(0, 8))
        ttk.Button(bar, text="Lagre øyeblikksbilde...", command=self._save_live_snapshot).pack(side="left")
        self.live_fps_lbl = ttk.Label(bar, text="FPS: – | Deteksjon: – ms", style="Muted.TLabel")
        self.live_fps_lbl.pack(side="right")

        self.live_sidebar = ScrollableFrame(container, width=335)
        self.live_sidebar.pack(side="right", fill="y")
        sb = self.live_sidebar.inner

        f_clean = ttk.LabelFrame(sb, text="Anti-kaos & Anatomi-verifisering", padding=8)
        f_clean.pack(fill="x", padx=6, pady=(4, 8))
        ttk.Checkbutton(
            f_clean,
            text="Streng anatomisjekk (avviser hender & bakgrunn)",
            variable=self.live_strict_anatomy_var,
        ).pack(anchor="w", pady=2)
        ttk.Checkbutton(
            f_clean,
            text="Kompakte etiketter (uten prosent)",
            variable=self.live_compact_labels_var,
        ).pack(anchor="w", pady=2)

        row_mf = ttk.Frame(f_clean, style="Panel.TFrame")
        row_mf.pack(fill="x", pady=(4, 0))
        ttk.Label(row_mf, text="Maks antall fjes:", style="Panel.TLabel").pack(side="left")
        ttk.Combobox(row_mf, textvariable=self.live_max_faces_var, values=[1, 2, 3], state="readonly", width=5).pack(side="right")

        f_det = ttk.LabelFrame(sb, text="Deteksjonsparametre", padding=8)
        f_det.pack(fill="x", padx=6, pady=(0, 8))
        self._add_slider(f_det, "Terskel – Fjes:", self.live_face_thr_var, 0.30, 0.90, "{:.2f}")
        self._add_slider(f_det, "Terskel – Øye/Nese/Øre:", self.live_part_thr_var, 0.30, 0.90, "{:.2f}")
        self._add_slider(f_det, "Geometri-prior vekt:", self.live_geom_w_var, 0.0, 1.2, "{:.2f}")

        ttk.Checkbutton(f_det, text="Auto-CLAHE kontrastutjevning", variable=self.live_clahe_var).pack(anchor="w", pady=(6, 4))
        ttk.Label(f_det, text="Bakgrunnsvisning:", style="Panel.TLabel").pack(anchor="w")
        ttk.Combobox(
            f_det,
            textvariable=self.live_view_mode,
            values=["Vanlig", "Kontrastforbehandlet", "HOG / Kant-kontrast"],
            state="readonly",
        ).pack(fill="x", pady=(2, 0))

        f_res = ttk.LabelFrame(sb, text="Verifisert i nåværende bilde", padding=8)
        f_res.pack(fill="x", padx=6, pady=(0, 8))
        self.live_summary_lbl = ttk.Label(f_res, text="Start webkamera og tren/last en modell.", style="Panel.TLabel", justify="left", wraplength=290)
        self.live_summary_lbl.pack(anchor="w")

        f_leg = ttk.LabelFrame(sb, text="Fargeforklaring (fargeblind-sikker)", padding=8)
        f_leg.pack(fill="x", padx=6, pady=(0, 6))
        self.live_swatches: Dict[str, tk.Label] = {}
        for cls in CLASSES:
            row = ttk.Frame(f_leg, style="Panel.TFrame")
            row.pack(fill="x", pady=2)
            sw = tk.Label(row, text="   ", width=3, relief="solid", bd=1)
            sw.pack(side="left", padx=(0, 8))
            self.live_swatches[cls] = sw
            ttk.Label(row, text=CLASS_META[cls]["label"], style="Panel.TLabel").pack(side="left")

    # ---------- FANE 4: VERIFISERING (AI-BILDER FRA GEMINI) ----------

    def _build_verify_tab(self) -> None:
        container = ttk.Frame(self.tab_verify, padding=8)
        container.pack(fill="both", expand=True)

        banner = ttk.Frame(container, style="Alt.TFrame", padding=(10, 6))
        banner.pack(fill="x", pady=(0, 8))
        ttk.Label(banner, text="KUN VERIFISERING – ALDRI I TRENING: ", style="Warning.TLabel").pack(side="left")
        ttk.Label(
            banner,
            text="Test modellen på AI-genererte fjes fra Gemini (4 stk inkludert!) for å måle generalisering og kontrastrobusthet.",
            style="Panel.TLabel",
        ).pack(side="left")

        body = ttk.Frame(container)
        body.pack(fill="both", expand=True)

        left = ttk.Frame(body, style="Panel.TFrame", padding=8, width=240)
        left.pack(side="left", fill="y", padx=(0, 8))
        left.pack_propagate(False)

        ttk.Label(left, text="Verifiseringsbilder (AI)", style="Title.TLabel").pack(anchor="w", pady=(0, 6))
        ttk.Button(left, text="Importer flere Gemini / AI-bilder...", style="Accent.TButton", command=self._import_verify_images).pack(fill="x", pady=(0, 4))
        ttk.Button(left, text="Åpne verifiseringsmappe", command=lambda: self._open_folder(VERIFY_DIR)).pack(fill="x", pady=(0, 6))

        lw = ttk.Frame(left, style="Panel.TFrame")
        lw.pack(fill="both", expand=True)
        self.ver_listbox = tk.Listbox(lw, exportselection=False, activestyle="none", borderwidth=1)
        vsb = ttk.Scrollbar(lw, orient="vertical", command=self.ver_listbox.yview)
        self.ver_listbox.configure(yscrollcommand=vsb.set)
        self.ver_listbox.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        self.ver_listbox.bind("<<ListboxSelect>>", self._on_ver_select)
        self._theme_widgets.append(("listbox", self.ver_listbox))

        row_ver_del = ttk.Frame(left, style="Panel.TFrame")
        row_ver_del.pack(fill="x", pady=(6, 0))
        ttk.Button(row_ver_del, text="Slett bilde", style="Danger.TButton", command=self._delete_ver_image).pack(side="left", expand=True, fill="x", padx=(0, 3))
        ttk.Button(row_ver_del, text="Slett alle", style="Danger.TButton", command=self._delete_all_ver_images).pack(side="right", expand=True, fill="x", padx=(3, 0))

        mid = ttk.Frame(body, style="Panel.TFrame", padding=6)
        mid.pack(side="left", fill="both", expand=True, padx=(0, 8))

        self.ver_canvas = AnnotationCanvas(mid, on_boxes_changed=self._on_ver_boxes_changed, allow_drawing=True)
        self.ver_canvas.pack(fill="both", expand=True)
        ttk.Label(
            mid,
            text="Stiplet ramme = modellens prediksjon | Heltrukken ramme = valgfri fasit (helt frivillig for IoU/F1)",
            style="Muted.TLabel",
        ).pack(anchor="w", pady=(6, 0))

        self.ver_sidebar = ScrollableFrame(body, width=360)
        self.ver_sidebar.pack(side="right", fill="y")
        sb = self.ver_sidebar.inner

        f_run = ttk.LabelFrame(sb, text="Kjør verifisering", padding=8)
        f_run.pack(fill="x", padx=6, pady=(4, 8))
        ttk.Button(f_run, text="Detekter på valgt bilde", style="Accent.TButton", command=self._run_verify_single).pack(fill="x", pady=2)
        ttk.Button(f_run, text="Fjern firkanter & korriger (Auto-Anatomi)", command=self._run_clean_correct_verify).pack(fill="x", pady=2)
        ttk.Button(f_run, text="Kjør batch på alle verifiseringsbilder", command=self._run_verify_batch).pack(fill="x", pady=2)
        ttk.Button(f_run, text="Kontrast- & Lys-stresstest (CLAHE AV/PÅ)", command=self._run_stress_test).pack(fill="x", pady=2)

        self._add_slider(f_run, "Terskel – Fjes:", self.ver_face_thr_var, 0.25, 0.90, "{:.2f}")
        self._add_slider(f_run, "Terskel – Deler:", self.ver_part_thr_var, 0.25, 0.90, "{:.2f}")
        self._add_slider(f_run, "Geometri-prior:", self.ver_geom_w_var, 0.0, 1.2, "{:.2f}")
        ttk.Checkbutton(f_run, text="Auto-fjern eksisterende firkanter før deteksjon", variable=self.ver_auto_clean_boxes_var).pack(anchor="w", pady=(4, 0))
        ttk.Checkbutton(f_run, text="Streng anatomisjekk (kryss-verifisering)", variable=self.ver_strict_anatomy_var).pack(anchor="w", pady=(2, 0))
        ttk.Checkbutton(f_run, text="Bruk Auto-CLAHE under deteksjon", variable=self.ver_clahe_var).pack(anchor="w", pady=(2, 0))

        f_gt = ttk.LabelFrame(sb, text="Valgfri fasit-evaluering (frivillig)", padding=8)
        f_gt.pack(fill="x", padx=6, pady=(0, 8))
        gt_row = ttk.Frame(f_gt, style="Panel.TFrame")
        gt_row.pack(fill="x")
        for cls in CLASSES:
            ttk.Radiobutton(
                gt_row,
                text=CLASS_META[cls]["label"],
                variable=self.ver_class_var,
                value=cls,
                command=lambda: setattr(self.ver_canvas, "active_class", self.ver_class_var.get()),
            ).pack(side="left", padx=3)
        gt_btns = ttk.Frame(f_gt, style="Panel.TFrame")
        gt_btns.pack(fill="x", pady=(6, 0))
        ttk.Button(gt_btns, text="Angre fasit", command=self.ver_canvas.undo_last).pack(side="left", expand=True, fill="x", padx=(0, 3))
        ttk.Button(gt_btns, text="Slett fasit (valgt)", command=self.ver_canvas.clear_boxes).pack(side="right", expand=True, fill="x", padx=(3, 0))
        ttk.Button(f_gt, text="Slett ALL fasit (alle verifiseringsbilder)", command=self._clear_all_ver_annotations).pack(fill="x", pady=(4, 0))

        f_rep = ttk.LabelFrame(sb, text="Verifiseringsresultat / Stresstest", padding=8)
        f_rep.pack(fill="x", padx=6, pady=(0, 6))
        self.ver_result_text = tk.Text(f_rep, height=13, wrap="word", state="disabled", borderwidth=1, relief="solid")
        self.ver_result_text.pack(fill="both", expand=True)
        self._theme_widgets.append(("text", self.ver_result_text))

    # =========================================================================
    # HJELPEFUNKSJONER FOR UI OG TEMA
    # =========================================================================

    def _add_slider(self, parent: tk.Widget, label: str, var: tk.DoubleVar, lo: float, hi: float, fmt: str) -> None:
        row = ttk.Frame(parent, style="Panel.TFrame")
        row.pack(fill="x", pady=(4, 0))
        ttk.Label(row, text=label, style="Panel.TLabel").pack(side="left")
        val_lbl = ttk.Label(row, text=fmt.format(var.get()), style="Muted.TLabel")
        val_lbl.pack(side="right")

        def on_slide(val_str: str) -> None:
            val_lbl.configure(text=fmt.format(float(val_str)))

        s = ttk.Scale(parent, from_=lo, to=hi, variable=var, orient="horizontal", command=on_slide)
        s.pack(fill="x", pady=(0, 2))

    def _on_theme_change(self) -> None:
        self.theme_mgr.theme_name = self.theme_var.get()
        self.theme_mgr.large_text = bool(self.large_text_var.get())
        self.theme_mgr.apply()
        self._apply_all_themes()

    def _apply_all_themes(self) -> None:
        tname = self.theme_mgr.theme_name
        c = self.theme_mgr.colors
        for kind, w in self._theme_widgets:
            if kind == "canvas":
                w.configure(bg=c["canvas_bg"], highlightbackground=c["border"])
            elif kind == "listbox":
                w.configure(
                    bg=c["panel_alt"],
                    fg=c["fg"],
                    selectbackground=c["accent"],
                    selectforeground=c["accent_fg"],
                    highlightbackground=c["border"],
                    font=self.theme_mgr.font(-1),
                )
            elif kind == "text":
                w.configure(
                    bg=c["panel_alt"],
                    fg=c["fg"],
                    insertbackground=c["fg"],
                    highlightbackground=c["border"],
                    font=self.theme_mgr.font(-1, mono=True),
                )

        for sb in (self.cap_sidebar, self.train_sidebar, self.live_sidebar, self.ver_sidebar):
            sb.set_bg(c["panel"])

        for meter in (self.meter_bright, self.meter_contrast, self.meter_sharp):
            meter.apply_theme(tname)

        self.train_preview_canvas.apply_theme(tname)
        self.ver_canvas.apply_theme(tname)

        for cls in CLASSES:
            col = c["class_colors"][cls]
            if cls in self.live_swatches:
                self.live_swatches[cls].configure(bg=col)

        self._render_train_preview()

    def _bind_shortcuts(self) -> None:
        self.root.bind("<space>", self._on_space_key)
        self.root.bind("c", self._on_calibrate_key)
        self.root.bind("C", self._on_calibrate_key)
        self.root.bind("<Control-z>", self._on_ctrl_z)
        self.root.bind("<Delete>", self._on_delete_key)
        self.root.bind("<BackSpace>", self._on_delete_key)
        self.root.bind("<Escape>", self._on_escape_key)
        self.root.bind("<Left>", lambda _e: self._on_nudge(-2, 0))
        self.root.bind("<Right>", lambda _e: self._on_nudge(2, 0))
        self.root.bind("<Up>", lambda _e: self._on_nudge(0, -2))
        self.root.bind("<Down>", lambda _e: self._on_nudge(0, 2))
        self.root.bind("<Shift-Left>", lambda _e: self._on_nudge(-10, 0))
        self.root.bind("<Shift-Right>", lambda _e: self._on_nudge(10, 0))
        self.root.bind("<Shift-Up>", lambda _e: self._on_nudge(0, -10))
        self.root.bind("<Shift-Down>", lambda _e: self._on_nudge(0, 10))

    def _active_tab_index(self) -> int:
        try:
            return self.notebook.index(self.notebook.select())
        except tk.TclError:
            return 0

    def _on_space_key(self, _event) -> None:
        if self._active_tab_index() == 0:
            self._capture_snapshot()

    def _on_calibrate_key(self, _event) -> None:
        if self._active_tab_index() == 0:
            self._manual_calibrate()

    def _on_ctrl_z(self, _event) -> None:
        idx = self._active_tab_index()
        if idx == 1:
            self.train_preview_canvas.undo_last()
        elif idx == 3:
            self.ver_canvas.undo_last()

    def _on_delete_key(self, _event) -> None:
        idx = self._active_tab_index()
        if idx == 1:
            self.train_preview_canvas.delete_selected()
        elif idx == 3:
            self.ver_canvas.delete_selected()

    def _on_escape_key(self, _event) -> None:
        idx = self._active_tab_index()
        if idx == 1:
            self.train_edit_mode_var.set("move")
            self._on_train_edit_mode_change()
            self.train_preview_canvas.selected_idx = None
            self.train_preview_canvas.redraw()
        elif idx == 3:
            self.ver_canvas.selected_idx = None
            self.ver_canvas.redraw()

    def _on_nudge(self, dx: int, dy: int) -> None:
        idx = self._active_tab_index()
        if idx == 1:
            self.train_preview_canvas.nudge_selected(dx, dy)
        elif idx == 3:
            self.ver_canvas.nudge_selected(dx, dy)

    def _on_tab_changed(self, _event=None) -> None:
        self._refresh_all_lists()
        self._update_status_badges()

    def _get_contrast_settings(self) -> ContrastSettings:
        return ContrastSettings(
            use_clahe=bool(self.use_clahe_var.get()),
            clahe_clip=float(self.clahe_clip_var.get()),
            gamma=float(self.gamma_var.get()),
            alpha_contrast=float(self.alpha_var.get()),
            beta_brightness=float(self.beta_var.get()),
        )

    def _reset_contrast(self) -> None:
        self.use_clahe_var.set(True)
        self.clahe_clip_var.set(2.6)
        self.gamma_var.set(1.0)
        self.alpha_var.set(1.0)
        self.beta_var.set(0.0)
        self.status_var.set("Kontrastinnstillinger tilbakestilt til anbefalt standard (Auto-CLAHE PÅ).")

    # =========================================================================
    # STATUS & LISTER
    # =========================================================================

    def _update_status_badges(self) -> None:
        stats = self.guard.get_training_stats()
        if stats["blocked_images"] > 0:
            self.guard_badge.configure(text=f"Datavakt: {stats['blocked_images']} blokkert!", style="Danger.TLabel")
            self.train_guard_lbl.configure(
                text=f"ADVARSEL: {stats['blocked_images']} bilde(r) i treningsmappen ble blokkert!",
                style="Danger.TLabel",
            )
        else:
            self.guard_badge.configure(text="Datavakt AKTIV (0 AI i trening)", style="Success.TLabel")
            self.train_guard_lbl.configure(text="Datavern-vakt OK: 0 AI-bilder i treningssettet.", style="Success.TLabel")

        if self.detector.is_trained:
            cls_str = ", ".join(CLASS_META[c]["label"] for c in self.detector.trained_classes())
            self.model_badge.configure(text=f"Modell KLAR ({cls_str})", style="Success.TLabel")
        else:
            self.model_badge.configure(text="Modell ikke trent ennå", style="Warning.TLabel")

        self.cap_count_lbl.configure(
            text=(
                f"Lagrede treningsbilder (1 person): {stats['total_images']}\n"
                f"Auto-oppdagede bilder klare til trening: {stats['annotated_images']}\n"
                f"Fullførte poseringer i økt: {len(self.completed_poses)} / {len(POSE_SPECS)}\n"
                f"Verifiseringsbilder (AI/andre): {stats['verification_images']}"
            )
        )

        cc = stats["class_counts"]
        ready_hint = (
            "Klar til trening – null manuell merking nødvendig!"
            if stats["total_images"] >= 8
            else "Tips: Ta 12–18 varierte bilder i fane 1 for best generalisering til andre personer."
        )
        self.train_ready_lbl.configure(
            text=(
                f"Treningsbilder (1 person): {stats['total_images']}\n"
                f"Auto-oppdagede bilder: {stats['annotated_images']}\n"
                f"Auto-funnet: Fjes={cc['fjes']} | Øye={cc['oye']} | Nese={cc['nese']} | Øre={cc['ore']}\n"
                f"Verifiseringsbilder (holdes utenfor): {stats['verification_images']}\n\n"
                f"{ready_hint}"
            )
        )

    def _refresh_all_lists(self) -> None:
        self.train_files = self.guard.list_train_images()
        train_data = self.guard.load_train_annotations().get("images", {})
        prev_tr = self.train_current_name

        self.train_listbox.delete(0, "end")
        sel_idx = None
        for i, p in enumerate(self.train_files):
            meta = train_data.get(p.name, {})
            n_boxes = len(meta.get("boxes", []))
            if meta.get("excluded_from_training"):
                prefix = "[AV]"
            elif n_boxes > 0:
                prefix = f"[✓ {n_boxes}]"
            else:
                prefix = "[–]"
            self.train_listbox.insert("end", f"{prefix} {p.name}")
            if p.name == prev_tr:
                sel_idx = i
        if sel_idx is not None:
            self.train_listbox.selection_set(sel_idx)
        elif self.train_files and self.train_current_name is None:
            self.train_listbox.selection_set(0)
            self._load_train_preview(self.train_files[0])

        self.ver_files = self.guard.list_verification_images()
        prev_ver = self.ver_current_name
        self.ver_listbox.delete(0, "end")
        vsel = None
        for i, p in enumerate(self.ver_files):
            self.ver_listbox.insert("end", p.name)
            if p.name == prev_ver:
                vsel = i
        if vsel is not None:
            self.ver_listbox.selection_set(vsel)
        elif self.ver_files and self.ver_current_name is None:
            self.ver_listbox.selection_set(0)
            self._load_ver_image(self.ver_files[0])

    # =========================================================================
    # FANE 1: WEBKAMERA, POSE-VEILEDNING & AUTO-ANATOMI VED OPPTAK
    # =========================================================================

    def _update_pose_ui(self) -> None:
        spec = POSE_SPECS[self.pose_idx]
        self.pose_title_lbl.configure(text=f"Pose {spec.index}/{len(POSE_SPECS)}: {spec.title}")
        self.pose_desc_lbl.configure(text=spec.description)
        if spec.index in self.completed_poses:
            self.pose_done_lbl.configure(text="✓ Tatt i denne økten", style="Success.TLabel")
        else:
            self.pose_done_lbl.configure(text="Gjenstår", style="Muted.TLabel")
        self._hold_accum = 0.0
        self.pose_verifier.reset_pose_ui_state()

    def _step_pose(self, delta: int) -> None:
        self.pose_idx = (self.pose_idx + delta) % len(POSE_SPECS)
        self._update_pose_ui()

    def _manual_calibrate(self) -> None:
        if self._last_raw_frame is None:
            messagebox.showinfo("Ingen kamerabilde", "Start webkameraet først og se rett frem i ovalen.")
            return
        obs = self.pose_verifier.estimate(self._last_raw_frame, smooth=False)
        if self.pose_verifier.calibrate_from_observation(obs):
            self.pose_cal_lbl.configure(
                text=f"Referanse: Kalibrert (lys {obs.face_brightness:.0f}, skala {int(obs.head_h * 100)}%)",
                style="Success.TLabel",
            )
            self.status_var.set("Nøytral referanse kalibrert! Alle hodebevegelser måles nå relativt til deg.")
        else:
            messagebox.showwarning("Fant ikke hode", "Plasser hodet tydelig i midten av ovalen før kalibrering.")

    def _update_pose_checklist_ui(self, result: PoseVerificationResult) -> None:
        obs = result.obs
        if result.all_passed:
            if result.hold_progress > 0.05 and self.auto_capture_var.get():
                b_txt = f"✓ POSERING VERIFISERT – Auto-opptak {int(result.hold_progress * 100)}%"
            else:
                b_txt = f"✓ POSERING VERIFISERT ({result.passed_count}/{result.total_count}) – Klar til opptak!"
            self.pose_ver_banner.configure(text=b_txt, style="Success.TLabel")
        elif result.passed_count >= max(1, result.total_count - 1):
            self.pose_ver_banner.configure(
                text=f"Nesten der ({result.passed_count}/{result.total_count}): {result.primary_instruction}",
                style="Warning.TLabel",
            )
        else:
            self.pose_ver_banner.configure(
                text=f"Ikke verifisert ({result.passed_count}/{result.total_count}): {result.primary_instruction}",
                style="Danger.TLabel",
            )

        if result.calibrated:
            self.pose_cal_lbl.configure(text="Referanse: Kalibrert fra din nøytrale posisjon", style="Success.TLabel")
        else:
            self.pose_cal_lbl.configure(text="Referanse: Ikke kalibrert ennå (ta Pose 1 eller trykk C)", style="Warning.TLabel")

        if obs.head_found:
            if result.calibrated:
                self.pose_telemetry_lbl.configure(
                    text=(
                        f"Yaw: {obs.yaw_deg:+.0f}°  |  Pitch: {obs.pitch_deg:+.0f}°  |  "
                        f"Roll: {obs.roll_deg:+.0f}°  |  Skala: {int(obs.head_h * 100)}%"
                    )
                )
            else:
                self.pose_telemetry_lbl.configure(
                    text=f"Skala: {int(obs.head_h * 100)}%  |  Senter: ({int(obs.cx * 100)}%, {int(obs.cy * 100)}%)  |  Klar for Pose 1"
                )
        else:
            self.pose_telemetry_lbl.configure(text="Ingen hode registrert – sitt foran kameraet")

        while len(self._check_row_labels) < len(result.checks):
            lbl = ttk.Label(self.checks_frame, text="", style="Panel.TLabel", wraplength=310)
            lbl.pack(anchor="w", pady=1)
            self._check_row_labels.append(lbl)
        while len(self._check_row_labels) > len(result.checks):
            old = self._check_row_labels.pop()
            old.destroy()

        for lbl, chk in zip(self._check_row_labels, result.checks):
            icon = "✓" if chk.passed else "✗"
            style = "Success.TLabel" if chk.passed else "Danger.TLabel"
            lbl.configure(text=f"{icon} {chk.label}: {chk.detail}", style=style)

    def _toggle_camera(self) -> None:
        if self.webcam.is_running:
            self.webcam.stop()
            self.btn_cam_toggle.configure(text="Start Webkamera")
            self.btn_live_cam.configure(text="Start Webkamera")
            self._hold_accum = 0.0
            self.status_var.set("Webkamera stoppet.")
        else:
            ok, msg = self.webcam.start(device_index=int(self.cam_index_var.get()), width=640, height=480)
            self.status_var.set(msg)
            if ok:
                self.btn_cam_toggle.configure(text="Stopp Webkamera")
                self.btn_live_cam.configure(text="Stopp Webkamera")
            else:
                messagebox.showerror("Webkamera-feil", msg)

    def _capture_with_countdown(self) -> None:
        if not self.webcam.is_running:
            messagebox.showinfo("Kamera ikke startet", "Start webkameraet først.")
            return
        if self._countdown_active:
            return
        self._countdown_active = True

        def tick(rem: int) -> None:
            if rem > 0:
                self.status_var.set(f"Tar bilde om {rem} sekunder... Følg ovalen og hold poseringen!")
                self.root.after(1000, lambda: tick(rem - 1))
            else:
                self._countdown_active = False
                self._capture_snapshot(bypass_prompt=False)

        tick(3)

    def _capture_snapshot(self, auto_triggered: bool = False, bypass_prompt: bool = False) -> None:
        if self._last_raw_frame is None:
            if not auto_triggered:
                messagebox.showinfo("Ingen kamerabilde", "Start webkameraet først for å ta bilde.")
            return

        spec = POSE_SPECS[self.pose_idx]
        ver = self._last_pose_result or self.pose_verifier.verify(self._last_raw_frame, spec, smooth=False)

        if not auto_triggered and not bypass_prompt and self.require_verified_var.get() and not ver.all_passed:
            failed_lines = [f"• {c.label}: {c.detail}" for c in ver.checks if not c.passed]
            proceed = messagebox.askyesno(
                "Posering ikke verifisert ennå",
                f"Kravene for '{spec.title}' er ikke helt oppfylt:\n\n"
                + "\n".join(failed_lines)
                + "\n\nFølg den visuelle ovalen og pilene i kamerabildet til alt blir grønt.\n"
                "Vil du likevel lagre dette bildet (manuell overstyring)?",
            )
            if not proceed:
                self.status_var.set(f"Opptak avbrutt – juster hodet: {ver.primary_instruction}")
                return

        settings = self._get_contrast_settings()
        save_settings = ContrastSettings(
            use_clahe=False,
            gamma=settings.gamma,
            alpha_contrast=settings.alpha_contrast,
            beta_brightness=settings.beta_brightness,
        )
        img_to_save = apply_contrast_pipeline(self._last_raw_frame, save_settings)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = f"person1_p{spec.index:02d}_{ts}.jpg"
        dest = TRAIN_DIR / filename
        cv2.imwrite(str(dest), img_to_save, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        # Kjør automatisk anatomi-oppdaging umiddelbart (0 manuell merking!)
        disc = self.anatomy.discover_in_image(img_to_save)

        try:
            self.guard.register_train_image(
                dest,
                pose_label=spec.title,
                source="webcam_single_person",
                quality_metrics={
                    "brightness": round(self._last_quality.get("brightness", 0.0), 1),
                    "contrast": round(self._last_quality.get("contrast", 0.0), 1),
                    "sharpness": round(self._last_quality.get("sharpness", 0.0), 1),
                },
                pose_verification=ver.to_telemetry_dict(),
            )
            if disc.found and disc.boxes:
                self.guard.set_train_boxes(dest.name, disc.boxes)
        except TrainingDataPolicyError as exc:
            dest.unlink(missing_ok=True)
            messagebox.showerror("Datavern-vakt", str(exc))
            return

        self.pose_verifier.record_captured_frame(self._last_raw_frame, is_baseline_pose=(spec.index == 1))
        self.completed_poses.add(spec.index)
        self._last_auto_capture_at = time.perf_counter()
        self._capture_flash_until = self._last_auto_capture_at + 0.28
        self._hold_accum = 0.0

        self._step_pose(1)
        self._refresh_all_lists()
        self._update_status_badges()
        tag = "AUTO-VERIFISERT" if auto_triggered else ("VERIFISERT" if ver.all_passed else "MANUELL")
        self.status_var.set(f"[{tag}] Lagret {filename} | {disc.summary}")

    def _import_train_image(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Velg bilder av SAMME person (ALDRI AI-bilder)",
            filetypes=[("Bilder", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        if not paths:
            return
        ok_cnt = 0
        auto_ok = 0
        blocked = []
        for p_str in paths:
            src = Path(p_str)
            try:
                self.guard.assert_training_allowed(src, {"source": "webcam_single_person", "allow_in_training": True})
                bgr = cv2.imread(str(src))
                if bgr is None:
                    continue
                c_res = self.box_cleaner.clean(bgr)
                if c_res.had_burned_boxes:
                    bgr = c_res.image
                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                dest = TRAIN_DIR / f"person1_imp_{ts}_{ok_cnt}.jpg"
                cv2.imwrite(str(dest), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                self.guard.register_train_image(dest, pose_label="Importert (samme person)")
                disc = self.anatomy.discover_in_image(bgr)
                if disc.found and disc.boxes:
                    self.guard.set_train_boxes(dest.name, disc.boxes)
                    auto_ok += 1
                ok_cnt += 1
            except TrainingDataPolicyError as exc:
                blocked.append(str(exc))

        self._refresh_all_lists()
        self._update_status_badges()
        if blocked:
            messagebox.showwarning("Datavern-vakt blokkerte AI-bilde(r)", "\n".join(blocked[:5]))
        if ok_cnt:
            self.status_var.set(f"Importerte {ok_cnt} bilde(r) – Auto-Anatomi fant fjes/deler i {auto_ok} av dem.")

    # =========================================================================
    # FANE 2: AUTO-ANATOMI FORHÅNDSVISNING & TRENING
    # =========================================================================

    def _on_train_img_select(self, _event=None) -> None:
        sel = self.train_listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        if 0 <= idx < len(self.train_files):
            self._load_train_preview(self.train_files[idx])

    def _on_train_edit_mode_change(self) -> None:
        is_draw = self.train_edit_mode_var.get() == "draw"
        self.train_preview_canvas.active_class = self.train_draw_class_var.get()
        self.train_preview_canvas.set_drawing_enabled(is_draw)

    def _on_train_draw_class_change(self) -> None:
        self.train_edit_mode_var.set("draw")
        self.train_preview_canvas.active_class = self.train_draw_class_var.get()
        self.train_preview_canvas.set_drawing_enabled(True)

    def _on_train_boxes_changed(self, boxes: List[dict]) -> None:
        if not self.train_current_name:
            return
        try:
            self.guard.set_train_boxes(self.train_current_name, boxes)
        except TrainingDataPolicyError as exc:
            messagebox.showerror("Datavern-vakt", str(exc))
            return
        self._refresh_all_lists()
        self._update_status_badges()
        self._update_train_preview_labels()
        self.status_var.set(f"Lagret justerte annoteringer for {self.train_current_name} ({len(boxes)} deler).")

    def _load_train_preview(self, img_path: Path) -> None:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            return
        self.train_current_name = img_path.name
        self.train_current_bgr = bgr
        meta = self.guard.load_train_annotations().get("images", {}).get(img_path.name, {})
        boxes = meta.get("boxes", [])
        self.train_preview_canvas.set_image(bgr, boxes=boxes, predictions=[], reset_undo=True)
        self._render_train_preview(sync_boxes=False)

    def _update_train_preview_labels(self) -> None:
        if not self.train_current_name:
            self.train_preview_title.configure(text="Forhåndsvisning av Auto-Anatomi")
            self.train_anatomy_summary.configure(
                text="Velg et opptak til venstre for å se eller justere fjes, øyne, nese og øre."
            )
            return
        meta = self.guard.load_train_annotations().get("images", {}).get(self.train_current_name, {})
        boxes = meta.get("boxes", [])
        excluded = bool(meta.get("excluded_from_training", False))
        pose_lbl = meta.get("pose", "Ukjent pose")
        if excluded:
            status = "EKSKLUDERT FRA TRENING"
        elif boxes:
            edited_cnt = sum(1 for b in boxes if b.get("edited"))
            status = f"Annotert ({len(boxes)} deler, {edited_cnt} justert)" if edited_cnt else f"Auto-oppdaget ({len(boxes)} deler)"
        else:
            status = "Ingen annoteringer"
        self.train_preview_title.configure(text=f"{self.train_current_name}  •  {status}")

        parts_desc = []
        for b in boxes:
            lbl = CLASS_META.get(b["label"], {}).get("label", b["label"])
            side = " (V)" if b.get("side") == "left" else (" (H)" if b.get("side") == "right" else "")
            if b.get("edited"):
                parts_desc.append(f"{lbl}{side} (justert)")
            elif "score" in b:
                parts_desc.append(f"{lbl}{side} {int(round(float(b['score']) * 100))}%")
            else:
                parts_desc.append(f"{lbl}{side}")
        self.train_anatomy_summary.configure(
            text=f"Pose: {pose_lbl}\nDeler: {', '.join(parts_desc) if parts_desc else 'Ingen annoteringer på dette bildet'}"
        )

    def _render_train_preview(self, sync_boxes: bool = True) -> None:
        if self.train_current_bgr is None or not self.train_current_name:
            self.train_preview_canvas.set_image(None, boxes=[], predictions=[], reset_undo=True)
            self._update_train_preview_labels()
            return

        meta_cur = self.guard.load_train_annotations().get("images", {}).get(self.train_current_name, {})
        cur_boxes = meta_cur.get("boxes", [])
        if sync_boxes:
            self.train_preview_canvas.set_image(self.train_current_bgr, boxes=cur_boxes, predictions=[], reset_undo=False)
        if self.train_edge_shape_preview_var.get():
            base = make_shape_edge_preview(self.train_current_bgr, boxes=self.train_preview_canvas.boxes)
        elif self.train_clahe_preview_var.get():
            base = apply_contrast_pipeline(self.train_current_bgr, ContrastSettings(use_clahe=True, clahe_clip=2.6))
        else:
            base = self.train_current_bgr.copy()
        self.train_preview_canvas.set_display_image_only(base)
        self._update_train_preview_labels()

    def _run_auto_discover_all(self) -> None:
        files = self.guard.list_train_images()
        if not files:
            messagebox.showinfo("Ingen opptak", "Ta bilder av deg selv i fane 1 først.")
            return
        ok_cnt = 0
        fail_cnt = 0
        cleaned_cnt = 0
        for p in files:
            try:
                self.guard.assert_training_allowed(p)
            except TrainingDataPolicyError:
                continue
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            c_res = self.box_cleaner.clean(bgr)
            if c_res.had_burned_boxes:
                bgr = c_res.image
                cv2.imwrite(str(p), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                cleaned_cnt += 1
            disc = self.anatomy.discover_in_image(bgr)
            if disc.found and disc.boxes:
                self.guard.set_train_boxes(p.name, disc.boxes)
                ok_cnt += 1
            else:
                self.guard.set_train_boxes(p.name, [])
                fail_cnt += 1

        if self.train_current_name:
            cur_p = TRAIN_DIR / self.train_current_name
            if cur_p.exists():
                self.train_current_bgr = cv2.imread(str(cur_p))

        self._refresh_all_lists()
        self._update_status_badges()
        self._render_train_preview()
        self._append_train_log(
            f"Rens & Korrigering fullført: {cleaned_cnt} bilde(r) renset for brente firkanter, "
            f"{ok_cnt} korrigert og godkjent, {fail_cnt} uten tydelig fjes."
        )
        self.status_var.set(f"Ferdig: {cleaned_cnt} renset for firkanter, {ok_cnt}/{len(files)} korrigert!")

    def _clean_and_correct_selected_train(self) -> None:
        if not self.train_current_name:
            messagebox.showinfo("Ingen bilde valgt", "Velg et opptak i listen til venstre først.")
            return
        img_path = TRAIN_DIR / self.train_current_name
        if not img_path.exists():
            return
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            return
        c_res = self.box_cleaner.clean(bgr)
        if c_res.had_burned_boxes:
            bgr = c_res.image
            cv2.imwrite(str(img_path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        self.train_current_bgr = bgr
        disc = self.anatomy.discover_in_image(bgr)
        self.guard.set_train_boxes(img_path.name, disc.boxes if disc.found else [])
        self._refresh_all_lists()
        self._update_status_badges()
        self._render_train_preview()
        self._append_train_log(f"[{img_path.name}] {c_res.summary} -> {disc.summary}")
        self.status_var.set(f"{img_path.name}: {c_res.summary} | {disc.summary}")

    def _toggle_exclude_train_img(self) -> None:
        if not self.train_current_name:
            return
        meta = self.guard.load_train_annotations().get("images", {}).get(self.train_current_name, {})
        new_val = not bool(meta.get("excluded_from_training", False))
        self.guard.set_train_excluded(self.train_current_name, new_val)
        self._refresh_all_lists()
        self._update_status_badges()
        self._render_train_preview()

    def _clear_selected_train_annotations(self) -> None:
        if not self.train_current_name:
            messagebox.showinfo("Ingen bilde valgt", "Velg et bilde i listen til venstre først.")
            return
        removed = self.guard.clear_train_boxes(self.train_current_name)
        self._refresh_all_lists()
        self._update_status_badges()
        self._render_train_preview()
        self._append_train_log(f"[{self.train_current_name}] Slettet {removed} annotering(er).")
        self.status_var.set(f"Slettet {removed} annotering(er) fra {self.train_current_name}.")

    def _clear_all_train_annotations(self) -> None:
        stats = self.guard.get_training_stats()
        total_boxes = sum(stats["class_counts"].values())
        if total_boxes == 0:
            messagebox.showinfo("Ingen annoteringer", "Det finnes ingen lagrede annoteringer å slette.")
            return
        if not messagebox.askyesno(
            "Slett ALLE annoteringer",
            f"Vil du slette alle {total_boxes} annoteringer fra alle {stats['annotated_images']} bildene?\n\n"
            "Selve bildefilene beholdes, og du kan kjøre Auto-Anatomi på nytt senere.",
        ):
            return
        img_cnt, box_cnt = self.guard.clear_all_train_boxes()
        self._refresh_all_lists()
        self._update_status_badges()
        self._render_train_preview()
        self._append_train_log(f"Nullstilt: slettet {box_cnt} annoteringer fra {img_cnt} bilde(r).")
        self.status_var.set(f"Slettet alle {box_cnt} annoteringer fra {img_cnt} bilde(r).")

    def _delete_train_image(self) -> None:
        if not self.train_current_name:
            messagebox.showinfo("Ingen bilde valgt", "Velg et bilde i listen til venstre først.")
            return
        if not messagebox.askyesno("Slett bilde", f"Vil du slette opptaket '{self.train_current_name}'?"):
            return
        self.guard.delete_train_image(self.train_current_name)
        self.train_current_name = None
        self.train_current_bgr = None
        self._refresh_all_lists()
        self._update_status_badges()
        self._render_train_preview()

    def _delete_all_train_images(self) -> None:
        files = self.guard.list_train_images()
        if not files:
            messagebox.showinfo("Ingen bilder", "Treningsmappen er allerede tom.")
            return
        if not messagebox.askyesno(
            "Slett ALLE treningsbilder",
            f"Er du sikker på at du vil slette ALLE {len(files)} treningsbilder og alle tilhørende annoteringer?\n\n"
            "Opptaksguiden og kalibreringen nullstilles til Pose 1.\n"
            "(Verifiseringsbildene fra Gemini i fane 4 blir IKKE slettet.)",
        ):
            return
        deleted = self.guard.delete_all_train_images()
        self.train_current_name = None
        self.train_current_bgr = None
        self.completed_poses.clear()
        self.pose_idx = 0
        self.pose_verifier.clear_captured_history()
        self.pose_verifier.reset_calibration()
        self._update_pose_ui()
        self._refresh_all_lists()
        self._update_status_badges()
        self._render_train_preview()
        self._append_train_log(f"Slettet ALLE {deleted} treningsbilder og nullstilte opptaksguiden.")
        self.status_var.set(f"Slettet alle {deleted} treningsbilder (verifiseringsbilder urørt).")

    def _append_train_log(self, msg: str) -> None:
        self.train_log.configure(state="normal")
        self.train_log.insert("end", msg + "\n")
        self.train_log.see("end")
        self.train_log.configure(state="disabled")

    def _start_training(self) -> None:
        if self._training_in_progress:
            return
        self._training_in_progress = True
        self.btn_start_train.configure(state="disabled")
        self.train_progress["value"] = 0
        self._append_train_log("\n" + "=" * 58)
        self._append_train_log(f"Starter 0-annoterings trening ({datetime.now().strftime('%H:%M:%S')})...")

        cfg = TrainingConfig(
            strong_augmentation=bool(self.train_strong_aug_var.get()),
            use_clahe=bool(self.train_clahe_var.get()),
            hard_negative_mining=bool(self.train_hnm_var.get()),
            stratified_pose_training=bool(self.train_stratified_var.get()),
            clean_burned_boxes=bool(self.train_clean_correct_var.get()),
            force_re_discover=False,
        )

        def progress_cb(pct: float, text: str) -> None:
            self.root.after(0, lambda: self._on_train_progress(pct, text))

        def worker() -> None:
            try:
                meta = self.detector.train_from_guard(self.guard, config=cfg, progress_cb=progress_cb)
                self.detector.save(DEFAULT_MODEL_PATH)
                self.root.after(0, lambda: self._on_train_done(meta, None))
            except Exception as exc:
                self.root.after(0, lambda e=exc: self._on_train_done(None, e))

        threading.Thread(target=worker, daemon=True).start()

    def _on_train_progress(self, pct: float, text: str) -> None:
        self.train_progress["value"] = max(0.0, min(100.0, pct * 100.0))
        self.train_prog_lbl.configure(text=text)
        self._append_train_log(f"  [{int(pct * 100):3d}%] {text}")

    def _on_train_done(self, meta: Optional[dict], err: Optional[Exception]) -> None:
        self._training_in_progress = False
        self.btn_start_train.configure(state="normal")
        if err is not None:
            self._append_train_log(f"FEIL: {err}")
            self.train_prog_lbl.configure(text=f"Feil: {err}")
            messagebox.showerror("Treningsfeil", str(err))
            return

        assert meta is not None
        self._append_train_log("\nTRENINGSRAPPORT (Lagret til models/enperson_hog_modell.npz):")
        self._append_train_log(f"  • Treningsbilder brukt (1 person): {meta['training_images_used']}")
        self._append_train_log(f"  • Auto-oppdaget under trening:     {meta.get('auto_discovered_images', 0)}")
        self._append_train_log(f"  • AI-bilder brukt i trening:       {meta['ai_images_used']} (GARANTERT 0)")
        self._append_train_log(f"  • Tid brukt:                       {meta['elapsed_sec']} s")
        for cls in CLASSES:
            info = meta["classes"].get(cls, {})
            lbl = CLASS_META[cls]["label"]
            if info.get("trained"):
                self._append_train_log(
                    f"  • {lbl:4s}: {info['raw_boxes']} bokser -> {info['pos_samples']} pos / "
                    f"{info['neg_samples']} neg + {info['hard_negatives']} hard-neg | "
                    f"CV-acc: {info['balanced_acc']}%"
                )
            else:
                self._append_train_log(f"  • {lbl:4s}: Ikke trent")
        pose_cnts = meta.get("pose_strata_counts") or {}
        if pose_cnts:
            from ..pose_strata import POSE_STRATA, POSE_STRATUM_META

            p_parts = [f"{POSE_STRATUM_META[s]['short']}={pose_cnts.get(s, 0)}" for s in POSE_STRATA if pose_cnts.get(s, 0) > 0]
            if p_parts:
                self._append_train_log("  • Rotasjonsstrata: " + ", ".join(p_parts))
            fb_map = meta.get("pose_strata_fallback") or {}
            if fb_map:
                fb_parts = [
                    f"{POSE_STRATUM_META[s]['short']}→{POSE_STRATUM_META[info['source']]['short']}"
                    + ("(speil)" if info.get("mirrored") else "")
                    for s, info in fb_map.items()
                    if s in POSE_STRATUM_META and info.get("source") in POSE_STRATUM_META
                ]
                if fb_parts:
                    self._append_train_log("  • Nærmeste-fallback (0 bilder): " + ", ".join(fb_parts))

        self._refresh_all_lists()
        self._update_status_badges()
        self._render_train_preview()
        self.status_var.set("Modell trent uten manuell merking! Test den nå i Fane 3 (Live) eller Fane 4 (Gemini AI-bilder).")

    def _save_model_dialog(self) -> None:
        if not self.detector.is_trained:
            messagebox.showinfo("Ingen modell", "Tren en modell først.")
            return
        dest = filedialog.asksaveasfilename(
            initialdir=str(MODELS_DIR),
            initialfile="enperson_hog_modell.npz",
            defaultextension=".npz",
            filetypes=[("NumPy modell", "*.npz")],
        )
        if dest:
            self.detector.save(Path(dest))
            self.status_var.set(f"Modell lagret til {dest}")

    def _load_model_dialog(self) -> None:
        src = filedialog.askopenfilename(initialdir=str(MODELS_DIR), filetypes=[("NumPy modell", "*.npz")])
        if not src:
            return
        try:
            meta = self.detector.load(Path(src))
            self._update_status_badges()
            self._append_train_log(f"\nLastet modell fra {src} (trent {meta.get('trained_at', 'ukjent')}).")
            self.status_var.set(f"Lastet modell: {Path(src).name}")
        except Exception as exc:
            messagebox.showerror("Kunne ikke laste modell", str(exc))

    # =========================================================================
    # FANE 3 & 4: LIVE DETEKSJON & VERIFISERING
    # =========================================================================

    def _save_live_snapshot(self) -> None:
        if self._live_display_bgr is None:
            messagebox.showinfo("Ingen bilde", "Start webkameraet først.")
            return
        dest = filedialog.asksaveasfilename(
            initialfile=f"deteksjon_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
            defaultextension=".png",
            filetypes=[("PNG-bilde", "*.png"), ("JPEG-bilde", "*.jpg")],
        )
        if dest:
            cv2.imwrite(dest, self._live_display_bgr)
            self.status_var.set(f"Lagret deteksjonsbilde til {dest}")

    def _import_verify_images(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Importer AI-genererte ansikter fra Gemini (kun verifisering)",
            filetypes=[("Bilder", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        if not paths:
            return
        added = 0
        for p in paths:
            try:
                self.guard.import_verification_image(Path(p), source_tag="ai_generated_gemini")
                added += 1
            except Exception as exc:
                messagebox.showerror("Importfeil", str(exc))
        self._refresh_all_lists()
        self._update_status_badges()
        if added:
            self.status_var.set(f"Importerte {added} verifiseringsbilde(r) (låst mot trening av Datavern-vakten).")

    def _on_ver_select(self, _event=None) -> None:
        sel = self.ver_listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        if 0 <= idx < len(self.ver_files):
            self._load_ver_image(self.ver_files[idx])

    def _load_ver_image(self, img_path: Path) -> None:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            return
        self.ver_current_name = img_path.name
        self.ver_current_bgr = bgr
        gt_boxes = (
            self.guard.load_verification_ground_truth()
            .get("images", {})
            .get(img_path.name, {})
            .get("boxes", [])
        )
        self.ver_canvas.set_image(bgr, boxes=gt_boxes, predictions=[])
        if self.detector.is_trained:
            self._run_verify_single()

    def _on_ver_boxes_changed(self, boxes: List[dict]) -> None:
        if not self.ver_current_name:
            return
        self.guard.set_verification_boxes(self.ver_current_name, boxes)
        if self.detector.is_trained and self.ver_current_bgr is not None:
            self._run_verify_single()

    def _clear_all_ver_annotations(self) -> None:
        if not messagebox.askyesno(
            "Slett all fasit",
            "Vil du slette alle fasit-annoteringer fra alle verifiseringsbildene?\n(Selve bildene beholdes.)",
        ):
            return
        img_cnt, box_cnt = self.guard.clear_all_verification_boxes()
        self.ver_canvas.boxes = []
        self.ver_canvas.redraw()
        self.status_var.set(f"Slettet {box_cnt} fasit-bokser fra {img_cnt} verifiseringsbilde(r).")

    def _delete_ver_image(self) -> None:
        if not self.ver_current_name:
            return
        if not messagebox.askyesno("Fjern verifiseringsbilde", f"Fjerne '{self.ver_current_name}' fra verifiseringsmappen?"):
            return
        self.guard.delete_verification_image(self.ver_current_name)
        self.ver_current_name = None
        self.ver_current_bgr = None
        self.ver_canvas.set_image(None, boxes=[], predictions=[])
        self._refresh_all_lists()
        self._update_status_badges()

    def _delete_all_ver_images(self) -> None:
        files = self.guard.list_verification_images()
        if not files:
            messagebox.showinfo("Ingen bilder", "Verifiseringsmappen er allerede tom.")
            return
        if not messagebox.askyesno(
            "Slett ALLE verifiseringsbilder",
            f"Er du sikker på at du vil slette ALLE {len(files)} verifiseringsbilder og all fasit i data/verification_ai/?",
        ):
            return
        deleted = self.guard.delete_all_verification_images()
        self.ver_current_name = None
        self.ver_current_bgr = None
        self.ver_canvas.set_image(None, boxes=[], predictions=[])
        self._refresh_all_lists()
        self._update_status_badges()
        self.status_var.set(f"Slettet alle {deleted} verifiseringsbilder.")

    def _set_verify_report(self, text: str) -> None:
        self.ver_result_text.configure(state="normal")
        self.ver_result_text.delete("1.0", "end")
        self.ver_result_text.insert("1.0", text)
        self.ver_result_text.configure(state="disabled")

    def _run_verify_single(self) -> None:
        if not self.detector.is_trained:
            messagebox.showinfo("Modell ikke trent", "Tren en modell på dine egne 1-person bilder i fane 2 først.")
            return
        if self.ver_current_bgr is None or not self.ver_current_name:
            messagebox.showinfo("Ingen verifiseringsbilde", "Velg et AI-verifiseringsbilde først.")
            return

        t0 = time.perf_counter()
        work_bgr = self.ver_current_bgr
        clean_note = "Ingen brente firkanter"
        if self.ver_auto_clean_boxes_var.get():
            c_res = self.box_cleaner.clean(work_bgr)
            if c_res.had_burned_boxes:
                work_bgr = c_res.image
                clean_note = c_res.summary
        self.ver_canvas.set_display_image_only(work_bgr)

        dets = self.detector.detect(
            work_bgr,
            face_threshold=float(self.ver_face_thr_var.get()),
            part_threshold=float(self.ver_part_thr_var.get()),
            geom_weight=float(self.ver_geom_w_var.get()),
            use_clahe=bool(self.ver_clahe_var.get()),
            strict_anatomy=bool(self.ver_strict_anatomy_var.get()),
            max_faces=1,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        self.ver_canvas.set_predictions(dets)

        lines = [
            f"Bilde: {self.ver_current_name}",
            f"Tid: {ms:.1f} ms | CLAHE: {'PÅ' if self.ver_clahe_var.get() else 'AV'} | Anatomisjekk: {'PÅ' if self.ver_strict_anatomy_var.get() else 'AV'}",
            f"Firkant-rens: {clean_note}",
            "-" * 44,
            "Funnet av modellen (trent kun på 1 person):",
        ]
        counts = {c: [] for c in CLASSES}
        pose_lines = []
        for d in dets:
            counts[d["label"]].append(int(round(d["score"] * 100)))
            if d["label"] == "fjes" and d.get("pose_label"):
                pc = int(round(float(d.get("pose_confidence", 0.0)) * 100))
                yaw_txt = f", yaw {d['yaw_deg']:+.0f}°" if "yaw_deg" in d else ""
                fb_txt = f" [nærmeste: {d['pose_fallback_source']}]" if d.get("pose_fallback_source") else ""
                pose_lines.append(f"  Retning: {d['pose_label']} ({pc}%{yaw_txt}){fb_txt}")
        for c in CLASSES:
            sc = ", ".join(f"{v}%" for v in counts[c]) if counts[c] else "ingen"
            lines.append(f"  {CLASS_META[c]['label']:4s}: {len(counts[c])} ({sc})")
        lines.extend(pose_lines)

        gt_boxes = self.ver_canvas.boxes
        if gt_boxes:
            ev = evaluate_predictions(dets, gt_boxes, iou_threshold=0.35)
            lines.append("-" * 44)
            lines.append("Evaluering mot fasit (IoU >= 0.35):")
            lines.append("Klasse | Prec  | Rec   |  F1   | Snitt-IoU")
            for c in CLASSES:
                r = ev[c]
                if r["gt_count"] > 0 or r["pred_count"] > 0:
                    lines.append(
                        f"{CLASS_META[c]['label']:6s} | {r['precision']:4.0f}% | {r['recall']:4.0f}% | "
                        f"{r['f1']:4.0f}% | {r['mean_iou']:.2f}"
                    )

        self._set_verify_report("\n".join(lines))

    def _run_clean_correct_verify(self) -> None:
        """Fjerner allerede påtegnede firkanter på valgt bilde og korrigerer direkte med Auto-Anatomi."""
        if self.ver_current_bgr is None or not self.ver_current_name:
            messagebox.showinfo("Ingen bilde", "Velg eller importer et bilde først.")
            return
        t0 = time.perf_counter()
        c_res = self.box_cleaner.clean(self.ver_current_bgr)
        work_bgr = c_res.image if c_res.had_burned_boxes else self.ver_current_bgr
        self.ver_canvas.set_display_image_only(work_bgr)

        disc = self.anatomy.discover_in_image(work_bgr)
        ms = (time.perf_counter() - t0) * 1000.0
        self.ver_canvas.set_predictions(disc.boxes if disc.found else [])

        lines = [
            f"Bilde: {self.ver_current_name}",
            f"Tid: {ms:.1f} ms | Modus: Fjern firkanter & korriger (Auto-Anatomi)",
            f"Steg 1 (Rens): {c_res.summary}",
            f"Steg 2 (Korrigert): {disc.summary}",
            "-" * 44,
        ]
        for pt in disc.parts:
            lbl = CLASS_META.get(pt.label, {}).get("label", pt.label)
            side = " (V)" if pt.side == "left" else (" (H)" if pt.side == "right" else "")
            lines.append(f"  {lbl}{side}: {int(round(pt.score * 100))}% ({', '.join(pt.reasons)})")
        self._set_verify_report("\n".join(lines))
        self.status_var.set(f"{c_res.summary} -> {disc.summary}")

    def _run_verify_batch(self) -> None:
        if not self.detector.is_trained:
            messagebox.showinfo("Modell ikke trent", "Tren en modell i fane 2 først.")
            return
        files = self.guard.list_verification_images()
        if not files:
            messagebox.showinfo("Ingen bilder", "Ingen verifiseringsbilder funnet.")
            return

        lines = [f"BATCH-VERIFISERING ({len(files)} AI-bilder – aldri brukt i trening)", "=" * 50]
        totals = {c: 0 for c in CLASSES}
        for p in files:
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            dets = self.detector.detect(
                bgr,
                face_threshold=float(self.ver_face_thr_var.get()),
                part_threshold=float(self.ver_part_thr_var.get()),
                geom_weight=float(self.ver_geom_w_var.get()),
                use_clahe=bool(self.ver_clahe_var.get()),
                strict_anatomy=bool(self.ver_strict_anatomy_var.get()),
                max_faces=1,
            )
            cnt = {c: 0 for c in CLASSES}
            for d in dets:
                cnt[d["label"]] += 1
                totals[d["label"]] += 1
            lines.append(f"{p.name[:24]:24s} -> F:{cnt['fjes']} Ø:{cnt['oye']} N:{cnt['nese']} Ør:{cnt['ore']}")
        lines.append("-" * 50)
        lines.append(f"TOTALT: Fjes={totals['fjes']} | Øye={totals['oye']} | Nese={totals['nese']} | Øre={totals['ore']}")
        self._set_verify_report("\n".join(lines))

    def _run_stress_test(self) -> None:
        if not self.detector.is_trained:
            messagebox.showinfo("Modell ikke trent", "Tren en modell i fane 2 først.")
            return
        if self.ver_current_bgr is None:
            messagebox.showinfo("Ingen bilde", "Velg et AI-verifiseringsbilde først.")
            return

        self._set_verify_report("Kjører Kontrast- og Lys-stresstest (5 lysforhold x CLAHE AV/PÅ)...")
        self.root.update_idletasks()
        rows = run_contrast_stress_test(
            self.detector,
            self.ver_current_bgr,
            face_threshold=float(self.ver_face_thr_var.get()),
            part_threshold=float(self.ver_part_thr_var.get()),
            geom_weight=float(self.ver_geom_w_var.get()),
        )
        lines = [
            f"KONTRAST-STRESSTEST: {self.ver_current_name}",
            "Lysforhold           |CLAHE|F|Ø|N|Ør|Snitt%",
            "-" * 44,
        ]
        for r in rows:
            lines.append(
                f"{r['condition'][:20]:20s} | {r['clahe']:2s}  |{r['fjes']}|{r['oye']}|{r['nese']}|{r['ore']}| {r['avg_conf']:5.1f}%"
            )
        self._set_verify_report("\n".join(lines))

    @staticmethod
    def _open_folder(folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        sys_name = platform.system()
        try:
            if sys_name == "Windows":
                os.startfile(str(folder))  # type: ignore[attr-defined]
            elif sys_name == "Darwin":
                subprocess.Popen(["open", str(folder)])
            else:
                subprocess.Popen(["xdg-open", str(folder)])
        except Exception:
            messagebox.showinfo("Mappeplassering", str(folder))

    # =========================================================================
    # SANNTIDS OPPDATERINGSLØKKE
    # =========================================================================

    def _render_bgr_to_canvas(self, canvas: tk.Canvas, bgr: np.ndarray, target: str = "cam") -> None:
        cw = max(20, canvas.winfo_width())
        ch = max(20, canvas.winfo_height())
        ih, iw = bgr.shape[:2]
        scale = min((cw - 8) / float(iw), (ch - 8) / float(ih))
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR)
        photo = ImageTk.PhotoImage(pil_img)
        if target == "live":
            self._live_photo = photo
        elif target == "train":
            self._train_photo = photo
        else:
            self._cam_photo = photo
        canvas.delete("all")
        canvas.create_image(cw // 2, ch // 2, anchor="center", image=photo)

    def _ui_tick(self) -> None:
        tab = self._active_tab_index()
        if self.webcam.is_running and tab in (0, 2):
            raw = self.webcam.read(mirror=bool(self.mirror_var.get()))
            if raw is not None:
                self._last_raw_frame = raw
                if tab == 0:
                    self._update_capture_view(raw)
                elif tab == 2:
                    self._update_live_view(raw)
        elif not self.webcam.is_running:
            if tab == 0:
                self._draw_cam_placeholder(self.cam_canvas, "Klikk 'Start Webkamera' for visuell hode-veiledning og opptak")
            elif tab == 2:
                self._draw_cam_placeholder(self.live_canvas, "Klikk 'Start Webkamera' for sanntids deteksjon")

        self.root.after(33, self._ui_tick)

    def _draw_cam_placeholder(self, canvas: tk.Canvas, text: str) -> None:
        canvas.delete("all")
        c = self.theme_mgr.colors
        cw, ch = max(20, canvas.winfo_width()), max(20, canvas.winfo_height())
        canvas.create_text(cw // 2, ch // 2, text=text, fill=c["fg_muted"], font=self.theme_mgr.font(2, bold=True))

    def _update_capture_view(self, raw_bgr: np.ndarray) -> None:
        settings = self._get_contrast_settings()
        proc = apply_contrast_pipeline(raw_bgr, settings)
        mode = self.cam_view_mode.get()

        if mode == "Original":
            disp = raw_bgr.copy()
        elif mode == "Split Før/Etter":
            disp = make_split_comparison(raw_bgr, proc)
        elif mode == "HOG / Kant-kontrast":
            disp = make_gradient_contrast_view(proc, use_clahe=False)
        else:
            disp = proc.copy()

        spec = POSE_SPECS[self.pose_idx]
        ver = self.pose_verifier.verify(raw_bgr, spec, smooth=True)
        now = time.perf_counter()

        dt = min(0.12, max(0.0, now - self._last_tick_at))
        self._last_tick_at = now
        if ver.all_passed and self.auto_capture_var.get() and not self._countdown_active:
            if (now - self._last_auto_capture_at) >= self.AUTO_COOLDOWN_SECONDS:
                self._hold_accum = min(self.AUTO_HOLD_SECONDS, self._hold_accum + dt)
                ver.hold_progress = min(1.0, self._hold_accum / self.AUTO_HOLD_SECONDS)
                if self._hold_accum >= self.AUTO_HOLD_SECONDS:
                    self._last_pose_result = ver
                    self._capture_snapshot(auto_triggered=True, bypass_prompt=True)
                    return
            else:
                self._hold_accum = 0.0
                ver.hold_progress = 0.0
        else:
            self._hold_accum = max(0.0, self._hold_accum - dt * 1.6)
            ver.hold_progress = min(1.0, self._hold_accum / self.AUTO_HOLD_SECONDS)

        self._last_pose_result = ver
        self._update_pose_checklist_ui(ver)

        if self.show_guide_var.get():
            disp = draw_pose_guidance_overlay(disp, ver, theme_name=self.theme_mgr.theme_name)

        if now < self._capture_flash_until:
            cv2.rectangle(disp, (4, 4), (disp.shape[1] - 5, disp.shape[0] - 5), (128, 222, 74), 8)

        self._render_bgr_to_canvas(self.cam_canvas, disp, target="cam")

        q = analyze_image_quality(proc)
        self._last_quality = q
        self.meter_bright.update_value(q["brightness_pct"], f"{q['brightness']:.0f}/255", q["brightness_status"], q["brightness_level"])
        self.meter_contrast.update_value(q["contrast_pct"], f"RMS {q['contrast']:.0f}", q["contrast_status"], q["contrast_level"])
        self.meter_sharp.update_value(q["sharpness_pct"], f"{q['sharpness']:.0f}", q["sharpness_status"], q["sharpness_level"])

    def _update_live_view(self, raw_bgr: np.ndarray) -> None:
        mode = self.live_view_mode.get()
        use_clahe = bool(self.live_clahe_var.get())

        if mode == "Kontrastforbehandlet":
            base = apply_contrast_pipeline(raw_bgr, ContrastSettings(use_clahe=use_clahe, clahe_clip=2.6))
        elif mode == "HOG / Kant-kontrast":
            base = make_gradient_contrast_view(raw_bgr, use_clahe=use_clahe, clahe_clip=2.6)
        else:
            base = raw_bgr

        if self.detector.is_trained and not self._live_detect_busy:
            self._live_detect_busy = True
            frame_copy = raw_bgr.copy()
            f_thr = float(self.live_face_thr_var.get())
            p_thr = float(self.live_part_thr_var.get())
            gw = float(self.live_geom_w_var.get())
            strict_a = bool(self.live_strict_anatomy_var.get())
            max_f = int(self.live_max_faces_var.get())

            def detect_worker() -> None:
                t0 = time.perf_counter()
                dets = self.detector.detect(
                    frame_copy,
                    face_threshold=f_thr,
                    part_threshold=p_thr,
                    geom_weight=gw,
                    use_clahe=use_clahe,
                    work_max_width=352,
                    strict_anatomy=strict_a,
                    max_faces=max_f,
                )
                self._live_last_dets = dets
                self._live_last_ms = (time.perf_counter() - t0) * 1000.0
                self._live_detect_busy = False

            threading.Thread(target=detect_worker, daemon=True).start()

        annotated = draw_detections_bgr(
            base,
            self._live_last_dets,
            theme_name=self.theme_mgr.theme_name,
            compact_labels=bool(self.live_compact_labels_var.get()),
        )
        self._live_display_bgr = annotated
        self._render_bgr_to_canvas(self.live_canvas, annotated, target="live")

        self.live_fps_lbl.configure(text=f"Kamera: {self.webcam.fps:.1f} FPS | Deteksjon: {self._live_last_ms:.0f} ms")
        if not self.detector.is_trained:
            self.live_summary_lbl.configure(text="Ingen trent modell funnet.\nTa bilder i fane 1 og trykk 'Start trening' i fane 2!")
        else:
            cnt = {c: 0 for c in CLASSES}
            anat_line = ""
            pose_line = ""
            for d in self._live_last_dets:
                cnt[d["label"]] += 1
                if d["label"] == "fjes":
                    if d.get("pose_label"):
                        pc = int(round(float(d.get("pose_confidence", 0.0)) * 100))
                        yaw_txt = f", {d['yaw_deg']:+.0f}°" if "yaw_deg" in d else ""
                        pose_line = f"\nHoderetning: {d['pose_label']} ({pc}%{yaw_txt})"
                    if "anatomy_metrics" in d:
                        m = d["anatomy_metrics"]
                        anat_line = f"\nAnatomisjekk: Sym {m.get('symmetri',0):.0f}% | Øyepar {m.get('oyepar_kontrast',0):.0f}%"
            self.live_summary_lbl.configure(
                text=(
                    f"Fjes: {cnt['fjes']}   Øyne: {cnt['oye']}\n"
                    f"Nese: {cnt['nese']}   Ører: {cnt['ore']}"
                    f"{pose_line}"
                    f"{anat_line}"
                )
            )

    def _on_close(self) -> None:
        self.webcam.stop()
        self.root.destroy()


def run_app() -> None:
    root = tk.Tk()
    FaceTrainerApp(root)
    root.mainloop()
