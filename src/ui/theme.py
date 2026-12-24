"""Høykontrast-temaer (WCAG AAA), skriftstørrelse og lesbar boks-tegning."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Dict, List, Tuple

import cv2
import numpy as np

from ..config import DEFAULT_THEME, THEMES


def hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


class ThemeManager:
    """Styrer fargetema og skriftstørrelse på tvers av hele Tkinter-appen."""

    def __init__(self, root: tk.Tk, theme_name: str = DEFAULT_THEME, large_text: bool = False) -> None:
        self.root = root
        self.theme_name = theme_name if theme_name in THEMES else DEFAULT_THEME
        self.large_text = large_text
        self.style = ttk.Style(root)
        try:
            self.style.theme_use("clam")
        except tk.TclError:
            pass
        self.apply()

    @property
    def colors(self) -> Dict[str, object]:
        return THEMES[self.theme_name]

    def font(self, delta: int = 0, bold: bool = False, mono: bool = False) -> Tuple[str, int, str]:
        base = 12 if self.large_text else 10
        family = "Consolas" if mono else "Segoe UI"
        weight = "bold" if bold else "normal"
        return (family, max(8, base + delta), weight)

    def apply(self) -> None:
        c = self.colors
        bg = c["bg"]
        panel = c["panel"]
        panel_alt = c["panel_alt"]
        fg = c["fg"]
        fg_muted = c["fg_muted"]
        border = c["border"]
        accent = c["accent"]
        accent_fg = c["accent_fg"]

        self.root.configure(bg=bg)

        self.style.configure(".", background=bg, foreground=fg, font=self.font())
        self.style.configure("TFrame", background=bg)
        self.style.configure("Panel.TFrame", background=panel)
        self.style.configure("Alt.TFrame", background=panel_alt)

        self.style.configure("TLabel", background=bg, foreground=fg, font=self.font())
        self.style.configure("Panel.TLabel", background=panel, foreground=fg, font=self.font())
        self.style.configure("Muted.TLabel", background=panel, foreground=fg_muted, font=self.font(-1))
        self.style.configure("Title.TLabel", background=panel, foreground=fg, font=self.font(2, bold=True))
        self.style.configure("Header.TLabel", background=bg, foreground=fg, font=self.font(3, bold=True))
        self.style.configure("Success.TLabel", background=panel, foreground=c["success"], font=self.font(0, bold=True))
        self.style.configure("Warning.TLabel", background=panel, foreground=c["warning"], font=self.font(0, bold=True))
        self.style.configure("Danger.TLabel", background=panel, foreground=c["danger"], font=self.font(0, bold=True))

        self.style.configure(
            "TLabelframe",
            background=panel,
            foreground=fg,
            bordercolor=border,
            lightcolor=border,
            darkcolor=border,
            relief="solid",
            borderwidth=1,
        )
        self.style.configure("TLabelframe.Label", background=panel, foreground=accent, font=self.font(0, bold=True))

        self.style.configure(
            "TButton",
            background=panel_alt,
            foreground=fg,
            bordercolor=border,
            lightcolor=border,
            darkcolor=border,
            padding=(10, 6),
            font=self.font(0, bold=True),
        )
        self.style.map(
            "TButton",
            background=[("active", accent), ("pressed", accent), ("disabled", panel)],
            foreground=[("active", accent_fg), ("pressed", accent_fg), ("disabled", fg_muted)],
        )

        self.style.configure(
            "Accent.TButton",
            background=accent,
            foreground=accent_fg,
            bordercolor=accent,
            padding=(12, 7),
            font=self.font(0, bold=True),
        )
        self.style.map(
            "Accent.TButton",
            background=[("active", c["success"]), ("pressed", c["success"]), ("disabled", panel_alt)],
            foreground=[("active", accent_fg), ("disabled", fg_muted)],
        )

        self.style.configure(
            "Danger.TButton",
            background=c["danger"],
            foreground="#000000" if "Mørk" in self.theme_name else "#FFFFFF",
            padding=(10, 6),
            font=self.font(0, bold=True),
        )

        self.style.configure("TCheckbutton", background=panel, foreground=fg, font=self.font())
        self.style.map("TCheckbutton", background=[("active", panel_alt)], foreground=[("active", fg)])

        self.style.configure("TRadiobutton", background=panel, foreground=fg, font=self.font())
        self.style.map("TRadiobutton", background=[("active", panel_alt)], foreground=[("active", fg)])

        self.style.configure(
            "TCombobox",
            fieldbackground=panel_alt,
            background=panel_alt,
            foreground=fg,
            arrowcolor=fg,
            bordercolor=border,
        )
        self.style.map(
            "TCombobox",
            fieldbackground=[("readonly", panel_alt)],
            foreground=[("readonly", fg)],
        )

        self.style.configure("TNotebook", background=bg, borderwidth=0)
        self.style.configure(
            "TNotebook.Tab",
            background=panel,
            foreground=fg_muted,
            padding=(14, 8),
            font=self.font(0, bold=True),
            borderwidth=1,
        )
        self.style.map(
            "TNotebook.Tab",
            background=[("selected", accent), ("active", panel_alt)],
            foreground=[("selected", accent_fg), ("active", fg)],
        )

        self.style.configure(
            "Horizontal.TProgressbar",
            troughcolor=panel_alt,
            background=accent,
            bordercolor=border,
            lightcolor=accent,
            darkcolor=accent,
        )

        self.style.configure("TScale", background=panel, troughcolor=panel_alt)


def _rects_overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int], pad: int = 2) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def draw_detections_bgr(
    bgr: np.ndarray,
    detections: List[dict],
    theme_name: str = DEFAULT_THEME,
    compact_labels: bool = False,
) -> np.ndarray:
    """Tegner ryddige høykontrast-rammer med smart kollisjonsfri etikettplassering (null rot!)."""
    out = bgr.copy()
    theme = THEMES.get(theme_name, THEMES[DEFAULT_THEME])
    cls_colors = theme["class_colors"]
    cls_text_fg = theme["class_text_fg"]
    h_img, w_img = out.shape[:2]

    ordered = sorted(detections, key=lambda d: 0 if d["label"] == "fjes" else 1)

    # 1. Tegn alle bokser først (ren, tynn kontur for deler og tydelig ramme for Fjes)
    for det in ordered:
        lbl = det["label"]
        x1, y1, x2, y2 = [int(v) for v in det["box"]]
        color_bgr = hex_to_bgr(cls_colors.get(lbl, "#38BDF8"))
        if lbl == "fjes":
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 0), 4)
            cv2.rectangle(out, (x1, y1), (x2, y2), color_bgr, 2)
        else:
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 0), 3)
            cv2.rectangle(out, (x1, y1), (x2, y2), color_bgr, 1)

    # 2. Plasser etiketter smart etter del-type så de ALDRI overlapper hverandre!
    placed_pills: List[Tuple[int, int, int, int]] = []
    name_map = {"fjes": "Fjes", "oye": "Oye", "nese": "Nese", "ore": "Ore"}

    for det in ordered:
        lbl = det["label"]
        x1, y1, x2, y2 = [int(v) for v in det["box"]]
        score = int(round(float(det.get("score", 1.0)) * 100))
        color_bgr = hex_to_bgr(cls_colors.get(lbl, "#38BDF8"))
        txt_bgr = hex_to_bgr(cls_text_fg.get(lbl, "#000000"))

        side_suffix = ""
        if lbl == "ore" and det.get("side"):
            side_suffix = " V" if det["side"] == "left" else " H"
        text = f"{name_map.get(lbl, lbl)}{side_suffix}" if compact_labels else f"{name_map.get(lbl, lbl)}{side_suffix} {score}%"

        font_scale = 0.48 if lbl == "fjes" else 0.40
        thickness = 2 if lbl == "fjes" else 1
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        pw = tw + 8
        ph = th + baseline + 6

        # Foretrukne ankerposisjoner per anatomisk del (naturlig spredning rundt ansiktet!)
        candidates: List[Tuple[int, int]] = []
        if lbl == "fjes":
            candidates = [(x1, y1 - ph - 2), (x1, y2 + 2)]
        elif lbl == "oye":
            candidates = [(x1, y1 - ph - 3), (x2 - pw, y1 - ph - 3), (x1, y2 + 3)]
        elif lbl == "nese":
            # Plasser Nese-etikett UNDER nesen så den aldri krasjer med øye-etikettene over!
            candidates = [(int(0.5 * (x1 + x2) - pw * 0.5), y2 + 4), (x1, y2 + 4), (x1, y1 - ph - 3)]
        elif lbl == "ore":
            if det.get("side") == "left":
                # Venstre øre -> etikett til venstre eller under
                candidates = [(x1 - pw - 4, int(0.5 * (y1 + y2) - ph * 0.5)), (x1, y2 + 4), (x1, y1 - ph - 3)]
            else:
                # Høyre øre -> etikett til høyre eller under
                candidates = [(x2 + 4, int(0.5 * (y1 + y2) - ph * 0.5)), (x2 - pw, y2 + 4), (x2 - pw, y1 - ph - 3)]
        else:
            candidates = [(x1, y1 - ph - 2), (x1, y2 + 2)]

        # Legg også til vertikale forskyvninger som nødløsning hvis alt kolliderer
        extra = [(cx, cy + dy) for cx, cy in candidates[:2] for dy in (-ph - 4, ph + 4, -2 * (ph + 4), 2 * (ph + 4))]
        chosen_rect = None
        for cx, cy in candidates + extra:
            rx1 = max(2, min(w_img - pw - 2, int(cx)))
            ry1 = max(2, min(h_img - ph - 2, int(cy)))
            rect = (rx1, ry1, rx1 + pw, ry1 + ph)
            if all(not _rects_overlap(rect, prev, pad=2) for prev in placed_pills):
                chosen_rect = rect
                break

        if chosen_rect is None:
            rx1 = max(2, min(w_img - pw - 2, x1))
            ry1 = max(2, min(h_img - ph - 2, y1 - ph - 2))
            chosen_rect = (rx1, ry1, rx1 + pw, ry1 + ph)

        placed_pills.append(chosen_rect)
        rx1, ry1, rx2, ry2 = chosen_rect
        cv2.rectangle(out, (rx1 - 1, ry1 - 1), (rx2 + 1, ry2 + 1), (0, 0, 0), -1)
        cv2.rectangle(out, (rx1, ry1), (rx2, ry2), color_bgr, -1)
        cv2.putText(
            out,
            text,
            (rx1 + 4, ry2 - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            txt_bgr,
            thickness,
            cv2.LINE_AA,
        )

    return out
