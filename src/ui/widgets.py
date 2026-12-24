"""Egendefinerte høykontrast-widgets: Kvalitetsmåler, Rullbar sidebar og Interaktivt bokslerret."""

from __future__ import annotations

import copy
import tkinter as tk
from tkinter import ttk
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk

from ..config import CLASS_META, DEFAULT_THEME, THEMES


class ScrollableFrame(ttk.Frame):
    """Responsiv vertikalt rullbar beholder slik at ingenting klippes på 1280x800-skjermer."""

    def __init__(self, parent: tk.Widget, width: int = 330, **kwargs) -> None:
        super().__init__(parent, style="Panel.TFrame", **kwargs)
        self.canvas = tk.Canvas(self, width=width, highlightthickness=0, borderwidth=0)
        self.vscroll = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas, style="Panel.TFrame")

        self.inner_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.vscroll.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        self.vscroll.pack(side="right", fill="y")

        self.inner.bind("<Configure>", self._on_inner_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<Enter>", self._bind_wheel)
        self.canvas.bind("<Leave>", self._unbind_wheel)

    def set_bg(self, bg_hex: str) -> None:
        self.canvas.configure(bg=bg_hex)

    def _on_inner_configure(self, _event=None) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event) -> None:
        self.canvas.itemconfigure(self.inner_id, width=event.width)

    def _bind_wheel(self, _event=None) -> None:
        self.canvas.bind_all("<MouseWheel>", self._on_wheel)

    def _unbind_wheel(self, _event=None) -> None:
        self.canvas.unbind_all("<MouseWheel>")

    def _on_wheel(self, event) -> None:
        if self.canvas.winfo_exists():
            delta = int(-1 * (event.delta / 120)) if event.delta else 0
            if delta:
                self.canvas.yview_scroll(delta, "units")


class QualityMeter(ttk.Frame):
    """Tydelig høykontrast-måler for Lysstyrke, Kontrast (RMS) eller Skarphet."""

    def __init__(self, parent: tk.Widget, title: str) -> None:
        super().__init__(parent, style="Panel.TFrame")
        top = ttk.Frame(self, style="Panel.TFrame")
        top.pack(fill="x")
        self.title_lbl = ttk.Label(top, text=title, style="Panel.TLabel")
        self.title_lbl.pack(side="left")
        self.val_lbl = ttk.Label(top, text="–", style="Muted.TLabel")
        self.val_lbl.pack(side="right")

        self.bar_canvas = tk.Canvas(self, height=12, highlightthickness=1, bd=0)
        self.bar_canvas.pack(fill="x", pady=(2, 2))
        self.status_lbl = ttk.Label(self, text="Venter på bilde...", style="Muted.TLabel")
        self.status_lbl.pack(anchor="w")

        self._pct = 0.0
        self._level = "muted"
        self._theme_name = DEFAULT_THEME
        self.bar_canvas.bind("<Configure>", lambda _e: self._redraw())

    def apply_theme(self, theme_name: str) -> None:
        self._theme_name = theme_name
        self._redraw()

    def update_value(self, pct: float, value_text: str, status_text: str, level: str) -> None:
        self._pct = max(0.0, min(100.0, float(pct)))
        self._level = level
        self.val_lbl.configure(text=value_text)
        style_map = {
            "success": "Success.TLabel",
            "warning": "Warning.TLabel",
            "danger": "Danger.TLabel",
        }
        self.status_lbl.configure(text=status_text, style=style_map.get(level, "Muted.TLabel"))
        self._redraw()

    def _redraw(self) -> None:
        theme = THEMES.get(self._theme_name, THEMES[DEFAULT_THEME])
        self.bar_canvas.configure(bg=theme["panel_alt"], highlightbackground=theme["border"])
        self.bar_canvas.delete("all")
        w = max(10, self.bar_canvas.winfo_width())
        h = max(8, self.bar_canvas.winfo_height())
        fill_w = int(round((self._pct / 100.0) * w))
        color = theme.get(self._level, theme["accent"])
        if fill_w > 0:
            self.bar_canvas.create_rectangle(0, 0, fill_w, h, fill=color, outline="")


# ---------- Rene geometrifunksjoner for flytting, skalering og treff-test (testbare uten GUI) ----------

MIN_BOX_SIZE = 10
HANDLE_NAMES = ("nw", "n", "ne", "e", "se", "s", "sw", "w")
HANDLE_CURSORS = {
    "nw": "size_nw_se",
    "se": "size_nw_se",
    "ne": "size_ne_sw",
    "sw": "size_ne_sw",
    "n": "size_ns",
    "s": "size_ns",
    "e": "size_we",
    "w": "size_we",
}


def compute_moved_box(
    orig_box: List[int],
    dx: int,
    dy: int,
    img_w: int,
    img_h: int,
) -> List[int]:
    """Flytter en boks med (dx, dy) innenfor bildekantene samtidig som størrelsen bevares."""
    x1, y1, x2, y2 = [int(v) for v in orig_box]
    bw = max(MIN_BOX_SIZE, x2 - x1)
    bh = max(MIN_BOX_SIZE, y2 - y1)
    nx1 = max(0, min(max(0, img_w - bw), x1 + int(dx)))
    ny1 = max(0, min(max(0, img_h - bh), y1 + int(dy)))
    return [nx1, ny1, min(img_w, nx1 + bw), min(img_h, ny1 + bh)]


def compute_resized_box(
    orig_box: List[int],
    handle: str,
    ix: int,
    iy: int,
    img_w: int,
    img_h: int,
    min_size: int = MIN_BOX_SIZE,
) -> List[int]:
    """Endrer størrelsen på en boks ved å dra i ett av 8 håndtak (hjørner eller kanter)."""
    x1, y1, x2, y2 = [int(v) for v in orig_box]
    ix = max(0, min(img_w, int(ix)))
    iy = max(0, min(img_h, int(iy)))

    if "w" in handle:
        x1 = min(ix, x2 - min_size)
    if "e" in handle:
        x2 = max(ix, x1 + min_size)
    if "n" in handle:
        y1 = min(iy, y2 - min_size)
    if "s" in handle:
        y2 = max(iy, y1 + min_size)

    x1 = max(0, min(img_w - min_size, x1))
    y1 = max(0, min(img_h - min_size, y1))
    x2 = max(x1 + min_size, min(img_w, x2))
    y2 = max(y1 + min_size, min(img_h, y2))
    return [x1, y1, x2, y2]


def find_best_box_at_point(boxes: List[dict], ix: int, iy: int) -> Optional[int]:
    """Velger minste (mest spesifikke) boks som inneholder (ix, iy) slik at Øye/Nese/Øre prioriteres over Fjes."""
    best_idx: Optional[int] = None
    best_area = float("inf")
    for idx, b in enumerate(boxes):
        x1, y1, x2, y2 = b["box"]
        if x1 <= ix <= x2 and y1 <= iy <= y2:
            area = max(1.0, float((x2 - x1) * (y2 - y1)))
            if area <= best_area:
                best_area = area
                best_idx = idx
    return best_idx


def sync_ear_sides(boxes: List[dict]) -> None:
    """Oppdaterer side ('left'/'right') for øre-bokser relativt til fjes-boksens midtlinje."""
    faces = [b["box"] for b in boxes if b.get("label") == "fjes"]
    if not faces:
        return
    fbox = max(faces, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
    face_mid_x = 0.5 * (fbox[0] + fbox[2])
    for b in boxes:
        if b.get("label") == "ore":
            ecx = 0.5 * (b["box"][0] + b["box"][2])
            b["side"] = "left" if ecx <= face_mid_x else "right"


class AnnotationCanvas(tk.Canvas):
    """Interaktivt høykontrast bilde- og bokslerret med flytting, skalering, piltaster og angre-stakk."""

    HANDLE_RADIUS = 5
    HANDLE_HIT_PX = 10

    def __init__(
        self,
        parent: tk.Widget,
        on_boxes_changed: Optional[Callable[[List[dict]], None]] = None,
        allow_drawing: bool = True,
        allow_editing: bool = True,
        empty_text: str = "Ingen bilde valgt ennå.\nTa bilder med webkamera eller importer et bilde.",
    ) -> None:
        super().__init__(parent, highlightthickness=2, cursor="arrow")
        self.on_boxes_changed = on_boxes_changed
        self.allow_drawing = allow_drawing
        self.allow_editing = allow_editing
        self.empty_text = empty_text
        self.theme_name = DEFAULT_THEME
        self.active_class = "fjes"

        self._orig_bgr: Optional[np.ndarray] = None
        self._display_bgr: Optional[np.ndarray] = None
        self._photo: Optional[ImageTk.PhotoImage] = None

        self._scale = 1.0
        self._off_x = 0.0
        self._off_y = 0.0
        self._img_w = 0
        self._img_h = 0

        self.boxes: List[dict] = []
        self.predictions: List[dict] = []
        self.selected_idx: Optional[int] = None
        self._undo_stack: List[List[dict]] = []

        # Interaksjonstilstand: None | "move" | "resize" | "draw"
        self._drag_mode: Optional[str] = None
        self._drag_handle: Optional[str] = None
        self._drag_orig_box: Optional[List[int]] = None
        self._drag_press_img: Optional[Tuple[int, int]] = None
        self._drag_start_canvas: Optional[Tuple[float, float]] = None
        self._drag_rect_id: Optional[int] = None
        self._drag_snapshot: Optional[List[dict]] = None
        self._drag_changed: bool = False
        self._cross_h: Optional[int] = None
        self._cross_v: Optional[int] = None

        self.bind("<Configure>", lambda _e: self.redraw())
        if allow_drawing or allow_editing:
            self.bind("<ButtonPress-1>", self._on_press)
            self.bind("<B1-Motion>", self._on_drag)
            self.bind("<ButtonRelease-1>", self._on_release)
            self.bind("<ButtonPress-3>", self._on_right_click)
            self.bind("<Motion>", self._on_motion)
            self.bind("<Leave>", self._on_leave)

    def apply_theme(self, theme_name: str) -> None:
        self.theme_name = theme_name
        t = THEMES.get(theme_name, THEMES[DEFAULT_THEME])
        self.configure(bg=t["canvas_bg"], highlightbackground=t["border"])
        self.redraw()

    def set_drawing_enabled(self, enabled: bool) -> None:
        self.allow_drawing = bool(enabled)
        if not self.allow_drawing:
            self._clear_crosshair()
            self.configure(cursor="arrow")

    def set_image(
        self,
        bgr: Optional[np.ndarray],
        boxes: Optional[List[dict]] = None,
        predictions: Optional[List[dict]] = None,
        reset_undo: bool = True,
    ) -> None:
        self._orig_bgr = bgr.copy() if bgr is not None else None
        self._display_bgr = self._orig_bgr
        if boxes is not None:
            self.boxes = [copy.deepcopy(b) for b in boxes]
            self.selected_idx = None
        if predictions is not None:
            self.predictions = [copy.deepcopy(p) for p in predictions]
        if reset_undo:
            self._undo_stack.clear()
        self.redraw()

    def set_display_image_only(self, display_bgr: Optional[np.ndarray]) -> None:
        self._display_bgr = display_bgr.copy() if display_bgr is not None else self._orig_bgr
        self.redraw()

    def set_predictions(self, predictions: List[dict]) -> None:
        self.predictions = [copy.deepcopy(p) for p in predictions]
        self.redraw()

    def _push_undo(self, snapshot: Optional[List[dict]] = None) -> None:
        snap = copy.deepcopy(self.boxes if snapshot is None else snapshot)
        self._undo_stack.append(snap)
        if len(self._undo_stack) > 30:
            self._undo_stack.pop(0)

    def undo_last(self) -> bool:
        """Angrer siste flytting, størrelsesendring, sletting eller tegning."""
        if not self._undo_stack:
            return False
        self.boxes = self._undo_stack.pop()
        if self.selected_idx is not None and self.selected_idx >= len(self.boxes):
            self.selected_idx = None
        self.redraw()
        if self.on_boxes_changed:
            self.on_boxes_changed(self.boxes)
        return True

    def delete_selected(self) -> bool:
        if self.selected_idx is not None and 0 <= self.selected_idx < len(self.boxes):
            self._push_undo()
            self.boxes.pop(self.selected_idx)
            self.selected_idx = None
            self.redraw()
            if self.on_boxes_changed:
                self.on_boxes_changed(self.boxes)
            return True
        return False

    def clear_boxes(self) -> None:
        if self.boxes:
            self._push_undo()
        self.boxes = []
        self.selected_idx = None
        self.redraw()
        if self.on_boxes_changed:
            self.on_boxes_changed(self.boxes)

    def nudge_selected(self, dx: int, dy: int) -> bool:
        """Finjusterer valgt boks med (dx, dy) piksler via piltastene."""
        if not self.allow_editing or self._img_w == 0:
            return False
        if self.selected_idx is None or not (0 <= self.selected_idx < len(self.boxes)):
            return False
        self._push_undo()
        b = self.boxes[self.selected_idx]
        b["box"] = compute_moved_box(b["box"], dx, dy, self._img_w, self._img_h)
        b["edited"] = True
        sync_ear_sides(self.boxes)
        self.redraw()
        if self.on_boxes_changed:
            self.on_boxes_changed(self.boxes)
        return True

    # ---------- Koordinat- og håndtakshjelpere ----------

    def _img_to_canvas(self, x: float, y: float) -> Tuple[float, float]:
        return (self._off_x + x * self._scale, self._off_y + y * self._scale)

    def _canvas_to_img(self, cx: float, cy: float) -> Tuple[int, int]:
        if self._scale <= 1e-6 or self._img_w == 0:
            return (0, 0)
        ix = int(round((cx - self._off_x) / self._scale))
        iy = int(round((cy - self._off_y) / self._scale))
        return (max(0, min(self._img_w, ix)), max(0, min(self._img_h, iy)))

    def _box_handle_positions(self, box: List[int]) -> List[Tuple[str, float, float]]:
        x1, y1, x2, y2 = box
        cx1, cy1 = self._img_to_canvas(x1, y1)
        cx2, cy2 = self._img_to_canvas(x2, y2)
        mx = 0.5 * (cx1 + cx2)
        my = 0.5 * (cy1 + cy2)
        return [
            ("nw", cx1, cy1),
            ("n", mx, cy1),
            ("ne", cx2, cy1),
            ("e", cx2, my),
            ("se", cx2, cy2),
            ("s", mx, cy2),
            ("sw", cx1, cy2),
            ("w", cx1, my),
        ]

    def _hit_test_handle(self, cx: float, cy: float) -> Tuple[Optional[int], Optional[str]]:
        """Sjekker om musepekeren treffer et skaleringshåndtak (prioriterer valgt boks)."""
        if not self.allow_editing or not self.boxes:
            return (None, None)

        order = []
        if self.selected_idx is not None and 0 <= self.selected_idx < len(self.boxes):
            order.append(self.selected_idx)
        # Deretter øvrige bokser sortert fra minst til størst
        rest = [i for i in range(len(self.boxes)) if i != self.selected_idx]
        rest.sort(key=lambda i: (self.boxes[i]["box"][2] - self.boxes[i]["box"][0]) * (self.boxes[i]["box"][3] - self.boxes[i]["box"][1]))
        order.extend(rest)

        hit_r2 = self.HANDLE_HIT_PX * self.HANDLE_HIT_PX
        for idx in order:
            for hname, hx, hy in self._box_handle_positions(self.boxes[idx]["box"]):
                if (cx - hx) ** 2 + (cy - hy) ** 2 <= hit_r2:
                    return (idx, hname)
        return (None, None)

    # ---------- Tegning (ryddig + kollisjonsfrie etiketter + håndtak) ----------

    @staticmethod
    def _rects_overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float], pad: float = 2.0) -> bool:
        return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])

    def redraw(self) -> None:
        self.delete("all")
        t = THEMES.get(self.theme_name, THEMES[DEFAULT_THEME])
        cw = max(10, self.winfo_width())
        ch = max(10, self.winfo_height())

        if self._display_bgr is None:
            self.create_text(
                cw // 2,
                ch // 2,
                text=self.empty_text,
                fill=t["fg_muted"],
                font=("Segoe UI", 12, "bold"),
                justify="center",
            )
            return

        ih, iw = self._display_bgr.shape[:2]
        self._img_w, self._img_h = iw, ih
        scale = min((cw - 12) / float(iw), (ch - 12) / float(ih))
        scale = max(0.05, scale)
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))
        self._scale = nw / float(iw)
        self._off_x = (cw - nw) * 0.5
        self._off_y = (ch - nh) * 0.5

        rgb = cv2.cvtColor(self._display_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR)
        self._photo = ImageTk.PhotoImage(pil_img)
        self.create_image(self._off_x, self._off_y, anchor="nw", image=self._photo)

        cls_colors = t["class_colors"]
        cls_text_fg = t["class_text_fg"]
        placed_pills: List[Tuple[float, float, float, float]] = []

        # Tegn Fjes først så Øye/Nese/Øre ligger synlig oppå
        draw_order = sorted(range(len(self.boxes)), key=lambda i: (0 if self.boxes[i]["label"] == "fjes" else 1, i == self.selected_idx))

        for idx in draw_order:
            b = self.boxes[idx]
            lbl = b["label"]
            x1, y1, x2, y2 = b["box"]
            cx1, cy1 = self._img_to_canvas(x1, y1)
            cx2, cy2 = self._img_to_canvas(x2, y2)
            col = cls_colors.get(lbl, "#38BDF8")
            tfg = cls_text_fg.get(lbl, "#000000")
            is_sel = idx == self.selected_idx
            width = 3 if is_sel else (2 if lbl == "fjes" else 2)

            self.create_rectangle(cx1, cy1, cx2, cy2, outline="#000000", width=width + 2)
            self.create_rectangle(cx1, cy1, cx2, cy2, outline=col, width=width)

            # Tegn 8 tydelige skaleringshåndtak på valgt boks
            if is_sel and self.allow_editing:
                hr = self.HANDLE_RADIUS
                for _, hx, hy in self._box_handle_positions(b["box"]):
                    self.create_rectangle(hx - hr - 1, hy - hr - 1, hx + hr + 1, hy + hr + 1, fill="#000000", outline="")
                    self.create_rectangle(hx - hr, hy - hr, hx + hr, hy + hr, fill="#FFFFFF", outline=col, width=2)

            name = CLASS_META.get(lbl, {}).get("label", lbl)
            side = ""
            if lbl == "ore" and b.get("side"):
                side = " V" if b["side"] == "left" else " H"
            suffix = ""
            if self.predictions:
                label_txt = f"Fasit: {name}{side}"
            else:
                if b.get("edited"):
                    suffix = " *"
                elif "score" in b:
                    suffix = f" {int(round(float(b['score']) * 100))}%"
                label_txt = f"{name}{side}{suffix}"

            self._draw_pill_smart(lbl, b.get("side"), cx1, cy1, cx2, cy2, label_txt, col, tfg, cw, ch, placed_pills)

        for p in self.predictions:
            lbl = p["label"]
            x1, y1, x2, y2 = p["box"]
            cx1, cy1 = self._img_to_canvas(x1, y1)
            cx2, cy2 = self._img_to_canvas(x2, y2)
            col = cls_colors.get(lbl, "#38BDF8")
            tfg = cls_text_fg.get(lbl, "#000000")
            score = int(round(float(p.get("score", 0.0)) * 100))

            self.create_rectangle(cx1, cy1, cx2, cy2, outline="#000000", width=4, dash=(6, 4))
            self.create_rectangle(cx1, cy1, cx2, cy2, outline=col, width=2, dash=(6, 4))

            name = CLASS_META.get(lbl, {}).get("label", lbl)
            side = ""
            if lbl == "ore" and p.get("side"):
                side = " V" if p["side"] == "left" else " H"
            self._draw_pill_smart(lbl, p.get("side"), cx1, cy1, cx2, cy2, f"{name}{side} {score}%", col, tfg, cw, ch, placed_pills, prefer_bottom=True)

    def _draw_pill_smart(
        self,
        lbl: str,
        side: Optional[str],
        cx1: float,
        cy1: float,
        cx2: float,
        cy2: float,
        text: str,
        bg: str,
        fg: str,
        cw: int,
        ch: int,
        placed: List[Tuple[float, float, float, float]],
        prefer_bottom: bool = False,
    ) -> None:
        # Estimer pille-størrelse raskt før plassering
        tid = self.create_text(0, 0, text=text, anchor="nw", fill=fg, font=("Segoe UI", 9, "bold"))
        tb = self.bbox(tid)
        pw = (tb[2] - tb[0]) + 8 if tb else 60
        ph = (tb[3] - tb[1]) + 4 if tb else 18

        if prefer_bottom:
            cands = [(cx1, cy2 + 3), (cx1, cy1 - ph - 3)]
        elif lbl == "fjes":
            cands = [(cx1, cy1 - ph - 4), (cx1, cy2 + 4)]
        elif lbl == "oye":
            cands = [(cx1, cy1 - ph - 4), (cx2 - pw, cy1 - ph - 4), (cx1, cy2 + 4)]
        elif lbl == "nese":
            cands = [(0.5 * (cx1 + cx2) - pw * 0.5, cy2 + 4), (cx1, cy2 + 4), (cx1, cy1 - ph - 4)]
        elif lbl == "ore":
            if side == "left":
                cands = [(cx1 - pw - 5, 0.5 * (cy1 + cy2) - ph * 0.5), (cx1, cy2 + 4), (cx1, cy1 - ph - 4)]
            else:
                cands = [(cx2 + 5, 0.5 * (cy1 + cy2) - ph * 0.5), (cx2 - pw, cy2 + 4), (cx2 - pw, cy1 - ph - 4)]
        else:
            cands = [(cx1, cy1 - ph - 4), (cx1, cy2 + 4)]

        extra = [(px, py + dy) for px, py in cands[:2] for dy in (-ph - 4, ph + 4, -2 * (ph + 4), 2 * (ph + 4))]
        chosen = None
        for px, py in cands + extra:
            rx1 = max(3.0, min(cw - pw - 3.0, px))
            ry1 = max(3.0, min(ch - ph - 3.0, py))
            rect = (rx1, ry1, rx1 + pw, ry1 + ph)
            if all(not self._rects_overlap(rect, prev) for prev in placed):
                chosen = rect
                break
        if chosen is None:
            rx1 = max(3.0, min(cw - pw - 3.0, cx1))
            ry1 = max(3.0, min(ch - ph - 3.0, cy1 - ph - 4))
            chosen = (rx1, ry1, rx1 + pw, ry1 + ph)

        placed.append(chosen)
        rx1, ry1, rx2, ry2 = chosen
        self.coords(tid, rx1 + 4, ry1 + 2)
        rid = self.create_rectangle(rx1, ry1, rx2, ry2, fill=bg, outline="#000000", width=1)
        self.tag_lower(rid, tid)

    # ---------- Interaksjon (flytte, skalere, tegne, høyreklikk-slett) ----------

    def _on_leave(self, _event=None) -> None:
        self._clear_crosshair()
        self.configure(cursor="arrow")

    def _on_motion(self, event) -> None:
        self._clear_crosshair()
        if self._display_bgr is None:
            return

        if self.allow_editing:
            h_idx, h_name = self._hit_test_handle(event.x, event.y)
            if h_idx is not None and h_name is not None:
                self.configure(cursor=HANDLE_CURSORS.get(h_name, "arrow"))
                return
            ix, iy = self._canvas_to_img(event.x, event.y)
            b_idx = find_best_box_at_point(self.boxes, ix, iy)
            if b_idx is not None and not self.allow_drawing:
                self.configure(cursor="fleur")
                return
            if b_idx is not None and b_idx == self.selected_idx:
                self.configure(cursor="fleur")
                return

        if self.allow_drawing:
            self.configure(cursor="crosshair")
            t = THEMES.get(self.theme_name, THEMES[DEFAULT_THEME])
            col = t["class_colors"].get(self.active_class, "#38BDF8")
            cw, ch = self.winfo_width(), self.winfo_height()
            self._cross_h = self.create_line(0, event.y, cw, event.y, fill=col, dash=(3, 5))
            self._cross_v = self.create_line(event.x, 0, event.x, ch, fill=col, dash=(3, 5))
        else:
            self.configure(cursor="arrow")

    def _clear_crosshair(self, _event=None) -> None:
        if self._cross_h is not None:
            self.delete(self._cross_h)
            self._cross_h = None
        if self._cross_v is not None:
            self.delete(self._cross_v)
            self._cross_v = None

    def _on_press(self, event) -> None:
        if self._display_bgr is None:
            return
        self.focus_set()
        ix, iy = self._canvas_to_img(event.x, event.y)

        # 1. Prioritet: Skaleringshåndtak på valgt eller eksisterende boks
        if self.allow_editing:
            h_idx, h_name = self._hit_test_handle(event.x, event.y)
            if h_idx is not None and h_name is not None:
                self.selected_idx = h_idx
                self._drag_mode = "resize"
                self._drag_handle = h_name
                self._drag_orig_box = list(self.boxes[h_idx]["box"])
                self._drag_press_img = (ix, iy)
                self._drag_snapshot = copy.deepcopy(self.boxes)
                self._drag_changed = False
                self.redraw()
                return

            # 2. Prioritet: Flytt eksisterende boks (i Flytt/Juster-modus, eller hvis den valgte boksen tas tak i)
            hit_idx = find_best_box_at_point(self.boxes, ix, iy)
            if hit_idx is not None and (not self.allow_drawing or hit_idx == self.selected_idx):
                self.selected_idx = hit_idx
                self._drag_mode = "move"
                self._drag_orig_box = list(self.boxes[hit_idx]["box"])
                self._drag_press_img = (ix, iy)
                self._drag_snapshot = copy.deepcopy(self.boxes)
                self._drag_changed = False
                self.configure(cursor="fleur")
                self.redraw()
                return

        # 3. Prioritet: Tegn ny boks hvis tegnemodus er aktiv
        if self.allow_drawing:
            self._drag_mode = "draw"
            self._drag_start_canvas = (event.x, event.y)
            self._drag_rect_id = None
            return

        # Klikk på tom bakgrunn i Flytt/Juster-modus -> avvelg
        self.selected_idx = None
        self._drag_mode = None
        self.redraw()

    def _on_drag(self, event) -> None:
        if self._drag_mode is None or self._display_bgr is None:
            return

        if self._drag_mode == "move" and self.selected_idx is not None and self._drag_orig_box and self._drag_press_img:
            ix, iy = self._canvas_to_img(event.x, event.y)
            dx = ix - self._drag_press_img[0]
            dy = iy - self._drag_press_img[1]
            new_box = compute_moved_box(self._drag_orig_box, dx, dy, self._img_w, self._img_h)
            if new_box != self.boxes[self.selected_idx]["box"]:
                self.boxes[self.selected_idx]["box"] = new_box
                self.boxes[self.selected_idx]["edited"] = True
                self._drag_changed = True
                self.redraw()
            return

        if self._drag_mode == "resize" and self.selected_idx is not None and self._drag_orig_box and self._drag_handle:
            ix, iy = self._canvas_to_img(event.x, event.y)
            new_box = compute_resized_box(self._drag_orig_box, self._drag_handle, ix, iy, self._img_w, self._img_h)
            if new_box != self.boxes[self.selected_idx]["box"]:
                self.boxes[self.selected_idx]["box"] = new_box
                self.boxes[self.selected_idx]["edited"] = True
                self._drag_changed = True
                self.redraw()
            return

        if self._drag_mode == "draw" and self._drag_start_canvas is not None:
            if self._drag_rect_id is not None:
                self.delete(self._drag_rect_id)
            t = THEMES.get(self.theme_name, THEMES[DEFAULT_THEME])
            col = t["class_colors"].get(self.active_class, "#38BDF8")
            x0, y0 = self._drag_start_canvas
            self._drag_rect_id = self.create_rectangle(x0, y0, event.x, event.y, outline=col, width=2, dash=(4, 3))

    def _on_release(self, event) -> None:
        mode = self._drag_mode
        self._drag_mode = None
        self._drag_handle = None

        if mode in ("move", "resize"):
            if self._drag_changed and self._drag_snapshot is not None:
                self._push_undo(self._drag_snapshot)
                sync_ear_sides(self.boxes)
                self.redraw()
                if self.on_boxes_changed:
                    self.on_boxes_changed(self.boxes)
            self._drag_orig_box = None
            self._drag_press_img = None
            self._drag_snapshot = None
            self._drag_changed = False
            return

        if mode == "draw" and self._drag_start_canvas is not None:
            x0, y0 = self._drag_start_canvas
            self._drag_start_canvas = None
            if self._drag_rect_id is not None:
                self.delete(self._drag_rect_id)
                self._drag_rect_id = None

            # Lite klikk i tegnemodus -> velg eksisterende boks under musepekeren (så den kan flyttes/skaleres!)
            if abs(event.x - x0) < 6 and abs(event.y - y0) < 6:
                ix, iy = self._canvas_to_img(event.x, event.y)
                self.selected_idx = find_best_box_at_point(self.boxes, ix, iy)
                self.redraw()
                return

            ix1, iy1 = self._canvas_to_img(x0, y0)
            ix2, iy2 = self._canvas_to_img(event.x, event.y)
            x1, x2 = sorted((ix1, ix2))
            y1, y2 = sorted((iy1, iy2))
            if (x2 - x1) >= MIN_BOX_SIZE and (y2 - y1) >= MIN_BOX_SIZE:
                self._push_undo()
                new_item = {"label": self.active_class, "box": [x1, y1, x2, y2], "edited": True}
                self.boxes.append(new_item)
                sync_ear_sides(self.boxes)
                self.selected_idx = len(self.boxes) - 1
                self.redraw()
                if self.on_boxes_changed:
                    self.on_boxes_changed(self.boxes)

    def _on_right_click(self, event) -> None:
        """Høyreklikk sletter den mest spesifikke boksen under musepekeren."""
        if self._display_bgr is None or not self.allow_editing:
            return
        ix, iy = self._canvas_to_img(event.x, event.y)
        hit_idx = find_best_box_at_point(self.boxes, ix, iy)
        if hit_idx is not None:
            self._push_undo()
            self.boxes.pop(hit_idx)
            self.selected_idx = None
            self.redraw()
            if self.on_boxes_changed:
                self.on_boxes_changed(self.boxes)
