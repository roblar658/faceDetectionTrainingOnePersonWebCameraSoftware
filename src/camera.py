"""Robust webkamera-håndtering for Windows (DirectShow) og Linux/macOS."""

from __future__ import annotations

import platform
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np


class WebcamManager:
    """Trådbasert webkamera-leser som hindrer at Tkinter-grensesnittet fryser."""

    def __init__(self) -> None:
        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._fps: float = 0.0
        self._device_index: int = 0
        self._error: str = ""

    @property
    def is_running(self) -> bool:
        return self._running and self._cap is not None and self._cap.isOpened()

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def last_error(self) -> str:
        return self._error

    def start(self, device_index: int = 0, width: int = 640, height: int = 480) -> Tuple[bool, str]:
        self.stop()
        self._device_index = int(device_index)
        self._error = ""

        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if platform.system() == "Windows" else [cv2.CAP_ANY]
        cap = None
        for backend in backends:
            c = cv2.VideoCapture(self._device_index, backend)
            if c.isOpened():
                cap = c
                break
            c.release()

        if cap is None or not cap.isOpened():
            self._error = (
                f"Kunne ikke åpne webkamera {self._device_index}. "
                "Sjekk at kameraet er tilkoblet og ikke opptatt i et annet program."
            )
            return False, self._error

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._cap = cap
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return True, f"Webkamera {self._device_index} startet ({width}x{height})."

    def _capture_loop(self) -> None:
        t_prev = time.perf_counter()
        frames = 0
        while self._running and self._cap is not None:
            ok, frame = self._cap.read()
            if ok and frame is not None:
                with self._lock:
                    self._latest_frame = frame
                frames += 1
                now = time.perf_counter()
                if now - t_prev >= 0.5:
                    self._fps = frames / (now - t_prev)
                    frames = 0
                    t_prev = now
            else:
                time.sleep(0.02)

    def read(self, mirror: bool = True) -> Optional[np.ndarray]:
        with self._lock:
            if self._latest_frame is None:
                return None
            frame = self._latest_frame.copy()
        if mirror:
            frame = cv2.flip(frame, 1)
        return frame

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        with self._lock:
            self._latest_frame = None
        self._fps = 0.0
