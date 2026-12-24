"""Datavern-vakt: Streng separasjon mellom 1-person treningsdata og AI-verifiseringsbilder.

Regel:
- Treningsdata ligger KUN i data/train_person/ og skal kun komme fra webkamera (1 person).
- AI-genererte bilder (f.eks. fra Gemini) ligger i data/verification_ai/ og kan BARE
  brukes til verifisering/evaluering – ALDRI til trening.
- Hash-sjekk (SHA-256) blokkerer også eventuelle kopier av verifiseringsbilder som
  ved uhell kopieres inn i treningsmappen.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import (
    CLASSES,
    TRAIN_ANNOTATIONS_FILE,
    TRAIN_DIR,
    VERIFY_ANNOTATIONS_FILE,
    VERIFY_DIR,
    VERIFY_MANIFEST_FILE,
)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class TrainingDataPolicyError(RuntimeError):
    """Kastes hvis et verifiserings- eller AI-bilde forsøkes brukt i trening."""


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class DatasetGuard:
    """Forvalter trenings- og verifiseringsdata med streng separasjon."""

    def __init__(
        self,
        train_dir: Path = TRAIN_DIR,
        verify_dir: Path = VERIFY_DIR,
    ) -> None:
        self.train_dir = Path(train_dir)
        self.verify_dir = Path(verify_dir)
        self.train_dir.mkdir(parents=True, exist_ok=True)
        self.verify_dir.mkdir(parents=True, exist_ok=True)

        self.train_ann_file = self.train_dir / TRAIN_ANNOTATIONS_FILE.name
        self.verify_ann_file = self.verify_dir / VERIFY_ANNOTATIONS_FILE.name
        self.verify_manifest_file = self.verify_dir / VERIFY_MANIFEST_FILE.name

        self._ensure_files()

    def _ensure_files(self) -> None:
        if not self.train_ann_file.exists():
            self._save_json(self.train_ann_file, {"policy": "single_person_webcam_only", "images": {}})
        if not self.verify_ann_file.exists():
            self._save_json(self.verify_ann_file, {"policy": "verification_only_never_train", "images": {}})
        if not self.verify_manifest_file.exists():
            self._save_json(self.verify_manifest_file, {"policy": "ai_verification_only", "files": {}})

    @staticmethod
    def _load_json(path: Path) -> dict:
        if not path.exists():
            return {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}

    @staticmethod
    def _save_json(path: Path, data: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        tmp.replace(path)

    def get_verification_hashes(self) -> Dict[str, str]:
        """Returnerer {sha256: filename} for alle bilder i verification_ai/."""
        hashes: Dict[str, str] = {}
        manifest = self._load_json(self.verify_manifest_file)
        files_meta = manifest.get("files", {})
        changed = False

        for p in sorted(self.verify_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS:
                entry = files_meta.get(p.name)
                if entry and entry.get("sha256"):
                    digest = entry["sha256"]
                else:
                    digest = compute_sha256(p)
                    files_meta[p.name] = {
                        "source": "ai_generated_verification_only",
                        "allow_in_training": False,
                        "sha256": digest,
                        "added_at": datetime.now().isoformat(timespec="seconds"),
                    }
                    changed = True
                hashes[digest] = p.name

        if changed:
            manifest["policy"] = "ai_verification_only"
            manifest["files"] = files_meta
            self._save_json(self.verify_manifest_file, manifest)
        return hashes

    def is_path_in_verify_dir(self, path: Path) -> bool:
        try:
            Path(path).resolve().relative_to(self.verify_dir.resolve())
            return True
        except ValueError:
            return False

    def assert_training_allowed(self, image_path: Path, meta: Optional[dict] = None) -> None:
        """Verifiserer at bildet har lov til å inngå i treningssettet."""
        p = Path(image_path).resolve()
        if self.is_path_in_verify_dir(p):
            raise TrainingDataPolicyError(
                f"BLOKKERT: '{p.name}' ligger i verifiseringsmappen og kan ALDRI brukes i trening."
            )
        if meta:
            if meta.get("allow_in_training") is False:
                raise TrainingDataPolicyError(
                    f"BLOKKERT: '{p.name}' er merket med allow_in_training=False."
                )
            src = str(meta.get("source", "")).lower()
            if "ai" in src or "gemini" in src or "verif" in src:
                raise TrainingDataPolicyError(
                    f"BLOKKERT: '{p.name}' har kilde '{src}' (kun verifisering)."
                )
        lower_name = p.name.lower()
        if any(tok in lower_name for tok in ("gemini_verify", "ai_verify", "watermarked_img")):
            raise TrainingDataPolicyError(
                f"BLOKKERT: Filnavnet '{p.name}' indikerer et AI-verifiseringsbilde."
            )
        if p.exists():
            digest = compute_sha256(p)
            verify_hashes = self.get_verification_hashes()
            if digest in verify_hashes:
                raise TrainingDataPolicyError(
                    f"BLOKKERT: '{p.name}' har identisk SHA-256 som verifiseringsbildet "
                    f"'{verify_hashes[digest]}' og er derfor utestengt fra trening."
                )

    def list_train_images(self) -> List[Path]:
        return [
            p for p in sorted(self.train_dir.iterdir())
            if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
        ]

    def load_train_annotations(self) -> dict:
        data = self._load_json(self.train_ann_file)
        data.setdefault("policy", "single_person_webcam_only")
        data.setdefault("images", {})
        return data

    def save_train_annotations(self, data: dict) -> None:
        data["policy"] = "single_person_webcam_only"
        self._save_json(self.train_ann_file, data)

    def register_train_image(
        self,
        image_path: Path,
        pose_label: str = "",
        source: str = "webcam_single_person",
        quality_metrics: Optional[dict] = None,
        pose_verification: Optional[dict] = None,
    ) -> dict:
        self.assert_training_allowed(image_path, {"source": source, "allow_in_training": True})
        data = self.load_train_annotations()
        entry = data["images"].get(image_path.name, {})
        entry.update({
            "source": source,
            "allow_in_training": True,
            "pose": pose_label,
            "captured_at": entry.get("captured_at") or datetime.now().isoformat(timespec="seconds"),
            "sha256": compute_sha256(image_path),
            "quality": quality_metrics or entry.get("quality", {}),
            "pose_verification": pose_verification or entry.get("pose_verification", {}),
            "boxes": entry.get("boxes", []),
        })
        data["images"][image_path.name] = entry
        self.save_train_annotations(data)
        return entry

    def set_train_boxes(self, filename: str, boxes: List[dict]) -> None:
        img_path = self.train_dir / filename
        self.assert_training_allowed(img_path)
        data = self.load_train_annotations()
        entry = data["images"].setdefault(
            filename,
            {
                "source": "webcam_single_person",
                "allow_in_training": True,
                "captured_at": datetime.now().isoformat(timespec="seconds"),
                "boxes": [],
            },
        )
        entry["boxes"] = boxes
        self.save_train_annotations(data)

    def set_train_excluded(self, filename: str, excluded: bool) -> None:
        data = self.load_train_annotations()
        entry = data["images"].setdefault(
            filename,
            {
                "source": "webcam_single_person",
                "allow_in_training": True,
                "captured_at": datetime.now().isoformat(timespec="seconds"),
                "boxes": [],
            },
        )
        entry["excluded_from_training"] = bool(excluded)
        self.save_train_annotations(data)

    def clear_train_boxes(self, filename: str) -> int:
        """Sletter alle annoteringer (bokser) fra ett enkelt treningsbilde."""
        data = self.load_train_annotations()
        entry = data.get("images", {}).get(filename)
        if not entry:
            return 0
        removed = len(entry.get("boxes", []))
        entry["boxes"] = []
        self.save_train_annotations(data)
        return removed

    def clear_all_train_boxes(self) -> Tuple[int, int]:
        """Sletter alle annoteringer (bokser) fra alle treningsbilder (beholder bildefilene)."""
        data = self.load_train_annotations()
        images = data.get("images", {})
        img_cnt = 0
        box_cnt = 0
        for entry in images.values():
            n = len(entry.get("boxes", []))
            if n > 0:
                img_cnt += 1
                box_cnt += n
            entry["boxes"] = []
        self.save_train_annotations(data)
        return img_cnt, box_cnt

    def delete_train_image(self, filename: str) -> None:
        img_path = self.train_dir / filename
        if img_path.exists():
            img_path.unlink()
        data = self.load_train_annotations()
        data.get("images", {}).pop(filename, None)
        self.save_train_annotations(data)

    def delete_all_train_images(self) -> int:
        """Sletter alle treningsbilder i data/train_person/ og nullstiller annotations.json.

        Rører ALDRI verifiseringsmappen (data/verification_ai/).
        """
        imgs = self.list_train_images()
        deleted = 0
        for p in imgs:
            try:
                p.unlink()
                deleted += 1
            except OSError:
                pass
        self.save_train_annotations({"policy": "single_person_webcam_only", "images": {}})
        return deleted

    def validate_all_training_data(self) -> Tuple[List[Tuple[Path, List[dict]]], List[str]]:
        data = self.load_train_annotations()
        images_meta = data.get("images", {})
        valid: List[Tuple[Path, List[dict]]] = []
        warnings: List[str] = []

        for img_path in self.list_train_images():
            meta = images_meta.get(img_path.name, {})
            try:
                self.assert_training_allowed(img_path, meta)
            except TrainingDataPolicyError as exc:
                warnings.append(str(exc))
                continue
            boxes = meta.get("boxes", [])
            if boxes:
                valid.append((img_path, boxes))
        return valid, warnings

    def get_training_stats(self) -> dict:
        data = self.load_train_annotations()
        images_meta = data.get("images", {})
        all_imgs = self.list_train_images()
        counts = {c: 0 for c in CLASSES}
        annotated_imgs = 0
        blocked = 0

        for p in all_imgs:
            meta = images_meta.get(p.name, {})
            try:
                self.assert_training_allowed(p, meta)
            except TrainingDataPolicyError:
                blocked += 1
                continue
            boxes = meta.get("boxes", [])
            if boxes:
                annotated_imgs += 1
            for b in boxes:
                cls = b.get("label")
                if cls in counts:
                    counts[cls] += 1

        return {
            "total_images": len(all_imgs),
            "annotated_images": annotated_imgs,
            "blocked_images": blocked,
            "class_counts": counts,
            "verification_images": len(self.list_verification_images()),
        }

    def list_verification_images(self) -> List[Path]:
        return [
            p for p in sorted(self.verify_dir.iterdir())
            if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
        ]

    def import_verification_image(self, src_path: Path, source_tag: str = "ai_generated_gemini") -> Path:
        src = Path(src_path)
        if not src.exists():
            raise FileNotFoundError(f"Fant ikke filen: {src}")
        dest = self.verify_dir / src.name
        if dest.exists() and compute_sha256(dest) != compute_sha256(src):
            stem, suf = src.stem, src.suffix
            idx = 1
            while (self.verify_dir / f"{stem}_{idx}{suf}").exists():
                idx += 1
            dest = self.verify_dir / f"{stem}_{idx}{suf}"
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)

        digest = compute_sha256(dest)
        manifest = self._load_json(self.verify_manifest_file)
        manifest["policy"] = "ai_verification_only"
        files = manifest.setdefault("files", {})
        files[dest.name] = {
            "source": source_tag,
            "allow_in_training": False,
            "sha256": digest,
            "added_at": datetime.now().isoformat(timespec="seconds"),
        }
        self._save_json(self.verify_manifest_file, manifest)
        return dest

    def load_verification_ground_truth(self) -> dict:
        data = self._load_json(self.verify_ann_file)
        data.setdefault("policy", "verification_only_never_train")
        data.setdefault("images", {})
        return data

    def set_verification_boxes(self, filename: str, boxes: List[dict]) -> None:
        data = self.load_verification_ground_truth()
        entry = data["images"].setdefault(filename, {"boxes": []})
        entry["boxes"] = boxes
        self._save_json(self.verify_ann_file, data)

    def clear_all_verification_boxes(self) -> Tuple[int, int]:
        """Sletter alle fasit-annoteringer fra alle verifiseringsbilder."""
        gt = self.load_verification_ground_truth()
        images = gt.get("images", {})
        img_cnt = 0
        box_cnt = 0
        for entry in images.values():
            n = len(entry.get("boxes", []))
            if n > 0:
                img_cnt += 1
                box_cnt += n
            entry["boxes"] = []
        self._save_json(self.verify_ann_file, gt)
        return img_cnt, box_cnt

    def delete_verification_image(self, filename: str) -> None:
        p = self.verify_dir / filename
        if p.exists():
            p.unlink()
        manifest = self._load_json(self.verify_manifest_file)
        manifest.get("files", {}).pop(filename, None)
        self._save_json(self.verify_manifest_file, manifest)
        gt = self.load_verification_ground_truth()
        gt.get("images", {}).pop(filename, None)
        self._save_json(self.verify_ann_file, gt)

    def delete_all_verification_images(self) -> int:
        """Sletter alle verifiseringsbilder i data/verification_ai/ samt manifest og fasit."""
        imgs = self.list_verification_images()
        deleted = 0
        for p in imgs:
            try:
                p.unlink()
                deleted += 1
            except OSError:
                pass
        self._save_json(self.verify_manifest_file, {"policy": "ai_verification_only", "files": {}})
        self._save_json(self.verify_ann_file, {"policy": "verification_only_never_train", "images": {}})
        return deleted
