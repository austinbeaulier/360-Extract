"""
Mask360 - core engine
======================

Generates "ignore" masks for the perspective frames produced by Extract360, so
that RealityCapture / Metashape / COLMAP do NOT reconstruct the photographer's
hand, body, or the selfie stick / monopod.

Two detectors are combined per image:

  1. Nadir cone (geometric, always reliable for stick rigs)
     The view's geometry is reconstructed from its filename (Extract360 encodes
     yaw/pitch in the name). Every pixel whose viewing direction lies within
     `nadir_cone_deg` of straight-down is masked - that's where a stick/monopod
     and your feet always are.

  2. AI person segmentation (optional, ultralytics YOLO-seg)
     Detects the "person" class anywhere in the image and masks it - catches a
     hand, arm, or body that appears off to the side.

Output: a paired mask PNG per image. By convention here, WHITE = keep, BLACK =
ignore (the body/stick). Use `invert` if your tool expects the opposite.
"""

from __future__ import annotations

import os
import re
import glob
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from engine import perspective_lonlat

# Image extensions we treat as input frames.
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")

# Pitch (deg) implied by Extract360 view-name prefixes.
_TILT_PITCH = {"h": 0.0, "u": 35.0, "d": -35.0}


# --------------------------------------------------------------------------- #
# Filename -> view geometry
# --------------------------------------------------------------------------- #
def parse_view_geometry(filename: str) -> Optional[Tuple[float, float]]:
    """Recover (yaw_deg, pitch_deg) from an Extract360 output filename.

    Names look like:  <stem>_f<idx>_<view>.<ext>
      h00_000 / u03_180 / d05_300  -> ring views (pitch 0 / +35 / -35)
      zenith                       -> straight up
      nadir                        -> straight down

    Returns None if the geometry can't be determined (AI-only masking then).
    """
    base = os.path.splitext(os.path.basename(filename))[0]
    m = re.search(r"_f\d+_(.+)$", base)
    view = m.group(1) if m else base

    if view == "nadir":
        return 0.0, -90.0
    if view == "zenith":
        return 0.0, 90.0

    m = re.match(r"([hud])\d+_(\d+)$", view)
    if m:
        pitch = _TILT_PITCH[m.group(1)]
        yaw = float(int(m.group(2)))
        return yaw, pitch
    return None


# --------------------------------------------------------------------------- #
# Nadir cone mask
# --------------------------------------------------------------------------- #
def nadir_cone_mask(
    h: int, w: int, yaw_deg: float, pitch_deg: float,
    fov_h_deg: float, cone_deg: float,
) -> np.ndarray:
    """Boolean array (True = inside the nadir cone) for a perspective view.

    A pixel is in the cone if its direction is within `cone_deg` of straight
    down. angle_from_nadir = 90 + latitude(deg); mask where that <= cone_deg.
    """
    _lon, lat = perspective_lonlat(w, h, fov_h_deg, yaw_deg, pitch_deg)
    angle_from_nadir = 90.0 + np.degrees(lat)
    return angle_from_nadir <= cone_deg


# --------------------------------------------------------------------------- #
# AI person segmentation (lazy, optional)
# --------------------------------------------------------------------------- #
class PersonSegmenter:
    """Thin wrapper around ultralytics YOLO-seg, person class only."""

    def __init__(self, model_name: str = "yolov8n-seg.pt", conf: float = 0.25,
                 imgsz: int = 640):
        self.model_name = model_name
        self.conf = conf
        self.imgsz = imgsz
        self._model = None

    def load(self):
        if self._model is None:
            from ultralytics import YOLO  # imported lazily; heavy
            # Prefer a copy stored next to this file if present.
            local = os.path.join(os.path.dirname(__file__), self.model_name)
            self._model = YOLO(local if os.path.exists(local) else self.model_name)
        return self._model

    def mask(self, img_bgr: np.ndarray) -> np.ndarray:
        """Return a boolean array (True = person pixel) at the image size."""
        h, w = img_bgr.shape[:2]
        model = self.load()
        results = model.predict(
            img_bgr, imgsz=self.imgsz, conf=self.conf,
            classes=[0], verbose=False,  # class 0 == person (COCO)
        )
        out = np.zeros((h, w), dtype=bool)
        for r in results:
            if r.masks is None:
                continue
            data = r.masks.data.cpu().numpy()  # (N, mh, mw) in 0..1
            for m in data:
                mm = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
                out |= mm > 0.5
        return out


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class MaskConfig:
    # nadir cone
    use_nadir_cone: bool = True
    nadir_cone_deg: float = 45.0
    fov_h_deg: float = 90.0          # MUST match the FOV used in Extract360

    # AI person segmentation
    use_ai: bool = True
    model_name: str = "yolov8n-seg.pt"
    conf: float = 0.25
    imgsz: int = 640
    min_person_area_pct: float = 0.2  # ignore tiny spurious detections

    # mask post-processing
    dilate_px: int = 8                # safety margin around masked regions
    invert: bool = False              # default white=keep/black=ignore

    # output
    naming: str = "folder"            # "folder" -> masks/<base>.png
                                      # "suffix" -> <base>_mask.png beside image
    mask_subdir: str = "masks"
    write_empty: bool = False         # write all-white masks when nothing masked
    save_preview: int = 0             # write N overlay previews for tuning


LogCb = Callable[[str], None]
ProgressCb = Callable[[float], None]


class StopRequested(Exception):
    pass


# --------------------------------------------------------------------------- #
# Masker
# --------------------------------------------------------------------------- #
class Masker:
    def __init__(self, config: MaskConfig):
        self.config = config
        self._seg: Optional[PersonSegmenter] = None
        if config.use_ai:
            self._seg = PersonSegmenter(config.model_name, config.conf, config.imgsz)

    @staticmethod
    def list_images(folder: str) -> List[str]:
        seen: dict[str, str] = {}
        for ext in IMAGE_EXTS:
            for pat in (f"*{ext}", f"*{ext.upper()}"):
                for f in glob.glob(os.path.join(folder, pat)):
                    seen.setdefault(os.path.normcase(f), f)  # dedup case-insensitively
        return sorted(seen.values())

    def process_folder(
        self,
        in_dir: str,
        out_dir: str,
        log: LogCb = print,
        progress: ProgressCb = lambda _f: None,
        should_stop: Callable[[], bool] = lambda: False,
    ) -> Tuple[int, int]:
        """Mask every image in in_dir. Returns (images_processed, masks_written)."""
        cfg = self.config
        images = self.list_images(in_dir)
        if not images:
            log("No images found in input folder.")
            return 0, 0

        os.makedirs(out_dir, exist_ok=True)
        preview_dir = os.path.join(out_dir, "_preview")
        if cfg.save_preview:
            os.makedirs(preview_dir, exist_ok=True)

        if self._seg is not None:
            log(f"Loading AI model '{cfg.model_name}' (first run downloads it)...")
            self._seg.load()
            log("AI model ready.")

        if cfg.use_nadir_cone:
            log(f"Nadir cone: {cfg.nadir_cone_deg:g}deg  (FOV assumed {cfg.fov_h_deg:g}deg)")

        n = len(images)
        log(f"Processing {n} image(s)...")
        written = 0
        previews = 0
        geom_warned = False

        for i, path in enumerate(images):
            if should_stop():
                raise StopRequested()
            img = cv2.imread(path)
            if img is None:
                log(f"  skip unreadable: {os.path.basename(path)}")
                progress((i + 1) / n)
                continue
            h, w = img.shape[:2]
            ignore = np.zeros((h, w), dtype=bool)

            # 1) nadir cone (needs view geometry from filename)
            if cfg.use_nadir_cone:
                geom = parse_view_geometry(path)
                if geom is not None:
                    yaw, pitch = geom
                    ignore |= nadir_cone_mask(h, w, yaw, pitch, cfg.fov_h_deg,
                                              cfg.nadir_cone_deg)
                elif not geom_warned:
                    log("  note: some filenames aren't Extract360 views; "
                        "nadir cone skipped for those (AI still applied).")
                    geom_warned = True

            # 2) AI person segmentation
            if self._seg is not None:
                person = self._seg.mask(img)
                if person.sum() >= (cfg.min_person_area_pct / 100.0) * h * w:
                    ignore |= person

            # 3) margin
            if cfg.dilate_px > 0 and ignore.any():
                k = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (cfg.dilate_px * 2 + 1, cfg.dilate_px * 2 + 1))
                ignore = cv2.dilate(ignore.astype(np.uint8), k).astype(bool)

            has_content = bool(ignore.any())
            if has_content or cfg.write_empty:
                # white = keep, black = ignore
                mask = np.where(ignore, 0, 255).astype(np.uint8)
                if cfg.invert:
                    mask = 255 - mask
                out_path = self._mask_path(path, out_dir)
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                cv2.imwrite(out_path, mask)
                written += 1

            if cfg.save_preview and previews < cfg.save_preview and has_content:
                overlay = img.copy()
                overlay[ignore] = (0, 0, 255)
                blended = cv2.addWeighted(img, 0.6, overlay, 0.4, 0)
                cv2.imwrite(os.path.join(preview_dir, os.path.basename(path)), blended)
                previews += 1

            progress((i + 1) / n)

        log(f"Done. Wrote {written} mask(s) for {n} image(s) into {out_dir}")
        if cfg.save_preview:
            log(f"Wrote {previews} preview overlay(s) into {preview_dir}")
        return n, written

    def _mask_path(self, img_path: str, out_dir: str) -> str:
        base = os.path.splitext(os.path.basename(img_path))[0]
        if self.config.naming == "suffix":
            return os.path.join(out_dir, f"{base}_mask.png")
        return os.path.join(out_dir, f"{base}.png")
