"""
Extract360 - core engine
=========================

Extract frames from stitched 360 (equirectangular) video and reproject them
into flat pinhole / perspective images suitable for photogrammetry and
gaussian splatting (RealityCapture, Metashape, COLMAP, Postshot, etc.).

The heavy lifting:
  * read the video frame-by-frame with OpenCV,
  * sample frames at a chosen time interval,
  * optionally reject motion-blurred frames (variance-of-Laplacian),
  * reproject each kept equirectangular frame into several perspective views
    using precomputed remap tables (fast cv2.remap),
  * write JPEGs with EXIF focal-length metadata so RealityCapture/Metashape
    can group all crops from the same virtual lens into one calibration group.

No external binaries required - OpenCV's bundled FFmpeg decodes the MP4.
"""

from __future__ import annotations

import math
import os
import datetime
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import cv2
import numpy as np

try:
    import piexif
    HAVE_PIEXIF = True
except Exception:  # pragma: no cover - optional dependency
    HAVE_PIEXIF = False


# --------------------------------------------------------------------------- #
# View geometry
# --------------------------------------------------------------------------- #
@dataclass
class ViewSpec:
    """One virtual pinhole camera direction."""
    name: str
    yaw_deg: float      # rotation around the vertical axis (0 = forward)
    pitch_deg: float    # tilt up (+) / down (-)


def build_views(
    horizontal_count: int = 6,
    include_up: bool = True,
    include_down: bool = True,
    include_tilt_ring: bool = False,
) -> List[ViewSpec]:
    """Build a set of perspective directions covering the sphere.

    A ring of `horizontal_count` views around the horizon, optionally a zenith
    (up) and nadir (down) view, and optionally an extra tilted ring (+/-35 deg)
    offset by half a step for denser overlap.
    """
    views: List[ViewSpec] = []
    step = 360.0 / max(1, horizontal_count)
    for i in range(horizontal_count):
        yaw = i * step
        views.append(ViewSpec(name=f"h{i:02d}_{int(round(yaw)):03d}", yaw_deg=yaw, pitch_deg=0.0))

    if include_tilt_ring:
        for i in range(horizontal_count):
            yaw = (i + 0.5) * step
            views.append(ViewSpec(name=f"u{i:02d}_{int(round(yaw)):03d}", yaw_deg=yaw, pitch_deg=35.0))
            views.append(ViewSpec(name=f"d{i:02d}_{int(round(yaw)):03d}", yaw_deg=yaw, pitch_deg=-35.0))

    if include_up:
        views.append(ViewSpec(name="zenith", yaw_deg=0.0, pitch_deg=90.0))
    if include_down:
        views.append(ViewSpec(name="nadir", yaw_deg=0.0, pitch_deg=-90.0))
    return views


def focal_length_35mm(fov_h_deg: float) -> int:
    """35mm-equivalent focal length for a given horizontal field of view."""
    return int(round(36.0 / (2.0 * math.tan(math.radians(fov_h_deg) / 2.0))))


# --------------------------------------------------------------------------- #
# Reprojection remap tables
# --------------------------------------------------------------------------- #
def perspective_lonlat(
    out_w: int,
    out_h: int,
    fov_h_deg: float,
    yaw_deg: float,
    pitch_deg: float,
):
    """For a perspective view, return (lon, lat) in radians for every output
    pixel - the spherical direction each pixel looks at.

    Shared by build_remap (to sample an equirectangular frame) and by the
    masking tool (to know each pixel's latitude, e.g. for the nadir cone), so
    both stay in exact geometric agreement.

    Convention: camera looks along +Z when yaw=pitch=0, X right, Y down. yaw
    rotates around the world up axis, pitch tilts up. lon is 0 at forward,
    lat is +pi/2 at zenith and -pi/2 at nadir.
    """
    focal = 0.5 * out_w / math.tan(math.radians(fov_h_deg) / 2.0)
    cx = (out_w - 1) / 2.0
    cy = (out_h - 1) / 2.0

    xs = np.arange(out_w, dtype=np.float32)
    ys = np.arange(out_h, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)

    X = grid_x - cx
    Y = grid_y - cy
    Z = np.full_like(X, focal)
    vec = np.stack([X, Y, Z], axis=-1)  # (H, W, 3)

    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    rp = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(pitch), -math.sin(pitch)],
        [0.0, math.sin(pitch), math.cos(pitch)],
    ], dtype=np.float32)
    ry = np.array([
        [math.cos(yaw), 0.0, math.sin(yaw)],
        [0.0, 1.0, 0.0],
        [-math.sin(yaw), 0.0, math.cos(yaw)],
    ], dtype=np.float32)
    rot = ry @ rp

    vec = vec @ rot.T
    wx = vec[..., 0]
    wy = vec[..., 1]
    wz = vec[..., 2]
    norm = np.sqrt(wx * wx + wy * wy + wz * wz)

    lon = np.arctan2(wx, wz)                          # -pi .. pi
    lat = np.arcsin(np.clip(-wy / norm, -1.0, 1.0))   # -pi/2 .. pi/2
    return lon, lat


def build_remap(
    eq_w: int,
    eq_h: int,
    out_w: int,
    out_h: int,
    fov_h_deg: float,
    yaw_deg: float,
    pitch_deg: float,
):
    """Precompute the (map1, map2) lookup tables that turn an equirectangular
    frame into one perspective view. These depend only on geometry, so they are
    computed once and reused for every video frame.

    Coordinate convention: camera looks along +Z when yaw=pitch=0, X points
    right, Y points down. yaw rotates around the world up axis, pitch tilts up.
    """
    lon, lat = perspective_lonlat(out_w, out_h, fov_h_deg, yaw_deg, pitch_deg)

    map_x = ((lon / (2.0 * math.pi)) + 0.5) * eq_w
    map_y = (0.5 - (lat / math.pi)) * eq_h

    # Convert to the fast fixed-point representation; halves memory and is
    # noticeably faster inside cv2.remap.
    map1, map2 = cv2.convertMaps(
        map_x.astype(np.float32), map_y.astype(np.float32), cv2.CV_16SC2
    )
    return map1, map2


def variance_of_laplacian(gray: np.ndarray) -> float:
    """Sharpness metric - higher means sharper. Low values indicate blur."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class ExtractConfig:
    interval_seconds: float = 1.0      # sample one source frame every N seconds
    max_frames: int = 0                # 0 = no cap on sampled source frames

    fov_h_deg: float = 90.0
    out_size: int = 1920               # square output resolution (px)
    horizontal_count: int = 6
    include_up: bool = True
    include_down: bool = True
    include_tilt_ring: bool = False

    blur_filter: bool = True
    blur_threshold: float = 40.0       # variance-of-laplacian cutoff

    jpeg_quality: int = 95
    write_exif: bool = True


# --------------------------------------------------------------------------- #
# Extractor
# --------------------------------------------------------------------------- #
LogCb = Callable[[str], None]
ProgressCb = Callable[[float], None]  # 0.0 .. 1.0


class StopRequested(Exception):
    pass


class Extractor:
    def __init__(self, config: ExtractConfig):
        self.config = config

    # -- public ----------------------------------------------------------- #
    def process_videos(
        self,
        video_paths: List[str],
        out_dir: str,
        log: LogCb = print,
        progress: ProgressCb = lambda _f: None,
        should_stop: Callable[[], bool] = lambda: False,
    ) -> int:
        """Process a batch of videos. Returns total images written."""
        os.makedirs(out_dir, exist_ok=True)
        total_written = 0
        n = len(video_paths)
        for i, path in enumerate(video_paths):
            if should_stop():
                raise StopRequested()
            log(f"[{i + 1}/{n}] {os.path.basename(path)}")

            def sub_progress(f: float, _i=i):
                progress((_i + f) / n)

            total_written += self._process_one(path, out_dir, log, sub_progress, should_stop)
        progress(1.0)
        return total_written

    # -- internal --------------------------------------------------------- #
    def _process_one(
        self,
        path: str,
        out_dir: str,
        log: LogCb,
        progress: ProgressCb,
        should_stop: Callable[[], bool],
    ) -> int:
        cfg = self.config
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            log(f"  ERROR: could not open video. If this is HEVC/H.265, "
                f"re-export as H.264 from Insta360 Studio (see README).")
            return 0

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sample_every = max(1, int(round(fps * cfg.interval_seconds)))
        log(f"  {fps:.2f} fps, ~{frame_count} frames, sampling every "
            f"{sample_every} frame(s) (~{cfg.interval_seconds:g}s)")

        views = build_views(
            cfg.horizontal_count, cfg.include_up, cfg.include_down, cfg.include_tilt_ring
        )
        log(f"  {len(views)} perspective views per frame "
            f"(FOV {cfg.fov_h_deg:g}deg, {cfg.out_size}x{cfg.out_size}px)")

        stem = os.path.splitext(os.path.basename(path))[0]
        base_time = _file_base_time(path)
        focal35 = focal_length_35mm(cfg.fov_h_deg)

        maps: Optional[List] = None
        idx = 0
        sampled = 0
        written = 0

        try:
            while True:
                if should_stop():
                    raise StopRequested()
                ret, frame = cap.read()
                if not ret:
                    break

                if idx % sample_every == 0:
                    if cfg.max_frames and sampled >= cfg.max_frames:
                        break
                    sampled += 1

                    if maps is None:
                        eq_h, eq_w = frame.shape[:2]
                        log(f"  source frame {eq_w}x{eq_h}; building remap tables...")
                        maps = [
                            (v, *build_remap(eq_w, eq_h, cfg.out_size, cfg.out_size,
                                             cfg.fov_h_deg, v.yaw_deg, v.pitch_deg))
                            for v in views
                        ]

                    keep = True
                    if cfg.blur_filter:
                        small = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
                        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                        sharp = variance_of_laplacian(gray)
                        if sharp < cfg.blur_threshold:
                            keep = False
                            log(f"  skip blurry frame {idx} (sharpness {sharp:.1f})")

                    if keep:
                        t = base_time + datetime.timedelta(seconds=idx / fps)
                        for view, map1, map2 in maps:
                            persp = cv2.remap(
                                frame, map1, map2,
                                interpolation=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_WRAP,
                            )
                            fname = f"{stem}_f{idx:06d}_{view.name}.jpg"
                            fpath = os.path.join(out_dir, fname)
                            self._write_jpeg(persp, fpath, focal35, t)
                            written += 1

                idx += 1
                if frame_count:
                    progress(min(1.0, idx / frame_count))
        finally:
            cap.release()

        log(f"  kept {written} images from {sampled} sampled frames")
        return written

    def _write_jpeg(self, img: np.ndarray, fpath: str, focal35: int,
                    timestamp: datetime.datetime) -> None:
        cfg = self.config
        cv2.imwrite(fpath, img, [int(cv2.IMWRITE_JPEG_QUALITY), cfg.jpeg_quality])
        if cfg.write_exif and HAVE_PIEXIF:
            try:
                ts = timestamp.strftime("%Y:%m:%d %H:%M:%S")
                exif = {
                    "0th": {
                        piexif.ImageIFD.Make: "Insta360",
                        piexif.ImageIFD.Model: "X5 (reprojected pinhole)",
                        piexif.ImageIFD.Software: "Extract360",
                        piexif.ImageIFD.DateTime: ts,
                    },
                    "Exif": {
                        piexif.ExifIFD.FocalLengthIn35mmFilm: focal35,
                        piexif.ExifIFD.DateTimeOriginal: ts,
                        piexif.ExifIFD.DateTimeDigitized: ts,
                    },
                }
                piexif.insert(piexif.dump(exif), fpath)
            except Exception:
                pass  # metadata is a nice-to-have, never fatal


def _file_base_time(path: str) -> datetime.datetime:
    try:
        return datetime.datetime.fromtimestamp(os.path.getmtime(path))
    except Exception:
        return datetime.datetime.now()
