"""
Extract360 - command-line interface (optional, for batch/scripting)
====================================================================

Example:
    python cli.py "C:\\clips\\walk.mp4" -o out --interval 1.0 --fov 90 \
        --size 1920 --horizontal 6 --up --down --no-blur
"""

from __future__ import annotations

import argparse
import glob
import sys

from engine import Extractor, ExtractConfig, StopRequested, build_views, focal_length_35mm


def main(argv=None):
    p = argparse.ArgumentParser(description="Extract perspective frames from 360 video for photogrammetry / gaussian splatting.")
    p.add_argument("inputs", nargs="+", help="Video file(s) or glob(s), e.g. *.mp4")
    p.add_argument("-o", "--out", required=True, help="Output folder")
    p.add_argument("--interval", type=float, default=1.0, help="Seconds between sampled frames (default 1.0)")
    p.add_argument("--max-frames", type=int, default=0, help="Cap on sampled source frames (0 = all)")
    p.add_argument("--fov", type=float, default=90.0, help="Horizontal FOV per view in degrees (default 90)")
    p.add_argument("--size", type=int, default=1920, help="Square output resolution in px (default 1920)")
    p.add_argument("--horizontal", type=int, default=6, help="Number of horizontal views (default 6)")
    p.add_argument("--up", action="store_true", default=True, help="Include zenith view (default on)")
    p.add_argument("--no-up", dest="up", action="store_false")
    p.add_argument("--down", action="store_true", default=True, help="Include nadir view (default on)")
    p.add_argument("--no-down", dest="down", action="store_false")
    p.add_argument("--tilt-ring", action="store_true", help="Add extra +/-35deg tilted ring")
    p.add_argument("--no-blur", dest="blur", action="store_false", default=True, help="Disable blur rejection")
    p.add_argument("--blur-threshold", type=float, default=40.0)
    p.add_argument("--quality", type=int, default=95, help="JPEG quality (default 95)")
    p.add_argument("--no-exif", dest="exif", action="store_false", default=True)
    args = p.parse_args(argv)

    paths: list[str] = []
    for pat in args.inputs:
        hits = glob.glob(pat)
        paths.extend(hits if hits else [pat])
    if not paths:
        print("No input files matched.", file=sys.stderr)
        return 2

    cfg = ExtractConfig(
        interval_seconds=args.interval,
        max_frames=args.max_frames,
        fov_h_deg=args.fov,
        out_size=args.size,
        horizontal_count=args.horizontal,
        include_up=args.up,
        include_down=args.down,
        include_tilt_ring=args.tilt_ring,
        blur_filter=args.blur,
        blur_threshold=args.blur_threshold,
        jpeg_quality=args.quality,
        write_exif=args.exif,
    )
    views = build_views(cfg.horizontal_count, cfg.include_up, cfg.include_down, cfg.include_tilt_ring)
    print(f"{len(views)} views/frame, ~{focal_length_35mm(cfg.fov_h_deg)}mm equiv lens")

    try:
        total = Extractor(cfg).process_videos(paths, args.out, log=print)
        print(f"Done. Wrote {total} images to {args.out}")
        return 0
    except StopRequested:
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
