"""
Mask360 - command-line interface (optional)
===========================================

Example:
    python mask_cli.py "C:\\frames" -o "C:\\frames\\masks" \
        --cone 45 --fov 90 --model yolov8m-seg.pt --dilate 8 --preview 8
"""

from __future__ import annotations

import argparse
import os
import sys

from mask_engine import Masker, MaskConfig, StopRequested


def main(argv=None):
    p = argparse.ArgumentParser(description="Generate body/hand/stick ignore masks for 360 perspective frames.")
    p.add_argument("input", help="Folder of perspective frames (Extract360 output)")
    p.add_argument("-o", "--out", default=None, help="Output folder (default <input>/masks)")

    p.add_argument("--no-cone", dest="cone", action="store_false", default=True, help="Disable nadir cone")
    p.add_argument("--cone", dest="cone_deg", type=float, default=45.0, help="Nadir cone half-angle deg (default 45)")
    p.add_argument("--fov", type=float, default=90.0, help="FOV used in Extract360 (default 90, must match!)")

    p.add_argument("--no-ai", dest="ai", action="store_false", default=True, help="Disable AI person segmentation")
    p.add_argument("--model", default="yolov8n-seg.pt", help="YOLO-seg model (n/s/m/l/x)")
    p.add_argument("--conf", type=float, default=0.25, help="AI confidence threshold")
    p.add_argument("--min-area", type=float, default=0.2, help="Ignore person detections smaller than this %% of image")

    p.add_argument("--dilate", type=int, default=8, help="Safety margin around masked regions (px)")
    p.add_argument("--invert", action="store_true", help="Invert polarity (black=keep)")
    p.add_argument("--naming", choices=["folder", "suffix"], default="folder")
    p.add_argument("--write-empty", action="store_true", help="Also write all-white masks")
    p.add_argument("--preview", type=int, default=0, help="Write N overlay previews for tuning")
    args = p.parse_args(argv)

    in_dir = args.input
    if not os.path.isdir(in_dir):
        print(f"Not a folder: {in_dir}", file=sys.stderr)
        return 2
    out_dir = args.out or os.path.join(in_dir, "masks")

    if not args.cone and not args.ai:
        print("Nothing to do: enable the nadir cone, AI, or both.", file=sys.stderr)
        return 2

    cfg = MaskConfig(
        use_nadir_cone=args.cone,
        nadir_cone_deg=args.cone_deg,
        fov_h_deg=args.fov,
        use_ai=args.ai,
        model_name=args.model,
        conf=args.conf,
        min_person_area_pct=args.min_area,
        dilate_px=args.dilate,
        invert=args.invert,
        naming=args.naming,
        write_empty=args.write_empty,
        save_preview=args.preview,
    )
    try:
        proc, written = Masker(cfg).process_folder(in_dir, out_dir, log=print)
        print(f"Done. {written} masks for {proc} images -> {out_dir}")
        return 0
    except StopRequested:
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
