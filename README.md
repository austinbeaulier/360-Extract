# Extract360

Turn **Insta360 X5** 360° footage into clean perspective image sets for
**photogrammetry** (RealityCapture / Metashape) and **gaussian splatting**.

It samples frames from a stitched equirectangular video, reprojects each one
into several flat pinhole ("perspective") images, optionally throws out blurry
frames, and writes JPEGs with EXIF focal-length metadata so RealityCapture and
Metashape group all crops from the same virtual lens into one calibration group.

## Why reproject?

RealityCapture and Metashape model real lenses. Feeding them raw equirectangular
360 images gives terrible results because the projection isn't a pinhole camera.
This tool slices each 360 frame into normal flat photos (like several cameras
pointing in different directions from the same spot), which is exactly what
photogrammetry expects.

## Install

You already have Python 3.12. From a terminal in this folder:

```
python -m pip install -r requirements.txt
```

(`opencv-python` and `numpy` were already present; this mainly adds `piexif`.)

## Run the app

Double-click **`run.bat`**, or:

```
python gui.py
```

1. **Add** one or more stitched 360 `.mp4` files.
2. Pick an **output folder**.
3. Adjust settings (sensible defaults are pre-filled).
4. **Start**. Watch the log/progress; **Cancel** any time.

## Getting the right input file

This tool expects a **stitched equirectangular MP4** (a flat 2:1 video that
looks like a world map). To get one from the camera:

- **Insta360 Studio** → import your clip → **Export** and choose a standard
  (non-reframed) export. That writes the equirectangular MP4.
- If OpenCV fails to open the file, it's almost certainly **HEVC/H.265**.
  Re-export from Studio as **H.264**, or convert once with FFmpeg:
  ```
  ffmpeg -i input.mp4 -c:v libx264 -crf 16 -an output_h264.mp4
  ```

Raw `.insv` / `.insp` dual-fisheye files straight off the camera are **not**
supported directly — stitch them in Insta360 Studio first.

## Settings explained

| Setting | What it does | Tips |
|---|---|---|
| **Sample every (seconds)** | How often a source frame is taken | Slow walk: 0.5–1s. Faster motion: 0.25–0.5s. You want ~70–80% overlap between consecutive positions. |
| **Max frames** | Cap on sampled frames (0 = all) | Useful for a quick test pass. |
| **Field of view** | FOV of each perspective view | 90° is a good all-rounder. Lower FOV = less distortion at edges but you need more views. |
| **Output size** | Square pixel size of each view | 1920 is solid. Go higher for detail (slower, bigger). |
| **Horizontal views** | Cameras around the horizon | 6 gives good overlap at 90° FOV. 8 for denser coverage. |
| **Up / Down** | Add a straight-up (zenith) and straight-down (nadir) view | Turn **Down off** if the tripod/your feet dominate the ground — see masking below. |
| **Extra ±35° tilt ring** | Adds tilted views for fuller spherical coverage | Helps tall scenes / ceilings, doubles view count. |
| **Reject blurry frames** | Drops frames below a sharpness threshold | Raise threshold to be stricter. Great for handheld walking footage. |
| **JPEG quality** | 95 is a good default | |
| **Write EXIF** | Stores 35mm-equiv focal length + timestamp | Helps RealityCapture/Metashape auto-group cameras. |

The label under the settings shows **views/frame** and the **equivalent lens**
so you can estimate output volume: total images ≈ sampled frames × views/frame.

## Using the output in RealityCapture / Metashape

- Just **import the whole output folder** as images. Each perspective crop is an
  independent camera.
- All crops with the same FOV/size share intrinsics; the EXIF focal length lets
  the software put them in **one calibration group** for a more stable solve.
- **Nadir / tripod masking:** the photographer and tripod usually appear in the
  downward view. Either disable **Down**, or in RealityCapture add masks for the
  `*_nadir.jpg` images so those pixels are ignored during alignment.
- For **gaussian splatting** (Postshot / Nerfstudio), run the alignment in
  RealityCapture/COLMAP first, then export the camera poses + images to the
  splatting tool.

## Output naming

```
<videoname>_f<frameindex>_<viewname>.jpg
e.g.  walk_f000150_h02_120.jpg   (frame 150, horizontal view at 120°)
      walk_f000150_nadir.jpg     (straight down)
```

## Command line (optional)

For batch jobs/scripting:

```
python cli.py "C:\clips\*.mp4" -o out --interval 0.5 --fov 90 --size 1920 \
    --horizontal 8 --no-down --tilt-ring
```

`python cli.py -h` lists all options.

---

# Mask360 — remove your hand / body / selfie stick

A companion tool that **post-processes the perspective frames Extract360
produced** and writes an "ignore" **mask** per image, so RealityCapture /
Metashape / COLMAP never reconstruct the photographer, their hand, or the
selfie stick / monopod.

It does **not** paint invented pixels (which would corrupt photogrammetry
geometry). Instead it tells the reconstruction software which pixels to skip.

## Two detectors, combined per image

1. **Nadir cone (geometric, always reliable).** The view direction is read back
   from the filename (Extract360 encodes yaw/pitch in the name). Every pixel
   pointing within the chosen angle of *straight down* is masked — that's where
   a stick/monopod and your feet always are. This only affects downward-looking
   views (`nadir`, the `d##` ring); horizontal views are untouched, exactly as
   they should be.
2. **AI person segmentation (optional).** Runs YOLO-seg (`ultralytics`) on each
   image and masks the *person* class — catching a hand, arm, or body that
   appears off to the side.

## Run

Double-click **`run_mask.bat`**, or:

```
python mask_gui.py
```

1. **Input folder** = your Extract360 output folder of JPGs.
2. **Output folder** = where masks go (defaults to `<input>/masks`).
3. Set the **nadir cone angle** (45° is a good start) and make sure
   **FOV matches** the value you used in Extract360 (default 90°).
4. Optionally enable **AI person removal** and pick a model.
5. Turn on a few **preview overlays** to eyeball the result, then **Generate**.

## Important settings

| Setting | Notes |
|---|---|
| **Nadir cone angle** | Half-angle of the straight-down cone to mask. 40–50° covers most sticks + feet. Raise if your monopod is long / wide. |
| **FOV used in Extract360** | Must equal the FOV you extracted with, or the cone lands in the wrong place. |
| **AI model** | `n` (nano) is fast on CPU; `m`/`l`/`x` are more accurate but want a GPU. Your installed torch is the **CPU** build — see GPU note below. |
| **Confidence / Min person area** | Lower confidence catches more (and more false positives). Min-area ignores tiny spurious blobs. |
| **Safety margin (dilate)** | Grows the masked region by N px so edges/hair/stick rims are fully covered. 8 px is a sensible default. |
| **Invert** | Default is **WHITE = keep, BLACK = ignore**. Flip if your tool expects the opposite. |
| **Naming** | `folder` → `masks/<name>.png` (parallel folder; widely compatible). `suffix` → `<name>_mask.png` beside the image. |

## Mask polarity per tool

Output default: **white = keep, black = ignore.** That matches COLMAP and works
for RealityCapture and Metashape. If a tool treats white as the masked-out area,
tick **Invert**. Always sanity-check with the **preview overlays** (red = will be
ignored) the first time.

## Using masks downstream

- **RealityCapture:** put the `masks/` folder alongside the images (or use the
  `suffix` naming) and enable mask use; black areas are excluded from alignment
  and texturing.
- **Metashape:** *Import Masks…* → from file/folder, match by file name.
- **COLMAP / Nerfstudio / Postshot:** point the pipeline at the mask folder;
  masked pixels are dropped from feature matching / splat training.

## GPU note

The detected `torch` is the **CPU** build, so AI masking runs on CPU (fine for
batches, just slower; the `n`/`s` models are recommended). For a big speed-up on
an NVIDIA GPU, install a CUDA torch build *before* the bigger models, e.g.:

```
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## Mask360 command line

```
python mask_cli.py "C:\frames" -o "C:\frames\masks" --cone 45 --fov 90 \
    --model yolov8m-seg.pt --dilate 8 --preview 8
```

`python mask_cli.py -h` lists all options. Use `--no-ai` for nadir-cone-only
(instant, no model), or `--no-cone` for AI-only.

---

## Files

- `engine.py` — reprojection + extraction core (shared geometry).
- `gui.py` / `cli.py` / `run.bat` — Extract360 (frame extraction).
- `mask_engine.py` — masking core (nadir cone + AI person segmentation).
- `mask_gui.py` / `mask_cli.py` / `run_mask.bat` — Mask360 (body/stick masks).

## Recommended end-to-end workflow

1. **Extract360** → reproject your 360 MP4 into perspective JPGs (note the FOV).
2. **Mask360** → point it at that folder, same FOV, to write `masks/`.
3. **RealityCapture / Metashape** → import the images **and** the masks; align,
   then (for gaussian splatting) export poses + images to Postshot / Nerfstudio.
