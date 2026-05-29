"""
Mask360 - desktop GUI
=====================

Generate body/hand/stick "ignore" masks for a folder of Extract360 perspective
frames, so RealityCapture / Metashape don't reconstruct you.

Run:  python mask_gui.py   (or double-click run_mask.bat)
"""

from __future__ import annotations

import os
import queue
import threading
import traceback

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from mask_engine import Masker, MaskConfig, StopRequested

MODELS = [
    "yolov8n-seg.pt",  # fastest, lowest accuracy (good default on CPU)
    "yolov8s-seg.pt",
    "yolov8m-seg.pt",
    "yolov8l-seg.pt",
    "yolov8x-seg.pt",  # slowest, best accuracy (use with a GPU)
]


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Mask360 - paint out hand/body/stick from 360 frames")
        root.geometry("760x720")
        root.minsize(700, 640)

        self.worker: threading.Thread | None = None
        self.stop_flag = threading.Event()
        self.log_q: queue.Queue[str] = queue.Queue()

        self._build_ui()
        self.root.after(100, self._drain_log)

    # ------------------------------------------------------------------ UI #
    def _build_ui(self) -> None:
        pad = {"padx": 8, "pady": 4}

        # input folder
        in_frame = ttk.LabelFrame(self.root, text="1. Input folder (Extract360 perspective frames)")
        in_frame.pack(fill="x", **pad)
        self.in_var = tk.StringVar()
        ttk.Entry(in_frame, textvariable=self.in_var).pack(side="left", fill="x", expand=True, padx=6, pady=6)
        ttk.Button(in_frame, text="Browse...", command=self._pick_in).pack(side="right", padx=6, pady=6)

        # output folder
        out_frame = ttk.LabelFrame(self.root, text="2. Output folder for masks")
        out_frame.pack(fill="x", **pad)
        self.out_var = tk.StringVar()
        ttk.Entry(out_frame, textvariable=self.out_var).pack(side="left", fill="x", expand=True, padx=6, pady=6)
        ttk.Button(out_frame, text="Browse...", command=self._pick_out).pack(side="right", padx=6, pady=6)

        # nadir cone
        nf = ttk.LabelFrame(self.root, text="3. Nadir cone (selfie stick / monopod / feet, straight down)")
        nf.pack(fill="x", **pad)
        self.use_cone = tk.BooleanVar(value=True)
        ttk.Checkbutton(nf, text="Enable nadir cone", variable=self.use_cone).grid(row=0, column=0, sticky="w", padx=6, pady=4)
        ttk.Label(nf, text="Cone angle (deg):").grid(row=0, column=1, sticky="e", padx=6)
        self.cone_deg = tk.DoubleVar(value=45.0)
        ttk.Spinbox(nf, from_=5, to=90, increment=1, width=7, textvariable=self.cone_deg).grid(row=0, column=2, sticky="w", padx=6)
        ttk.Label(nf, text="FOV used in Extract360 (deg):").grid(row=0, column=3, sticky="e", padx=6)
        self.fov = tk.DoubleVar(value=90.0)
        ttk.Spinbox(nf, from_=40, to=120, increment=1, width=7, textvariable=self.fov).grid(row=0, column=4, sticky="w", padx=6)

        # AI segmentation
        af = ttk.LabelFrame(self.root, text="4. AI person segmentation (hand / arm / body anywhere)")
        af.pack(fill="x", **pad)
        self.use_ai = tk.BooleanVar(value=True)
        ttk.Checkbutton(af, text="Enable AI person removal", variable=self.use_ai).grid(row=0, column=0, sticky="w", padx=6, pady=4)
        ttk.Label(af, text="Model:").grid(row=0, column=1, sticky="e", padx=6)
        self.model = tk.StringVar(value=MODELS[0])
        ttk.Combobox(af, textvariable=self.model, values=MODELS, width=16, state="readonly").grid(row=0, column=2, sticky="w", padx=6)
        ttk.Label(af, text="Confidence:").grid(row=1, column=1, sticky="e", padx=6)
        self.conf = tk.DoubleVar(value=0.25)
        ttk.Spinbox(af, from_=0.05, to=0.9, increment=0.05, width=7, textvariable=self.conf).grid(row=1, column=2, sticky="w", padx=6)
        ttk.Label(af, text="Min person area (% of image):").grid(row=1, column=3, sticky="e", padx=6)
        self.min_area = tk.DoubleVar(value=0.2)
        ttk.Spinbox(af, from_=0.0, to=20.0, increment=0.1, width=7, textvariable=self.min_area).grid(row=1, column=4, sticky="w", padx=6)
        ttk.Label(af, text="(CPU build detected -> use 'n'/'s' models; install CUDA torch for the bigger ones)",
                  foreground="#777").grid(row=2, column=0, columnspan=5, sticky="w", padx=6, pady=2)

        # output options
        of = ttk.LabelFrame(self.root, text="5. Mask options")
        of.pack(fill="x", **pad)
        ttk.Label(of, text="Safety margin / dilate (px):").grid(row=0, column=0, sticky="e", padx=6, pady=4)
        self.dilate = tk.IntVar(value=8)
        ttk.Spinbox(of, from_=0, to=60, increment=1, width=7, textvariable=self.dilate).grid(row=0, column=1, sticky="w", padx=6)
        self.naming = tk.StringVar(value="folder")
        ttk.Label(of, text="Naming:").grid(row=0, column=2, sticky="e", padx=6)
        ttk.Combobox(of, textvariable=self.naming, values=["folder", "suffix"], width=10, state="readonly").grid(row=0, column=3, sticky="w", padx=6)
        self.invert = tk.BooleanVar(value=False)
        ttk.Checkbutton(of, text="Invert (black=keep)", variable=self.invert).grid(row=1, column=0, sticky="w", padx=6)
        self.write_empty = tk.BooleanVar(value=False)
        ttk.Checkbutton(of, text="Write masks for all images (incl. all-white)", variable=self.write_empty).grid(row=1, column=1, columnspan=2, sticky="w", padx=6)
        self.preview = tk.IntVar(value=8)
        ttk.Label(of, text="Preview overlays:").grid(row=1, column=3, sticky="e", padx=6)
        ttk.Spinbox(of, from_=0, to=200, increment=1, width=7, textvariable=self.preview).grid(row=1, column=4, sticky="w", padx=6)

        ttk.Label(of, text="Default: WHITE=keep, BLACK=ignore. 'folder' -> masks\\<name>.png, 'suffix' -> <name>_mask.png",
                  foreground="#777").grid(row=2, column=0, columnspan=5, sticky="w", padx=6, pady=2)

        # controls
        ctrl = ttk.Frame(self.root)
        ctrl.pack(fill="x", **pad)
        self.run_btn = ttk.Button(ctrl, text="Generate masks", command=self._start)
        self.run_btn.pack(side="left", padx=6)
        self.cancel_btn = ttk.Button(ctrl, text="Cancel", command=self._cancel, state="disabled")
        self.cancel_btn.pack(side="left", padx=6)
        self.progress = ttk.Progressbar(ctrl, mode="determinate", maximum=1.0)
        self.progress.pack(side="left", fill="x", expand=True, padx=6)

        # log
        log_frame = ttk.LabelFrame(self.root, text="Log")
        log_frame.pack(fill="both", expand=True, **pad)
        self.log_box = tk.Text(log_frame, height=9, wrap="word", state="disabled")
        self.log_box.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        sb = ttk.Scrollbar(log_frame, command=self.log_box.yview)
        sb.pack(side="right", fill="y")
        self.log_box.config(yscrollcommand=sb.set)

    # ------------------------------------------------------------- actions #
    def _pick_in(self):
        d = filedialog.askdirectory(title="Select folder of perspective frames")
        if d:
            self.in_var.set(d)
            if not self.out_var.get():
                self.out_var.set(os.path.join(d, "masks"))

    def _pick_out(self):
        d = filedialog.askdirectory(title="Select output folder for masks")
        if d:
            self.out_var.set(d)

    def _build_config(self) -> MaskConfig:
        return MaskConfig(
            use_nadir_cone=self.use_cone.get(),
            nadir_cone_deg=float(self.cone_deg.get()),
            fov_h_deg=float(self.fov.get()),
            use_ai=self.use_ai.get(),
            model_name=self.model.get(),
            conf=float(self.conf.get()),
            min_person_area_pct=float(self.min_area.get()),
            dilate_px=int(self.dilate.get()),
            invert=self.invert.get(),
            naming=self.naming.get(),
            write_empty=self.write_empty.get(),
            save_preview=int(self.preview.get()),
        )

    def _start(self):
        in_dir = self.in_var.get().strip()
        out_dir = self.out_var.get().strip()
        if not in_dir or not os.path.isdir(in_dir):
            messagebox.showwarning("No input", "Choose a valid input folder.")
            return
        if not out_dir:
            messagebox.showwarning("No output", "Choose an output folder.")
            return
        if not self.use_cone.get() and not self.use_ai.get():
            messagebox.showwarning("Nothing to do", "Enable the nadir cone, AI, or both.")
            return

        cfg = self._build_config()
        self.stop_flag.clear()
        self.run_btn.config(state="disabled")
        self.cancel_btn.config(state="normal")
        self.progress["value"] = 0
        self._log("=== Starting ===")

        self.worker = threading.Thread(
            target=self._run_worker, args=(in_dir, out_dir, cfg), daemon=True
        )
        self.worker.start()

    def _cancel(self):
        self.stop_flag.set()
        self._log("Cancel requested...")

    def _run_worker(self, in_dir, out_dir, cfg):
        try:
            masker = Masker(cfg)
            proc, written = masker.process_folder(
                in_dir, out_dir,
                log=self.log_q.put,
                progress=lambda f: self.progress.configure(value=f),
                should_stop=self.stop_flag.is_set,
            )
            self.log_q.put(f"=== Done. {written} masks for {proc} images ===")
        except StopRequested:
            self.log_q.put("=== Cancelled ===")
        except Exception:
            self.log_q.put("ERROR:\n" + traceback.format_exc())
        finally:
            self.root.after(0, self._worker_finished)

    def _worker_finished(self):
        self.run_btn.config(state="normal")
        self.cancel_btn.config(state="disabled")

    # ---------------------------------------------------------------- log #
    def _log(self, msg: str):
        self.log_box.config(state="normal")
        self.log_box.insert("end", msg + "\n")
        self.log_box.see("end")
        self.log_box.config(state="disabled")

    def _drain_log(self):
        try:
            while True:
                self._log(self.log_q.get_nowait())
        except queue.Empty:
            pass
        self.root.after(100, self._drain_log)


def main():
    root = tk.Tk()
    try:
        ttk.Style().theme_use("vista")
    except Exception:
        pass
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
