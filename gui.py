"""
Extract360 - desktop GUI
========================

A small tkinter front-end over engine.py. Pick one or more stitched 360
(equirectangular) MP4s, choose an output folder, tune the settings, and it
reprojects sampled frames into flat perspective JPEGs for photogrammetry /
gaussian splatting.

Run:  python gui.py     (or double-click run.bat)
"""

from __future__ import annotations

import os
import queue
import threading
import traceback

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from engine import (
    Extractor,
    ExtractConfig,
    StopRequested,
    build_views,
    focal_length_35mm,
)


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Extract360 - 360 footage -> photogrammetry frames")
        root.geometry("760x720")
        root.minsize(700, 640)

        self.videos: list[str] = []
        self.worker: threading.Thread | None = None
        self.stop_flag = threading.Event()
        self.log_q: queue.Queue[str] = queue.Queue()

        self._build_ui()
        self.root.after(100, self._drain_log)

    # ------------------------------------------------------------------ UI #
    def _build_ui(self) -> None:
        pad = {"padx": 8, "pady": 4}

        # --- input files ---
        files_frame = ttk.LabelFrame(self.root, text="1. Input videos (stitched equirectangular MP4)")
        files_frame.pack(fill="x", **pad)

        self.files_list = tk.Listbox(files_frame, height=4)
        self.files_list.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        btns = ttk.Frame(files_frame)
        btns.pack(side="right", fill="y", padx=6, pady=6)
        ttk.Button(btns, text="Add...", command=self._add_files).pack(fill="x", pady=2)
        ttk.Button(btns, text="Remove", command=self._remove_file).pack(fill="x", pady=2)
        ttk.Button(btns, text="Clear", command=self._clear_files).pack(fill="x", pady=2)

        # --- output ---
        out_frame = ttk.LabelFrame(self.root, text="2. Output folder")
        out_frame.pack(fill="x", **pad)
        self.out_var = tk.StringVar(value=os.path.join(os.path.expanduser("~"), "Extract360_output"))
        ttk.Entry(out_frame, textvariable=self.out_var).pack(side="left", fill="x", expand=True, padx=6, pady=6)
        ttk.Button(out_frame, text="Browse...", command=self._pick_out).pack(side="right", padx=6, pady=6)

        # --- settings ---
        s = ttk.LabelFrame(self.root, text="3. Settings")
        s.pack(fill="x", **pad)
        s.columnconfigure(1, weight=1)
        s.columnconfigure(3, weight=1)
        row = 0

        # sampling
        self.interval = tk.DoubleVar(value=1.0)
        self._spin(s, row, 0, "Sample every (seconds):", self.interval, 0.1, 60.0, 0.1)
        self.max_frames = tk.IntVar(value=0)
        self._spin(s, row, 2, "Max frames (0 = all):", self.max_frames, 0, 100000, 10)
        row += 1

        # fov + resolution
        self.fov = tk.DoubleVar(value=90.0)
        self._spin(s, row, 0, "Field of view (deg):", self.fov, 40.0, 120.0, 1.0, cmd=self._refresh_estimate)
        self.out_size = tk.IntVar(value=1920)
        self._spin(s, row, 2, "Output size (px, square):", self.out_size, 512, 6000, 64, cmd=self._refresh_estimate)
        row += 1

        # views
        self.hcount = tk.IntVar(value=6)
        self._spin(s, row, 0, "Horizontal views:", self.hcount, 1, 24, 1, cmd=self._refresh_estimate)
        self.quality = tk.IntVar(value=95)
        self._spin(s, row, 2, "JPEG quality:", self.quality, 50, 100, 1)
        row += 1

        # checkboxes
        cbf = ttk.Frame(s)
        cbf.grid(row=row, column=0, columnspan=4, sticky="w", padx=6, pady=4)
        self.up = tk.BooleanVar(value=True)
        self.down = tk.BooleanVar(value=True)
        self.tilt = tk.BooleanVar(value=False)
        ttk.Checkbutton(cbf, text="Up (zenith)", variable=self.up, command=self._refresh_estimate).pack(side="left", padx=6)
        ttk.Checkbutton(cbf, text="Down (nadir) - tripod/ground", variable=self.down, command=self._refresh_estimate).pack(side="left", padx=6)
        ttk.Checkbutton(cbf, text="Extra +/-35deg tilt ring", variable=self.tilt, command=self._refresh_estimate).pack(side="left", padx=6)
        row += 1

        # blur
        bf = ttk.Frame(s)
        bf.grid(row=row, column=0, columnspan=4, sticky="w", padx=6, pady=4)
        self.blur = tk.BooleanVar(value=True)
        ttk.Checkbutton(bf, text="Reject blurry frames", variable=self.blur).pack(side="left", padx=6)
        ttk.Label(bf, text="threshold:").pack(side="left")
        self.blur_thr = tk.DoubleVar(value=40.0)
        ttk.Spinbox(bf, from_=0, to=500, increment=5, width=7, textvariable=self.blur_thr).pack(side="left", padx=4)
        self.exif = tk.BooleanVar(value=True)
        ttk.Checkbutton(bf, text="Write EXIF (focal length for RealityCapture)", variable=self.exif).pack(side="left", padx=12)
        row += 1

        self.estimate = ttk.Label(s, text="", foreground="#555")
        self.estimate.grid(row=row, column=0, columnspan=4, sticky="w", padx=6, pady=2)

        # --- run controls ---
        ctrl = ttk.Frame(self.root)
        ctrl.pack(fill="x", **pad)
        self.run_btn = ttk.Button(ctrl, text="Start", command=self._start)
        self.run_btn.pack(side="left", padx=6)
        self.cancel_btn = ttk.Button(ctrl, text="Cancel", command=self._cancel, state="disabled")
        self.cancel_btn.pack(side="left", padx=6)
        self.progress = ttk.Progressbar(ctrl, mode="determinate", maximum=1.0)
        self.progress.pack(side="left", fill="x", expand=True, padx=6)

        # --- log ---
        log_frame = ttk.LabelFrame(self.root, text="Log")
        log_frame.pack(fill="both", expand=True, **pad)
        self.log_box = tk.Text(log_frame, height=10, wrap="word", state="disabled")
        self.log_box.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        sb = ttk.Scrollbar(log_frame, command=self.log_box.yview)
        sb.pack(side="right", fill="y")
        self.log_box.config(yscrollcommand=sb.set)

        self._refresh_estimate()

    def _spin(self, parent, r, c, label, var, frm, to, inc, cmd=None):
        ttk.Label(parent, text=label).grid(row=r, column=c, sticky="w", padx=6, pady=4)
        sp = ttk.Spinbox(parent, from_=frm, to=to, increment=inc, textvariable=var, width=10,
                         command=cmd or (lambda: None))
        sp.grid(row=r, column=c + 1, sticky="w", padx=6, pady=4)
        if cmd:
            sp.bind("<KeyRelease>", lambda _e: cmd())

    # ------------------------------------------------------------- actions #
    def _add_files(self):
        paths = filedialog.askopenfilenames(
            title="Select 360 video(s)",
            filetypes=[("Video files", "*.mp4 *.mov *.MP4 *.MOV"), ("All files", "*.*")],
        )
        for p in paths:
            if p not in self.videos:
                self.videos.append(p)
                self.files_list.insert("end", p)
        self._refresh_estimate()

    def _remove_file(self):
        for i in reversed(self.files_list.curselection()):
            self.files_list.delete(i)
            del self.videos[i]
        self._refresh_estimate()

    def _clear_files(self):
        self.files_list.delete(0, "end")
        self.videos.clear()
        self._refresh_estimate()

    def _pick_out(self):
        d = filedialog.askdirectory(title="Select output folder")
        if d:
            self.out_var.set(d)

    def _refresh_estimate(self):
        try:
            views = build_views(
                int(self.hcount.get()), self.up.get(), self.down.get(), self.tilt.get()
            )
            f35 = focal_length_35mm(float(self.fov.get()))
            self.estimate.config(
                text=f"-> {len(views)} views/frame  |  ~{f35}mm equiv lens  |  "
                     f"{len(self.videos)} video(s) queued"
            )
        except Exception:
            self.estimate.config(text="")

    def _build_config(self) -> ExtractConfig:
        return ExtractConfig(
            interval_seconds=float(self.interval.get()),
            max_frames=int(self.max_frames.get()),
            fov_h_deg=float(self.fov.get()),
            out_size=int(self.out_size.get()),
            horizontal_count=int(self.hcount.get()),
            include_up=self.up.get(),
            include_down=self.down.get(),
            include_tilt_ring=self.tilt.get(),
            blur_filter=self.blur.get(),
            blur_threshold=float(self.blur_thr.get()),
            jpeg_quality=int(self.quality.get()),
            write_exif=self.exif.get(),
        )

    def _start(self):
        if not self.videos:
            messagebox.showwarning("No input", "Add at least one video first.")
            return
        out_dir = self.out_var.get().strip()
        if not out_dir:
            messagebox.showwarning("No output", "Choose an output folder.")
            return

        try:
            config = self._build_config()
        except Exception as e:
            messagebox.showerror("Bad settings", str(e))
            return

        self.stop_flag.clear()
        self.run_btn.config(state="disabled")
        self.cancel_btn.config(state="normal")
        self.progress["value"] = 0
        self._log("=== Starting ===")

        videos = list(self.videos)
        self.worker = threading.Thread(
            target=self._run_worker, args=(videos, out_dir, config), daemon=True
        )
        self.worker.start()

    def _cancel(self):
        self.stop_flag.set()
        self._log("Cancel requested...")

    def _run_worker(self, videos, out_dir, config):
        extractor = Extractor(config)
        try:
            total = extractor.process_videos(
                videos,
                out_dir,
                log=self.log_q.put,
                progress=lambda f: self.progress.configure(value=f),
                should_stop=self.stop_flag.is_set,
            )
            self.log_q.put(f"=== Done. Wrote {total} images to {out_dir} ===")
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
        ttk.Style().theme_use("vista")  # nice on Windows; falls back if missing
    except Exception:
        pass
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
