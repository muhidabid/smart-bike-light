#!/usr/bin/env python3
"""Simple GUI for manual ground-truth labeling of video beam states."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Optional

import cv2
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk

BeamState = str  # "off", "low", "high"


class LabelGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("LiT Ground Truth Labeler")

        self.video_path: Optional[Path] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.src_fps: float = 10.0
        self.frame_idx: int = 0
        self.playing: bool = False
        self.video_length_s: float = 0.0
        self.current_t_s: float = 0.0

        self.start_mode = tk.StringVar(value="low")
        self.current_mode = tk.StringVar(value="low")
        self.playback_speed = tk.DoubleVar(value=1.0)
        self.seek_var = tk.DoubleVar(value=0.0)
        self._seek_dragging = False
        self._imgtk = None
        self._canvas_img_id = None

        self.log_rows: List[dict] = []

        self.root.bind("<Key>", self._on_key)
        self._build_ui()

        try:
            self.root.state("zoomed")
        except Exception:
            try:
                self.root.attributes("-zoomed", True)
            except Exception:
                pass

    def _build_ui(self) -> None:
        top = ttk.Frame(self.root)
        top.pack(fill="x", padx=8, pady=6)

        ttk.Button(top, text="Open Video", command=self._open_video).pack(side="left")
        ttk.Button(top, text="Play", command=self._play).pack(side="left", padx=4)
        ttk.Button(top, text="Pause", command=self._pause).pack(side="left")
        ttk.Button(top, text="Save CSV", command=self._save_csv).pack(
            side="left", padx=8
        )
        ttk.Button(top, text="Clear Logs", command=self._clear_logs).pack(side="left")

        ttk.Label(top, text="Start mode:").pack(side="left", padx=(12, 4))
        ttk.Combobox(
            top,
            textvariable=self.start_mode,
            values=["low", "off", "high"],
            width=6,
            state="readonly",
        ).pack(side="left")

        mode_row = ttk.Frame(self.root)
        mode_row.pack(fill="x", padx=8, pady=(0, 6))
        ttk.Label(mode_row, text="Log state:").pack(side="left")
        self.toggle_btn = ttk.Button(
            mode_row, text="Set HIGH", command=self._toggle_low_high
        )
        self.toggle_btn.pack(side="left", padx=4)
        ttk.Button(mode_row, text="OFF", command=lambda: self._log_mode("off")).pack(
            side="left", padx=4
        )

        ttk.Button(mode_row, text="Slower", command=self._slow_down).pack(
            side="left", padx=(12, 4)
        )
        ttk.Button(mode_row, text="Faster", command=self._speed_up).pack(
            side="left", padx=4
        )
        self.speed_label = ttk.Label(mode_row, text="1.0x", width=6)
        self.speed_label.pack(side="left")

        self.info_var = tk.StringVar(value="No video loaded")
        ttk.Label(mode_row, textvariable=self.info_var).pack(side="left", padx=(12, 0))

        self.video_frame = ttk.Frame(self.root)
        self.video_frame.pack(fill="both", expand=True, padx=8, pady=6)
        self.canvas = tk.Canvas(
            self.video_frame, background="black", highlightthickness=0
        )
        self.canvas.pack(fill="both", expand=True)

        seek_row = ttk.Frame(self.root)
        seek_row.pack(fill="x", padx=8, pady=(0, 6))
        ttk.Label(seek_row, text="Seek:").pack(side="left")
        self.seek_scale = ttk.Scale(
            seek_row,
            from_=0.0,
            to=0.0,
            orient="horizontal",
            variable=self.seek_var,
            command=self._on_seek_move,
        )
        self.seek_scale.pack(side="left", fill="x", expand=True, padx=6)
        self.seek_label = ttk.Label(seek_row, text="0.0 / 0.0s", width=14)
        self.seek_label.pack(side="left")
        self.seek_scale.bind("<ButtonPress-1>", self._on_seek_press)
        self.seek_scale.bind("<ButtonRelease-1>", self._on_seek_release)

        help_text = (
            "Keys: L=LOW, O=OFF, H=HIGH, Space=Play/Pause. "
            "Start mode is logged at t=0 when a video is opened."
        )
        ttk.Label(self.root, text=help_text, wraplength=900, justify="left").pack(
            fill="x", padx=8, pady=(0, 6)
        )

    def _format_mmss(self, t_s: float) -> str:
        t_s = max(0.0, float(t_s))
        m = int(t_s // 60.0)
        s = int(t_s % 60.0)
        return f"{m}:{s:02d}"

    def _open_video(self) -> None:
        if self.log_rows:
            if not messagebox.askyesno(
                "Discard logs?",
                "Opening a new video will clear current logs. Continue?",
            ):
                return
        p = filedialog.askopenfilename(
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("All", "*.*")]
        )
        if not p:
            return
        self._open_video_path(p)

    def _open_video_path(self, p: str) -> None:
        self.video_path = Path(p)
        if self.cap:
            self.cap.release()
        self.cap = cv2.VideoCapture(str(self.video_path))
        if not self.cap.isOpened():
            self.info_var.set(f"Failed to open: {self.video_path}")
            return

        self.src_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0) or 10.0
        frame_count = float(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        self.video_length_s = (
            float(frame_count / self.src_fps) if frame_count > 0 else 0.0
        )

        self.frame_idx = 0
        self.current_t_s = 0.0
        self.playing = False
        self.seek_scale.configure(to=self.video_length_s)
        self.seek_var.set(0.0)
        self.seek_label.config(
            text=f"{self._format_mmss(0.0)} / {self._format_mmss(self.video_length_s)}"
        )

        self._clear_logs(confirm=False)
        self.current_mode.set(self.start_mode.get())
        self._sync_toggle_text()
        self._log_mode(self.start_mode.get(), at_t=0.0, auto=True)

        self._show_current_frame()
        self._update_info()

    def _show_current_frame(self) -> None:
        if self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return
        self.current_t_s = max(0.0, float(self.frame_idx) / float(self.src_fps))
        self.frame_idx += 1
        self._render_frame(frame)

    def _render_frame(self, frame) -> None:
        disp_w = int(self.canvas.winfo_width() or 0)
        disp_h = int(self.canvas.winfo_height() or 0)
        display_frame = frame
        if disp_w > 1 and disp_h > 1:
            fh, fw = frame.shape[:2]
            scale = min(disp_w / float(fw), disp_h / float(fh))
            new_w = max(1, int(fw * scale))
            new_h = max(1, int(fh * scale))
            if new_w != fw or new_h != fh:
                interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
                display_frame = cv2.resize(frame, (new_w, new_h), interpolation=interp)

        rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        self._imgtk = imgtk
        x = (disp_w // 2) if disp_w > 1 else display_frame.shape[1] // 2
        y = (disp_h // 2) if disp_h > 1 else display_frame.shape[0] // 2
        if self._canvas_img_id is None:
            self._canvas_img_id = self.canvas.create_image(x, y, image=imgtk)
        else:
            self.canvas.coords(self._canvas_img_id, x, y)
            self.canvas.itemconfig(self._canvas_img_id, image=imgtk)

        if not self._seek_dragging:
            self.seek_var.set(float(self.current_t_s))
            self.seek_label.config(
                text=f"{self._format_mmss(self.current_t_s)} / {self._format_mmss(self.video_length_s)}"
            )

    def _play(self) -> None:
        if self.cap is None:
            return
        if not self.playing:
            self.playing = True
            self._tick()

    def _pause(self) -> None:
        self.playing = False

    def _tick(self) -> None:
        if not self.playing or self.cap is None:
            return
        speed = max(0.1, float(self.playback_speed.get()))
        step = max(1, int(round(speed)))

        frame = None
        ok = False
        if step > 1:
            # Skip frames quickly to approximate faster playback.
            for _ in range(step - 1):
                if not self.cap.grab():
                    self.playing = False
                    return
                self.frame_idx += 1
            ok, frame = self.cap.read()
        else:
            ok, frame = self.cap.read()

        if not ok or frame is None:
            self.playing = False
            return

        self.current_t_s = max(0.0, float(self.frame_idx) / float(self.src_fps))
        self.frame_idx += 1
        self._render_frame(frame)

        if speed > 1.0:
            delay_ms = int(1000.0 / max(1.0, float(self.src_fps)))
        else:
            delay_ms = int(1000.0 / max(1.0, float(self.src_fps) * speed))
        self.root.after(delay_ms, self._tick)

    def _seek_to_time(self, t_s: float) -> None:
        if self.cap is None:
            return
        t_s = max(0.0, min(float(t_s), float(self.video_length_s or 0.0)))
        target_frame = int(round(t_s * float(self.src_fps or 10.0)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        self.frame_idx = target_frame
        self._show_current_frame()

    def _on_seek_move(self, _v) -> None:
        t_s = float(self.seek_var.get())
        self.seek_label.config(
            text=f"{self._format_mmss(t_s)} / {self._format_mmss(self.video_length_s)}"
        )

    def _on_seek_press(self, _event) -> None:
        self._seek_dragging = True
        self._pause()

    def _on_seek_release(self, _event) -> None:
        self._seek_dragging = False
        self._seek_to_time(float(self.seek_var.get()))

    def _log_mode(
        self, mode: BeamState, at_t: Optional[float] = None, auto: bool = False
    ) -> None:
        if self.video_path is None:
            return
        mode = str(mode).lower()
        if mode not in ("off", "low", "high"):
            return
        t_s = float(self.current_t_s if at_t is None else at_t)
        self.log_rows.append({"t_s": t_s, "value": mode})
        if not auto:
            self.current_mode.set(mode)
            self._sync_toggle_text()
        self._update_info()

    def _clear_logs(self, confirm: bool = True) -> None:
        if confirm and self.log_rows:
            if not messagebox.askyesno(
                "Clear logs?", "This will remove all current log entries. Continue?"
            ):
                return
        self.log_rows = []
        self._update_info()

    def _save_csv(self) -> None:
        if self.video_path is None:
            return
        if not self.log_rows:
            messagebox.showinfo("No logs", "No log entries to save.")
            return
        default_name = f"{self.video_path.stem}_labels.csv"
        p = filedialog.asksaveasfilename(
            title="Save labels CSV", defaultextension=".csv", initialfile=default_name
        )
        if not p:
            return
        out_path = Path(p)

        rows = list(self.log_rows)
        length_str = f"{self.video_length_s:.3f}" if self.video_length_s > 0 else ""

        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["video_time_s", "button_value", "video_file", "video_length_s"])
            for i, r in enumerate(rows):
                t_s = f"{float(r['t_s']):.3f}"
                val = str(r["value"])
                video_file = self.video_path.name
                vlen = length_str if i == len(rows) - 1 else ""
                w.writerow([t_s, val, video_file, vlen])

        self.info_var.set(f"Saved {len(rows)} rows to {out_path}")

    def _toggle_low_high(self) -> None:
        next_mode = "high" if self.current_mode.get() == "low" else "low"
        self._log_mode(next_mode)

    def _sync_toggle_text(self) -> None:
        if hasattr(self, "toggle_btn"):
            next_mode = "high" if self.current_mode.get() == "low" else "low"
            self.toggle_btn.config(text=f"Set {next_mode.upper()}")

    def _speed_up(self) -> None:
        speed = min(8.0, float(self.playback_speed.get()) * 2.0)
        self.playback_speed.set(speed)
        self.speed_label.config(text=f"{speed:.1f}x")
        self._update_info()

    def _slow_down(self) -> None:
        speed = max(0.25, float(self.playback_speed.get()) / 2.0)
        self.playback_speed.set(speed)
        self.speed_label.config(text=f"{speed:.1f}x")
        self._update_info()

    def _update_info(self) -> None:
        if self.video_path is None:
            self.info_var.set("No video loaded")
            return
        last = self.log_rows[-1]["t_s"] if self.log_rows else 0.0
        self.info_var.set(
            f"{self.video_path.name} | mode={self.current_mode.get().upper()} | logs={len(self.log_rows)} | last={last:.3f}s | speed={self.playback_speed.get():.1f}x"
        )

    def _on_key(self, event) -> None:
        key = (event.char or "").lower()
        if key == " ":
            if self.playing:
                self._pause()
            else:
                self._play()
        elif key == "l":
            self._log_mode("low")
        elif key == "o":
            self._log_mode("off")
        elif key == "h":
            self._log_mode("high")


def main() -> None:
    root = tk.Tk()
    LabelGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
