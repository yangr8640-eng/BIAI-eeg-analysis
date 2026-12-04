"""Desktop window to view and record the serial waveform.

The waveform axis is the shared estimated microvolt scale. It is labeled as
an assumption, not a calibration. Samples in the session stay raw counts.
Strings are Simplified Chinese. The port is opened at 115200 8N1 and only
read. Nothing is written to the device.
"""

from __future__ import annotations

import sys
import threading
import tkinter as tk
import tkinter.font as tkfont
from concurrent.futures import Future, ThreadPoolExecutor
from tkinter import filedialog, messagebox, ttk

from .demo_stream import demo_bytes
from .live import CONNECTED, DEMO, DISCONNECTED, ERROR, LiveSession, LiveSnapshot
from .parser import FS
from .quality_style import LEGEND
from .recording import Recording
from .scale import estimated_uv_per_count
from .serial_link import SerialLink, explain_open_error, list_serial_ports
from .wave import COUNT_RAIL, build_wave, rail_tick_label

BG = "#f4f6fa"
CARD = "#ffffff"
INK = "#172a3b"
MUTED = "#6e7e8f"
LINE = "#e6ebf1"
TEAL = "#087e8b"
TEAL_DARK = "#066d78"
TEAL_SOFT = "#e9f6f5"
WAVE = "#087e8b"
RAIL = "#c62828"
DANGER = "#c62828"
DANGER_SOFT = "#fff1f0"

_FONT_CANDIDATES = (
    "Microsoft YaHei UI",
    "Microsoft YaHei",
    "PingFang SC",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
    "SimHei",
    "Droid Sans Fallback",
)


def pick_font(root: tk.Misc) -> str:
    families = {name.casefold(): name for name in tkfont.families(root)}
    for candidate in _FONT_CANDIDATES:
        found = families.get(candidate.casefold())
        if found:
            return found
    if "dejavu sans" in families:
        return families["dejavu sans"]
    return "TkDefaultFont"


class ClickButton(tk.Label):
    """Colored button that keeps its fill on Windows, macOS, and Linux."""

    def __init__(
        self,
        parent: tk.Misc,
        text: str,
        command,
        *,
        bg: str,
        fg: str,
        active_bg: str,
        font,
        border: str | None = None,
    ) -> None:
        edge = border or bg
        super().__init__(
            parent,
            text=text,
            bg=bg,
            fg=fg,
            font=font,
            padx=8,
            pady=8,
            cursor="hand2",
            takefocus=1,
            anchor="center",
            highlightthickness=1,
            highlightbackground=edge,
            highlightcolor=TEAL,
        )
        self._command = command
        self._bg = bg
        self._fg = fg
        self._active = active_bg
        self._border = edge
        self._enabled = True
        self.bind("<Button-1>", self._activate)
        self.bind("<Return>", self._activate)
        self.bind("<space>", self._activate)
        self.bind("<Enter>", self._enter)
        self.bind("<Leave>", self._leave)

    def _activate(self, _event=None):
        if self._enabled and self._command is not None:
            self._command()

    def _enter(self, _event=None):
        if self._enabled:
            self.configure(bg=self._active, highlightbackground=self._active)

    def _leave(self, _event=None):
        if self._enabled:
            self.configure(bg=self._bg, highlightbackground=self._border)

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        if enabled:
            self.configure(bg=self._bg, fg=self._fg, cursor="hand2", highlightbackground=self._border)
        else:
            self.configure(bg="#edf1f5", fg="#9aaab8", cursor="arrow", highlightbackground="#edf1f5")


class LiveWindow:
    def __init__(self, root: tk.Tk, session: LiveSession | None = None, demo: bool = False) -> None:
        self.root = root
        self.session = session or LiveSession()
        self.link = SerialLink(self.session.feed, self._on_serial_error)
        self._demo = demo
        self._alive = False
        self._after: str | None = None
        self._demo_stop: threading.Event | None = None
        self._demo_thread: threading.Thread | None = None
        self._export_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="eeg-export")
        self._saving: tuple[Recording, Future[bool]] | None = None
        self._closing = False
        self._ports = []
        self.family = pick_font(root)
        self.font = (self.family, 11)
        self.small_font = (self.family, 9)
        self.title_font = (self.family, 22)
        self.section_font = (self.family, 13, "bold")
        self.quality_font = (self.family, 40, "bold")
        self.caption_font = (self.family, 16, "bold")
        self.metric_font = (self.family, 20, "bold")
        self.brand_font = (self.family, 18, "bold")
        self._build()
        if demo:
            self._start_demo()
        self.refresh()

    def start_polling(self) -> None:
        self._alive = True
        self._schedule()

    def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._alive = False
        if self._after is not None:
            try:
                self.root.after_cancel(self._after)
            except tk.TclError:
                pass
            self._after = None
        self._stop_demo()
        self.link.stop()
        self._finish_recording()
        if self._saving is None:
            self._destroy()
        else:
            self._apply_buttons(self.session.snapshot())

    def _destroy(self) -> None:
        self._export_pool.shutdown(wait=False)
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def refresh(self) -> None:
        snap = self.session.snapshot()
        self._apply_status(snap)
        self._apply_quality(snap)
        self._apply_metrics(snap)
        self._apply_wave(snap)
        self._apply_buttons(snap)
        if snap.recording_samples is not None and (
            snap.recording_error or snap.state not in (CONNECTED, DEMO)
        ):
            self._finish_recording()
        else:
            self._apply_recording(snap)

    def _schedule(self) -> None:
        if not self._alive:
            return
        try:
            self.refresh()
        except tk.TclError:
            return
        if self._alive:
            self._after = self.root.after(50, self._schedule)

    def _build(self) -> None:
        root = self.root
        root.title("BIAI 串口脑电")
        root.configure(bg=BG)
        root.geometry("1100x720")
        root.minsize(960, 640)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.option_add("*Font", self.font)

        top = tk.Frame(root, bg=CARD, height=64)
        top.grid(row=0, column=0, sticky="ew")
        top.grid_propagate(False)
        tk.Label(top, text="BIAI", bg=CARD, fg=INK, font=self.brand_font).pack(side="left", padx=(22, 0))
        tk.Label(top, text="/", bg=CARD, fg="#c0cbd5", font=self.brand_font).pack(side="left", padx=8)
        tk.Label(top, text="实时波形", bg=CARD, fg=MUTED, font=self.font).pack(side="left")
        self.badge = tk.Frame(top, bg=CARD, highlightbackground=LINE, highlightthickness=1)
        self.badge.pack(side="right", padx=22, pady=16)
        self.dot = tk.Canvas(self.badge, width=14, height=14, bg=CARD, highlightthickness=0)
        self.dot.pack(side="left", padx=(10, 0))
        self.badge_text = tk.Label(self.badge, text="未连接", bg=CARD, fg=MUTED, font=self.small_font)
        self.badge_text.pack(side="left", padx=(4, 10), pady=4)
        tk.Frame(root, bg=LINE, height=1).grid(row=1, column=0, sticky="ew")

        body = tk.Frame(root, bg=BG)
        body.grid(row=2, column=0, sticky="nsew")
        root.grid_columnconfigure(0, weight=1)
        root.grid_rowconfigure(2, weight=1)
        body.grid_columnconfigure(0, minsize=280, weight=0)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(1, weight=1)

        heading = tk.Frame(body, bg=BG)
        heading.grid(row=0, column=0, columnspan=2, sticky="ew", padx=22, pady=(18, 0))
        controls = tk.Frame(heading, bg=BG)
        controls.pack(side="right")
        self.record_btn = ClickButton(
            controls, "开始录制", self._toggle_recording,
            bg=TEAL, fg="white", active_bg=TEAL_DARK, font=self.font,
        )
        self.record_btn.configure(width=14)
        self.record_btn.pack(side="right")
        self.record_status = tk.Label(
            controls, text="CSV + PNG", bg=BG, fg=MUTED, font=self.small_font,
            justify="right", wraplength=290,
        )
        self.record_status.pack(side="right", padx=(0, 10))
        introduction = tk.Frame(heading, bg=BG)
        introduction.pack(side="left")
        tk.Label(introduction, text="串口脑电", bg=BG, fg=INK, font=self.title_font).pack(anchor="w")
        tk.Label(
            introduction,
            text="连接眼镜后查看信号质量和估算微伏波形。",
            bg=BG,
            fg=MUTED,
            font=self.font,
        ).pack(anchor="w", pady=(4, 0))

        left = tk.Frame(body, bg=CARD, highlightbackground=LINE, highlightthickness=1)
        left.grid(row=1, column=0, sticky="nsew", padx=(22, 10), pady=16)
        left.grid_columnconfigure(0, weight=1)

        head = tk.Frame(left, bg=CARD)
        head.grid(row=0, column=0, sticky="ew", padx=16, pady=(16, 8))
        tk.Label(head, text="串口连接", bg=CARD, fg=INK, font=self.section_font).pack(side="left")
        tk.Label(head, text="01", bg="#f4f6f9", fg="#a7b5c1", font=self.small_font, padx=6, pady=2).pack(side="right")

        tk.Label(left, text="端口", bg=CARD, fg=MUTED, font=self.small_font).grid(
            row=1, column=0, sticky="w", padx=16,
        )
        self.port_var = tk.StringVar()
        self.combo = ttk.Combobox(left, textvariable=self.port_var, font=self.font, state="normal")
        self.combo.grid(row=2, column=0, sticky="ew", padx=16, pady=(4, 0))
        self.combo.bind("<<ComboboxSelected>>", lambda _event: self._show_port_description())
        self.combo.configure(postcommand=self._reload_ports)
        self.desc = tk.Label(left, text="尚未选择端口", bg=CARD, fg=MUTED, font=self.small_font, anchor="w")
        self.desc.grid(row=3, column=0, sticky="ew", padx=16, pady=(6, 0))

        self.refresh_btn = ClickButton(
            left, "刷新端口", self._reload_ports,
            bg=CARD, fg=INK, active_bg="#f1f6f9", font=self.font, border=LINE,
        )
        self.refresh_btn.grid(row=4, column=0, sticky="ew", padx=16, pady=(14, 0))
        tk.Label(left, text="115200 · 8N1", bg=CARD, fg=INK, font=self.font).grid(
            row=5, column=0, sticky="w", padx=16, pady=(14, 0),
        )
        tk.Label(
            left,
            text="连接后只接收，不发送指令。",
            bg=CARD,
            fg=MUTED,
            font=self.small_font,
            wraplength=230,
            justify="left",
        ).grid(row=6, column=0, sticky="w", padx=16, pady=(4, 0))

        self.connect_btn = ClickButton(
            left, "连接", self._connect,
            bg=TEAL, fg="white", active_bg=TEAL_DARK, font=(self.family, 12, "bold"),
        )
        self.connect_btn.grid(row=7, column=0, sticky="ew", padx=16, pady=(18, 0))
        self.disconnect_btn = ClickButton(
            left, "断开", self._disconnect,
            bg=CARD, fg=MUTED, active_bg="#f1f4f7", font=self.font, border=LINE,
        )
        self.disconnect_btn.grid(row=8, column=0, sticky="ew", padx=16, pady=(8, 0))
        self.hint = tk.Label(
            left, text="", bg=CARD, fg=MUTED, font=self.small_font,
            wraplength=230, justify="left",
        )
        self.hint.grid(row=9, column=0, sticky="ew", padx=16, pady=(12, 16))

        right = tk.Frame(body, bg=BG)
        right.grid(row=1, column=1, sticky="nsew", padx=(10, 22), pady=16)
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(2, weight=1)

        self.quality_card = tk.Frame(right, bg="#f4f7f8", highlightbackground=LINE, highlightthickness=1)
        self.quality_card.grid(row=0, column=0, sticky="ew")
        self.quality_card.grid_columnconfigure(1, weight=1)
        self.quality_value = tk.Label(
            self.quality_card, text="—", bg="#f4f7f8", fg=MUTED, font=self.quality_font,
        )
        self.quality_value.grid(row=0, column=0, rowspan=2, sticky="w", padx=(18, 10), pady=12)
        self.quality_caption = tk.Label(
            self.quality_card, text="等待质量", bg="#f4f7f8", fg=MUTED, font=self.caption_font,
        )
        self.quality_caption.grid(row=0, column=1, sticky="sw", pady=(16, 0))
        self.quality_legend = tk.Label(
            self.quality_card, text=LEGEND, bg="#f4f7f8", fg=MUTED, font=self.small_font,
            wraplength=560, justify="left",
        )
        self.quality_legend.grid(row=1, column=1, sticky="nw", pady=(2, 14), padx=(0, 16))

        metrics = tk.Frame(right, bg=BG)
        metrics.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        for column in range(3):
            metrics.grid_columnconfigure(column, weight=1)
        self.metric_quality = self._metric(metrics, "质量包", 0)
        self.metric_raw = self._metric(metrics, "波形包", 1)
        self.metric_crc = self._metric(metrics, "CRC 未通过", 2)

        wave_card = tk.Frame(right, bg=CARD, highlightbackground=LINE, highlightthickness=1)
        wave_card.grid(row=2, column=0, sticky="nsew", pady=(12, 0))
        wave_card.grid_columnconfigure(0, weight=1)
        wave_card.grid_rowconfigure(1, weight=1)
        header = tk.Frame(wave_card, bg=CARD)
        header.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 0))
        self.wave_title = tk.Label(
            header, text="估算微伏（假设，未标定）", bg=CARD, fg=INK, font=self.section_font,
        )
        self.wave_title.pack(side="left")
        self.wave_scale = tk.Label(
            header,
            text=f"大约 {estimated_uv_per_count():.2f} 微伏/点，估算",
            bg=CARD,
            fg=MUTED,
            font=self.small_font,
        )
        self.wave_scale.pack(side="left", padx=(12, 0))
        self.wave_note = tk.Label(header, text="", bg=CARD, fg=MUTED, font=self.small_font)
        self.wave_note.pack(side="left", padx=(12, 0))
        tk.Label(header, text="最近 4 秒", bg=CARD, fg=MUTED, font=self.small_font).pack(side="right")
        self.canvas = tk.Canvas(
            wave_card, bg=CARD, height=360, width=760, highlightthickness=0,
        )
        self.canvas.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))
        self._reload_ports()

    def _metric(self, parent: tk.Frame, title: str, column: int) -> tk.Label:
        frame = tk.Frame(parent, bg=CARD, highlightbackground=LINE, highlightthickness=1)
        pad = (0 if column == 0 else 8, 0)
        frame.grid(row=0, column=column, sticky="ew", padx=pad)
        tk.Label(frame, text=title, bg=CARD, fg=MUTED, font=self.small_font).pack(
            anchor="w", padx=12, pady=(8, 0),
        )
        value = tk.Label(frame, text="0", bg=CARD, fg=INK, font=self.metric_font)
        value.pack(anchor="w", padx=12, pady=(0, 8))
        return value

    def _reload_ports(self) -> None:
        try:
            self._ports = list_serial_ports()
        except Exception as exc:
            self._ports = []
            print(exc, file=sys.stderr)
        devices = [port.device for port in self._ports]
        self.combo["values"] = devices
        if self._demo:
            self.port_var.set("")
            self.desc.configure(text="演示不使用串口")
            return
        current = self.port_var.get().strip()
        if not current and devices:
            self.port_var.set(devices[0])
        self._show_port_description()

    def _show_port_description(self) -> None:
        current = self.port_var.get().strip()
        description = ""
        for port in self._ports:
            if port.device == current:
                description = port.description
                break
        if description and description.casefold() not in {current.casefold(), "n/a"}:
            self.desc.configure(text=description)
        elif current:
            self.desc.configure(text="")
        else:
            self.desc.configure(text="尚未选择端口")

    def _connect(self) -> None:
        if self._closing or self._demo or self.link.running:
            return
        port = self.port_var.get().strip()
        if not port:
            self.session.fail("请先选择串口。")
            self.refresh()
            return
        try:
            self.link.open(port)
        except Exception as exc:
            message = explain_open_error(port, exc)
            print(message, file=sys.stderr)
            self.session.fail(message)
            self.refresh()
            return
        self.session.begin(port)
        try:
            self.link.start_reading()
        except Exception as exc:
            self.link.stop()
            message = explain_open_error(port, exc)
            print(message, file=sys.stderr)
            self.session.fail(message)
            self.refresh()
            return
        self.session.mark_connected()
        self.refresh()

    def _disconnect(self) -> None:
        if self._closing or self._demo:
            return
        self.link.stop()
        if self.session.snapshot().state == CONNECTED:
            self.session.mark_disconnected()
        self.refresh()

    def _on_serial_error(self, message: str) -> None:
        self.session.fail(message)

    def _toggle_recording(self) -> None:
        if self._closing or self._saving is not None:
            return
        snap = self.session.snapshot()
        if snap.recording_samples is not None:
            self._finish_recording()
            return
        if snap.state not in (CONNECTED, DEMO):
            return
        folder = filedialog.askdirectory(parent=self.root, title="选择录制保存位置", mustexist=True)
        if not folder or self._closing:
            return
        try:
            self.session.start_recording(folder)
        except (OSError, RuntimeError) as exc:
            messagebox.showerror("无法开始录制", str(exc), parent=self.root)
        self.refresh()

    def _finish_recording(self) -> None:
        recording = self.session.stop_recording()
        if recording is None:
            return
        self._saving = (recording, self._export_pool.submit(recording.finish))
        self.record_status.configure(text="正在保存 CSV 和波形图…", fg=MUTED)
        self._apply_recording(self.session.snapshot())
        self.root.after(50, self._check_export)

    def _check_export(self) -> None:
        if self._saving is None:
            return
        recording, future = self._saving
        if not future.done():
            self.root.after(50, self._check_export)
            return
        try:
            saved = future.result()
        except Exception as exc:
            self.record_status.configure(text="保存未完成", fg=DANGER)
            messagebox.showerror(
                "保存未完成", f"录制目录\n{recording.directory}\n\n{exc}", parent=self.root,
            )
        else:
            text = f"已保存 · {recording.directory.name}" if saved else "未收到波形样本"
            self.record_status.configure(text=text, fg=TEAL if saved else MUTED)
        self._saving = None
        if self._closing:
            self._destroy()
        else:
            self._apply_recording(self.session.snapshot())

    def _apply_recording(self, snap: LiveSnapshot) -> None:
        if self._saving is not None:
            text, enabled = "正在保存…", False
        elif snap.recording_samples is not None:
            text, enabled = "停止并保存", True
            count = snap.recording_samples
            self.record_status.configure(text=f"录制中 · {count / FS:.1f} 秒 · {count:,} 点", fg=TEAL)
        else:
            text, enabled = "开始录制", snap.state in (CONNECTED, DEMO)
        self.record_btn.configure(text=text)
        self.record_btn.set_enabled(enabled and not self._closing)

    def _start_demo(self) -> None:
        self.session.mark_demo()
        self.port_var.set("")
        self.desc.configure(text="演示不使用串口")
        self.session.feed(demo_bytes(0))
        self._demo_stop = threading.Event()
        self._demo_thread = threading.Thread(target=self._demo_loop, name="eeg-demo", daemon=True)
        self._demo_thread.start()

    def _demo_loop(self) -> None:
        step = 1
        stop = self._demo_stop
        while stop is not None and not stop.is_set():
            if stop.wait(0.5):
                break
            self.session.feed(demo_bytes(step))
            step += 1

    def _stop_demo(self) -> None:
        if self._demo_stop is not None:
            self._demo_stop.set()
        thread = self._demo_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.2)
        self._demo_thread = None

    def _apply_status(self, snap: LiveSnapshot) -> None:
        if snap.state == DEMO:
            text, dot, fill, badge_bg = "演示数据", TEAL, MUTED, TEAL_SOFT
            hint = "正在播放合成数据，没有连接眼镜。"
        elif snap.state == CONNECTED:
            port = snap.port or "串口"
            shown = port if len(port) <= 28 else "…" + port[-24:]
            text, dot, fill, badge_bg = f"已连接 · {shown}", TEAL, "#1d6d78", TEAL_SOFT
            hint = "已打开串口，等待数据。" if snap.bytes_in == 0 else "正在接收。"
        elif snap.state == ERROR:
            text, dot, fill, badge_bg = "连接失败", DANGER, DANGER, DANGER_SOFT
            hint = snap.error or "无法打开串口。"
        elif snap.state == DISCONNECTED:
            text, dot, fill, badge_bg = "已断开", "#9aa8b5", MUTED, CARD
            hint = "已断开。"
        else:
            text, dot, fill, badge_bg = "未连接", "#9aa8b5", MUTED, CARD
            if self.port_var.get().strip():
                hint = "选中串口后点连接。"
            elif self._ports:
                hint = "选中串口后点连接。"
            else:
                hint = "没有发现串口。接上眼镜后点刷新。"
        self.badge.configure(bg=badge_bg)
        self.dot.configure(bg=badge_bg)
        self.badge_text.configure(text=text, bg=badge_bg, fg=fill)
        self.dot.delete("all")
        self.dot.create_oval(3, 3, 11, 11, fill=dot, outline=dot)
        self.hint.configure(text=hint, fg=DANGER if snap.state == ERROR else MUTED)

    def _apply_quality(self, snap: LiveSnapshot) -> None:
        look = snap.appearance
        number = "--" if snap.quality is None else str(snap.quality)
        border = LINE if snap.quality is None else look.color
        self.quality_card.configure(bg=look.background, highlightbackground=border)
        self.quality_value.configure(text=number, fg=look.color, bg=look.background)
        self.quality_caption.configure(text=look.label, fg=look.color, bg=look.background)
        self.quality_legend.configure(bg=look.background)

    def _apply_metrics(self, snap: LiveSnapshot) -> None:
        self.metric_quality.configure(text=str(snap.n_quality))
        self.metric_raw.configure(text=str(snap.n_raw))
        crc_color = DANGER if snap.n_crc_fail else INK
        self.metric_crc.configure(text=str(snap.n_crc_fail), fg=crc_color)

    def _apply_wave(self, snap: LiveSnapshot) -> None:
        notes: list[str] = []
        if snap.latest_flat and snap.n_raw:
            notes.append("最近一包近乎平坦")
        if snap.n_clip:
            notes.append(f"削顶 {snap.n_clip} 点")
        note_color = DANGER if snap.n_clip else MUTED
        self.wave_note.configure(text=" · ".join(notes), fg=note_color)
        width, height = self._canvas_size()
        geom = build_wave(snap.samples, snap.capacity, width, height, FS)
        canvas = self.canvas
        canvas.delete("dyn")
        x0 = geom.plot_left
        x1 = geom.plot_left + geom.plot_width
        y_base = geom.plot_top + geom.plot_height
        canvas.create_line(x0, geom.zero_y, x1, geom.zero_y, fill="#e1e7ed", tags=("dyn", "axis"))
        canvas.create_line(
            x0, geom.rail_pos_y, x1, geom.rail_pos_y,
            fill=RAIL, dash=(5, 3), tags=("dyn", "rail"),
        )
        canvas.create_line(
            x0, geom.rail_neg_y, x1, geom.rail_neg_y,
            fill=RAIL, dash=(5, 3), tags=("dyn", "rail"),
        )
        canvas.create_text(
            x0 - 8, geom.rail_pos_y, text=rail_tick_label(COUNT_RAIL),
            anchor="e", fill=RAIL, font=self.small_font, tags="dyn",
        )
        canvas.create_text(
            x0 - 8, geom.rail_neg_y, text=rail_tick_label(-COUNT_RAIL),
            anchor="e", fill=RAIL, font=self.small_font, tags="dyn",
        )
        canvas.create_text(x0 - 8, geom.zero_y, text="0", anchor="e", fill=MUTED, font=self.small_font, tags="dyn")
        for x, label in geom.ticks:
            canvas.create_text(x, y_base + 4, text=label, anchor="n", fill=MUTED, font=self.small_font, tags="dyn")
        if geom.xs.size >= 2:
            coords: list[float] = []
            for x, y in zip(geom.xs.tolist(), geom.ys.tolist()):
                coords.append(float(x))
                coords.append(float(y))
            canvas.create_line(*coords, fill=WAVE, width=1.6, tags=("dyn", "wave"))
        elif geom.xs.size == 1:
            x = float(geom.xs[0])
            y = float(geom.ys[0])
            canvas.create_oval(x - 2, y - 2, x + 2, y + 2, fill=WAVE, outline=WAVE, tags=("dyn", "wave"))
        else:
            canvas.create_text(
                x0 + geom.plot_width / 2,
                geom.plot_top + geom.plot_height / 2,
                text="连接后显示估算波形",
                fill=MUTED,
                font=self.font,
                tags="dyn",
            )

    def _apply_buttons(self, snap: LiveSnapshot) -> None:
        if self._closing or self._demo:
            self.connect_btn.set_enabled(False)
            self.disconnect_btn.set_enabled(False)
            self.refresh_btn.set_enabled(False)
            self.combo.configure(state="disabled")
            return
        self.connect_btn.set_enabled(not snap.connected and not self.link.running)
        self.disconnect_btn.set_enabled(snap.connected or self.link.running)
        self.refresh_btn.set_enabled(not snap.connected)
        self.combo.configure(state="disabled" if snap.connected else "normal")

    def _canvas_size(self) -> tuple[int, int]:
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        if width < 20:
            width = int(self.canvas["width"])
        if height < 20:
            height = int(self.canvas["height"])
        return width, height


def run_gui(demo: bool = False) -> int:
    root = tk.Tk()
    window = LiveWindow(root, demo=demo)
    window.start_polling()
    root.mainloop()
    return 0
