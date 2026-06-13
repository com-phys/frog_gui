"""
FROG Scan - Step & Settle multi-spectrometer build.

FIXES (v1 → v1-fixed):
  1. Motor velocity: MinVelocity=0, Acceleration=MaxVelocity (symmetric forward/backward ramp).
     Previously Acceleration=2×Velocity caused different deceleration profiles near home.
  2. Live view per-panel isolation: VIS tab "Start Live" only polls Avantes;
     NIR tab "Start Live" only polls Ocean/NIRQuest.  They are independent threads
     with independent start/stop buttons and do NOT cross-trigger each other.
"""

from __future__ import annotations

import os
import json
import sys
import threading
import time
import tkinter
from datetime import datetime

import customtkinter as ctk
import matplotlib

matplotlib.use("TkAgg")

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from tkinter import filedialog, messagebox

from spectrometer_backends import (
    combine_scaled_spectra,
    create_default_spectrometers,
    device_to_motor_um,
    motor_um_to_device,
    resolve_project_root,
    save_matrix_txt,
)


ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


# =============================================================================
# Thorlabs Kinesis - loaded in a background thread because .NET reflection is slow
# =============================================================================
THORLABS_AVAILABLE = False
THORLABS_LOAD_ERROR = ""
_clr_refs = {}


def _load_thorlabs():
    global THORLABS_AVAILABLE, THORLABS_LOAD_ERROR
    original_cwd = os.getcwd()
    try:
        import clr as _clr
        if not hasattr(_clr, "AddReference"):
            clr_path = getattr(_clr, "__file__", "unknown location")
            raise RuntimeError(
                "The imported 'clr' module is not pythonnet's clr module. "
                f"Loaded from: {clr_path}. Uninstall the 'clr' package and install 'pythonnet'."
            )

        kinesis_path = r"C:\Program Files\Thorlabs\Kinesis"
        sys.path.append(kinesis_path)
        os.chdir(kinesis_path)
        _clr.AddReference("Thorlabs.MotionControl.DeviceManagerCLI")
        _clr.AddReference("Thorlabs.MotionControl.GenericMotorCLI")
        _clr.AddReference("Thorlabs.MotionControl.KCube.DCServoCLI")
        from System import Convert, String
        from Thorlabs.MotionControl.DeviceManagerCLI import DeviceManagerCLI
        from Thorlabs.MotionControl.KCube.DCServoCLI import KCubeDCServo

        _clr_refs.update(
            {
                "DeviceManagerCLI": DeviceManagerCLI,
                "KCubeDCServo": KCubeDCServo,
                "String": String,
                "Convert": Convert,
            }
        )
        THORLABS_AVAILABLE = True
        print("Thorlabs Kinesis loaded OK")
    except Exception as exc:
        THORLABS_LOAD_ERROR = str(exc)
        print(f"Thorlabs not available: {exc}")
    finally:
        try:
            os.chdir(original_cwd)
        except Exception:
            pass


_hw_loader = threading.Thread(target=_load_thorlabs, daemon=True)
_hw_loader.start()


class FROGScanGUI(ctk.CTk):
    # Kinesis stages normally use millimeters after motor configuration;
    # the GUI exposes micrometers for scan setup.
    CONV_FACTOR = 0.001
    POS_OFFSET = 0.0
    MOVE_TIMEOUT = 30

    def __init__(self):
        super().__init__()
        self.title("MD-Photonic  \u00b7  Spatial Spectral Step Scan")
        self.geometry("1700x900")
        self.minsize(1400, 780)

        self.project_root = resolve_project_root()
        self.spectrometers = create_default_spectrometers(self.project_root)
        self.spectrometer_order = ["avantes", "nirquest", "uv"]

        self.device = None
        self.is_connected = False
        self.is_scanning = False
        self.scan_paused = False
        self.pause_event = threading.Event()
        self.pause_event.set()

        # FIX 2: per-panel live state instead of a single shared flag
        self.is_live_panels: dict[str, bool] = {"avantes": False, "ocean": False}
        self.panel_live_buttons: dict[str, ctk.CTkButton] = {}

        self.current_wavelengths = None
        self.current_spectrum = None
        self.dark_spectra = {}
        self.dark_spectrum = None
        self.latest_spectra = {}
        self.scan_positions_um = []
        self.scan_matrix = []
        self.combined_wavelengths = None
        self.scan_data = {}
        self._trace_cbar = None

        self._build_vars()
        self._reset_scan_containers()
        self._build_layout()
        self._start_position_monitor()
        self._log("Loading hardware libraries...")
        self.after(200, self._check_hw_ready)

    def _check_hw_ready(self):
        if _hw_loader.is_alive():
            self.after(100, self._check_hw_ready)
            return
        if THORLABS_AVAILABLE:
            self._log("Thorlabs Kinesis: OK")
        else:
            self._log(f"Thorlabs Kinesis: FAILED -> {THORLABS_LOAD_ERROR}")
        self._init_spectrometer()

    def _build_vars(self):
        self.serial_number = tkinter.StringVar(value="")
        self.current_pos_str = tkinter.StringVar(value="Not connected")
        self.scan_start_um = tkinter.DoubleVar(value=-100.0)
        self.scan_end_um = tkinter.DoubleVar(value=100.0)
        self.scan_step_um = tkinter.DoubleVar(value=2.0)
        self.use_dark_corr = tkinter.BooleanVar(value=False)
        self.settle_extra_ms = tkinter.DoubleVar(value=0.0)
        self.return_to_start = tkinter.BooleanVar(value=True)
        self.auto_save = tkinter.BooleanVar(value=False)
        self.auto_save_path = tkinter.StringVar(value="")
        self.wl_min = tkinter.DoubleVar(value=200.0)
        self.wl_max = tkinter.DoubleVar(value=1700.0)
        self.pos_min = tkinter.StringVar(value="")
        self.pos_max = tkinter.StringVar(value="")
        self.log_scale = tkinter.BooleanVar(value=False)
        self.live_wl_min = {
            "avantes": tkinter.StringVar(value="175"),
            "ocean": tkinter.StringVar(value="900"),
        }
        self.live_wl_max = {
            "avantes": tkinter.StringVar(value="1100"),
            "ocean": tkinter.StringVar(value="1700"),
        }
        self.live_y_min = {
            "avantes": tkinter.StringVar(value="0"),
            "ocean": tkinter.StringVar(value="0"),
        }
        self.live_y_max = {
            "avantes": tkinter.StringVar(value="0"),
            "ocean": tkinter.StringVar(value="0"),
        }
        self.live_log_scale = {
            "avantes": tkinter.BooleanVar(value=False),
            "ocean": tkinter.BooleanVar(value=False),
        }
        self.colormap_var = tkinter.StringVar(value="inferno")
        self.normalize_trace = tkinter.BooleanVar(value=False)
        self.velocity_um_s = tkinter.DoubleVar(value=500.0)
        self.jog_step_um = tkinter.DoubleVar(value=10.0)
        self.goto_pos_um = tkinter.DoubleVar(value=0.0)

        self.multi_shot_en = tkinter.BooleanVar(value=False)
        self.n_shots = tkinter.IntVar(value=100)
        self.shots_save_txt = tkinter.BooleanVar(value=True)
        self.shots_save_json = tkinter.BooleanVar(value=False)

        self.live_source = tkinter.StringVar(value="Combined")
        self.spec_enabled = {
            key: tkinter.BooleanVar(value=True) for key in self.spectrometer_order
        }
        self.spec_enabled["uv"].set(False)
        self.spec_integration_ms = {
            key: tkinter.DoubleVar(value=100.0) for key in self.spectrometer_order
        }
        self.spec_averages = {
            key: tkinter.IntVar(value=1) for key in self.spectrometer_order
        }
        self.spec_serial = {
            key: tkinter.StringVar(value="") for key in self.spectrometer_order
        }
        self.spec_status_text = {
            key: tkinter.StringVar(value="Disconnected") for key in self.spectrometer_order
        }
        self.spec_use_dark_corr = {
            key: tkinter.BooleanVar(value=False) for key in self.spectrometer_order
        }
        self.spec_save_path = {
            key: tkinter.StringVar(value="") for key in self.spectrometer_order
        }
        self.spec_save_count = {
            key: tkinter.IntVar(value=10) for key in self.spectrometer_order
        }
        self.spec_save_running = {key: False for key in self.spectrometer_order}
        self.spec_save_done = {
            key: tkinter.StringVar(value="saved: 0") for key in self.spectrometer_order
        }
        self.spec_save_stop_events = {key: threading.Event() for key in self.spectrometer_order}
        # Per-spectrometer lock: ensures the live loop and save loop never call
        # spec.acquire() concurrently (which causes AVS ERR_OPERATION_PENDING).
        self.spec_locks = {key: threading.Lock() for key in self.spectrometer_order}
        self.spec_info_boxes = {}
        self.dark_labels = {}

    def _build_layout(self):
        root = ctk.CTkFrame(self)
        root.pack(fill="both", expand=True, padx=4, pady=4)
        left = ctk.CTkFrame(root, width=360)
        left.pack(side="left", fill="y", padx=(0, 4))
        left.pack_propagate(False)
        right = ctk.CTkFrame(root)
        right.pack(side="right", fill="both", expand=True)
        self._build_controls(left)
        self._build_plots(right)

    def _build_controls(self, parent):
        outer = ctk.CTkFrame(parent)
        outer.pack(fill="both", expand=True, padx=4, pady=4)
        rail = ctk.CTkFrame(outer, width=58, fg_color="#1b1b1b")
        rail.pack(side="left", fill="y", padx=(0, 4), pady=0)
        rail.pack_propagate(False)
        body = ctk.CTkFrame(outer)
        body.pack(side="right", fill="both", expand=True)

        self.control_pages = {}
        self.control_tab_buttons = {}
        self.control_tab_images = {}
        self.spec_connect_buttons = {}

        tabs = [
            ("motor",   "Thorlabs", "thorlabs_controler_icon.png"),
            ("avantes", "Avantes",  "Avantes_icon.png"),
            ("ocean",   "Ocean",    "Oscean_icon.png"),
            ("scan",    "Scan",     "scan_icon.png"),
            ("results", "Results",  "result_icon.png"),
        ]

        for key, title, icon_name in tabs:
            page, scroll = self._make_control_page(body, title)
            self.control_pages[key] = page
            icon = self._load_tab_icon(icon_name)
            if icon is not None:
                self.control_tab_images[key] = icon
            button = ctk.CTkButton(
                rail,
                text="" if icon is not None else title[:1],
                image=icon,
                width=46,
                height=46,
                corner_radius=0,
                fg_color="#242424",
                hover_color="#303a46",
                command=lambda selected=key: self._show_control_page(selected),
            )
            button.pack(fill="x", padx=6, pady=(6, 0))
            self.control_tab_buttons[key] = button

            if key == "motor":
                self._section_connection(scroll)
                self._section_position(scroll)
                self._section_jog(scroll)
            elif key == "avantes":
                # FIX 2: pass panel_key so the live button controls only this panel
                self._section_spectrometer(
                    scroll, keys=["avantes"],
                    title="Avantes Spectrometer (VIS)",
                    panel_key="avantes",
                )
            elif key == "ocean":
                # FIX 2: pass panel_key so the live button controls only this panel
                self._section_spectrometer(
                    scroll, keys=["nirquest"],
                    title="Ocean Optics Spectrometer (NIR)",
                    panel_key="ocean",
                )
            elif key == "scan":
                self._section_scan_params(scroll)
                self._section_scan_options(scroll)
                self._section_actions(scroll)
            elif key == "results":
                self._section_result_actions(scroll)
                self._section_status(scroll)

        self._show_control_page("motor")

    def _load_tab_icon(self, icon_name):
        path = os.path.join(os.path.dirname(__file__), "icons", icon_name)
        if not os.path.exists(path):
            return None
        try:
            image = tkinter.PhotoImage(file=path)
            max_size = max(image.width(), image.height())
            if max_size > 26:
                factor = max(1, (max_size + 25) // 26)
                image = image.subsample(factor, factor)
            return image
        except Exception as exc:
            print(f"Icon load failed for {icon_name}: {exc}")
            return None

    def _make_control_page(self, parent, title):
        page = ctk.CTkFrame(parent)
        ctk.CTkLabel(page, text=title, font=ctk.CTkFont(size=15, weight="bold")).pack(
            anchor="w", padx=10, pady=(8, 2)
        )
        area = ctk.CTkFrame(page)
        area.pack(fill="both", expand=True, padx=4, pady=(0, 4))

        canvas = tkinter.Canvas(area, highlightthickness=0, bg="#242424")
        vscroll = ctk.CTkScrollbar(area, orientation="vertical", command=canvas.yview)
        hscroll = ctk.CTkScrollbar(area, orientation="horizontal", command=canvas.xview)
        canvas.configure(yscrollcommand=vscroll.set, xscrollcommand=hscroll.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        vscroll.grid(row=0, column=1, sticky="ns")
        hscroll.grid(row=1, column=0, sticky="ew")
        area.grid_rowconfigure(0, weight=1)
        area.grid_columnconfigure(0, weight=1)

        scroll = ctk.CTkFrame(canvas)
        window_id = canvas.create_window((0, 0), window=scroll, anchor="nw")

        def _update_scrollregion(_event=None):
            scroll.update_idletasks()
            canvas.configure(scrollregion=canvas.bbox("all"))
            canvas_width = canvas.winfo_width()
            needed_width = max(scroll.winfo_reqwidth(), canvas_width)
            canvas.itemconfigure(window_id, width=needed_width)

        def _mousewheel(event):
            if event.state & 0x0001:
                canvas.xview_scroll(int(-1 * (event.delta / 120)), "units")
            else:
                canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        scroll.bind("<Configure>", _update_scrollregion)
        canvas.bind("<Configure>", _update_scrollregion)
        canvas.bind("<MouseWheel>", _mousewheel)
        scroll.bind("<MouseWheel>", _mousewheel)
        return page, scroll

    def _show_control_page(self, key):
        for page_key, page in self.control_pages.items():
            if page_key == key:
                page.pack(fill="both", expand=True)
            else:
                page.pack_forget()
        for page_key, button in self.control_tab_buttons.items():
            button.configure(fg_color="#2f5f9f" if page_key == key else "#242424")

    @staticmethod
    def _card(parent, title):
        frame = ctk.CTkFrame(parent)
        frame.pack(fill="x", padx=6, pady=4)
        ctk.CTkLabel(frame, text=title, font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", padx=8, pady=(6, 2)
        )
        return frame

    def _section_connection(self, parent):
        frame = self._card(parent, "Motor Connection")
        row = ctk.CTkFrame(frame)
        row.pack(fill="x", padx=6, pady=4)
        ctk.CTkLabel(row, text="Serial:").grid(row=0, column=0, sticky="w", padx=4)
        ctk.CTkEntry(row, textvariable=self.serial_number, width=88).grid(row=0, column=1, padx=4)
        self.btn_connect = ctk.CTkButton(
            row, text="Connect", width=74, fg_color="#1f6f2e",
            command=self._toggle_motor_connect,
        )
        self.btn_connect.grid(row=0, column=2, padx=4)
        row2 = ctk.CTkFrame(frame)
        row2.pack(fill="x", padx=6, pady=(0, 6))
        ctk.CTkButton(row2, text="Home", width=88, command=self._home).grid(row=0, column=0, padx=3, pady=2)
        ctk.CTkButton(row2, text="Set Zero", width=88, fg_color="#1f6f2e", command=self._set_home).grid(row=0, column=1, padx=3, pady=2)
        row3 = ctk.CTkFrame(frame)
        row3.pack(fill="x", padx=6, pady=(0, 6))
        ctk.CTkLabel(row3, text="V (um/s):").grid(row=0, column=0, padx=3, sticky="w")
        ctk.CTkEntry(row3, textvariable=self.velocity_um_s, width=68).grid(row=0, column=1, padx=3)
        ctk.CTkButton(row3, text="Set V", width=62, command=self._set_velocity).grid(row=0, column=2, padx=3)

    def _section_position(self, parent):
        frame = self._card(parent, "Current Position")
        ctk.CTkLabel(frame, textvariable=self.current_pos_str,
                     font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=12, pady=6)

    def _section_jog(self, parent):
        frame = self._card(parent, "Manual Move")
        row = ctk.CTkFrame(frame)
        row.pack(fill="x", padx=6, pady=4)
        ctk.CTkLabel(row, text="Jog (um):").grid(row=0, column=0, sticky="w", padx=4)
        ctk.CTkEntry(row, textvariable=self.jog_step_um, width=72).grid(row=0, column=1, padx=4)
        row_buttons = ctk.CTkFrame(frame)
        row_buttons.pack(fill="x", padx=6, pady=(0, 4))
        ctk.CTkButton(row_buttons, text="Back", width=88, command=lambda: self._jog(-self.jog_step_um.get())).grid(row=0, column=0, padx=4)
        ctk.CTkButton(row_buttons, text="Forward", width=88, command=lambda: self._jog(self.jog_step_um.get())).grid(row=0, column=1, padx=4)
        row2 = ctk.CTkFrame(frame)
        row2.pack(fill="x", padx=6, pady=(0, 6))
        ctk.CTkLabel(row2, text="Go to (um):").grid(row=0, column=0, sticky="w", padx=4)
        ctk.CTkEntry(row2, textvariable=self.goto_pos_um, width=72).grid(row=0, column=1, padx=4)
        row3 = ctk.CTkFrame(frame)
        row3.pack(fill="x", padx=6, pady=(0, 6))
        ctk.CTkButton(row3, text="Move", width=88, command=self._goto_abs).grid(row=0, column=0, padx=4)
        ctk.CTkButton(row3, text="Stop", width=88, fg_color="#8b1a1a", command=self._stop_motor).grid(row=0, column=1, padx=4)

    def _section_spectrometer(self, parent, keys=None, title="Spectrometers", panel_key=None):
        """Build controls for one spectrometer group.

        panel_key must match a key in self.live_panels (built in _build_live_panel).
        The "Start Live" button created here toggles only the live loop for that panel.
        """
        if keys is None:
            keys = self.spectrometer_order
        frame = self._card(parent, title)
        if not hasattr(self, "btn_live_buttons"):
            self.btn_live_buttons = []

        for key in keys:
            spec = self.spectrometers[key]
            row = ctk.CTkFrame(frame)
            row.pack(fill="x", padx=6, pady=3)
            ctk.CTkLabel(row, text="Use",    width=36, anchor="w").grid(row=0, column=0, padx=2)
            ctk.CTkLabel(row, text="Device", width=72, anchor="w").grid(row=0, column=1, padx=2)
            ctk.CTkLabel(row, text="Status", width=80, anchor="w").grid(row=0, column=2, padx=2)
            ctk.CTkCheckBox(row, text="", variable=self.spec_enabled[key], width=34).grid(row=1, column=0, padx=2, pady=2)
            ctk.CTkLabel(row, text=spec.label, width=72, anchor="w").grid(row=1, column=1, padx=2, pady=2, sticky="w")
            ctk.CTkLabel(row, textvariable=self.spec_status_text[key], width=82, anchor="w").grid(row=1, column=2, padx=2, pady=2, sticky="w")

            button = ctk.CTkButton(frame, text="Connect", width=96,
                                   command=lambda selected=key: self._toggle_spec_connect(selected))
            button.pack(anchor="w", padx=10, pady=(2, 5))
            self.spec_connect_buttons[key] = button

            row2 = ctk.CTkFrame(frame)
            row2.pack(fill="x", padx=6, pady=3)
            ctk.CTkLabel(row2, text="Int ms").grid(row=0, column=0, padx=3, sticky="w")
            ctk.CTkEntry(row2, textvariable=self.spec_integration_ms[key], width=58).grid(row=0, column=1, padx=3)
            ctk.CTkLabel(row2, text="Avg").grid(row=0, column=2, padx=3, sticky="w")
            ctk.CTkEntry(row2, textvariable=self.spec_averages[key], width=42).grid(row=0, column=3, padx=3)

            row3 = ctk.CTkFrame(frame)
            row3.pack(fill="x", padx=6, pady=3)

            # FIX 2: each panel_key gets its own independent live toggle
            _pk = panel_key  # capture for the lambda closure
            live_button = ctk.CTkButton(
                row3, text="Start Live", width=96, fg_color="#1f6f2e",
                command=lambda pk=_pk: self._toggle_live_panel(pk),
            )
            live_button.grid(row=0, column=0, padx=3)
            self.btn_live = live_button
            self.btn_live_buttons.append(live_button)
            if panel_key is not None:
                self.panel_live_buttons[panel_key] = live_button

            ctk.CTkButton(row3, text="Apply timing", width=98,
                          command=lambda selected=key: self._configure_spectrometer(selected)).grid(row=0, column=1, padx=3)

            row4 = ctk.CTkFrame(frame)
            row4.pack(fill="x", padx=6, pady=3)
            ctk.CTkButton(row4, text="Take Dark", width=96, fg_color="#2b2b2b",
                          command=lambda selected=key: self._take_dark_for_key(selected)).grid(row=0, column=0, padx=3)
            dark_label = ctk.CTkLabel(row4, text="no dark", text_color="red", width=86, anchor="w")
            dark_label.grid(row=0, column=1, padx=3, sticky="w")
            self.dark_labels[key] = dark_label
            self.lbl_dark = dark_label
            ctk.CTkCheckBox(frame, text="dark correction for saving/live", variable=self.spec_use_dark_corr[key]).pack(anchor="w", padx=10, pady=(2, 8))

            self._section_spectrum_save(frame, key)

    def _section_spectrum_save(self, parent, key):
        frame = self._card(parent, "Spectrum Save")
        row = ctk.CTkFrame(frame)
        row.pack(fill="x", padx=6, pady=3)
        ctk.CTkLabel(row, text="Folder:").grid(row=0, column=0, padx=3, sticky="w")
        ctk.CTkEntry(row, textvariable=self.spec_save_path[key], width=116).grid(row=0, column=1, padx=3)
        ctk.CTkButton(row, text="...", width=34,
                      command=lambda selected=key: self._browse_spec_save_folder(selected)).grid(row=0, column=2, padx=3)

        row2 = ctk.CTkFrame(frame)
        row2.pack(fill="x", padx=6, pady=3)
        ctk.CTkButton(row2, text="Save current", width=112,
                      command=lambda selected=key: self._save_current_spectrum(selected)).grid(row=0, column=0, padx=3)

        row3 = ctk.CTkFrame(frame)
        row3.pack(fill="x", padx=6, pady=3)
        ctk.CTkLabel(row3, text="N:").grid(row=0, column=0, padx=3, sticky="w")
        ctk.CTkEntry(row3, textvariable=self.spec_save_count[key], width=48).grid(row=0, column=1, padx=3)
        ctk.CTkButton(row3, text="Start save", width=78,
                      command=lambda selected=key: self._start_continuous_save(selected)).grid(row=0, column=2, padx=3)
        ctk.CTkButton(row3, text="Stop", width=52, fg_color="#8b1a1a",
                      command=lambda selected=key: self._stop_continuous_save(selected)).grid(row=0, column=3, padx=3)
        ctk.CTkLabel(frame, textvariable=self.spec_save_done[key], text_color="gray").pack(anchor="w", padx=10, pady=(2, 4))

        ctk.CTkLabel(frame, text="Information:").pack(anchor="w", padx=10, pady=(6, 2))
        info = ctk.CTkTextbox(frame, height=72)
        info.pack(fill="x", padx=8, pady=(0, 8))
        self.spec_info_boxes[key] = info

    def _section_scan_params(self, parent):
        frame = self._card(parent, "Scan Parameters (um)")
        grid = ctk.CTkFrame(frame)
        grid.pack(fill="x", padx=6, pady=6)
        for row_idx, (label, var) in enumerate([
            ("Start (um):", self.scan_start_um),
            ("End   (um):", self.scan_end_um),
            ("Step  (um):", self.scan_step_um),
        ]):
            ctk.CTkLabel(grid, text=label, width=110, anchor="w").grid(row=row_idx, column=0, padx=4, pady=3, sticky="w")
            ctk.CTkEntry(grid, textvariable=var, width=90).grid(row=row_idx, column=1, padx=4, pady=3)
        for var in (self.scan_start_um, self.scan_end_um, self.scan_step_um, self.n_shots):
            var.trace_add("write", lambda *_: self._update_preview())
        for var in self.spec_integration_ms.values():
            var.trace_add("write", lambda *_: self._update_preview())
        self.lbl_preview = ctk.CTkLabel(frame, text="", text_color="gray", anchor="w")
        self.lbl_preview.pack(fill="x", padx=10, pady=(0, 4))
        self._update_preview()
        row = ctk.CTkFrame(frame)
        row.pack(fill="x", padx=6, pady=(0, 4))
        ctk.CTkLabel(row, text="Settle = 2x max int + extra:").grid(row=0, column=0, sticky="w", padx=4)
        ctk.CTkEntry(row, textvariable=self.settle_extra_ms, width=60).grid(row=0, column=1, padx=2)
        ctk.CTkLabel(row, text="ms").grid(row=0, column=2, padx=2)
        multi = ctk.CTkFrame(frame)
        multi.pack(fill="x", padx=6, pady=(0, 6))
        ctk.CTkCheckBox(multi, text="Multi-shot per step", variable=self.multi_shot_en,
                         command=self._update_preview).grid(row=0, column=0, columnspan=2, sticky="w", padx=4, pady=(4, 2))
        ctk.CTkLabel(multi, text="Shots per step:").grid(row=1, column=0, sticky="w", padx=4, pady=2)
        ctk.CTkEntry(multi, textvariable=self.n_shots, width=65).grid(row=1, column=1, padx=4, pady=2)
        ctk.CTkLabel(multi, text="Format:", anchor="w").grid(row=2, column=0, sticky="w", padx=4, pady=2)
        sf = ctk.CTkFrame(multi)
        sf.grid(row=2, column=1, columnspan=3, sticky="w", padx=2)
        ctk.CTkCheckBox(sf, text=".txt",  variable=self.shots_save_txt,  width=60).pack(side="left", padx=4)
        ctk.CTkCheckBox(sf, text=".json", variable=self.shots_save_json, width=70).pack(side="left", padx=4)

    def _section_scan_options(self, parent):
        frame = self._card(parent, "Scan Options")
        row = ctk.CTkFrame(frame)
        row.pack(fill="x", padx=6, pady=4)
        ctk.CTkCheckBox(row, text="Return to start", variable=self.return_to_start).grid(row=0, column=0, padx=6)
        ctk.CTkCheckBox(row, text="Auto-save TXT",   variable=self.auto_save).grid(row=0, column=1, padx=6)
        row2 = ctk.CTkFrame(frame)
        row2.pack(fill="x", padx=6, pady=(0, 6))
        ctk.CTkLabel(row2, text="Save folder:").pack(anchor="w", padx=4, pady=(2, 1))
        ctk.CTkEntry(row2, textvariable=self.auto_save_path, width=230).pack(anchor="w", padx=4, pady=2)
        ctk.CTkButton(row2, text="Browse", width=90, command=self._browse_save_folder).pack(anchor="w", padx=4, pady=(2, 4))

    def _section_actions(self, parent):
        frame = self._card(parent, "Scan Actions")
        row = ctk.CTkFrame(frame)
        row.pack(anchor="w", padx=6, pady=6)
        scan_button_width = 130
        self.btn_start = ctk.CTkButton(row, text="\u25b6  Start Scan", width=scan_button_width, fg_color="#1f6f2e", command=self._start_scan)
        self.btn_start.grid(row=0, column=0, padx=4, pady=3, sticky="w")
        self.btn_pause = ctk.CTkButton(row, text="\u23f8  Pause", width=scan_button_width, fg_color="#7a5c1e",
                                        command=self._toggle_pause, state="disabled")
        self.btn_pause.grid(row=1, column=0, padx=4, pady=3, sticky="w")
        self.btn_stop = ctk.CTkButton(row, text="\u25a0  Stop", width=scan_button_width, fg_color="#8b1a1a",
                                       command=self._stop_scan, state="disabled")
        self.btn_stop.grid(row=2, column=0, padx=4, pady=3, sticky="w")
        self.progressbar = ctk.CTkProgressBar(frame)
        self.progressbar.pack(fill="x", padx=8, pady=(4, 2))
        self.progressbar.set(0)
        self.lbl_progress = ctk.CTkLabel(frame, text="0 / 0  steps", text_color="gray")
        self.lbl_progress.pack(anchor="e", padx=8, pady=(0, 4))

    def _section_result_actions(self, parent):
        frame = self._card(parent, "Result Actions")
        row2 = ctk.CTkFrame(frame)
        row2.pack(anchor="w", padx=6, pady=(0, 6))
        ctk.CTkButton(row2, text="Save TXT",   width=110, command=lambda: self._manual_save("txt")).grid(row=0, column=0, padx=2, pady=3, sticky="w")
        ctk.CTkButton(row2, text="Export PNG", width=110, command=self._export_png).grid(row=1, column=0, padx=2, pady=3, sticky="w")
        ctk.CTkButton(row2, text="Clear",      width=110, fg_color="#5a1a1a", command=self._clear_data).grid(row=2, column=0, padx=2, pady=3, sticky="w")

    def _section_status(self, parent):
        frame = self._card(parent, "Status Log")
        self.status_box = ctk.CTkTextbox(frame, height=150)
        self.status_box.pack(fill="both", expand=True, padx=6, pady=6)

    def _build_plots(self, parent):
        tabs = ctk.CTkTabview(parent)
        tabs.pack(fill="both", expand=True, padx=4, pady=4)
        self.live_panels = {}
        self._build_live_panel(tabs.add("AVANTES Live"),      "avantes", ["avantes"])
        self._build_live_panel(tabs.add("Ocean Optics Live"), "ocean",   ["nirquest"])
        self._build_trace_tab(tabs.add("Spatial Scan  I(x, \u03bb)"))

    def _build_live_panel(self, parent, panel_key, spec_keys):
        bar = ctk.CTkFrame(parent)
        bar.pack(fill="x", padx=6, pady=4)
        ctk.CTkLabel(bar, text="lambda min:").pack(side="left", padx=4)
        ctk.CTkEntry(bar, textvariable=self.live_wl_min[panel_key], width=60).pack(side="left", padx=2)
        ctk.CTkLabel(bar, text="lambda max:").pack(side="left", padx=4)
        ctk.CTkEntry(bar, textvariable=self.live_wl_max[panel_key], width=60).pack(side="left", padx=2)
        ctk.CTkLabel(bar, text="Y min:").pack(side="left", padx=4)
        ctk.CTkEntry(bar, textvariable=self.live_y_min[panel_key], width=60).pack(side="left", padx=2)
        ctk.CTkLabel(bar, text="Y max:").pack(side="left", padx=4)
        ctk.CTkEntry(bar, textvariable=self.live_y_max[panel_key], width=70).pack(side="left", padx=2)
        ctk.CTkButton(bar, text="Apply", width=58, command=lambda pk=panel_key: self._refresh_single_live_panel(pk)).pack(side="left", padx=4)
        ctk.CTkCheckBox(bar, text="Log Y", variable=self.live_log_scale[panel_key],
                        command=lambda pk=panel_key: self._refresh_single_live_panel(pk)).pack(side="left", padx=8)
        stats_label = ctk.CTkLabel(bar, text="max: -  mean: -", text_color="#7cbdee")
        stats_label.pack(side="right", padx=8)
        fig = Figure(figsize=(8, 5), dpi=100, facecolor="#1e1e1e")
        ax = fig.add_subplot(111, facecolor="#2b2b2b")
        ax.set_xlabel("Wavelength (nm)", color="white", fontsize=13)
        ax.set_ylabel("Intensity (counts)", color="white", fontsize=13)
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#555")
        ax.grid(True, alpha=0.25)
        fig.subplots_adjust(left=0.10, right=0.97, top=0.97, bottom=0.12)
        colors = ["#7ec8e3", "#f6b26b", "#8fd694"]
        lines = {}
        for index, key in enumerate(spec_keys):
            spec = self.spectrometers[key]
            line, = ax.plot([], [], color=colors[index % len(colors)], linewidth=1.0, label=spec.label)
            lines[key] = line
        ax.legend(facecolor="#2b2b2b", edgecolor="#555", labelcolor="white")
        canvas = FigureCanvasTkAgg(fig, parent)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        toolbar = ctk.CTkFrame(parent)
        toolbar.pack(fill="x")
        NavigationToolbar2Tk(canvas, toolbar).update()
        self.live_panels[panel_key] = {
            "keys":      spec_keys,
            "fig":       fig,
            "ax":        ax,
            "lines":     lines,
            "canvas":    canvas,
            "stats":     stats_label,
            "panel_key": panel_key,
        }

    def _build_trace_tab(self, parent):
        bar = ctk.CTkFrame(parent)
        bar.pack(fill="x", padx=6, pady=4)
        source_values = ["Combined"] + [self.spectrometers[k].label for k in self.spectrometer_order]
        ctk.CTkLabel(bar, text="Source:").pack(side="left", padx=4)
        ctk.CTkComboBox(bar, variable=self.live_source, width=130,
                         values=source_values,
                         command=lambda _: self._refresh_trace()).pack(side="left", padx=2)
        ctk.CTkLabel(bar, text="Colormap:").pack(side="left", padx=4)
        ctk.CTkComboBox(bar, variable=self.colormap_var, width=110,
                         values=["inferno", "viridis", "plasma", "magma", "jet", "hot", "coolwarm", "RdBu_r"],
                         command=lambda _: self._refresh_trace()).pack(side="left", padx=2)
        ctk.CTkLabel(bar, text="x min:").pack(side="left", padx=4)
        ctk.CTkEntry(bar, textvariable=self.pos_min, width=60).pack(side="left", padx=2)
        ctk.CTkLabel(bar, text="x max:").pack(side="left", padx=4)
        ctk.CTkEntry(bar, textvariable=self.pos_max, width=60).pack(side="left", padx=2)
        ctk.CTkLabel(bar, text="wl min:").pack(side="left", padx=4)
        ctk.CTkEntry(bar, textvariable=self.wl_min, width=60).pack(side="left", padx=2)
        ctk.CTkLabel(bar, text="wl max:").pack(side="left", padx=4)
        ctk.CTkEntry(bar, textvariable=self.wl_max, width=60).pack(side="left", padx=2)
        ctk.CTkButton(bar, text="Apply", width=58, command=self._refresh_trace).pack(side="left", padx=4)
        ctk.CTkCheckBox(bar, text="Log",       variable=self.log_scale,       command=self._refresh_trace).pack(side="left", padx=8)
        ctk.CTkCheckBox(bar, text="Normalize", variable=self.normalize_trace, command=self._refresh_trace).pack(side="left", padx=4)
        self.lbl_trace_stats = ctk.CTkLabel(bar, text="Steps: 0  |  dx: -", text_color="#7cbdee")
        self.lbl_trace_stats.pack(side="right", padx=8)
        self.trace_fig = Figure(figsize=(8, 5), dpi=100, facecolor="#1e1e1e")
        self.trace_ax = self.trace_fig.add_axes([0.10, 0.13, 0.76, 0.80], facecolor="#1e1e1e")
        self.trace_ax.set_xlabel("Position (um)", color="white", fontsize=13)
        self.trace_ax.set_ylabel("Wavelength (nm)", color="white", fontsize=13)
        self.trace_ax.tick_params(colors="white")
        for spine in self.trace_ax.spines.values():
            spine.set_edgecolor("#555")
        self.trace_canvas = FigureCanvasTkAgg(self.trace_fig, parent)
        self.trace_canvas.get_tk_widget().pack(fill="both", expand=True)
        toolbar = ctk.CTkFrame(parent)
        toolbar.pack(fill="x")
        NavigationToolbar2Tk(self.trace_canvas, toolbar).update()

    def _log(self, msg):
        timestamp = time.strftime("%H:%M:%S")
        self.after(0, lambda message=msg: (
            self.status_box.insert("end", f"[{timestamp}] {message}\n"),
            self.status_box.see("end"),
        ))

    def _update_preview(self, *_):
        if not hasattr(self, "lbl_preview"):
            return
        try:
            start = self.scan_start_um.get()
            end   = self.scan_end_um.get()
            step  = self.scan_step_um.get()
            if step <= 0:
                raise ValueError
            n_steps = int(abs(end - start) / step) + 1
            shots = self.n_shots.get() if self.multi_shot_en.get() else 1
            t_per_step = self._settle_time_s() + shots * self._max_enabled_integration_ms() / 1000.0
            t_total = n_steps * t_per_step
            t_str = f"{t_total:.0f}s" if t_total < 120 else f"{t_total / 60:.1f}min"
            shot_str = f"  |  {shots} shots/step" if self.multi_shot_en.get() else ""
            self.lbl_preview.configure(
                text=f"-> {n_steps} steps  |  span={abs(end - start):.1f} um  |  dx={step:.2f} um{shot_str}  |  ~{t_str}"
            )
        except Exception:
            self.lbl_preview.configure(text="check step size")

    def _enabled_spectrometer_keys(self, connected=False):
        keys = [key for key in self.spectrometer_order if self.spec_enabled[key].get()]
        if connected:
            keys = [key for key in keys if self.spectrometers[key].connected]
        return keys

    def _max_enabled_integration_ms(self):
        keys = self._enabled_spectrometer_keys(connected=False) or self.spectrometer_order
        values = []
        for key in keys:
            try:
                values.append(float(self.spec_integration_ms[key].get()))
            except Exception:
                pass
        return max(values) if values else 100.0

    def _settle_time_s(self):
        return 2.0 * self._max_enabled_integration_ms() / 1000.0 + self.settle_extra_ms.get() / 1000.0

    @staticmethod
    def _float_value(var, default):
        try:
            text = var.get() if hasattr(var, "get") else var
            if text is None or str(text).strip() == "":
                return float(default)
            return float(text)
        except Exception:
            return float(default)

    def _um_to_device(self, um):
        return motor_um_to_device(um, self.CONV_FACTOR, self.POS_OFFSET)

    def _device_to_um(self, device_position):
        return device_to_motor_um(device_position, self.CONV_FACTOR, self.POS_OFFSET)

    def _get_position_um(self):
        try:
            return self._device_to_um(float(str(self.device.Position))) if self.device else None
        except Exception:
            return None

    def _move_to_um(self, um, timeout_s=None):
        timeout_s = timeout_s or self.MOVE_TIMEOUT
        try:
            Convert = _clr_refs["Convert"]
            target = Convert.ToDecimal(float(self._um_to_device(um)))
            self.device.MoveTo(target, int(timeout_s * 1000))
            started = time.time()
            while self.device.IsDeviceBusy:
                time.sleep(0.05)
                if time.time() - started > timeout_s:
                    self._log(f"Move timeout at {um:.2f} um")
                    return False
            return True
        except Exception as exc:
            self._log(f"MoveTo error: {exc}")
            return False

    def _start_position_monitor(self):
        def _loop():
            while True:
                try:
                    if not self.winfo_exists():
                        break
                    position = self._get_position_um()
                    text = (f"{position:+.3f} um" if position is not None
                            else ("read error" if self.device else "Not connected"))
                    self.after(0, self.current_pos_str.set, text)
                    time.sleep(0.15)
                except RuntimeError:
                    break
        threading.Thread(target=_loop, daemon=True).start()

    def _init_spectrometer(self):
        self._log("Spectrometer adapters ready")
        if sys.platform != "win32":
            self._log("Windows hardware stack required for device connections")
        for key in self.spectrometer_order:
            self.spec_status_text[key].set("Ready")

    def _source_to_key(self):
        source = self.live_source.get()
        if source == "Combined":
            return "combined"
        for key in self.spectrometer_order:
            if self.spectrometers[key].label == source:
                return key
        return "combined"

    def _configure_spectrometer(self, key):
        spec = self.spectrometers[key]
        spec.configure(self.spec_integration_ms[key].get(), self.spec_averages[key].get())

    def _update_spec_controls(self, key):
        spec = self.spectrometers[key]
        self.spec_status_text[key].set(spec.status)
        button = self.spec_connect_buttons.get(key)
        if button:
            if spec.connected:
                button.configure(text="Disconnect", fg_color="#8b1a1a")
            else:
                button.configure(text="Connect", fg_color=ctk.ThemeManager.theme["CTkButton"]["fg_color"])

    def _toggle_spec_connect(self, key):
        spec = self.spectrometers[key]
        if spec.connected:
            try:
                spec.disconnect()
                self._log(f"{spec.label} disconnected")
            except Exception as exc:
                self._log(f"{spec.label} disconnect error: {exc}")
        else:
            try:
                preferred = self.spec_serial[key].get().strip()
                spec.connect(preferred_serial=preferred)
                self._configure_spectrometer(key)
                self._log(f"{spec.label} connected: {spec.serial}  ({len(spec.wavelengths_nm)} pixels)")
            except Exception as exc:
                self._log(f"{spec.label} connect failed: {exc}")
                messagebox.showerror(spec.label, str(exc))
        self._update_spec_controls(key)

    def _toggle_motor_connect(self):
        if not self.is_connected:
            self._connect_motor()
        else:
            self._disconnect_motor()

    def _connect_motor(self):
        if not THORLABS_AVAILABLE:
            messagebox.showerror("Error", "Thorlabs Kinesis not loaded")
            return
        try:
            DeviceManagerCLI = _clr_refs["DeviceManagerCLI"]
            KCubeDCServo     = _clr_refs["KCubeDCServo"]
            String           = _clr_refs["String"]
            DeviceManagerCLI.BuildDeviceList()
            sn = self.serial_number.get().strip()
            if not sn:
                device_list = DeviceManagerCLI.GetDeviceList()
                if hasattr(device_list, "Count"):
                    devices = [str(device_list[index]) for index in range(int(device_list.Count))]
                else:
                    devices = [str(device) for device in list(device_list)]
                if not devices:
                    raise RuntimeError("No Thorlabs Kinesis devices found")
                sn = devices[0]
                self.serial_number.set(sn)
                self._log(f"Using detected motor serial {sn}")
            self.device = KCubeDCServo.CreateKCubeDCServo(sn)
            self.device.Connect(String(sn))
            time.sleep(0.5)
            self.device.StartPolling(250)
            time.sleep(0.25)
            self.device.EnableDevice()
            time.sleep(0.5)
            self.device.LoadMotorConfiguration(String(sn))
            motor_config = self.device.LoadMotorConfiguration(String(sn))
            self.is_connected = True
            self.btn_connect.configure(text="Disconnect", fg_color="#8b1a1a")
            # FIX 3: always enforce the GUI velocity/accel profile on connect so
            # the device never uses its EEPROM defaults (which can be asymmetric).
            self._set_velocity()
            # FIX 4 (revised): disable backlash via all known Kinesis API paths.
            # Results are printed to terminal AND GUI log so we can see what worked.
            self._disable_backlash(motor_config)
            self._log("Motor connected")
        except Exception as exc:
            self._log(f"Motor connect failed: {exc}")
            messagebox.showerror("Motor Error", str(exc))

    def _disconnect_motor(self):
        if self.device:
            try:
                self.device.StopPolling()
                self.device.Disconnect()
            except Exception:
                pass
            self.device = None
        self.is_connected = False
        self.btn_connect.configure(text="Connect", fg_color="#1f6f2e")
        self.current_pos_str.set("Not connected")
        self._log("Motor disconnected")

    def _home(self):
        if self.device is None:
            messagebox.showwarning("Warning", "Motor not connected")
            return
        self._log("Homing...")
        threading.Thread(target=lambda: (self.device.Home(60000), self._log("Homing complete")), daemon=True).start()

    def _set_home(self):
        if self.device is None:
            messagebox.showwarning("Warning", "Motor not connected")
            return
        Convert = _clr_refs.get("Convert")
        for method, args in [
            ("SetPositionAs", (Convert.ToDecimal(0.0),) if Convert else ()),
            ("ZeroPosition", ()),
            ("SetPositionCounter", ()),
        ]:
            try:
                getattr(self.device, method)(*args)
                self._log(f"Zero set via {method}")
                return
            except Exception:
                continue
        self.POS_OFFSET = float(str(self.device.Position))
        self._log("Zero set via manual offset")

    # ------------------------------------------------------------------
    # FIX 4 (revised): try every known Kinesis path to set backlash = 0.
    # Results go to terminal (print) AND GUI log so we can see what worked.
    # ------------------------------------------------------------------
    def _disable_backlash(self, motor_config=None):
        Convert = _clr_refs.get("Convert")
        if not Convert or not self.device:
            return

        # ---- Method 1: device.GetBacklash / SetBacklash (runtime value) ----
        try:
            bl_before = float(str(self.device.GetBacklash()))
            self.device.SetBacklash(Convert.ToDecimal(0.0))
            bl_after  = float(str(self.device.GetBacklash()))
            msg = (f"[Backlash] Method1 SetBacklash: "
                   f"{bl_before*1000:.2f} um -> {bl_after*1000:.2f} um")
            if bl_after != 0.0:
                msg += "  <-- still non-zero, method had no effect"
        except Exception as exc:
            msg = f"[Backlash] Method1 SetBacklash FAILED: {exc}"
        print(msg)
        self._log(msg)

        # ---- Method 2: via MotorConfiguration object returned by LoadMotorConfiguration ----
        if motor_config is not None:
            for attr_name in ("BacklashDistance", "Backlash", "backlashDistance"):
                try:
                    old_val = getattr(motor_config, attr_name)
                    setattr(motor_config, attr_name, Convert.ToDecimal(0.0))
                    msg2 = f"[Backlash] Method2 MotorConfig.{attr_name}: {old_val} -> 0"
                    print(msg2); self._log(msg2)
                    # Try to push the modified config back to the device
                    for save_fn in ("SetMotorConfiguration", "UpdateMotorConfiguration"):
                        try:
                            getattr(self.device, save_fn)(motor_config)
                            s = f"[Backlash] Method2 saved via device.{save_fn}()"
                            print(s); self._log(s)
                            break
                        except Exception:
                            pass
                    break
                except AttributeError:
                    continue
                except Exception as exc2:
                    msg2 = f"[Backlash] Method2 attr {attr_name} error: {exc2}"
                    print(msg2); self._log(msg2)
                    break

        # ---- Method 3: via MotorDeviceSettings (KCubeDCServoSettings) ----
        for settings_prop in ("MotorDeviceSettings", "DeviceSettings"):
            try:
                settings = getattr(self.device, settings_prop)
                # Walk possible sub-object paths for the backlash attribute
                found = False
                for path in (
                    ("Physical", "BacklashDistance"),
                    ("Drive",    "Backlash"),
                    ("Backlash",),
                ):
                    obj = settings
                    try:
                        for part in path[:-1]:
                            obj = getattr(obj, part)
                        attr = path[-1]
                        old_val = getattr(obj, attr)
                        setattr(obj, attr, Convert.ToDecimal(0.0))
                        msg3 = (f"[Backlash] Method3 {settings_prop}."
                                f"{'.' .join(path)}: {old_val} -> 0")
                        print(msg3); self._log(msg3)
                        # Save settings back
                        for save_fn in ("SetSettings", "SaveSettings"):
                            try:
                                getattr(self.device, save_fn)(settings, True, False)
                                s = f"[Backlash] Method3 saved via device.{save_fn}()"
                                print(s); self._log(s)
                                break
                            except Exception:
                                try:
                                    getattr(self.device, save_fn)(settings)
                                    s = f"[Backlash] Method3 saved via device.{save_fn}(settings)"
                                    print(s); self._log(s)
                                    break
                                except Exception:
                                    pass
                        found = True
                        break
                    except Exception:
                        continue
                if found:
                    break
            except Exception:
                continue

    # ------------------------------------------------------------------
    # FIX 1: symmetric velocity — MinVelocity=0, Acceleration=MaxVelocity
    # The old code used Acceleration=2×Velocity which created a steeper
    # deceleration ramp on short backward moves near the home limit,
    # causing the stage to appear to stop early.
    # ------------------------------------------------------------------
    def _set_velocity(self):
        if self.device is None:
            return
        Convert = _clr_refs.get("Convert")
        if not Convert:
            return
        try:
            dev_s = self.velocity_um_s.get() * self.CONV_FACTOR  # mm/s
            vp = self.device.GetVelocityParams()
            vp.MinVelocity = Convert.ToDecimal(0.0)          # always start from rest
            vp.MaxVelocity = Convert.ToDecimal(float(dev_s))
            vp.Acceleration = Convert.ToDecimal(float(dev_s))  # equal ramp forward & backward
            self.device.SetVelocityParams(vp)
            self._log(
                f"Velocity set: {self.velocity_um_s.get():.1f} um/s  "
                f"(accel = {self.velocity_um_s.get():.1f} um/s\u00b2, symmetric)"
            )
        except Exception as exc:
            self._log(f"Set velocity failed: {exc}")

    def _jog(self, delta):
        if self.device is None:
            messagebox.showwarning("Warning", "Motor not connected")
            return
        um = (self._get_position_um() or 0.0) + delta
        threading.Thread(target=self._move_to_um, args=(um,), daemon=True).start()

    def _goto_abs(self):
        if self.device is None:
            messagebox.showwarning("Warning", "Motor not connected")
            return
        threading.Thread(target=self._move_to_um, args=(self.goto_pos_um.get(),), daemon=True).start()

    def _stop_motor(self):
        if self.device:
            try:
                self.device.Stop(5000)
            except Exception as exc:
                self._log(f"Stop error: {exc}")

    def _apply_integration_time(self):
        for key in self._enabled_spectrometer_keys(connected=True):
            self._configure_spectrometer(key)
        self._log("Integration times applied")

    def _take_dark_for_key(self, key):
        spec = self.spectrometers[key]
        if not spec.connected:
            messagebox.showwarning("Warning", f"{spec.label} not connected")
            return
        label = self.dark_labels.get(key)
        if label is not None:
            label.configure(text="taking...", text_color="#ffd166")
        threading.Thread(target=self._take_dark_worker, args=(key,), daemon=True).start()

    def _take_dark_worker(self, key):
        spec = self.spectrometers[key]
        try:
            self._configure_spectrometer(key)
            dark = spec.acquire()
            self.dark_spectra[key] = dark
            if key == "avantes":
                self.dark_spectrum = dark

            def done():
                label = self.dark_labels.get(key)
                if label is not None:
                    label.configure(text="dark OK", text_color="#00d26a")
                self._log(f"{spec.label} dark spectrum stored")

            self.after(0, done)
        except Exception as exc:
            error = str(exc)

            def failed(error=error):
                label = self.dark_labels.get(key)
                if label is not None:
                    label.configure(text="dark failed", text_color="red")
                self._log(f"{spec.label} dark acquisition failed: {error}")

            self.after(0, failed)

    def _take_dark(self):
        active_keys = self._enabled_spectrometer_keys(connected=True)
        if not active_keys:
            messagebox.showwarning("Warning", "No connected spectrometers")
            return
        captured = []
        try:
            for key in active_keys:
                spec = self.spectrometers[key]
                self._configure_spectrometer(key)
                dark = spec.acquire()
                self.dark_spectra[key] = dark
                if key == "avantes":
                    self.dark_spectrum = dark
                label = self.dark_labels.get(key)
                if label is not None:
                    label.configure(text="dark OK", text_color="#00d26a")
                captured.append(spec.label)
            if hasattr(self, "lbl_dark"):
                self.lbl_dark.configure(text=f"dark OK ({len(captured)})", text_color="#00d26a")
            self._log("Dark spectra stored: " + ", ".join(captured))
        except Exception as exc:
            self._log(f"Dark acquisition failed: {exc}")

    def _browse_spec_save_folder(self, key):
        directory = filedialog.askdirectory()
        if directory:
            self.spec_save_path[key].set(directory)

    def _spectrum_save_folder(self, key):
        folder = self.spec_save_path[key].get().strip()
        if not folder:
            folder = self.auto_save_path.get().strip()
        if not folder:
            folder = os.getcwd()
        os.makedirs(folder, exist_ok=True)
        return folder

    def _acquire_spectrum_for_save(self, key):
        """Acquire one spectrum under the per-spectrometer lock.

        Does NOT call _configure_spectrometer — callers are responsible for
        configuring once before entering an acquisition loop so the SDK is not
        reconfigured on every shot (which wastes time and can leave a pending
        measurement unread).
        """
        spec = self.spectrometers[key]
        if not spec.connected:
            raise RuntimeError(f"{spec.label} is not connected")
        with self.spec_locks[key]:
            intensity = np.asarray(spec.acquire(), dtype=float)
        wavelengths = np.asarray(spec.wavelengths_nm, dtype=float)
        dark = self.dark_spectra.get(key)
        if dark is None or len(dark) != len(intensity):
            dark_values = np.full_like(intensity, np.nan, dtype=float)
        else:
            dark_values = np.asarray(dark, dtype=float)
        self.latest_spectra[key] = (wavelengths, intensity)
        self.after(0, self._refresh_live_plot)
        return wavelengths, intensity, dark_values

    def _write_spectrum_txt(self, key, filename, wavelengths, intensity, dark_values, user_info=None):
        if user_info is None:
            info_box = self.spec_info_boxes.get(key)
            user_info = ""
            if info_box is not None:
                user_info = info_box.get("1.0", "end").strip()
        with open(filename, "w", encoding="utf-8") as handle:
            handle.write(f"Integration time: {float(self.spec_integration_ms[key].get()):.10f} ms\n")
            handle.write(f"Date: {datetime.now().isoformat(timespec='seconds')}\n")
            handle.write("Information:\n")
            handle.write(user_info + "\n")
            handle.write("---------------------------------\n")
            handle.write("wavelength\tIntensity\tDark\n")
            data = np.column_stack([wavelengths, intensity, dark_values])
            np.savetxt(handle, data, delimiter="\t", fmt="%.10f")

    def _get_spectrum_info_text(self, key):
        info_box = self.spec_info_boxes.get(key)
        if info_box is not None:
            return info_box.get("1.0", "end").strip()
        return ""

    def _save_current_spectrum(self, key):
        try:
            folder = self._spectrum_save_folder(key)
            self._configure_spectrometer(key)  # configure before single acquisition
            wavelengths, intensity, dark_values = self._acquire_spectrum_for_save(key)
            filename = os.path.join(folder, f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{key}_current.txt")
            self._write_spectrum_txt(key, filename, wavelengths, intensity, dark_values)
            self._log(f"Current spectrum saved: {os.path.basename(filename)}")
        except Exception as exc:
            self._log(f"Save current spectrum failed: {exc}")
            messagebox.showerror("Save spectrum", str(exc))

    def _start_continuous_save(self, key):
        if self.spec_save_running.get(key):
            self._log(f"{self.spectrometers[key].label} continuous save already running")
            return
        try:
            count = max(1, int(self.spec_save_count[key].get()))
        except Exception:
            count = 1
        self.spec_save_stop_events[key].clear()
        self.spec_save_running[key] = True
        self.spec_save_done[key].set("saved: 0")
        info_text = self._get_spectrum_info_text(key)
        threading.Thread(target=self._continuous_save_loop, args=(key, count, info_text), daemon=True).start()

    def _stop_continuous_save(self, key):
        self.spec_save_stop_events[key].set()
        self.spec_save_running[key] = False
        self._log(f"{self.spectrometers[key].label} continuous save stop requested")

    def _continuous_save_loop(self, key, count, info_text):
        spec = self.spectrometers[key]
        try:
            folder = self._spectrum_save_folder(key)

            # Configure the spectrometer ONCE before the loop.
            # Calling configure() on every shot costs ~2-5 ms and, more critically,
            # can trigger a new AVS_Measure() before the previous result is read.
            self._configure_spectrometer(key)
            int_time_s = max(0.001, float(self.spec_integration_ms[key].get()) / 1000.0)

            run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            summary_wavelengths = None
            summary_columns = []
            saved_count = 0

            for index in range(count):
                if self.spec_save_stop_events[key].is_set():
                    break

                # Acquire under lock — live loop will skip this key while
                # spec_save_running[key] is True, so no contention.
                with self.spec_locks[key]:
                    intensity = np.asarray(spec.acquire(), dtype=float)

                wavelengths = np.asarray(spec.wavelengths_nm, dtype=float)
                dark = self.dark_spectra.get(key)
                if dark is None or len(dark) != len(intensity):
                    dark_values = np.full_like(intensity, np.nan, dtype=float)
                else:
                    dark_values = np.asarray(dark, dtype=float)

                # Update live panel so the user can see what is being saved
                self.latest_spectra[key] = (wavelengths, intensity)
                self.after(0, self._refresh_live_plot)

                filename = os.path.join(
                    folder,
                    f"{run_ts}_{key}_continuous_{index + 1:04d}.txt",
                )
                self._write_spectrum_txt(
                    key, filename, wavelengths, intensity, dark_values,
                    user_info=info_text,
                )
                if summary_wavelengths is None:
                    summary_wavelengths = wavelengths
                summary_columns.extend([intensity, dark_values])
                saved_count += 1
                self.after(0, self.spec_save_done[key].set, f"saved: {saved_count}")
                # No extra sleep: spec.acquire() already blocks for one integration
                # period, so the loop naturally runs at the integration-time rate.

            if summary_wavelengths is not None and summary_columns:
                summary = np.column_stack([summary_wavelengths] + summary_columns)
                summary_file = os.path.join(folder, f"{run_ts}_{key}_continuous_all.txt")
                header = "wavelength" + "".join(
                    f"\tintensity{i}\tdark{i}" for i in range(1, saved_count + 1)
                )
                with open(summary_file, "w", encoding="utf-8") as handle:
                    handle.write(
                        f"Integration time: {float(self.spec_integration_ms[key].get()):.10f} ms\n"
                    )
                    handle.write(f"Date: {datetime.now().isoformat(timespec='seconds')}\n")
                    handle.write("Information:\n")
                    handle.write(info_text + "\n")
                    handle.write("---------------------------------\n")
                    handle.write(header + "\n")
                    np.savetxt(handle, summary, delimiter="\t", fmt="%.10f")
                self._log(f"{spec.label} summary saved: {os.path.basename(summary_file)}")
        except Exception as exc:
            self._log(f"{spec.label} continuous save failed: {exc}")
        finally:
            self.spec_save_running[key] = False
            # Live loop was skipping this key during save; now that the flag is
            # cleared it will resume automatically on its next iteration.
            self._log(f"{spec.label} continuous save finished ({saved_count} shots)")

    # ------------------------------------------------------------------
    # FIX 2: per-panel live toggle — VIS (Avantes) and NIR (Ocean) are
    # fully independent: separate state flags, separate threads, separate
    # buttons.  Clicking "Start Live" on one panel does NOT start the other.
    # ------------------------------------------------------------------
    def _toggle_live_panel(self, panel_key: str):
        """Toggle the live acquisition loop for a single panel."""
        if panel_key is None:
            return
        if not self.is_live_panels.get(panel_key, False):
            # --- start ---
            self.is_live_panels[panel_key] = True
            btn = self.panel_live_buttons.get(panel_key)
            if btn:
                btn.configure(text="Stop Live", fg_color="#8b1a1a")
            spec_keys = (self.live_panels[panel_key]["keys"]
                         if hasattr(self, "live_panels") else [])
            threading.Thread(
                target=self._live_loop_panel,
                args=(panel_key, spec_keys),
                daemon=True,
            ).start()
            self._log(f"Live started: {panel_key.upper()} panel")
        else:
            # --- stop ---
            self.is_live_panels[panel_key] = False
            btn = self.panel_live_buttons.get(panel_key)
            if btn:
                btn.configure(text="Start Live", fg_color="#1f6f2e")
            self._log(f"Live stopped: {panel_key.upper()} panel")

    def _live_loop_panel(self, panel_key: str, spec_keys: list):
        """Background thread: poll only the spectrometers that belong to this panel."""
        while self.is_live_panels.get(panel_key, False):
            if self.is_scanning:
                time.sleep(0.1)
                continue
            for key in spec_keys:
                raw = self._acquire_from_key(key)
                if raw is not None:
                    spec_obj = self.spectrometers[key]
                    self.latest_spectra[key] = (spec_obj.wavelengths_nm, raw)
            self.after(0, self._refresh_single_live_panel, panel_key)
            max_int = max(
                (float(self.spec_integration_ms[k].get()) for k in spec_keys),
                default=100.0,
            )
            time.sleep(max(0.05, max_int / 1000.0))

    def _acquire_from_key(self, key, position_um=None):
        spec = self.spectrometers[key]
        if not spec.connected:
            return None
        # Skip if another thread (continuous save) currently owns this spectrometer.
        # This prevents ERR_OPERATION_PENDING and keeps the save loop at full speed.
        if self.spec_save_running.get(key, False):
            return None
        try:
            with self.spec_locks[key]:
                raw = spec.acquire(position_um=position_um)
            dark = self.dark_spectra.get(key)
            if self.spec_use_dark_corr[key].get() and dark is not None and len(raw) == len(dark):
                raw = np.clip(raw - dark, 0, None)
            return raw
        except Exception as exc:
            self._log(f"{spec.label} acquire error: {exc}")
            return None

    def _acquire_combined(self, position_um=None):
        readings = {}
        for key in self._enabled_spectrometer_keys(connected=True):
            spec = self.spectrometers[key]
            raw = self._acquire_from_key(key, position_um=position_um)
            if raw is not None:
                readings[key] = (spec.wavelengths_nm, raw)
                self.latest_spectra[key] = (spec.wavelengths_nm, raw)
        if not readings:
            return None, None
        wavelengths, combined = combine_scaled_spectra(readings)
        return wavelengths, combined

    def _refresh_live_plot(self):
        """Called from scan thread via after() to update all panels after each step."""
        self._refresh_live_panels()

    def _refresh_single_live_panel(self, panel_key: str):
        """Redraw one specific live panel from self.latest_spectra."""
        panel = self.live_panels.get(panel_key)
        if panel is None:
            return
        _pk = panel["panel_key"]
        all_values = []
        wl_min = self._float_value(self.live_wl_min[_pk], 175.0 if _pk == "avantes" else 900.0)
        wl_max = self._float_value(self.live_wl_max[_pk], 1100.0 if _pk == "avantes" else 1700.0)
        for key in panel["keys"]:
            line    = panel["lines"][key]
            reading = self.latest_spectra.get(key)
            if reading is None:
                line.set_data([], [])
                continue
            wl, spec = reading
            try:
                mask = (wl >= wl_min) & (wl <= wl_max)
            except Exception:
                mask = np.ones(len(wl), dtype=bool)
            wl_c   = wl[mask]
            spec_c = spec[mask]
            line.set_data(wl_c, spec_c)
            if spec_c.size:
                all_values.append(spec_c)
        ax = panel["ax"]
        if wl_max <= wl_min:
            panel["stats"].configure(text="check lambda range")
            return
        ax.set_xlim(wl_min, wl_max)
        if all_values:
            merged = np.concatenate(all_values)
            panel["stats"].configure(text=f"max: {np.nanmax(merged):.0f}  mean: {np.nanmean(merged):.0f}")
        else:
            panel["stats"].configure(text="max: -  mean: -")
        ax.relim()
        ax.autoscale_view()
        ax.set_xlim(wl_min, wl_max)
        y_min = self._float_value(self.live_y_min[_pk], 0.0)
        y_max = self._float_value(self.live_y_max[_pk], 0.0)
        positive = all_values and all(np.nanmin(values) > 0 for values in all_values if values.size)
        use_log  = bool(self.live_log_scale[_pk].get() and positive)
        ax.set_yscale("log" if use_log else "linear")
        if y_max > y_min:
            lower = max(y_min, 1e-12) if use_log else y_min
            ax.set_ylim(lower, y_max)
        panel["canvas"].draw_idle()

    def _refresh_live_panels(self):
        """Redraw ALL live panels (called during scan steps)."""
        if not hasattr(self, "live_panels"):
            return
        for panel_key in self.live_panels:
            self._refresh_single_live_panel(panel_key)

    def _refresh_trace(self, *_):
        positions, wavelengths, matrix = self._get_display_matrix()
        if matrix is None:
            return
        try:
            mask = (wavelengths >= self.wl_min.get()) & (wavelengths <= self.wl_max.get())
        except Exception:
            mask = np.ones(len(wavelengths), dtype=bool)
        wl_c = wavelengths[mask]
        if wl_c.size == 0:
            self._log("Trace range has no wavelengths. Adjust lambda min/max.")
            return
        try:
            pos_mask = np.ones(len(positions), dtype=bool)
            pos_min  = self._float_value(self.pos_min, float(np.nanmin(positions)))
            pos_max  = self._float_value(self.pos_max, float(np.nanmax(positions)))
            if pos_max >= pos_min:
                pos_mask = (positions >= pos_min) & (positions <= pos_max)
        except Exception:
            pos_mask = np.ones(len(positions), dtype=bool)
        if not np.any(pos_mask):
            self._log("Trace range has no positions. Adjust x min/max.")
            return
        positions_c = positions[pos_mask]
        mat_c       = matrix[pos_mask][:, mask].astype(float, copy=True)
        finite = mat_c[np.isfinite(mat_c)]
        if self.normalize_trace.get() and finite.size:
            max_val = np.nanmax(finite)
            if max_val > 0:
                mat_c = mat_c / max_val
        if self.log_scale.get():
            mat_c = np.log1p(np.clip(mat_c, 0, None))
        x0, x1 = float(np.nanmin(positions_c)), float(np.nanmax(positions_c))
        y0, y1 = float(np.nanmin(wl_c)),        float(np.nanmax(wl_c))
        if x0 == x1: x0 -= 0.5; x1 += 0.5
        if y0 == y1: y0 -= 0.5; y1 += 0.5
        self.trace_fig.clear()
        self.trace_ax = self.trace_fig.add_axes([0.10, 0.13, 0.76, 0.80], facecolor="#1e1e1e")
        img = self.trace_ax.imshow(mat_c.T, aspect="auto", origin="lower", interpolation="nearest",
                                    extent=[x0, x1, y0, y1], cmap=self.colormap_var.get())
        cax = self.trace_fig.add_axes([0.89, 0.13, 0.025, 0.80])
        self._trace_cbar = self.trace_fig.colorbar(img, cax=cax)
        self._trace_cbar.ax.tick_params(colors="white")
        self.trace_ax.set_xlabel("Position (um)",   color="white", fontsize=12)
        self.trace_ax.set_ylabel("Wavelength (nm)", color="white", fontsize=12)
        self.trace_ax.tick_params(colors="white")
        for sp in self.trace_ax.spines.values():
            sp.set_edgecolor("#555")
        n    = len(positions_c)
        span = float(positions_c[-1] - positions_c[0]) if n > 1 else 0.0
        self.lbl_trace_stats.configure(text=f"Steps: {n}  |  dx: {span:.1f} um  |  {n}x{mask.sum()}")
        self.trace_canvas.draw_idle()

    def _start_scan(self):
        if self.is_scanning:
            return
        if self.device is None:
            messagebox.showwarning("Warning", "Motor not connected")
            return
        active_keys = self._enabled_spectrometer_keys(connected=True)
        if not active_keys:
            messagebox.showwarning("Warning", "No spectrometers connected.\nConnect at least one spectrometer.")
            return
        start = self.scan_start_um.get()
        end   = self.scan_end_um.get()
        step  = self.scan_step_um.get()
        if step <= 0:
            messagebox.showerror("Error", "Step size must be > 0")
            return
        n    = int(abs(end - start) / step) + 1
        sign = 1.0 if end >= start else -1.0
        positions = [start + sign * i * step for i in range(n)]
        self._clear_data(silent=True)
        self.is_scanning = True
        self.btn_start.configure(state="disabled")
        self.btn_pause.configure(state="normal")
        self.btn_stop.configure(state="normal")
        self.progressbar.set(0)
        self.lbl_progress.configure(text=f"0 / {n}  steps")
        self._log(f"Scan: {n} steps  [{start:.1f} -> {end:.1f} um,  d={step:.2f} um]")
        self._log(f"Active: {', '.join(active_keys)}  |  Settle: {self._settle_time_s()*1000:.0f} ms/step")
        threading.Thread(target=self._scan_thread, args=(positions, n, active_keys), daemon=True).start()

    def _scan_thread(self, positions, n_total, active_keys):
        start_um    = positions[0]
        save_folder = self.auto_save_path.get() or "."
        ts_run      = datetime.now().strftime("%Y%m%d_%H%M%S")
        multi       = self.multi_shot_en.get()
        n_shots     = max(1, self.n_shots.get()) if multi else 1

        try:
            for i, pos_um in enumerate(positions):
                if not self.pause_event.is_set():
                    self.after(0, lambda: self._log("Paused..."))
                    self.pause_event.wait()
                    self.after(0, lambda: self._log("Resumed"))
                if not self.is_scanning:
                    self.after(0, lambda: self._log("Aborted"))
                    break

                self.after(0, lambda p=pos_um, ii=i: self._log(f"Step {ii+1}/{n_total}: {p:+.2f} um"))
                if not self._move_to_um(pos_um):
                    self.is_scanning = False
                    self.after(0, lambda p=pos_um: self._log(f"Scan stopped: motor did not reach {p:+.2f} um"))
                    break
                time.sleep(self._settle_time_s())
                if not self.is_scanning:
                    break

                step_label  = f"step{i+1:04d}_pos{pos_um:+.2f}um"
                step_spectra = {}

                for key in active_keys:
                    spec_obj = self.spectrometers[key]
                    if multi:
                        shots_list = []
                        for _ in range(n_shots):
                            if not self.is_scanning:
                                break
                            raw = self._acquire_from_key(key, position_um=pos_um)
                            if raw is not None:
                                shots_list.append(raw)
                                self.current_wavelengths = spec_obj.wavelengths_nm
                                self.current_spectrum    = raw
                                self.latest_spectra[key] = (spec_obj.wavelengths_nm, raw)
                                self.after(0, self._refresh_live_plot)
                        if not shots_list:
                            continue
                        shots_arr = np.array(shots_list)
                        mean_spec = shots_arr.mean(axis=0)
                        if self.shots_save_txt.get():
                            self._save_step_txt(save_folder, ts_run, key, step_label, pos_um, spec_obj.wavelengths_nm, shots_arr)
                        if self.shots_save_json.get():
                            self._save_step_json(save_folder, ts_run, key, step_label, pos_um, spec_obj.wavelengths_nm, shots_arr)
                        step_spectra[key] = (spec_obj.wavelengths_nm, mean_spec)
                    else:
                        raw = self._acquire_from_key(key, position_um=pos_um)
                        if raw is None:
                            continue
                        step_spectra[key] = (spec_obj.wavelengths_nm, raw)
                        self.latest_spectra[key]  = (spec_obj.wavelengths_nm, raw)
                        self.current_wavelengths  = spec_obj.wavelengths_nm
                        self.current_spectrum     = raw

                if not step_spectra:
                    continue

                for key, (wl, sp) in step_spectra.items():
                    data = self.scan_data[key]
                    data["positions"].append(pos_um)
                    data["matrix"].append(sp.copy())
                    data["wavelengths"] = wl

                combined_wl, combined_sp = combine_scaled_spectra(step_spectra)
                if combined_sp is not None and len(combined_sp):
                    self.scan_positions_um.append(pos_um)
                    self.scan_matrix.append(combined_sp)
                    self.combined_wavelengths = combined_wl
                    self.current_wavelengths  = combined_wl
                    self.current_spectrum     = combined_sp

                frac = (i + 1) / n_total
                self.after(0, self.progressbar.set, frac)
                self.after(0, self.lbl_progress.configure, {"text": f"{i+1} / {n_total}  steps"})
                self.after(0, self._refresh_live_plot)
                self.after(0, self._refresh_trace)

        except Exception as exc:
            self.after(0, lambda: self._log(f"Scan error: {exc}"))
        finally:
            if self.return_to_start.get() and self.is_scanning:
                self.after(0, lambda: self._log(f"Returning to {start_um:+.2f} um..."))
                self._move_to_um(start_um)
            if self.auto_save.get() and self._has_scan_data():
                self.after(0, self._auto_save_txt_matrices)
            self.is_scanning = False
            self.pause_event.set()
            def _done():
                self.btn_start.configure(state="normal")
                self.btn_pause.configure(state="disabled", text="\u23f8  Pause")
                self.btn_stop.configure(state="disabled")
                self.progressbar.set(1 if self._has_scan_data() else 0)
                self._log(f"Scan complete — {len(self.scan_positions_um)} steps")
            self.after(0, _done)

    def _toggle_pause(self):
        if self.scan_paused:
            self.scan_paused = False
            self.pause_event.set()
            self.btn_pause.configure(text="\u23f8  Pause")
        else:
            self.scan_paused = True
            self.pause_event.clear()
            self.btn_pause.configure(text="\u25b6  Resume")

    def _stop_scan(self):
        self.is_scanning = False
        self.pause_event.set()
        self._stop_motor()
        self._log("Stop requested")

    def _save_step_txt(self, folder, ts_run, key, step_label, position_um, wavelengths, shots_arr):
        try:
            os.makedirs(folder, exist_ok=True)
            filename = os.path.join(folder, f"{ts_run}_{key}_{step_label}.txt")
            matrix   = np.column_stack([wavelengths, shots_arr.T])
            header   = "wavelength_nm," + ",".join(f"shot_{index + 1}" for index in range(shots_arr.shape[0]))
            np.savetxt(filename, matrix, delimiter="\t", header=header.replace(",", "\t"), comments="", fmt="%.10f")
            self._log(f"  TXT saved: {os.path.basename(filename)}")
        except Exception as exc:
            self._log(f"  TXT save error: {exc}")

    def _save_step_json(self, folder, ts_run, key, step_label, position_um, wavelengths, shots_arr):
        try:
            os.makedirs(folder, exist_ok=True)
            filename = os.path.join(folder, f"{ts_run}_{key}_{step_label}.json")
            payload  = {
                "spectrometer":  key,
                "position_um":   round(float(position_um), 10),
                "wavelengths_nm": np.round(np.asarray(wavelengths, dtype=float), 10).tolist(),
                "shots":          np.round(np.asarray(shots_arr,   dtype=float), 10).tolist(),
            }
            with open(filename, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
            self._log(f"  JSON saved: {os.path.basename(filename)}")
        except Exception as exc:
            self._log(f"  JSON save error: {exc}")

    def _reset_scan_containers(self):
        self.scan_positions_um    = []
        self.scan_matrix          = []
        self.combined_wavelengths = None
        self.scan_data            = {
            key: {"positions": [], "matrix": [], "wavelengths": None}
            for key in self.spectrometer_order
        }

    def _has_scan_data(self):
        if self.scan_matrix:
            return True
        return any(self.scan_data[key]["matrix"] for key in self.spectrometer_order)

    def _get_display_matrix(self):
        source_key = self._source_to_key()
        if source_key == "combined":
            if not self.scan_matrix or self.combined_wavelengths is None:
                return None, None, None
            return (np.asarray(self.scan_positions_um, dtype=float),
                    np.asarray(self.combined_wavelengths, dtype=float),
                    np.asarray(self.scan_matrix, dtype=float))
        data = self.scan_data[source_key]
        if not data["matrix"] or data["wavelengths"] is None:
            return None, None, None
        return (np.asarray(data["positions"],   dtype=float),
                np.asarray(data["wavelengths"], dtype=float),
                np.asarray(data["matrix"],      dtype=float))

    def _auto_save_txt_matrices(self):
        folder    = self.auto_save_path.get() or "."
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        try:
            saved = self._save_all_matrix_txt(folder, timestamp)
            self._log(f"Auto-saved {len(saved)} matrix TXT file(s) to {folder}")
        except Exception as exc:
            self._log(f"Auto-save failed: {exc}")

    def _save_all_matrix_txt(self, folder, timestamp):
        os.makedirs(folder, exist_ok=True)
        saved   = []
        outputs = [
            ("avantes",  "Avantes_scan"),
            ("nirquest", "Ocean_scan"),
            ("uv",       "Ocean_UV_scan"),
        ]
        for key, label in outputs:
            data = self.scan_data[key]
            if not data["matrix"] or data["wavelengths"] is None:
                self._log(f"Skip {label}: no data")
                continue
            filename = os.path.join(folder, f"{timestamp}_{label}.txt")
            save_matrix_txt(filename, data["positions"], data["wavelengths"], data["matrix"])
            saved.append(filename)
        if self.scan_matrix and self.combined_wavelengths is not None:
            filename = os.path.join(folder, f"{timestamp}_Combined_scan.txt")
            save_matrix_txt(filename, self.scan_positions_um, self.combined_wavelengths, self.scan_matrix)
            saved.append(filename)
        if not saved:
            raise RuntimeError("No scan matrices were available to save.")
        return saved

    def _manual_save(self, fmt):
        if fmt != "txt":
            messagebox.showinfo("Save", "Matrix export is TXT-only in this build.")
            return
        if not self._has_scan_data():
            messagebox.showinfo("No data", "No scan data to save.")
            return
        folder = filedialog.askdirectory()
        if not folder:
            return
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        try:
            saved = self._save_all_matrix_txt(folder, timestamp)
            self._log("Saved: " + ", ".join(os.path.basename(p) for p in saved))
        except Exception as exc:
            self._log(f"Save failed: {exc}")
            messagebox.showerror("Save", str(exc))

    def _available_export_matrices(self):
        exports = []
        data = self.scan_data.get("avantes", {})
        if data.get("matrix") and data.get("wavelengths") is not None:
            exports.append((
                "Avantes",
                np.asarray(data["positions"],   dtype=float),
                np.asarray(data["wavelengths"], dtype=float),
                np.asarray(data["matrix"],      dtype=float),
            ))
        data = self.scan_data.get("nirquest", {})
        if data.get("matrix") and data.get("wavelengths") is not None:
            exports.append((
                "Ocean",
                np.asarray(data["positions"],   dtype=float),
                np.asarray(data["wavelengths"], dtype=float),
                np.asarray(data["matrix"],      dtype=float),
            ))
        if self.scan_matrix and self.combined_wavelengths is not None:
            exports.append((
                "Combined",
                np.asarray(self.scan_positions_um,    dtype=float),
                np.asarray(self.combined_wavelengths, dtype=float),
                np.asarray(self.scan_matrix,          dtype=float),
            ))
        return exports

    def _save_png_matrix(self, filename, label, positions, wavelengths, matrix):
        import matplotlib.pyplot as plt

        mask = (wavelengths >= self.wl_min.get()) & (wavelengths <= self.wl_max.get())
        if not np.any(mask):
            self._log(f"PNG skipped {label}: no wavelengths in range")
            return False
        wl_cut  = wavelengths[mask]
        mat_cut = matrix[:, mask].astype(float, copy=True)
        finite  = mat_cut[np.isfinite(mat_cut)]
        if self.normalize_trace.get() and finite.size:
            max_val = np.nanmax(finite)
            if max_val > 0:
                mat_cut = mat_cut / max_val
        if self.log_scale.get():
            mat_cut = np.log1p(np.clip(mat_cut, 0, None))
        x0, x1 = float(np.nanmin(positions)), float(np.nanmax(positions))
        y0, y1 = float(np.nanmin(wl_cut)),    float(np.nanmax(wl_cut))
        if x0 == x1: x0 -= 0.5; x1 += 0.5
        if y0 == y1: y0 -= 0.5; y1 += 0.5
        fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
        img = ax.imshow(
            mat_cut.T,
            aspect="auto",
            origin="lower",
            interpolation="nearest",
            extent=[x0, x1, y0, y1],
            cmap=self.colormap_var.get(),
        )
        fig.colorbar(img, ax=ax, label="Intensity (arb. u.)")
        ax.set_xlabel("Position (um)",   fontsize=13)
        ax.set_ylabel("Wavelength (nm)", fontsize=13)
        ax.set_title(f"{label} Spatial Spectrum - {len(positions)} steps", fontsize=14)
        fig.tight_layout()
        fig.savefig(filename, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return True

    def _export_png(self):
        exports = self._available_export_matrices()
        if not exports:
            messagebox.showinfo("No data", "No scan data.")
            return
        filename = filedialog.asksaveasfilename(
            defaultextension=".png", filetypes=[("PNG", "*.png")],
            initialfile=f"spatial_scan_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
        if not filename:
            return
        try:
            base, _ext = os.path.splitext(filename)
            saved = []
            for label, positions, wavelengths, matrix in exports:
                out = f"{base}_{label}.png"
                if self._save_png_matrix(out, label, positions, wavelengths, matrix):
                    saved.append(out)
            if saved:
                self._log("PNG exported: " + ", ".join(os.path.basename(p) for p in saved))
            else:
                messagebox.showinfo("No data", "No wavelengths in range.")
        except Exception as exc:
            self._log(f"PNG export failed: {exc}")

    def _browse_save_folder(self):
        directory = filedialog.askdirectory()
        if directory:
            self.auto_save_path.set(directory)

    def _clear_data(self, silent=False):
        self._reset_scan_containers()
        if hasattr(self, "trace_ax"):
            self.trace_fig.clear()
            self.trace_ax = self.trace_fig.add_axes([0.10, 0.13, 0.76, 0.80], facecolor="#1e1e1e")
            self.trace_ax.set_xlabel("Position (um)",   color="white", fontsize=12)
            self.trace_ax.set_ylabel("Wavelength (nm)", color="white", fontsize=12)
            self.trace_ax.tick_params(colors="white")
            self._trace_cbar = None
            self.trace_canvas.draw_idle()
            self.lbl_trace_stats.configure(text="Steps: 0  |  dx: -")
        if not silent:
            self._log("Scan data cleared")

    def on_closing(self):
        self.is_scanning = False
        # Stop all per-panel live loops
        for k in self.is_live_panels:
            self.is_live_panels[k] = False
        self.pause_event.set()
        if self.device:
            try:
                self.device.StopPolling()
                self.device.Disconnect()
            except Exception:
                pass
        for key in self.spectrometer_order:
            try:
                self.spectrometers[key].disconnect()
            except Exception:
                pass
        self.destroy()


if __name__ == "__main__":
    app = FROGScanGUI()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()
