"""
Hyperspectral Scan Viewer  -  VIS (.RWD8) + IR (.txt)
Interactive GUI with all smoothing and interpolation controls.

Controls
--------
  Detector view   : VIS only | IR only | Combined
  Smooth lambda   : None / Savitzky-Golay / Gaussian / Uniform
  Smooth position : Gaussian sigma along the scan direction
  Interpolation   : grid density + kind (linear / cubic / nearest)
  VIS/IR junction : wavelength where the two detectors are stitched
  Baseline        : None / subtract row-min / subtract 5th-percentile column
  Colormap        : inferno / plasma / viridis / magma / hot / RdBu_r
  Colour clip     : low / high percentile cutoffs
  Plot style      : 2-D heatmap | contour fill | 3-D surface
  Save            : PNG at 200 dpi  |  smoothed CSV
"""

import os, struct, sys
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter, uniform_filter1d
from scipy.signal import savgol_filter

# ─── Data paths & constants ──────────────────────────────────────────────────
DATA_DIR   = r"C:\Users\azizi\Desktop\projects\05-05-2026\1.5bar\stage1\scan2"
N_FILES    = 94
STEP_UM    = 200          # motor step in µm

N_VIS_PIX      = 1565
VIS_WL_OFFSET  = 488
VIS_INT_OFFSET = VIS_WL_OFFSET + N_VIS_PIX * 4
# ─────────────────────────────────────────────────────────────────────────────


# ══════════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def _read_rwd8(path):
    with open(path, "rb") as f:
        raw = f.read()
    wl    = np.array(struct.unpack_from(f"<{N_VIS_PIX}f", raw, VIS_WL_OFFSET))
    inten = np.array(struct.unpack_from(f"<{N_VIS_PIX}f", raw, VIS_INT_OFFSET))
    return wl, inten

def _read_ir_txt(path):
    arr   = np.loadtxt(path)
    return arr[:, 0], arr[:, 1]


def load_all(data_dir, n_files, step_um):
    vis_wl = ir_wl = None
    vis_rows, ir_rows, ir_missing = [], [], []

    for i in range(1, n_files + 1):
        wl_v, int_v = _read_rwd8(os.path.join(data_dir, f"{i}.RWD8"))
        if vis_wl is None:
            vis_wl = wl_v
        vis_rows.append(int_v)

        txt = os.path.join(data_dir, f"{i}.txt")
        if os.path.getsize(txt) == 0:
            ir_rows.append(None)
            ir_missing.append(i - 1)
        else:
            wl_ir, int_ir = _read_ir_txt(txt)
            if ir_wl is None:
                ir_wl = wl_ir
            ir_rows.append(int_ir)

    n_ir = len(ir_wl)
    ir_arr = [r if r is not None else np.full(n_ir, np.nan) for r in ir_rows]
    ir_mat = np.array(ir_arr, dtype=float)

    # Interpolate missing IR rows (along position)
    for col in range(n_ir):
        col_data = ir_mat[:, col]
        valid    = np.where(~np.isnan(col_data))[0]
        if len(valid) >= 2:
            f = interp1d(valid, col_data[valid], kind="linear",
                         bounds_error=False,
                         fill_value=(col_data[valid[0]], col_data[valid[-1]]))
            ir_mat[:, col] = f(np.arange(n_files))

    positions = np.arange(1, n_files + 1) * step_um
    return positions, vis_wl, np.array(vis_rows), ir_wl, ir_mat


# ══════════════════════════════════════════════════════════════════════════════
#  PROCESSING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def build_grid(vis_wl, vis_mat, ir_wl, ir_mat,
               split_nm, n_grid, interp_kind):
    """Merge VIS + IR onto a uniform wavelength grid."""
    vis_mask = vis_wl <= split_nm
    ir_mask  = ir_wl  >= split_nm
    wl_raw   = np.concatenate([vis_wl[vis_mask], ir_wl[ir_mask]])
    int_raw  = np.hstack([vis_mat[:, vis_mask], ir_mat[:, ir_mask]])

    wl_grid = np.linspace(wl_raw[0], wl_raw[-1], n_grid)
    n_pos   = vis_mat.shape[0]
    out     = np.zeros((n_pos, n_grid), dtype=float)

    for i in range(n_pos):
        f       = interp1d(wl_raw, int_raw[i], kind=interp_kind,
                           bounds_error=False, fill_value=0.0)
        out[i]  = f(wl_grid)
    return wl_grid, out


def build_vis_grid(vis_wl, vis_mat, n_grid, interp_kind):
    wl_grid = np.linspace(vis_wl[0], vis_wl[-1], n_grid)
    out = np.zeros((vis_mat.shape[0], n_grid))
    for i, row in enumerate(vis_mat):
        out[i] = interp1d(vis_wl, row, kind=interp_kind,
                          bounds_error=False, fill_value=0.0)(wl_grid)
    return wl_grid, out


def build_ir_grid(ir_wl, ir_mat, n_grid, interp_kind):
    wl_grid = np.linspace(ir_wl[0], ir_wl[-1], n_grid)
    out = np.zeros((ir_mat.shape[0], n_grid))
    for i, row in enumerate(ir_mat):
        out[i] = interp1d(ir_wl, row, kind=interp_kind,
                          bounds_error=False, fill_value=0.0)(wl_grid)
    return wl_grid, out


def baseline_correct(mat, mode):
    m = mat.copy()
    if mode == "row min":
        m -= m.min(axis=1, keepdims=True)
    elif mode == "col 5th pct":
        pct = np.percentile(m, 5, axis=0, keepdims=True)
        m  -= pct
    return m


def smooth_wavelength(mat, method, sg_window, sg_order, gauss_sigma, unif_width):
    """Apply smoothing along wavelength axis (axis=1)."""
    if method == "None":
        return mat.copy()
    if method == "Savitzky-Golay":
        w = int(sg_window) | 1          # ensure odd
        w = max(w, sg_order + 2 | 1)   # window > order
        return savgol_filter(mat, window_length=w, polyorder=int(sg_order),
                             axis=1, mode="mirror")
    if method == "Gaussian":
        return gaussian_filter(mat, sigma=[0, gauss_sigma])
    if method == "Uniform":
        return uniform_filter1d(mat, size=max(1, int(unif_width)), axis=1)
    return mat.copy()


def smooth_position(mat, sigma):
    if sigma <= 0:
        return mat
    return gaussian_filter(mat, sigma=[sigma, 0])


def clip_percentile(mat, lo_pct, hi_pct):
    lo = np.percentile(mat, lo_pct)
    hi = np.percentile(mat, hi_pct)
    return np.clip(mat, lo, hi), lo, hi


# ══════════════════════════════════════════════════════════════════════════════
#  GUI APPLICATION
# ══════════════════════════════════════════════════════════════════════════════

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Hyperspectral Viewer  |  1.5 bar | Stage 1 | Scan 2")
        self.state("zoomed")

        # ── load data ───────────────────────────────────────────────────────
        self._status("Loading data ...")
        self.update()
        self.positions, self.vis_wl, self.vis_mat, self.ir_wl, self.ir_mat = \
            load_all(DATA_DIR, N_FILES, STEP_UM)
        self.pos_mm = self.positions / 1000.0   # µm -> mm

        # ── state variables ─────────────────────────────────────────────────
        self.v_detector   = tk.StringVar(value="Combined")
        self.v_smooth_wl  = tk.StringVar(value="Savitzky-Golay")
        self.v_sg_window  = tk.DoubleVar(value=31)
        self.v_sg_order   = tk.DoubleVar(value=3)
        self.v_gauss_wl   = tk.DoubleVar(value=3)
        self.v_unif_wl    = tk.DoubleVar(value=15)
        self.v_sigma_pos  = tk.DoubleVar(value=1.0)
        self.v_n_grid     = tk.DoubleVar(value=1000)
        self.v_interp     = tk.StringVar(value="linear")
        self.v_split      = tk.DoubleVar(value=980)
        self.v_baseline   = tk.StringVar(value="None")
        self.v_cmap       = tk.StringVar(value="inferno")
        self.v_clip_lo    = tk.DoubleVar(value=0)
        self.v_clip_hi    = tk.DoubleVar(value=100)
        self.v_plotstyle  = tk.StringVar(value="2D heatmap")

        # ── layout ──────────────────────────────────────────────────────────
        self._build_ui()
        self._update_plot()

    # ─── UI construction ────────────────────────────────────────────────────

    def _build_ui(self):
        # Main panes: left control panel | right plot
        paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True)

        ctrl = ttk.Frame(paned, width=300)
        paned.add(ctrl, weight=0)

        plot_frame = ttk.Frame(paned)
        paned.add(plot_frame, weight=1)

        self._build_controls(ctrl)
        self._build_canvas(plot_frame)

        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(self, textvariable=self.status_var, relief=tk.SUNKEN,
                  anchor=tk.W).pack(side=tk.BOTTOM, fill=tk.X)

    def _section(self, parent, text):
        f = ttk.LabelFrame(parent, text=text, padding=6)
        f.pack(fill=tk.X, padx=6, pady=4)
        return f

    def _slider(self, parent, label, var, from_, to, resolution=1,
                row=0, update=True):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky=tk.W)
        val_lbl = ttk.Label(parent, width=6, anchor=tk.E)
        val_lbl.grid(row=row, column=2, sticky=tk.E)

        def _on(v):
            val_lbl.config(text=f"{float(v):.4g}")
            if update:
                self._schedule_update()

        s = ttk.Scale(parent, variable=var, from_=from_, to=to,
                      orient=tk.HORIZONTAL, command=_on)
        s.grid(row=row, column=1, sticky=tk.EW, padx=4)
        parent.columnconfigure(1, weight=1)
        val_lbl.config(text=f"{var.get():.4g}")
        return s

    def _radio_row(self, parent, label, var, options, row=0):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky=tk.W)
        rf = ttk.Frame(parent)
        rf.grid(row=row, column=1, columnspan=2, sticky=tk.W)
        for opt in options:
            ttk.Radiobutton(rf, text=opt, variable=var, value=opt,
                            command=self._schedule_update).pack(side=tk.LEFT)

    def _build_controls(self, parent):
        # Scrollable control area
        canvas = tk.Canvas(parent, highlightthickness=0)
        vsb    = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        inner = ttk.Frame(canvas)
        win_id = canvas.create_window((0, 0), window=inner, anchor=tk.NW)

        def _resize(e):
            canvas.configure(scrollregion=canvas.bbox("all"))
            canvas.itemconfig(win_id, width=e.width)
        inner.bind("<Configure>", _resize)
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(win_id, width=e.width))

        # Mouse-wheel scrolling
        def _wheel(e):
            canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")
        canvas.bind_all("<MouseWheel>", _wheel)

        # ── Detector ────────────────────────────────────────────────────────
        sec = self._section(inner, "Detector")
        self._radio_row(sec, "View", self.v_detector,
                        ["VIS only", "IR only", "Combined"])

        # ── Wavelength smoothing ─────────────────────────────────────────────
        sec = self._section(inner, "Smooth - Wavelength direction")
        self._radio_row(sec, "Method", self.v_smooth_wl,
                        ["None", "Savitzky-Golay", "Gaussian", "Uniform"], row=0)
        self._slider(sec, "SG window",  self.v_sg_window,  3,  201, 2, row=1)
        self._slider(sec, "SG order",   self.v_sg_order,   1,    7, 1, row=2)
        self._slider(sec, "Gauss sigma",self.v_gauss_wl,   0,   30, 0.5, row=3)
        self._slider(sec, "Unif width", self.v_unif_wl,    3,  101, 2, row=4)

        # ── Position smoothing ───────────────────────────────────────────────
        sec = self._section(inner, "Smooth - Position direction")
        self._slider(sec, "Gauss sigma (steps)", self.v_sigma_pos, 0, 10, 0.25)

        # ── Interpolation ────────────────────────────────────────────────────
        sec = self._section(inner, "Interpolation")
        self._slider(sec, "Grid points", self.v_n_grid, 200, 3000, 50, row=0)
        self._radio_row(sec, "Kind", self.v_interp,
                        ["linear", "cubic", "nearest"], row=1)

        # ── VIS / IR junction ────────────────────────────────────────────────
        sec = self._section(inner, "VIS / IR junction (nm)")
        self._slider(sec, "Split at", self.v_split, 900, 1100, 5)

        # ── Baseline correction ──────────────────────────────────────────────
        sec = self._section(inner, "Baseline correction")
        self._radio_row(sec, "Mode", self.v_baseline,
                        ["None", "row min", "col 5th pct"])

        # ── Display ──────────────────────────────────────────────────────────
        sec = self._section(inner, "Display")
        self._radio_row(sec, "Colormap", self.v_cmap,
                        ["inferno", "plasma", "viridis", "magma", "hot", "RdBu_r"],
                        row=0)
        self._slider(sec, "Clip low %",  self.v_clip_lo,  0, 10, 0.5, row=1)
        self._slider(sec, "Clip high %", self.v_clip_hi, 90, 100, 0.5, row=2)
        self._radio_row(sec, "Style", self.v_plotstyle,
                        ["2D heatmap", "Contour", "3D surface"], row=3)

        # ── Buttons ──────────────────────────────────────────────────────────
        sec = self._section(inner, "Export")
        ttk.Button(sec, text="Save PNG (200 dpi)",
                   command=self._save_png).pack(fill=tk.X, pady=2)
        ttk.Button(sec, text="Save smoothed CSV",
                   command=self._save_csv).pack(fill=tk.X, pady=2)
        ttk.Button(sec, text="Refresh plot",
                   command=self._update_plot).pack(fill=tk.X, pady=2)

    def _build_canvas(self, parent):
        self.fig  = plt.Figure(figsize=(10, 6), dpi=100)
        self.ax   = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas, parent)
        toolbar.update()

    # ─── Update logic ────────────────────────────────────────────────────────

    _update_pending = False

    def _schedule_update(self, *_):
        if not self._update_pending:
            self._update_pending = True
            self.after(80, self._do_update)

    def _do_update(self):
        self._update_pending = False
        self._update_plot()

    def _status(self, msg):
        if hasattr(self, "status_var"):
            self.status_var.set(msg)
            self.update_idletasks()
        else:
            print(msg)

    def _compute(self):
        """Run the full processing pipeline and return (wl_grid, smoothed)."""
        det      = self.v_detector.get()
        n_grid   = max(200, int(self.v_n_grid.get()))
        interp_k = self.v_interp.get()
        split    = self.v_split.get()

        if det == "VIS only":
            wl_grid, mat = build_vis_grid(self.vis_wl, self.vis_mat, n_grid, interp_k)
        elif det == "IR only":
            wl_grid, mat = build_ir_grid(self.ir_wl, self.ir_mat, n_grid, interp_k)
        else:
            wl_grid, mat = build_grid(self.vis_wl, self.vis_mat,
                                      self.ir_wl,  self.ir_mat,
                                      split, n_grid, interp_k)

        mat = baseline_correct(mat, self.v_baseline.get())

        mat = smooth_wavelength(
            mat,
            self.v_smooth_wl.get(),
            self.v_sg_window.get(),
            self.v_sg_order.get(),
            self.v_gauss_wl.get(),
            self.v_unif_wl.get()
        )

        mat = smooth_position(mat, self.v_sigma_pos.get())

        lo = self.v_clip_lo.get()
        hi = self.v_clip_hi.get()
        mat_clipped, vmin, vmax = clip_percentile(mat, lo, hi)

        self._last_wl  = wl_grid
        self._last_mat = mat           # unclipped, for CSV export
        return wl_grid, mat_clipped, vmin, vmax

    def _update_plot(self):
        self._status("Computing ...")
        try:
            wl_grid, mat, vmin, vmax = self._compute()
        except Exception as e:
            messagebox.showerror("Error", str(e))
            self._status("Error - see dialog")
            return

        style  = self.v_plotstyle.get()
        cmap   = self.v_cmap.get()
        pos_mm = self.pos_mm

        self.fig.clear()

        if style == "3D surface":
            ax = self.fig.add_subplot(111, projection="3d")
            wl_step  = max(1, len(wl_grid)  // 250)
            pos_step = max(1, len(pos_mm)   // 94)
            WL, POS  = np.meshgrid(wl_grid[::wl_step], pos_mm[::pos_step])
            mat_sub  = mat[::pos_step, ::wl_step]
            surf = ax.plot_surface(WL, POS, mat_sub, cmap=cmap,
                                   linewidth=0, antialiased=True,
                                   vmin=vmin, vmax=vmax)
            self.fig.colorbar(surf, ax=ax, shrink=0.5, pad=0.08,
                              label="Intensity (counts)")
            ax.set_xlabel("Wavelength (nm)", labelpad=8)
            ax.set_ylabel("Position (mm)",   labelpad=8)
            ax.set_zlabel("Intensity",        labelpad=6)
            ax.view_init(elev=30, azim=-55)

        elif style == "Contour":
            ax = self.fig.add_subplot(111)
            WL, POS = np.meshgrid(wl_grid, pos_mm)
            n_levels = 40
            cf = ax.contourf(WL, POS, mat, levels=n_levels,
                             cmap=cmap, vmin=vmin, vmax=vmax)
            ct = ax.contour(WL, POS, mat, levels=n_levels // 4,
                            colors="k", linewidths=0.3, alpha=0.4)
            self.fig.colorbar(cf, ax=ax, pad=0.01, label="Intensity (counts)")
            ax.set_xlabel("Wavelength (nm)", fontsize=11)
            ax.set_ylabel("Position (mm)",   fontsize=11)

        else:  # 2D heatmap (default)
            ax = self.fig.add_subplot(111)
            im = ax.pcolormesh(wl_grid, pos_mm, mat, cmap=cmap,
                               shading="auto", vmin=vmin, vmax=vmax)
            self.fig.colorbar(im, ax=ax, pad=0.01, label="Intensity (counts)")
            ax.set_xlabel("Wavelength (nm)", fontsize=11)
            ax.set_ylabel("Position (mm)",   fontsize=11)

            # Junction marker for combined view
            if self.v_detector.get() == "Combined":
                ax.axvline(self.v_split.get(), color="white", lw=0.8,
                           ls="--", alpha=0.7)

        det   = self.v_detector.get()
        meth  = self.v_smooth_wl.get()
        title = (f"{det}  |  smooth-wl: {meth}  "
                 f"sigma-pos: {self.v_sigma_pos.get():.1f}  "
                 f"|  {int(self.v_n_grid.get())} pts  "
                 f"|  baseline: {self.v_baseline.get()}")
        self.fig.suptitle(title, fontsize=10, y=1.0)

        self.fig.tight_layout()
        self.canvas.draw()
        self._status(f"Done  |  wl: {wl_grid[0]:.0f}-{wl_grid[-1]:.0f} nm  "
                     f"|  {mat.shape[0]} pos x {mat.shape[1]} pts  "
                     f"|  intensity {vmin:.0f}-{vmax:.0f}")

    # ─── Export ──────────────────────────────────────────────────────────────

    def _save_png(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("All", "*.*")],
            initialdir=DATA_DIR,
            initialfile="spectrum_export.png"
        )
        if path:
            self.fig.savefig(path, dpi=200, bbox_inches="tight")
            self._status(f"Saved -> {path}")

    def _save_csv(self):
        if not hasattr(self, "_last_wl"):
            messagebox.showinfo("Info", "Generate a plot first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv"), ("All", "*.*")],
            initialdir=DATA_DIR,
            initialfile="spectrum_smoothed.csv"
        )
        if not path:
            return
        wl  = self._last_wl
        mat = self._last_mat
        # Header row: position labels
        header = "wavelength_nm," + ",".join(
            f"pos_{p:.0f}um" for p in self.positions
        )
        # Rows = wavelength index; columns = positions
        data = np.column_stack([wl, mat.T])
        np.savetxt(path, data, delimiter=",", header=header, comments="")
        self._status(f"CSV saved -> {path}")


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = App()
    app.mainloop()
