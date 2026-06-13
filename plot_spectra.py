import os
import struct
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter, uniform_filter1d
from scipy.signal import savgol_filter
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# =============================================================================
# SETTINGS  —  edit everything in this block
# =============================================================================

DATA_DIR  = r"C:\Users\azizi\Desktop\projects\05-05-2026\1.5bar\stage1\scan2"
N_FILES   = 94
STEP_UM   = 200   # motor step size in micrometres

# --- Detector selection ------------------------------------------------------
# "VIS"      : 200–1100 nm  (.RWD8 files only)
# "IR"       : 898–2527 nm  (.txt  files only)
# "combined" : both stitched at VIS_IR_SPLIT_NM
DETECTOR = "combined"

# Wavelength where VIS ends and IR begins (nm), used only when DETECTOR="combined"
VIS_IR_SPLIT_NM = 980

# --- Interpolation -----------------------------------------------------------
# Number of evenly-spaced wavelength points in the output grid
N_GRID = 1200

# Interpolation method along wavelength axis for each scan:
# "linear" | "cubic" | "nearest"
INTERP_KIND = "linear"

# --- Baseline correction -----------------------------------------------------
# "none"        : no correction
# "row_min"     : subtract the minimum of each scan row
# "col_pct5"    : subtract the 5th-percentile across scans per wavelength bin
BASELINE = "none"

# --- Smoothing — wavelength direction ----------------------------------------
# "none"  : skip
# "sg"    : Savitzky-Golay  (preserves peak shapes best)
# "gauss" : Gaussian blur
# "unif"  : uniform (box) average
SMOOTH_WL_METHOD = "sg"

SG_WINDOW  = 31    # Savitzky-Golay window length (odd integer, >= SG_ORDER+2)
SG_ORDER   = 3     # Savitzky-Golay polynomial order
GAUSS_SIGMA_WL = 3 # Gaussian sigma in wavelength pixels  (SMOOTH_WL_METHOD="gauss")
UNIF_WIDTH  = 15   # box width in wavelength pixels       (SMOOTH_WL_METHOD="unif")

# --- Smoothing — position (scan) direction ------------------------------------
# Gaussian sigma in number of scan steps; 0 = disabled
GAUSS_SIGMA_POS = 1.5

# --- Colour / display ---------------------------------------------------------
# Percentile clipping so bright outliers don't dominate the colour scale
CLIP_LOW_PCT  = 0    # e.g. 1  clips the bottom 1 % of intensity values
CLIP_HIGH_PCT = 99   # e.g. 99 clips the top    1 % of intensity values

COLORMAP = "inferno"   # inferno | plasma | viridis | magma | hot | RdBu_r

# --- Plot style ---------------------------------------------------------------
# "heatmap" : 2-D false-colour map  (fast, recommended)
# "contour" : filled contour + contour lines
# "surface" : 3-D surface (slow for large grids — reduce N_GRID if sluggish)
PLOT_STYLE = "heatmap"

# Show a separate figure with one spectrum per panel? (VIS + IR side by side)
SHOW_PANELS = True

# Save figures to disk?
SAVE_FIGURES = True
SAVE_DPI     = 180

# =============================================================================
# END OF SETTINGS
# =============================================================================


# --- RWD8 binary layout (Avantes AVS84 format) --------------------------------
_N_VIS   = 1565
_WL_OFF  = 488
_INT_OFF = _WL_OFF + _N_VIS * 4


def read_rwd8(path):
    with open(path, "rb") as f:
        raw = f.read()
    wl    = np.frombuffer(raw, dtype="<f4", count=_N_VIS, offset=_WL_OFF).copy()
    inten = np.frombuffer(raw, dtype="<f4", count=_N_VIS, offset=_INT_OFF).copy()
    return wl.astype(float), inten.astype(float)


def read_ir_txt(path):
    arr = np.loadtxt(path)
    return arr[:, 0], arr[:, 1]


# --- Load all files -----------------------------------------------------------
def load_all():
    vis_wl = ir_wl = None
    vis_rows, ir_rows, ir_missing = [], [], []

    for i in range(1, N_FILES + 1):
        wl_v, int_v = read_rwd8(os.path.join(DATA_DIR, f"{i}.RWD8"))
        if vis_wl is None:
            vis_wl = wl_v
        vis_rows.append(int_v)

        txt = os.path.join(DATA_DIR, f"{i}.txt")
        if os.path.getsize(txt) == 0:
            ir_rows.append(None)
            ir_missing.append(i - 1)
        else:
            wl_ir, int_ir = read_ir_txt(txt)
            if ir_wl is None:
                ir_wl = wl_ir
            ir_rows.append(int_ir)

    # Fill empty IR rows by interpolating from neighbours
    n_ir   = len(ir_wl)
    ir_arr = [r if r is not None else np.full(n_ir, np.nan) for r in ir_rows]
    ir_mat = np.array(ir_arr, dtype=float)

    for col in range(n_ir):
        col_data = ir_mat[:, col]
        valid    = np.where(~np.isnan(col_data))[0]
        if len(valid) >= 2:
            f = interp1d(valid, col_data[valid], kind="linear",
                         bounds_error=False,
                         fill_value=(col_data[valid[0]], col_data[valid[-1]]))
            ir_mat[:, col] = f(np.arange(N_FILES))

    positions = np.arange(1, N_FILES + 1) * STEP_UM
    vis_mat   = np.array(vis_rows, dtype=float)
    print(f"Loaded: VIS {vis_wl[0]:.1f}-{vis_wl[-1]:.1f} nm  "
          f"| IR {ir_wl[0]:.1f}-{ir_wl[-1]:.1f} nm  "
          f"| {len(ir_missing)} IR gaps interpolated")
    return positions, vis_wl, vis_mat, ir_wl, ir_mat


# --- Build interpolated grid --------------------------------------------------
def build_grid(vis_wl, vis_mat, ir_wl, ir_mat):
    if DETECTOR == "VIS":
        wl_src = vis_wl
        int_src = vis_mat
    elif DETECTOR == "IR":
        wl_src = ir_wl
        int_src = ir_mat
    else:
        vm  = vis_wl  <= VIS_IR_SPLIT_NM
        irm = ir_wl   >= VIS_IR_SPLIT_NM
        wl_src  = np.concatenate([vis_wl[vm],      ir_wl[irm]])
        int_src = np.hstack([vis_mat[:, vm], ir_mat[:, irm]])

    wl_grid = np.linspace(wl_src[0], wl_src[-1], N_GRID)
    out     = np.zeros((N_FILES, N_GRID))

    for i in range(N_FILES):
        f      = interp1d(wl_src, int_src[i], kind=INTERP_KIND,
                          bounds_error=False, fill_value=0.0)
        out[i] = f(wl_grid)

    return wl_grid, out


# --- Baseline correction ------------------------------------------------------
def apply_baseline(mat):
    if BASELINE == "row_min":
        return mat - mat.min(axis=1, keepdims=True)
    if BASELINE == "col_pct5":
        return mat - np.percentile(mat, 5, axis=0, keepdims=True)
    return mat


# --- Wavelength-direction smoothing -------------------------------------------
def smooth_wavelength(mat):
    if SMOOTH_WL_METHOD == "sg":
        w = int(SG_WINDOW) | 1          # force odd
        w = max(w, int(SG_ORDER) + 2)
        w = w | 1
        return savgol_filter(mat, window_length=w, polyorder=int(SG_ORDER),
                             axis=1, mode="mirror")
    if SMOOTH_WL_METHOD == "gauss":
        return gaussian_filter(mat, sigma=[0, GAUSS_SIGMA_WL])
    if SMOOTH_WL_METHOD == "unif":
        return uniform_filter1d(mat, size=max(1, int(UNIF_WIDTH)), axis=1)
    return mat


# --- Position-direction smoothing ---------------------------------------------
def smooth_position(mat):
    if GAUSS_SIGMA_POS > 0:
        return gaussian_filter(mat, sigma=[GAUSS_SIGMA_POS, 0])
    return mat


# --- Colour clipping ----------------------------------------------------------
def clip_color(mat):
    vmin = np.percentile(mat, CLIP_LOW_PCT)
    vmax = np.percentile(mat, CLIP_HIGH_PCT)
    return np.clip(mat, vmin, vmax), vmin, vmax


# --- Plotting -----------------------------------------------------------------
def _axes_labels(ax):
    ax.set_xlabel("Wavelength (nm)", fontsize=12)
    ax.set_ylabel("Position (mm)",   fontsize=12)


def plot_main(wl_grid, pos_mm, mat, vmin, vmax):
    fig, ax = plt.subplots(figsize=(14, 6))

    if PLOT_STYLE == "contour":
        WL, POS = np.meshgrid(wl_grid, pos_mm)
        cf = ax.contourf(WL, POS, mat, levels=50,
                         cmap=COLORMAP, vmin=vmin, vmax=vmax)
        ax.contour(WL, POS, mat, levels=12,
                   colors="k", linewidths=0.25, alpha=0.35)
        cb = fig.colorbar(cf, ax=ax, pad=0.01)

    elif PLOT_STYLE == "surface":
        ax.remove()
        ax = fig.add_subplot(111, projection="3d")
        ws = max(1, N_GRID   // 300)
        ps = max(1, N_FILES  // 80)
        WL, POS = np.meshgrid(wl_grid[::ws], pos_mm[::ps])
        surf = ax.plot_surface(WL, POS, mat[::ps, ::ws],
                               cmap=COLORMAP, linewidth=0,
                               antialiased=True, vmin=vmin, vmax=vmax)
        cb = fig.colorbar(surf, ax=ax, shrink=0.5, pad=0.08)
        ax.set_xlabel("Wavelength (nm)", labelpad=10)
        ax.set_ylabel("Position (mm)",   labelpad=10)
        ax.set_zlabel("Intensity",        labelpad=6)
        ax.view_init(elev=30, azim=-55)

    else:  # heatmap
        im = ax.pcolormesh(wl_grid, pos_mm, mat,
                           cmap=COLORMAP, shading="auto",
                           vmin=vmin, vmax=vmax)
        cb = fig.colorbar(im, ax=ax, pad=0.01)
        if DETECTOR == "combined":
            ax.axvline(VIS_IR_SPLIT_NM, color="white", lw=0.8,
                       ls="--", alpha=0.6, label=f"VIS/IR split {VIS_IR_SPLIT_NM} nm")
            ax.legend(fontsize=9, loc="upper right")

    if PLOT_STYLE != "surface":
        _axes_labels(ax)

    cb.set_label("Intensity (counts)", fontsize=11)

    title = (f"Detector: {DETECTOR}  |  smooth-wl: {SMOOTH_WL_METHOD}"
             f"  |  sigma-pos: {GAUSS_SIGMA_POS}  |  interp: {INTERP_KIND}"
             f"  |  baseline: {BASELINE}  |  clip: {CLIP_LOW_PCT}-{CLIP_HIGH_PCT}%")
    fig.suptitle("Hyperspectral Scan  |  1.5 bar | Stage 1 | Scan 2",
                 fontsize=13, fontweight="bold")
    ax.set_title(title, fontsize=9, pad=4)

    fig.tight_layout()
    if SAVE_FIGURES:
        out = os.path.join(DATA_DIR, f"plot_{PLOT_STYLE}_{DETECTOR}.png")
        fig.savefig(out, dpi=SAVE_DPI, bbox_inches="tight")
        print(f"Saved: {out}")
    return fig


def plot_panels(vis_wl, vis_mat, vis_pos,
                ir_wl,  ir_mat,  ir_pos,
                pos_mm):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6),
                                   gridspec_kw={"width_ratios": [1, 2]})

    # VIS panel
    vm, vmin1 = np.percentile(vis_mat, CLIP_LOW_PCT),  None
    vmin1     = np.percentile(vis_mat, CLIP_LOW_PCT)
    vmax1     = np.percentile(vis_mat, CLIP_HIGH_PCT)
    im1 = ax1.pcolormesh(vis_wl, pos_mm, vis_mat,
                         cmap="plasma", shading="auto",
                         vmin=vmin1, vmax=vmax1)
    fig.colorbar(im1, ax=ax1, pad=0.02, label="Intensity (counts)")
    ax1.set_xlabel("Wavelength (nm)", fontsize=11)
    ax1.set_ylabel("Position (mm)",   fontsize=11)
    ax1.set_title("VIS  (200 – 1100 nm)", fontsize=12, fontweight="bold")

    # IR panel
    vmin2 = np.percentile(ir_mat, CLIP_LOW_PCT)
    vmax2 = np.percentile(ir_mat, CLIP_HIGH_PCT)
    im2 = ax2.pcolormesh(ir_wl, pos_mm, ir_mat,
                         cmap="magma", shading="auto",
                         vmin=vmin2, vmax=vmax2)
    fig.colorbar(im2, ax=ax2, pad=0.02, label="Intensity (counts)")
    ax2.set_xlabel("Wavelength (nm)", fontsize=11)
    ax2.set_ylabel("Position (mm)",   fontsize=11)
    ax2.set_title("IR  (898 – 2527 nm)", fontsize=12, fontweight="bold")

    fig.suptitle("VIS + IR panels  |  1.5 bar | Stage 1 | Scan 2",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    if SAVE_FIGURES:
        out = os.path.join(DATA_DIR, "plot_panels_vis_ir.png")
        fig.savefig(out, dpi=SAVE_DPI, bbox_inches="tight")
        print(f"Saved: {out}")
    return fig


# =============================================================================
# MAIN
# =============================================================================

positions, vis_wl, vis_mat, ir_wl, ir_mat = load_all()
pos_mm = positions / 1000.0   # µm -> mm

print("Building wavelength grid and interpolating ...")
wl_grid, mat = build_grid(vis_wl, vis_mat, ir_wl, ir_mat)

print("Applying baseline correction ...")
mat = apply_baseline(mat)

print("Smoothing wavelength direction ...")
mat = smooth_wavelength(mat)

print("Smoothing position direction ...")
mat = smooth_position(mat)

mat_disp, vmin, vmax = clip_color(mat)

print(f"Grid: {wl_grid[0]:.1f}-{wl_grid[-1]:.1f} nm  "
      f"| {N_FILES} positions x {N_GRID} wavelength points  "
      f"| intensity {vmin:.0f}-{vmax:.0f} counts")

plot_main(wl_grid, pos_mm, mat_disp, vmin, vmax)

if SHOW_PANELS:
    # Smooth VIS and IR independently for the panel view
    vis_s = smooth_wavelength(apply_baseline(vis_mat))
    vis_s = smooth_position(vis_s)
    ir_s  = smooth_wavelength(apply_baseline(ir_mat))
    ir_s  = smooth_position(ir_s)
    plot_panels(vis_wl, vis_s, positions, ir_wl, ir_s, positions, pos_mm)

plt.show()
