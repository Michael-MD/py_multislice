"""
Interactive Q-index depth-spectrum viewer.

Loads a dataset (same pipeline as the batch script), then opens a
Matplotlib widget where you can type iQy / iQx and immediately see:

  Panel 1 – Raw detector slice at (iQy, iQx) with aperture circles
  Panel 2 – Overlap-masked slice
  Panel 3 – Collapsed & normalised signal vs q_x
  Panel 4 – Depth spectrum |S(z)|

Run from the command line:

    python q_index_viewer.py --dataset path/to/file.npz [options]

All the usual flags (--rho, --zero_pad, --window, …) are supported.
"""

import os
import sys
import argparse

import numpy as np
import matplotlib
matplotlib.use("TkAgg")          # change to "Qt5Agg" or "WxAgg" if preferred
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Circle
from matplotlib.widgets import TextBox, Button
import scipy.ndimage

# ---------------------------------------------------------------------------
# Path setup – mirror the original script
# ---------------------------------------------------------------------------
CURRENT_DIR = os.getcwd()
PARENT_DIR  = os.path.dirname(CURRENT_DIR)
PROJECT_ROOT = r"C:\Users\mdei0001\Documents\current\py_multislice"

for p in [CURRENT_DIR, PARENT_DIR, PROJECT_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

import depth_spectrum_recon
from depth_spectrum_recon.reconstruction import *
from depth_spectrum_recon.qspace       import *
from depth_spectrum_recon.efstem_core  import wavelength
import pyms

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Interactive Q-index viewer")
parser.add_argument("--dataset",        type=str,   required=True,
                    help="Path to .npz dataset")
parser.add_argument("--rho",            type=float, default=1)
parser.add_argument("--zero_pad",       type=int,   default=8)
parser.add_argument("--window",         type=str,   default="hann")
parser.add_argument("--z_axis_max",     type=float, default=200)
parser.add_argument("--tentative_depth",type=float, default=90)
parser.add_argument("--Q_min_mult",     type=float, default=3)
parser.add_argument("--use_real_comp",  action="store_true")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Load dataset
# ---------------------------------------------------------------------------
print(f"Loading {args.dataset} …")
data = np.load(args.dataset, allow_pickle=True)

I4D  = data["I4D"]
N    = int(data["N"])
L    = float(data["L"])
eV   = float(data["eV"])
app  = float(data["app"])
z0   = data["z0"].item() if "z0" in data else None

print(f"  shape={I4D.shape}  N={N}  L={L}  eV={eV}  app={app}  z0={z0}")

lam  = wavelength(eV)
qmax = app * 1e-3 / lam

I_Qq, Qy, Qx, QY, QX = compute_scan_fourier(I4D, L)

qY, qX = pyms.q_space_array([N, N], [L, L])
qx1 = np.fft.fftshift(qX[0, :])
qy1 = np.fft.fftshift(qY[:, 0])

Sy = len(Qy)
Sx = len(Qx)

# ---------------------------------------------------------------------------
# Figure layout
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(14, 9), facecolor="#1a1a2e")
fig.canvas.manager.set_window_title("EF-STEM Depth Spectrum Viewer")

gs = gridspec.GridSpec(
    2, 3,
    figure=fig,
    left=0.06, right=0.97,
    top=0.88,  bottom=0.22,
    hspace=0.35, wspace=0.32,
)

ax_raw      = fig.add_subplot(gs[0, 0])
ax_masked   = fig.add_subplot(gs[0, 1])
ax_collapsed= fig.add_subplot(gs[0, 2])
ax_depth    = fig.add_subplot(gs[1, :])

DARK   = "#1a1a2e"
MID    = "#16213e"
ACCENT = "#e94560"
TEXT   = "#e0e0e0"
GRID   = "#2a2a4a"

for ax in [ax_raw, ax_masked, ax_collapsed, ax_depth]:
    ax.set_facecolor(MID)
    ax.tick_params(colors=TEXT, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)

# ---------------------------------------------------------------------------
# Widget area
# ---------------------------------------------------------------------------
widget_color = "#0f3460"

ax_iQy = fig.add_axes([0.10, 0.10, 0.08, 0.05], facecolor=widget_color)
ax_iQx = fig.add_axes([0.22, 0.10, 0.08, 0.05], facecolor=widget_color)
ax_btn  = fig.add_axes([0.34, 0.10, 0.10, 0.05], facecolor=widget_color)
ax_info = fig.add_axes([0.48, 0.06, 0.50, 0.12], facecolor=DARK)
ax_info.axis("off")

tb_iQy = TextBox(ax_iQy, "iQy ", initial="10", color=widget_color,
                 hovercolor="#1a5276", label_pad=0.02)
tb_iQx = TextBox(ax_iQx, "iQx ", initial="10", color=widget_color,
                 hovercolor="#1a5276", label_pad=0.02)
btn_plot = Button(ax_btn, "Plot", color=ACCENT, hovercolor="#c0392b")

for tb in [tb_iQy, tb_iQx]:
    tb.label.set_color(TEXT)
    tb.text_disp.set_color(TEXT)

btn_plot.label.set_color("white")

info_text = ax_info.text(
    0.01, 0.85, "", transform=ax_info.transAxes,
    color=TEXT, fontsize=8.5, va="top", family="monospace",
)

fig.text(0.06, 0.97,
         f"EF-STEM Q-index viewer  ·  {os.path.basename(args.dataset)}  "
         f"·  {eV:.0f} eV  ·  scan size {Sy}×{Sx}",
         color=TEXT, fontsize=10, va="top")

# ---------------------------------------------------------------------------
# Plotting function
# ---------------------------------------------------------------------------
PADDING = 4   # aperture radii shown around origin


def plot_Q(iQy, iQx):
    """Reconstruct and draw all four panels for the given scan-frequency pixel."""

    Q_y   = Qy[iQy]
    Q_x   = Qx[iQx]
    Q_mag = np.sqrt(Q_x**2 + Q_y**2)

    I_slice = np.real(I_Qq[iQy, iQx]) if args.use_real_comp else I_Qq[iQy, iQx]

    # ---- overlap mask ---------------------------------------------------
    overlap_mask = get_overlap_mask(qY, qX, QY, QX, iQy, iQx, qmax, rho=args.rho)
    fringes      = overlap_mask * I_slice

    # ---- normalisation & collapse ---------------------------------------
    pixel_size    = qx1[1] - qx1[0]
    normalization = get_normalization(qx1, qmax, Q_mag, pixel_size, rho=args.rho)

    theta    = np.arctan2(Q_y, Q_x)
    rotated  = scipy.ndimage.rotate(
        np.fft.fftshift(fringes), np.degrees(theta), reshape=False
    )
    collapsed = rotated.sum(0)
    collapsed_normalized = np.divide(
        collapsed, normalization,
        out=np.zeros_like(collapsed), where=normalization > 1e-10,
    )

    q_lo = Q_mag - qmax
    q_hi = qmax

    # ---- depth spectrum -------------------------------------------------
    result = reconstruct_depth_spectrum(
        I_Qq, iQy, iQx,
        Qy, Qx, QY, QX,
        qY, qX, qx1, qy1,
        N, L, eV, app,
        rho=args.rho, zero_pad=args.zero_pad, window=args.window,
        verbose=False,
    )

    # ==== clear & redraw =================================================
    for ax in [ax_raw, ax_masked, ax_collapsed, ax_depth]:
        ax.cla()
        ax.set_facecolor(MID)
        ax.tick_params(colors=TEXT, labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID)
        ax.xaxis.label.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)
        ax.title.set_color(TEXT)

    extent = [qx1[0], qx1[-1], qy1[-1], qy1[0]]
    vis    = np.real(I_slice)
    vmax   = np.percentile(np.abs(vis), 99.8) or 1.0

    # Panel 1 – raw slice
    ax_raw.imshow(np.fft.fftshift(vis), extent=extent,
                  cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax_raw.set_xlim(-qmax * PADDING, qmax * PADDING)
    ax_raw.set_ylim(-qmax * PADDING, qmax * PADDING)
    for center in [(0, 0), (Q_x, Q_y)]:
        ax_raw.add_patch(Circle(center, qmax, fill=False,
                                edgecolor="#00ff88", linewidth=1))
    for center in [( Q_x / 2,  Q_y / 2), (-Q_x / 2, -Q_y / 2)]:
        ax_raw.add_patch(Circle(center, qmax, fill=False,
                                edgecolor="#ff9800", linewidth=1,
                                linestyle="--"))
    ax_raw.set_title(f"Detector slice  Re[I_Qq]", fontsize=8)
    ax_raw.set_xlabel(r"$q_x$ (Å⁻¹)", fontsize=7)
    ax_raw.set_ylabel(r"$q_y$ (Å⁻¹)", fontsize=7)

    # Panel 2 – masked slice
    ax_masked.imshow(np.fft.fftshift(overlap_mask * vis), extent=extent,
                     cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax_masked.set_xlim(-qmax * PADDING, qmax * PADDING)
    ax_masked.set_ylim(-qmax * PADDING, qmax * PADDING)
    for center in [(0, 0), (Q_x, Q_y)]:
        ax_masked.add_patch(Circle(center, qmax, fill=False,
                                   edgecolor="#00ff88", linewidth=1))
    for center in [( Q_x / 2,  Q_y / 2), (-Q_x / 2, -Q_y / 2)]:
        ax_masked.add_patch(Circle(center, qmax, fill=False,
                                   edgecolor="#ff9800", linewidth=1,
                                   linestyle="--"))
    ax_masked.set_title("Overlap-masked slice", fontsize=8)
    ax_masked.set_xlabel(r"$q_x$ (Å⁻¹)", fontsize=7)

    # Panel 3 – collapsed signal
    ax_collapsed.plot(qx1, collapsed_normalized, color="#4fc3f7", lw=1,
                      label="collapsed")
    ax_collapsed.plot(qx1, rotated[N // 2, :], color="#ffb74d", lw=0.8,
                      alpha=0.7, label="linescan")
    ax_collapsed.plot(qx1, normalization * np.max(np.abs(collapsed_normalized))
                      / (normalization.max() or 1),
                      color="#aaaaaa", lw=0.6, ls="--", label="norm (scaled)")
    ax_collapsed.axvline(q_lo, color=GRID, ls="--", lw=0.8)
    ax_collapsed.axvline(q_hi, color=GRID, ls="--", lw=0.8)
    ax_collapsed.axvline( Q_mag / 2, color="#ff9800", ls="--", lw=0.9, label="+Q/2")
    ax_collapsed.axvline(-Q_mag / 2, color="#ff9800", ls=":",  lw=0.9, label="-Q/2")
    ax_collapsed.set_xlim(q_lo - 0.05, q_hi + 0.05)
    ax_collapsed.set_title("Collapsed signal", fontsize=8)
    ax_collapsed.set_xlabel(r"$q_x$ (Å⁻¹)", fontsize=7)
    leg = ax_collapsed.legend(fontsize=6)
    for t in leg.get_texts():
        t.set_color(TEXT)
    leg.get_frame().set_facecolor(DARK)

    # Panel 4 – depth spectrum
    if result is not None:
        z_axis = result["z_axis"]
        spec   = result["spec"]
        ax_depth.plot(z_axis, spec, color="#4fc3f7", lw=1.2)

        mask_z = (z_axis >= -args.z_axis_max) & (z_axis <= args.z_axis_max)
        if mask_z.any():
            peak_idx = np.argmax(spec[mask_z])
            peak_z   = z_axis[mask_z][peak_idx]
            ax_depth.axvline(peak_z, color=ACCENT, ls="--", lw=1,
                             label=f"peak  {peak_z:.1f} Å")

        if z0 is not None:
            ax_depth.axvline(z0, color="#00ff88", ls=":", lw=1,
                             label=f"ground truth  {z0:.1f} Å")

        ax_depth.set_xlim(-args.z_axis_max, args.z_axis_max)
        leg2 = ax_depth.legend(fontsize=8)
        for t in leg2.get_texts():
            t.set_color(TEXT)
        leg2.get_frame().set_facecolor(DARK)
    else:
        ax_depth.text(0.5, 0.5, "No result  (overlap too small?)",
                      transform=ax_depth.transAxes, ha="center",
                      color=ACCENT, fontsize=10)

    ax_depth.set_xlabel("Depth z (Å)", fontsize=9)
    ax_depth.set_ylabel("|S(z)|", fontsize=9)
    ax_depth.set_title(
        f"Depth spectrum  |  iQy={iQy}, iQx={iQx}  "
        f"|Q|={Q_mag:.3f} Å⁻¹  (Qy={Q_y:.3f}, Qx={Q_x:.3f})",
        fontsize=9,
    )
    ax_depth.grid(True, color=GRID, lw=0.4)

    # info panel
    accepted = accept_Q(
        iQy, iQx, Qy, Qx, eV, app,
        app * 1e-3 / lam,
        tentative_depth=args.tentative_depth,
        Q_min_mult=args.Q_min_mult,
        Q_max=1.0,
    )
    info_text.set_text(
        f"iQy={iQy}/{Sy-1}   iQx={iQx}/{Sx-1}   "
        f"|Q|={Q_mag:.4f} Å⁻¹   qmax={qmax:.4f} Å⁻¹\n"
        f"q_lo={q_lo:.4f}   q_hi={q_hi:.4f}   "
        f"overlap_px={int(overlap_mask.sum())}   "
        f"accept_Q={'✓' if accepted else '✗'}"
    )

    fig.canvas.draw_idle()


# ---------------------------------------------------------------------------
# Button callback
# ---------------------------------------------------------------------------
def on_plot(_event=None):
    try:
        iQy = int(tb_iQy.text.strip())
        iQx = int(tb_iQx.text.strip())
    except ValueError:
        info_text.set_text("Enter integer values for iQy and iQx.")
        fig.canvas.draw_idle()
        return

    if not (0 <= iQy < Sy and 0 <= iQx < Sx):
        info_text.set_text(
            f"Out of range: iQy must be 0–{Sy-1}, iQx must be 0–{Sx-1}."
        )
        fig.canvas.draw_idle()
        return

    plot_Q(iQy, iQx)


btn_plot.on_clicked(on_plot)

# Also trigger on Enter in either text box
tb_iQy.on_submit(lambda _: on_plot())
tb_iQx.on_submit(lambda _: on_plot())

# Draw initial plot
plot_Q(10, 10)

plt.show()