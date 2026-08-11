"""
Accelerating-voltage series for the depth-spectrum figure.

Fe L2,3 ionization, one dopant in vacuum at z0 = 50 A, fixed 30 mrad aperture,
80 / 120 / 200 / 300 keV.  Sims are produced by accelerating_voltage.bat via
depth_spectrum_recon/vacuum_sweeps_engine.py and live in ./sims.

The reconstruction itself is the shared bright-field pipeline in
depth_spectrum_recon/figures/depth_spectrum_bf.py.

Scan frequencies are limited to

    Q_min = q_min_mult / (lam * tentative_depth * qmax)  <=  |Q|  <  2 qmax

Note that qmax = alpha / lam, so lam * qmax = alpha and the lower limit
    Q_min = q_min_mult / (alpha * tentative_depth)
is the SAME for every accelerating voltage (0.667 1/A at 30 mrad, z = 50 A).
Only the upper limit 2 qmax moves with voltage, which is what this figure shows.

Usage
-----
    python depth_spectrum_recon/figures/accelerating_voltage/accelerating_voltage_analysis.py
    (see accelerating_voltage.bat for the parameters used to make the figure)
"""

import os
import sys
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIGURES_DIR = HERE.parent
PROJECT_ROOT = FIGURES_DIR.parent.parent
for p in (str(PROJECT_ROOT), str(FIGURES_DIR), os.getcwd()):
    if p not in sys.path:
        sys.path.insert(0, p)

import pyms
from depth_spectrum_recon.qspace import compute_scan_fourier
from depth_spectrum_bf import depth_spectrum_bf

parser = argparse.ArgumentParser()
parser.add_argument('--rho', type=float, default=1.0,
                    help='keep detector rows with |q_perp| < rho*qmax')
parser.add_argument('--zero_pad', type=int, default=8)
parser.add_argument('--window', type=str, default='hann', choices=['hann', 'none'])
parser.add_argument('--z_axis_max', type=float, default=200.0)
parser.add_argument('--tentative_depth', type=float, default=50.0,
                    help='assumed depth used to set Q_min')
parser.add_argument('--q_min_mult', type=float, default=1.0,
                    help='oscillations required across the chord to accept a Q')
parser.add_argument('--q_max', type=float, default=None,
                    help='optional upper |Q| limit (1/A); 2*qmax is always enforced')
parser.add_argument('--z_peak_min', type=float, default=15.0,
                    help='ignore the z~0 self-term when quoting the recovered depth')
parser.add_argument('--z_plot', type=float, nargs=2, default=[-25.0, 175.0])
parser.add_argument('--estimate_separately', action='store_true',
                    help='transform the real and imaginary parts of the chord '
                         'separately and recombine ("method 1"). Default is a '
                         'single transform of the complex chord ("method 2").')
parser.add_argument('--outdir', type=str, default=str(HERE))
parser.add_argument('--verbose', action='store_true')
args = parser.parse_args()

# ------------------------------------------------------------------
# Dataset list
# ------------------------------------------------------------------
DATASETS = [
    (HERE / "sims" / "30mrad.npz",   "30 mrad",  "#3b6ea5"),
    (HERE / "sims" / "60mrad.npz",  "60 mrad", "#4a9b8f"),
    (HERE / "sims" / "90mrad.npz",  "90 mrad", "#d98e32"),
    (HERE / "sims" / "120mrad.npz",  "120 mrad", "#b5453b"),
]

# ------------------------------------------------------------------
# Analysis loop
# ------------------------------------------------------------------
results = []
for path, label, colour in DATASETS:
    if not path.exists():
        raise FileNotFoundError(f"{path} -- run accelerating_voltage.bat first")

    data = np.load(path, allow_pickle=True)
    I4D = data["I4D"]
    N = int(data["N"])
    L = float(data["L"])
    eV = float(data["eV"])
    app = float(data["app"])
    z0 = float(data["z0"])

    print(f"\n{label}: shape={I4D.shape} N={N} L={L} app={app} mrad z0={z0} A")

    I_Qq, Qy, Qx, QY, QX = compute_scan_fourier(I4D, L, verbose=args.verbose)
    del I4D

    qY, qX = pyms.q_space_array([N, N], [L, L])
    qx1 = np.fft.fftshift(qX[0, :])

    out = depth_spectrum_bf(
        I_Qq, Qy, Qx, QY, QX, qY, qX, qx1, N, L, eV, app,
        rho=args.rho, zero_pad=args.zero_pad, window=args.window,
        z_axis_max=args.z_axis_max,
        tentative_depth=args.tentative_depth, q_min_mult=args.q_min_mult,
        q_max=args.q_max,
        estimate_separately=args.estimate_separately,
        desc=label,
    )
    del I_Qq

    z_axis, spec = out["z_axis"], out["spec"]
    far = z_axis > args.z_peak_min
    z_peak = z_axis[far][np.argmax(spec[far])]

    print(f"   lam={out['lam']:.5f} A  qmax={out['qmax']:.3f} 1/A  "
          f"2qmax={2*out['qmax']:.3f}  Q_Ny={len(Qx)/(2*L):.2f}")
    print(f"   Q band [{out['q_min']:.3f}, {2*out['qmax']:.3f}) 1/A  ->  "
          f"{out['n_accepted']} scan frequencies accepted")
    print(f"   recovered depth {z_peak:.1f} A   (truth {z0:.1f} A, "
          f"error {z_peak - z0:+.1f} A)")

    results.append(dict(label=label, colour=colour, z=z_axis, spec=spec,
                        z0=z0, eV=eV, z_peak=z_peak, **{
                            k: out[k] for k in ("qmax", "lam", "q_min", "n_accepted")}))

# ------------------------------------------------------------------
# Figure
# ------------------------------------------------------------------
z0_true = results[0]["z0"]

fig, ax = plt.subplots(figsize=(7.2, 4.6))
for r in results:
    sel = (r["z"] >= args.z_plot[0]) & (r["z"] <= args.z_plot[1])
    y = r["spec"][sel]
    y = y / y.max()
    ax.plot(r["z"][sel], y, lw=1.6, color=r["colour"],
            label=f"{r['label']}   $q_{{max}}$={r['qmax']:.2f} $\\AA^{{-1}}$   "
                  f"peak {r['z_peak']:.0f} $\\AA$")

ax.axvline(z0_true, color="0.25", ls="--", lw=1.1, zorder=0)
ax.annotate(f"true depth {z0_true:.0f} $\\AA$", xy=(z0_true, 1.03),
            xytext=(z0_true + 5, 1.03), fontsize=9, color="0.25", va="center")

ax.set_xlim(*args.z_plot)
ax.set_ylim(0, 1.12)
ax.set_xlabel(r"depth $z$ ($\AA$)")
ax.set_ylabel("depth spectrum (normalised)")
ax.set_title(f"Fe L$_{{2,3}}$ dopant at {z0_true:.0f} $\\AA$ in vacuum, 300 keV\n"
             f"$Q \\geq$ {results[0]['q_min']:.2f} $\\AA^{{-1}}$ "
             f"($z_{{tent}}$={args.tentative_depth:.0f} $\\AA$), "
             f"upper limit 2$q_{{max}}$ set by voltage", fontsize=10.5)
ax.legend(fontsize=8.5, frameon=False, loc="upper right")
ax.grid(alpha=0.2)
fig.tight_layout()

outdir = Path(args.outdir)
outdir.mkdir(parents=True, exist_ok=True)
stem = "accelerating_voltage" + ("_estimated_separately" if args.estimate_separately else "")
for ext in ("png", "pdf"):
    fig.savefig(outdir / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
print(f"\nwrote {outdir / (stem + '.png')}")

print("\n  voltage    lambda (A)   qmax (1/A)   Q band (1/A)      nQ   "
      "recovered z (A)   error (A)")
for r in results:
    print(f"  {r['label']:>7}   {r['lam']:10.5f}   {r['qmax']:10.3f}   "
          f"[{r['q_min']:.2f}, {2*r['qmax']:.2f})   {r['n_accepted']:5d}   "
          f"{r['z_peak']:15.1f}   {r['z_peak'] - r['z0']:+9.1f}")

plt.show()
