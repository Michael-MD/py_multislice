"""
Accelerating-voltage series for the depth-spectrum figure.

Fe L2,3 ionization, one dopant in vacuum at z0 = 50 A, fixed 30 mrad
aperture, 80 / 120 / 200 / 300 keV.

Sims are produced by accelerating_voltage.bat and stored in ./sims.
The reconstruction uses the shared bright-field pipeline in
depth_spectrum_recon/figures/depth_spectrum_bf.py.
"""

import os
import sys
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# Make project modules importable
HERE = Path(__file__).resolve().parent
FIGURES_DIR = HERE.parent
PROJECT_ROOT = FIGURES_DIR.parent.parent

for path in (PROJECT_ROOT, FIGURES_DIR, Path.cwd()):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import pyms
from depth_spectrum_recon.qspace import compute_scan_fourier
from depth_spectrum_bf import depth_spectrum_bf


# ---------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------

parser = argparse.ArgumentParser()

parser.add_argument(
    "--rho", type=float, default=1.0,
    help="keep detector rows with |q_perp| < rho*qmax"
)
parser.add_argument("--zero_pad", type=int, default=8)
parser.add_argument(
    "--window", type=str, default="hann",
    choices=["hann", "none"]
)
parser.add_argument("--z_axis_max", type=float, default=200.0)
parser.add_argument(
    "--tentative_depth", type=float, default=50.0,
    help="assumed depth used to set Q_min"
)
parser.add_argument(
    "--q_min_mult", type=float, default=1.0,
    help="oscillations required across the chord to accept a Q"
)
parser.add_argument(
    "--q_max", type=float, default=None,
    help="optional upper |Q| limit (1/A); 2*qmax is always enforced"
)
parser.add_argument(
    "--z_peak_min", type=float, default=15.0,
    help="ignore the z~0 self-term when quoting the recovered depth"
)
parser.add_argument(
    "--z_plot", type=float, nargs=2,
    default=[-25.0, 175.0]
)
parser.add_argument(
    "--estimate_separately",
    action="store_true",
    help="transform real and imaginary parts separately"
)
parser.add_argument("--outdir", type=str, default=str(HERE))
parser.add_argument("--verbose", action="store_true")

args = parser.parse_args()


# ---------------------------------------------------------------------
# Input datasets
# ---------------------------------------------------------------------

DATASETS = [
    (HERE / "sims" / "df0.npz",   "0A",   "#3b6ea5"),
    (HERE / "sims" / "df50.npz",  "50A",  "#4a9b8f"),
    (HERE / "sims" / "dfn50.npz", "-50A", "#d98e32"),
    (HERE / "sims" / "df100.npz", "100A", "#b5453b"),
]


# ---------------------------------------------------------------------
# Run reconstruction
# ---------------------------------------------------------------------

results = []

for path, label, colour in DATASETS:

    if not path.exists():
        raise FileNotFoundError(
            f"{path} -- run accelerating_voltage.bat first"
        )

    data = np.load(path, allow_pickle=True)

    I4D = data["I4D"]
    N = int(data["N"])
    L = float(data["L"])
    eV = float(data["eV"])
    app = float(data["app"])
    z0 = float(data["z0"]) + float(data["df"])

    print(
        f"\n{label}: shape={I4D.shape} "
        f"N={N} L={L} app={app} mrad z0={z0} A"
    )

    # Fourier transform of the scan
    I_Qq, Qy, Qx, QY, QX = compute_scan_fourier(
        I4D, L, verbose=args.verbose
    )
    del I4D

    # Detector q-space coordinates
    qY, qX = pyms.q_space_array([N, N], [L, L])
    qx1 = np.fft.fftshift(qX[0, :])

    # Depth-spectrum reconstruction
    out = depth_spectrum_bf(
        I_Qq,
        Qy,
        Qx,
        QY,
        QX,
        qY,
        qX,
        qx1,
        N,
        L,
        eV,
        app,
        rho=args.rho,
        zero_pad=args.zero_pad,
        window=args.window,
        z_axis_max=args.z_axis_max,
        tentative_depth=args.tentative_depth,
        q_min_mult=args.q_min_mult,
        q_max=args.q_max,
        estimate_separately=args.estimate_separately,
        desc=label,
    )
    del I_Qq

    z_axis = out["z_axis"]
    spec = out["spec"]

    # Ignore the self-term near z = 0 when finding the recovered depth
    valid = z_axis > args.z_peak_min
    z_peak = z_axis[valid][np.argmax(spec[valid])]

    print(
        f"   lam={out['lam']:.5f} A  "
        f"qmax={out['qmax']:.3f} 1/A  "
        f"2qmax={2 * out['qmax']:.3f}  "
        f"Q_Ny={len(Qx) / (2 * L):.2f}"
    )

    print(
        f"   Q band [{out['q_min']:.3f}, {2 * out['qmax']:.3f}) 1/A  "
        f"-> {out['n_accepted']} scan frequencies accepted"
    )

    print(
        f"   recovered depth {z_peak:.1f} A "
        f"(truth {z0:.1f} A, error {z_peak - z0:+.1f} A)"
    )

    results.append({
        "label": label,
        "colour": colour,
        "z": z_axis,
        "spec": spec,
        "z0": z0,
        "eV": eV,
        "z_peak": z_peak,
        "qmax": out["qmax"],
        "lam": out["lam"],
        "q_min": out["q_min"],
        "n_accepted": out["n_accepted"],
    })


# ---------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------

z0_true = results[0]["z0"]

fig, ax = plt.subplots(figsize=(7.2, 4.6))

for r in results:
    mask = (
        (r["z"] >= args.z_plot[0]) &
        (r["z"] <= args.z_plot[1])
    )

    z = r["z"][mask]
    spec = r["spec"][mask]
    spec = spec / spec.max()

    ax.plot(
        z,
        spec,
        lw=1.6,
        color=r["colour"],
        label=(
            f"{r['label']}   "
            f"$q_{{max}}$={r['qmax']:.2f} "
            f"$\\AA^{{-1}}$   "
            f"peak {r['z_peak']:.0f} $\\AA$"
        ),
    )

    ax.axvline(
        r["z_peak"],
        color="0.25",
        ls="--",
        lw=1.1,
        zorder=0,
    )

ax.set_xlim(*args.z_plot)
ax.set_ylim(0, 1.12)
ax.set_xlabel(r"depth $z$ ($\AA$)")
ax.set_ylabel("depth spectrum (normalised)")

ax.set_title(
    f"Fe L$_{{2,3}}$ dopant at {z0_true:.0f} $\\AA$ in vacuum, "
    f"300 keV, 30 mrad\n"
    f"$Q \\geq$ {results[0]['q_min']:.2f} $\\AA^{{-1}}$ "
    f"($z_{{tent}}$={args.tentative_depth:.0f} $\\AA$), "
    f"upper limit $2q_{{max}}$ set by voltage",
    fontsize=10.5,
)

ax.legend(fontsize=8.5, frameon=False, loc="upper right")
ax.grid(alpha=0.2)

fig.tight_layout()


# ---------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------

outdir = Path(args.outdir)
outdir.mkdir(parents=True, exist_ok=True)

stem = "defocus"
if args.estimate_separately:
    stem += "_estimated_separately"

for ext in ("png", "pdf"):
    fig.savefig(
        outdir / f"{stem}.{ext}",
        dpi=300,
        bbox_inches="tight",
    )

print(f"\nwrote {outdir / (stem + '.png')}")


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

print(
    "\n  voltage    lambda (A)   qmax (1/A)   "
    "Q band (1/A)      nQ   recovered z (A)   error (A)"
)

for r in results:
    print(
        f"  {r['label']:>7}   "
        f"{r['lam']:10.5f}   "
        f"{r['qmax']:10.3f}   "
        f"[{r['q_min']:.2f}, {2 * r['qmax']:.2f})   "
        f"{r['n_accepted']:5d}   "
        f"{r['z_peak']:15.1f}   "
        f"{r['z_peak'] - r['z0']:+9.1f}"
    )

plt.show()