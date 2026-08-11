import os
import sys
from pathlib import Path
import numpy as np
from tqdm.auto import tqdm

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import scipy.ndimage

# Add project paths (notebook-safe)
CURRENT_DIR = os.getcwd()
PARENT_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_ROOT = r"C:\Users\mdei0001\Documents\current\py_multislice"
print([CURRENT_DIR, PARENT_DIR,PROJECT_ROOT])
for p in [CURRENT_DIR, PARENT_DIR,PROJECT_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)


import depth_spectrum_recon
from depth_spectrum_recon.reconstruction import *
from depth_spectrum_recon.qspace import *

from depth_spectrum_recon.efstem_core import wavelength
import pyms
import argparse

parser = argparse.ArgumentParser()

parser.add_argument('--rho', type=float, default=1)
parser.add_argument('--zero_pad', type=int, default=8)
parser.add_argument('--window', type=str, default='hann')
parser.add_argument('--z_axis_max', type=float, default=200)
parser.add_argument('--tentative_depth', type=float, default=90)
parser.add_argument('--Q_min_mult', type=float, default=3)
parser.add_argument('--verbose', action='store_true')
parser.add_argument('--use_real_comp', action='store_true')


args = parser.parse_args()

# ------------------------------------------------------------------
# Dataset list
# ------------------------------------------------------------------

DATASETS = [
    "order_recon_verify/voltage_sweep/sims/300keV.npz",
    "order_recon_verify/voltage_sweep/sims/200keV.npz",
    "order_recon_verify/voltage_sweep/sims/120keV.npz",
    "order_recon_verify/voltage_sweep/sims/100keV.npz",
    "order_recon_verify/voltage_sweep/sims/80keV.npz",
]



# ------------------------------------------------------------------
# Analysis loop
# ------------------------------------------------------------------

for fname in DATASETS:

    print(f"Loading {fname}")

    data = np.load(fname, allow_pickle=True)

    I4D = data["I4D"]

    N = int(data["N"])
    L = float(data["L"])
    eV = float(data["eV"])
    app = float(data["app"])

    scan = data["scan"]

    # optional metadata
    z0 = data["z0"].item() if "z0" in data else None
    edge = data["edge"].item() if "edge" in data else None


    print(
        f"""
        dataset: {fname}
        shape:   {I4D.shape}
        N:       {N}
        L:       {L}
        eV:      {eV}
        app:     {app}
        z0:      {z0}
        """
    )

    I_Qq, Qy, Qx, QY, QX = compute_scan_fourier(I4D, L, verbose=args.verbose)

    # Detector q-space arrays
    qY, qX = pyms.q_space_array([N, N], [L, L])
    qx1 = np.fft.fftshift(qX[0, :])
    qy1 = np.fft.fftshift(qY[:, 0])

    z_axis_global, spec_global, weight_global = initialize_global_depth_axis(
        QX=QX,
        QY=QY,
        qx1=qx1,
        zero_pad=args.zero_pad,
        lam=wavelength(eV),
        bin_width=None,
        z_axis_max=args.z_axis_max,
    )

    fig, axis = plt.subplots()

    total = len(Qy) * len(Qx)

    for iQy, iQx in tqdm(
        np.ndindex(len(Qy), len(Qx)),
        total=total,
        desc="Reconstructing spectra",
    ):      

            if not accept_Q(
                iQy, iQx,
                Qy, Qx,
                eV, app,
                wavelength(eV) * 0 + app * 1e-3 / wavelength(eV),
                tentative_depth=args.tentative_depth,
                Q_min_mult=args.Q_min_mult,
                Q_max=1.0,
            ):
                continue

            result = reconstruct_depth_spectrum(
                np.real(I_Qq) if args.use_real_comp else I_Qq, iQy, iQx,
                Qy, Qx, QY, QX,
                qY, qX, qx1, qy1,
                N, L, eV, app,
                rho=args.rho, zero_pad=args.zero_pad, window=args.window,
                verbose=args.verbose,
            )

            if result is None:
                continue

            accumulate_depth_spectrum(
                z_axis_global,
                spec_global,
                weight_global,
                result['z_axis'],
                result['spec'],
                weight=1.0,
            )

            
    spec_avg = finalize_depth_spectrum(spec_global, weight_global)

    z_peak = z_axis_global[np.argmax(spec_avg)]

    axis.plot(z_axis_global, spec_avg)
    if spec_avg.sum() > 0:
        axis.axvline(z_peak, color="r", ls="--")
        axis.text(z_peak, spec_avg.max(), f"{z_peak:.1f} Å", color="r")

    # plot ground truth
    axis.axvline(z0, color="r", ls=":")
    # axis.text(z0, z0, f"{z0:.1f} Å", color="r")

    axis.set_xlabel("Depth (Å)")
    axis.set_title(f"energy: {eV}eV")
    axis.set_ylabel("Weighted spectrum")

    plt.show()


    
