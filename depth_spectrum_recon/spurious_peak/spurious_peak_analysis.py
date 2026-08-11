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
parser.add_argument('--use_real', action='store_true')
parser.add_argument('--use_imag', action='store_true')


args = parser.parse_args()

# ------------------------------------------------------------------
# Dataset list
# ------------------------------------------------------------------

DATASETS = [

    "depth_spectrum_recon/spurious_peak/sims/sto_test_10nm.npz",
    "depth_spectrum_recon/spurious_peak/sims/sto_test_20nm.npz",
    "depth_spectrum_recon/spurious_peak/sims/sto_test_30nm.npz",

    "depth_spectrum_recon/spurious_peak/sims/gaas_test_10nm.npz",
    "depth_spectrum_recon/spurious_peak/sims/gaas_test_20nm.npz",
    "depth_spectrum_recon/spurious_peak/sims/gaas_test_30nm.npz",

    "depth_spectrum_recon/spurious_peak/sims/si100_test_10nm.npz",
    "depth_spectrum_recon/spurious_peak/sims/si100_test_20nm.npz",
    "depth_spectrum_recon/spurious_peak/sims/si100_test_30nm.npz",

    "depth_spectrum_recon/spurious_peak/sims/spinel_test_10nm.npz",
    "depth_spectrum_recon/spurious_peak/sims/spinel_test_20nm.npz",
    "depth_spectrum_recon/spurious_peak/sims/spinel_test_30nm.npz",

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

    # scan = data["scan"]

    # optional metadata
    z0 = data["z0"].item() * data["uz"] if "z0" in data else None
    edge = data["edge"].item() if "edge" in data else None
    apparent_z0 = float(data["df"]) + z0

    print(
        f"""
        dataset: {fname}
        shape:   {I4D.shape}
        N:       {N}
        L:       {L}
        eV:      {eV}
        app:     {app}
        df + z0:      {apparent_z0}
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
                Q_max=None,
            ):
                continue

            if args.use_real and args.use_imag:
                raise Exception('args.use_real and args.use_imag cannot be truth simultaniously.')
            
            if args.use_real:
                I_Qq_used = np.real(I_Qq)
            elif args.use_imag:
                I_Qq_used = np.imag(I_Qq)
            else:
                I_Qq_used = I_Qq

            result = reconstruct_depth_spectrum(
                I_Qq_used, iQy, iQx,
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
        axis.axvline(z_peak, color="r", ls="--", label='spectrum peak')
        axis.text(z_peak, spec_avg.max(), f"{z_peak:.1f} Å", color="r")

    # plot ground truth
    axis.axvline(apparent_z0, color="r", ls=":", label='ground truth')
    axis.text(apparent_z0, spec_avg.max()*0.6, f"{apparent_z0:.1f} Å", color="r")

    axis.set_xlabel("Depth (Å)")
    # axis.set_title(f"energy: {eV}eV")
    dataset_name = Path(fname).stem.split("_test_")[0].upper()   # STO, GAAS, SI100, SPINEL
    thickness = Path(fname).stem.split("_test_")[1]              # 10nm, 20nm, 30nm
    energy_keV = eV / 1000

    axis.set_title(
        f"{dataset_name}, {thickness}, {energy_keV:.0f} keV"
    )
    axis.set_ylabel("Weighted spectrum")
    axis.legend()

    plt.show()


    
