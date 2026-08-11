import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

# -----------------------------------------------------------------------------
# Add project paths
# -----------------------------------------------------------------------------
CURRENT_DIR = os.getcwd()
PARENT_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_ROOT = r"C:\Users\mdei0001\Documents\current\py_multislice"

for p in [CURRENT_DIR, PARENT_DIR, PROJECT_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

import pyms
from depth_spectrum_recon.efstem_core import wavelength
from depth_spectrum_recon.qspace import compute_scan_fourier
from depth_spectrum_recon.reconstruction import get_overlap_mask

PADDING = 4


def plot_q_overlap(
    dataset,
    iQy,
    iQx,
    rho=1,
    use_real=False,
    show_q2=False,
):
    """
    Plot a single Q index showing the raw detector slice and overlap mask.

    Parameters
    ----------
    dataset : str
        Path to dataset (.npz).
    iQy, iQx : int
        Q-space indices.
    rho : float
        Overlap-mask parameter.
    use_real : bool
        Plot the real component of I_Qq.
    show_q2 : bool
        Draw the ±Q/2 construction circles.
    """

    # -------------------------------------------------------------------------
    # Load dataset
    # -------------------------------------------------------------------------
    data = np.load(dataset, allow_pickle=True)

    I4D = data["I4D"]
    N = int(data["N"])
    L = float(data["L"])
    eV = float(data["eV"])
    app = float(data["app"])

    lam = wavelength(eV)
    qmax = app * 1e-3 / lam

    # -------------------------------------------------------------------------
    # Fourier transform
    # -------------------------------------------------------------------------
    I_Qq, Qy, Qx, QY, QX = compute_scan_fourier(I4D, L)

    qY, qX = pyms.q_space_array([N, N], [L, L])

    qx1 = np.fft.fftshift(qX[0, :])
    qy1 = np.fft.fftshift(qY[:, 0])

    # -------------------------------------------------------------------------
    # Requested Q point
    # -------------------------------------------------------------------------
    Q_y = Qy[iQy]
    Q_x = Qx[iQx]

    I_slice = np.real(I_Qq[iQy, iQx]) if use_real else I_Qq[iQy, iQx]

    overlap_mask = get_overlap_mask(
        qY,
        qX,
        QY,
        QX,
        iQy,
        iQx,
        qmax,
        rho=rho,
    )

    vis = np.real(I_slice)

    extent = [qx1[0], qx1[-1], qy1[-1], qy1[0]]
    vmax = np.percentile(np.abs(vis), 99.8)
    if vmax == 0:
        vmax = 1

    # -------------------------------------------------------------------------
    # Plot
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    images = [
        vis,
        overlap_mask * vis,
    ]

    titles = [
        "Detector slice",
        "Overlap-masked slice",
    ]

    for ax, image, title in zip(axes, images, titles):

        ax.imshow(
            np.fft.fftshift(image),
            extent=extent,
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            aspect="equal",
        )

        ax.set_xlim(-qmax * PADDING, qmax * PADDING)
        ax.set_ylim(-qmax * PADDING, qmax * PADDING)

        # Aperture circles
        for center in [(0, 0), (Q_x, Q_y)]:
            ax.add_patch(
                Circle(
                    center,
                    qmax,
                    fill=False,
                    edgecolor="lime",
                    linewidth=1.5,
                )
            )

        # Optional ±Q/2 construction circles
        if show_q2:
            for center in [
                (Q_x / 2, Q_y / 2),
                (-Q_x / 2, -Q_y / 2),
            ]:
                ax.add_patch(
                    Circle(
                        center,
                        qmax,
                        fill=False,
                        edgecolor="orange",
                        linestyle="--",
                        linewidth=1.2,
                    )
                )

        ax.set_title(title)
        ax.set_xlabel(r"$q_x$ ($\AA^{-1}$)")
        ax.set_ylabel(r"$q_y$ ($\AA^{-1}$)")

    fig.suptitle(
        f"iQy={iQy}, iQx={iQx}    "
        f"Q=({Q_x:.4f}, {Q_y:.4f}) Å$^{{-1}}$"
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Plot a single detector slice and overlap mask."
    )

    parser.add_argument(
        "dataset",
        type=str,
        help="Path to .npz dataset",
    )

    parser.add_argument(
        "iQy",
        type=int,
        help="Qy index",
    )

    parser.add_argument(
        "iQx",
        type=int,
        help="Qx index",
    )

    parser.add_argument(
        "--rho",
        type=float,
        default=1,
        help="Overlap-mask rho parameter",
    )

    parser.add_argument(
        "--use_real",
        action="store_true",
        help="Plot the real component of I_Qq.",
    )

    parser.add_argument(
        "--show_q2",
        action="store_true",
        help="Draw the ±Q/2 construction circles.",
    )

    args = parser.parse_args()

    plot_q_overlap(
        args.dataset,
        args.iQy,
        args.iQx,
        rho=args.rho,
        use_real=args.use_real,
        show_q2=args.show_q2,
    )