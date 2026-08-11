import numpy as np
from depth_spectrum_recon.efstem_core import wavelength
from depth_spectrum_recon.qspace import *
import matplotlib.pyplot as plt
import scipy
from matplotlib.patches import Circle

# ---------------------------------------------------------------------------
# Depth spectrum reconstruction (single scan frequency)
# ---------------------------------------------------------------------------

def reconstruct_depth_spectrum(
    I_Qq, iQy, iQx, Qy, Qx, QY, QX,
    qY, qX, qx1, qy1,
    N, L, eV, app,
    rho=1,
    zero_pad=8,
    window="hann",
    verbose=False,
):
    """
    Full depth-spectrum pipeline for one scan-frequency pixel (iQy, iQx).

    Returns
    -------
    dict with keys: z_axis, spec, Q_mag, lam, q_lo, q_hi
    """
    lam   = wavelength(eV)
    qmax  = app * 1e-3 / lam

    Q_y   = Qy[iQy]
    Q_x   = Qx[iQx]
    Q_mag = np.sqrt(Q_x**2 + Q_y**2)

    overlap_mask = get_overlap_mask(qY, qX, QY, QX, iQy, iQx, qmax, rho=rho)
    
    fringes      = overlap_mask * I_Qq[iQy, iQx]

    if verbose:
        vis   = np.real(I_Qq[iQy, iQx])
        vmax  = np.percentile(np.abs(vis), 99.8)
        pixel_size    = qx1[1] - qx1[0]
        normalization = get_normalization(qx1, qmax, Q_mag, pixel_size, rho=rho)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        padding   = 4
        extent    = [qx1[0], qx1[-1], qy1[-1], qy1[0]]

        # Raw detector slice
        axes[0].imshow(np.fft.fftshift(vis), extent=extent,
                       cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[0].set_xlim(-qmax * padding, qmax * padding)
        axes[0].set_ylim(-qmax * padding, qmax * padding)
        for center in [(0, 0), (Q_x, Q_y)]:
            axes[0].add_patch(Circle(center, qmax, fill=False, color="lime", linewidth=1))
        axes[0].set_title(f"Detector slice Re  ({Q_x:.2f},{Q_y:.2f})")
        axes[0].set_xlabel(r"$q_x$ ($\AA^{-1}$)")
        axes[0].set_ylabel(r"$q_y$ ($\AA^{-1}$)")

        # Overlap-masked slice
        axes[1].imshow(np.fft.fftshift(overlap_mask * vis), extent=extent,
                       cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[1].set_xlim(-qmax * padding, qmax * padding)
        axes[1].set_ylim(-qmax * padding, qmax * padding)
        axes[1].set_title("Overlap-masked slice")

        # Collapsed signal (preview, uses same rotation as main path below)
        theta    = np.arctan2(Q_y, Q_x)
        rotated  = scipy.ndimage.rotate(np.fft.fftshift(fringes), np.degrees(theta), reshape=False)
        collapsed = rotated.sum(0)
        collapsed_normalized = np.divide(
            collapsed, normalization,
            out=np.zeros_like(collapsed), where=normalization > 1e-10,
        )
        q_lo = Q_mag - qmax
        q_hi = qmax
        axes[2].plot(qx1, collapsed_normalized, label="collapsed")
        axes[2].plot(qx1, rotated[N // 2, :],   label="linescan")
        axes[2].plot(qx1, normalization * 1e-6,  label="norm (×1e-6)")
        axes[2].axvline(q_lo, color="grey", linestyle="--", linewidth=0.8)
        axes[2].axvline(q_hi, color="grey", linestyle="--", linewidth=0.8)
        axes[2].set_xlim(q_lo - 0.1, q_hi + 0.1)
        axes[2].legend()
        axes[2].set_title("Collapsed signal")

        plt.suptitle(f"iQy={iQy}, iQx={iQx}  |Q|={Q_mag:.3f} Å⁻¹")
        plt.tight_layout()
        plt.show()

    # Collapse: rotate, project, normalise
    pixel_size    = qx1[1] - qx1[0]
    normalization = get_normalization(qx1, qmax, Q_mag, pixel_size, rho=rho)

    theta   = np.arctan2(Q_y, Q_x)
    rotated = scipy.ndimage.rotate(np.fft.fftshift(fringes), np.degrees(theta), reshape=False)
    collapsed = rotated.sum(0)
    collapsed_normalized = np.divide(
        collapsed, normalization,
        out=np.zeros_like(collapsed), where=normalization > 1e-10,
    )

    # Window & FFT over the overlap band
    q_lo    = Q_mag - qmax
    q_hi    = qmax
    col_mask = (qx1 >= q_lo) & (qx1 <= q_hi)
    if col_mask.sum() < 3:
        return
    qx_win  = qx1[col_mask]
    dqx     = qx_win[1] - qx_win[0]
    sig_win = collapsed_normalized[col_mask].copy()

    if window == "hann":
        sig_win = sig_win * np.hanning(len(sig_win))

    Mz     = len(sig_win) * zero_pad
    S      = np.fft.fft(sig_win, n=Mz)
    nu     = np.fft.fftfreq(Mz, d=dqx)
    z_axis = np.fft.fftshift(nu / (lam * Q_mag))   # fringe exp(+2πi·λ·z·Q·qx) → peak at ν = λzQ
    spec   = np.fft.fftshift(np.abs(S))

    if verbose:
        print(f"  S.shape={S.shape}  len(qx_win)={len(qx_win)}")
        fig, ax = plt.subplots()
        ax.plot(z_axis, spec)
        ax.set_xlabel("Depth z (Å)")
        ax.set_ylabel("|S|")
        ax.set_title(f"Depth spectrum  iQy={iQy}, iQx={iQx}")
        plt.tight_layout()
        plt.show()

    return {"z_axis": z_axis, "spec": spec, "Q_mag": Q_mag,
            "lam": lam, "q_lo": q_lo, "q_hi": q_hi}


# ---------------------------------------------------------------------------
# Accumulate Spectra
# ---------------------------------------------------------------------------
def accumulate_depth_spectrum(
    z_axis_global,
    spec_global,
    weight_global,
    z_axis,
    spec,
    weight=1.0,
):
    """
    Accumulate a reconstructed depth spectrum onto a common global depth axis.

    The input spectrum is linearly interpolated onto the global depth grid and
    added with the specified weight. The accompanying ``weight_global`` array
    tracks the total weight contributing to each depth bin, allowing a weighted
    average to be computed after all spectra have been accumulated.

    Parameters
    ----------
    z_axis_global : (N,) ndarray
        Common depth axis.

    spec_global : (N,) ndarray
        Running weighted sum of spectra. Modified in place.

    weight_global : (N,) ndarray
        Running sum of weights contributing to each depth bin. Modified in place.

    z_axis : (M,) ndarray
        Depth axis of the current spectrum.

    spec : (M,) ndarray
        Spectrum sampled on ``z_axis``.

    weight : float, optional
        Weight assigned to this spectrum (default 1).

    Returns
    -------
    None
    """
    spec_interp = np.interp(
        z_axis_global,
        z_axis,
        spec,
        left=0.0,
        right=0.0,
    )

    valid = (
        (z_axis_global >= z_axis.min()) &
        (z_axis_global <= z_axis.max())
    )

    spec_global += weight * spec_interp
    weight_global += weight * valid


def finalize_depth_spectrum(spec_global, weight_global):
    """
    Convert accumulated weighted sums into a weighted average.

    Parameters
    ----------
    spec_global : ndarray
        Running weighted sum of spectra.

    weight_global : ndarray
        Running sum of weights.

    Returns
    -------
    spec_avg : ndarray
        Weighted-average depth spectrum.
    """
    spec_avg = np.zeros_like(spec_global)

    mask = weight_global > 0
    spec_avg[mask] = spec_global[mask] / weight_global[mask]

    return spec_avg


def initialize_global_depth_axis(
    QX,
    QY,
    qx1,
    zero_pad,
    lam,
    z_axis_max,
    bin_width=None,
):
    """
    Construct a common depth axis for combining spectra from different scan
    frequencies.

    The global axis spans the largest depth range obtainable from the smallest
    non-zero scan frequency and uses either the requested bin width or the
    finest achievable spacing determined by the largest scan frequency.

    Parameters
    ----------
    QX, QY : ndarray
        Meshgrids of scan frequencies.

    qx_win : ndarray
        Windowed detector reciprocal-space coordinate used in the FFT.

    zero_pad : int
        FFT zero-padding factor.

    lam : float
        Electron wavelength.

    bin_width : float, optional
        Desired spacing of the global depth axis. If omitted, the finest
        achievable spacing is used.

    Returns
    -------
    z_axis_global : ndarray
        Common depth axis.

    spec_global : ndarray
        Zero-initialized spectrum accumulator.

    weight_global : ndarray
        Zero-initialized weight accumulator.
    """
    Q_mag = np.sqrt(QX**2 + QY**2)
    # Q_mag_min = np.min(Q_mag[Q_mag > 0])
    Q_mag_max = np.max(Q_mag)

    dqx = qx1[1] - qx1[0]
    M = len(qx1)
    Mz = M * zero_pad

    # nu = np.fft.fftfreq(Mz, d=dqx)

    # z_axis_max = np.max(np.abs(nu)) / (lam * Q_mag_min)

    min_spacing = 1.0 / (Mz * dqx * lam * Q_mag_max)

    if bin_width is None:
        bin_width = min_spacing
    elif bin_width < min_spacing:
        raise ValueError(
            f"bin_width={bin_width:.3e} is finer than the maximum "
            f"achievable spacing ({min_spacing:.3e})."
        )

    n_bins = int(np.ceil(2 * z_axis_max / bin_width)) + 1

    z_axis_global = np.linspace(-z_axis_max, z_axis_max, n_bins)

    spec_global = np.zeros_like(z_axis_global)
    weight_global = np.zeros_like(z_axis_global)

    return z_axis_global, spec_global, weight_global


# ---------------------------------------------------------------------------
# Q selection
# ---------------------------------------------------------------------------

def accept_Q(iQy, iQx, Qy, Qx, eV, app, qmax,
             tentative_depth, Q_min_mult=3, Q_max=None):
    """
    Decide whether a scan frequency contributes to the depth reconstruction.
    """

    lam = wavelength(eV)

    Q_mag = np.sqrt(Qx[iQx]**2 + Qy[iQy]**2)

    # overlap width in q-space
    q_lo = Q_mag - qmax
    q_hi = qmax
    overlap_width = q_hi - q_lo

    # require several oscillations across the overlap window
    Q_min = Q_min_mult / (lam * tentative_depth * overlap_width)

    # reject low-Q frequencies
    if Q_mag < Q_min:
        return False

    # reject frequencies beyond useful range
    if Q_max is not None and Q_mag > Q_max:
        return False

    # no aperture overlap
    if Q_mag >= 2 * qmax:
        return False

    return True
