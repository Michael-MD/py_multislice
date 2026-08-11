import numpy as np

# ---------------------------------------------------------------------------
# Fourier / q-space
# ---------------------------------------------------------------------------

def compute_scan_fourier(I4D, L, verbose=False):
    """
    FFT the 4D array along scan axes and return frequency arrays.

    Returns
    -------
    I_Qq  : complex array, shape (Sy, Sx, Ny, Nx)
    Qy    : 1-D frequency array (Å⁻¹)
    Qx    : 1-D frequency array (Å⁻¹)
    QY, QX: 2-D meshgrids of the above
    """
    I_Qq = np.fft.fft2(I4D, axes=(0, 1))
    Sy, Sx, _, _ = I_Qq.shape

    Qy = np.fft.fftfreq(Sy) * Sy / L
    Qx = np.fft.fftfreq(Sx) * Sx / L
    QY, QX = np.meshgrid(Qy, Qx)

    if verbose:
        print(f"  Scan FFT shape: {I_Qq.shape}")
        print(f"  Qy range: [{Qy.min():.3f}, {Qy.max():.3f}] Å⁻¹")
        print(f"  Qx range: [{Qx.min():.3f}, {Qx.max():.3f}] Å⁻¹")

    return I_Qq, Qy, Qx, QY, QX


# ---------------------------------------------------------------------------
# Overlap mask
# ---------------------------------------------------------------------------

def get_overlap_mask(qY, qX, QY, QX, iQy, iQx, qmax, rho=None):
    """
    Boolean mask for the overlap region between the two aperture disks.

    Parameters
    ----------
    qY, qX   : 2-D detector q-coordinate arrays
    QY, QX   : 2-D scan q-coordinate meshgrids
    iQy, iQx : scan-frequency pixel indices
    qmax     : aperture radius (Å⁻¹)
    rho      : float or None
        If given, additionally masks to a perpendicular band of half-width
        rho*qmax (paper default rho=0.5).
    """
    fixed_disk   = np.sqrt(qY**2 + qX**2) < qmax
    shifted_disk = (
        np.sqrt((qX - QY[iQy, iQx])**2 + (qY - QX[iQy, iQx])**2) < qmax
    )
    mask = fixed_disk & shifted_disk

    if rho is not None:
        Qx_val, Qy_val = QX[iQy, iQx], QY[iQy, iQx]
        Q_mag  = np.sqrt(Qx_val**2 + Qy_val**2)
        Q_perp = np.array([-Qy_val, Qx_val]) / Q_mag
        q_perp = qX * Q_perp[0] + qY * Q_perp[1]
        mask   = mask & (np.abs(q_perp) < rho * qmax)

    return mask


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def get_normalization(qx1, qmax, Q_mag, pixel_size, rho=None):
    """
    Analytical chord-length normalization for the overlap region.

    Parameters
    ----------
    qx1        : 1-D fftshifted qx array
    qmax       : aperture radius (Å⁻¹)
    Q_mag      : |Q| of the scan frequency (Å⁻¹)
    pixel_size : spacing between qx samples (Å⁻¹)
    rho        : float or None — clips chord half-width to rho*qmax

    Returns
    -------
    normalization : 1-D array (number of pixels per chord position)
    """
    r1sq = qmax**2 - qx1**2
    r2sq = qmax**2 - (qx1 - Q_mag)**2
    half_chord = np.where(
        (r1sq > 0) & (r2sq > 0),
        np.minimum(np.sqrt(np.maximum(r1sq, 0)), np.sqrt(np.maximum(r2sq, 0))),
        0.0,
    )
    if rho is not None:
        half_chord = np.minimum(half_chord, rho * qmax)

    return 2 * half_chord / pixel_size

