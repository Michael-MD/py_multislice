"""
Bright-field depth-spectrum reconstruction, shared by the figure scripts in
depth_spectrum_recon/figures/.

This is the pipeline from
    depth_spectrum_recon/equation_interpretation/depth_spectrum_general_pipeline - claude.ipynb

It differs from depth_spectrum_recon.reconstruction.reconstruct_depth_spectrum,
which implements the older overlap-region variant: there the chord runs over
q in [|Q| - qmax, qmax] and the second aperture disc is centred on Q.  Here the
chord is the full bright-field disc, q in [-qmax, qmax], with both discs centred
on the origin, so the analysed window has a fixed width 2*qmax independent of Q.

Usage
-----
    import sys; sys.path.insert(0, <.../depth_spectrum_recon/figures>)
    from depth_spectrum_bf import depth_spectrum_bf

    out = depth_spectrum_bf(I_Qq, Qy, Qx, QY, QX, qY, qX, qx1, N, L, eV, app)
    out["z_axis"], out["spec"]
"""

import os
import sys

import numpy as np
import scipy.ndimage
from tqdm.auto import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from depth_spectrum_recon.reconstruction import initialize_global_depth_axis
from depth_spectrum_recon.efstem_core import wavelength

__all__ = ["depth_spectrum_bf", "bf_q_min"]


def bf_q_min(lam, qmax, tentative_depth, q_min_mult=1.0):
    """Lower scan-frequency limit for the bright-field chord.

    Requires roughly `q_min_mult` fringe oscillations across the analysed
    window before a scan frequency is allowed to contribute:

        Q_min = q_min_mult / (lam * tentative_depth * overlap_width)

    with overlap_width = qmax, following the notebook.  Because qmax = alpha/lam
    for a probe-forming semi-angle alpha, this reduces to

        Q_min = q_min_mult / (alpha * tentative_depth)

    i.e. it depends on the aperture angle and the assumed depth but NOT on the
    accelerating voltage.
    """
    overlap_width = qmax
    return q_min_mult / (lam * tentative_depth * overlap_width)


def depth_spectrum_bf(I_Qq, Qy, Qx, QY, QX, qY, qX, qx1,
                      N, L, eV, app,
                      rho=1.0, zero_pad=8, window="hann",
                      z_axis_max=200.0,
                      tentative_depth=50.0, q_min_mult=1.0, q_max=None,
                      estimate_separately=False,
                      progress=True, desc=None):
    """Accumulate the bright-field depth spectrum over all accepted scan frequencies.

    Parameters
    ----------
    I_Qq : complex ndarray (Sy, Sx, N, N)
        Scan-Fourier transformed 4D dataset, e.g. from
        depth_spectrum_recon.qspace.compute_scan_fourier.
    Qy, Qx, QY, QX : ndarray
        Scan-frequency axes and meshgrids (1/A).
    qY, qX : ndarray (N, N)
        Detector reciprocal-space grids in unshifted (fft) order.
    qx1 : ndarray (N,)
        fftshift-ed detector qx axis.
    rho : float
        Keep detector rows with |q_perp| < rho * qmax.
    tentative_depth, q_min_mult : float
        Set the lower scan-frequency limit, see `bf_q_min`.
    q_max : float or None
        Optional upper scan-frequency limit (1/A).  |Q| >= 2*qmax is always
        rejected since the aperture autocorrelation vanishes there.
    estimate_separately : bool
        False (default, "method 2") -- accumulate |FFT(chord)|.
        True  ("method 1")          -- accumulate |FFT(Re)| and |FFT(Im)|
                                       separately and recombine as
                                       <|FFT(Re)|> - <|FFT(Im)|> * <sign(z)>.

    Returns
    -------
    dict with keys z_axis, spec, n_accepted, qmax, lam, q_min, q_max
    """
    lam = wavelength(eV)
    qmax = app * 1e-3 / lam
    dqx = qx1[1] - qx1[0]

    q_min = bf_q_min(lam, qmax, tentative_depth, q_min_mult)

    z_axis_global, _, _ = initialize_global_depth_axis(
        QX=QX, QY=QY, qx1=qx1, zero_pad=zero_pad, lam=lam,
        z_axis_max=z_axis_max,
    )
    acc_a = np.zeros_like(z_axis_global)
    acc_b = np.zeros_like(z_axis_global)
    acc_sign = np.zeros_like(z_axis_global)
    n_accepted = 0

    # bright-field disc and the chord-length normalisation are Q-independent
    disc = np.sqrt(qY ** 2 + qX ** 2) < qmax
    half_chord = np.sqrt(np.maximum(qmax ** 2 - qx1 ** 2, 0.0))
    half_chord = np.minimum(half_chord, rho * qmax)
    normalization = 2 * half_chord / dqx
    col_mask = (qx1 >= -qmax) & (qx1 <= qmax)
    if col_mask.sum() < 3:
        raise RuntimeError("bright-field chord has fewer than 3 detector pixels")

    it = np.ndindex(len(Qy), len(Qx))
    if progress:
        it = tqdm(it, total=len(Qy) * len(Qx),
                  desc=desc or f"{eV/1e3:.0f} keV", leave=False)

    for iQy, iQx in it:
        Q_x, Q_y = Qx[iQx], Qy[iQy]
        Q_mag = np.hypot(Q_x, Q_y)

        # --- scan-frequency acceptance -------------------------------------
        if Q_mag == 0 or Q_mag >= 2 * qmax:
            continue
        if Q_mag < q_min:
            continue
        if q_max is not None and Q_mag > q_max:
            continue

        # --- bright-field mask, trimmed perpendicular to Q -----------------
        Q_perp = np.array([-Q_y, Q_x]) / Q_mag
        q_perp = qX * Q_perp[0] + qY * Q_perp[1]
        mask = disc & (np.abs(q_perp) < rho * qmax)

        # --- rotate the chord onto +qx, collapse, normalise ----------------
        fringes = mask * I_Qq[iQy, iQx]
        theta = np.arctan2(Q_y, Q_x)
        rotated = scipy.ndimage.rotate(np.fft.fftshift(fringes),
                                       np.degrees(theta), reshape=False)
        collapsed = rotated.sum(axis=0)
        collapsed_norm = np.divide(collapsed, normalization,
                                   out=np.zeros_like(collapsed),
                                   where=normalization > 1e-10)

        sig_win = collapsed_norm[col_mask].copy()
        if window == "hann":
            sig_win = sig_win * np.hanning(len(sig_win))

        # --- transform along the chord -------------------------------------
        Mz = len(sig_win) * zero_pad
        nu = np.fft.fftfreq(Mz, d=dqx)
        z_axis = np.fft.fftshift(nu / (lam * Q_mag))

        if estimate_separately:
            spec_a = np.fft.fftshift(np.abs(np.fft.fft(np.real(sig_win), n=Mz)))
            spec_b = np.fft.fftshift(np.abs(np.fft.fft(np.imag(sig_win), n=Mz)))
        else:
            spec_a = np.fft.fftshift(np.abs(np.fft.fft(sig_win, n=Mz)))

        # --- accumulate on the common depth axis ---------------------------
        acc_a += np.abs(np.interp(z_axis_global, z_axis, spec_a,
                                  left=0.0, right=0.0))
        if estimate_separately:
            acc_b += np.abs(np.interp(z_axis_global, z_axis, spec_b,
                                      left=0.0, right=0.0))
            idx = np.searchsorted(z_axis, z_axis_global).clip(0, len(z_axis) - 1)
            acc_sign += np.where(z_axis > 0, 1.0, -1.0)[idx]
        n_accepted += 1

    if n_accepted == 0:
        raise RuntimeError(
            f"no scan frequencies accepted: Q_min={q_min:.3f} but "
            f"max|Q| on the grid is {np.hypot(QX, QY).max():.3f} 1/A"
        )

    if estimate_separately:
        spec = acc_a - acc_b * acc_sign / n_accepted
    else:
        spec = acc_a

    return dict(z_axis=z_axis_global, spec=spec, n_accepted=n_accepted,
                qmax=qmax, lam=lam, q_min=q_min, q_max=q_max)
