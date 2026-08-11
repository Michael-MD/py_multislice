"""
Core utilities for verifying the core-loss depth reconstruction described in
Order_Recon notes (Sections 16-23).

Forward model (energy filtered 4D-STEM):
    For each scan position R the probe propagates (elastically) to the dopant
    depth z0, is multiplied by the transition potential Hn0(r - x0) for each
    final state n, propagates to the exit surface and the diffraction-plane
    intensity |psi_n(q)|^2 is recorded.  Channels (final states n, and distinct
    dopant atoms) add incoherently.

Conventions (matching pyms):
    plane wave exp(2*pi*i q.r), q in 1/Angstrom
    free space propagation over z: multiply by exp(-i*pi*lambda*z*q^2)
    probe at scan position R: p_hat(q) * exp(-2*pi*i q.R)
"""

import os
import sys
import hashlib
import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pyms

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)


def wavelength(eV):
    return 1.0 / pyms.wavev(eV)


def get_Hn0s_cached(Z, n, ell, epsilon, eV, gridshape, gridsize, order=1, contr=1):
    """Transition potentials on the simulation grid, centred at pixel (0,0).
    Cached to disk because pfac orbital calculations are moderately slow."""
    key = f"Hn0_Z{Z}_n{n}_l{ell}_eps{epsilon}_eV{eV}_N{gridshape[0]}x{gridshape[1]}_order{order}_contr_{contr}" \
          f"_L{gridsize[0]:.4f}x{gridsize[1]:.4f}"
    fname = os.path.join(DATA_DIR, hashlib.md5(key.encode()).hexdigest()[:16] + "_Hn0.npy")
    if os.path.exists(fname):
        return np.load(fname)
    Hn0s = np.asarray(
        pyms.get_transitions(Z, n, ell, epsilon, eV, gridshape, gridsize, order=order, contr=contr)
    )
    np.save(fname, Hn0s)
    return Hn0s


# def scan_fft_slices_2d(I4d, m_list):
#     """
#     Compute scan FFT slices at integer reciprocal indices.

#     Parameters
#     ----------
#     I4d : ndarray
#         Shape (S_y, S_x, N, N)

#     m_list : array-like
#         Shape (2, n_m) or list of (m_y, m_x)

#     Returns
#     -------
#     dict[(m_y, m_x)] -> complex ndarray (N,N)
#     """

#     S_y, S_x, N, _ = I4d.shape

#     A = I4d.reshape(S_y, S_x, -1).astype(np.complex64)

#     j_y = np.arange(S_y)
#     j_x = np.arange(S_x)

#     out = {}

#     for m_y, m_x in m_list.T:

#         phase_y = np.exp(
#             -2j * np.pi * m_y * j_y / S_y
#         ).astype(np.complex64)

#         phase_x = np.exp(
#             -2j * np.pi * m_x * j_x / S_x
#         ).astype(np.complex64)

#         F = np.einsum(
#             'j,k,jkn->n',
#             phase_y,
#             phase_x,
#             A
#         )

#         out[(int(m_y), int(m_x))] = F.reshape(N, N)

#     return out



def simulate_efstem_vacuum(
    N, L, eV, app_mrad, dopants, scan_shape,
    Z=26, n=1, ell=0, epsilon=10,
    order=1, contr=1,
    device="cuda", batch=256, verbose=True, df=0,
):
    """Energy-filtered 4D-STEM dataset for dopants embedded in vacuum.

    dopants : list of (y0, x0, z0) in Angstrom.  Each entry is an independent
              atom -> incoherent addition of intensity.
    scan_shape : (Sy, Sx), scan covers the full field of view [0, L).

    Returns I4d [Sy, Sx, N, N] float32 (detector in unshifted q-space order).

    Note: in vacuum the propagation from the dopant to the exit face is a pure
    phase in q-space and does not change |psi(q)|^2, so it is omitted.
    """
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    lam = wavelength(eV)

    qy, qx = pyms.q_space_array([N, N], [L, L])
    q2 = qy ** 2 + qx ** 2

    probe = pyms.focused_probe([N, N], [L, L], eV, app_mrad, df=df, qspace=True)
    Hn0s = get_Hn0s_cached(Z, n, ell, epsilon, eV, [N, N], [L, L], order=order, contr=contr)

    probe_t = torch.as_tensor(probe, dtype=torch.complex64, device=dev)
    qy_t = torch.as_tensor(qy, dtype=torch.float32, device=dev)
    qx_t = torch.as_tensor(qx, dtype=torch.float32, device=dev)
    q2_t = torch.as_tensor(q2, dtype=torch.float32, device=dev)

    # per-dopant: transition potentials shifted to the dopant column
    dop_H = []
    dop_z = []
    for (y0, x0, z0) in dopants:
        iy, ix = int(round(y0 / L * N)) % N, int(round(x0 / L * N)) % N
        H = torch.as_tensor(
            np.roll(Hn0s, (iy, ix), axis=(-2, -1)), dtype=torch.complex64, device=dev
        )
        dop_H.append(H)
        dop_z.append(z0)

    Sy, Sx = scan_shape
    Ry = (np.arange(Sy) * L / Sy).astype(np.float64)
    Rx = (np.arange(Sx) * L / Sx).astype(np.float64)
    RY, RX = np.meshgrid(Ry, Rx, indexing="ij")
    pos = np.stack([RY.ravel(), RX.ravel()], axis=1)  # [n_probes, 2]
    n_probes = len(pos)

    I4d = np.zeros((n_probes, N, N), dtype=np.float32)

    rng = range(0, n_probes, batch)
    if verbose:
        from tqdm import tqdm
        rng = tqdm(rng, desc="probe batches")

    for b0 in rng:
        b1 = min(b0 + batch, n_probes)
        ry = torch.as_tensor(pos[b0:b1, 0], dtype=torch.float32, device=dev)[:, None, None]
        rx = torch.as_tensor(pos[b0:b1, 1], dtype=torch.float32, device=dev)[:, None, None]
        ramp = torch.exp(-2j * np.pi * (qy_t * ry + qx_t * rx))

        acc = torch.zeros((b1 - b0, N, N), dtype=torch.float32, device=dev)
        for H, z0 in zip(dop_H, dop_z):
            wav_q = probe_t * ramp * torch.exp(-1j * np.pi * lam * z0 * q2_t)
            wav_r = torch.fft.ifft2(wav_q)
            # [n_trans, B, N, N]
            out = torch.fft.fft2(wav_r[None] * H[:, None])
            acc += out.abs().pow(2).sum(dim=0)

        I4d[b0:b1] = acc.cpu().numpy()

    return I4d.reshape(Sy, Sx, N, N)


def simulate_efstem_crystal(
    structure_file, tiling, n_cells, subslices,
    N, eV, app_mrad, dopants, scan_shape,
    Z=26, n=1, ell=0, epsilon=10, channel_cum=1.0,
    specimen_tilt=[0, 0],
    device="cuda", batch=64, verbose=True, df=0,
):
    """Energy-filtered 4D-STEM dataset for dopants embedded in a crystal.

    The probe is propagated with full multislice; at the slice nearest each
    dopant depth the current (dynamical) wave is multiplied by the shifted
    transition potentials and the inelastic branch is propagated with full
    multislice to the exit face.  Channels add incoherently.

    dopants : list of (y0, x0, z0) with y0,x0 in Angstrom (within the tiled
              cell) and z0 in Angstrom from the entrance face.
    Returns (I4d [Sy,Sx,N,N] float32, meta dict)
    """
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    lam = wavelength(eV)

    struc = pyms.structure.fromfile(structure_file)
    uc = np.array(struc.unitcell, dtype=float)
    L_y, L_x = uc[0] * tiling[0], uc[1] * tiling[1]
    c = uc[2]
    t = c * n_cells

    P, T = pyms.multislice_precursor(
        struc, [N, N], eV, subslices, tiling, displacements=False, nT=1,
        specimen_tilt=specimen_tilt, tilt_units="mrad",
        showProgress=False,
    )
    T = np.asarray(T.squeeze().cpu().numpy())  # [n_sub, N, N]
    n_sub = len(subslices)
    # per-subslice propagators (pyms returns one per subslice)
    P = np.asarray(P)
    if P.ndim == 2:
        P = np.repeat(P[None], n_sub, axis=0)

    T_t = torch.as_tensor(T, dtype=torch.complex64, device=dev)
    P_t = torch.as_tensor(P, dtype=torch.complex64, device=dev)

    probe = pyms.focused_probe([N, N], [L_y, L_x], eV, app_mrad, df=0, qspace=True)
    probe_t = torch.as_tensor(probe, dtype=torch.complex64, device=dev)

    qy, qx = pyms.q_space_array([N, N], [L_y, L_x])
    qy_t = torch.as_tensor(qy, dtype=torch.float32, device=dev)
    qx_t = torch.as_tensor(qx, dtype=torch.float32, device=dev)

    Hn0s = get_Hn0s_cached(Z, n, ell, epsilon, eV, [N, N], [L_y, L_x])
    if channel_cum < 1.0:
        w = (np.abs(Hn0s) ** 2).sum(axis=(-2, -1))
        order = np.argsort(w)[::-1]
        keep = order[: int(np.searchsorted(np.cumsum(w[order]) / w.sum(), channel_cum) + 1)]
        Hn0s = Hn0s[keep]
        if verbose:
            print(f"keeping {len(keep)}/{len(w)} transition channels "
                  f"({100*channel_cum:.0f}% of weight)")

    # slice boundaries in Angstrom: global slice index s (0..n_cells*n_sub-1)
    # wave after global slice s has traversed depth (cell + subslice fraction)
    sub = np.asarray(subslices, dtype=float)
    slice_end_depth = np.concatenate(
        [ (ic + sub) * c for ic in range(n_cells) ]
    )  # depth after each global slice
    n_slices_tot = n_cells * n_sub

    # map each dopant to the slice boundary closest to its requested depth
    dop = []
    for (y0, x0, z0) in dopants:
        s_idx = int(np.argmin(np.abs(slice_end_depth - z0)))
        iy = int(round(y0 / L_y * N)) % N
        ix = int(round(x0 / L_x * N)) % N
        H = torch.as_tensor(
            np.roll(Hn0s, (iy, ix), axis=(-2, -1)), dtype=torch.complex64, device=dev
        )
        dop.append((s_idx, H, slice_end_depth[s_idx]))

    Sy, Sx = scan_shape
    Ry = (np.arange(Sy) * L_y / Sy).astype(np.float64)
    Rx = (np.arange(Sx) * L_x / Sx).astype(np.float64)
    RY, RX = np.meshgrid(Ry, Rx, indexing="ij")
    pos = np.stack([RY.ravel(), RX.ravel()], axis=1)
    n_probes = len(pos)

    I4d = np.zeros((n_probes, N, N), dtype=np.float32)
    I4d_elastic = np.zeros((n_probes, N, N), dtype=np.float32)

    rng = range(0, n_probes, batch)
    if verbose:
        from tqdm import tqdm
        rng = tqdm(rng, desc="probe batches")

    for b0 in rng:
        b1 = min(b0 + batch, n_probes)
        ry = torch.as_tensor(pos[b0:b1, 0], dtype=torch.float32, device=dev)[:, None, None]
        rx = torch.as_tensor(pos[b0:b1, 1], dtype=torch.float32, device=dev)[:, None, None]
        ramp = torch.exp(-2j * np.pi * (qy_t * ry + qx_t * rx))

        wav = torch.fft.ifft2(probe_t * ramp)  # real space, [B,N,N]
        acc = torch.zeros((b1 - b0, N, N), dtype=torch.float32, device=dev)

        for s in range(n_slices_tot):
            isub = s % n_sub
            wav = torch.fft.ifft2(torch.fft.fft2(wav * T_t[isub]) * P_t[isub])

            for (s_idx, H, _) in dop:
                if s_idx == s:
                    branch = wav[None] * H[:, None]  # [n_trans,B,N,N]
                    for s2 in range(s + 1, n_slices_tot):
                        isub2 = s2 % n_sub
                        branch = torch.fft.ifft2(
                            torch.fft.fft2(branch * T_t[isub2]) * P_t[isub2]
                        )
                    acc += torch.fft.fft2(branch).abs().pow(2).sum(dim=0)

        I4d[b0:b1] = acc.cpu().numpy()
        I4d_elastic[b0:b1] = torch.fft.fft2(wav).abs().pow(2).cpu().numpy()

    meta = dict(
        L_y=L_y, L_x=L_x, t=t, lam=lam,
        dopant_slice_depths=[float(d[2]) for d in dop],
    )
    return I4d.reshape(Sy, Sx, N, N), I4d_elastic.reshape(Sy, Sx, N, N), meta


# ----------------------------------------------------------------------------
# Analysis: depth spectra from I(R, q)
# ----------------------------------------------------------------------------

def scan_fft_slices(I4d, m_list):
    """Detector slices of the scan-FFT at Q = (0, m/L_x) for each m in m_list,
    as a dict {m: [N,N] complex64}.  Computed as an explicit contraction to
    avoid materializing the full complex 4D FFT (tens of GB)."""
    Sy, Sx, N, _ = I4d.shape
    # FFT over Ry evaluated at Qy=0 is a plain sum over rows
    A = I4d.sum(axis=0).reshape(Sx, -1).astype(np.complex64)  # [Sx, N*N]
    m_arr = np.asarray(m_list)
    ph = np.exp(-2j * np.pi * np.outer(m_arr, np.arange(Sx)) / Sx).astype(np.complex64)
    out_all = ph @ A  # [n_m, N*N]
    return {int(m): out_all[i].reshape(N, N) for i, m in enumerate(m_arr)}


def depth_spectrum(sl, N, L_y, L_x, eV, app_mrad, mQ,
                   row_frac=0.5, pad=1.05, zero_pad=8, window=None):
    """Extract the depth spectrum at scan spatial frequency Q = mQ / L_x from
    the detector slice sl = I_hat(Qy=0, Qx=mQ/L_x, q) (unshifted q order).

    For every detector row qy (|qy| <= row_frac*qmax) take the complex signal
    s(qx) over the qx window where both q and q-Q lie inside the aperture,
    FFT along qx and convert frequency to depth via  nu = lambda * z * Q.

    Returns dict with z axis (Angstrom), averaged |spectrum|, and geometry info.
    """
    lam = wavelength(eV)
    qmax = app_mrad * 1e-3 / lam
    Q = mQ / L_x

    qy, qx = pyms.q_space_array([N, N], [L_y, L_x])
    qy1 = np.fft.fftshift(qy[:, 0])
    qx1 = np.fft.fftshift(qx[0, :])
    sl = np.fft.fftshift(sl)

    # common qx window so every row is the same uniform sequence
    qy_lim = row_frac * qmax
    half = np.sqrt(max(qmax ** 2 - qy_lim ** 2, 0.0)) / pad
    qx_lo, qx_hi = Q - half, half
    col_mask = (qx1 >= qx_lo) & (qx1 <= qx_hi)
    row_mask = np.abs(qy1) <= qy_lim
    if col_mask.sum() < 8:
        raise ValueError("qx window too small; reduce mQ or row_frac")

    sig = sl[np.ix_(row_mask, col_mask)]  # [n_rows, M] complex
    qx_win = qx1[col_mask]
    M = sig.shape[1]
    dqx = qx_win[1] - qx_win[0]

    if window == "hann":
        w = np.hanning(M)[None, :]
        sig = sig * w

    Mz = M * zero_pad
    S = np.fft.fft(sig, n=Mz, axis=1)
    # fringe exp(+2*pi*i * lam*z*Q * qx) -> FFT peak at frequency nu = lam*z*Q
    nu = np.fft.fftfreq(Mz, d=dqx)
    z_axis = nu / (lam * Q)

    spec = np.abs(S).mean(axis=0)

    order = np.argsort(z_axis)
    W = qx_hi - qx_lo
    return dict(
        z=z_axis[order], spec=spec[order], Q=Q, W=W,
        dz_rayleigh=1.0 / (lam * Q * W),
        z_nyquist=1.0 / (2 * lam * Q * dqx),
        n_rows=int(row_mask.sum()), M=M,
        signal=sig, qx=qx_win,
    )



def depth_spectrum_ave_Qy(sl, N, L_y, L_x, eV, app_mrad, mQ,
                   row_frac=0.5, pad=1.05, zero_pad=8, window=None):
    """Extract the depth spectrum at scan spatial frequency Qx = mQ / L_x,
    averaging over ALL available scan-Qy slices for improved SNR.

    Parameters
    ----------
    sl : ndarray, shape (N_Qy, N, N), complex
        Detector slices  I_hat(Qy, Qx=mQ/L_x, q)  in numpy FFT order on all
        three axes (Qy=0, qy=0, qx=0 at index 0). For each Qy the scan
        vector is Q = (Qx, Qy).
    N : int
        Detector grid size (pixels per side).
    L_y, L_x : float
        Scan field of view in y and x (Angstrom). Sets the scan-frequency
        grid  Q = m / L  on both axes.
    eV : float
        Beam energy (eV).
    app_mrad : float
        Aperture half-angle (mrad).
    mQ : int
        Index of the x scan frequency:  Qx = mQ / L_x.
    row_frac : float
        Fraction of the per-Qy aperture-overlap qy extent to keep (controls
        how narrow the common-qx window is per slice).
    pad : float
        Additional shrink factor on the qx window (edge guard).
    zero_pad : int
        FFT zero-padding factor along qx.
    window : str or None
        'hann', 'blackman', 'kaiser', or None (rectangular).

    Returns
    -------
    dict with keys
        z             : 1D depth axis (Angstrom), ascending.
        spec          : 1D averaged |spectrum| on `z`.
        Q             : Qx = mQ / L_x.
        W             : qx window width of the Qy=0 slice (Angstrom^-1).
        W_eff         : median qx window width across used Qy slices.
        dz_rayleigh   : 1 / (lam * Qx * W)            (Qy=0 slice).
        dz_rayleigh_eff : 1 / (lam * Qx * median(W)) (typical slice).
        z_nyquist     : 1 / (2 * lam * Qx * dqx)     (Qy=0 slice).
        n_rows        : n_rows of the Qy=0 slice (backward-compat name).
        n_rows_total  : total rows summed across all used Qy slices.
        n_Qy          : number of Qy slices actually used.
        M             : number of qx samples in the Qy=0 slice.
        signal        : complex chord signal of the Qy=0 slice [n_rows, M].
        qx            : qx axis of the Qy=0 slice.
        Qys_used      : 1D array of Qy values that survived the overlap test.
        per_Qy        : list of per-slice geometry dicts.

    Theory
    ------
    From Eq. (11) of the corrected-theory notes, the scan-FT slice at
    Q = (Qx, Qy) carries (up to a slowly varying envelope)
        I_hat(Q,q) ~ exp(i*pi*lam*z0*(2 q·Q + Q^2))
                   = exp(2*pi*i*(lam*z0*Qx)*qx)        # fringe in qx
                   * exp(i*pi*lam*z0*(2 qy*Qy + Q^2))  # const phase per row
    so for fixed detector row qy the signal is a complex exponential in qx
    with frequency  nu = lam*z0*Qx  ->  z0 = nu / (lam*Qx),  INDEPENDENT of Qy.
    The per-row constant phase is removed by taking |FFT| before averaging,
    which lets us stack magnitudes across both detector rows and Qy slices.
    Each Qy slice has its own aperture-overlap window (q and q-Q both inside
    the aperture), which narrows as |Qy| grows; spectra are resampled onto a
    common z grid (linear interpolation) before |spectra| are averaged.
    """
    lam = wavelength(eV)
    qmax = app_mrad * 1e-3 / lam
    Qx = mQ / L_x
    if Qx == 0:
        raise ValueError("mQ must be nonzero: Qx=0 carries no depth information.")

    # ---- detector q-space axes ------------------------------------------------
    qy_det, qx_det = pyms.q_space_array([N, N], [L_y, L_x])
    qy1 = np.fft.fftshift(qy_det[:, 0])
    qx1 = np.fft.fftshift(qx_det[0, :])

    # ---- input checks and FFT shifts -----------------------------------------
    sl = np.asarray(sl)
    if sl.ndim != 3:
        raise ValueError(
            f"sl must be 3D (N_Qy, N, N); got shape {sl.shape}. Pass the full "
            f"I_hat(Qy, Qx=mQ/L_x, q) slice.")
    sl = np.fft.fftshift(sl, axes=(-2, -1))           # detector axes only
    N_Qy = sl.shape[0]
    Qy_vals = np.fft.fftshift(np.fft.fftfreq(N_Qy, d=L_y / N_Qy))
    sl = np.fft.fftshift(sl, axes=(0,))               # scan-Qy axis

    # ---- per-Qy processing ----------------------------------------------------
    spectra = []   # list of (z_axis_sorted_ascending, |spec|_sorted)
    info = []
    sig0, qx0, d0 = None, None, None                  # Qy=0 backward-compat

    for iQy, Qy in enumerate(Qy_vals):
        Qmag = float(np.hypot(Qx, Qy))
        # Need the two aperture discs (centred at 0 and at Q) to overlap.
        if Qmag >= 2 * qmax * 0.999:
            continue
        # qy extent of the lens-shaped overlap: centre Qy/2,
        # half-width  qmax - |Qy|/2  (intersection of two discs in qy).
        qy_overlap_half = qmax - abs(Qy) / 2.0
        if qy_overlap_half <= 0:
            continue
        qy_center = Qy / 2.0
        qy_lim = row_frac * qy_overlap_half
        row_mask = np.abs(qy1 - qy_center) <= qy_lim
        n_rows = int(row_mask.sum())
        if n_rows < 2:
            continue
        qy_rows = qy1[row_mask]

        # Per-row qx overlap = intersection of  [-h1, h1]  and  [Qx-h2, Qx+h2]
        #   h1 = sqrt(qmax^2 - qy^2)            (disc centred at 0)
        #   h2 = sqrt(qmax^2 - (qy-Qy)^2)       (disc centred at Q)
        h1 = np.sqrt(np.maximum(qmax**2 - qy_rows**2, 0.0))
        h2 = np.sqrt(np.maximum(qmax**2 - (qy_rows - Qy)**2, 0.0))
        qx_lo = np.maximum(-h1, Qx - h2).max()
        qx_hi = np.minimum( h1, Qx + h2).min()
        if not (np.isfinite(qx_lo) and np.isfinite(qx_hi)) or qx_hi <= qx_lo:
            continue
        # Shrink by `pad` for an edge guard.
        c    = 0.5 * (qx_lo + qx_hi)
        half = 0.5 * (qx_hi - qx_lo) / pad
        col_mask = (qx1 >= c - half) & (qx1 <= c + half)
        M = int(col_mask.sum())
        if M < 8:
            continue

        sig = sl[iQy][np.ix_(row_mask, col_mask)]      # [n_rows, M] complex
        qx_win = qx1[col_mask]
        dqx = qx_win[1] - qx_win[0]

        # Apodization
        if   window == "hann":     w = np.hanning(M)[None, :]
        elif window == "blackman": w = np.blackman(M)[None, :]
        elif window == "kaiser":   w = np.kaiser(M, beta=10)[None, :]
        else:                      w = None
        if w is not None:
            sig = sig * w

        # FFT along qx -> depth
        Mz = M * zero_pad
        S  = np.fft.fft(sig, n=Mz, axis=1)
        nu = np.fft.fftfreq(Mz, d=dqx)
        z_axis = nu / (lam * Qx)                # same formula for every Qy
        spec = np.abs(S).mean(axis=0)           # |FFT|, averaged over rows

        o = np.argsort(z_axis)
        spectra.append((z_axis[o], spec[o]))
        info.append(dict(
            iQy=iQy, Qy=float(Qy), M=M, dqx=float(dqx),
            W=float(2 * half), n_rows=n_rows,
            row_mask=row_mask, col_mask=col_mask,
            qx_lo=float(c - half), qx_hi=float(c + half),
        ))
        if abs(Qy) < 1e-12 and sig0 is None:
            sig0, qx0, d0 = sig, qx_win, info[-1]

    if not spectra:
        raise ValueError("No usable Qy slices (aperture overlap empty for all Qy).")

    # ---- resample onto a common z grid and average ----------------------------
    # All spectra span the same z range  ±1/(2*lam*Qx*dqx)  (dqx is the detector
    # qx spacing, constant across Qy), but with different sampling densities
    # (M, hence Mz, varies). Pick the finest grid and linearly interp the rest.
    best  = max(range(len(spectra)), key=lambda i: spectra[i][0].size)
    z_ref = spectra[best][0]                            # already sorted ascending

    spec_sum = np.zeros_like(z_ref)
    for z_ax, sp in spectra:
        # z_ax is already sorted ascending; sp aligned to it.
        spec_sum += np.interp(z_ref, z_ax, sp, left=0.0, right=0.0)
    spec_avg = spec_sum / len(spectra)

    # ---- backward-compat outputs (prefer the Qy=0 slice) ----------------------
    if d0 is None:
        d0   = info[0]
        sig0 = sl[d0['iQy']][np.ix_(d0['row_mask'], d0['col_mask'])]
        qx0  = qx1[d0['col_mask']]

    Ws = np.array([d['W'] for d in info])

    return dict(
        z=z_ref,
        spec=spec_avg,
        Q=Qx,
        W=d0['W'],
        W_eff=float(np.median(Ws)),
        dz_rayleigh=1.0 / (lam * Qx * d0['W']),
        dz_rayleigh_eff=1.0 / (lam * Qx * float(np.median(Ws))),
        z_nyquist=1.0 / (2 * lam * Qx * d0['dqx']),
        n_rows=d0['n_rows'],
        n_rows_total=int(sum(d['n_rows'] for d in info)),
        n_Qy=len(info),
        M=d0['M'],
        signal=sig0,
        qx=qx0,
        Qys_used=np.array([d['Qy'] for d in info]),
        per_Qy=info,
    )
