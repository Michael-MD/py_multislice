"""Pre-edge power-law fit and per-pixel Poisson amplitude estimates.

Collected from paper_d_figures/inference_utils_redone/background_utils.py.
"""

import numpy as np
from .eels_model import take_by_value


def fit_power_law(E, y):
    """
    Fit y = A * E^{-gamma} via least-squares in log-space.
    Works on 1-D arrays; for vectorised fits use fit_power_law_map.
    """
    E, y = np.asarray(E, float), np.asarray(y, float)
    if np.any(E <= 0) or np.any(y <= 0):
        raise ValueError("E and y must be strictly positive for log fit.")
    X = np.log(E)
    Y = np.log(y)
    m, b = np.linalg.lstsq(np.vstack([X, np.ones_like(X)]).T, Y, rcond=None)[0]
    return np.exp(b), -m


def estimate_background(d_raw, energy_loss_axis, background_window, signal_window) -> dict:


    print('WARNING: assuming first dimension is energy.')


    E_bg  = take_by_value(energy_loss_axis, background_window, coords=energy_loss_axis)
    y_bg  = take_by_value(d_raw.sum((-2, -1)), background_window, coords=energy_loss_axis)

    signal_mask = (
        (energy_loss_axis >= signal_window[0]) &
        (energy_loss_axis <= signal_window[1])
    )

    A_global, gamma = fit_power_law(E_bg, y_bg)


    bkg_mean_global = A_global * energy_loss_axis**-gamma
    bkg_pre_edge = take_by_value(bkg_mean_global, background_window, coords=energy_loss_axis)
    B        = bkg_pre_edge.sum()
    A_means  = A_global * take_by_value(d_raw, background_window, axis=0,
                                         coords=energy_loss_axis).sum(0) / B
    A_stds   = np.sqrt(A_global * A_means / B)

    print(f"Power-law fit — A={A_global:.3e}, γ={gamma:.4f}")

    # extract edge template
    S_acc = d_raw.sum((-2,-1))
    R = np.maximum(S_acc - bkg_mean_global, 0.0)
    t_hat = np.zeros_like(energy_loss_axis)
    peak = R[signal_mask].max()
    if peak > 0:
        t_hat[signal_mask] = R[signal_mask] / peak


    return {
        'A_global': A_global,
        'gamma': gamma,
        'A_means': A_means,
        'A_stds': A_stds,
        'bkg_mean_global': bkg_mean_global,
        'bkg_pre_edge': bkg_pre_edge,
        'edge_template': t_hat,
        'signal_mask': signal_mask,
    }
