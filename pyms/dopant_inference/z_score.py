"""Poisson z-score maps for EELS spectrum images."""

import numpy as np
from .background import estimate_background
from .eels_model import convolve_gaussian


def compute_z_map(data, a_hat, b_hat, t_hat, signal_mask):
    """Compute the Poisson edge score at each scan pixel.

    Data is ordered (energy, row, column).

    z_xy = sum_e delta_xye * (t_e / b_e) / sqrt(a_hat * sum_e t_e^2/b_e)

    where delta_xye = k_xye - a_hat_xy * b_hat_e

    Returns
    -------
    z_map : (row, column)
    """
    t_ew = t_hat[signal_mask]   # (nEw,)
    b_ew = b_hat[signal_mask]   # (nEw,)
    t_tilde = t_ew / b_ew       # effective template, down-weights high-BG channels

    delta = data[signal_mask] - a_hat[None,:, :] * b_ew[:,None,None]

    numerator   = (delta * t_tilde[:,None,None]).sum(axis=0)        # (row, column)
    var_scale   = (t_ew**2 / b_ew).sum()                               # scalar
    denominator = np.sqrt(a_hat * var_scale)                           # (row, column)

    return numerator / np.where(denominator > 0, denominator, np.inf)


def perform_z_stat_inference(
    data,
    eels_model,
    pre_edge_window,
    kernel_width,
) -> dict:
    """Fit the pre-edge background and return raw and Gaussian-smoothed scores.

    The Gaussian kernel width is the standard deviation in the same units
    as the model field of view.
    """
    background_fits = estimate_background(
        data,
        energy_loss_axis=eels_model.energy_loss_axis,
        background_window=pre_edge_window,
        signal_window=eels_model.signal_window,
    )

    z_map = compute_z_map(
        data,
        a_hat=background_fits['A_means'],
        b_hat=background_fits['bkg_mean_global'] / background_fits['A_global'],
        t_hat=background_fits['edge_template'],
        signal_mask=background_fits['signal_mask'],
    )

    z_map_blurred = convolve_gaussian(z_map, z_map.shape, eels_model.rsize, kernel_width)

    return {
        'z_map': z_map,
        'z_map_blurred': z_map_blurred,
    }
