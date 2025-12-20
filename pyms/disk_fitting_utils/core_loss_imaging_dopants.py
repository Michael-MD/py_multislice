import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
import pyms

from pyms.utils.doping_utils import (
    EFSTEM_MS_doping_proper_doping_redone,
)

########################
# --- UTILITIES --- #
########################

def round_even(n):
    """Round to the nearest even integer."""
    return int(np.floor(n)) if np.floor(n) % 2 == 0 else int(np.ceil(n))


def crop_image_center_np(image, crop_width, crop_height):
    """Crop a numpy image around its center."""
    img_height, img_width = image.shape[:2]
    cx, cy = img_width // 2, img_height // 2
    left, right = cx - crop_width // 2, cx + crop_width // 2
    upper, lower = cy - crop_height // 2, cy + crop_height // 2
    return image[upper:lower, left:right]


def perform_projection_correction(core_loss_tem, zero_loss_tem, epsilon=1e-10):
    """Numerically stable projection correction."""
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = core_loss_tem / (zero_loss_tem + epsilon)
        result = np.log1p(ratio)
        return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)


########################
# --- SCAN / PROBE --- #
########################

def make_scan_posns(R_gridshape_x, R_gridshape_y, padding_3d, tiling=[1,1], scaling_factor=1):
    """Generate scan positions for a STEM simulation."""
    R_gridshape = [R_gridshape_x, R_gridshape_y]
    offset = np.floor(np.asarray(padding_3d) / 2)

    scan_posns = np.squeeze([
        [
            [
                i + offset[0]/padding_3d[0]/scaling_factor,
                j + offset[1]/padding_3d[1]/scaling_factor,
            ]
            for j in np.linspace(0, 1/(tiling[1]*padding_3d[1]/scaling_factor), R_gridshape[1], endpoint=False)
        ]
        for i in np.linspace(0, 1/(tiling[0]*padding_3d[0]/scaling_factor), R_gridshape[0], endpoint=False)
    ])
    return scan_posns


def make_shifted_probes(
    R_gridshape_x, R_gridshape_y, gridshape, rsize, eV, app, aperture_shift,
    qspace_out, df=0, tiling=[1,1], scan_start=[0,0], scan_end=[1,1],
    scan_posns=None, aberrations=[], probe_function=pyms.focused_probe
):
    """Generate probe wavefunctions shifted to different scan positions."""
    if scan_posns is None:
        scan_posns = make_scan_posns(R_gridshape_x, R_gridshape_y, [1,1,1])
        scan_posns = scan_posns * (np.asarray(scan_end) - scan_start) + scan_start

    probe = probe_function(
        gridshape, rsize[:2], eV, app, df=df, aperture_shift=aperture_shift,
        tilt_units="mrad", qspace=True, aberrations=aberrations,
    )

    probe_ = pyms.ensure_torch_array(probe, device='cpu')
    probes_shifted = np.empty([scan_posns.shape[0], *gridshape], dtype=np.complex128)

    for i, scan_posn in enumerate(scan_posns):
        probes_shifted[i] = pyms.fourier_shift_torch(
            probe_, scan_posn * gridshape, qspace_in=True, qspace_out=qspace_out, dtype=float
        )

    return probes_shifted


def recombine_batches_into_tilt_series(array_list, R_gridshape_x, R_gridshape_y):
    """Combine image batches back into a tilt-series 2D array."""
    return np.concatenate(array_list, axis=1).squeeze().reshape((R_gridshape_x, R_gridshape_y))


########################
# --- SIMULATION --- #
########################

def core_loss_imaging_dopants(
        structure, 
        th, 
        tiling, 
        eV, 
        app,
        dopant_unitcell_locations, 
        dopant_unitcell_depths, 
        nT, 
        gridshape, 
        displacements, 
        ionized_species, 
        n, 
        ell, 
        epsilon, 
        order, 
        df,
        batch_size,
        R_gridshape_x=64,
        R_gridshape_y=64,
        aberrations=[], 
        subslices=[1],
        specimen_tilt=[0,0],
        aperture_shift=[0,0],
        Hn0=None, 
        contr=1,
        device='cuda',
    ):
    """Perform full EF-STEM inelastic simulation."""

    rsize = structure.unitcell[:2] * tiling
    
    # Generate scan positions
    scan_posns = make_scan_posns(R_gridshape_x, R_gridshape_y, [1,1,1])
    R_gridshape_x_compr, R_gridshape_y_compr = scan_posns.shape[:2]
    scan_posns = scan_posns.reshape((np.prod(scan_posns.shape[:2]), scan_posns.shape[-1]))

    # Allocate
    inelastic_batches_bf, inelastic_batches_abf, inelastic_batches_adf, inelastic_batches_haadf = [], [], [], []

    # Batch processing loop
    for index_start in tqdm(np.arange(0, scan_posns.shape[0], batch_size), desc="Inelastic Batches"):
        probes_shifted = make_shifted_probes(
            R_gridshape_x, R_gridshape_y, gridshape, rsize, eV, app,
            aperture_shift=aperture_shift, qspace_out=False, df=df,
            tiling=tiling, scan_start=[0,0], scan_end=[1,1],
            scan_posns=scan_posns[index_start:index_start + batch_size],
            aberrations=aberrations,
        )

        ef_doped_core_loss_direct_tem_p1 = EFSTEM_MS_doping_proper_doping_redone(
            structure=structure,
            th=th,
            tiling=tiling,
            eV=eV,
            dopant_unitcell_locations=dopant_unitcell_locations,
            dopant_unitcell_depths=dopant_unitcell_depths,
            nT=nT,
            gridshape=gridshape,
            probe_app=None, # doesn't matter since explicit probes are being passed in.
            probe_loc=[0,0],    # doesn't matter since explicit probes are being passed in.
            displacements=displacements,
            aberrations=aberrations,
            ionized_species=ionized_species,
            n=n,
            ell=ell,
            epsilon=epsilon,
            order=order,
            subslices=subslices,
            specimen_tilt=specimen_tilt,
            Hn0=Hn0,
            contr=contr,
            elastic_probe=probes_shifted[None],
            return_elastic_wavefield=False,
            df_index=None,
            device=device,
        )

        # Compute detectors
        inelastic_batches_bf.append((ef_doped_core_loss_direct_tem_p1 * pyms.make_detector(gridshape, rsize, eV, betamin=0, betamax=app)).sum((-2,-1)))
        inelastic_batches_abf.append((ef_doped_core_loss_direct_tem_p1 * pyms.make_detector(gridshape, rsize, eV, betamin=int(app/2), betamax=app)).sum((-2,-1)))
        inelastic_batches_adf.append((ef_doped_core_loss_direct_tem_p1 * pyms.make_detector(gridshape, rsize, eV, betamin=int(app*1.1), betamax=int(3*app))).sum((-2,-1)))
        inelastic_batches_haadf.append((ef_doped_core_loss_direct_tem_p1 * pyms.make_detector(gridshape, rsize, eV, betamin=int(3*app), betamax=int(7*app))).sum((-2,-1)))

    # Recombine to tilt series
    return {
        "bf": recombine_batches_into_tilt_series(inelastic_batches_bf, R_gridshape_x_compr, R_gridshape_y_compr),
        "abf": recombine_batches_into_tilt_series(inelastic_batches_abf, R_gridshape_x_compr, R_gridshape_y_compr),
        "adf": recombine_batches_into_tilt_series(inelastic_batches_adf, R_gridshape_x_compr, R_gridshape_y_compr),
        "haadf": recombine_batches_into_tilt_series(inelastic_batches_haadf, R_gridshape_x_compr, R_gridshape_y_compr),
    }
