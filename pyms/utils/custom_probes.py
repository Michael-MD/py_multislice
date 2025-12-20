import numpy as np
import pyms


def make_custom_contrast_transfer_function(
    pix_dim,
    real_dim,
    eV,
    app,
    optic_axis=[0, 0],
    aperture_shift=[0, 0],
    tilt_units="mrad",
    df=0,
    aberrations=[],
    q=None,
    app_units="mrad",
    custom_mask=None,
    mask_kwargs={},
):
    # Make reciprocal space array
    if q is None:
        q = pyms.q_space_array(pix_dim, real_dim[:2])

    # Get  electron wave number (inverse of wavelength)
    k = pyms.wavev(eV)

    # Convert tilts to units of inverse Angstrom
    optic_axis_ = pyms.convert_tilt_angles(
        optic_axis, tilt_units, real_dim, eV, invA_out=True
    )
    aperture_shift_ = pyms.convert_tilt_angles(
        aperture_shift, tilt_units, real_dim, eV, invA_out=True
    )

    if app is None:
        app_ = np.amax(np.abs(q))
    else:
        # Get aperture size in units of inverse Angstrom
        app_ = pyms.convert_tilt_angles(app, app_units, real_dim, eV, invA_out=True)

    # Initialize the array to contain the CTF
    CTF = np.zeros(pix_dim, dtype=complex)

    # Calculate the magnitude of the reciprocal lattice grid
    # qarray1 accounts for a shift of the optic axis
    qarray1 = np.sqrt(
        np.square(q[0] - optic_axis_[0]) + np.square(q[1] - optic_axis_[1])
    )

    # qarray2 accounts for a shift of both the optic axis and the aperture
    qarray2 = np.square(q[0] - optic_axis_[0] - aperture_shift_[0]) + np.square(
        q[1] - optic_axis_[1] - aperture_shift_[1]
    )

    # Calculate azimuth of reciprocal space array in case it is required for
    # aberrations
    qphi = np.arctan2(q[0] - optic_axis_[0], q[1] - optic_axis_[1])

    # Only calculate CTF for region within the aperture

    mask = custom_mask(q[0] - optic_axis_[0] - aperture_shift_[0], q[1] - optic_axis_[1] - aperture_shift_[1], app=app_, mask_kwargs=mask_kwargs)

    CTF = np.exp(-1j * pyms.chi(qarray1, qphi, 1.0 / k, df, aberrations)) * mask
    # mask = mask.astype(bool)
    # CTF[~mask] = 0
    return CTF


def custom_probe(
    gridshape,
    rsize,
    eV,
    app,
    beam_tilt=[0, 0],
    aperture_shift=[0, 0],
    tilt_units="mrad",
    df=0,
    aberrations=[],
    q=None,
    app_units="mrad",
    qspace=False,
    mask_kwargs={},
    num_rings=2,
    width_deg=30,
    custom_mask=None,
):
    probe = make_custom_contrast_transfer_function(
        gridshape,
        rsize,
        eV,
        app,
        beam_tilt,
        aperture_shift,
        tilt_units,
        df,
        aberrations,
        q,
        app_units,
        custom_mask=custom_mask,
        mask_kwargs=mask_kwargs,
    )

    # Normalize the STEM probe so that its sum-squared intensity is unity
    probe *= np.sqrt(np.prod(gridshape)) / np.sqrt(np.sum(np.square(np.abs(probe))))

    # Return real or diffraction space probe depending on user preference
    if not qspace:
        return np.fft.ifft2(probe)
    return probe


# ============= bullseye probe =============
def bullseye_mask(qx, qy, app, mask_kwargs=None):

    width_deg = mask_kwargs['width_deg']
    num_rings = mask_kwargs['num_rings']

    qarray2 = qx**2 + qy**2
    r = np.sqrt(qarray2)
    theta = np.arctan2(qy, qx) * 180 / np.pi # range [-180, 180]

    ring_width = app / num_rings

    mask = np.zeros_like(qarray2, dtype=np.float32)

    # make rings
    for i in range(0, num_rings):
        ring_mask = (r > ring_width * (i+.5)) & (r < ring_width * (i+1))

        mask[ring_mask] = 1

    # make quadrants
    def inbetween(theta, lower, upper):
        return (theta > lower) & (theta < upper)
    
    half_width = width_deg / 2

    mask_quad = (
        inbetween(theta, -half_width, half_width)                # around 0°
        | inbetween(theta, 90 - half_width, 90 + half_width)     # around 90°
        # | inbetween(theta, -180 + half_width, 180 - half_width) # around -180°
        | ((theta > 180 - half_width) | (theta < -180 + half_width))
        | inbetween(theta, -90 - half_width, -90 + half_width)   # around -90°
    )

    mask[mask_quad] = 0

    mask = mask > 0
    mask = np.clip(mask, 0, 1)

    return mask


def bullseye_probe(*args, **kwargs):

    return custom_probe(
        *args, **kwargs,
        mask_kwargs={
            'num_rings': 2,
            'width_deg': 30,
        },
        custom_mask=bullseye_mask,
    )



# ============= bessel probe ============= 
def bessel_mask(qx, qy, app, mask_kwargs=None):
    """
    Reciprocal-space mask for a Bessel beam.
    
    Parameters
    ----------
    qx, qy : 2D numpy arrays
        Reciprocal-space grid.
    app : float
        Aperture angle in radians (sets transverse k).
    mask_kwargs : dict
        Needs keys:
            'nu' : topological charge (order of Bessel beam)
            'ring_width' : thickness of the ring in reciprocal space
    """
    nu = mask_kwargs.get('nu', 0)
    eV = mask_kwargs.get('eV')
    k0 = pyms.wavev(eV)
    ring_width = mask_kwargs.get('ring_width', 0.005 * k0)

    # cylindrical coordinates in reciprocal space
    rho_q = np.sqrt(qx**2 + qy**2)
    phi_q = np.arctan2(qy, qx)

    # transverse momentum set by aperture angle
    k_rho = k0 * np.sin(app / k0)

    # make a ring aperture around k_rho
    ring = np.logical_and(rho_q > k_rho - ring_width/2,
                          rho_q < k_rho + ring_width/2)

    # azimuthal phase factor e^{i n phi}
    phase = np.exp(1j * nu * phi_q)

    mask = ring.astype(float) * phase

    return mask


def bessel_probe(*args, **kwargs):
    nu = kwargs['nu']
    kwargs.pop("nu", None)
    return custom_probe(
        *args, **kwargs,
        mask_kwargs={
            'nu': nu,
            'eV': kwargs['eV'],
        },
        custom_mask=bessel_mask,
    )