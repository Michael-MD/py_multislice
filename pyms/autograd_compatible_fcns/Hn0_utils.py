
import torch
import pyms
from pyms.autograd_compatible_fcns.orbitalTorch import *
import re
from pyms.autograd_compatible_fcns.special import *
from pyms.autograd_compatible_fcns.special import _as_torch, spherical_jn_torch

def get_transitions_torch(Z, n, ell, epsilon, eV, gridshape, gridsize, order=1, contr=0.95, pref='orb', bound_orbital=None):
    """
    Calculate all ionization transition potentials for a particular target orbital.

    Parameters
    ----------
    Z : int
        Target atomic number
    n : int
        Target orbital principle quantum number
    ell : int
        Target orbital angular momentum quantum number
    epsilon : Optional
        Energy of continuum wavefunction, ie energy above ionization threshold
    eV : float
        Probe energy in electron volts
    gridshape : (2,) array_like
        Pixel size of the simulation grid
    gridsize : (2,) array_like
        The real space size of the simulation grid in Angstrom
    order : int,optional
        Largest change in orbital angular momentum quantum number, order = 1
        gives all dipole terms, order = 2 gives all quadropole terms etc.
    contr : float,optional
        threshold for rejection of ionization transition potential, eg. if
        contr == 0.95 an individual transition is rejected if it would
        contribute less than 5 % to the total signal
    """
    # Get orbital configuration in bound state
    orbital_configuration = pyms.full_orbital_filling(Z)

    # Free configuration is the bound orbital with one less electron, find this
    # orbital in the string and parse its current filling
    target_orbital_string = str(n) + pyms.orbitals[ell]
    current_filling = int(
        re.search(target_orbital_string + "([0-9]+)", orbital_configuration).group(1)
    )

    # Subtract one electron to get the new filling
    new_filling = current_filling - 1

    # Update the orbital configuration string to create the new orbital filling
    new_orbital_string = target_orbital_string + str(new_filling)
    target_orbital_string = target_orbital_string + str(current_filling)
    excited_configuration = orbital_configuration.replace(
        target_orbital_string, new_orbital_string
    )

    if bound_orbital is None:
        # Now generate the bound_orbital object using pfac
        bound_orbital = orbitalTorch(Z, orbital_configuration, n, ell, pref=pref)

    qnumberset = pyms.get_q_numbers_for_transition(bound_orbital.ell, order)

    transition_potentials = torch.empty((len(qnumberset), *gridshape), dtype=torch.complex128)

    # Loop over all excited states of interest
    for i, qnumbers in enumerate(qnumberset):
        lprime, mlprime, ml = qnumbers

        # Generate orbital for excited state using pfac
        excited_state = orbitalTorch(
            bound_orbital.Z, excited_configuration, 0, lprime, epsilon, pref
        )

        # Calculate transition potential for this escited state
        Hn0 = transition_potential_autograd(
            bound_orbital, excited_state, gridshape, gridsize, ml, mlprime, eV
        )
        

        # transition_potentials.append(Hn0)
        transition_potentials[i] = Hn0

    tot = torch.sum(torch.square(torch.abs(torch.tensor(transition_potentials))))

    # Reject orbitals which fall below the user-supplied threshold
    if tot == 0:
        return transition_potentials
    
    return torch.stack(
        [
            Hn0
            for Hn0 in transition_potentials
            if torch.sum(torch.abs(Hn0) ** 2) / tot >= 1 - contr
        ]
    )

def transition_potential_autograd(
    orb1,
    orb2,
    gridshape,
    gridsize,
    ml,
    mlprime,
    eV,
    bandwidth_limiting=2.0 / 3,
    qspace=False,
    orbital_filling_factor=True,
):
    """
    Calculate an ionization transition potential.

    Evaluate an inelastic transition potential for excitation of an electron
    from orbital orb1 to orbital orb2 on grid with shape gridshape and real space
    dimensions in Angstrom given by gridsize

    Parameters
    ----------
    orb1 : class pyms.Ionization.orbital
        The bound state orbital object
    orb2 : class pyms.Ionization.orbital
        The excited state orbital object
    gridshape : (2,) array_like
        Pixel size of the simulation grid
    gridsize : (2,) array_like
        The real space size of the simulation grid in Angstrom
    ml : int
        The angular angular momentum projection quantum number of the bound
        state
    mlprime : int
        The angular angular momentum projection quantum number of the excited
        state
    eV : float
        The energy of the probe electron
    bandwidth_limiting : float, optional
        The band-width limiting as a fraction of the grid of the excitation
    qspace : bool, optional
        If qspace = True return the ionization transition potential in reciprocal
        space
    orbital_filling_factor : bool, optional
        If True (default) multiply by sqrt(2*(`orb1.l` + 1)) to account for the
        number of electrons that sit in the ground state before ionization.
    """
    gridshape = torch.tensor(gridshape)
    gridsize = torch.tensor(gridsize)

    # Calculate energy loss
    deltaE = orb1.energy - orb2.energy
    # Calculate wave number in inverse Angstrom of incident and scattered
    # electrons
    k0 = pyms.wavev(eV)
    kn = pyms.wavev(eV + deltaE)

    # Minimum momentum transfer at this energy loss
    qz = k0 - kn

    # Get grid dimensions in reciprocal space in units of inverse Bohr radii
    # (to match atomic wave function output from the Flexible Atomic Code)
    qq = [gridshape[i] / gridsize[i] for i in range(2)]
    deltaq = [1 / gridsize[i] for i in range(2)]
    qgrid = [torch.fft.fftfreq(gridshape[1]) * qq[0], torch.fft.fftfreq(gridshape[0]) * qq[1]]

    # Transverse momentum transfer
    qt = torch.sqrt(qgrid[0][:, torch.newaxis] ** 2 + qgrid[1][torch.newaxis, :] ** 2)
    # Amplitude of momentum transfer at each gridpoint
    qabs = torch.sqrt(qt ** 2 + qz ** 2)
    # Polar angle of momentum transfer
    # qtheta = torch.pi - torch.arctan(qt / qz)
    qtheta = torch.arctan(qt / qz)

    # Azimuth angle of momentum transfer
    qphi = torch.arctan2(qgrid[1][torch.newaxis, :], qgrid[0][:, torch.newaxis])

    # Maximum coordinate at which transition potential will be evaluated
    if bandwidth_limiting is not None:
        qmax = torch.amax(qabs) * bandwidth_limiting
    else:
        qmax = torch.amax(qabs)

    # Initialize output array
    Hn0 = torch.zeros(*gridshape, dtype=complex)

    # Get spherical Bessel functions, spherical harmonics and Wigner 3j symbols
    from scipy.special import spherical_jn, sph_harm
    from sympy.physics.wigner import wigner_3j

    # Get interpolation function from scipy
    from scipy.interpolate import interp1d

    # Get angular momentum quantum numbers for both states
    ell = int(orb1.ell)
    lprime = int(orb2.ell)

    # Check that ml and mlprime, the projection quantum numbers for the bound
    # and free states, are sensible
    #  see http://mathworld.wolfram.com/Wigner3j-Symbol.html)
    if np.abs(ml) > ell:
        return Hn0
    if np.abs(mlprime) > lprime:
        return Hn0
    # ---------------------------------------
    def ovlap(q, lprimeprime):
        """Overlap jn weighted integral of orbital wave functions."""
        # Function currently written assuming at least one of the
        # orbitals is bound
        # Find maximum radial coordinate
        rmax = 0
        if orb1.n > 0:
            rmax = orb1.r[orb1.ilast - 1]
        if orb2.n > 0:
            rmax = max(rmax, orb2.r[orb2.ilast - 1])

        # The following ensures that q can be passed as a single value or
        # as an array
        is_arr = isinstance(q, torch.Tensor)
        if is_arr:
            q_ = q
        else:
            q_ = torch.tensor([q]) 

        # Initialize output array
        jq = torch.zeros_like(q_)

        for iQ, Q in enumerate(np.ravel(q_)):
            # Redefine kernel for this value of q, factor of a0 converts q from
            # units of inverse Angstrom to inverse Bohr radii,
            grid = 2 * np.pi * Q * pyms.a0
            overlap_kernel = (
                # lambda x: orb1(x) * spherical_jn_torch(lprimeprime, grid * x) * orb2(x)
                lambda x: orb1(x) * torch.tensor(np.asarray(spherical_jn(lprimeprime, grid * x))) * orb2(x)
            )
            
            jq[iQ] = integrate_tensor(overlap_kernel, 0, rmax)
        
        offset = 0
        if lprimeprime == 0:
            overlap_kernel = (
                        lambda x: orb1(x) * orb2(x)
                    )
            offset = integrate_tensor(overlap_kernel, 0, rmax)

        # plt.plot(jq - offset)
        # Bound wave function was in units of 1/sqrt(bohr-radii) and excited
        # wave function was in units of 1/sqrt(bohr-radii Rydbergs) integration
        # was performed in borh-radii units so result is 1/sqrt(Rydbergs)
        return jq - offset
    # ---------------------------------------
    # Mesh to calculate overlap integrals on and then interpolate
    # from
    qmesh = torch.arange(0, qmax * 1.05, min(deltaq), dtype=torch.float64)

    # Only evaluate transition potential within the multislice
    # bandwidth limit
    qmask = qabs <= qmax

    # The triangle inequality for the Wigner 3j symbols mean that result is
    # only non-zero for certain values of lprimeprime:
    # |l-lprime|<=lprimeprime<=|l+lprime|
    lprimeprimes = torch.arange(
        np.abs(ell - lprime), np.abs(ell + lprime) + 1, dtype=torch.int32
    )
    if lprimeprimes.shape[0] < 1:
        return None

    for lprimeprime in lprimeprimes:
        jq = None
        # Set of projection quantum numbers
        mlprimeprimes = torch.arange(-lprimeprime, lprimeprime + 1, dtype=torch.int32)

        # Non mlprimeprime dependent part of prefactor from Eq (13) from
        # Dwyer Ultramicroscopy 104 (2005) 141-151
        prefactor1 = (
            np.sqrt(4 * torch.pi)
            * ((-1j) ** lprimeprime)
            * np.sqrt((2 * lprime + 1) * (2 * lprimeprime + 1) * (2 * ell + 1))
        )
        for mlprimeprime in mlprimeprimes:
            # Check second selection rule
            # (http://mathworld.wolfram.com/Wigner3j-Symbol.html)
            if ml - mlprime - mlprimeprime != 0:
                continue
            # Evaluate Eq (14) from Dwyer Ultramicroscopy 104 (2005) 141-151
            prefactor2 = (
                (-1.0) ** (mlprime + mlprimeprime)
                * pyms._float(wigner_3j(lprime, lprimeprime, ell, 0, 0, 0))
                * pyms._float(
                    wigner_3j(lprime, lprimeprime, ell, -mlprime, -mlprimeprime, ml)
                )
            )

            if torch.abs(prefactor2) > 1e-12:
                # Set up interpolation of overlap integral function in Eq (13)
                # from Dwyer Ultramicroscopy 104 (2005) 141-151
                # Checking if None ensures that jq is only evaluated if actually
                # needed for each lprimeprime
                # ---------------------------------------------
                if jq is None:
                    # jq = interp1d(qmesh, ovlap(qmesh, lprimeprime))(qabs[qmask])
                    # jq = linear_interp(qabs[qmask], qmesh, ovlap(qmesh, lprimeprime))
                    jq = Interp1d(qmesh, ovlap(qmesh, lprimeprime), kind='linear')(qabs[qmask])
                # ---------------------------------------------
                Ylm = sph_harm_torch(lprimeprime, mlprimeprime, qtheta[qmask], qphi[qmask])

                # Evaluate Eq (13) from Dwyer Ultramicroscopy 104 (2005) 141-151
                Hn0[qmask] += prefactor1 * prefactor2 * jq * Ylm

    # Need to multiply by area of k-space pixel (1/gridsize) and multiply by
    # pixels to get correct units from inverse Fourier transform (since an
    # inverse Fourier transform implicitly divides by gridshape)
    Hn0 *= torch.prod(gridshape) / torch.prod(gridsize)

    # Multiply by orbital filling
    if orbital_filling_factor:
        # Hn0 *= torch.sqrt(4 * ell + 2)
        Hn0 *= np.sqrt(2) # for spin

    # Apply constants:
    # sqrt(Rdyberg) to convert to 1/sqrt(eV) units
    # 1 / (2 pi**2 a0 kn) as as per paper
    # Relativistic mass correction to go from a0 to relativistically corrected a0*
    # divide by q**2
    Hn0 *= pyms.relativistic_mass_correction(eV) / (
        2 * pyms.a0 * torch.pi ** 2 * np.sqrt(pyms.Ry) * kn * qabs ** 2
    )
    # print(Hn0)

    # Return result of Eq. (10) from Dwyer Ultramicroscopy 104 (2005) 141-151
    # in real space
    if qspace:
        return Hn0
    return torch.fft.ifft2(Hn0)