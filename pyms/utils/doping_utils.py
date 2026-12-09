"""Substitutional-dopant helpers collected from the efstem research branch.

Source: pyms/utils/doping_utils.py at 23f4dee (introduced in 3bd40ca).
Executable function bodies are retained unchanged; docstrings are clarified.
See Demos/Single_dopant_multislice.ipynb for coordinate conventions, limitations,
and examples of elastic and core-loss calculations.
"""

import copy

import numpy as np
import pyms
import torch
import tqdm

def make_undoped_superslab(structure, tiling):
    """Return a copy tiled laterally by (x, y), one unit cell thick in z.

    Fractional lateral coordinates are rescaled to the tiled cell. The input
    structure is unchanged. tiling must contain two positive integers."""
    structure_tiled = copy.deepcopy(structure)

    ux, uy, uz = structure_tiled.unitcell
    structure_tiled.unitcell = ux * tiling[0], uy * tiling[1], uz

    new_atom_set = []

    for i in range(tiling[0]):
        for j in range(tiling[1]):
            for atom in structure_tiled.atoms:
                x, y = atom[0], atom[1]

                x += i
                y += j

                # scale x and y down to new supercell
                x /= tiling[0]
                y /= tiling[1]

                new_atom_set.append([x, y, *atom[2:]])

    structure_tiled.atoms = np.asarray(new_atom_set)

    return structure_tiled


def make_doped_superslab_multiple_dopants(
            structure,
            tiling,
            doping_species_list,
            doping_atom_loc_list,
        ):
    # note: assumes one dopant will occupy a given site, so you can't have two dopants set to occupy the same site for example

    """Tile a slab and replace the species at each requested existing site.

    doping_atom_loc_list gives (x, y, z) per dopant. x and y are fractions of
    the tiled lateral cell; z is a fraction of the original unit-cell thickness.
    doping_species_list gives the replacement atomic numbers. Lists must have
    equal lengths and request distinct, unambiguous existing sites.

    Retains the research code's heuristic mean squared displacement scaling:
    u2_dopant = u2_host * Z_host / Z_dopant. Coordinates and occupancies are
    retained; no structural relaxation occurs. An exception is raised if the
    number of replaced atoms differs from the number of requested sites."""
    structure_super = make_undoped_superslab(structure, tiling)

    a_change_has_occured = False

    number_of_replacements = 0

    # find doped atom location and make subsititution
    for atom in range(len(structure_super.atoms)):
        x, y, z, Z, one, dwf = structure_super.atoms[atom]

        # search through list of dopants to check if any should occupy the given position
        for doping_species, doping_atom_loc in zip(doping_species_list, doping_atom_loc_list):

            if np.allclose(
                np.asarray(doping_atom_loc[:3]),
                np.asarray([x, y, z]),
                rtol=1e-4,  # relative tolerance
                atol=1e-5   # absolute tolerance
            ):
                # do rudamentary correct to dwf
                structure_super.atoms[atom][-1] = dwf * Z / doping_species

                # change out atomic species
                structure_super.atoms[atom][3] =  doping_species

                a_change_has_occured = True

                # found a dopant to occupy site to break from look since only a single dopant can occupy the site, it is the user's responsibility to ensure this
                number_of_replacements+=1
                break

    if number_of_replacements != len(doping_atom_loc_list):
        raise Exception(f"{number_of_replacements} dopants added but {len(doping_atom_loc_list)} replacement sites specified.")

    return structure_super


def check_for_dopants_in_layer(dopant_depths, layer):
    """Return whether a zero-based unit-cell layer contains dopants, and its mask."""
    mask = np.asarray(dopant_depths) == layer
    return bool(np.sum(mask)), mask


def doped_multislice_transmission_function(
        structure,
        tiling,
        gridshape,
        subslices,
        th,
        dopant_unitcell_locations,
        dopant_unitcell_depths,
        device,
        eV,
        nT,
        displacements,
        specimen_tilt=[0,0],
):
    """Build transmission functions only for unit-cell layers containing dopants.

    th is the integer number of unit cells along the beam, not angstroms.
    dopant_unitcell_locations has rows (x, y, z, Z_dopant). x and y refer to
    the tiled lateral cell; z is fractional within one unit cell.
    dopant_unitcell_depths gives the zero-based integer layer for each dopant.
    Its physical depth is (layer + z) * structure.unitcell[2].

    Supply nonempty, equally sized dopant lists, distinct existing sites, and
    depths in [0, th). The original routine only checks the upper depth bound;
    callers must ensure the other conditions themselves.

    subslices contains fractional slice boundaries ending at 1. Use identical
    subslices, grid, energy, tilt and thermal settings for the host precursor.
    nT and displacements are passed through to pyms.multislice_precursor.
    Construction runs on CPU, then arrays are transferred to device.

    Returns (atoms_in_slice, T_doped), dictionaries keyed by doped layer index.
    Atom rows are (x, y, z, Z, occupancy, mean_squared_displacement).
    Each T_doped entry has shape (nconfig, nsubslices, Y, X), where nconfig is
    nT for frozen phonons or 1 for the absorptive calculation (nT <= 0).
    Slabs are already tiled, so their precursor uses tiling=[1, 1]."""

    if np.max(dopant_unitcell_depths) >= th:
        raise Exception('Dopant must be specified within unitcell.')

    T_doped = {}
    atoms_in_slice = {}

    # loop over doped layers
    for layer in range(th):
        b_dopant_found, mask = check_for_dopants_in_layer(dopant_unitcell_depths, layer)

        if not b_dopant_found:
            continue

        dopants_locations_in_layer = np.asarray(dopant_unitcell_locations)[mask][:, :3]
        dopants_species_in_layer = np.asarray(dopant_unitcell_locations)[mask][:, -1]

        # make doped superslab
        doped_slab_structure = make_doped_superslab_multiple_dopants(
            structure=structure,
            tiling=tiling,
            doping_species_list=dopants_species_in_layer,
            doping_atom_loc_list=dopants_locations_in_layer,
        )

        atoms_in_slice[layer] = doped_slab_structure.atoms

        # make multislice precursor for doped superslab
        _, T_doped_layer = pyms.multislice_precursor(
                    structure=doped_slab_structure,
                    gridshape=gridshape,
                    eV=eV,
                    subslices=subslices,
                    tiling=[1,1],
                    nT=nT,
                    device='cpu',
                    showProgress=False,
                    displacements=displacements,
                    fractional_occupancy=False,
                    specimen_tilt=specimen_tilt,
                )

        T_doped[layer] = T_doped_layer.to(device)

    return atoms_in_slice, T_doped


def select_correct_ms_transmission_function(layer, T_doped, T_undoped):
    """Return the doped transmission at this layer, or the host transmission."""
    if layer in T_doped:
        return T_doped[layer]
    else:
        return T_undoped


def multislice_single_layer(P, T, psi):
    """Apply transmission then Fresnel propagation for a single unit-cell slab.

    This research helper assumes one subslice per unit cell (subslices=[1])."""
    return torch.fft.ifft2(torch.fft.fft2(psi * T.squeeze()) * P)


def doped_tds_poentials(
    structure,
    tiling,
    gridshape,
    subslices,
    th,
    dopant_unitcell_locations,
    dopant_unitcell_depths,
    device,
    eV,
    theta_inner, theta_outer,
):
    """Original optional TDS cross-section helper.

    Requires structure.make_effective_scattering_potential from efstem; this
    optional extension is not available on the master baseline."""
    V_tds_doped = {}

    # loop over doped layers
    for layer in range(th):
        b_dopant_found, mask = check_for_dopants_in_layer(dopant_unitcell_depths, layer)

        if not b_dopant_found:
            continue

        dopants_locations_in_layer = np.asarray(dopant_unitcell_locations)[mask][:, :3]
        dopants_species_in_layer = np.asarray(dopant_unitcell_locations)[mask][:, -1]

        # make doped superslab
        doped_slab_structure = make_doped_superslab_multiple_dopants(
            structure=structure,
            tiling=tiling,
            doping_species_list=dopants_species_in_layer,
            doping_atom_loc_list=dopants_locations_in_layer,
        )

        # make tds potential
        V_tds_doped[layer] = doped_slab_structure.make_effective_scattering_potential(
            signal_list=[{
                "signal": "BF", # deson't matter, only angles matter
                "E0":eV,
                "DeltaE":35,    # does nothing
                "theta_inner": theta_inner*1e-3,
                "theta_outer": theta_outer*1e-3,
            }],
            pixels=gridshape,
            eV=eV,
            subslices=subslices,
            tiling=[1, 1],
            # fractional_occupancy=False,
            # sinc_deconvolution=True,
            # bandwidthlimit=2/3,
            device=device,
            dtype=torch.float32,
            qspace_out=True,
        ).squeeze()

    return V_tds_doped


def STEM_MS_doping_proper_doping_redone(
        structure,
        dopant_unitcell_locations,
        dopant_unitcell_depths,
        th,
        tiling,
        probe_loc,
        probe_app,
        gridshape,
        subslices,
        eV,
        nT,
        displacements=True,
        df_fraction=None,
        df_index=None,
        aberrations=[],
        return_realspace=False,
        P_undoped=None, T_undoped=None,
        P_doped=None, T_doped=None,
        elastic_probe=None,
        config=None,
        device='cuda',
        calc_tds_cross_section=False,
        theta_inner=0*1e3,
        theta_outer=np.pi*1e3,
        V_tds_undoped=None,
) -> np.ndarray:
    """Calculate elastic intensity using the original doped-slab propagation loop.

    th counts unit-cell slabs; dopant_unitcell_depths contains zero-based slab
    indices. Each dopant_unitcell_locations row is (x, y, z, Z_dopant), with
    x/y fractional in the tiled lateral cell and z fractional in one unit cell.
    probe_loc is fractional in the tiled cell; probe_app is in mrad and eV in eV.
    Use subslices=[1]: multislice_single_layer assumes one slice per unit cell.

    nT counts transmission configurations. Use nT=1, displacements=False for
    a static specimen. A frozen-phonon average requires repeated calls and an
    intensity average. Set df_index=0 for entrance-surface focus, or choose a
    defocus plane via df=-df_index*structure.unitcell[2].

    Returns real-space intensity if return_realspace=True, otherwise reciprocal
    intensity abs(fft2(psi))**2 / prod(gridshape). The usual single-probe shape
    is (1, 1, Y, X); squeeze for plotting. P_undoped and T_undoped may be reused,
    as may T_doped. The input structure is not modified.

    Retains the original optional TDS cross-section branch and its helper for
    provenance. Leave calc_tds_cross_section=False on master: that extension
    needs structure.make_effective_scattering_potential from efstem."""

    # cross section calculation should not involve displacements
    if calc_tds_cross_section and displacements:
        raise Exception('You cannot do a cross-section calculation with displacement on.')

    # a cross section calculation should not use an absorptive potential
    if calc_tds_cross_section and nT >= 0:
        raise Exception('A cross section calculation should always be absorptive. Set nT<=0.')


    # if displacements:
    #     raise Exception("displacement not supported.")

    ux, uy, uz = structure.unitcell
    rsize = np.asarray([ux, uy]) * tiling

    if len(dopant_unitcell_locations) != len(dopant_unitcell_depths):
        raise Exception('You must specify the depths for all the dopants.')

    # make undoped multislice precursors
    if P_undoped is None or T_undoped is None:
        P_undoped, T_undoped = pyms.multislice_precursor(
                    structure=structure,
                    gridshape=gridshape,
                    eV=eV,
                    subslices=subslices,
                    tiling=tiling,
                    nT=nT,
                    device=device,
                    showProgress=False,
                    displacements=displacements,
                    fractional_occupancy=False,
                )

    P_undoped = pyms.ensure_torch_array(P_undoped, device=device)
    T_undoped = pyms.ensure_torch_array(T_undoped, device=device)

    # make doped multislice transmission functions if none passed in
    if T_doped is None:
        atoms_in_slice, T_doped = doped_multislice_transmission_function(
                structure=structure,
                tiling=tiling,
                gridshape=gridshape,
                subslices=subslices,
                th=th,
                dopant_unitcell_locations=dopant_unitcell_locations,
                dopant_unitcell_depths=dopant_unitcell_depths,
                device=device,
                eV=eV,
                nT=nT,
                displacements=displacements,
        )


    # make shifted probe
    if elastic_probe is None:
        if df_fraction is not None:
            df = -th*df_fraction*uz

        if df_index is not None:
            df = -df_index*uz

        if df_index is None and df_fraction is None:
            raise Exception('No defocus specified.')

        probe = pyms.focused_probe(
            gridshape, rsize, eV, app=probe_app, qspace=False,
            df=df,
            aberrations=aberrations,
        )

        elastic_probe = pyms.fourier_shift(probe, probe_loc, qspacein=False, qspaceout=False, pixel_units=False)[None, None]

    elastic_probe = pyms.ensure_torch_array(elastic_probe, device=device)

    if calc_tds_cross_section:
        # calaculate scattering cross-section for various layers
        V_tds_doped = doped_tds_poentials(
            structure,
            tiling,
            gridshape,
            subslices,
            th,
            dopant_unitcell_locations,
            dopant_unitcell_depths,
            device,
            eV,
            theta_inner, theta_outer,
        )

        if V_tds_undoped is None:
            V_tds_undoped = structure.make_effective_scattering_potential(
                signal_list=[{
                    "signal": "BF", # deson't matter, only angles matter
                    "E0":eV,
                    "DeltaE":35,    # does nothing
                    "theta_inner": theta_inner*1e-3,
                    "theta_outer": theta_outer*1e-3,
                }],
                pixels=gridshape,
                eV=eV,
                subslices=subslices,
                tiling=tiling,
                # fractional_occupancy=False,
                # sinc_deconvolution=True,
                # bandwidthlimit=2/3,
                # device=device,
                dtype=torch.float32,
                qspace_out=True,
            ).squeeze()

        tds_cross_section_total = torch.zeros(elastic_probe.shape[:2])
        dr_perp = np.prod(rsize) / np.prod(gridshape)

    # evolve wavefield
    for layer in range(th):

        # get the correct transmission function
        T_used_elastic = select_correct_ms_transmission_function(layer, T_doped, T_undoped)
        T_random_index = np.random.randint(len(T_used_elastic))

        # calc tds contribution from current slice
        if calc_tds_cross_section:
            V_tds_used_elastic = select_correct_ms_transmission_function(layer, V_tds_doped, V_tds_undoped)
            # tds_cross_section_total += torch.sum(torch.fft.fft2(torch.abs(elastic_probe)**2) * V_tds_used_elastic) # * uz * dr_perp

            tds_cross_section_total += (
                (
                    torch.fft.fft2(
                        torch.abs(elastic_probe)**2
                    ) * V_tds_used_elastic
                )
            ).sum((-2, -1)).real.cpu()

        elastic_probe = multislice_single_layer(P_undoped, T_used_elastic[T_random_index], elastic_probe)

    if device == 'cuda':
        elastic_probe = elastic_probe.to('cpu')
        P_undoped = P_undoped.to('cpu')
        for T_doped_i in T_doped.values():
            T_doped_i = T_doped_i.to('cpu')

    if return_realspace:
        exit_field =  np.abs(elastic_probe)**2
    else:
        exit_field = (np.abs(np.fft.fft2(elastic_probe))**2) / np.prod(gridshape)

    if calc_tds_cross_section:
        return exit_field, tds_cross_section_total

    return exit_field


def EFSTEM_MS_doping_proper_doping_redone(
        structure,
        dopant_unitcell_locations,
        dopant_unitcell_depths,
        th,
        tiling,
        probe_loc,
        probe_app,
        gridshape,
        subslices,
        eV,
        nT,
        ionized_species,
        n,
        ell,
        epsilon,
        order,
        contr=1,
        Hn0=None,
        displacements=True,
        df_fraction=None,
        df_index=None,
        aberrations=[],
        return_realspace=False,
        P_undoped=None, T_undoped=None,
        P_doped=None, T_doped=None,
        elastic_probe=None,
        config=None,
        device='cuda',
        atoms_in_slice=None,
        return_elastic_wavefield=False,
        valid_ionization_site = lambda atom_coords, dopant_unitcell_locations, layer, dopant_unitcell_depths: True,
        specimen_tilt=[0,0],
) -> np.ndarray:
    """Calculate core-loss intensity using the original doped-slab routine.

    Geometry and elastic inputs follow STEM_MS_doping_proper_doping_redone;
    use subslices=[1]. ionized_species is one atomic number. n/ell select the
    bound shell, epsilon is energy above threshold in eV, order is the highest
    transition multipole order, and contr controls transition inclusion.

    Hn0 may supply real-space transition potentials (ntransitions, Y, X) for
    the specified shell, energy and lateral grid, centred at the origin in FFT
    ordering. Otherwise pyms.get_transitions generates them from the bundled
    orbital files (PFAC is a fallback).
    Each matching atom spawns inelastic waves; their intensities are summed
    incoherently after propagation through the remaining doped/host slabs.
    valid_ionization_site can restrict which sites contribute.

    Returns intensity, usually (1, 1, Y, X). If return_elastic_wavefield=True,
    returns (elastic_exit_wave, core_loss_intensity). return_realspace selects
    real-space intensity; the default is diffraction intensity divided by the
    number of grid pixels. Pass atoms_in_slice with T_doped to reuse precursors.

    This is the committed research version at 23f4dee, without subsequent local
    aperture edits. It injects transitions once per slab and does not displace
    transition potentials with the frozen-phonon atom positions."""

    # if displacements:
        # raise Exception("displacement not supported.")

    ux, uy, uz = structure.unitcell
    rsize = np.asarray([ux, uy]) * tiling

    if len(dopant_unitcell_locations) != len(dopant_unitcell_depths):
        raise Exception('You must specify the depths for all the dopants.')

    # make undoped multislice precursors
    if P_undoped is None or T_undoped is None:
        P_undoped, T_undoped = pyms.multislice_precursor(
                    structure=structure,
                    gridshape=gridshape,
                    eV=eV,
                    subslices=subslices,
                    tiling=tiling,
                    nT=nT,
                    device=device,
                    showProgress=False,
                    displacements=displacements,
                    fractional_occupancy=False,
                    specimen_tilt=specimen_tilt,
                )

    P_undoped = pyms.ensure_torch_array(P_undoped, device=device)
    T_undoped = pyms.ensure_torch_array(T_undoped, device=device)

    # make doped multislice transmission functions if none passed in
    if T_doped is None or atoms_in_slice is None:
        atoms_in_slice, T_doped = doped_multislice_transmission_function(
                structure=structure,
                tiling=tiling,
                gridshape=gridshape,
                subslices=subslices,
                th=th,
                dopant_unitcell_locations=dopant_unitcell_locations,
                dopant_unitcell_depths=dopant_unitcell_depths,
                device=device,
                eV=eV,
                nT=nT,
                displacements=displacements,
                specimen_tilt=specimen_tilt,
        )

    # make shifted probe
    if elastic_probe is None:
        if df_fraction is not None:
            df = -th*df_fraction*uz

        if df_index is not None:
            df = -df_index*uz

        if df_index is None and df_fraction is None:
            raise Exception('No defocus specified.')

        probe = pyms.focused_probe(
            gridshape, rsize, eV, app=probe_app, qspace=False,
            df=df,
            aberrations=aberrations,
        )

        elastic_probe = pyms.fourier_shift(probe, probe_loc, qspacein=False, qspaceout=False, pixel_units=False)[None, None]

    elastic_probe = pyms.ensure_torch_array(elastic_probe, device=device)

    if Hn0 is None:
        Hn0 = pyms.get_transitions(
            ionized_species, n, ell, epsilon, eV, gridshape, rsize, order, contr
        )
    Hn0 = pyms.ensure_torch_array(Hn0, device=device)

    output = np.zeros(elastic_probe.shape)

    atoms_in_slice_undoped = make_undoped_superslab(structure, tiling).atoms

    # evolve wavefield
    for layer in tqdm.tqdm(range(th)):

        # isolate ionized species in layer
        if layer in atoms_in_slice:
            atoms_in_layer = atoms_in_slice[layer]
        else:
            atoms_in_layer = atoms_in_slice_undoped

        species_in_layer = atoms_in_layer[:, 3]

        if ionized_species in species_in_layer:

            # Get ionized atom coordinates
            ionized_species_mask = species_in_layer == ionized_species
            ionized_atoms_coordinates = atoms_in_layer[ionized_species_mask][:, :3]
            dwfs = atoms_in_layer[ionized_species_mask][:, -1]

            for atom_index, atom_coords in enumerate(ionized_atoms_coordinates):

                if not valid_ionization_site(atom_coords, dopant_unitcell_locations, layer, dopant_unitcell_depths):
                    continue

                p_ = 0
                # if displacements:
                #     # add an additional offset to the transition potential due to thermal motion
                #     pixperA = np.asarray(gridshape) / np.asarray(structure.unitcell[:2]) / tiling

                #     # Generate thermal displacements
                #     urms = torch.tensor(
                #         np.sqrt(dwfs[atom_index]) * pixperA,
                #         dtype=float,
                #         device='cpu',
                #     )


                #     # Add displacement sampled from normal distribution to account
                #     # for atomic thermal motion
                #     disp = (
                #         torch.randn(1, 2, dtype=float, device='cpu')
                #         * urms
                #     ).squeeze()

                #     p_ += disp

                Hn0_shifted = pyms.fourier_shift_torch(
                    Hn0, np.asarray(atom_coords)[:2] * gridshape + np.asarray(p_), qspace_in=False, qspace_out=False, units='pixels'
                )

                # manually make inelastic field
                psi_inelastic = Hn0_shifted[:, None, None] * elastic_probe[None]

                for remaining_layer in range(layer, th):
                    T_used_inelastic = select_correct_ms_transmission_function(remaining_layer, T_doped, T_undoped)
                    T_random_index = np.random.randint(len(T_used_inelastic))
                    psi_inelastic = multislice_single_layer(P_undoped, T_used_inelastic[T_random_index], psi_inelastic)

                if return_realspace:
                    output += torch.sum(
                        torch.abs(
                            psi_inelastic
                        )**2
                    , axis=0).cpu().numpy()
                else:
                    output += torch.sum(
                        torch.abs(
                            torch.fft.fft2(psi_inelastic)
                        )**2
                    , axis=0).cpu().numpy() / np.prod(gridshape)

                    # plt.figure()
                    # plt.title('frozen phonons')
                    # plt.imshow(
                    #     torch.sum(
                    #     torch.abs(
                    #         torch.fft.fft2(psi_inelastic)
                    #     )**2
                    # , axis=(0, 1, 2)).cpu().numpy()
                    # )
                    # plt.colorbar()
                    # plt.show()

        # After handling layer, update elastic wavefunction
        T_used_elastic = select_correct_ms_transmission_function(layer, T_doped, T_undoped)
        T_random_index = np.random.randint(len(T_used_elastic))
        elastic_probe = multislice_single_layer(P_undoped, T_used_elastic[T_random_index], elastic_probe)

    # free consumed memory
    if device == 'cuda':
        Hn0 = Hn0.to('cpu')
        P_undoped = P_undoped.to('cpu')
        for T_doped_i in T_doped.values():
            T_doped_i = T_doped_i.to('cpu')
            elastic_probe = elastic_probe.to('cpu')

    if return_elastic_wavefield:
        return elastic_probe, output
    else:
        return output
