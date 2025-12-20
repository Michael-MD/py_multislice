import numpy as np
import pyms
import copy
import matplotlib.pyplot as plt
import tqdm
import torch

def convert_to_higher_dimensional_array(array_of_arrays):
    """
    Converts a multidimensional array of arrays into a single higher-dimensional NumPy array.

    Parameters:
    array_of_arrays (np.ndarray or list): A multidimensional array where each entry is an array.

    Returns:
    np.ndarray: A single higher-dimensional NumPy array.
    """
    # Convert input to a NumPy array if it's not already
    array_of_arrays = np.asarray(array_of_arrays, dtype=object)

    # Get the shape of the outer array
    outer_shape = array_of_arrays.shape

    # Get the shape of the first inner array (assuming all inner arrays have the same shape)
    inner_shape = array_of_arrays.flat[0].shape

    # Check that all inner arrays have the same shape
    for element in array_of_arrays.flat:
        if element.shape != inner_shape:
            raise ValueError("All inner arrays must have the same shape.")

    # Create the final shape by combining the outer and inner shapes
    final_shape = outer_shape + inner_shape

    # Initialize the final higher-dimensional array
    final_array = np.empty(final_shape, dtype=array_of_arrays.flat[0].dtype)

    # Fill the final array with the values from the inner arrays
    for index in np.ndindex(outer_shape):
        final_array[index] = array_of_arrays[index]

    return final_array

# makes a structure where the unit cell is tiled  out and a single atom is substituted
def make_undoped_superslab(structure, tiling):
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



def multislice_single_layer(P, T, psi):
    return torch.fft.ifft2(torch.fft.fft2(psi * T.squeeze()) * P)

def check_for_dopants_in_layer(dopant_depths, layer):
    mask = np.asarray(dopant_depths) == layer
    return bool(np.sum(mask)), mask

def select_correct_ms_precursor(dopant_depths, layer, P_doped, T_doped, P_undoped, T_undoped):
    # check if any dopants in this layer
    # b_dopant_found, mask = check_for_dopants_in_layer(dopant_depths, layer)

    # select proper transmission function
    try:
        P_used = P_doped[layer]
        T_used = T_doped[layer]
    except:
        P_used = P_undoped
        T_used = T_undoped

    return P_undoped, T_used


# def EFSTEM_MS_proper_doping(
#         structure,
#         dopant_species_set,
#         ionized_species,
#         dopant_depths,
#         dopant_locations,
#         th,
#         tiling,
#         probe_loc,
#         probe_app,
#         gridshape,
#         subslices,
#         n,
#         ell,
#         epsilon,
#         eV,
#         nT,
#         Hn0=None,
#         df_fraction=None,
#         df_index=None,
#         aberrations=[],
# ) -> np.ndarray:
#     # dopant_locations: fraction of super cell, three coordinates per dopant
#     # probe_loc:  fraction of super cell

#     # You can now pass in a second dopant and specify where it i

#     ux, uy, uz = structure.unitcell
#     rsize = np.asarray([ux, uy]) * tiling

#     # checks
#     if len(dopant_species_set) != len(dopant_depths) or len(dopant_locations) != len(dopant_depths):
#         raise Exception('inputs must be of same length.')

#     # isolate ionized dopant depths
#     ionized_dopant_depths = np.asarray(dopant_depths)[np.asarray(dopant_species_set) == ionized_species]
#     ionized_dopant_locations = np.asarray(dopant_locations)[np.asarray(dopant_species_set) == ionized_species]
        
#     # make undoped P, T
#     P_undoped, T_undoped = pyms.multislice_precursor(
#                 structure=structure,
#                 gridshape=gridshape,
#                 eV=eV,
#                 subslices=subslices,
#                 tiling=tiling,
#                 nT=nT,
#                 device='cpu',
#                 showProgress=False,
#                 displacements=False,
#                 fractional_occupancy=True,
#             )
#     P_undoped = (np.asarray(P_undoped))
#     T_undoped = (np.asarray(T_undoped))
    

#     # make Hn0
#     if Hn0 is None:
#         Hn0 = pyms.get_transitions(ionized_species, n, ell, epsilon, eV, gridshape, rsize, order=1, contr=1)

#     # make doped layers
#     P_doped = {}
#     T_doped = {}
    
#     # loop through each layer and check for dopants
#     for layer in range(th):
#         b_dopant_found, mask = check_for_dopants_in_layer(dopant_depths, layer)

#         if b_dopant_found is False:
#             continue

#         dopant_species_in_layer = np.asarray(dopant_species_set)[mask]
#         dopant_locations_in_layer = np.asarray(dopant_locations)[mask]

#         # make doped superslab
#         doped_slab_structure = make_doped_superslab_multiple_dopants(
#             structure=structure,
#             tiling=tiling,
#             doping_species_list=dopant_species_in_layer,
#             doping_atom_loc_list=dopant_locations_in_layer,
#         )

#         # make multislice precursor for doped superslab
#         P_doped_layer, T_doped_layer = pyms.multislice_precursor(
#                     structure=doped_slab_structure,
#                     gridshape=gridshape,
#                     eV=eV,
#                     subslices=subslices,
#                     tiling=[1,1],
#                     nT=nT,
#                     device='cpu',
#                     showProgress=False,
#                     displacements=False,
#                     fractional_occupancy=True,
#                 )
        
#         P_doped[layer] = (np.asarray(P_doped_layer))
#         T_doped[layer] = (np.asarray(T_doped_layer))

#     # make shifted probe
#     if df_fraction is not None:
#         df = -th*df_fraction*uz

#     if df_index is not None:
#         df = -df_index*uz

#     if df_index is None and df_fraction is None:
#         raise Exception('No defocus specified.')

#     probe = pyms.focused_probe(
#         gridshape, rsize, eV, app=probe_app, qspace=False, 
#         df=df,
#         aberrations=aberrations,
#     )

#     elastic_probe = pyms.fourier_shift(probe, probe_loc, qspacein=False, qspaceout=False, pixel_units=False)

#     # calculate wavefield
#     output = np.zeros(gridshape)

#     for layer in range(th):

#         # get the correct transmission function
#         P_used_elastic, T_used_elastic = select_correct_ms_precursor(dopant_depths, layer, P_doped, T_doped, P_undoped, T_undoped)

#         # check if ionized dopant present in current layer
#         b_ionized_dopant_found, mask = check_for_dopants_in_layer(ionized_dopant_depths, layer)
        
#         for ionized_dopant_location_in_layer in ionized_dopant_locations[mask]:
#             # if dopant found then spawn inelastic wavefield and propagate
#             if b_ionized_dopant_found:

#                 # if dopant found then propagate inelastic wavefield
#                 Hn0_shifted = pyms.fourier_shift(Hn0, np.asarray(ionized_dopant_location_in_layer)[:2], qspacein=False, qspaceout=False, pixel_units=False)
                
#                 # manually make inelastic field
#                 psi_inelastic = Hn0_shifted.reshape((len(Hn0), *gridshape)) * elastic_probe

#                 for remaining_layer in range(layer, th):
#                     # get the correct transmission function
#                     P_used_ionized, T_used_ionized = select_correct_ms_precursor(dopant_depths, remaining_layer, P_doped, T_doped, P_undoped, T_undoped)

#                     psi_inelastic = multislice_single_layer(P_used_ionized, T_used_ionized, psi_inelastic)

#                 output += np.sum(
#                     np.abs(
#                         np.fft.fft2(psi_inelastic)
#                     )**2
#                 , axis=0)

                

#         # in the end, advance the elastic wavefield
#         elastic_probe = multislice_single_layer(P_used_elastic, T_used_elastic, elastic_probe)

#     return output

        
def make_multislice_precursors(th, dopant_depths, dopant_locations, dopant_species_set, structure, tiling, gridshape, eV, nT):

    # make doped layers
    P_doped = {}
    T_doped = {}
    
    # loop through each layer and check for dopants
    for layer in range(th):
        b_dopant_found, mask = check_for_dopants_in_layer(dopant_depths, layer)

        if b_dopant_found is False:
            continue

        dopant_species_in_layer = np.asarray(dopant_species_set)[mask]
        dopant_locations_in_layer = np.asarray(dopant_locations)[mask]

        # make doped superslab
        doped_slab_structure = make_doped_superslab_multiple_dopants(
            structure=structure,
            tiling=tiling,
            doping_species_list=dopant_species_in_layer,
            doping_atom_loc_list=dopant_locations_in_layer,
        )

        # make multislice precursor for doped superslab
        P_doped_layer, T_doped_layer = pyms.multislice_precursor(
                    structure=doped_slab_structure,
                    gridshape=gridshape,
                    eV=eV,
                    subslices=[1],
                    tiling=[1,1],
                    nT=nT,
                    device='cpu',
                    showProgress=False,
                    displacements=False,
                    fractional_occupancy=True,
                )
        
        P_doped[layer] = np.asarray(P_doped_layer)
        T_doped[layer] = pyms.ensure_torch_array(T_doped_layer, device='cuda')
    
    return P_doped, T_doped

def make_undoped_multislice_precursor(
        structure, 
        gridshape,
        tiling,
        eV,
        nT,
):
    # make undoped P, T
    P_undoped, T_undoped = pyms.multislice_precursor(
                structure=structure,
                gridshape=gridshape,
                eV=eV,
                subslices=[1],
                tiling=tiling,
                nT=nT,
                device='cpu',
                showProgress=False,
                displacements=False,
                fractional_occupancy=True,
            )
    
    return P_undoped, T_undoped

def EFSTEM_MS_proper_doping(
        structure,
        dopant_species_set,
        ionized_species,
        dopant_depths,
        dopant_locations,
        th,
        tiling,
        probe_loc,
        probe_app,
        gridshape,
        subslices,
        n,
        ell,
        epsilon,
        eV,
        nT,
        Hn0=None,
        return_realspace=False,
        df_fraction=None,
        shifted_probes=None,
        df_index=None,
        aberrations=[],
        return_elastic_wavefield=False,
        apply_Hn0_to_prior_slice=False,
        P_doped=None, T_doped=None,
        P_undoped=None, T_undoped=None,
        order=1, contr=1,
) -> np.ndarray:
    # dopant_locations: fraction of super cell, three coordinates per dopant
    # probe_loc:  fraction of super cell
    # shifted_probes: pre-calculated probe in REAL-SPACE

    # You can now pass in a second dopant and specify where it i

    ux, uy, uz = structure.unitcell
    rsize = np.asarray([ux, uy]) * tiling

    # checks
    if len(dopant_species_set) != len(dopant_depths) or len(dopant_locations) != len(dopant_depths):
        raise Exception('inputs must be of same length.')


    # isolate ionized dopant depths
    if ionized_species in dopant_species_set:
        # dopant is to be ionized
        ionized_dopant_depths = np.asarray(dopant_depths)[np.asarray(dopant_species_set) == ionized_species]
        ionized_dopant_locations = np.asarray(dopant_locations)[np.asarray(dopant_species_set) == ionized_species]
    else:
        # nominal constituant will be ionized
        undoped_supercell = make_undoped_superslab(structure, tiling)

        ionized_dopant_depths = np.asarray(undoped_supercell.atoms[:, 2])[np.asarray(undoped_supercell.atoms[:,  3]) == ionized_species]
        ionized_dopant_locations = np.asarray(undoped_supercell.atoms[:, :2])[np.asarray(undoped_supercell.atoms[:, 3]) == ionized_species]
    

    if P_undoped is None or T_undoped is None:
        P_undoped, T_undoped = make_undoped_multislice_precursor(
                structure, 
                gridshape,
                tiling,
                eV,
                nT,
        )

    P_doped_layer_gpu = pyms.ensure_torch_array(P_undoped, device='cuda')
    T_undoped = pyms.ensure_torch_array(T_undoped, device='cuda')
    
    # make Hn0
    if Hn0 is None:
        Hn0 = pyms.get_transitions(ionized_species, n, ell, epsilon, eV, gridshape, rsize, order=order, contr=contr)
    Hn0 = pyms.ensure_torch_array(Hn0, device='cuda')

    if P_doped is None or T_doped is None:
        P_doped, T_doped = make_multislice_precursors(th, dopant_depths, dopant_locations, dopant_species_set, structure, tiling, gridshape, eV, nT)

    # make shifted probe
    if df_fraction is not None:
        df = -th*df_fraction*uz

    if df_index is not None:
        df = -df_index*uz

    if df_index is None and df_fraction is None:
        raise Exception('No defocus specified.')

    if shifted_probes is None:
        probe = pyms.focused_probe(
            gridshape, rsize, eV, app=probe_app, qspace=False, 
        df=df,
            aberrations=aberrations,
        )

        elastic_probe = pyms.fourier_shift(probe, probe_loc, qspacein=False, qspaceout=False, pixel_units=False)
    else:
        elastic_probe = shifted_probes
    # incident_probe = copy.deepcopy(elastic_probe)

    elastic_probe = pyms.ensure_torch_array(elastic_probe, device='cuda')

    # calculate wavefield
    output = np.zeros(elastic_probe.shape)

    for layer in tqdm.tqdm(range(th)):

        # get the correct transmission function
        P_used_elastic, T_used_elastic = select_correct_ms_precursor(dopant_depths, layer, P_doped, T_doped, P_undoped, T_undoped)
        
        if apply_Hn0_to_prior_slice:
            # at the start, advance the elastic wavefield
            elastic_probe = multislice_single_layer(P_doped_layer_gpu, T_used_elastic, elastic_probe)


        # check if ionized dopant present in current layer
        b_ionized_dopant_found, mask = check_for_dopants_in_layer(dopant_depths, layer)
        
        for ionized_dopant_location_in_layer in ionized_dopant_locations:
            # if dopant found then spawn inelastic wavefield and propagate
            if b_ionized_dopant_found:

                # if dopant found then propagate inelastic wavefield
                Hn0_shifted = pyms.fourier_shift_torch(
                    Hn0, np.asarray(ionized_dopant_location_in_layer)[:2] * gridshape, qspace_in=False, qspace_out=False, units='pixels'
                )

                # manually make inelastic field
                psi_inelastic = Hn0_shifted[:, None] * elastic_probe

                
                for remaining_layer in range(layer+int(apply_Hn0_to_prior_slice), th):
                    # get the correct transmission function
                    P_used_ionized, T_used_ionized = select_correct_ms_precursor(dopant_depths, remaining_layer, P_doped, T_doped, P_undoped, T_undoped)

                    # psi_inelastic = multislice_single_layer(pyms.ensure_torch_array(P_used_ionized, device='cuda'), T_used_ionized, psi_inelastic)
                    psi_inelastic = multislice_single_layer(P_doped_layer_gpu, T_used_ionized, psi_inelastic)
                                
                if return_realspace:
                    output += torch.sum(
                        torch.abs(
                            psi_inelastic
                        )**2 
                    , axis=0).cpu().numpy().squeeze()
                else:
                    output += torch.sum(
                        torch.abs(
                            torch.fft.fft2(psi_inelastic)
                        )**2
                    , axis=0).cpu().numpy().squeeze()
            
        # plt.figure()
        # plt.imshow(
        #     np.fft.fftshift(np.abs((elastic_probe[0, 10].cpu().numpy()))).squeeze()
        # )
        # plt.show()

        if not apply_Hn0_to_prior_slice:
            # in the end, advance the elastic wavefield
            elastic_probe = multislice_single_layer(P_doped_layer_gpu, T_used_elastic, elastic_probe)

        # plt.figure()
        # plt.imshow(
        #     np.fft.fftshift(np.abs((elastic_probe[0, 10].cpu().numpy()))).squeeze()
        # )
        # plt.show()

    # free consumed memory
    try:
        del Hn0_shifted
        del Hn0
        del P_doped_layer_gpu

        if P_doped is None or T_doped is None:
            del T_undoped

            for key in list(T_doped.keys()):
                del T_doped[key]
    except:
        ...

    elastic_probe = elastic_probe.cpu().numpy()
    
    torch.cuda.empty_cache()

    if return_elastic_wavefield:
        return output, elastic_probe
    else:
        return output




def STEM_MS_doping_proper_doping(
        structure,
        dopant_species_set,
        dopant_depths,
        dopant_locations,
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
        debugging=False,
        debugging_proc_func=lambda x, P, T: x,
) -> np.ndarray:
    # dopant_locations: fraction of super cell, three coordinates per dopant
    # probe_loc:  fraction of super cell

    # You can now pass in a second dopant and specify where it i

    ux, uy, uz = structure.unitcell
    rsize = np.asarray([ux, uy]) * tiling

    # checks
    if len(dopant_species_set) != len(dopant_depths) or len(dopant_locations) != len(dopant_depths):
        raise Exception('inputs must be of same length.')
        
    # make undoped P, T
    if P_undoped is None or T_undoped is None:
        P_undoped, T_undoped = pyms.multislice_precursor(
                    structure=structure,
                    gridshape=gridshape,
                    eV=eV,
                    subslices=subslices,
                    tiling=tiling,
                    nT=nT,
                    device='cpu',
                    showProgress=False,
                    displacements=displacements,
                    fractional_occupancy=True,
                )
        P_undoped = (np.asarray(P_undoped))
        T_undoped = (np.asarray(T_undoped))

    P_undoped = (pyms.ensure_torch_array(P_undoped, device='cuda'))
    T_undoped = (pyms.ensure_torch_array(T_undoped, device='cuda'))
    
    if P_doped is None or T_doped is None:
        # make doped layers
        P_doped = {}
        T_doped = {}
        # loop through each layer and check for dopants
        for layer in range(th):
            b_dopant_found, mask = check_for_dopants_in_layer(dopant_depths, layer)

            if b_dopant_found is False:
                # if not dopant then place default propagator
                P_doped[layer] = P_undoped
                T_doped[layer] = T_undoped
                continue

            dopant_species_in_layer = np.asarray(dopant_species_set)[mask]
            dopant_locations_in_layer = np.asarray(dopant_locations)[mask]

            # make doped superslab
            doped_slab_structure = make_doped_superslab_multiple_dopants(
                structure=structure,
                tiling=tiling,
                doping_species_list=dopant_species_in_layer,
                doping_atom_loc_list=dopant_locations_in_layer,
            )

            # make multislice precursor for doped superslab
            P_doped_layer, T_doped_layer = pyms.multislice_precursor(
                        structure=doped_slab_structure,
                        gridshape=gridshape,
                        eV=eV,
                        subslices=subslices,
                        tiling=[1,1],
                        nT=nT,
                        device='cpu',
                        showProgress=False,
                        displacements=displacements,
                        fractional_occupancy=True,
                    )
            
            P_doped[layer] = (np.asarray(P_doped_layer))
            T_doped[layer] = T_doped_layer.to('cuda')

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
        
        elastic_probe = pyms.fourier_shift(probe, probe_loc, qspacein=False, qspaceout=False, pixel_units=False)

    elastic_probe = pyms.ensure_torch_array(elastic_probe, device='cuda')

    # calculate wavefield
    for layer in range(th):

        # get the correct transmission function
        P_used_elastic, T_used_elastic = select_correct_ms_precursor(dopant_depths, layer, P_doped, T_doped, P_undoped, T_undoped)
        # P_used_elastic = P_doped[layer]
        # T_used_elastic = T_doped[layer]

        if debugging:
            plt.figure()
            plt.imshow(debugging_proc_func(elastic_probe, P_used_elastic, T_used_elastic))
            plt.show()

        # in the end, advance the elastic wavefield
        T_random_index = np.random.randint(len(T_used_elastic))
        # print(layer, elastic_probe)

        elastic_probe = multislice_single_layer(P_used_elastic, T_used_elastic[T_random_index], elastic_probe)

    # del elastic_probe
    P_undoped = P_undoped.to('cpu')
    T_undoped = T_undoped.to('cpu')
    for T_doped_i in T_doped.values():
        T_doped_i = T_doped_i.to('cpu')

    if return_realspace:
        return np.abs(elastic_probe)**2
    else:
        return (torch.abs(torch.fft.fft2(elastic_probe))**2).cpu().numpy()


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
    """
    Compute layer-resolved doped multislice transmission functions.

    For each layer of the specimen, this function identifies dopant atoms, 
    modifies the structure to include them, and computes the corresponding 
    transmission function using a multislice precursor calculation.

    Parameters
    ----------
    structure : object
        Base crystal structure object representing the undoped unit cell or 
        supercell.
    tiling : tuple of int
        Number of repetitions of the unit cell in the (x, y) directions for 
        constructing the simulation supercell.
    gridshape : tuple of int
        Number of pixels along (x, y) in the simulation grid.
    subslices : int
        Number of slices into which each structural layer is subdivided 
        for propagation.
    th : int
        Number of layers along the beam direction (sample thickness in 
        unit cell layers).
    dopant_unitcell_locations : ndarray
        Array of dopant atom information, typically shape (N, 4), where each 
        row contains (x, y, z, species) or similar format.
    dopant_unitcell_depths : array-like
        Array mapping each dopant atom to its depth index (layer assignment).
    device : str
        Target compute device for storing results, e.g., `"cpu"` or `"cuda"`.

    Returns
    -------
    dict of torch.Tensor
        A dictionary mapping each layer index (int) to its computed doped 
        transmission function on the specified device.

    Raises
    ------
    Exception
        If a dopant is expected in a layer but none are found, indicating 
        an input inconsistency.

    Notes
    -----
    - The function calls an external multislice precursor routine 
      (e.g., `pyms.multislice_precursor`).
    - Dopants are inserted on a per-layer basis using 
      `make_doped_superslab_multiple_dopants`.
    - Transmission functions are automatically transferred to the specified 
      `device`.

    """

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
    """
    Select the correct multislice transmission function for a given layer.

    Parameters
    ----------
    dopant_depths : array-like
        Depth indices of dopant atoms. (Currently unused in selection, 
        but may be used for additional logic in the future.)
    layer : int
        Index of the layer being processed.
    T_doped : dict
        Dictionary mapping layer indices to doped transmission functions.
    T_undoped : torch.Tensor or similar
        Transmission function to use for undoped layers.

    Returns
    -------
    torch.Tensor or similar
        Transmission function for the specified layer.
    """
    if layer in T_doped:
        return T_doped[layer]
    else:
        return T_undoped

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
    """
    Simulate STEM multislice imaging for a doped structure with proper treatment of 
    dopant species.

    This function performs a multislice (MS) simulation of scanning transmission 
    electron microscopy (STEM) for a given atomic structure that includes 
    dopant atoms. It handles probe propagation through the specimen and 
    computes both doped and undoped configurations, optionally returning 
    real-space data.

    Parameters
    ----------
    structure : object
        Crystal structure model containing atomic positions and species.
    dopant_unitcell_locations : list
        Expects a list of lists, each list corresponds to the fractional coordinates 
        of each dopant in the unit cell. The final entry is the species of the dopant at the 
        given site. The lateral coordinates are specified in terms of the tiled super cell.
    dopant_unitcell_depths:
        Depths of dopants specified in units of unitcells.
    th : float
        Specimen thickness (in angstroms).
    tiling : tuple of int
        Number of unit cell repetitions along each spatial dimension.
    probe_loc : tuple of float
        Lateral probe position in fractional coordinates relative to super cell.
    probe_app : float
        Probe convergence semi-angle (in mrad).
    gridshape : tuple of int
        Shape of the simulation grid (pixels in x and y).
    subslices : int
        Number of slices into which the structure is divided for propagation.
    eV : float
        Electron beam energy (in eV).
    nT : int
        Number of probe positions or tilt angles simulated.
    displacements : bool, optional
        Whether to include thermal displacements (default is True).
    df_fraction : float, optional
        Fraction for dark-field imaging, if applicable.
    df_index : int, optional
        Index for selecting a specific dark-field detector channel.
    aberrations : list, optional
        List of probe aberration coefficients.
    return_realspace : bool, optional
        If True, returns real-space wavefunctions or images (default False).
    P_undoped, T_undoped : object, optional
        Pre-computed probe (P) and transmission (T) functions for the undoped structure.
    P_doped, T_doped : object, optional
        Pre-computed probe (P) and transmission (T) functions for the doped structure.
    elastic_probe : object, optional
        Pre-computed elastic scattering probe to bypass recalculation. Probes should be passed in in real-space
    config : dict, optional
        Additional configuration parameters.

    Returns
    -------
    results : dict
        Dictionary containing simulated signals, including doped and undoped 
        images, and optionally real-space information.

    Notes
    -----
    - This function assumes the presence of multislice utilities for 
      propagating the probe and handling doped/undoped potential differences.
    - Results may depend strongly on grid sampling and aberration settings.

    """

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
    """
    Simulate STEM multislice imaging for a doped structure with proper treatment of 
    dopant species.

    This function performs a multislice (MS) simulation of scanning transmission 
    electron microscopy (STEM) for a given atomic structure that includes 
    dopant atoms. It handles probe propagation through the specimen and 
    computes both doped and undoped configurations, optionally returning 
    real-space data.

    Parameters
    ----------
    structure : object
        Crystal structure model containing atomic positions and species.
    dopant_unitcell_locations : list
        Expects a list of lists, each list corresponds to the fractional coordinates 
        of each dopant in the unit cell. The final entry is the species of the dopant at the 
        given site. The lateral coordinates are specified in terms of the tiled super cell.
    dopant_unitcell_depths:
        Depths of dopants specified in units of unitcells.
    th : float
        Specimen thickness (in angstroms).
    tiling : tuple of int
        Number of unit cell repetitions along each spatial dimension.
    probe_loc : tuple of float
        Lateral probe position in fractional coordinates relative to super cell.
    probe_app : float
        Probe convergence semi-angle (in mrad).
    gridshape : tuple of int
        Shape of the simulation grid (pixels in x and y).
    subslices : int
        Number of slices into which the structure is divided for propagation.
    eV : float
        Electron beam energy (in eV).
    nT : int
        Number of probe positions or tilt angles simulated.
    ionized_species: list
        Species to be ionized.
    Hn0: list
        Pre-computed transition potentials.
    displacements : bool, optional
        Whether to include thermal displacements (default is True).
    df_fraction : float, optional
        Fraction for dark-field imaging, if applicable.
    df_index : int, optional
        Index for selecting a specific dark-field detector channel.
    aberrations : list, optional
        List of probe aberration coefficients.
    return_realspace : bool, optional
        If True, returns real-space wavefunctions or images (default False).
    P_undoped, T_undoped : object, optional
        Pre-computed probe (P) and transmission (T) functions for the undoped structure.
    P_doped, T_doped : object, optional
        Pre-computed probe (P) and transmission (T) functions for the doped structure.
    elastic_probe : object, optional
        Pre-computed elastic scattering probe to bypass recalculation. Probes should be passed in in real-space
    config : dict, optional
        Additional configuration parameters.

    Returns
    -------
    results : dict
        Dictionary containing simulated signals, including doped and undoped 
        images, and optionally real-space information.

    Notes
    -----
    - This function assumes the presence of multislice utilities for 
      propagating the probe and handling doped/undoped potential differences.
    - Results may depend strongly on grid sampling and aberration settings.

    """
    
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
    




