import numpy as np
import pyms
import copy
import matplotlib.pyplot as plt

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

            if np.array_equal(
                np.asarray(doping_atom_loc[:3]),
                np.asarray([x, y, z]),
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
    return np.fft.ifft2(np.fft.fft2(psi * T.squeeze()) * P)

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

    return P_used, T_used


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
    ionized_dopant_depths = np.asarray(dopant_depths)[np.asarray(dopant_species_set) == ionized_species]
    ionized_dopant_locations = np.asarray(dopant_locations)[np.asarray(dopant_species_set) == ionized_species]
        
    # make undoped P, T
    P_undoped, T_undoped = pyms.multislice_precursor(
                structure=structure,
                gridshape=gridshape,
                eV=eV,
                subslices=subslices,
                tiling=tiling,
                nT=nT,
                device='cpu',
                showProgress=False,
                displacements=False,
                fractional_occupancy=True,
            )
    P_undoped = (np.asarray(P_undoped))
    T_undoped = (np.asarray(T_undoped))
    

    # make Hn0
    if Hn0 is None:
        Hn0 = pyms.get_transitions(ionized_species, n, ell, epsilon, eV, gridshape, rsize, order=1, contr=1)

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
                    subslices=subslices,
                    tiling=[1,1],
                    nT=nT,
                    device='cpu',
                    showProgress=False,
                    displacements=False,
                    fractional_occupancy=True,
                )
        
        P_doped[layer] = (np.asarray(P_doped_layer))
        T_doped[layer] = (np.asarray(T_doped_layer))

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
    incident_probe = copy.deepcopy(elastic_probe)

    # If the wavefield is far off the optic axis, then we need to carefully handle 
    # the placement of the transition potential which will require shift correction at 
    # greater beam tilts.
    def get_beam_offset(probe_i, layer):
        return 0, 0
        beam_masks = np.abs(np.fft.fft2(probe_i)) > 1e-10
        qx, qy = pyms.q_space_array(gridshape, rsize, )
        qx_masked, qy_masked = qx * beam_masks, qy * beam_masks
        qx_mean_offset = qx_masked.sum() / np.sum(beam_masks); qy_mean_offset = qy_masked.sum() / np.sum(beam_masks)
        qx_mean_offset_rad = qx_mean_offset / pyms.wavev(eV); qy_mean_offset_rad = qy_mean_offset / pyms.wavev(eV)
        
        # calculate ionized atom offsets in projection
        dopant_depths_frac = np.asarray(dopant_locations)[:, -1]
        dopant_depths_from_entrance = (dopant_depths_frac + np.arange(len(dopant_depths_frac))) * uz # angstroms
        dopant_depths_from_entrance_slice_floored = np.floor(dopant_depths_from_entrance/uz) * uz # since each slice is projected, then round dopant depths accordingly
        
        # dopant_depths_from_exit = uz * th - dopant_depths_from_entrance_slice_floored # angstroms
        dopant_depths_from_exit = dopant_depths_from_entrance_slice_floored # angstroms
        
        lateral_delta_A_x = dopant_depths_from_exit * np.sin(qx_mean_offset_rad); lateral_delta_A_y = dopant_depths_from_exit * np.sin(qy_mean_offset_rad)
        lateral_delta_frac_x = lateral_delta_A_x/rsize[0]; lateral_delta_frac_y = lateral_delta_A_y/rsize[1]
        return lateral_delta_frac_x*0, lateral_delta_frac_y*0

    # calculate wavefield
    output = np.zeros_like(elastic_probe)

    for layer in range(th):

        # get the correct transmission function
        P_used_elastic, T_used_elastic = select_correct_ms_precursor(dopant_depths, layer, P_doped, T_doped, P_undoped, T_undoped)
        
        if apply_Hn0_to_prior_slice:
            # at the start, advance the elastic wavefield
            elastic_probe = multislice_single_layer(P_used_elastic, T_used_elastic, elastic_probe)

        # check if ionized dopant present in current layer
        b_ionized_dopant_found, mask = check_for_dopants_in_layer(ionized_dopant_depths, layer)
        
        for ionized_dopant_location_in_layer in ionized_dopant_locations[mask]:
            # if dopant found then spawn inelastic wavefield and propagate
            if b_ionized_dopant_found:

                # if dopant found then propagate inelastic wavefield
                # Hn0_shifted = []
                # for incident_probe_i in incident_probe.squeeze():
                #     lateral_delta_frac_x, lateral_delta_frac_y = get_beam_offset(incident_probe_i, layer)
                #     Hn0_shifted_i = pyms.fourier_shift(Hn0, np.asarray(ionized_dopant_location_in_layer)[:2], qspacein=False, qspaceout=False, pixel_units=False)
                #     Hn0_shifted.append(Hn0_shifted_i)
                Hn0_shifted = pyms.fourier_shift(Hn0, np.asarray(ionized_dopant_location_in_layer)[:2], qspacein=False, qspaceout=False, pixel_units=False)
                # plt.figure()
                # plt.imshow(
                #     np.abs(elastic_probe[0][-1])**2
                # )
                # plt.colorbar()
                # plt.title('elastic_probe')
                # plt.show()
                    
                # manually make inelastic field
                psi_inelastic = Hn0_shifted * elastic_probe[None]

                # if layer == 1:
                #     return Hn0_shifted, elastic_probe
                
                for remaining_layer in range(layer+int(apply_Hn0_to_prior_slice), th):
                    # get the correct transmission function
                    P_used_ionized, T_used_ionized = select_correct_ms_precursor(dopant_depths, remaining_layer, P_doped, T_doped, P_undoped, T_undoped)

                    # plt.figure()
                    # plt.imshow(
                    #     np.abs(T_used_ionized.squeeze())
                    # )
                    # plt.title(f'T_used_ionized remaining_layer={remaining_layer}')
                    # plt.colorbar()
                    # plt.show()

                    psi_inelastic = multislice_single_layer(P_used_ionized, T_used_ionized, psi_inelastic)

                    # plt.figure()
                    # plt.imshow(
                    #     np.abs(psi_inelastic[0][-1])**2
                    # )
                    # plt.title(f'psi_inelastic remaining_layer={remaining_layer}')
                    # plt.colorbar()
                    # plt.show()
                
                # return Hn0_shifted, elastic_probe, psi_inelastic
                
                if return_realspace:
                    output += np.sum(
                        np.abs(
                            (psi_inelastic.squeeze())
                        )**2
                    , axis=0)
                else:
                    output += np.sum(
                        np.abs(
                            np.fft.fft2(psi_inelastic.squeeze())
                        )**2
                    , axis=0)


                # plt.figure()
                # plt.imshow(
                #     np.abs(Hn0_shifted[0][0]) + np.abs(Hn0_shifted[-1][0])
                # )
                # plt.colorbar()
                # plt.show()

                

                # plt.figure()
                # plt.imshow(
                #     np.abs(output[0][-1])
                # )
                # plt.colorbar()
                # plt.show()


                
        if not apply_Hn0_to_prior_slice:
            # in the end, advance the elastic wavefield
            elastic_probe = multislice_single_layer(P_used_elastic, T_used_elastic, elastic_probe)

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
    
    if P_doped is None or T_doped is None:
        # make doped layers
        P_doped = {}
        T_doped = {}
        # loop through each layer and check for dopants
        for layer in range(th):
            b_dopant_found, mask = check_for_dopants_in_layer(dopant_depths, layer)

            if b_dopant_found is False:
                # if not dopant then place default propagator
                P_doped[layer] = (np.asarray(P_undoped))
                T_doped[layer] = (np.asarray(T_undoped))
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
            T_doped[layer] = (np.asarray(T_doped_layer))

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

    # calculate wavefield
    for layer in range(th):

        # get the correct transmission function
        # P_used_elastic, T_used_elastic = select_correct_ms_precursor(dopant_depths, layer, P_doped, T_doped, P_undoped, T_undoped)
        P_used_elastic = P_doped[layer]
        T_used_elastic = T_doped[layer]

        if debugging:
            plt.figure()
            plt.imshow(debugging_proc_func(elastic_probe, P_used_elastic, T_used_elastic))
            plt.show()

        # in the end, advance the elastic wavefield
        T_random_index = np.random.randint(len(T_used_elastic))
        # print(layer, elastic_probe)

        elastic_probe = multislice_single_layer(P_used_elastic, T_used_elastic[T_random_index], elastic_probe)

    if return_realspace:
        return np.abs(elastic_probe)**2
    else:
        return np.abs(np.fft.fft2(elastic_probe))**2
