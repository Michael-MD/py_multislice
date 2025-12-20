import torch
from tqdm import tqdm
from pyms.autograd_compatible_fcns.Hn0_utils import *

def EFSTEM_S_torch(
    structure,
    gridshape,
    eV,
    app,
    thicknesses,
    Ztarget,
    n,
    ell,
    epsilon,
    scan_posns=None,
    probes_shifted=None,
    df=0,
    subslices=None,
    tiling=None,
    contr=0.95,
    dtype=torch.float32,
    order=1,
    beam_tilt=None,
    specimen_tilt=None,
    tilt_units="mrad",
    aberrations=None,
    showProgress=True,
    ionization_cutoff=None,
    Hn0=None,
    P=None,
    T=None,
    PRISM_factor=None,
    save_s_mat=False,
    s_mat_filename=None,
    nT=1,
    S1=None,
    S2=None,
    extended_app=40,
    GPU_streaming=False,
    batch_size=3,
    S_offset=False,
    yield_single_layer=False,
    aperture_shift=None,
    ionization_sites=None,
    fractional_occupancies=None,
    use_coupled_basis=False,
    device=None,
    signal_list=None,
    displacements=False,
    return_elastic_wavefield=False,
    return_exit_surface_wavefield=False,
    skip_S1=False,
    skip_S2=False,
    perform_dwf_Hn0_shifting=False,
):
    """
    Perform an elemental mapping energy-filtered STEM (EFSTEM) simulation using
    S matrix. Fully PyTorch-based and autograd compatible.
    
    All tensor operations preserve gradients for automatic differentiation.
    """
    
    # Set default values for mutable arguments
    if subslices is None:
        subslices = [1.0]
    if tiling is None:
        tiling = [1, 1]
    if beam_tilt is None:
        beam_tilt = [0, 0]
    if specimen_tilt is None:
        specimen_tilt = [0, 0]
    if aberrations is None:
        aberrations = []
    if PRISM_factor is None:
        PRISM_factor = [1, 1]
    if aperture_shift is None:
        aperture_shift = [0, 0]
    
    tdisable, tqdm = pyms.tqdm_handler(showProgress)

    # Calculate grid size in Angstrom - convert to torch
    rsize = torch.zeros(3, dtype=dtype)
    rsize[:3] = torch.tensor(structure.unitcell[:3], dtype=dtype)
    rsize[:2] *= torch.tensor(tiling, dtype=dtype)

    # Choose GPU if available and CPU if not
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

    fractional_occupancy = structure.fractional_occupancy

    # Convert thicknesses to number of unit cells - keep as tensor
    nslices = torch.ceil(torch.tensor(thicknesses, dtype=dtype) / structure.unitcell[2]).long().item()

    # Convert gridshape and tiling to tensors
    gridshape_t = torch.tensor(gridshape, dtype=torch.long)
    tiling_t = torch.tensor(tiling, dtype=torch.long)

    if ionization_sites is not None:
        fractional_occupancies = torch.as_tensor(ionization_sites)[:, 3]

    if ionization_sites is None or (fractional_occupancies is None and fractional_occupancy is True):
        # Get the coordinates of the target atoms in a unit cell
        atoms_tensor = torch.as_tensor(structure.atoms, dtype=dtype)
        mask = atoms_tensor[:, 3] == Ztarget

        # Build up all ionization sites based on tiling
        coords_single_cell = atoms_tensor[mask]
        ionization_sites_list = []
        
        for i in range(tiling[0]):
            for j in range(tiling[1]):
                for coord in coords_single_cell:
                    ionization_sites_list.append(
                        torch.stack([
                            coord[0] + i, 
                            coord[1] + j, 
                            coord[2], 
                            coord[4], 
                            coord[5]
                        ])
                    )
        
        ionization_sites = torch.stack(ionization_sites_list)
        fractional_occupancies = ionization_sites[:, 3]
        dwfs = ionization_sites[:, 4]
        ionization_sites = ionization_sites[:, :3]
        
        # Adjust for tiling
        ionization_sites[:, 0] /= tiling[0]
        ionization_sites[:, 1] /= tiling[1]

    if Hn0 is None:

        get_transitions_func = get_transitions_torch

        Hn0 = get_transitions_func(
            Ztarget, n, ell, epsilon, eV, gridshape, rsize[:2], order=order, contr=contr
        )

    ionization_potentials = pyms.ensure_torch_array(Hn0, device='cpu').type(torch.cfloat)
    nsubslices = len(subslices)
    niterations = nslices * nsubslices

    if scan_posns is None and probes_shifted is None:
        scan_posns = pyms.generate_STEM_raster(rsize[0:2], eV, app)
    elif probes_shifted is not None:
        scan_posns = torch.zeros([*probes_shifted.shape[0:2], 2], dtype=dtype)
    
    # Ensure scan_posns is a tensor
    scan_posns = torch.as_tensor(scan_posns, dtype=dtype)

    # Initialize output tensor
    output = torch.zeros([*scan_posns.shape[0:2], *gridshape], dtype=dtype, device='cpu')

    if return_exit_surface_wavefield:
        inter = torch.zeros([*scan_posns.shape[0:2], *gridshape], dtype=torch.complex64, device=device)

    if (P is None or T is None) and (S1 is None or S2 is None):
        P, T = pyms.multislice_precursor(
            structure=structure,
            gridshape=gridshape,
            eV=eV,
            subslices=subslices,
            tiling=tiling,
            nT=nT,
            showProgress=False,
            specimen_tilt=specimen_tilt,
            tilt_units=tilt_units,
            displacements=displacements,
        )

    if s_mat_filename is not None and not save_s_mat:
        try:
            import pickle
            with open(s_mat_filename, 'rb') as file:
                S1, S2 = pickle.load(file)
        except:
            pass

    if S1 is None:
        S1 = pyms.scattering_matrix(
            rsize=rsize[0:2],
            propagators=P,
            transmission_functions=T,
            nslice=0,
            eV=eV,
            alpha=app,
            batch_size=batch_size,
            subslicing=True,
            device=device,
            showProgress=True,
            stored_gridshape=gridshape,
            GPU_streaming=GPU_streaming,
        )

    if S2 is None:
        S2 = pyms.scattering_matrix(
            rsize=rsize[0:2],
            propagators=P,
            transmission_functions=T,
            nslice=niterations,
            eV=eV,
            alpha=extended_app,
            batch_size=batch_size,
            subslicing=True,
            transposed=True,
            PRISM_factor=PRISM_factor,
            device=device,
            showProgress=True,
            stored_gridshape=gridshape,
            GPU_streaming=GPU_streaming,
        )
        
    P = pyms.ensure_torch_array(P, device=device).type(torch.cfloat)
    T = pyms.ensure_torch_array(T, device=device).type(torch.cfloat)

    if save_s_mat:
        import pickle
        if s_mat_filename is None:
            s_mat_filename = 's_mat.pkl'
        with open(s_mat_filename, 'wb') as file:
            pickle.dump([S1, S2], file)

    if probes_shifted is None:
        scan_max_x, scan_max_y = scan_posns.shape[:2]
        # Assume real space probe is passed in so perform Fourier transform
        probe = pyms.focused_probe(
            gridshape,
            rsize[:2],
            eV,
            app,
            df=df,
            aperture_shift=aperture_shift,
            aberrations=aberrations,
            beam_tilt=beam_tilt,
            tilt_units=tilt_units,
            qspace=True,
        )
        probe_ = pyms.ensure_torch_array(probe, device='cpu').type(torch.complex128)

        # Make array of shifted probes
        probes_shifted = torch.empty([*scan_posns.shape[0:2], *gridshape], dtype=torch.cfloat)
        for i in tqdm(range(scan_max_x), desc="Making shifted probes: ", disable=tdisable):
            for j in range(scan_max_y):
                probes_shifted[i, j] = pyms.fourier_shift_torch(
                    probe_, 
                    scan_posns[i, j] * gridshape_t.to(dtype), 
                    qspace_in=True, 
                    qspace_out=True,
                    dtype=dtype,
                )

    probes_shifted_expanded = probes_shifted.unsqueeze(0).type(torch.cfloat)

    Smatshape = S2.S.shape
    flattened_shape = [Smatshape[0], Smatshape[-2] * Smatshape[-1]]

    Smatshape_S1 = S1.S.shape
    flattened_shape_S1 = [Smatshape_S1[0], Smatshape_S1[-2] * Smatshape_S1[-1]]

    nsignals = 0
    if signal_list is not None:
        Veff = structure.make_effective_scattering_potential(
            signal_list,
            gridshape,
            eV,
            subslices,
            tiling,
            device=device,
            dtype=dtype,
            fractional_occupancy=True,
        )

        nsignals = Veff.shape[0]
        crosssec = torch.zeros((nsignals, *scan_posns.shape[:2]), dtype=torch.float32)

    # Convert gridshape to tensor for operations
    gridshape_prod = torch.tensor(gridshape, dtype=torch.long).prod()
    gridshape_sqrt = torch.sqrt(gridshape_prod.to(dtype))

    for islice in tqdm(range(niterations), desc="Slice: ", disable=tdisable):
        subslice = islice % nsubslices

        # Find inelastic transitions within this subslice
        zmin = 0.0 if subslice == 0 else subslices[subslice - 1]
        zmax = subslices[subslice]

        # Update S1
        if not GPU_streaming:
            S1.S = S1.S.to(device)
        else:
            S1.S = S1.S.to('cpu')

        if not skip_S1:
            S1.Propagate(
                islice + S_offset, P, T, subslicing=True, batch_size=batch_size, showProgress=False
            )

        S1.S = S1.S.to(device)

        probes_shifted_expanded_propagated = torch.matmul(
            probes_shifted_expanded.to(device)[..., S1.beams[0], S1.beams[1]], 
            S1.S.view(flattened_shape_S1)
        ).view(probes_shifted_expanded.shape) / gridshape_sqrt

        S1.S = S1.S.to('cpu')
        probes_shifted_expanded_propagated = probes_shifted_expanded_propagated.to('cpu')

        # Update S2
        if not GPU_streaming:
            S2.S = S2.S.to(device)
        else:
            S2.S = S2.S.to('cpu')

        S2.Propagate(
            niterations - islice - S_offset, P, T, subslicing=True, 
            batch_size=batch_size, showProgress=False, transpose=True,
        )

        if not GPU_streaming:
            S2.S = S2.S.to(device)
        else:
            S2.S = S2.S.to('cpu')

        if islice != 0 or S_offset:
            S2.S = torch.fft.ifft2(S2.S)

        S2_flattened = torch.transpose(S2.S.view(flattened_shape), 0, 1).to(torch.complex64).to(device)
        probes_shifted_expanded_propagated = probes_shifted_expanded_propagated.to(device)

        # Find atoms in this slice - use torch operations
        ionization_sites_z = ionization_sites[:, 2] % 1.0
        atoms_in_slice_mask = (ionization_sites_z >= zmin) & (ionization_sites_z < zmax)
        atoms_in_slice = torch.nonzero(atoms_in_slice_mask, as_tuple=False).squeeze(-1)

        # Do cross section calcs if requested
        if signal_list is not None:
            psi2 = torch.fft.fft2(torch.abs(probes_shifted_expanded_propagated)**2).to(device)
            crosssec = crosssec.to(device)
            for isignal in range(nsignals):
                crosssec[isignal] += torch.sum(
                    psi2 * Veff[isignal, subslice, :, :].to(device), 
                    dim=(-2, -1)
                ).real.squeeze()
            crosssec = crosssec.to('cpu')
            psi2 = psi2.to('cpu')

        for atom_idx in atoms_in_slice:
            atom = atom_idx.item()
            
            # Shift Hn0s to ionization site
            p_ = ionization_sites[atom, :2] * gridshape_t.to(dtype)

            if perform_dwf_Hn0_shifting:
                pixperA = gridshape_t.to(dtype) / torch.tensor(structure.unitcell[:2], dtype=dtype) / tiling_t.to(dtype)

                # Generate thermal displacements
                urms = torch.sqrt(torch.tensor(dwfs[atom], dtype=dtype)) * pixperA

                # Add displacement sampled from normal distribution
                disp = torch.randn(2, dtype=dtype, device='cpu') * urms
                p_ = p_ + disp

            ionization_potentials_shifted_expanded = pyms.fourier_shift_torch(
                ionization_potentials, 
                p_, 
                qspace_in=False, 
                qspace_out=False,
            ).unsqueeze(1).unsqueeze(1).to(device)

            # If fractional occupancy is requested then scale Hn0s appropriately
            if fractional_occupancy:
                ionization_potentials_shifted_expanded = torch.sqrt(
                    fractional_occupancies[atom]
                ) * ionization_potentials_shifted_expanded

            # Perform elementwise multiplication
            psi_n = probes_shifted_expanded_propagated * ionization_potentials_shifted_expanded

            if skip_S2:
                output += torch.sum(
                    torch.abs(torch.fft.fft2(psi_n))**2, dim=0
                ).cpu()
                continue

            psi_n = psi_n.view([*psi_n.shape[:-2], gridshape_prod])

            for Hn0i in range(len(ionization_potentials)):
                if return_exit_surface_wavefield:
                    inter.zero_()
                    inter[..., -S2.beams[0], -S2.beams[1]] = torch.matmul(
                        psi_n[Hn0i], S2_flattened
                    )
                    output += (torch.abs(torch.fft.ifft2(inter, dim=(-2, -1)))**2).cpu()
                else:
                    output[..., -S2.beams[0], -S2.beams[1]] += (
                        torch.abs(torch.matmul(psi_n[Hn0i], S2_flattened))**2
                    ).cpu()

        # Clean up to free memory
        try:
            del ionization_potentials_shifted_expanded
            del S2_flattened
            del psi_n
        except:
            pass

    # Return results
    if signal_list is None:
        if return_elastic_wavefield:
            S1.S = S1.S.to(device)
            probes_shifted_expanded = probes_shifted_expanded.to(device)

            probes_shifted_expanded_propagated = torch.matmul(
                probes_shifted_expanded.to(device)[..., S1.beams[0], S1.beams[1]], 
                S1.S.view(flattened_shape_S1)
            ).view(probes_shifted_expanded.shape) / gridshape_sqrt
            
            S1.S = S1.S.cpu()
            probes_shifted_expanded = probes_shifted_expanded.cpu()

            return (
                torch.fft.fft2(probes_shifted_expanded_propagated).cpu(), 
                output.cpu()
            )
        else:
            return output.cpu()
    else:
        return (output.cpu(), crosssec)