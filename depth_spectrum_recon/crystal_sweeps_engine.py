import os
import sys
import torch

CURRENT_DIR = os.getcwd()
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)

sys.path.insert(0, CURRENT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, PARENT_DIR)

import numpy as np
import pyms
from pathlib import Path
import argparse
from pyms.utils.doping_utils import (
    EFSTEM_MS_doping_proper_doping_redone,
    doped_multislice_transmission_function,
)
from pyms.disk_fitting_utils.core_loss_imaging_dopants import core_loss_imaging_dopants
from depth_spectrum_recon.save_utils import save_slices

parser = argparse.ArgumentParser()

parser.add_argument('fname', type=str)
parser.add_argument('structure', type=str)
parser.add_argument('tiling', type=int)
parser.add_argument('th', type=int, help='thickness in uc')

parser.add_argument('z0', type=float, help='dopant depth in uc')
parser.add_argument('x', type=float, help='dopant x in frac. of uc') 
parser.add_argument('y', type=float, help='dopant y in frac. of uc') 
parser.add_argument('z', type=float, help='dopant z in frac. of uc')

parser.add_argument('--eV', type=float, default=300e3)
parser.add_argument('--app', type=float, default=30.0)
parser.add_argument('--nT', type=int, default=-1)
parser.add_argument('--N', type=int, default=256)
parser.add_argument('--scan_dim', type=int, default=200)
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--df', type=float, default=0)

parser.add_argument('--Z', type=int, default=26)
parser.add_argument('--n', type=int, default=2)
parser.add_argument('--ell', type=int, default=1)
parser.add_argument('--epsilon', type=float, default=10.0)
parser.add_argument('--order', type=int, default=1)
parser.add_argument('--contr', type=float, default=1.0)


args = parser.parse_args()

SCAN = (args.scan_dim, args.scan_dim)

EDGE = dict(
    Z=args.Z, 
    n=args.n, 
    ell=args.ell, 
    epsilon=args.epsilon,
    order=args.order, 
    contr=args.contr,
)  

tiling = [args.tiling, args.tiling]
gridshape = [args.N, args.N]
SUBSLICES = [1]
DISPLACEMENTS = False
dev = torch.device("cuda")

dopant_locs = [np.asarray([args.x, args.y, args.z, args.Z]) / [*tiling, 1, 1]]
dopant_depths = [args.z0]

def run_single():
    structure = pyms.structure.fromfile(f"Demos/Structures/{args.structure}")
    rsize = np.asarray(structure.unitcell[:2]) * tiling

    # ---------------- transition potentials (cached) ----------------
    Hn0 = np.asarray(pyms.get_transitions(
                args.Z, args.n, args.ell, args.epsilon, args.eV, gridshape, rsize, args.order, args.contr))

    I4d = core_loss_imaging_dopants(
        structure=structure,
        th=args.th,
        tiling=tiling,
        eV=args.eV,
        app=args.app,
        dopant_unitcell_locations=dopant_locs,
        dopant_unitcell_depths=dopant_depths,
        nT=args.nT,
        gridshape=gridshape,
        displacements=DISPLACEMENTS,
        df=args.df,
        batch_size=args.batch_size,
        ionized_species=args.Z,
        n=args.n,
        ell=args.ell,
        epsilon=args.epsilon,
        order=args.order,
        R_gridshape_x=args.scan_dim,
        R_gridshape_y=args.scan_dim,
        contr=args.contr,
        Hn0=Hn0,
        specimen_tilt=[0,0],
        return_4d_stem=True,
    )['I4d']
    I4d = np.asarray(I4d).reshape((*SCAN,*gridshape))

    return I4d, {
        'L': rsize[0],
        'rsize': rsize,
        'structure_cls': structure,
        'uz': structure.unitcell[-1],
    }

def print_run_summary(args):
    print("\n" + "="*70)
    print(" EF-STEM CORE LOSS SIMULATION RUN")
    print("="*70)

    print("\nOutput:")
    print(f"  File             : {args.fname}")

    print("\nStructure / Geometry:")
    print(f"  Structure        : {args.structure}")
    print(f"  Thickness        : {args.th} uc")
    print(f"  Tiling           : {args.tiling} x {args.tiling}")
    print(f"  Grid             : {args.N} x {args.N}")
    print(f"  Scan             : {args.scan_dim} x {args.scan_dim}")

    print("\nDopant:")
    print(f"  Element Z        : {args.Z}")
    print(f"  Depth (z0)       : {args.z0} uc")
    print(f"  Position (x,y,z) : ({args.x:.3f}, {args.y:.3f}, {args.z:.3f})")

    print("\nElectron Beam:")
    print(f"  Energy           : {args.eV/1000:.1f} keV")
    print(f"  Aperture         : {args.app} mrad")
    print(f"  Defocus          : {args.df}")
    print(f"  Batch size       : {args.batch_size}")

    print("\nTransition Parameters:")
    print(f"  n                : {args.n}")
    print(f"  ell              : {args.ell}")
    print(f"  epsilon          : {args.epsilon}")
    print(f"  order            : {args.order}")
    print(f"  contrast         : {args.contr}")

    print("\nOther:")
    print(f"  nT               : {args.nT}")
    print(f"  Device           : cuda")

    print("="*70 + "\n")

if __name__ == '__main__':
    print_run_summary(args)

    I4d, extra = run_single()

    print(f"Saving results to: {args.fname}")
    save_slices(args.fname, I4d, args=args, extra=extra)

    print("Simulation complete.\n")