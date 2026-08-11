import os
import sys

CURRENT_DIR = os.getcwd()
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)

sys.path.insert(0, CURRENT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, PARENT_DIR)

import numpy as np

from efstem_core import simulate_efstem_vacuum, DATA_DIR
from pathlib import Path
import argparse

parser = argparse.ArgumentParser()

parser.add_argument('fname', type=str)
parser.add_argument('app', type=float)
parser.add_argument('eV', type=float)
parser.add_argument('z0', type=float)   # in A
parser.add_argument('--N', type=int, default=256)
parser.add_argument('--L', type=float, default=16.0)
parser.add_argument('--df', type=float, default=0.0)
parser.add_argument('--scan_dim', type=int, default=200)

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

X0 = args.L / 2


def save_slices(fname, I4D, extra):
    Path(fname).parent.mkdir(parents=True, exist_ok=True)
    # slices = scan_fft_slices_2d(I4D)
    np.savez_compressed(
        fname, 
        I4D=I4D,
        N=args.N, L=args.L, eV=args.eV, app=args.app, scan=np.array(SCAN), df=args.df,
        **extra,
    )

def run_single(z0):
    print(
        dict(
            Z=args.Z, n=args.n, ell=args.ell, epsilon=args.epsilon
        )
    )
    I4d = simulate_efstem_vacuum(
        N=args.N, L=args.L, eV=args.eV, app_mrad=args.app, dopants=[(X0, X0, z0)], scan_shape=SCAN,
        Z=args.Z, n=args.n, ell=args.ell, epsilon=args.epsilon, df=args.df,
    )

    save_slices(args.fname, I4d, dict(z0=z0, edge=EDGE))

if __name__ == '__main__':
    print('starting up')
    run_single(args.z0)
    print('done')