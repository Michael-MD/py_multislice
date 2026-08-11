from pathlib import Path
import numpy as np

def save_slices(fname, I4D, extra, args):
    Path(fname).parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        fname,
        I4D=I4D,
        **vars(args),
        **extra,
    )