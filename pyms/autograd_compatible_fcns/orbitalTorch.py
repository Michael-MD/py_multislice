import numpy as np
import torch
import pyms
from pyms.autograd_compatible_fcns.special import _as_torch


def linear_interp_torch(x, xp, fp, fill_value=0.0):
    """
    Linear 1-D interpolation for torch tensors.
    xp: 1-D sorted tensor of x-coordinates
    fp: 1-D tensor of y-coordinates (same length as xp)
    x: scalar or tensor of x-coordinates to evaluate

    Returns a tensor of same shape as x. Values outside xp range are set to fill_value.
    This uses torch.searchsorted and pure torch ops so it's autograd-friendly w.r.t. fp.
    """
    xp = xp.contiguous()
    fp = fp.contiguous()
    x_was_scalar = False
    if not torch.is_tensor(x):
        x = torch.as_tensor(np.asarray(x), dtype=xp.dtype, device=xp.device)
    else:
        x = x.to(dtype=xp.dtype, device=xp.device)

    if x.dim() == 0:
        x = x.unsqueeze(0)
        x_was_scalar = True

    # find insertion indices
    idx = torch.searchsorted(xp, x)
    idx0 = (idx - 1).clamp(min=0, max=xp.numel() - 1)
    idx1 = idx.clamp(min=0, max=xp.numel() - 1)

    x0 = xp[idx0]
    x1 = xp[idx1]
    y0 = fp[idx0]
    y1 = fp[idx1]

    denom = x1 - x0
    # avoid division by 0
    t = torch.zeros_like(denom)
    mask = denom != 0
    t[mask] = (x[mask] - x0[mask]) / denom[mask]
    y = y0 + t * (y1 - y0)

    # out-of-bounds mask
    oob = (x < xp[0]) | (x > xp[-1])
    if oob.any():
        y = y.clone()
        y[oob] = torch.as_tensor(fill_value, dtype=xp.dtype, device=xp.device)

    if x_was_scalar:
        return y.squeeze(0)
    return y

class orbitalTorch:
    """
    A (mostly) drop-in replacement of the original orbital class, but using
    torch for interpolation and evaluation so autograd can flow through
    interpolated wavefunction values. The external file/pfac parts are left
    intact; after loading we convert arrays to torch.
    """

    def __init__(self, Z: int, config: str, n: int, ell: int, epsilon=1, pref='orb'):
        self.pref = pref
        if pref == 'orb':
            self.from_orb(Z, config, n, ell, epsilon)
        else:
            self.from_pfac(Z, config, n, ell, epsilon)

    def from_pfac(self, Z: int, config: str, n: int, ell: int, epsilon=1):
        raise Exception('PFAC UNIMPLEMENTED.')

    def from_orb(self, Z: int, config: str, n: int, ell: int, epsilon=1):
        import pyms
        import numpy as _np

        self.pref = 'orb'
        self.Z = Z
        self.config = config
        self.n = n
        self.ell = ell
        assert ell > -1, (
            "Angular momentum quantum number ell = " + str(ell) + ". Must be >= 0"
        )
        if self.n == 0:
            assert epsilon > 0, "Energy of continuum electron must be > 0"
            self.epsilon = epsilon

        if n == 0:
            if pyms.full_orbital_filling(self.Z) == config:
                self.from_pfac(Z, config, n, ell, epsilon)
                return

            for (full, missing) in (zip(pyms.full_orbital_filling(self.Z).split(), config.split())):
                if full != missing:
                    nn=int(full[0])
                    angmom = full[1]
                    break
        else:
            nn = n
            angmom = ["s", "p", "d", "f"][ell]

        try:
            f = open(f'orb files/{pyms.atomic_symbol[Z]}_{nn}{angmom}.orb', 'r')
        except FileNotFoundError:
            self.from_pfac(Z, config, n, ell, epsilon)
            return

        energy = float(f.readline())
        if n == 0:
            self.energy = epsilon
        else:
            self.energy = -energy

        J = int(f.readline())

        N = 2_000
        Pnl = np.zeros(N)
        for i in range(0, N):
            Pnl[i] = f.readline()

        # Bound wavefunction
        if n > 0:
            self.r = np.array(range(2_000))*0.0015
            self.ilast = N
            # convert to torch
            r_t = torch.as_tensor(self.r, dtype=torch.get_default_dtype())
            Pnl_t = torch.as_tensor(Pnl, dtype=torch.get_default_dtype())

            def wfn_bound(r_in):
                return linear_interp_torch(r_in, r_t, Pnl_t, fill_value=0.0)

            self.__wfn = wfn_bound
            self.r_t = r_t
            self.wfn_t = Pnl_t
            return

        # continuum
        lpr = ell
        self.r = np.array(range(20_000))*0.0015
        Npot = 10_000
        V = np.zeros(Npot)
        for i in range(0, Npot):
            V[i] = f.readline()
        V = np.array(V)

        eps=epsilon/13.6
        Nfull = 20_000
        V_ext = np.empty(Nfull)
        V_ext[0:10_000] = V
        h = 0.0015
        V_ext[10_000:] = -2 / np.linspace(10_001, Nfull, 10_000) / h

        def g(n_idx):
            return -lpr*(lpr+1)/(((n_idx*h)**2)) - V_ext[n_idx] + eps

        P = np.empty(Nfull)
        P[0] = 0
        P[1] = h**(lpr+1)
        h212 = h**2 / 12
        P[2] = 2*P[1]*(1-5*h212*g(1))
        P[2] /= 1+h212*g(2)
        for nn_idx in range(3,Nfull):
            P[nn_idx] = 2*P[nn_idx-1]*(1-5*h212*g(nn_idx-1)) - P[nn_idx-2]*(1+h212*g(nn_idx-2))
            P[nn_idx] /= (1+h212*g(nn_idx))

        r_np = self.r
        P_orb = P
        r_t = torch.as_tensor(r_np, dtype=torch.get_default_dtype())
        P_t = torch.as_tensor(P_orb, dtype=torch.get_default_dtype())

        # normalisation (keep numpy calculation)
        r0 = self.r[np.argmax(P)]
        A = 1-(1/(2*eps*r0))*(1-5/(4*eps*r0)-lpr*(lpr+1)/(2*r0))
        norm = A/(np.max(P)*np.sqrt(np.pi)*(eps)**.25)
        P_orb = P*norm
        P_t = torch.as_tensor(P_orb, dtype=torch.get_default_dtype())

        self.ilast = 2000-1

        # Use linear interpolation across the large grid. Outside range -> fill_value=0
        self.P_orb_inside_r = r_t
        self.P_orb_inside_v = P_t

        def wvfn(r_in):
            # r_in may be torch or numpy; behavior:
            input_was_numpy = isinstance(r_in, np.ndarray)
            r_t_in = _as_torch(r_in, dtype=self.P_orb_inside_r.dtype)
            out_t = linear_interp_torch(r_t_in, self.P_orb_inside_r, self.P_orb_inside_v, fill_value=0.0)
            if input_was_numpy:
                return out_t.detach().cpu().numpy()
            return out_t

        self.__wfn = wvfn
        self.r_t = r_t
        self.wfn_t = P_t

        print('from orb')

    def __call__(self, r):
        # Accept torch tensors or numpy arrays/scalars. If torch is provided,
        # return torch (autograd-friendly). If numpy provided, return numpy for
        # backwards compatibility.
        is_numpy_in = isinstance(r, np.ndarray) or isinstance(r, (float, int)) and not torch.is_tensor(r)
        if torch.is_tensor(r):
            r_t = r
            want_numpy_out = False
        else:
            # convert numeric / numpy to torch
            r_t = _as_torch(r, dtype=getattr(self, 'r_t', torch.get_default_dtype()))
            want_numpy_out = is_numpy_in

        if self.pref == 'orb':
            res = self.__wfn(r_t)
            if want_numpy_out:
                if torch.is_tensor(res):
                    return res.detach().cpu().numpy()
                else:
                    return np.asarray(res)
            return res

        # pfac branch
        # mask inside tabulated region
        r_arr = r_t
        mask_in = (r_arr >= self.r[0]) & (r_arr < self.r[self.ilast - 1])
        out = None
        if mask_in.any():
            out_in = linear_interp_torch(r_arr[mask_in], self.r_t[: self.ilast], self.wfn_t[: self.ilast], fill_value=0.0)
            out = torch.zeros_like(r_arr, dtype=self.wfn_t.dtype)
            out[mask_in] = out_in
        else:
            out = torch.zeros_like(r_arr, dtype=self.wfn_t.dtype)

        # bound wave functions return now
        if self.n > 0:
            if want_numpy_out:
                return out.detach().cpu().numpy()
            return out

        # between region I and II (linear blend as before)
        mask_mid = (r_arr >= self.r[self.ilast - 1]) & (r_arr <= self.r[self.ilast + 1])
        if mask_mid.any():
            r1 = self.r[self.ilast - 1]
            r2 = self.r[self.ilast + 1]
            PA = self.__amplitude(torch.as_tensor(r2)) * torch.sin(self.__phase(torch.as_tensor(r2)))
            TB = linear_interp_torch(torch.as_tensor(r1), self.r_t[: self.ilast], self.wfn_t[: self.ilast])
            out_mid = (PA - TB) / (r2 - r1) * (r_arr[mask_mid] - r1) + TB
            out[mask_mid] = out_mid

        # region II: use amplitude* sin(phase)
        mask_out = r_arr > self.r[self.ilast + 1]
        if mask_out.any():
            out[mask_out] = self.__amplitude(r_arr[mask_out]) * torch.sin(self.__phase(r_arr[mask_out]))

        if want_numpy_out:
            return out.detach().cpu().numpy()
        return out


from pyms.autograd_compatible_fcns.special import Interp1d


class orbitalInterfaceTorch:
    """
    Minimal drop-in replacement for orbitalTorch.
    Maintains interface but strips all functionality.
    """

    def __init__(self, Z: int, config: str, n: int, ell: int, epsilon=1, pref='orb', N=1000):
        self.pref = pref
        self.Z = Z
        self.config = config
        self.n = n
        self.ell = ell
        self.epsilon = epsilon

        self.r_min = 0
        self.r_max = 50
        self.ilast = N
        self.r = torch.linspace(self.r_min, self.r_max, N)

        self.wvfn = Interp1d(
            x=self.r,
            y=torch.zeros(N).requires_grad_(),
            fill_value=(0, 0),
            bounds_error=False,
        )

        self.from_orb(Z, config, n, ell, epsilon)

    def from_orb(self, Z: int, config: str, n: int, ell: int, epsilon=1):
        import pyms
        import numpy as _np

        self.pref = 'orb'
        self.Z = Z
        self.config = config
        self.n = n
        self.ell = ell
        assert ell > -1, (
            "Angular momentum quantum number ell = " + str(ell) + ". Must be >= 0"
        )

        if self.n == 0:
            assert epsilon > 0, "Energy of continuum electron must be > 0"
            self.epsilon = epsilon

        nn = n
        angmom = ["s", "p", "d", "f"][ell]

        try:
            f = open(f'orb files/{pyms.atomic_symbol[Z]}_{nn}{angmom}.orb', 'r')
        except FileNotFoundError:
            raise Exception('Cannot find suitable orb file.')

        energy = float(f.readline())
        self.energy = -energy
        
    def __call__(self, r):

        return self.wvfn(r)
