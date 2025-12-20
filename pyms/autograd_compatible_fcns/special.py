import torch


# utilities


def _as_torch(x, dtype=None, device=None):
    if isinstance(x, torch.Tensor):
        return x.to(dtype=dtype, device=device)
    else:
        return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


def sph_harm_torch(n, m, phi, theta):
    """
    SciPy-compatible spherical harmonic:
        scipy.special.sph_harm(n, m, phi, theta)

    Note argument order:
        phi = polar angle in [0, 2*pi)
        theta   = azimuthal angle in [0, pi]

    Returns a complex tensor broadcasted to theta/phi shapes.
    """
    # Convert to tensors
    theta = torch.as_tensor(theta)
    phi = torch.as_tensor(phi)

    # put device/dtype on theta if possible, otherwise phi
    device = theta.device if theta.numel() else phi.device
    # choose float dtype: prefer existing floating dtype, otherwise default
    if theta.is_floating_point():
        dtype = theta.dtype
    elif phi.is_floating_point():
        dtype = phi.dtype
    else:
        dtype = torch.get_default_dtype()

    # cast to chosen dtype on chosen device
    theta = theta.to(dtype=dtype, device=device)
    phi   = phi.to(dtype=dtype, device=device)

    # ints
    m = int(m)
    n = int(n)
    if n < 0:
        raise ValueError("n (degree) must be non-negative")
    if abs(m) > n:
        raise ValueError("|m| must be <= n")

    # x = cos(phi)
    x = torch.cos(phi)

    # Work with positive order m_abs
    m_abs = abs(m)
    m_f = float(m_abs)
    one = torch.tensor(1.0, dtype=dtype, device=device)
    pi_t = torch.tensor(torch.pi, dtype=dtype, device=device)

    # --- Base: P_m^m(x) = (-1)^m (2m-1)!! (1-x^2)^{m/2} ---
    # log double factorial via lgamma
    lgamma_arg = torch.tensor(m_f + 0.5, dtype=dtype, device=device)
    log_df = m_f * torch.log(torch.tensor(2.0, dtype=dtype, device=device)) + torch.lgamma(lgamma_arg) - 0.5 * torch.log(pi_t)
    df = torch.exp(log_df)  # scalar tensor

    cs = (-1.0) ** m_abs  # Condon-Shortley factor
    one_minus_x2 = torch.clamp(one - x * x, min=0.0)
    pow_term = torch.pow(one_minus_x2, (m_f / 2.0))
    Pmm = cs * df * pow_term

    # upward recurrence for P_n^{m_abs}
    if n == m_abs:
        Pnm = Pmm
    else:
        Pm1m = x * (2.0 * m_f + 1.0) * Pmm
        if n == m_abs + 1:
            Pnm = Pm1m
        else:
            Pnm2 = Pmm
            Pnm1 = Pm1m
            for ell in range(m_abs + 2, n + 1):
                ef = float(ell)
                Pn = ((2.0 * ef - 1.0) * x * Pnm1 - (ef + m_f - 1.0) * Pnm2) / (ef - m_f)
                Pnm2, Pnm1 = Pnm1, Pn
            Pnm = Pnm1

    # --- Normalization using m_abs ---
    n_f = float(n)
    lg_num = torch.lgamma(torch.tensor(n_f - m_f + 1.0, dtype=dtype, device=device))
    lg_den = torch.lgamma(torch.tensor(n_f + m_f + 1.0, dtype=dtype, device=device))
    log_norm = 0.5 * (torch.log(torch.tensor((2.0 * n_f + 1.0) / (4.0 * torch.pi), dtype=dtype, device=device)) + (lg_num - lg_den))
    N = torch.exp(log_norm)

    # build Y_n^{+|m|}
    cos_term = torch.cos(m_abs * theta)
    sin_term = torch.sin(m_abs * theta)
    exp_i_mabs_theta = cos_term + 1j * sin_term  # complex tensor
    Y_pos = N * Pnm * exp_i_mabs_theta

    # --- Apply SciPy negative-m rule ---
    if m < 0:
        sign = (-1.0) ** m_abs
        return sign * torch.conj(Y_pos)
    else:
        return Y_pos
    

def spherical_jn_torch(n, x, derivative=False, eps=1e-8):
    """
    Compute spherical Bessel j_n(x) (and optionally its analytic derivative)
    in a PyTorch-autograd-compatible way, consistent with scipy.special.spherical_jn.

    Arguments
    ---------
    n : int >= 0
    x : tensor-like (scalar or array). May be on CPU or CUDA; will be promoted to a float dtype.
    derivative : bool, optional
        If True returns (j_n, dj_n_dx). If False returns j_n.
    eps : float, optional
        Small-x threshold for using series approximations to avoid numerical problems.

    Returns
    -------
    jn : tensor same shape as x
    (optional) jn_der : tensor same shape as x (analytic derivative)
    """
    if n < 0:
        raise ValueError("n must be non-negative integer")
    n = int(n)

    x = torch.as_tensor(x)
    device = x.device
    # choose float dtype
    if x.is_floating_point():
        dtype = x.dtype
    else:
        dtype = torch.get_default_dtype()
        x = x.to(dtype=dtype, device=device)

    # make some constant tensors
    zero = torch.tensor(0.0, dtype=dtype, device=device)
    one = torch.tensor(1.0, dtype=dtype, device=device)
    eps_t = torch.tensor(float(eps), dtype=dtype, device=device)

    # handle shape
    # For vectorized operations below, we use x tensor directly.

    # Use safe definitions for j0 and j1, using series near x=0
    # j0 = sin(x)/x  -> limit 1   ; series: 1 - x^2/6 + x^4/120
    # j1 = sin(x)/x^2 - cos(x)/x -> limit 0 ; series: x/3 - x^3/30
    abs_x = torch.abs(x)
    small = abs_x < eps_t

    # compute full expressions (safe for nonzero x)
    # use torch.where to avoid divide-by-zero
    sinx = torch.sin(x)
    cosx = torch.cos(x)

    # regular forms
    j0_reg = sinx / x
    j1_reg = sinx / (x * x) - cosx / x

    # series approximations (Taylor) up to x^4/x^3 terms
    x2 = x * x
    j0_series = 1.0 - x2 / 6.0 + x2 * x2 / 120.0
    j1_series = x / 3.0 - x * x2 / 30.0  # x/3 - x^3/30

    # pick j0 and j1
    j0 = torch.where(small, j0_series, j0_reg)
    j1 = torch.where(small, j1_series, j1_reg)

    if n == 0:
        if derivative:
            # analytic derivative: j0' = -j1
            return j0, -j1
        return j0
    if n == 1:
        if derivative:
            # j1' = j0 - 2/x * j1  (since j_n' = j_{n-1} - (n+1)/x j_n)
            j1_der = j0 - 2.0 * j1 / x
            # guard small x for derivative: use series derivative near 0
            # series derivative of j1 ~ 1/3 - x^2/10 + ...
            j1_der_series = 1.0/3.0 - x2 / 10.0
            j1_der = torch.where(small, j1_der_series, j1_der)
            return j1, j1_der
        return j1

    # upward recurrence for n >= 2:
    jnm2 = j0
    jnm1 = j1
    # Note: recurrence uses divisions by x; for x==0 and n>0, jn=0 (we'll fix after recurrence)
    for ell in range(1, n):
        # compute j_{ell+1} from j_ell (jnm1) and j_{ell-1} (jnm2)
        ell_f = float(ell)
        coef = (2.0 * ell_f + 1.0) / x
        jn = coef * jnm1 - jnm2
        jnm2, jnm1 = jnm1, jn

    jn = jnm1  # this is j_n

    # For exact zeros at x==0: j_n(0) = 0 for n>0, j_0(0)=1 handled earlier
    # Replace potential NaNs/Infs (from division by zero) with exact limits
    if torch.any(small):
        # create mask for x==0 (or very small)
        mask = small
        # values of jn at small x scale like x^n: limit -> 0 for n>0
        jn = torch.where(mask, torch.zeros_like(jn), jn)

    if derivative:
        # use identity j_n' = j_{n-1} - (n+1)/x * j_n
        # we need j_{n-1} which is jnm2 after loop (it's in jnm2)
        jn_minus1 = jnm2
        jn_der = jn_minus1 - (n + 1.0) * jn / x
        # protect small x for derivative: use series approximations for small x
        if torch.any(small):
            # series for j_n near zero: j_n ~ x^n / ( (2n+1)!! )
            # derivative ~ n * x^{n-1} / (2n+1)!!  which -> finite (but 0 if n>1 and x->0)
            # For simplicity we'll set derivative to the series-leading behavior:
            # jn_der ~ 0 for small x when n>1, and for n==1 handled above.
            small_der = torch.zeros_like(jn_der)
            jn_der = torch.where(mask, small_der, jn_der)

        return jn, jn_der

    return jn

def integrate_tensor(func, a, b, n=1000):
    """
    Simple differentiable integration using the trapezoid rule.
    func: callable taking tensor inputs and returning tensor outputs
    a, b: scalar floats
    n: number of points
    """
    a = torch.tensor(a, dtype=torch.float32)
    b = torch.tensor(b, dtype=torch.float32)
    x = torch.linspace(a, b, n, device=func(a).device, dtype=func(a).dtype)
    y = func(x)
    dx = (b - a) / (n - 1)
    # trapezoid rule
    integral = dx * (0.5 * y[0] + y[1:-1].sum() + 0.5 * y[-1])
    return integral



import torch
import torch.nn.functional as F


class Interp1d:
    """
    PyTorch version of scipy.interpolate.interp1d
    
    Parameters:
    -----------
    x : torch.Tensor
        1-D array of real values (monotonically increasing)
    y : torch.Tensor
        N-D array of real values. The length of y along the interpolation
        axis must be equal to the length of x
    kind : str
        Specifies the kind of interpolation: 'linear', 'nearest', 'nearest-up',
        'zero', 'slinear', 'quadratic', 'cubic'. Default is 'linear'
    axis : int
        Specifies the axis of y along which to interpolate. Default is -1
    fill_value : float, "extrapolate", or (float, float)
        Value to use for points outside the data range. If "extrapolate",
        extrapolate based on the interpolation method. Default is NaN
    bounds_error : bool
        If True, a ValueError is raised when interpolating outside the data range
        and fill_value is not "extrapolate". Default is True
    """
    
    def __init__(self, x, y, kind='linear', axis=-1, fill_value=float('nan'), 
                 bounds_error=True):
        # Ensure x and y have compatible dtypes and preserve precision
        self.x = x.float() if x.dtype in [torch.int32, torch.int64, torch.int16, torch.int8] else x
        self.y = y.float() if y.dtype in [torch.int32, torch.int64, torch.int16, torch.int8] else y
        self.kind = kind
        self.axis = axis
        self.fill_value = fill_value
        self.bounds_error = bounds_error
        
        # Check that x is monotonically increasing
        if not torch.all(x[1:] > x[:-1]):
            raise ValueError("x must be monotonically increasing")
        
        # Move interpolation axis to last dimension
        if axis != -1 and axis != y.ndim - 1:
            self.y = torch.moveaxis(y, axis, -1)
        else:
            self.y = y
            
        if self.y.shape[-1] != len(x):
            raise ValueError(f"Length of y along axis {axis} must equal length of x")
    
    def __call__(self, x_new):
        """
        Evaluate the interpolant at x_new
        
        Parameters:
        -----------
        x_new : torch.Tensor
            Points to evaluate the interpolant at
            
        Returns:
        --------
        y_new : torch.Tensor
            Interpolated values
        """
        # Preserve dtype of input, but ensure at least float32 for interpolation
        x_new = torch.as_tensor(x_new, device=self.x.device)
        if x_new.dtype in [torch.int32, torch.int64, torch.int16, torch.int8]:
            x_new = x_new.float()
        # Use the higher precision dtype between x and x_new
        target_dtype = torch.promote_types(self.x.dtype, x_new.dtype)
        x_new = x_new.to(target_dtype)
        
        original_shape = x_new.shape
        x_new_flat = x_new.flatten()
        
        # Find indices for interpolation
        indices = torch.searchsorted(self.x, x_new_flat, right=False)
        indices = torch.clamp(indices, 1, len(self.x) - 1)
        
        # Handle bounds
        below_bounds = x_new_flat < self.x[0]
        above_bounds = x_new_flat > self.x[-1]
        out_of_bounds = below_bounds | above_bounds
        
        if self.bounds_error and torch.any(out_of_bounds) and self.fill_value != "extrapolate":
            raise ValueError("A value in x_new is below/above the interpolation range")
        
        # Perform interpolation
        if self.kind == 'linear' or self.kind == 'slinear':
            y_new = self._linear_interp(x_new_flat, indices)
        elif self.kind == 'nearest':
            y_new = self._nearest_interp(x_new_flat, indices)
        elif self.kind == 'nearest-up':
            y_new = self._nearest_up_interp(x_new_flat, indices)
        elif self.kind == 'zero':
            y_new = self._zero_interp(x_new_flat, indices)
        elif self.kind in ['quadratic', 'cubic']:
            y_new = self._polynomial_interp(x_new_flat, indices)
        else:
            raise ValueError(f"Unsupported interpolation kind: {self.kind}")
        
        # Handle out of bounds values
        if self.fill_value != "extrapolate" and torch.any(out_of_bounds):
            if isinstance(self.fill_value, tuple):
                fill_below, fill_above = self.fill_value
                y_new[..., below_bounds] = fill_below
                y_new[..., above_bounds] = fill_above
            else:
                y_new[..., out_of_bounds] = self.fill_value
        
        # Reshape to original shape
        new_shape = list(self.y.shape[:-1]) + list(original_shape)
        y_new = y_new.reshape(new_shape)
        
        # Move axis back if needed
        if self.axis != -1 and self.axis != self.y.ndim - 1:
            y_new = torch.moveaxis(y_new, -1, self.axis)
        
        return y_new
    
    def _linear_interp(self, x_new, indices):
        x0 = self.x[indices - 1]
        x1 = self.x[indices]
        y0 = self.y[..., indices - 1]
        y1 = self.y[..., indices]
        
        # Calculate weights
        w = (x_new - x0) / (x1 - x0)
        w = w.reshape([1] * (self.y.ndim - 1) + [-1])
        
        return y0 * (1 - w) + y1 * w
    
    def _nearest_interp(self, x_new, indices):
        x0 = self.x[indices - 1]
        x1 = self.x[indices]
        
        # Choose nearest point
        dist0 = torch.abs(x_new - x0)
        dist1 = torch.abs(x_new - x1)
        use_lower = dist0 <= dist1
        
        indices_nearest = torch.where(use_lower, indices - 1, indices)
        return self.y[..., indices_nearest]
    
    def _nearest_up_interp(self, x_new, indices):
        x0 = self.x[indices - 1]
        x1 = self.x[indices]
        
        # Choose nearest point, ties go to upper
        dist0 = torch.abs(x_new - x0)
        dist1 = torch.abs(x_new - x1)
        use_lower = dist0 < dist1
        
        indices_nearest = torch.where(use_lower, indices - 1, indices)
        return self.y[..., indices_nearest]
    
    def _zero_interp(self, x_new, indices):
        # Zero-order hold (use left value)
        return self.y[..., indices - 1]
    
    def _polynomial_interp(self, x_new, indices):
        # Simple polynomial interpolation using neighboring points
        if self.kind == 'quadratic':
            n = 3
        else:  # cubic
            n = 4
        
        # Get n neighboring points for each x_new
        y_new_list = []
        for i, idx in enumerate(indices):
            # Center the window around idx
            start = max(0, idx - n // 2)
            end = min(len(self.x), start + n)
            start = max(0, end - n)
            
            x_local = self.x[start:end]
            y_local = self.y[..., start:end]
            
            # Use Lagrange polynomial
            result = torch.zeros_like(self.y[..., 0])
            for j in range(len(x_local)):
                term = y_local[..., j].clone()
                for k in range(len(x_local)):
                    if j != k:
                        term = term * (x_new[i] - x_local[k]) / (x_local[j] - x_local[k])
                result = result + term
            y_new_list.append(result)
        
        return torch.stack(y_new_list, dim=-1)
