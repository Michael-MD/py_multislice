
import numpy as np
import matplotlib.pyplot as plt
from dynesty import NestedSampler
from dynesty import plotting as dyplot
from scipy.ndimage import gaussian_filter
from scipy import stats
import pyms
from scipy.signal import convolve2d
from scipy.stats import cauchy
import torch
from scipy.special import kv

# ---------------- GAUSSIAN -----------------

def circular_tophat_convolved_with_gaussian(
        gridshape,
        rsize, 
        theta,
    ):
    """
    Generate a 2D model composed of multiple circular top-hat (disk) functions
    convolved with Gaussian kernels.

    Each disk is defined by its center position, radius, amplitude, and Gaussian
    blur width. The disks are summed together to form the final model image.

    Parameters
    ----------
    gridshape : tuple of int
        Shape of the output image array as (ny, nx).
    theta : array-like of float
        Flattened list or array containing parameters for all disks, in groups of five:
            [x0, y0, r, A, sigma] * N
        where:
            x0, y0 : float
                Center coordinates of the disk (in the same units as `rsize`).
            r : float
                Radius of the disk.
            A : float
                Amplitude (intensity scaling factor).
            sigma : float
                Standard deviation of the Gaussian blur applied to the disk.
        For example, to model 3 disks, `theta` should have length 15.
    rsize : tuple of float
        Physical size of the grid in the x and y directions (e.g., in Ångströms or nm).

    Returns
    -------
    model : np.ndarray
        2D array of shape `gridshape`, containing the summed, Gaussian-smoothed
        circular top-hat model.

    Notes
    -----
    - The number of disks modeled is inferred as `len(theta) / 5`.
    - The function uses `scipy.ndimage.gaussian_filter` to perform the convolution.
    - This is useful for simulating intensity distributions or fitting circular
      features blurred by an imaging system.
    """
    
    xgrid, ygrid = np.meshgrid(
        np.linspace(0, rsize[0], gridshape[0]),
        np.linspace(0, rsize[1], gridshape[1]),
    )

    model = np.zeros(gridshape, dtype=float)
    for i in range(int(len(theta)/6)):
        x0, y0, r, A, sigma, offset = theta[6*i:6*(i+1)]
        disk = np.zeros_like(xgrid, dtype=float)
        mask = (xgrid - x0)**2 + (ygrid - y0)**2 <= r**2
        disk[mask] = 1.0
        disk = gaussian_filter(disk, sigma=sigma)
        model += disk / (np.pi * r**2)

    model /= np.max(model)
    model *= A

    model += 1e-10 + offset

    return model


# ---------------- LORENTZIAN -----------------

def lorentzian_kernel_2d(size: int, gamma: float):
    ax = np.linspace(-(size - 1) / 2, (size - 1) / 2, size)
    xv, yv = np.meshgrid(ax, ax)
    r = np.sqrt(xv**2 + yv**2)
    kernel = cauchy.pdf(r, scale=gamma)
    kernel /= kernel.sum()
    return kernel

def lorentzian_blur(image: np.ndarray, gamma: float = 2.0, size: int = 31):
    """
    Apply Lorentzian blur to a 2D image (non-periodic boundaries).
    
    Parameters
    ----------
    image : np.ndarray
        2D array (grayscale image)
    gamma : float
        Blur strength (half-width at half-maximum)
    size : int
        Kernel size (odd)
    """
    kernel = lorentzian_kernel_2d(size, gamma)
    # 'same' keeps image size; 'symm' avoids wrapping at borders
    return convolve2d(image, kernel, mode='same', boundary='symm')



import numpy as np
from scipy import special, integrate

def disk_lorentzian_convolution_2d_fast(
    gridshape,
    rsize,
    R,
    x0, y0,
    gamma,
    kmax=128.0,
    nk=2048,
    k_spacing="linear",
    kmin=1e-8
):
    """
    Compute 2D convolution (D * L)(r) = γ R ∫_0^{kmax} k K1(γ k) J1(k R) J0(k r) dk
    using:
      - radial symmetry (compute only for unique r values)
      - vectorized k-space integration (simpson/trapz over a 1D k-grid)
    
    Parameters
    ----------
    gridshape : (ny, nx)
        Pixel dimensions of output image.
    rsize : (Lx, Ly)
        Physical sizes in same units as R and gamma.
    R : float
        Disk radius.
    gamma : float
        Lorentzian half-width parameter.
    kmax : float
        Upper integration cutoff in k-space (default 128).
    nk : int
        Number of k samples to use (default 2048). Increase for accuracy.
    k_spacing : {'linear','log'}
        Whether to sample k linearly or logarithmically. 'log' helps capture behavior near k=0 and large-k tails.
    kmin : float
        Small positive lower bound to avoid singular k=0 evaluations (default 1e-8).
    
    Returns
    -------
    image : np.ndarray
        2D array of shape `gridshape` with (D * L)(r) evaluated on the realspace grid centered at 0.
    """
    ny, nx = gridshape
    Lx, Ly = rsize

    # --- build centered coordinate grid and radial distances ---
    x = np.linspace(0, Lx, nx)
    y = np.linspace(0, Ly, ny)
    xv, yv = np.meshgrid(x, y)
    r_grid = np.sqrt((xv-x0)**2 + (yv-y0)**2)

    # Flatten and find unique radii (with mapping back)
    r_flat = r_grid.ravel()
    # Round small floating differences so radii that are effectively equal map together
    # rounding precision chosen relative to the pixel spacing
    dx = min(Lx / nx, Ly / ny)
    precision = max(8, int(-np.log10(dx) + 1))
    r_rounded = np.round(r_flat, decimals=precision)
    uniq_vals, inv_idx = np.unique(r_rounded, return_inverse=True)
    r_unique = uniq_vals  # radial distances to compute

    # --- build k grid ---
    if k_spacing == "linear":
        k = np.linspace(kmin, kmax, nk)
    elif k_spacing == "log":
        # logspace from kmin->kmax
        k = np.exp(np.linspace(np.log(kmin), np.log(kmax), nk))
    else:
        raise ValueError("k_spacing must be 'linear' or 'log'")

    # --- precompute k-dependent factor: k * K1(gamma*k) * J1(k*R) ---
    # For small arguments, special.k1 behaves ~ 1/(gamma*k) so k*k1(gamma*k) ~ 1/gamma -> numerically OK.
    k_gamma = gamma * k
    # use special.k1 for modified Bessel K1 and special.j1, j0 for J1, J0
    with np.errstate(divide="ignore", invalid="ignore"):
        kK1 = k * special.k1(k_gamma)
    # handle potential NaN/infs at extremely small k due to numerical issues:
    # use asymptotic limit: k * K1(gamma*k) -> 1/gamma  as k->0
    if k[0] <= 1e-6:
        kK1[0] = 1.0 / gamma

    J1_kR = special.j1(k * R)
    kernel_k = kK1 * J1_kR   # shape (nk,)

    # --- compute J0(k * r_unique) matrix and integrate ---
    # Create a (nk, n_r) matrix of J0(k[:,None] * r_unique[None, :])
    # For memory reasons, if n_r is large we can chunk over r_unique. We'll handle chunking automatically.
    n_r = r_unique.size
    # allocate array for results
    integral_vals = np.zeros(n_r, dtype=float)

    # integration weights: use Simpson or trapezoid based on nk parity
    # We'll call scipy.integrate.simpson which is vectorized along axis=0
    chunk_size = 4096  # number of radii to process at once (tweak if memory heavy)
    for start in range(0, n_r, chunk_size):
        stop = min(start + chunk_size, n_r)
        r_chunk = r_unique[start:stop]    # shape (m,)
        # compute J0 matrix: shape (nk, m)
        KR = np.outer(k, r_chunk)         # (nk, m)
        J0_mat = special.j0(KR)           # (nk, m)

        # integrand(k, r) = kernel_k[:,None] * J0_mat
        integrand = kernel_k[:, None] * J0_mat  # (nk, m)

        # integrate over k using Simpson (axis=0 -> integrate along k)
        # simpson returns shape (m,)
        int_chunk = integrate.simpson(integrand, k, axis=0)
        integral_vals[start:stop] = int_chunk

    # Multiply by prefactor gamma * R
    result_r = gamma * R * integral_vals   # shape (n_r,)

    # Map back to full grid
    image_flat = result_r[inv_idx]
    image = image_flat.reshape((ny, nx))

    return image


def disk_lorentzian_convolution_2d_torch(
    gridshape,
    rsize,
    R,
    x0, y0,
    gamma,
    kmax=128.0,
    nk=2048,
    k_spacing="linear",
    kmin=1e-8,
    device=None,
    dtype=torch.float32,
    chunk_size=4096
):
    """
    GPU-accelerated version of disk_lorentzian_convolution_2d_fast using PyTorch.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ny, nx = gridshape
    Lx, Ly = rsize

    # --- coordinate grid ---
    x = torch.linspace(0, Lx, nx, device=device, dtype=dtype)
    y = torch.linspace(0, Ly, ny, device=device, dtype=dtype)
    xv, yv = torch.meshgrid(x, y, indexing="xy")
    r_grid = torch.sqrt((xv - x0) ** 2 + (yv - y0) ** 2)

    # --- unique radii mapping ---
    r_flat = r_grid.flatten()
    dx = min(Lx / nx, Ly / ny)
    precision = max(8, int(-torch.log10(torch.tensor(dx)).item() + 1))
    r_rounded = torch.round(r_flat * 10**precision) / 10**precision

    uniq_vals, inv_idx = torch.unique(r_rounded, return_inverse=True)
    r_unique = uniq_vals

    # --- build k grid ---
    if k_spacing == "linear":
        k = torch.linspace(kmin, kmax, nk, device=device, dtype=dtype)
    elif k_spacing == "log":
        k = torch.exp(torch.linspace(torch.log(torch.tensor(kmin, device=device, dtype=dtype)),
                                     torch.log(torch.tensor(kmax, device=device, dtype=dtype)),
                                     nk))
    else:
        raise ValueError("k_spacing must be 'linear' or 'log'")

    # --- precompute k-dependent kernel ---
    k_gamma = gamma * k
    kK1 = k * torch.special.modified_bessel_k1(k_gamma)
    if k[0] <= 1e-6:
        kK1[0] = 1.0 / gamma

    J1_kR = torch.special.bessel_j1(k * R)
    kernel_k = kK1 * J1_kR  # (nk,)

    # --- integrate over k for each radius ---
    n_r = r_unique.numel()
    integral_vals = torch.zeros(n_r, device=device, dtype=dtype)

    for start in range(0, n_r, chunk_size):
        stop = min(start + chunk_size, n_r)
        r_chunk = r_unique[start:stop]

        # (nk, m)
        KR = torch.outer(k, r_chunk)
        J0_mat = torch.special.bessel_j0(KR)
        integrand = kernel_k[:, None] * J0_mat

        # Trapezoidal integration along k (axis=0)
        dk = torch.diff(k)
        trapz = 0.5 * torch.sum((integrand[:-1, :] + integrand[1:, :]) * dk[:, None], dim=0)

        integral_vals[start:stop] = trapz

    # --- prefactor ---
    result_r = gamma * R * integral_vals

    # --- map back ---
    image_flat = result_r[inv_idx]
    image = image_flat.reshape((ny, nx))

    return image.cpu().numpy()


def disk_lorentzian_convolution_2d_torch_variable_gamma(
    gridshape,
    rsize,
    R,
    x0, y0,
    gamma_func,
    kmax=128.0,
    nk=2048,
    k_spacing="linear",
    kmin=1e-8,
    device=None,
    dtype=torch.float32,
    chunk_size=4096,
    x=None, y=None, xv=None, yv=None,
):
    """
    GPU-accelerated version of disk_lorentzian_convolution_2d_fast using PyTorch.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ny, nx = gridshape
    Lx, Ly = rsize

    # --- coordinate grid ---
    if (
        x is None or
        y is None or
        xv is None or
        yv is None
    ):
        x = torch.linspace(0, Lx, nx, device=device, dtype=dtype)
        y = torch.linspace(0, Ly, ny, device=device, dtype=dtype)
        xv, yv = torch.meshgrid(x, y, indexing="xy")
    r_grid = torch.sqrt((xv - x0) ** 2 + (yv - y0) ** 2)

    # --- unique radii mapping ---
    r_flat = r_grid.flatten()
    dx = min(Lx / nx, Ly / ny)
    precision = max(8, int(-torch.log10(torch.tensor(dx)).item() + 1))
    r_rounded = torch.round(r_flat * 10**precision) / 10**precision

    uniq_vals, inv_idx = torch.unique(r_rounded, return_inverse=True)
    r_unique = uniq_vals

    # --- build k grid ---
    if k_spacing == "linear":
        k = torch.linspace(kmin, kmax, nk, device=device, dtype=dtype)
    elif k_spacing == "log":
        k = torch.exp(torch.linspace(torch.log(torch.tensor(kmin, device=device, dtype=dtype)),
                                     torch.log(torch.tensor(kmax, device=device, dtype=dtype)),
                                     nk))
    else:
        raise ValueError("k_spacing must be 'linear' or 'log'")

    # --- precompute k-dependent kernel ---
    J1_kR = torch.special.bessel_j1(k * R)
    # kernel_k = kK1 * J1_kR  # (nk,)

    # --- integrate over k for each radius ---
    n_r = r_unique.numel()
    integral_vals = torch.zeros(n_r, device=device, dtype=dtype)

    for start in range(0, n_r, chunk_size):
        stop = min(start + chunk_size, n_r)
        r_chunk = r_unique[start:stop]

        gamma_r_chunk = gamma_func(r_chunk)
        k_gamma = torch.outer(k, gamma_r_chunk)
        kK1 = k[:, None] * torch.special.modified_bessel_k1(k_gamma)

        if k[0] <= 1e-6:
            kK1[0, :] = 1.0 / gamma_r_chunk

        # (nk, m)
        KR = torch.outer(k, r_chunk)
        J0_mat = torch.special.bessel_j0(KR)
        integrand = kK1 * J1_kR[:, None] * J0_mat

        # Trapezoidal integration along k (axis=0)
        dk = torch.diff(k)
        trapz = 0.5 * torch.sum((integrand[:-1, :] + integrand[1:, :]) * dk[:, None], dim=0)

        integral_vals[start:stop] = trapz * gamma_r_chunk

    # --- prefactor ---
    result_r = R * integral_vals

    # --- map back ---
    image_flat = result_r[inv_idx]
    image = image_flat.reshape((ny, nx))

    return image.cpu().numpy()




def circular_tophat_convolved_with_lorentzian(
        gridshape,
        rsize, 
        theta,
        normalize_by_sum=False,
    ):
    """
    Generate a 2D model composed of multiple circular top-hat (disk) functions
    convolved with lorentzian kernels.

    Each disk is defined by its center position, radius, amplitude, and lorentzian
    blur width. The disks are summed together to form the final model image.

    Parameters
    ----------
    gridshape : tuple of int
        Shape of the output image array as (ny, nx).
    theta : array-like of float
        Flattened list or array containing parameters for all disks, in groups of five:
            [x0, y0, r, A, gamma] * N
        where:
            x0, y0 : float
                Center coordinates of the disk (in the same units as `rsize`).
            r : float
                Radius of the disk.
            A : float
                Amplitude (intensity scaling factor).
            gamma : float
                Standard deviation of the lorentzian blur applied to the disk.
        For example, to model 3 disks, `theta` should have length 15.
    rsize : tuple of float
        Physical size of the grid in the x and y directions (e.g., in Ångströms or nm).

    Returns
    -------
    model : np.ndarray
        2D array of shape `gridshape`, containing the summed, lorentzian-smoothed
        circular top-hat model.

    Notes
    -----
    - The number of disks modeled is inferred as `len(theta) / 5`.
    - The function uses `scipy.ndimage.gaussian_filter` to perform the convolution.
    - This is useful for simulating intensity distributions or fitting circular
      features blurred by an imaging system.
    """
    
    model = np.zeros(gridshape, dtype=float)
    for i in range(int(len(theta)/6)):
        x0, y0, R, A, gamma, offset = theta[6*i:6*(i+1)]
        # disk = np.zeros_like(xgrid, dtype=float)
        # mask = (xgrid - x0)**2 + (ygrid - y0)**2 <= r**2
        # disk[mask] = 1.0
        # disk = lorentzian_blur(disk, gamma=gamma)

        
        # disk = disk_lorentzian_convolution_2d_fast(
        #     gridshape,
        #     rsize,
        #     R,
        #     x0, y0,
        #     gamma,
        #     kmax=100,
        #     nk=1000,
        # )

        # disk = disk_lorentzian_convolution_2d_torch(
        #     gridshape,
        #     rsize,
        #     R,
        #     x0, y0,
        #     gamma,
        #     kmax=100,
        #     nk=50000,
        # )

        def gamma_linear_safe_wrapper(R, gamma):
            def gamma_linear_safe(r, R0=0.3*R, R1=1*R, eps=1e-8):
                ramp = (r - R0) / (R1 - R0)
                return torch.clamp(ramp, eps, gamma)
            return gamma_linear_safe

        disk = disk_lorentzian_convolution_2d_torch_variable_gamma(
            gridshape,
            rsize,
            R,
            x0, y0,
            kmax=100,
            nk=50000,
            gamma_func=gamma_linear_safe_wrapper(R, gamma),
        )

        disk = np.clip(disk, 0, None)
        # disk = np.abs(disk)
        model += disk / (np.pi * R**2)


    if normalize_by_sum:
        model /= np.sum(model)
    else:
        # while dividing by max is quick way to normalize, you run into issues
        # if the majority of the disk is outside the FOV, in that case we need an 
        # analytic expression. This is given by
        #    10**2 / (10**2 + gamma_linear_safe_wrapper(10, 5)(torch.tensor([0])))
        # which we will approximate as 1.
        # model /= np.max(model)
        model /= 1
    model *= A

    model += 1e-10 + offset

    return model


def circular_tophat_convolved_with_lorentzian_narrow(
        gridshape,
        rsize, 
        theta,
    ):
    """
    Generate a 2D model composed of multiple circular top-hat (disk) functions
    convolved with lorentzian kernels.

    Each disk is defined by its center position, radius, amplitude, and lorentzian
    blur width. The disks are summed together to form the final model image.

    Parameters
    ----------
    gridshape : tuple of int
        Shape of the output image array as (ny, nx).
    theta : array-like of float
        Flattened list or array containing parameters for all disks, in groups of five:
            [x0, y0, r, A, gamma] * N
        where:
            x0, y0 : float
                Center coordinates of the disk (in the same units as `rsize`).
            r : float
                Radius of the disk.
            A : float
                Amplitude (intensity scaling factor).
            gamma : float
                Standard deviation of the lorentzian blur applied to the disk.
        For example, to model 3 disks, `theta` should have length 15.
    rsize : tuple of float
        Physical size of the grid in the x and y directions (e.g., in Ångströms or nm).

    Returns
    -------
    model : np.ndarray
        2D array of shape `gridshape`, containing the summed, lorentzian-smoothed
        circular top-hat model.

    Notes
    -----
    - The number of disks modeled is inferred as `len(theta) / 5`.
    - The function uses `scipy.ndimage.gaussian_filter` to perform the convolution.
    - This is useful for simulating intensity distributions or fitting circular
      features blurred by an imaging system.
    """
    
    xgrid, ygrid = np.meshgrid(
        np.linspace(0, rsize[0], gridshape[0]),
        np.linspace(0, rsize[1], gridshape[1]),
    )

    model = np.zeros(gridshape, dtype=float)
    for i in range(int(len(theta)/6)):
        x0, y0, r, A, gamma, offset = theta[6*i:6*(i+1)]
        disk = np.zeros_like(xgrid, dtype=float)
        mask = (xgrid - x0)**2 + (ygrid - y0)**2 <= r**2
        disk[mask] = 1.0
        disk = lorentzian_blur(disk, gamma=gamma)
        model += disk / (np.pi * r**2)

    model /= np.max(model)
    model *= A

    model += 1e-10 + offset

    return model


# -------------- STUDENT-T -------------------


def disk_student_t_convolution_2d_torch(
    gridshape,
    rsize,
    R,
    x0, y0,
    nu,
    kmax=128.0,
    nk=2048,
    k_spacing="linear",
    kmin=1e-8,
    device=None,
    dtype=torch.float32,
    chunk_size=4096
):
    """
    GPU-accelerated version of disk_lorentzian_convolution_2d_fast using PyTorch.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ny, nx = gridshape
    Lx, Ly = rsize

    # --- coordinate grid ---
    x = torch.linspace(0, Lx, nx, device=device, dtype=dtype)
    y = torch.linspace(0, Ly, ny, device=device, dtype=dtype)
    xv, yv = torch.meshgrid(x, y, indexing="xy")
    r_grid = torch.sqrt((xv - x0) ** 2 + (yv - y0) ** 2)

    # --- unique radii mapping ---
    r_flat = r_grid.flatten()
    dx = min(Lx / nx, Ly / ny)
    precision = max(8, int(-torch.log10(torch.tensor(dx)).item() + 1))
    r_rounded = torch.round(r_flat * 10**precision) / 10**precision

    uniq_vals, inv_idx = torch.unique(r_rounded, return_inverse=True)
    r_unique = uniq_vals

    # --- build k grid ---
    if k_spacing == "linear":
        k = torch.linspace(kmin, kmax, nk, device=device, dtype=dtype)
    elif k_spacing == "log":
        k = torch.exp(torch.linspace(torch.log(torch.tensor(kmin, device=device, dtype=dtype)),
                                     torch.log(torch.tensor(kmax, device=device, dtype=dtype)),
                                     nk))
    else:
        raise ValueError("k_spacing must be 'linear' or 'log'")
    

    # --- precompute k-dependent kernel ---

    ksqrtnu = k * np.sqrt(nu)
    HT_ST = torch.from_numpy(kv(nu/2, ksqrtnu.cpu().numpy())).to('cuda') * (ksqrtnu)**(nu/2) * 2**(1-nu/2) / torch.exp(torch.lgamma(torch.tensor(nu/2)))

    J1_kR = torch.special.bessel_j1(k * R)  # J_1(kR)
    kernel_k = HT_ST * J1_kR  # (nk,)

    # --- integrate over k for each radius ---
    n_r = r_unique.numel()
    integral_vals = torch.zeros(n_r, device=device, dtype=dtype)

    for start in range(0, n_r, chunk_size):
        stop = min(start + chunk_size, n_r)
        r_chunk = r_unique[start:stop]

        # (nk, m)
        KR = torch.outer(k, r_chunk)
        J0_mat = torch.special.bessel_j0(KR)        # J_0(kr)
        integrand = kernel_k[:, None] * J0_mat

        # Trapezoidal integration along k (axis=0)
        dk = torch.diff(k)
        trapz = 0.5 * torch.sum((integrand[:-1, :] + integrand[1:, :]) * dk[:, None], dim=0)

        integral_vals[start:stop] = trapz

    # --- prefactor ---
    result_r = R * integral_vals

    # --- map back ---
    image_flat = result_r[inv_idx]
    image = image_flat.reshape((ny, nx))

    return image.cpu().numpy()




def circular_tophat_convolved_with_student_t(
        gridshape,
        rsize, 
        theta,
    ):
    """
    Generate a 2D model composed of multiple circular top-hat (disk) functions
    convolved with lorentzian kernels.

    Each disk is defined by its center position, radius, amplitude, and lorentzian
    blur width. The disks are summed together to form the final model image.

    Parameters
    ----------
    gridshape : tuple of int
        Shape of the output image array as (ny, nx).
    theta : array-like of float
        Flattened list or array containing parameters for all disks, in groups of five:
            [x0, y0, r, A, gamma] * N
        where:
            x0, y0 : float
                Center coordinates of the disk (in the same units as `rsize`).
            r : float
                Radius of the disk.
            A : float
                Amplitude (intensity scaling factor).
            nu : float
                
        For example, to model 3 disks, `theta` should have length 15.
    rsize : tuple of float
        Physical size of the grid in the x and y directions (e.g., in Ångströms or nm).

    Returns
    -------
    model : np.ndarray
        2D array of shape `gridshape`, containing the summed, lorentzian-smoothed
        circular top-hat model.

    Notes
    -----
    - The number of disks modeled is inferred as `len(theta) / 5`.
    - The function uses `scipy.ndimage.gaussian_filter` to perform the convolution.
    - This is useful for simulating intensity distributions or fitting circular
      features blurred by an imaging system.
    """
    
    model = np.zeros(gridshape, dtype=float)
    for i in range(int(len(theta)/6)):
        x0, y0, R, A, nu, offset = theta[6*i:6*(i+1)]

        disk = disk_student_t_convolution_2d_torch(
            gridshape,
            rsize,
            R,
            x0, y0,
            nu=nu,
            kmax=100,
            nk=50000,
        )

        disk = np.clip(disk, 0, None)
        # disk = np.abs(disk)
        model += disk / (np.pi * R**2)


    model /= np.max(model)
    model *= A

    model += 1e-10 + offset

    return model
