"""EELS model used to generate the archived Fig. 3 inference results.

This is a direct, self-contained copy of the model support needed to load and
reuse the saved results. Spatial widths, including Gaussian blur widths, are
expressed in physical coordinates rather than pixels.
"""

from math import gamma

import numpy as np
from scipy.ndimage import gaussian_filter


def convolve_gaussian(image, grid_shape, real_shape, kernel_width):
    """Convolve an image with a Gaussian whose sigma is in real-space units."""
    pixel_size_y = real_shape[0] / grid_shape[0]
    pixel_size_x = real_shape[1] / grid_shape[1]
    sigma_y = kernel_width / pixel_size_y
    sigma_x = kernel_width / pixel_size_x
    return gaussian_filter(image, sigma=[sigma_y, sigma_x])


def take_by_value(a, val, axis=0, coords=None):
    """Extract a slice of ``a`` along ``axis`` using coordinate values."""
    axis = axis % a.ndim
    coords = np.asarray(coords)
    if isinstance(val, (tuple, list)):
        i0 = np.searchsorted(coords, val[0], side="left")
        i1 = np.searchsorted(coords, val[1], side="right")
        idx = slice(i0, i1)
    else:
        idx = int(np.abs(coords - val).argmin())
    index = [slice(None)] * a.ndim
    index[axis] = idx
    return a[tuple(index)]


def super_gaussian_2d(gridshape, real_size, centre=(0.0, 0.0), fwhm=1.0,
                      order=2, amplitude=1.0, normalize=False, discrete=False):
    """Generate a radially symmetric super-Gaussian profile."""
    ny, nx = (int(gridshape), int(gridshape)) if np.isscalar(gridshape) else gridshape
    ly, lx = (float(real_size), float(real_size)) if np.isscalar(real_size) else real_size
    y0, x0 = centre
    y = np.linspace(-ly / 2, ly / 2, ny, endpoint=False)
    x = np.linspace(-lx / 2, lx / 2, nx, endpoint=False)
    xx, yy = np.meshgrid(x, y)
    width = (fwhm / 2) / (np.log(2) ** (1 / (2 * order)))
    radius = np.sqrt((xx - x0) ** 2 + (yy - y0) ** 2)
    base = np.exp(-(radius / width) ** (2 * order))
    if not normalize:
        image = amplitude * base
    else:
        norm = base.sum() if discrete else np.pi * width**2 * gamma(1 + 1 / order)
        image = amplitude * base / norm
    return x, y, image


class RadialDiskModel:
    """Base model for cumulative radial disks."""

    profile_fn = None

    def __init__(self, rsize, gridshape):
        self.rsize = rsize
        self.gridshape = gridshape
        if self.profile_fn is None:
            raise ValueError("A radial profile function is required.")

    @property
    def pixel_area(self):
        return np.prod(self.rsize) / np.prod(self.gridshape)

    def single_disk(self, x0, y0, radius, amplitude, order):
        disk = self.profile_fn(
            self.gridshape, self.rsize,
            centre=(x0 - self.rsize[0] / 2, y0 - self.rsize[1] / 2),
            fwhm=2 * radius, order=order,
            amplitude=self.pixel_area * amplitude,
            normalize=True, discrete=False,
        )[-1] + 1e-10
        return np.clip(disk, 0, None)

    def generate_image(self, theta, order, offset=0):
        """Generate disks from x, y, delta-radius, amplitude groups."""
        theta = np.asarray(theta)
        if len(theta) % 4 != 0:
            raise ValueError("theta length must be a multiple of four.")
        image = np.zeros(self.gridshape, dtype=float)
        radius = 0.0
        for i in range(len(theta) // 4):
            x0, y0, delta, amplitude = theta[i * 4:(i + 1) * 4]
            radius += delta
            image += self.single_disk(x0, y0, radius, amplitude, order=order)
        return image + offset


class SuperGaussianDiskModel(RadialDiskModel):
    """Radial-disk model using a super-Gaussian profile."""

    profile_fn = staticmethod(super_gaussian_2d)


class SpectralGaussianDiskModel(SuperGaussianDiskModel):
    """Spatial super-Gaussian disks with a separable power-law EELS background."""

    def __init__(self, rsize, gridshape, signal_window, background_window,
                 A_means, A_stds, gamma, energy_loss_axis, order=None,
                 edge_func=None, edge_shape=None):
        self.rsize = rsize
        self.gridshape = gridshape
        self.signal_window = signal_window
        self.background_window = background_window
        self.A_means = A_means
        self.A_stds = A_stds
        self.gamma = gamma
        self.energy_loss_axis = energy_loss_axis
        self.energy_loss_axis_signal_window = take_by_value(
            energy_loss_axis, signal_window, axis=0, coords=energy_loss_axis
        )
        self.order = order
        self.full_background_spectrum, self.background_spectrum = self._build_background_datacube()
        if edge_func is not None:
            self.full_edge, self.edge = self._prepare_edge_shape(edge_func)
        elif edge_shape is not None:
            self.full_edge, self.edge = self._prepare_edge_shapearray(edge_shape)
        else:
            self.full_edge, self.edge = self._build_generic_edge_shape()
        self.background_mean_counts_per_pixel = self._make_background_mean_counts_per_pixel()

    def _build_background_datacube(self):
        full_spectrum = self.A_means[None] * self.energy_loss_axis[:, None, None] ** -self.gamma
        return full_spectrum, take_by_value(
            full_spectrum, self.signal_window, axis=0, coords=self.energy_loss_axis
        )

    def _prepare_edge_shape(self, edge_func):
        bin_width = self.energy_loss_axis[1] - self.energy_loss_axis[0]
        edge = edge_func(self.energy_loss_axis) * bin_width
        if np.sum(edge) == 0:
            raise ValueError("The edge appears empty.")
        edge = edge / edge.sum()
        return edge, take_by_value(edge, self.signal_window, axis=0, coords=self.energy_loss_axis)

    def _prepare_edge_shapearray(self, edge_shape):
        if np.sum(edge_shape) == 0:
            raise ValueError("The edge appears empty.")
        edge = edge_shape / edge_shape.sum()
        return edge, take_by_value(edge, self.signal_window, axis=0, coords=self.energy_loss_axis)

    def _build_generic_edge_shape(self):
        bin_width = self.energy_loss_axis[1] - self.energy_loss_axis[0]
        edge = np.zeros_like(self.energy_loss_axis)
        self.signal_mask = (
            (self.energy_loss_axis >= self.signal_window[0])
            & (self.energy_loss_axis <= self.signal_window[1])
        )
        edge[self.signal_mask] = bin_width
        edge = edge / edge.sum()
        return edge, take_by_value(edge, self.signal_window, axis=0, coords=self.energy_loss_axis)

    def _make_background_mean_counts_per_pixel(self):
        return (
            self.A_means[None]
            * take_by_value(
                self.energy_loss_axis[:, None, None] ** -self.gamma,
                self.signal_window, axis=0, coords=self.energy_loss_axis,
            )
        ).sum(0)

    def generate_disks(self, theta, order, offset):
        return super().generate_image(theta, order=order, offset=offset)

    def generate_image(self, theta, offset, order=None):
        if order is None:
            if self.order is None:
                raise ValueError("Specify a default order or pass one to generate_image.")
            order = self.order
        return self.background_mean_counts_per_pixel + self.generate_disks(theta, order=order, offset=offset)

    def generate_cube(self, theta, offset, include_background=True, order=None):
        if order is None:
            if self.order is None:
                raise ValueError("Specify a default order or pass one to generate_cube.")
            order = self.order
        signal_cube = self.generate_disks(theta, order=order, offset=offset)[None, ...] * self.edge[:, None, None]
        return signal_cube + self.background_spectrum if include_background else signal_cube
