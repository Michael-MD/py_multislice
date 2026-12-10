"""Bilby priors and Poisson likelihood for the edge-window EELS cube.

Collected from the paper's inference_utils.py and likelihood_classes.py.
"""

import bilby
import numpy as np


def _get(val, i):
    return val[i] if isinstance(val, list) else val


def prior_constructor(offset_min, offset_max, delta_min, delta_max,
                      x_min, x_max, y_min, y_max, A_min, A_max,
                      order_min=None, order_max=None, n_disks=None):
    if n_disks is None:
        raise Exception('n_disks cannot be None.')

    priors = bilby.prior.PriorDict()
    priors['offset'] = bilby.prior.Uniform(minimum=offset_min, maximum=offset_max)
    for i in range(n_disks):
        priors[f'x{i}']     = bilby.prior.Uniform(minimum=_get(x_min, i),     maximum=_get(x_max, i))
        priors[f'y{i}']     = bilby.prior.Uniform(minimum=_get(y_min, i),     maximum=_get(y_max, i))
        priors[f'delta{i}'] = bilby.prior.Uniform(minimum=_get(delta_min, i), maximum=_get(delta_max, i))
        priors[f'A{i}']     = bilby.prior.Uniform(minimum=_get(A_min, i),     maximum=_get(A_max, i))

    if order_min is not None and order_max is not None:
        priors['order'] = bilby.prior.Uniform(minimum=order_min, maximum=order_max)

    return priors


class PoissonLikelihood3D(bilby.Likelihood):
    def __init__(self, data, n_disks, disk_model):
        if len(data.shape) != 3:
            raise Exception('data must include energy loss axis, i.e. 3D.')

        self.data = data
        self.n_disks = n_disks
        self.disk_model = disk_model

        parameters = {'offset': None}
        for i in range(n_disks):
            parameters[f'x{i}'] = None
            parameters[f'y{i}'] = None
            parameters[f'delta{i}'] = None
            parameters[f'A{i}'] = None

        super().__init__(parameters=parameters)

    def _unpack_theta(self):
        theta = []
        for i in range(self.n_disks):
            theta.extend([
                self.parameters[f'x{i}'],
                self.parameters[f'y{i}'],
                self.parameters[f'delta{i}'],
                self.parameters[f'A{i}'],
            ])
        return np.array(theta)

    def log_likelihood(self):
        offset = self.parameters['offset']
        order = self.parameters.get('order')
        # if order is not None:
            # self.disk_model.order = order
        theta = self._unpack_theta()

        # if order is None then disk model will fall back on order provided during initialization.
        lam = self.disk_model.generate_cube(theta, order=order, offset=offset) + 1e-10

        if np.any(lam <= 0) or not np.all(np.isfinite(lam)):
            return -np.inf

        return float(np.sum(self.data * np.log(lam) - lam))
