
import numpy as np
from scipy.stats import poisson
from scipy.special import gammaln

def log_likelihood_template(data, rsize, model_func):
    """
    Compute the Poisson log-likelihood between observed data and a model.

    Parameters
    ----------
    data : np.ndarray
        Observed image data.
    rsize : tuple of float
        Physical extent of the grid (xmax, ymax).
    model_func : callable
        Function that returns a model image given (gridshape, rsize, theta).


    """
    def log_likelihood(theta):
        """
        Compute the Poisson log-likelihood between observed data and a model.

        Parameters
        ----------
        theta : array-like of float
            Model parameters (e.g., flattened [x0, y0, r, A, sigma] * N).
    
        Returns
        -------
        logL : float
            The Poisson log-likelihood: sum(data * log(model) - model).
        """
        model = model_func(data.shape, rsize, theta) + 1e-10
        return np.sum(poisson.logpmf(data, model))

    return log_likelihood




def log_likelihood_marginalized_A_template(data, rsize, model_func, alpha=1, beta=1e-2):
    """
    Compute the Poisson log-likelihood between observed data and a model.
    Amplitude is marginalized out assuming gamma prior. Beta is rate (inverse of scale).

    Parameters
    ----------
    data : np.ndarray
        Observed image data.
    rsize : tuple of float
        Physical extent of the grid (xmax, ymax).
    model_func : callable
        Function that returns a model image given (gridshape, rsize, theta).


    """

    K = np.sum(data)
    
    def log_likelihood(theta):
        """
        Compute the Poisson log-likelihood between observed data and a model.

        Parameters
        ----------
        theta : array-like of float
            Model parameters (e.g., flattened [x0, y0, r, sigma] * N).
    
        Returns
        -------
        logL : float
            The Poisson log-likelihood: sum(data * log(model) - model).
        """
        # Inject A back in as unity
        theta_prime = np.insert(theta, len(theta)-1, 1)

        model = model_func(data.shape, rsize, theta_prime)
        unit_disk_log_likelihood = np.sum(poisson.logpmf(data, model) + model)
        # unit_disk_log_likelihood = np.sum(data * np.log(model))

        # normalization
        S = np.sum(model)
        amplitude_normalization = gammaln(K+alpha) - (K+alpha)*np.log(S+beta)
        

        return (
            unit_disk_log_likelihood
            + amplitude_normalization
        )

    return log_likelihood




def log_likelihood_marginalized_A_sigma_template(data, rsize, model_func, alpha=1, beta=1e-2):
    """
    Compute the Poisson log-likelihood between observed data and a model.
    Amplitude is marginalized out assuming gamma prior. Beta is rate (inverse of scale).

    Parameters
    ----------
    data : np.ndarray
        Observed image data.
    rsize : tuple of float
        Physical extent of the grid (xmax, ymax).
    model_func : callable
        Function that returns a model image given (gridshape, rsize, theta).


    """

    K = np.sum(data)
    
    def log_likelihood(theta):
        """
        Compute the Poisson log-likelihood between observed data and a model.

        Parameters
        ----------
        theta : array-like of float
            Model parameters (e.g., flattened [x0, y0, r, sigma] * N).
    
        Returns
        -------
        logL : float
            The Poisson log-likelihood: sum(data * log(model) - model).
        """
        # Inject A back in as unity
        theta_prime = np.insert(theta, len(theta)-1, 1)

        model = model_func(data.shape, rsize, theta_prime)
        # unit_disk_log_likelihood = np.sum(poisson.logpmf(data, model))
        unit_disk_log_likelihood = np.sum(data * np.log(model))

        # normalization
        S = np.sum(model)
        amplitude_normalization = gammaln(K+alpha) - (K+alpha)*np.log(S+beta)
        

        return (
            unit_disk_log_likelihood
            + amplitude_normalization
        )

    return log_likelihood

