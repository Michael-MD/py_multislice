import numpy as np

def add_shot_noise(im, Ne, activate=True):
    if activate:
        return np.random.poisson(Ne*im)
    return im

def poisson_log_likelihood(noisy_img, ref_img):
    """
    Compute Poisson log-likelihood between two images.
    
    Args:
        noisy_img (np.ndarray): Noisy observed image (must be non-negative).
        ref_img (np.ndarray): Reference image (must be non-negative).
    
    Returns:
        float: Log-likelihood (higher is better).
    """
    # Avoid log(0) by adding a small epsilon
    eps = 1e-10
    ref_img = ref_img.astype(float) + eps
    
    # Compute log-likelihood (ignoring constant terms)
    log_likelihood = np.sum(noisy_img * np.log(ref_img) - ref_img)
    
    return log_likelihood

def find_closest_reference_using_poisson_log_likelihood(noisy_img, reference_images):
    """
    Find the reference image with the highest Poisson log-likelihood.
    
    Args:
        noisy_img (np.ndarray): Noisy input image.
        reference_images (list of np.ndarray): List of reference images.
    
    Returns:
        int: Index of the best-matching reference image.
    """
    best_idx = -1
    best_log_likelihood = -np.inf  # Initialize to negative infinity
    
    for idx, ref_img in enumerate(reference_images):
        if noisy_img.shape != ref_img.shape:
            raise ValueError("Image shapes must match.")
        
        # Compute log-likelihood
        log_likelihood = poisson_log_likelihood(noisy_img, ref_img)
        
        # Update best match
        if log_likelihood > best_log_likelihood:
            best_log_likelihood = log_likelihood
            best_idx = idx

    if best_idx < 0:
        raise Exception('best_idx should be non-negative.')
    
    return best_idx