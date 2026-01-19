import numpy as np


def transform_distribution(X_virtual, X_real, num_percentiles=100):
    """
    Transform the distribution of the virtual data to match the distribution of the real data.
    
    Parameters
    ----------
    X_virtual : np.ndarray
        The virtual data.
    X_real : np.ndarray
        The real data.
    num_percentiles : int, optional
        The number of percentiles to use for the transformation. The default is 100.

    Returns
    -------
    X_virtual_transformed : np.ndarray
        The transformed virtual data.

    """
    percentiles = np.linspace(0, 100, num_percentiles, endpoint=True)
    
    real_percentiles = np.percentile(X_real, percentiles) 
    virtual_percentiles = np.percentile(X_virtual, percentiles)
    
    X_virtual_transformed = np.interp(X_virtual, virtual_percentiles, real_percentiles)
    
    return X_virtual_transformed


def get_transform_distribution_params(X_real, num_percentiles=100) -> np.ndarray:
    """
    Get the parameters for transforming the distribution of the virtual data to match the distribution of the real data.
        
    Parameters
    ----------
    X_real : np.ndarray
        The real data.
    num_percentiles : int, optional
        The number of percentiles to use for the transformation. The default is 100.

    Returns
    -------
    real_percentiles : np.ndarray
        The percentiles of the real data.
    """

    percentiles = np.linspace(0, 100, num_percentiles, endpoint=True)
    real_percentiles = np.percentile(X_real, percentiles) 
    
    return real_percentiles # (num_percentiles, )


def apply_transform_distribution(X_virtual, real_percentiles) -> np.ndarray:
    """
    Apply the transformation to the virtual data.
    
    Parameters
    ----------
    X_virtual : np.ndarray (n_samples, )
        The virtual data.
    real_percentiles : np.ndarray (num_percentiles, )
        The percentiles of the real data.

    Returns
    -------
    X_virtual_transformed : np.ndarray
        The transformed virtual data.
    """
    
    num_percentiles = real_percentiles.shape[0]
    percentiles = np.linspace(0, 100, num_percentiles, endpoint=True)
    
    virtual_percentiles = np.percentile(X_virtual, percentiles)
    
    X_virtual_transformed = np.interp(X_virtual, virtual_percentiles, real_percentiles)
    
    return X_virtual_transformed


def apply_transform_distribution_xyz(X_virtual, real_percentiles) -> np.ndarray:
    """
    Apply the transformation to the virtual data.
    
    Parameters
    ----------
    X_virtual : np.ndarray (n_samples, 3)
        The virtual data.
    real_percentiles : np.ndarray (3, num_percentiles)
        The percentiles of the real data.

    Returns
    -------
    X_virtual_transformed : np.ndarray
        The transformed virtual data.
    """
    
    for i in range(3):
        X_virtual[:, i] = apply_transform_distribution(X_virtual[:, i], real_percentiles[i])

    return X_virtual