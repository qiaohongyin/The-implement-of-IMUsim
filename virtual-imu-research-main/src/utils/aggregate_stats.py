import numpy as np


def aggregate_means(means: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """ Aggregate means by weighted average
    Args:
        means: np.ndarray, shape (n, m), where n is the number of samples and m is the number of features
        lengths: np.ndarray, shape (n,), where n is the number of samples
    Returns:
        aggregated_means: np.ndarray, shape (m,), where m is the number of features
    """

    aggregated_means = np.average(means, axis=0, weights=lengths) # (m,)
    return aggregated_means


def aggregate_stds(stds: np.ndarray, means: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """ Aggregate standard deviations
    Args:
        stds: np.ndarray, shape (n, m), where n is the number of samples and m is the number of features
        means: np.ndarray, shape (n, m), where n is the number of samples and m is the number of features
        lengths: np.ndarray, shape (n,), where n is the number of samples
    Returns:
        aggregated_stds: np.ndarray, shape (m,), where m is the number of features
    """
    mean_squared_sum = np.average((stds ** 2 + means ** 2), axis=0, weights=lengths) # (m,)
    mean_sum_squared = np.average(means, axis=0, weights=lengths) ** 2 # (m,)

    aggregated_stds = np.sqrt(mean_squared_sum - mean_sum_squared) # (m,)
    return aggregated_stds