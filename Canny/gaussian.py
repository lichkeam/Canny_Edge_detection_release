import numpy as np

def gaussian_kernel(size: int, sigma: float = 1.0) -> np.ndarray:
    """
    Generate a 2D Gaussian kernel.

    Parameters
    ----------
    size : int
        Kernel size (must be odd and positive).
    sigma : float, optional
        Standard deviation of Gaussian.

    Returns
    -------
    np.ndarray
        2D Gaussian kernel of shape (size, size), dtype=float32, normalized sum=1.
    """
    if not isinstance(size, int):
        raise TypeError("Kernel size must be an integer.")
    if size <= 0:
        raise ValueError("Kernel size must be larger than 0.")
    if size % 2 == 0:
        raise ValueError("Kernel size must be odd.")
    if sigma <= 0:
        raise ValueError("Sigma must be positive.")

    seq = np.arange(-(size // 2), size // 2 + 1, dtype=np.float32)
    x, y = np.meshgrid(seq, seq)
    res = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    res /= np.sum(res)  # normalize sum to 1
    return res.astype(np.float32)


