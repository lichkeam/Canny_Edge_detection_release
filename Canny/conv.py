import numpy as np

def conv2d_def(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    2D convolution of image with kernel using 'reflect' padding.

    Parameters
    ----------
    img : np.ndarray
        Input grayscale image of shape (H, W).
    kernel : np.ndarray
        Convolution kernel of shape (kx, ky).

    Returns
    -------
    np.ndarray
        Convolved image of shape (H, W), dtype=float32.
    """
    h, w = img.shape
    kx, ky = kernel.shape
    pad_h, pad_w = kx//2, ky//2
    padding = np.pad(img, ((pad_h, pad_h),(pad_w, pad_w)), mode = 'reflect')
    res = np.zeros((h, w), dtype = np.float32)
    for i in range(h):
        for j in range(w):
            res[i][j] = np.sum(padding[i:i+kx,j:j+ky] * kernel)
    return res

def conv2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Vectorized implementation + Sliding window. 2D convolution of image with kernel using 'reflect' padding.

    Parameters
    ----------
    img : np.ndarray
        Input grayscale image of shape (H, W).
    kernel : np.ndarray
        Convolution kernel of shape (kx, ky).

    Returns
    -------
    np.ndarray
        Convolved image of shape (H, W), dtype=float32.
    """
    h, w = img.shape
    kx, ky = kernel.shape
    pad_h, pad_w = kx//2, ky//2
    padding = np.pad(img, ((pad_h, pad_h),(pad_w, pad_w)), mode = 'reflect')
    res = np.zeros((h, w), dtype = np.float32)
    for i in range(kx):
        for j in range(ky):
            res += padding[i:i+h, j:j+w] * kernel[i, j]
    return res
