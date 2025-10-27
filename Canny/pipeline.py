import numpy as np
from .conv import conv2d
from .gaussian import gaussian_kernel
from .nms import quantize_theta, NMS
from .util import auto_threshold_median_based
from .hysteresis import hysteresis
from .sobel import sobel_kernels

def processing_pipline(img, Sobelkernel = None, gaussian_blur = True, gaussian_kernelsize = 3, sigma = 1):
    """
    Full edge detection pipeline: optional Gaussian blur -> Sobel gradient -> magnitude & direction -> NMS -> hysteresis.

    Parameters
    ----------
    img : np.ndarray
        Grayscale input image.
    Sobelkernel : dict, optional
        Dictionary with 'Kx' and 'Ky' Sobel kernels (default=predefined Kx, Ky).
    gaussian_blur : bool, optional
        Whether to apply Gaussian blur (default=True).
    gaussian_kernelsize : int, optional
        Kernel size for Gaussian blur (default=3).
    sigma : float, optional
        Standard deviation for Gaussian blur (default=1).

    Returns
    -------
    res : np.ndarray
        Final edge image after hysteresis (0 or 255).
    nms : np.ndarray
        Non-maximum suppressed magnitude.
    hstr_low : int
        Low threshold used in hysteresis.
    hstr_high : int
        High threshold used in hysteresis.
    magnitude : np.ndarray
        Gradient magnitude (0~255).
    """
    if gaussian_blur:
        img = conv2d(img, gaussian_kernel(size = gaussian_kernelsize,sigma = sigma))

    if Sobelkernel is None:
        Kx, Ky = sobel_kernels()
        Sobelkernel = {'Kx': Kx, 'Ky': Ky}
    
    # Compute gradient magnitude and direction
    Gx = conv2d(img, Sobelkernel['Kx'])
    Gy = conv2d(img, Sobelkernel['Ky'])
    magnitude = np.sqrt(Gx**2 + Gy**2)

    # normalize magnitude to 0~255
    mag_min, mag_max = magnitude.min(), magnitude.max()
    if mag_max > mag_min:
        magnitude = (magnitude - mag_min) / (mag_max - mag_min) * 255.0
    else:
        magnitude = np.zeros_like(magnitude)

    direction_arc = np.arctan2(Gy, Gx)
    direction = quantize_theta(direction_arc)

    # Non-maximum suppression
    nms = NMS(direction, magnitude)
    hstr_low, hstr_high = auto_threshold_median_based(nms, ths = 0.33)

    # Hysteresis thresholding
    res = hysteresis(nms, low = hstr_low, high = hstr_high)

    return res, nms, hstr_low, hstr_high, magnitude