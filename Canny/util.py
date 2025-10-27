import numpy as np
import cv2
from pathlib import Path

def load_img(img_path: str, resize: int = 256) -> np.ndarray:
    """
    Load image and convert to grayscale, resize to square.

    Parameters
    ----------
    img_path : str
        Path to image.
    resize : int
        Resize width and height.

    Returns
    -------
    np.ndarray
        Grayscale resized image.
    """
    img_path = Path(img_path.replace("\\", "/"))

    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path}")
    
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (resize, resize), interpolation=cv2.INTER_AREA)
    return gray

def auto_threshold_median_based(nms: np.ndarray, ths: float = 0.33) -> tuple:
    """
    Automatically compute low/high thresholds for hysteresis based on median of non-zero magnitudes.

    Parameters
    ----------
    nms : np.ndarray
        NMS image, dtype=float32.
    ths : float, optional
        Relative threshold factor (default=0.33).

    Returns
    -------
    low, high : int
        Computed low and high thresholds.
    """
    nz = nms[nms > 0]  # ignore zeros
    med = np.median(nz) if nz.size > 0 else np.median(nms)
    low = int(max(0, (1.0 - ths) * med))
    high = int(min(255, (1.0 + ths) * med))
    if low > high:
        low, high = high, low
    return low, high