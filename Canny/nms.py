import numpy as np

def NMS(theta_quant, magnitude):
    """
    Non-maximum suppression.

    Parameters
    ----------
    theta_quant : np.ndarray
        Quantized gradient directions.
    magnitude : np.ndarray
        Gradient magnitude.

    Returns
    -------
    np.ndarray
        Suppressed magnitude image (edges thinned), dtype=float32.
    """
    Q = theta_quant
    M = magnitude
    res = np.zeros_like(M, dtype=np.float32)

    # angle = 0
    mask = (Q == 0)
    mag = (M > np.roll(M, 1, axis= 1)) & (M > np.roll(M, -1, axis= 1))
    res[mask & mag] = M[mask & mag]

    # angle = 45
    mask = (Q == 45)
    mag = ((M > np.roll(np.roll(M, 1, axis= 1), -1, axis = 0)) &
           (M > np.roll(np.roll(M, -1, axis= 1), 1, axis = 0)))
    res[mask & mag] = M[mask & mag]

    # angle = 90
    mask = (Q == 90)
    mag = (M > np.roll(M, 1, axis= 0)) & (M > np.roll(M, -1, axis= 0))
    res[mask & mag] = M[mask & mag]

    # angle = 135
    mask = (Q == 135)
    mag = ((M > np.roll(np.roll(M, -1, axis= 1), -1, axis = 0)) &
           (M > np.roll(np.roll(M, 1, axis= 1), 1, axis = 0)))
    res[mask & mag] = M[mask & mag]

    # zero out image borders
    res[0,:] = res[:,0] = res[-1,:] = res[:,-1] = 0

    return res


def quantize_theta(theta):
    """
    Quantize gradient directions into 4 main angles for NMS.

    Parameters
    ----------
    theta : np.ndarray
        Gradient directions in radians (-pi ~ pi).

    Returns
    -------
    np.ndarray
        Quantized angles in {0, 45, 90, 135}, dtype=int16.
    """
    theta_deg = np.rad2deg(theta)
    theta_deg = (theta_deg + 180) % 180
    theta_quant = np.zeros_like(theta_deg, dtype= np.int16)
    theta_quant[(theta_deg >= 0) & (theta_deg < 22.5)] = 0 
    theta_quant[(theta_deg >= 157.5) & (theta_deg <= 180)] = 0 
    theta_quant[(theta_deg >= 22.5) & (theta_deg < 67.5)] = 45 
    theta_quant[(theta_deg >= 67.5) & (theta_deg < 112.5)] = 90 
    theta_quant[(theta_deg >= 112.5) & (theta_deg < 157.5)] = 135
    return theta_quant