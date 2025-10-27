import numpy as np

def hysteresis(nms: np.ndarray, low: int = 0, high: int = 100) -> np.ndarray:
    """
    Hysteresis thresholding.

    Parameters
    ----------
    nms : np.ndarray
        Non-maximum suppressed magnitude.
    low : int
        Low threshold.
    high : int
        High threshold.

    Returns
    -------
    np.ndarray
        Edge image after hysteresis, dtype=uint8 (0 or 255).
    """
    h, w = nms.shape
    highedge = nms > high
    midedge = ((nms > low) & (nms <= high))
    
    x, y = np.nonzero(highedge) 
    stack = list(zip(x,y))

    # create strong edge coordinate map
    strong_coord = np.zeros_like(nms, dtype = bool)
    strong_coord[x, y] = True
    
    neighbor = [(-1,1),(-1,0),(-1,-1),(0,1),(0,-1),(1,1),(1,0),(1,-1)]

    res = np.zeros_like(nms, dtype=np.uint8)
    res[highedge] = 255

    # propagate edges from strong edges
    while stack:
        target = stack.pop()
        for r, c in neighbor:
            x_idx = target[0]+r
            y_idx = target[1]+c
            if (0 <= x_idx < h and 0 <= y_idx < w) and (strong_coord[x_idx, y_idx] == False):
                if midedge[x_idx, y_idx]:
                    res[x_idx, y_idx] = 255
                    stack.append((x_idx, y_idx))
                    strong_coord[x_idx, y_idx] = True
    return res

