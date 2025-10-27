import numpy as np

# === Sobel kernels ===
def sobel_kernels():
    Kx = np.array([[-1, 0, 1],
                [-2, 0, 2],
                [-1, 0, 1]], dtype=np.float32)

    Ky = np.array([[-1, -2, -1],
                [ 0,  0,  0],
                [ 1,  2,  1]], dtype=np.float32)
    
    return Kx, Ky