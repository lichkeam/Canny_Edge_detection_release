import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from .pipeline import processing_pipline
from .hysteresis import hysteresis

def show_fig_with_slider(img, magnitude, hysterisis, hstr_low, hstr_high, sigma_init):
    """
    Display original image, Sobel magnitude, binary Sobel, and Canny edges with interactive sliders
    for Gaussian sigma, hysteresis thresholds, and Sobel binary threshold.

    Parameters
    ----------
    img : np.ndarray
        Original grayscale image.
    magnitude : np.ndarray
        Sobel gradient magnitude (0~255).
    hysterisis : np.ndarray
        Canny edge image after hysteresis (0 or 255).
    hstr_low : int
        Initial low threshold for hysteresis.
    hstr_high : int
        Initial high threshold for hysteresis.
    sigma_init : float
        Initial sigma value for Gaussian blur.
    """
    fig, axes = plt.subplots(1, 4, figsize=(18, 5)) 
    plt.subplots_adjust(left=0.1, bottom=0.32)

    # unpack axes for 4 subplots
    ax0, ax1, ax1b, ax2 = axes

    # Original image
    ax0.imshow(img, cmap='gray')
    ax0.set_title('Original')
    ax0.axis('off')

    # Sobel magnitude
    ax1_im = ax1.imshow(magnitude, cmap='gray', vmin=0, vmax=255)
    ax1.set_title('Sobel Magnitude')
    ax1.axis('off')

    # Binary Sobel (threshold 128 initially)
    binary_sobel = (magnitude > 128).astype(np.uint8) * 255
    ax1b_im = ax1b.imshow(binary_sobel, cmap='gray', vmin=0, vmax=255)
    ax1b.set_title('Binary Sobel (th=128)')
    ax1b.axis('off')

    # Canny edges
    ax2_im = ax2.imshow(hysterisis, cmap='gray', vmin=0, vmax=255)
    ax2.set_title(f'Canny (low={hstr_low}, high={hstr_high})')
    ax2.axis('off')

    # ======= Sliders setup =======
    ax_sigma = plt.axes([0.15, 0.22, 0.7, 0.03])
    slider_sigma = Slider(ax_sigma, 'Sigma', 0.0, 5.0, valinit=sigma_init, valstep=0.1)

    ax_low = plt.axes([0.15, 0.16, 0.7, 0.03])
    slider_low = Slider(ax_low, 'Low', 0, 255, valinit=hstr_low, valstep=1)

    ax_high = plt.axes([0.15, 0.10, 0.7, 0.03])
    slider_high = Slider(ax_high, 'High', 0, 255, valinit=hstr_high, valstep=1)

    ax_thresh = plt.axes([0.15, 0.04, 0.7, 0.03])
    slider_thresh = Slider(ax_thresh, 'Sobel Th', 0, 255, valinit=128, valstep=1)

    # ======= Update function for sliders =======
    def update(_):
        """
        Update images when slider values change.

        Parameters
        ----------
        _ : float
            Slider value (unused directly, required by matplotlib API)
        """
        sigma = slider_sigma.val
        low = slider_low.val
        high = slider_high.val
        sobel_th = slider_thresh.val

        # Recompute edges using current slider values
        _, nms, _, _, magnitude_new = processing_pipline(img, gaussian_blur=True, gaussian_kernelsize=3, sigma=sigma)
        res_new = hysteresis(nms, low=low, high=high)
        binary_new = (magnitude_new > sobel_th).astype(np.uint8) * 255

        # Update images
        ax1_im.set_data(magnitude_new)
        ax1b_im.set_data(binary_new)
        ax1b.set_title(f'Binary Sobel (th={int(sobel_th)})')
        ax2_im.set_data(res_new)
        ax2.set_title(f'Canny (low={int(low)}, high={int(high)})')
        fig.canvas.draw_idle()

    # Connect sliders to update function
    slider_sigma.on_changed(update)
    slider_low.on_changed(update)
    slider_high.on_changed(update)
    slider_thresh.on_changed(update)

    plt.show()