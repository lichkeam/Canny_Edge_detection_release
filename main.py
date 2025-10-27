import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from Canny import load_img, processing_pipline, show_fig_with_slider

def main():
    """
    Main function to load image, process edges, and display interactive slider interface.
    """
    img = load_img("./253036.jpg")
    res, _, hstr_low, hstr_high, magnitude = processing_pipline(img)
    show_fig_with_slider(img, magnitude = magnitude, hysterisis = res,
                         hstr_low = hstr_low, hstr_high = hstr_high, sigma_init = 1)


if __name__ == "__main__":
    main()
