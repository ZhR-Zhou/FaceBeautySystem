# 风景图像虚化
import cv2
import numpy as np

def gaussian_blur(image, kernel_size=21, sigma=0):
    """
    Gaussian filter
    
    Parameters
    ----------
    kernel_size : int kernel size must odd positive number
    """
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be odd positive number")
    if sigma < 0:
        raise ValueError("sigma must be positive")
    
    blurred = cv2.GaussianBlur(image,(kernel_size, kernel_size),sigmaX=sigma)

    return blurred


def bilateral_blur(image, d=9, sigma_color=75,
                   sigma_space=75):
    """
    双边滤波，平滑图像并尽量保留边缘。

    Parameters
    ----------
    d : int 滤波邻域直径。
    sigma_color : float 颜色空间标准差。
    sigma_space : float坐标空间标准差。
    """
    blurred = cv2.bilateralFilter(
        image,
        d=d,
        sigmaColor=sigma_color,
        sigmaSpace=sigma_space)

    return blurred


def blur_background(image, method="gaussian", **kwargs):
    if method == "gaussian":
        return gaussian_blur(image, **kwargs)

    elif method == "bilateral":
        return bilateral_blur(image, **kwargs)

    else:
        raise ValueError(f"we can't provide: {method}")
