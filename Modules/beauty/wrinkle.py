# 皱纹处理与算法对比


# Wrinkle Removal: Baseline + Advanced

import cv2
import numpy as np


def wrinkle_bilateral(
    image,
    d=9,
    sigma_color=75,
    sigma_space=75,
    strength=0.7,
    skin_mask=None
):
    """
    Baseline: Bilateral Filtering.

    Parameters
    ----------
    image : np.ndarray
        BGR image.
    strength : float
        Smoothing strength in [0, 1].
    skin_mask : np.ndarray, optional
        uint8 mask, 255 for skin regions.

    Returns
    -------
    result : np.ndarray
        Processed image.
    """
    if not 0 <= strength <= 1:
        raise ValueError("strength must be in [0, 1]")

    filtered = cv2.bilateralFilter(
        image,
        d=d,
        sigmaColor=sigma_color,
        sigmaSpace=sigma_space
    )

    alpha = np.full(
        image.shape[:2],
        strength,
        dtype=np.float32
    )

    if skin_mask is not None:
        if skin_mask.shape != image.shape[:2]:
            raise ValueError("skin_mask size mismatch")

        alpha *= skin_mask.astype(np.float32) / 255.0

    alpha = alpha[:, :, None]

    result = (
        image.astype(np.float32) * (1.0 - alpha)
        + filtered.astype(np.float32) * alpha
    )

    return np.clip(result, 0, 255).astype(np.uint8)


def wrinkle_multiscale(
    image,
    sigma_fine=1.5,
    sigma_coarse=4.0,
    fine_suppression=0.6,
    medium_suppression=0.8,
    strength=0.8,
    skin_mask=None
):
    """
    Advanced: Multi-scale selective texture suppression.

    Uses Gaussian frequency decomposition and local
    dark-line response to adapt smoothing strength.

    Returns
    -------
    result : np.ndarray
        Processed BGR image.
    """
    if not (0 <= strength <= 1):
        raise ValueError("strength must be in [0, 1]")

    if not (0 <= fine_suppression <= 1 and
            0 <= medium_suppression <= 1):
        raise ValueError("Suppression values must be in [0, 1]")

    if not (0 < sigma_fine < sigma_coarse):
        raise ValueError("Require 0 < sigma_fine < sigma_coarse")

    img = image.astype(np.float32)

    # 1. Multi-scale Gaussian decomposition
    g_fine = cv2.GaussianBlur(
        img, (0, 0), sigmaX=sigma_fine
    )

    g_coarse = cv2.GaussianBlur(
        img, (0, 0), sigmaX=sigma_coarse
    )

    high_freq = img - g_fine
    mid_freq = g_fine - g_coarse
    low_freq = g_coarse

    # 2. Detect local dark texture response
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (13, 13)
    )

    dark_response = cv2.morphologyEx(
        gray, cv2.MORPH_BLACKHAT, kernel
    ).astype(np.float32)

    # Soft weighting for dark texture
    response_weight = np.clip(
        (dark_response - 5.0) / 25.0,
        0.0, 1.0
    )

    # 3. Spatially adaptive suppression
    fine_weight = fine_suppression * (
        0.3 + 0.7 * response_weight
    )

    medium_weight = medium_suppression * (
        0.2 + 0.8 * response_weight
    )

    reconstructed = (
        low_freq
        + mid_freq * (1.0 - medium_weight[:, :, None])
        + high_freq * (1.0 - fine_weight[:, :, None])
    )

    # 4. Blend with original image
    alpha = np.full(
        image.shape[:2],
        strength,
        dtype=np.float32
    )

    if skin_mask is not None:
        if skin_mask.shape != image.shape[:2]:
            raise ValueError("skin_mask size mismatch")

        alpha *= skin_mask.astype(np.float32) / 255.0

    result = (
        img * (1.0 - alpha[:, :, None])
        + reconstructed * alpha[:, :, None]
    )

    return np.clip(result, 0, 255).astype(np.uint8)
