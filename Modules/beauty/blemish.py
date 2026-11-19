# 色斑处理与算法对比


# Blemish Removal: Baseline + Advanced

import cv2
import numpy as np


def blemish_median(
    image,
    kernel_size=5,
    strength=0.7,
    skin_mask=None
):
    """
    Baseline: Median Filtering.

    Returns
    -------
    result : np.ndarray
        Processed BGR image.
    """
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be odd and >= 3")

    if not 0 <= strength <= 1:
        raise ValueError("strength must be in [0, 1]")

    filtered = cv2.medianBlur(image, kernel_size)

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
        image.astype(np.float32) * (1.0 - alpha[:, :, None])
        + filtered.astype(np.float32) * alpha[:, :, None]
    )

    return np.clip(result, 0, 255).astype(np.uint8)


def blemish_inpainting(
    image,
    blackhat_size=17,
    threshold=12,
    min_area=8,
    max_area=220,
    inpaint_radius=3,
    skin_mask=None
):
    """
    Advanced: Black-hat Detection + Inpainting.

    Parameters
    ----------
    image : np.ndarray
        Input BGR image.
    blackhat_size : int
        Morphological kernel size.
    threshold : int
        Dark spot response threshold.
    min_area, max_area : int
        Candidate component area limits.
    inpaint_radius : float
        Inpainting neighborhood radius.
    skin_mask : np.ndarray, optional
        Mask restricting detection to skin regions.

    Returns
    -------
    result : np.ndarray
        Blemish repaired image.
    blemish_mask : np.ndarray
        uint8 mask of detected candidate spots.
    """
    if blackhat_size < 3 or blackhat_size % 2 == 0:
        raise ValueError("blackhat_size must be odd and >= 3")

    if not 0 <= threshold <= 255:
        raise ValueError("threshold must be in [0, 255]")

    if not (0 < min_area <= max_area):
        raise ValueError("Invalid area range")

    if inpaint_radius <= 0:
        raise ValueError("inpaint_radius must be positive")

    # 1. Extract luminance
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    luminance = lab[:, :, 0]

    # 2. Black-hat morphological detection
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (blackhat_size, blackhat_size)
    )

    response = cv2.morphologyEx(
        luminance,
        cv2.MORPH_BLACKHAT,
        kernel
    )

    # 3. Binary candidate mask
    _, binary = cv2.threshold(
        response,
        threshold,
        255,
        cv2.THRESH_BINARY
    )

    if skin_mask is not None:
        if skin_mask.shape != image.shape[:2]:
            raise ValueError("skin_mask size mismatch")

        binary = cv2.bitwise_and(
            binary, skin_mask
        )

    # 4. Connected component screening
    n_labels, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
    )

    blemish_mask = np.zeros(
        image.shape[:2], dtype=np.uint8
    )

    for label in range(1, n_labels):

        x = stats[label, cv2.CC_STAT_LEFT]
        y = stats[label, cv2.CC_STAT_TOP]
        w = stats[label, cv2.CC_STAT_WIDTH]
        h = stats[label, cv2.CC_STAT_HEIGHT]
        area = stats[label, cv2.CC_STAT_AREA]

        # Area screening
        if not (min_area <= area <= max_area):
            continue

        # Eliminate highly elongated regions
        aspect_ratio = max(w, h) / max(1, min(w, h))

        if aspect_ratio > 2.5:
            continue

        blemish_mask[labels == label] = 255

    # 5. Slight dilation for complete repair
    dilate_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (3, 3)
    )

    repair_mask = cv2.dilate(
        blemish_mask,
        dilate_kernel,
        iterations=1
    )

    # 6. Inpainting
    result = cv2.inpaint(
        image,
        repair_mask,
        inpaint_radius,
        cv2.INPAINT_TELEA
    )

    return result, blemish_mask
