# 人像与背景合成


import cv2
import numpy as np


def refine_mask(mask, erode_size=3, feather_size=5):
    """
    优化人物 Mask：
    1. 轻微腐蚀，减少边缘残留
    2. 高斯羽化，平滑人物与背景的过渡

    Returns
    -------
    alpha : np.ndarray
        [0, 1] 范围的浮点 Alpha Mask
    """
    if erode_size > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (erode_size, erode_size)
        )
        mask = cv2.erode(mask, kernel, iterations=1)

    if feather_size > 1:
        mask = cv2.GaussianBlur(
            mask,
            (feather_size, feather_size),
            0
        )

    return mask.astype(np.float32) / 255.0


def compose_images(
    person,
    background,
    mask,
    erode_size=3,
    feather_size=5
):
    """
    使用优化后的 Alpha Mask 合成人物与背景。
    """
    if person.shape != background.shape:
        raise ValueError("人像与背景图像尺寸不一致")

    if mask.shape != person.shape[:2]:
        raise ValueError("Mask 尺寸与图像不一致")

    alpha = refine_mask(
        mask,
        erode_size=erode_size,
        feather_size=feather_size
    )

    alpha = alpha[:, :, None]

    result = (
        person.astype(np.float32) * alpha
        + background.astype(np.float32) * (1.0 - alpha)
    )

    return np.clip(result, 0, 255).astype(np.uint8)
