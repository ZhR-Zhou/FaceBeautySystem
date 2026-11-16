# 人像二值化、掩膜优化


import cv2
import numpy as np


def estimate_background_color(image, patch_size=20):
    """
    根据图像四角区域估计背景颜色。

    Parameters
    ----------
    image : np.ndarray
        输入 BGR 图像。
    patch_size : int
        四角采样区域大小。

    Returns
    -------
    bg_color : np.ndarray
        Lab 空间的背景颜色估计值。
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    h, w = lab.shape[:2]

    p = min(patch_size, h, w)

    corners = [
        lab[:p, :p],
        lab[:p, w-p:],
        lab[h-p:, :p],
        lab[h-p:, w-p:]
    ]

    pixels = np.concatenate(
        [corner.reshape(-1, 3) for corner in corners],
        axis=0
    )

    return np.median(pixels, axis=0).astype(np.float32)


def segment_person(image, threshold=25, patch_size=20,
                   kernel_size=5):
    """
    基于纯色背景的人物二值分割。

    Returns
    -------
    mask : np.ndarray
        uint8 二值掩膜，人物=255，背景=0。
    """
    # 1. 转换 Lab 颜色空间
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab = lab.astype(np.float32)

    # 2. 估计背景颜色
    bg_color = estimate_background_color(
        image, patch_size=patch_size
    )

    # 3. 计算与背景颜色的距离
    distance = np.linalg.norm(
        lab - bg_color,
        axis=2
    )

    # 4. 二值化
    mask = np.where(
        distance > threshold, 255, 0
    ).astype(np.uint8)

    # 5. 形态学处理
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )

    # 6. 保留最大的前景连通域
    num_labels, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
    )

    if num_labels > 1:
        largest_label = 1 + np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        )

        mask = np.where(
            labels == largest_label, 255, 0
        ).astype(np.uint8)

    # 7. 填充人物内部孔洞
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if contours:
        filled = np.zeros_like(mask)
        cv2.drawContours(
            filled, contours, -1, 255,
            thickness=cv2.FILLED
        )
        mask = filled

    return mask


def extract_person(image, mask):
    """
    利用二值 Mask 提取人物。

    背景像素置为黑色。
    """
    return cv2.bitwise_and(
        image, image, mask=mask
    )
