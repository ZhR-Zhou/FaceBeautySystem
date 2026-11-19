
import cv2
import numpy as np


# ============================================================
# 1. Face Skin Mask
# ============================================================

def get_face_skin_mask(image, person_mask):
    """
    Estimate facial skin regions using YCrCb color and
    a central face-shaped ROI.

    Returns
    -------
    mask : uint8, 255 = candidate facial skin
    """
    h, w = image.shape[:2]

    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)

    # Heuristic skin-color range
    skin = cv2.inRange(
        ycrcb,
        np.array([0, 133, 77], dtype=np.uint8),
        np.array([255, 173, 127], dtype=np.uint8)
    )

    # Close small gaps inside skin regions
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (7, 7)
    )
    skin = cv2.morphologyEx(
        skin, cv2.MORPH_CLOSE, kernel
    )

    # Restrict to segmented person
    skin = cv2.bitwise_and(skin, person_mask)

    # Approximate face ROI relative to person bounding box
    points = cv2.findNonZero(person_mask)

    if points is None:
        return np.zeros((h, w), dtype=np.uint8)

    x, y, bw, bh = cv2.boundingRect(points)

    face_roi = np.zeros((h, w), dtype=np.uint8)

    center = (
        int(x + bw * 0.50),
        int(y + bh * 0.37)
    )
    axes = (
        max(1, int(bw * 0.37)),
        max(1, int(bh * 0.34))
    )

    cv2.ellipse(
        face_roi, center, axes,
        0, 0, 360, 255, -1
    )

    return cv2.bitwise_and(skin, face_roi)


# ============================================================
# 2. Blemish Location Annotation
# ============================================================

def annotate_blemishes(
    image,
    blemish_mask,
    person_mask,
    min_area=40,
    min_fill_ratio=0.30,
    max_aspect_ratio=2.5
):
    result = image.copy()

    # ========================================================
    # 1. Facial Skin Mask
    # ========================================================
    skin_mask = get_face_skin_mask(
        image,
        person_mask
    )

    valid_mask = cv2.bitwise_and(
        blemish_mask,
        skin_mask
    )

    # ========================================================
    # 2. Connected Components
    # ========================================================
    num_labels, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            valid_mask,
            connectivity=8
        )
    )

    # ========================================================
    # 3. Candidate Filtering
    # ========================================================
    for label in range(1, num_labels):

        x = stats[label, cv2.CC_STAT_LEFT]
        y = stats[label, cv2.CC_STAT_TOP]
        w = stats[label, cv2.CC_STAT_WIDTH]
        h = stats[label, cv2.CC_STAT_HEIGHT]
        area = stats[label, cv2.CC_STAT_AREA]

        if area < min_area:
            continue

        aspect_ratio = max(w, h) / max(1, min(w, h))
        if aspect_ratio > max_aspect_ratio:
            continue

        fill_ratio = area / max(1, w * h)
        if fill_ratio < min_fill_ratio:
            continue

        # ====================================================
        # 4. Draw Bounding Box
        # ====================================================
        cv2.rectangle(
            result,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    return result

# ============================================================
# 3. Maximum Change Region
# ============================================================

def annotate_max_change(
    original,
    beautified,
    person_mask,
    final_image,
    blemish_mask=None,
    focus_blemishes=True,
    window_size=65
):
    """
    Locate the region with largest accumulated pixel change.

    Search region:
        face skin ∩ person mask

    If focus_blemishes=True, additionally restrict the
    scored pixels to detected blemish candidates.

    Returns
    -------
    annotated : np.ndarray
        Final image with red bounding box.
    """
    annotated = final_image.copy()

    skin_mask = get_face_skin_mask(
        original, person_mask
    )

    valid_mask = skin_mask.copy()

    if focus_blemishes and blemish_mask is not None:
        focused = cv2.bitwise_and(
            valid_mask, blemish_mask
        )

        if cv2.countNonZero(focused) > 0:
            valid_mask = focused

    if cv2.countNonZero(valid_mask) == 0:
        return annotated

    # Absolute BGR color difference
    difference = np.mean(
        np.abs(
            original.astype(np.float32)
            - beautified.astype(np.float32)
        ),
        axis=2
    )

    valid = (valid_mask > 0).astype(np.float32)

    # Sum change magnitude inside each sliding window
    k = max(3, int(window_size))
    if k % 2 == 0:
        k += 1

    score = cv2.boxFilter(
        difference * valid,
        ddepth=-1,
        ksize=(k, k),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT
    )

    count = cv2.boxFilter(
        valid,
        ddepth=-1,
        ksize=(k, k),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT
    )

    # Avoid choosing windows with very few valid pixels
    score[count < 15] = -1

    if np.max(score) < 0:
        return annotated

    _, _, _, max_loc = cv2.minMaxLoc(score)

    cx, cy = max_loc
    half = k // 2

    x1 = max(0, cx - half)
    y1 = max(0, cy - half)
    x2 = min(original.shape[1] - 1, cx + half)
    y2 = min(original.shape[0] - 1, cy + half)

    cv2.rectangle(
        annotated,
        (x1, y1),
        (x2, y2),
        (0, 0, 255),
        3
    )

    return annotated
