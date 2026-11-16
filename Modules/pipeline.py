
import cv2
from pathlib import Path

from Modules.utils.img_io import *
from Modules.utils.background import blur_background


def test_pipeline():

    # ============================================================
    # 1. Paths
    # ============================================================
    portrait_path = r"E:\FaceBeautySystem\data\test.png"
    background_path = r"E:\FaceBeautySystem\data\background.png"

    save_dir = Path(r"E:\FaceBeautySystem\res")
    save_dir.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # 2. Read Images
    # ============================================================
    portrait = read_image(portrait_path)
    background = read_image(background_path)

    h, w = portrait.shape[:2]

    # ============================================================
    # 3. Resize Background
    # ============================================================
    background = resize_image(
        background,
        width=w,
        height=h
    )

    # ============================================================
    # 4. Gaussian Blur
    # ============================================================
    background_blurred = blur_background(
        background,
        method="gaussian",
        kernel_size=31,
        sigma=10
    )

    # ============================================================
    # 5. Image Addition
    # ============================================================
    result = cv2.add(
        portrait,
        background_blurred
    )

    # ============================================================
    # 6. Save Results
    # ============================================================
    save_image(
        background,
        save_dir / "background_resized.png"
    )

    save_image(
        background_blurred,
        save_dir / "background_blurred.png"
    )

    save_image(
        result,
        save_dir / "addition_result.png"
    )

    # ============================================================
    # 7. Display
    # ============================================================
    cv2.imshow("Portrait", portrait)
    cv2.imshow("Background Blurred", background_blurred)
    cv2.imshow("Image Addition", result)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    test_pipeline()
