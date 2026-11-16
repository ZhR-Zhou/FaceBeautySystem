
import cv2
from pathlib import Path

from Modules.utils.img_io import *
from Modules.utils.segmentation import (
    segment_person,
    extract_person
)


def test_segmentation():

    # ============================================================
    # 1. Paths
    # ============================================================
    image_path = r"E:\FaceBeautySystem\data\test.png"

    save_dir = Path(r"E:\FaceBeautySystem\res")
    save_dir.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # 2. Read Image
    # ============================================================
    image = read_image(image_path)

    # ============================================================
    # 3. Person Segmentation
    # ============================================================
    mask = segment_person(
        image,
        threshold=25,
        patch_size=20,
        kernel_size=5
    )

    # ============================================================
    # 4. Extract Person
    # ============================================================
    person = extract_person(image, mask)

    # ============================================================
    # 5. Save Results
    # ============================================================
    save_image(
        mask,
        save_dir / "person_mask.png"
    )

    save_image(
        person,
        save_dir / "person_extracted.png"
    )

    # ============================================================
    # 6. Display
    # ============================================================
    cv2.imshow("Original", image)
    cv2.imshow("Binary Mask", mask)
    cv2.imshow("Extracted Person", person)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    test_segmentation()
