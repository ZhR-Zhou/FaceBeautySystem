import cv2
import numpy as np
from pathlib import Path

from Modules.utils.img_io import *
from Modules.utils.background import blur_background
from Modules.utils.segmentation import segment_person
from Modules.utils.composition import compose_images

from Modules.beauty.wrinkle import wrinkle_multiscale
from Modules.beauty.blemish import blemish_inpainting


# ============================================================
# 1. Configuration
# ============================================================

portrait_path = r"E:\FaceBeautySystem\data\test.png"
background_path = r"E:\FaceBeautySystem\data\background.png"

save_dir = Path(r"E:\FaceBeautySystem\res")
save_dir.mkdir(parents=True, exist_ok=True)

WINDOW_CONTROL = "Beauty Controls"
WINDOW_RESULT = "Beauty Preview"
WINDOW_MASK = "Blemish Mask"

PREVIEW_WIDTH = 1200


# ============================================================
# 2. Trackbar Utilities
# ============================================================

def nothing(value):
    pass


def create_trackbars():

    cv2.namedWindow(
        WINDOW_CONTROL,
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(WINDOW_CONTROL, 550, 700)

    # --------------------------------------------------------
    # Wrinkle Advanced
    # --------------------------------------------------------

    cv2.createTrackbar(
        "W Sigma Fine x10",
        WINDOW_CONTROL, 25, 100, nothing
    )

    cv2.createTrackbar(
        "W Sigma Coarse x10",
        WINDOW_CONTROL, 80, 200, nothing
    )

    cv2.createTrackbar(
        "W Fine Suppression %",
        WINDOW_CONTROL, 90, 100, nothing
    )

    cv2.createTrackbar(
        "W Medium Suppression %",
        WINDOW_CONTROL, 95, 100, nothing
    )

    cv2.createTrackbar(
        "W Strength %",
        WINDOW_CONTROL, 100, 100, nothing
    )

    # --------------------------------------------------------
    # Blemish Advanced
    # --------------------------------------------------------

    cv2.createTrackbar(
        "B Blackhat Size",
        WINDOW_CONTROL, 51, 101, nothing
    )

    cv2.createTrackbar(
        "B Threshold",
        WINDOW_CONTROL, 5, 100, nothing
    )

    cv2.createTrackbar(
        "B Min Area",
        WINDOW_CONTROL, 10, 500, nothing
    )

    cv2.createTrackbar(
        "B Max Area x10",
        WINDOW_CONTROL, 300, 1000, nothing
    )

    cv2.createTrackbar(
        "B Inpaint Radius",
        WINDOW_CONTROL, 5, 20, nothing
    )


def get_parameters():

    # --------------------------------------------------------
    # Wrinkle parameters
    # --------------------------------------------------------

    sigma_fine = max(
        0.1,
        cv2.getTrackbarPos(
            "W Sigma Fine x10", WINDOW_CONTROL
        ) / 10.0
    )

    sigma_coarse = max(
        sigma_fine + 0.1,
        cv2.getTrackbarPos(
            "W Sigma Coarse x10", WINDOW_CONTROL
        ) / 10.0
    )

    wrinkle_params = dict(
        sigma_fine=sigma_fine,
        sigma_coarse=sigma_coarse,

        fine_suppression=cv2.getTrackbarPos(
            "W Fine Suppression %",
            WINDOW_CONTROL
        ) / 100.0,

        medium_suppression=cv2.getTrackbarPos(
            "W Medium Suppression %",
            WINDOW_CONTROL
        ) / 100.0,

        strength=cv2.getTrackbarPos(
            "W Strength %",
            WINDOW_CONTROL
        ) / 100.0
    )

    # --------------------------------------------------------
    # Blemish parameters
    # --------------------------------------------------------

    blackhat_size = cv2.getTrackbarPos(
        "B Blackhat Size",
        WINDOW_CONTROL
    )

    blackhat_size = max(3, blackhat_size)

    if blackhat_size % 2 == 0:
        blackhat_size += 1

    min_area = max(
        1,
        cv2.getTrackbarPos(
            "B Min Area",
            WINDOW_CONTROL
        )
    )

    max_area = max(
        min_area,
        cv2.getTrackbarPos(
            "B Max Area x10",
            WINDOW_CONTROL
        ) * 10
    )

    blemish_params = dict(
        blackhat_size=blackhat_size,

        threshold=cv2.getTrackbarPos(
            "B Threshold",
            WINDOW_CONTROL
        ),

        min_area=min_area,
        max_area=max_area,

        inpaint_radius=max(
            1,
            cv2.getTrackbarPos(
                "B Inpaint Radius",
                WINDOW_CONTROL
            )
        )
    )

    return wrinkle_params, blemish_params


# ============================================================
# 3. Preview Utilities
# ============================================================

def resize_preview(image, width=1200):

    h, w = image.shape[:2]

    if w <= width:
        return image

    scale = width / w

    return cv2.resize(
        image,
        (
            width,
            int(h * scale)
        ),
        interpolation=cv2.INTER_AREA
    )


def create_preview(original, beautified, result):

    h, w = original.shape[:2]

    images = [
        original,
        beautified,
        result
    ]

    titles = [
        "Original",
        "Beautified",
        "Final Composition"
    ]

    panels = []

    for img, title in zip(images, titles):

        panel = img.copy()

        cv2.rectangle(
            panel,
            (0, 0),
            (w, 55),
            (25, 25, 25),
            -1
        )

        cv2.putText(
            panel,
            title,
            (15, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2
        )

        panels.append(panel)

    preview = np.hstack(panels)

    return resize_preview(
        preview,
        width=PREVIEW_WIDTH
    )


# ============================================================
# 4. Beauty Processing
# ============================================================

def process_beauty(
    portrait,
    background_blurred,
    person_mask,
    wrinkle_params,
    blemish_params
):

    # 1. Blemish Advanced
    blemish_result, blemish_mask = blemish_inpainting(
        portrait,
        **blemish_params
    )

    # 2. Wrinkle Advanced
    beautified = wrinkle_multiscale(
        blemish_result,
        **wrinkle_params
    )

    # 3. Image Composition
    result = compose_images(
        beautified,
        background_blurred,
        person_mask,
        erode_size=3,
        feather_size=5
    )

    return beautified, blemish_mask, result


# ============================================================
# 5. Interactive Pipeline
# ============================================================

def test_pipeline():

    # --------------------------------------------------------
    # Read images
    # --------------------------------------------------------

    portrait = read_image(portrait_path)
    background = read_image(background_path)

    h, w = portrait.shape[:2]

    # --------------------------------------------------------
    # Resize background
    # --------------------------------------------------------

    background = resize_image(
        background,
        width=w,
        height=h
    )

    # --------------------------------------------------------
    # Background Gaussian Blur
    # --------------------------------------------------------

    background_blurred = blur_background(
        background,
        method="gaussian",
        kernel_size=31,
        sigma=10
    )

    # --------------------------------------------------------
    # Person Segmentation (unchanged)
    # --------------------------------------------------------

    person_mask = segment_person(
        portrait,
        threshold=25,
        patch_size=20,
        kernel_size=5
    )

    # --------------------------------------------------------
    # Initialize OpenCV Windows
    # --------------------------------------------------------

    create_trackbars()

    cv2.namedWindow(
        WINDOW_RESULT,
        cv2.WINDOW_NORMAL
    )

    cv2.namedWindow(
        WINDOW_MASK,
        cv2.WINDOW_NORMAL
    )

    previous_params = None

    beautified = None
    blemish_mask = None
    result = None

    print("Beauty Pipeline Started")
    print("S: Save current results")
    print("Q / ESC: Exit")

    # --------------------------------------------------------
    # Interactive Loop
    # --------------------------------------------------------

    while True:

        wrinkle_params, blemish_params = get_parameters()

        current_params = (
            tuple(wrinkle_params.items()),
            tuple(blemish_params.items())
        )

        # Recompute only when parameters change
        if current_params != previous_params:

            beautified, blemish_mask, result = process_beauty(
                portrait,
                background_blurred,
                person_mask,
                wrinkle_params,
                blemish_params
            )

            previous_params = current_params

            # Generate preview
            preview = create_preview(
                portrait,
                beautified,
                result
            )

            cv2.imshow(
                WINDOW_RESULT,
                preview
            )

            cv2.imshow(
                WINDOW_MASK,
                resize_preview(
                    blemish_mask,
                    width=600
                )
            )

        # Keyboard interaction
        key = cv2.waitKey(30) & 0xFF

        # Save
        if key == ord("s"):

            save_image(
                beautified,
                save_dir / "beautified.png"
            )

            save_image(
                blemish_mask,
                save_dir / "blemish_mask.png"
            )

            save_image(
                result,
                save_dir / "final_result.png"
            )

            save_image(
                person_mask,
                save_dir / "person_mask.png"
            )

            print("Results saved successfully.")
            print("Wrinkle:", wrinkle_params)
            print("Blemish:", blemish_params)

        # Exit
        elif key in (ord("q"), 27):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    test_pipeline()
