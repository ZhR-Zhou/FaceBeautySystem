
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from config import Pipeline_Config
from Modules.utils.img_io import read_image, save_image, resize_image
from Modules.utils.background import blur_background
from Modules.utils.segmentation import segment_person
from Modules.utils.composition import compose_images
from Modules.beauty.blemish import blemish_inpainting
from Modules.beauty.wrinkle import wrinkle_multiscale

CONTROL = "Controls"
PREVIEW = "Preview"
MAX_PREVIEW_WIDTH = 1550


def noop(_):
    pass


def add_bar(name, initial, upper):
    cv2.createTrackbar(name, CONTROL, int(initial), int(upper), noop)


def get_bar(name):
    return cv2.getTrackbarPos(name, CONTROL)


def odd_size(value, minimum=3):
    value = max(minimum, int(value))
    return value if value % 2 else value + 1


def show_panels(panels):
    # All input panels must be BGR or single-channel uint8 images with equal dimensions.
    rendered = []
    for title, img in panels:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        tile = img.copy()
        cv2.rectangle(tile, (0, 0), (tile.shape[1], min(44, tile.shape[0])), (24, 24, 24), -1)
        cv2.putText(tile, title, (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (255, 255, 255), 2, cv2.LINE_AA)
        rendered.append(tile)
    board = np.hstack(rendered)
    if board.shape[1] > MAX_PREVIEW_WIDTH:
        scale = MAX_PREVIEW_WIDTH / board.shape[1]
        board = cv2.resize(board, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA)
    cv2.imshow(PREVIEW, board)


def save_snapshot(stage, params, images, save_root):
    stage_dir = Path(save_root) / "tuning" / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    for name, img in images.items():
        save_image(img, stage_dir / (name + ".png"))
    (stage_dir / "parameters.json").write_text(
        json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Saved:", stage_dir)
    print(json.dumps(params, ensure_ascii=False, indent=2))


def start_ui():
    cv2.namedWindow(CONTROL, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CONTROL, 540, 450)
    cv2.namedWindow(PREVIEW, cv2.WINDOW_NORMAL)
    print("Drag sliders to update. Press S to save images and parameters; Q / ESC to quit.")


def ui_loop(compute, params_reader, stage, save_root):
    previous = None
    params = None
    images = None
    try:
        while True:
            # OpenCV windows may be closed directly by the user.
            if cv2.getWindowProperty(CONTROL, cv2.WND_PROP_VISIBLE) < 1:
                break
            params = params_reader()
            signature = tuple(sorted(params.items()))
            if signature != previous:
                try:
                    panels, images = compute(params)
                    show_panels(panels)
                    previous = signature
                except (ValueError, cv2.error) as exc:
                    print("Invalid parameter combination:", exc)
            key = cv2.waitKey(40) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("s"), ord("S")) and images is not None:
                save_snapshot(stage, params, images, save_root)
    finally:
        cv2.destroyAllWindows()


def get_source(cfg):
    portrait = read_image(cfg.image.portrait_path)
    background = read_image(cfg.image.background_path)
    h, w = portrait.shape[:2]
    background = resize_image(background, width=w, height=h)
    return portrait, background


def make_blurred(background, cfg):
    return blur_background(background, method="gaussian",
                           kernel_size=cfg.background.kernel_size,
                           sigma=cfg.background.sigma)


def make_person_mask(portrait, cfg):
    return segment_person(portrait,
                          threshold=cfg.segmentation.threshold,
                          patch_size=cfg.segmentation.patch_size,
                          kernel_size=cfg.segmentation.kernel_size)


def make_blemish(portrait, cfg):
    return blemish_inpainting(portrait,
                             blackhat_size=cfg.blemish.blackhat_size,
                             threshold=cfg.blemish.threshold,
                             min_area=cfg.blemish.min_area,
                             max_area=cfg.blemish.max_area,
                             inpaint_radius=cfg.blemish.inpaint_radius,
                             skin_mask=cfg.blemish.skin_mask)


def make_wrinkle(blemish_result, cfg):
    return wrinkle_multiscale(blemish_result,
                              sigma_fine=cfg.wrinkle.sigma_fine,
                              sigma_coarse=cfg.wrinkle.sigma_coarse,
                              fine_suppression=cfg.wrinkle.fine_suppression,
                              medium_suppression=cfg.wrinkle.medium_suppression,
                              strength=cfg.wrinkle.strength,
                              skin_mask=cfg.wrinkle.skin_mask)


"""Stage 3/5: black-hat candidate detection + Telea inpainting."""

def main():
    cfg = Pipeline_Config()
    portrait, _ = get_source(cfg)
    start_ui()
    add_bar("Blackhat Size", cfg.blemish.blackhat_size, 101)
    add_bar("threshold", cfg.blemish.threshold, 100)
    add_bar("Min area", cfg.blemish.min_area, 500)
    add_bar("Max area x10", round(cfg.blemish.max_area / 10), 1500)
    add_bar("Inpaint r", round(cfg.blemish.inpaint_radius), 30)

    def params_reader():
        minimum = max(1, get_bar("Min area"))
        maximum = max(minimum, 10 * get_bar("Max area x10"))
        return {"blackhat_size": odd_size(get_bar("Blackhat Size")),
                "threshold": get_bar("threshold"),
                "min_area": minimum, "max_area": maximum,
                "inpaint_radius": max(1, get_bar("Inpaint r"))}

    def compute(p):
        retouched, mask = blemish_inpainting(portrait, skin_mask=cfg.blemish.skin_mask, **p)
        overlay = portrait.copy()
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 0), 1)
        print("Candidate components:", len(contours), "Pixels:", cv2.countNonZero(mask))
        return [("Original", portrait), ("Candidates", mask), ("Retouched", retouched)], \
               {"blemish_mask": mask, "blemish_result": retouched,
                "blemish_locations": overlay}

    ui_loop(compute, params_reader, "blemish", Path(cfg.image.save_path).parent)


if __name__ == "__main__":
    main()
