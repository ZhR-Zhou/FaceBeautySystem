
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


"""Stage 4/5: multiscale smoothing. Starts from fixed blemish configuration."""

def main():
    cfg = Pipeline_Config()
    portrait, _ = get_source(cfg)
    # Stage-3 parameters are read from src/config.py: update those after tuning stage 3.
    blemish_result, _ = make_blemish(portrait, cfg)
    start_ui()
    add_bar("fine x10", round(cfg.wrinkle.sigma_fine * 10), 150)
    add_bar("coarse x10", round(cfg.wrinkle.sigma_coarse * 10), 300)
    add_bar("suppress %", round(cfg.wrinkle.fine_suppression * 100), 100)
    add_bar("Med suppress %", round(cfg.wrinkle.medium_suppression * 100), 100)
    add_bar("strength %", round(cfg.wrinkle.strength * 100), 100)

    def params_reader():
        fine = max(0.1, get_bar("fine x10") / 10.0)
        coarse = max(fine + 0.1, get_bar("coarse x10") / 10.0)
        return {
            "sigma_fine":         fine,
            "sigma_coarse":       coarse,
            "fine_suppression":   get_bar("suppress %") / 100.0,
            "medium_suppression": get_bar("Med suppress %") / 100.0,
            "strength":           get_bar("strength %") / 100.0,
        }

    def compute(p):
        result = wrinkle_multiscale(blemish_result, skin_mask=cfg.wrinkle.skin_mask, **p)
        return [("Before wrinkle", blemish_result), ("After wrinkle", result)], \
               {"before_wrinkle": blemish_result, "wrinkle_result": result}

    ui_loop(compute, params_reader, "wrinkle", Path(cfg.image.save_path).parent)


if __name__ == "__main__":
    main()
