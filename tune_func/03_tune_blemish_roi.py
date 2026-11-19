import json
from pathlib import Path

import cv2
import numpy as np

from config import Pipeline_Config
from Modules.utils.img_io import read_image, save_image
from Modules.beauty.blemish import blemish_inpainting

CONTROL = "Controls"
PREVIEW = "Preview"
ROI_PREVIEW = "ROI Preview"
MAX_PREVIEW_WIDTH = 1550
ROI_TILE_WIDTH = 430
ROI_TILE_HEIGHT = 230
ROI_NAMES = ("Forehead", "Nose bridge", "Cheek")


def noop(_):
    pass


def add_bar(name, initial, upper):
    cv2.createTrackbar(name, CONTROL, int(initial), int(upper), noop)


def get_bar(name):
    return cv2.getTrackbarPos(name, CONTROL)


def odd_size(value, minimum=3):
    value = max(minimum, int(value))
    return value if value % 2 else value + 1


def title_tile(image, title):
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    tile = image.copy()
    cv2.rectangle(tile, (0, 0), (tile.shape[1], min(44, tile.shape[0])), (24, 24, 24), -1)
    cv2.putText(tile, title, (12, min(30, tile.shape[0] - 3)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    return tile


def render_panels(panels):
    board = np.hstack([title_tile(img, title) for title, img in panels])
    if board.shape[1] > MAX_PREVIEW_WIDTH:
        scale = MAX_PREVIEW_WIDTH / board.shape[1]
        board = cv2.resize(board, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return board


def select_or_load_rois(portrait, roi_file):
    h, w = portrait.shape[:2]
    if roi_file.exists():
        data = json.loads(roi_file.read_text(encoding="utf-8"))
        valid = (isinstance(data, dict) and all(
            name in data and len(data[name]) == 4
            and data[name][2] > 0 and data[name][3] > 0
            and 0 <= data[name][0] < w and 0 <= data[name][1] < h
            and data[name][0] + data[name][2] <= w
            and data[name][1] + data[name][3] <= h
            for name in ROI_NAMES
        ))
        if valid:
            print("Loaded ROIs:", roi_file)
            return {name: tuple(map(int, data[name])) for name in ROI_NAMES}
        print("Invalid ROI coordinates; reselecting.")

    rois = {}
    print("Select each ROI. Press Enter/Space to confirm; press C to cancel selection.")
    try:
        for name in ROI_NAMES:
            while True:
                x, y, rw, rh = map(int, cv2.selectROI(
                    f"Select {name} - ENTER to confirm", portrait,
                    showCrosshair=True, fromCenter=False
                ))
                cv2.destroyWindow(f"Select {name} - ENTER to confirm")
                if rw > 0 and rh > 0:
                    rois[name] = (x, y, rw, rh)
                    break
                raise RuntimeError(f"Selection cancelled for {name}; run again to select all ROIs")
    finally:
        for name in ROI_NAMES:
            try:
                cv2.destroyWindow(f"Select {name} - ENTER to confirm")
            except cv2.error:
                pass
    roi_file.parent.mkdir(parents=True, exist_ok=True)
    roi_file.write_text(json.dumps(rois, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved ROI coordinates:", roi_file)
    return rois


def draw_roi_boxes(portrait, rois):
    overlay = portrait.copy()
    colors = ((0, 255, 255), (0, 255, 0), (255, 170, 0))
    for (name, (x, y, w, h)), color in zip(rois.items(), colors):
        cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 2)
        cv2.putText(overlay, name, (x, max(20, y - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, color, 2, cv2.LINE_AA)
    return overlay


def roi_tile(img, roi, title):
    x, y, w, h = roi
    patch = img[y:y + h, x:x + w]
    if patch.ndim == 2:
        patch = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
    patch = cv2.resize(patch, (ROI_TILE_WIDTH, ROI_TILE_HEIGHT),
                       interpolation=cv2.INTER_NEAREST if title.endswith("Candidates") else cv2.INTER_LINEAR)
    return title_tile(patch, title)


def render_roi_board(portrait, mask, retouched, rois):
    rows = []
    for name, roi in rois.items():
        rows.append(np.hstack([
            roi_tile(portrait, roi, f"{name} - Original"),
            roi_tile(mask, roi, f"{name} - Candidates"),
            roi_tile(retouched, roi, f"{name} - Retouched"),
        ]))
    return np.vstack(rows)


def save_snapshot(params, images, save_root):
    stage_dir = Path(save_root) / "tuning" / "blemish"
    stage_dir.mkdir(parents=True, exist_ok=True)
    for name, img in images.items():
        save_image(img, stage_dir / f"{name}.png")
    (stage_dir / "parameters.json").write_text(
        json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved:", stage_dir)
    print(json.dumps(params, ensure_ascii=False, indent=2))


def main():
    cfg = Pipeline_Config()
    portrait = read_image(cfg.image.portrait_path)
    save_root = Path(cfg.image.save_path).parent
    roi_file = save_root / "tuning" / "blemish" / "rois.json"
    rois = select_or_load_rois(portrait, roi_file)
    roi_overlay = draw_roi_boxes(portrait, rois)

    cv2.namedWindow(CONTROL, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CONTROL, 540, 450)
    cv2.namedWindow(PREVIEW, cv2.WINDOW_NORMAL)
    cv2.namedWindow(ROI_PREVIEW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(ROI_PREVIEW, 1320, 750)

    add_bar("Blackhat Size", cfg.blemish.blackhat_size, 101)
    add_bar("threshold", cfg.blemish.threshold, 100)
    add_bar("Min area", cfg.blemish.min_area, 500)
    add_bar("Max area x10", round(cfg.blemish.max_area / 10), 1500)
    add_bar("Inpaint r", round(cfg.blemish.inpaint_radius), 30)

    previous = None
    images = None
    params = None
    print("Adjust Trackbars; S saves, Q/ESC quits. To reselect ROIs, delete:", roi_file)

    try:
        while True:
            if cv2.getWindowProperty(CONTROL, cv2.WND_PROP_VISIBLE) < 1:
                break
            minimum = max(1, get_bar("Min area"))
            params = {
                "blackhat_size": odd_size(get_bar("Blackhat Size")),
                "threshold": get_bar("threshold"),
                "min_area": minimum,
                "max_area": max(minimum, 10 * get_bar("Max area x10")),
                "inpaint_radius": max(1, get_bar("Inpaint r")),
            }
            signature = tuple(sorted(params.items()))
            if signature != previous:
                try:
                    retouched, mask = blemish_inpainting(
                        portrait, skin_mask=cfg.blemish.skin_mask, **params)
                    locations = portrait.copy()
                    contours, _ = cv2.findContours(
                        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(locations, contours, -1, (0, 255, 0), 1)
                    roi_board = render_roi_board(portrait, mask, retouched, rois)
                    global_board = render_panels([
                        ("Original", portrait), ("Candidates", mask),
                        ("Retouched", retouched)
                    ])
                    cv2.imshow(PREVIEW, global_board)
                    cv2.imshow(ROI_PREVIEW, roi_board)
                    images = {
                        "blemish_mask": mask,
                        "blemish_result": retouched,
                        "blemish_locations": locations,
                        "roi_boxes": roi_overlay,
                        "roi_comparison": roi_board,
                    }
                    previous = signature
                    print("Candidate components:", len(contours),
                          "Pixels:", cv2.countNonZero(mask))
                except (ValueError, cv2.error) as exc:
                    print("Invalid parameter combination:", exc)
            key = cv2.waitKey(40) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("s"), ord("S")) and images is not None:
                save_snapshot(params, images, save_root)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
