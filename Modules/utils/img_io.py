# 图像读取、缩放、保存
import cv2
from pathlib import Path

def read_image(image_path):
    """
    Read image (.png) file
    """
    image_path = Path(image_path)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Error can't read img: {image_path}")
    return image


def save_image(image, save_path):
    """
    Save processed image 
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    success = cv2.imwrite(str(save_path), image)
    if not success:
        raise IOError(f"Error can't save: {save_path}")
    return save_path


def resize_image(image, width=None, height=None,
                 interpolation=None):
    """
    Resize image size
    
    Parameters
    ----------
    width : int, target width
    height : int, target height 
    """
    if width is None and height is None:
        return image.copy()

    h, w = image.shape[:2]

    if width is None:
        width = round(w * height / h)

    elif height is None:
        height = round(h * width / w)

    width = int(width)
    height = int(height)

    if width <= 0 or height <= 0:
        raise ValueError("target img size must positive")

    if interpolation is None:
        interpolation = (
            cv2.INTER_AREA
            if width < w or height < h
            else cv2.INTER_LINEAR
        )

    resized = cv2.resize(
        image,
        (width, height),
        interpolation=interpolation
    )
    return resized