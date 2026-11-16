# 完整处理流程


import cv2
from pathlib import Path

from Modules.utils.img_io import *

def test_image_io():

    project_root = Path(__file__).resolve().parents[2]

    image_path = r"E:\FaceBeautySystem\data\test.png"
    save_path = r"E:\FaceBeautySystem\res\test_resized.png"

    # 1. 读取
    image = read_image(image_path)

    print("Original shape:", image.shape)

    # 2. 调整尺寸
    resized = resize_image(image, width=100,height=10)

    print("Resized shape:", resized.shape)

    # 3. 保存
    save_image(resized, save_path)

    print("Saved to:", save_path)

    # 4. 显示
    cv2.imshow("Original", image)
    cv2.imshow("Resized", resized)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    test_image_io()

