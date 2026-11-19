# 集中管理算法参数
from dataclasses import dataclass
from pathlib import Path

# ============================================================
# 1. Image IO Configuration
# ============================================================

@dataclass
class Image_Config:
    portrait_path: str = r"E:\FaceBeautySystem\data\portrait.png"
    background_path: str = r"E:\FaceBeautySystem\data\background.jpg"
    save_path: str = r"E:\FaceBeautySystem\res\final_result.png"


# ============================================================
# 2. Background Configuration
# ============================================================

@dataclass
class Background_Config:
    kernel_size: int = 31
    sigma: float = 2.0


# ============================================================
# 3. Portrait Segmentation Configuration
# ============================================================

@dataclass
class Segmentation_Config:
    threshold: float = 18.0
    patch_size: int = 11
    kernel_size: int = 16


# ============================================================
# 4. Blemish Removal Configuration
# ============================================================

@dataclass
class Blemish_Config:
    blackhat_size: int = 81
    threshold: int = 30
    min_area: int = 31
    max_area: int = 3050
    inpaint_radius: float = 7.0
    skin_mask: object = None


# ============================================================
# 5. Wrinkle Removal Configuration
# ============================================================

@dataclass
class Wrinkle_Config:
    sigma_fine: float = 4.1
    sigma_coarse: float = 8.5
    fine_suppression: float = 0.85
    medium_suppression: float = 0.44
    strength: float = 0.82
    skin_mask: object = None


# ============================================================
# 6. Composition Configuration
# ============================================================

@dataclass
class Composition_Config:
    erode_size: int = 13
    feather_size: int = 25


# ============================================================
# 7. Complete Pipeline Configuration
# ============================================================

@dataclass
class Pipeline_Config:
    image: Image_Config = None
    background: Background_Config = None
    segmentation: Segmentation_Config = None
    blemish: Blemish_Config = None
    wrinkle: Wrinkle_Config = None
    composition: Composition_Config = None

    def __post_init__(self):
        if self.image is None:
            self.image = Image_Config()

        if self.background is None:
            self.background = Background_Config()

        if self.segmentation is None:
            self.segmentation = Segmentation_Config()

        if self.blemish is None:
            self.blemish = Blemish_Config()

        if self.wrinkle is None:
            self.wrinkle = Wrinkle_Config()

        if self.composition is None:
            self.composition = Composition_Config()
