"""FaceBeautySystem pipeline with optional real stage progress reporting.

Replace src/Modules/pipeline.py with this file if you want accurate stage
progress in Streamlit. Existing main.py calls are still compatible.
"""
from Modules.utils.img_io import read_image, save_image, resize_image
from Modules.utils.background import blur_background
from Modules.beauty.wrinkle import wrinkle_multiscale
from Modules.beauty.blemish import blemish_inpainting
from Modules.utils.segmentation import segment_person
from Modules.utils.composition import compose_images


def process_pipeline(
    portrait_path,
    background_path,
    save_path,
    background_kernel,
    background_sigma,
    portrait_threshold,
    portrait_patch,
    portrait_kernel,
    blemish_blackhat_size,
    blemish_threshold,
    blemish_min_area,
    blemish_max_area,
    blemish_inpaint_radius,
    blemish_skin_mask,
    wrinkle_sigma_fine,
    wrinkle_sigma_coarse,
    wrinkle_fine_suppression,
    wrinkle_medium_suppression,
    wrinkle_strength,
    wrinkle_skin_mask,
    compose_erode_size,
    compose_feather_size,
    progress_callback=None,
):
    def report(stage, fraction):
        if progress_callback is not None:
            progress_callback(stage, fraction)

    portrait = read_image(portrait_path)
    background = read_image(background_path)
    report("已读取人像与风景图", 0.10)

    h_portrait, w_portrait = portrait.shape[:2]
    background = resize_image(background, width=w_portrait, height=h_portrait)
    report("背景图尺寸匹配完成", 0.20)

    background_blurred = blur_background(
        background,
        method="gaussian",
        kernel_size=background_kernel,
        sigma=background_sigma,
    )
    report("背景虚化完成", 0.35)

    person_mask = segment_person(
        portrait,
        threshold=portrait_threshold,
        patch_size=portrait_patch,
        kernel_size=portrait_kernel,
    )
    report("人物二值分割完成", 0.50)

    blemish_result, blemish_mask = blemish_inpainting(
        portrait,
        blackhat_size=blemish_blackhat_size,
        threshold=blemish_threshold,
        min_area=blemish_min_area,
        max_area=blemish_max_area,
        inpaint_radius=blemish_inpaint_radius,
        skin_mask=blemish_skin_mask,
    )
    report("色斑检测与修复完成", 0.65)

    beautified = wrinkle_multiscale(
        blemish_result,
        sigma_fine=wrinkle_sigma_fine,
        sigma_coarse=wrinkle_sigma_coarse,
        fine_suppression=wrinkle_fine_suppression,
        medium_suppression=wrinkle_medium_suppression,
        strength=wrinkle_strength,
        skin_mask=wrinkle_skin_mask,
    )
    report("皱纹平滑完成", 0.78)

    result = compose_images(
        beautified,
        background_blurred,
        person_mask,
        erode_size=compose_erode_size,
        feather_size=compose_feather_size,
    )
    report("背景迁移合成完成", 0.85)
    save_image(result, save_path)
    report("最终合成图已保存", 0.88)

    return {
        "portrait": portrait,
        "background": background,
        "background_blurred": background_blurred,
        "person_mask": person_mask,
        "blemish_result": blemish_result,
        "blemish_mask": blemish_mask,
        "beautified": beautified,
        "result": result,
    }
