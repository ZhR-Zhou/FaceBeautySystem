from Modules.utils.img_io import *
from Modules.utils.background import blur_background
from Modules.beauty.wrinkle import wrinkle_multiscale
from Modules.beauty.blemish import blemish_inpainting

from Modules.utils.segmentation import segment_person
from Modules.utils.composition import compose_images

def process_pipeline(
    portrait_path,
    background_path,
    save_path,

    # =========================================================
    # background
    # =========================================================
    background_kernel,
    background_sigma,

    # =========================================================
    # portrait segmentation
    # =========================================================
    portrait_threshold,
    portrait_patch,
    portrait_kernel,

    # =========================================================
    # blemish removal
    # =========================================================
    blemish_blackhat_size,
    blemish_threshold,
    blemish_min_area,
    blemish_max_area,
    blemish_inpaint_radius,
    blemish_skin_mask,

    # =========================================================
    # wrinkle removal
    # =========================================================
    wrinkle_sigma_fine,
    wrinkle_sigma_coarse,
    wrinkle_fine_suppression,
    wrinkle_medium_suppression,
    wrinkle_strength,
    wrinkle_skin_mask,

    # =========================================================
    # composition
    # =========================================================
    compose_erode_size,
    compose_feather_size,
):

    portrait = read_image(portrait_path)
    background = read_image(background_path)
    h_portrait , w_portrait = portrait.shape[:2]

    background = resize_image(background,
                              width=w_portrait,
                              height=h_portrait)
    
    background_blurred = blur_background(background,
                                         method="gaussian",
                                         kernel_size=background_kernel, 
                                         sigma=background_sigma)

    person_mask = segment_person(portrait,
                          threshold=portrait_threshold,
                          patch_size=portrait_patch,
                          kernel_size=portrait_kernel)

    blemish_result, blemish_mask = blemish_inpainting(
        portrait,
        blackhat_size=blemish_blackhat_size,
        threshold=blemish_threshold,
        min_area=blemish_min_area,
        max_area=blemish_max_area,
        inpaint_radius=blemish_inpaint_radius,
        skin_mask=blemish_skin_mask)

    beautified = wrinkle_multiscale(
        blemish_result,
        sigma_fine=wrinkle_sigma_fine,
        sigma_coarse=wrinkle_sigma_coarse,
        fine_suppression=wrinkle_fine_suppression,
        medium_suppression=wrinkle_medium_suppression,
        strength=wrinkle_strength,
        skin_mask=wrinkle_skin_mask)
    
    result = compose_images(
        beautified,
        background_blurred,
        person_mask,
        erode_size=compose_erode_size,
        feather_size=compose_feather_size)

    save_image(result, save_path)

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