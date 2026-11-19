from config import Pipeline_Config
from Modules.pipeline import process_pipeline


def main():

    # ============================================================
    # 1. Load Configuration
    # ============================================================
    cfg = Pipeline_Config()

    # ============================================================
    # 2. Run Pipeline
    # ============================================================
    results = process_pipeline(

        # Image IO
        portrait_path=cfg.image.portrait_path,
        background_path=cfg.image.background_path,
        save_path=cfg.image.save_path,

        # Background
        background_kernel=cfg.background.kernel_size,
        background_sigma=cfg.background.sigma,

        # Segmentation
        portrait_threshold=cfg.segmentation.threshold,
        portrait_patch=cfg.segmentation.patch_size,
        portrait_kernel=cfg.segmentation.kernel_size,

        # Blemish Advanced
        blemish_blackhat_size=cfg.blemish.blackhat_size,
        blemish_threshold=cfg.blemish.threshold,
        blemish_min_area=cfg.blemish.min_area,
        blemish_max_area=cfg.blemish.max_area,
        blemish_inpaint_radius=cfg.blemish.inpaint_radius,
        blemish_skin_mask=cfg.blemish.skin_mask,

        # Wrinkle Advanced
        wrinkle_sigma_fine=cfg.wrinkle.sigma_fine,
        wrinkle_sigma_coarse=cfg.wrinkle.sigma_coarse,
        wrinkle_fine_suppression=cfg.wrinkle.fine_suppression,
        wrinkle_medium_suppression=cfg.wrinkle.medium_suppression,
        wrinkle_strength=cfg.wrinkle.strength,
        wrinkle_skin_mask=cfg.wrinkle.skin_mask,

        # Composition
        compose_erode_size=cfg.composition.erode_size,
        compose_feather_size=cfg.composition.feather_size
    )

    print("Pipeline completed successfully.")
    print(f"Result saved to: {cfg.image.save_path}")

    return results


if __name__ == "__main__":
    main()