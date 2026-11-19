
from pathlib import Path

from config import Pipeline_Config
from Modules.pipeline import process_pipeline
from Modules.utils.evaluation import (
    annotate_blemishes,
    annotate_max_change
)
from Modules.utils.img_io import save_image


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

    # ============================================================
    # 3. Evaluation
    # ============================================================

    save_dir = Path(cfg.image.save_path).parent
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. Blemish location annotation
    blemish_annotated = annotate_blemishes(
        image=results["portrait"],
        blemish_mask=results["blemish_mask"],
        person_mask=results["person_mask"],
        min_area=40,
        min_fill_ratio=0.30,
        max_aspect_ratio=2.5
    )

    save_image(
        blemish_annotated,
        save_dir / "blemish_annotated.png"
    )

    # 2. Maximum change region
    max_change_annotated = annotate_max_change(
        original=results["portrait"],
        beautified=results["beautified"],
        person_mask=results["person_mask"],
        final_image=results["result"],
        blemish_mask=results["blemish_mask"],
        focus_blemishes=True,
        window_size=65
    )

    save_image(
        max_change_annotated,
        save_dir / "max_change_annotated.png"
    )

    # ============================================================
    # 4. Results
    # ============================================================
    results["blemish_annotated"] = blemish_annotated
    results["max_change_annotated"] = max_change_annotated

    print("Pipeline completed successfully.")
    print(f"Final result: {cfg.image.save_path}")
    print(f"Blemish annotation: {save_dir / 'blemish_annotated.png'}")
    print(f"Maximum change: {save_dir / 'max_change_annotated.png'}")

    return results


if __name__ == "__main__":
    main()
