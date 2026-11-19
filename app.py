"""FaceBeautySystem Streamlit interface.

Run from the project root:
    streamlit run src/app.py

Requires the existing config.py, Modules.pipeline, Modules.utils.evaluation,
and Modules.utils.img_io in src/.  The pipeline may optionally accept a
progress_callback(stage: str, fraction: float); without it the UI still works
but only shows boundary progress rather than fictional intermediate progress.
"""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from config import Pipeline_Config
from Modules.pipeline_push import process_pipeline
from Modules.utils.evaluation import annotate_blemishes, annotate_max_change


st.set_page_config(page_title="FaceBeautySystem", page_icon="🖼️", layout="wide")


@st.cache_data(show_spinner=False)
def decode_uploaded_image(data: bytes) -> np.ndarray:
    raw = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3:
        raise ValueError("无法解码此图片，请选择有效的 PNG/JPG/JPEG/BMP 文件。")
    return image


def image_to_png_bytes(image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("图像编码失败")
    return buf.tobytes()


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.ndim == 3 else image


def upload_digest(upload) -> str | None:
    if upload is None:
        return None
    return hashlib.sha256(upload.getvalue()).hexdigest()


def parameters_panel(cfg: Pipeline_Config) -> dict:
    """Read UI parameters. Streamlit reruns on edit but NEVER invokes the pipeline."""
    st.sidebar.title("参数设置")
    st.sidebar.caption("修改参数不会开始计算，点击『开始处理』后才应用。")
    with st.sidebar.expander("① 背景虚化", expanded=False):
        background_kernel = st.slider("Gaussian Kernel", 3, 201, int(cfg.background.kernel_size) | 1, step=2)
        background_sigma = st.slider("Gaussian Sigma", 0.1, 40.0, float(cfg.background.sigma), step=0.1)
    with st.sidebar.expander("② 人物分割", expanded=False):
        portrait_threshold = st.slider("颜色差异阈值", 0, 120, int(cfg.segmentation.threshold))
        portrait_patch = st.slider("角落采样尺寸", 1, 150, int(cfg.segmentation.patch_size))
        portrait_kernel = st.slider("形态学核尺寸", 1, 31, int(cfg.segmentation.kernel_size))
    with st.sidebar.expander("③ 色斑处理", expanded=True):
        blemish_blackhat_size = st.slider("Black-hat 核尺寸", 3, 151, max(3, int(cfg.blemish.blackhat_size)) | 1, step=2)
        blemish_threshold = st.slider("色斑检测阈值", 0, 100, int(cfg.blemish.threshold))
        blemish_min_area = st.number_input("最小候选面积（像素）", min_value=1, max_value=100000, value=int(cfg.blemish.min_area), step=1)
        blemish_max_area = st.number_input("最大候选面积（像素）", min_value=1, max_value=1000000, value=int(cfg.blemish.max_area), step=10)
        blemish_inpaint_radius = st.slider("修复半径", 1, 30, int(round(cfg.blemish.inpaint_radius)))
    with st.sidebar.expander("④ 皱纹处理", expanded=False):
        wrinkle_sigma_fine = st.slider("Sigma Fine", 0.1, 15.0, float(cfg.wrinkle.sigma_fine), 0.1)
        wrinkle_sigma_coarse = st.slider("Sigma Coarse", 0.2, 30.0, float(cfg.wrinkle.sigma_coarse), 0.1)
        wrinkle_fine_suppression = st.slider("细纹抑制强度", 0.0, 1.0, float(cfg.wrinkle.fine_suppression), 0.01)
        wrinkle_medium_suppression = st.slider("中频皱纹抑制强度", 0.0, 1.0, float(cfg.wrinkle.medium_suppression), 0.01)
        wrinkle_strength = st.slider("整体混合强度", 0.0, 1.0, float(cfg.wrinkle.strength), 0.01)
    with st.sidebar.expander("⑤ 人像合成", expanded=False):
        compose_erode_size = st.slider("边缘腐蚀大小", 0, 31, int(cfg.composition.erode_size))
        compose_feather_size = st.slider("羽化核尺寸", 1, 101, max(1, int(cfg.composition.feather_size)) | 1, step=2)

    return {
        "background_kernel": background_kernel,
        "background_sigma": background_sigma,
        "portrait_threshold": portrait_threshold,
        "portrait_patch": portrait_patch,
        "portrait_kernel": portrait_kernel,
        "blemish_blackhat_size": blemish_blackhat_size,
        "blemish_threshold": blemish_threshold,
        "blemish_min_area": int(blemish_min_area),
        "blemish_max_area": int(blemish_max_area),
        "blemish_inpaint_radius": float(blemish_inpaint_radius),
        "wrinkle_sigma_fine": wrinkle_sigma_fine,
        "wrinkle_sigma_coarse": wrinkle_sigma_coarse,
        "wrinkle_fine_suppression": wrinkle_fine_suppression,
        "wrinkle_medium_suppression": wrinkle_medium_suppression,
        "wrinkle_strength": wrinkle_strength,
        "compose_erode_size": compose_erode_size,
        "compose_feather_size": compose_feather_size,
    }


def validate_params(p: dict) -> None:
    if p["blemish_max_area"] < p["blemish_min_area"]:
        raise ValueError("色斑最大面积不能小于最小面积")
    if p["wrinkle_sigma_coarse"] <= p["wrinkle_sigma_fine"]:
        raise ValueError("Sigma Coarse 必须大于 Sigma Fine")


def run_processing(portrait_data: bytes, background_data: bytes, params: dict, cfg: Pipeline_Config, update_progress):
    with tempfile.TemporaryDirectory(prefix="facebeauty_") as td:
        workdir = Path(td)
        portrait_path = workdir / "portrait.png"
        background_path = workdir / "background.png"
        save_path = workdir / "final_result.png"
        portrait_path.write_bytes(image_to_png_bytes(decode_uploaded_image(portrait_data)))
        background_path.write_bytes(image_to_png_bytes(decode_uploaded_image(background_data)))

        kwargs = {
            "portrait_path": str(portrait_path),
            "background_path": str(background_path),
            "save_path": str(save_path),
            **params,
            "blemish_skin_mask": cfg.blemish.skin_mask,
            "wrinkle_skin_mask": cfg.wrinkle.skin_mask,
        }
        # Older pipeline versions without the optional callback remain supported.
        supports_callback = "progress_callback" in inspect.signature(process_pipeline).parameters
        if supports_callback:
            kwargs["progress_callback"] = update_progress
        else:
            update_progress("开始执行后端 Pipeline（旧版不提供内部阶段反馈）", 0.10)
        results = process_pipeline(**kwargs)
        update_progress("图像处理完成，正在生成标注", 0.90)

        original = results["portrait"]
        person_mask = results["person_mask"]
        blemish_mask = results["blemish_mask"]
        annotated_blemish = annotate_blemishes(
            image=original,
            blemish_mask=blemish_mask,
            person_mask=person_mask,
            min_area=40,
            min_fill_ratio=0.30,
            max_aspect_ratio=2.5,
        )
        marked_change = annotate_max_change(
            original=original,
            beautified=results["beautified"],
            person_mask=person_mask,
            final_image=results["result"],
            blemish_mask=blemish_mask,
            focus_blemishes=True,
            window_size=65,
        )
        results = dict(results)
        results["blemish_annotated"] = annotated_blemish
        results["max_change_annotated"] = marked_change
        update_progress("结果与标注已生成", 1.0)
        # Save bytes in session state, not temporary file references.
        return {name: image_to_png_bytes(im) for name, im in results.items() if isinstance(im, np.ndarray)}


def show_result(name: str, images: dict, caption: str) -> None:
    if name in images:
        st.image(Image.open(io.BytesIO(images[name])), caption=caption, use_container_width=True)


def main() -> None:
    st.title("人像美颜与背景虚化迁移系统")
    st.caption("FaceBeautySystem · OpenCV + Streamlit")

    cfg = Pipeline_Config()
    params = parameters_panel(cfg)

    col1, col2, col3 = st.columns(3, gap="medium")
    with col1:
        st.subheader("窗口 1 · 原始人像")
        portrait_upload = st.file_uploader("选择老人肖像", type=["png", "jpg", "jpeg", "bmp"], key="portrait_upload")
        if portrait_upload is not None:
            st.image(portrait_upload, use_container_width=True)
        else:
            st.info("尚未选择人像")
    with col2:
        st.subheader("窗口 2 · 风景背景")
        background_upload = st.file_uploader("选择风景图", type=["png", "jpg", "jpeg", "bmp"], key="background_upload")
        if background_upload is not None:
            st.image(background_upload, use_container_width=True)
        else:
            st.info("尚未选择背景")
    with col3:
        st.subheader("窗口 3 · 最终处理结果")
        saved = st.session_state.get("completed_result")
        if saved:
            show_result("result", saved["images"], "美颜与背景迁移结果")
        else:
            st.info("点击下方开始处理后显示结果")

    signature = hashlib.sha256(json.dumps({
        "portrait": upload_digest(portrait_upload),
        "background": upload_digest(background_upload),
        "params": params,
    }, sort_keys=True).encode("utf-8")).hexdigest()
    if saved and saved["signature"] != signature:
        st.warning("图片或参数已修改；窗口 3 显示的是上一次处理结果，请点击『开始处理』更新。")

    if st.button("▶ 开始处理", type="primary", use_container_width=True, disabled=portrait_upload is None or background_upload is None):
        progress = st.progress(0, text="准备开始")
        try:
            validate_params(params)
            p_bytes = portrait_upload.getvalue()
            b_bytes = background_upload.getvalue()
            decode_uploaded_image(p_bytes)
            decode_uploaded_image(b_bytes)
            def update(stage: str, ratio: float) -> None:
                progress.progress(min(100, max(0, int(ratio * 100))), text=stage)
            output_images = run_processing(p_bytes, b_bytes, params, cfg, update)
            st.session_state["completed_result"] = {"signature": signature, "images": output_images, "params": params.copy()}
            st.success("处理完成！可查看下方的中间结果并下载。")
            st.rerun()
        except Exception as exc:
            st.error(f"处理失败：{exc}")

    saved = st.session_state.get("completed_result")
    if saved:
        st.divider()
        st.subheader("中间结果与选做功能")
        tabs = st.tabs(["美颜结果", "分割与背景", "色斑标注", "最大变化区域", "下载结果"])
        imgs = saved["images"]
        with tabs[0]:
            a, b = st.columns(2)
            with a: show_result("portrait", imgs, "原始人像")
            with b: show_result("beautified", imgs, "色斑与皱纹处理后")
            show_result("blemish_result", imgs, "色斑修复后")
        with tabs[1]:
            a, b = st.columns(2)
            with a: show_result("person_mask", imgs, "人物二值 Mask")
            with b: show_result("background_blurred", imgs, "虚化背景")
        with tabs[2]:
            show_result("blemish_annotated", imgs, "绿色框：色斑候选区域（包含可能的误检）")
            show_result("blemish_mask", imgs, "色斑候选 Mask")
        with tabs[3]:
            show_result("max_change_annotated", imgs, "红框：色斑候选区域内的最大局部变化")
        with tabs[4]:
            export_names = {
                "result": "最终合成图",
                "beautified": "美颜人像",
                "person_mask": "人像二值 Mask",
                "blemish_mask": "色斑候选 Mask",
                "blemish_annotated": "色斑位置标注",
                "max_change_annotated": "最大变化区域标注",
                "background_blurred": "虚化背景",
            }
            for key, label in export_names.items():
                if key in imgs:
                    st.download_button(f"下载 {label}", imgs[key], file_name=f"{key}.png", mime="image/png", key=f"download_{key}")
            st.download_button("下载本次参数 JSON", json.dumps(saved["params"], ensure_ascii=False, indent=2).encode("utf-8"), file_name="parameters.json", mime="application/json")


if __name__ == "__main__":
    main()
