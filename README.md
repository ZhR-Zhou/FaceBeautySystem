# FaceBeautySystem

基于 **Python + OpenCV + Streamlit** 的人像美颜与背景虚化迁移系统。支持皱纹平滑、色斑检测与修复、人物分割、背景虚化和图像合成，并可展示色斑位置及最大变化区域。

## 1. 环境依赖

- Windows 10/11
- Python 3.11（建议使用 Conda 虚拟环境）
- Python 库：`opencv-python`、`numpy`、`streamlit`、`Pillow`

安装依赖：

```powershell
conda create -n cv_env python=3.11 -y
conda activate cv_env
pip install opencv-python numpy streamlit pillow
```

## 2. 项目结构

```text
FaceBeautySystem-main/
├── app.py                       # Streamlit 图形界面
├── main.py                      # 命令行运行入口
├── config.py                    # 算法参数与本地文件路径
├── Modules/
│   ├── pipeline.py              # 基础处理流程（main.py 调用）
│   ├── pipeline_push.py         # 带阶段进度回调的流程（app.py 调用）
│   ├── beauty/
│   │   ├── blemish.py           # 色斑检测与修复
│   │   └── wrinkle.py           # 皱纹处理
│   └── utils/
│       ├── img_io.py            # 图像读取、缩放与保存
│       ├── background.py        # 背景模糊
│       ├── segmentation.py      # 人物分割
│       ├── composition.py       # 图像合成
│       ├── evaluation.py        # 色斑与变化区域标注
│       └── face_detection.py    # 面部检测辅助模块
└── tune_func/                   # 各阶段 OpenCV 参数调节脚本
```

> 此压缩包不包含 `data/` 示例图片及 `res/` 输出目录。可自行准备输入图像，并根据需要创建这两个文件夹。

## 3. 启动方式

在项目根目录打开 PowerShell，激活环境后运行：

```powershell
conda activate cv_env
streamlit run app.py
```

浏览器通常会自动打开 `http://localhost:8501`。

**使用步骤：** 上传老人肖像和风景背景 → 在侧边栏调整参数 → 点击「开始处理」→ 查看进度及结果 → 下载图片。

参数修改后**不会自动处理**，只有再次点击「开始处理」才应用新参数。

## 4. 命令行运行（可选）

`main.py` 会读取 `config.py` 中的本地图片路径，因此运行前需要把 `Image_Config` 里的路径修改为实际存在的文件，例如 `data/portrait.png` 和 `data/background.jpg`。

```powershell
python main.py
```

最终结果保存到 `Image_Config.save_path` 指定的位置。OpenCV 调参脚本位于 `tune_func/`，用于单独优化各阶段参数。
