<div align="center">
<h1 style="border-bottom: none; margin-bottom: 0px ">Depth Anything 3：从任意视角重建视觉空间</h1>
<!-- <h2 style="border-top: none; margin-top: 3px;">Recovering the Visual Space from Any Views</h2> -->


[**Haotong Lin**](https://haotongl.github.io/)<sup>&ast;</sup> · [**Sili Chen**](https://github.com/SiliChen321)<sup>&ast;</sup> · [**Jun Hao Liew**](https://liewjunhao.github.io/)<sup>&ast;</sup> · [**Donny Y. Chen**](https://donydchen.github.io)<sup>&ast;</sup> · [**Zhenyu Li**](https://zhyever.github.io/) · [**Guang Shi**](https://scholar.google.com/citations?user=MjXxWbUAAAAJ&hl=en) · [**Jiashi Feng**](https://scholar.google.com.sg/citations?user=Q8iay0gAAAAJ&hl=en)
<br>
[**Bingyi Kang**](https://bingyikang.com/)<sup>&ast;&dagger;</sup>

&dagger;项目负责人&emsp;&ast;同等贡献

<a href="https://arxiv.org/abs/2511.10647"><img src='https://img.shields.io/badge/arXiv-Depth Anything 3-red' alt='Paper PDF'></a>
<a href='https://depth-anything-3.github.io'><img src='https://img.shields.io/badge/Project_Page-Depth Anything 3-green' alt='Project Page'></a>
<a href='https://huggingface.co/spaces/depth-anything/Depth-Anything-3'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Demo-blue'></a>
<!-- <a href='https://huggingface.co/datasets/depth-anything/VGB'><img src='https://img.shields.io/badge/Benchmark-VisGeo-yellow' alt='Benchmark'></a> -->
<!-- <a href='https://huggingface.co/datasets/depth-anything/data'><img src='https://img.shields.io/badge/Benchmark-xxx-yellow' alt='Data'></a> -->

</div>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
</p>

本工作提出了 **Depth Anything 3（DA3）**，能够从任意视觉输入中预测具有空间一致性的三维几何信息，无论相机位姿是否已知。
为追求极简建模范式，DA3 揭示了两个关键洞察：
- 💎 仅使用**单一纯 Transformer**（例如原生 DINO 编码器）即可作为骨干网络，无需任何定制化结构设计；
- ✨ 统一的**深度-射线表示（depth-ray representation）**无需复杂的多任务学习即可完成各类几何预测。

🏆 DA3 在单目深度估计任务上大幅超越了 [DA2](https://github.com/DepthAnything/Depth-Anything-V2)，并在多视角深度估计与相机位姿估计任务上全面超越了 [VGGT](https://github.com/facebookresearch/vggt)。
所有模型均完全基于**公开学术数据集**训练而成。

<!-- <p align="center">
  <img src="assets/images/da3_teaser.png" alt="Depth Anything 3" width="100%">
</p> -->
<p align="center">
  <img src="assets/images/demo320-2.gif" alt="Depth Anything 3 - Left" width="70%">
</p>
<p align="center">
  <img src="assets/images/da3_radar.png" alt="Depth Anything 3" width="100%">
</p>


## 📰 最新动态
- **2025-12-11:** 🚀 发布全新模型与 [**DA3-Streaming**](da3_streaming/README.md)！通过滑动窗口流式推理，在低于 12GB 显存下即可处理超长视频序列推理。特别感谢 [Kai Deng](https://github.com/DengKaiCQ) 对 DA3-Streaming 做出的贡献！
- **2025-12-08:** 📊 开源[基准评测流水线](docs/BENCHMARK.md)！支持在 5 大数据集上评测相机位姿估计与三维重建性能。
- **2025-11-30:** 新增 [`use_ray_pose`](#use-ray-pose) 与 [`ref_view_strategy`](docs/funcs/ref_view_strategy.md)（用于多视角输入的参考视角选择策略）。
- **2025-11-25:** 新增 [Awesome DA3 社区生态项目](#-awesome-da3-社区生态项目) 板块，收录由社区驱动构建的各类 DA3 应用。
- **2025-11-14:** 论文、项目主页、代码与预训练模型权重全面开源发布。

## ✨ 核心亮点

### 🏆 模型库（Model Zoo）
我们共发布了三大系列模型，分别面向视觉几何中的不同具体应用场景：

- 🌟 **DA3 主系列（Main Series）**（`DA3-Giant`、`DA3-Large`、`DA3-Base`、`DA3-Small`）：旗舰级基座模型，基于统一的深度-射线表示训练而成。只需调整输入配置，单一模型即可胜任多种几何任务：
  + 🌊 **单目深度估计（Monocular Depth Estimation）**：从单张 RGB 图像预测深度图。
  + 🌊 **多视角深度估计（Multi-View Depth Estimation）**：从多张图像生成一致的深度图，实现高质量三维融合。
  + 🎯 **位姿条件深度估计（Pose-Conditioned Depth Estimation）**：当提供相机位姿作为输入时，实现更优异的深度一致性。
  + 📷 **相机位姿估计（Camera Pose Estimation）**：从一张或多张图像中估计相机外参与内参矩阵。
  + 🟡 **3D 高斯估计（3D Gaussian Estimation）**：直接预测 3D Gaussians，实现高保真新视角合成（Novel View Synthesis）。

- 📐 **DA3 度量深度系列（Metric Series）**（`DA3Metric-Large`）：专门针对单目度量深度估计微调的模型，非常适合需要真实物理尺度（Real-world scale）的应用场景。

- 🔍 **DA3 单目系列（Monocular Series）**（`DA3Mono-Large`）：专注于高质量相对单目深度估计的专用模型。与基于视差（disparity）的模型（如 [Depth Anything 2](https://github.com/DepthAnything/Depth-Anything-V2)）不同，它直接预测深度值，从而带来更卓越的几何精度。

🔗 基于上述已发布的模型，我们进一步构建了**嵌套串联系列（Nested Series）**（`DA3Nested-Giant-Large`）。该系列将任意视角巨型模型与度量深度模型相结合，从而以真实的物理尺度重建视觉几何空间。

### 🛠️ 代码库特性
本代码库旨在成为兼顾实际工程落地与前沿学术研究的强大且易用的工具套件：
- 🎨 **交互式 Web 界面与作品画廊（Gallery）**：通过简洁易用的 Gradio 网页界面可视化模型输出并横向对比效果。
- ⚡ **灵活的命令行工具（CLI）**：强大且易于脚本化的 CLI，方便批量处理及无缝集成到自定义工作流中。
- 💾 **多格式导出支持**：支持将预测结果保存为 `glb`、`npz`、深度图、`ply`、3DGS 视频等多种格式，轻松对接各类下游三维工具。
- 🔧 **可扩展的模块化设计**：代码结构清晰解耦，便于后续研究拓展以及接入新模型与新功能。


<!-- ### 🎯 Visual Geometry Benchmark
We introduce a new benchmark to rigorously evaluate geometry prediction models on three key tasks: pose estimation, 3D reconstruction, and visual rendering (novel view synthesis) quality.

- 🔄 **Broad Model Compatibility**: Our benchmark is designed to be versatile, supporting the evaluation of various models, including both monocular and multi-view depth estimation approaches.
- 🔬 **Robust Evaluation Pipeline**: We provide a standardized pipeline featuring RANSAC-based pose alignment, TSDF fusion for dense reconstruction, and a principled view selection strategy for novel view synthesis.
- 📊 **Standardized Metrics**: Performance is measured using established metrics: AUC for pose accuracy, F1-score and Chamfer Distance for reconstruction, and PSNR/SSIM/LPIPS for rendering quality.
- 🌍 **Diverse and Challenging Datasets**: The benchmark spans a wide range of scenes from datasets like HiRoom, ETH3D, DTU, 7Scenes, ScanNet++, DL3DV, Tanks and Temples, and MegaDepth. -->


## 🚀 快速开始

### 📦 安装指南

```bash
pip install xformers torch\>=2 torchvision
pip install -e . # Basic
pip install --no-build-isolation git+https://github.com/nerfstudio-project/gsplat.git@0b4dddf04cb687367602c01196913cde6a743d70 # for gaussian head
pip install -e ".[app]" # Gradio, python>=3.10
pip install -e ".[all]" # ALL
```

更多模型细节请参阅下方的 [模型卡片 (Model Cards)](#-模型卡片-model-cards) 章节。

### 💻 基础用法

```python
import glob, os, torch
from depth_anything_3.api import DepthAnything3
device = torch.device("cuda")
model = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE")
model = model.to(device=device)
example_path = "assets/examples/SOH"
images = sorted(glob.glob(os.path.join(example_path, "*.png")))
prediction = model.inference(
    images,
)
# prediction.processed_images : [N, H, W, 3] uint8   array
print(prediction.processed_images.shape)
# prediction.depth            : [N, H, W]    float32 array
print(prediction.depth.shape)
# prediction.conf             : [N, H, W]    float32 array
print(prediction.conf.shape)
# prediction.extrinsics       : [N, 3, 4]    float32 array # opencv w2c or colmap format
print(prediction.extrinsics.shape)
# prediction.intrinsics       : [N, 3, 3]    float32 array
print(prediction.intrinsics.shape)
```

```bash

export MODEL_DIR=depth-anything/DA3NESTED-GIANT-LARGE
# This can be a Hugging Face repository or a local directory
# If you encounter network issues, consider using the following mirror: export HF_ENDPOINT=https://hf-mirror.com
# Alternatively, you can download the model directly from Hugging Face
export GALLERY_DIR=workspace/gallery
mkdir -p $GALLERY_DIR

# CLI auto mode with backend reuse
da3 backend --model-dir ${MODEL_DIR} --gallery-dir ${GALLERY_DIR} # Cache model to gpu
da3 auto assets/examples/SOH \
    --export-format glb \
    --export-dir ${GALLERY_DIR}/TEST_BACKEND/SOH \
    --use-backend

# CLI video processing with feature visualization
da3 video assets/examples/robot_unitree.mp4 \
    --fps 15 \
    --use-backend \
    --export-dir ${GALLERY_DIR}/TEST_BACKEND/robo \
    --export-format glb-feat_vis \
    --feat-vis-fps 15 \
    --process-res-method lower_bound_resize \
    --export-feat "11,21,31"

# CLI auto mode without backend reuse
da3 auto assets/examples/SOH \
    --export-format glb \
    --export-dir ${GALLERY_DIR}/TEST_CLI/SOH \
    --model-dir ${MODEL_DIR}

```

模型架构定义位于 [`DepthAnything3Net`](src/depth_anything_3/model/da3.py)，并通过位于 [`src/depth_anything_3/configs`](src/depth_anything_3/configs) 的 YAML 配置文件进行声明。输入与输出处理由 [`DepthAnything3`](src/depth_anything_3/api.py) 负责。如需自定义模型结构，只需新建一个配置文件（例如 `path/to/new/config`），示例如下：

```yaml
__object__:
  path: depth_anything_3.model.da3
  name: DepthAnything3Net
  args: as_params

net:
  __object__:
    path: depth_anything_3.model.dinov2.dinov2
    name: DinoV2
    args: as_params

  name: vitb
  out_layers: [5, 7, 9, 11]
  alt_start: 4
  qknorm_start: 4
  rope_start: 4
  cat_token: True

head:
  __object__:
    path: depth_anything_3.model.dualdpt
    name: DualDPT
    args: as_params

  dim_in: &head_dim_in 1536
  output_dim: 2
  features: &head_features 128
  out_channels: &head_out_channels [96, 192, 384, 768]
```

随后即可通过以下代码片段实例化模型：
```python
from depth_anything_3.cfg import create_object, load_config

Model = create_object(load_config("path/to/new/config"))
```



## 📚 实用文档

- 🖥️ [命令行界面 (CLI)](docs/CLI.md)
- 📑 [Python API 文档](docs/API.md)
- 📊 [基准评测指南](docs/BENCHMARK.md)

## 🗂️ 模型卡片 (Model Cards)

总体而言，您将观察到 `DA3-LARGE` 的效果与 VGGT 相当。

Nested 系列结合使用任意视角（Any-view）模型来估计位姿与深度，并借助单目度量深度估计器完成物理尺度对齐。

⚠️ 带有 `-1.1` 后缀的模型是在修复一处训练 Bug 后重新训练得到的；请优先选用这些新版检查点。原始的 `DA3NESTED-GIANT-LARGE`、`DA3-GIANT` 与 `DA3-LARGE` 仍保留可用，但已标记为弃用（deprecated）。在街景等户外场景中，`-1.1` 版本模型将带来显著更优的表现。

| 🗃️ 模型名称 | 📏 参数量 | 📊 相对深度 | 📷 位姿估计 | 🧭 位姿条件 | 🎨 3DGS | 📐 度量深度 | ☁️ 天空分割 | 📄 开源协议 |
|-------------------------------|-----------|---------------|--------------|---------------|-------|---------------|-----------|----------------|
| **Nested 串联模型** | | | | | | | | |
| [DA3NESTED-GIANT-LARGE-1.1](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1) | 1.40B | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | CC BY-NC 4.0 |
| [DA3NESTED-GIANT-LARGE](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE) | 1.40B | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | CC BY-NC 4.0 |
| **任意视角模型（Any-view）** | | | | | | | | |
| [DA3-GIANT-1.1](https://huggingface.co/depth-anything/DA3-GIANT-1.1) | 1.15B | ✅ | ✅ | ✅ | ✅ | | | CC BY-NC 4.0 |
| [DA3-GIANT](https://huggingface.co/depth-anything/DA3-GIANT) | 1.15B | ✅ | ✅ | ✅ | ✅ | | | CC BY-NC 4.0 |
| [DA3-LARGE-1.1](https://huggingface.co/depth-anything/DA3-LARGE-1.1) | 0.35B | ✅ | ✅ | ✅ | | | | CC BY-NC 4.0 |
| [DA3-LARGE](https://huggingface.co/depth-anything/DA3-LARGE) | 0.35B | ✅ | ✅ | ✅ | | | | CC BY-NC 4.0 |
| [DA3-BASE](https://huggingface.co/depth-anything/DA3-BASE) | 0.12B | ✅ | ✅ | ✅ | | | | Apache 2.0 |
| [DA3-SMALL](https://huggingface.co/depth-anything/DA3-SMALL) | 0.08B | ✅ | ✅ | ✅ | | | | Apache 2.0 |
| | | | | | | | | |
| **单目度量深度模型** | | | | | | | | |
| [DA3METRIC-LARGE](https://huggingface.co/depth-anything/DA3METRIC-LARGE) | 0.35B | ✅ | | | | ✅ | ✅ | Apache 2.0 |
| | | | | | | | | |
| **单目相对深度模型** | | | | | | | | |
| [DA3MONO-LARGE](https://huggingface.co/depth-anything/DA3MONO-LARGE) | 0.35B | ✅ | | | | | ✅ | Apache 2.0 |


## ❓ 常见问题 (FAQ)

- **单目度量深度换算**：要将 `DA3METRIC-LARGE` 的输出换算为以米（meters）为单位的度量深度，请使用公式 `metric_depth = focal * net_output / 300.`，其中 `focal` 为像素焦距（通常取相机内参矩阵 K 中 fx 与 fy 的平均值）。请注意，`DA3NESTED-GIANT-LARGE` 的输出单位本身即已经是米。

- <a id="use-ray-pose"></a>**射线头（`use_ray_pose`）**：我们的 API 与 CLI 均支持 `use_ray_pose` 参数，启用后模型将通过射线头（ray head）推导相机位姿——推理速度略微变慢，但位姿精度更高。请注意，为追求更快的推理速度，该参数默认值为 `False`。
  <details>
  <summary>DA3NESTED-GIANT-LARGE 的 AUC3 评测结果</summary>

  | 模型配置 | HiRoom | ETH3D | DTU | 7Scenes | ScanNet++ |
  |-------|------|-------|-----|---------|-----------|
  | `ray_head` | 84.4 | 52.6 | 93.9 | 29.5 | 89.4 |
  | `cam_head` | 80.3 | 48.4 | 94.1 | 28.5 | 85.0 |

  </details>




- **不支持 XFormers 的老旧显卡**：请参阅 [Issue #11](https://github.com/ByteDance-Seed/Depth-Anything-3/issues/11)。感谢 [@S-Mahoney](https://github.com/S-Mahoney) 提供的解决方案！


## 🏢 Awesome DA3 社区生态项目

由社区整理精选的 Depth Anything 3 跨领域集成项目列表，覆盖 3D 工具、创意工作流、机器人以及 Web/VR 浏览器等领域（包括但不限于以下项目）。欢迎通过 PR 提交您基于 DA3 构建的项目，审核通过后我们将在此展示收录。

- [DA3-blender](https://github.com/xy-gao/DA3-blender)：基于 DA3 的 Blender 插件，用于从多张图像进行三维重建。

- [ComfyUI-DepthAnythingV3](https://github.com/PozzettiAndrea/ComfyUI-DepthAnythingV3)：Depth Anything 3 的 ComfyUI 节点扩展，支持单视角/多视角及视频时序一致深度推理，并可选导出点云。

- [DA3-ROS2-Wrapper](https://github.com/GerdsenAI/GerdsenAI-Depth-Anything-3-ROS2-Wrapper)：ROS2 下的实时 DA3 深度估计封装，支持多相机输入。

- [DA3-ROS2-CPP-TensorRT](https://github.com/ika-rwth-aachen/ros2-depth-anything-v3-trt)：DA3 ROS2 C++ TensorRT 推理节点，基于 TensorRT 实现实时高精度深度估计。

- [VideoDepthViewer3D](https://github.com/amariichi/VideoDepthViewer3D)：将带有 DA3 度量深度的视频流传输至 Three.js/WebXR 3D 查看器，实现 VR/立体回放。


## 🧑‍💻 官方代码库核心贡献者与维护者

<table>
  <tr>
    <td align="center">
      <a href="https://bingykang.github.io/">
        <img src="https://images.weserv.nl/?url=https://bingykang.github.io/images/bykang_homepage.jpeg?h=100&w=100&fit=cover&mask=circle&maxage=7d" width="100px;" alt=""/>
      </a>
        <br />
        <sub><b>Bingyi Kang</b></sub>
    </td>
    <td align="center">
      <a href="https://haotongl.github.io/">
        <img src="https://images.weserv.nl/?url=https://haotongl.github.io/assets/img/prof_pic.jpg?h=100&w=100&fit=cover&mask=circle&maxage=7d" width="100px;" alt=""/>
      </a>
        <br />
        <sub>Haotong Lin</sub>
    </td>
    <td align="center">
      <a href="https://github.com/SiliChen321">
        <img src="https://images.weserv.nl/?url=https://avatars.githubusercontent.com/u/195901058?v=4&h=100&w=100&fit=cover&mask=circle&maxage=7d" width="100px;" alt=""/>
      </a>
        <br />
        <sub>Sili Chen</sub>
    </td>
    <td align="center">
      <a href="https://liewjunhao.github.io/">
        <img src="https://images.weserv.nl/?url=https://liewjunhao.github.io/images/liewjunhao.png?h=100&w=100&fit=cover&mask=circle&maxage=7d" width="100px;" alt=""/>
       </a>
        <br />
        <sub>Jun Hao Liew</sub>
    </td>
    <td align="center">
      <a href="https://donydchen.github.io/">
        <img src="https://images.weserv.nl/?url=https://donydchen.github.io/assets/img/profile.jpg?h=100&w=100&fit=cover&mask=circle&maxage=7d" width="100px;" alt=""/>
      </a>
        <br />
        <sub>Donny Y. Chen</sub>
    </td>
    <td align="center">
      <a href="https://github.com/DengKaiCQ">
        <img src="https://images.weserv.nl/?url=https://avatars.githubusercontent.com/u/59907452?v=4&h=100&w=100&fit=cover&mask=circle&maxage=7d" width="100px;" alt=""/>
      </a>
        <br />
        <sub>Kai Deng</sub>
    </td>
  </tr>
</table>

## 📝 学术引用
如果 Depth Anything 3 对您的科研工作或工程项目有所帮助，请引用我们的论文：

```
@article{depthanything3,
  title={Depth Anything 3: Recovering the visual space from any views},
  author={Haotong Lin and Sili Chen and Jun Hao Liew and Donny Y. Chen and Zhenyu Li and Guang Shi and Jiashi Feng and Bingyi Kang},
  journal={arXiv preprint arXiv:2511.10647},
  year={2025}
}
```

---

> **翻译说明（Translation Disclaimer）**
> 本文档由社区志愿者（[@JasonYeYuhe](https://github.com/JasonYeYuhe)）人工翻译并维护，旨在降低中文开发者的阅读门槛。最后同步日期：2026年12月21日。若译文与英文原版存在任何出入或滞后，请以 [英文原版 (README.md)](README.md) 为准。欢迎通过 PR 协助改进译文！
