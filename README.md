<div align="center">
  
# AerialMetric: Benchmarking and Adapting UAV Monocular Metric Depth Estimation in the Real World

[![arXiv](https://img.shields.io/badge/arXiv-2606.29716-b31b1b.svg)](https://arxiv.org/abs/2606.29716)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://kuieless.github.io/AerialMetric-ECCV2026-page/)
[![Dataset & Weight-PartA](https://img.shields.io/badge/Dataset-HuggingFace-yellow)](https://huggingface.co/datasets/Kuiee/AerialMetric-ECCV2026)
[![Baidu Netdisk](https://img.shields.io/badge/Dataset-Baidu%20Netdisk-2932e1)](https://pan.baidu.com/s/1yHkp-VT7KfJ4-2mjKAg1qA?pwd=ECCV](https://pan.baidu.com/s/1yHkp-VT7KfJ4-2mjKAg1qA?pwd=ECCV))

**[Zhongqiang Song](https://kuieless.github.io/Kuie-s-Academic-Pages/)<sup>1</sup> &nbsp;&nbsp; [Guanying Chen](https://guanyingc.github.io/)<sup>1,✉</sup> &nbsp;&nbsp; [Yuqi Zhang](https://zyqz97.github.io/)<sup>2,3</sup> &nbsp;&nbsp; Yin Zou<sup>1</sup>**

**[Chuanyu Fu](https://fcyycf.github.io/)<sup>1</sup> &nbsp;&nbsp; [Zhiyuan Yuan](https://github.com/yuanzhy29)<sup>1</sup> &nbsp;&nbsp; [Chuan Huang](https://scholar.google.com/citations?user=ei4jR4IAAAAJ&hl=en)<sup>4,2</sup> &nbsp;&nbsp; [Shuguang Cui](https://scholar.google.com.hk/citations?user=1o_qvR0AAAAJ&hl=en)<sup>3,2</sup> &nbsp;&nbsp; [Xiaochun Cao](https://scholar.google.com/citations?user=PDgp6OkAAAAJ&hl=en)<sup>1</sup>**

<br>

<sup>1</sup> Sun Yat-sen University, Shenzhen Campus &nbsp;&nbsp;&nbsp;&nbsp;
<sup>2</sup> FNii-Shenzhen &nbsp;&nbsp;&nbsp;&nbsp;
<sup>3</sup> SSE, CUHKSZ &nbsp;&nbsp;&nbsp;&nbsp;
<sup>4</sup> SIAS, UESTC


<p align="center">
  <img src="./static/images/teasernyu.jpg" width="95%">
</p>

<p align="center">
  <em>AerialMetric is a real-world UAV monocular metric depth benchmark covering oblique photogrammetry, controlled aerial variables, in-the-wild UAV videos, and adapted MoGe2-Aerial.</em>
</p>
</div>

## 3D Point Cloud Vis
https://github.com/user-attachments/assets/b5f2b799-fbb7-47ae-b953-bda8986e8cf9

## News
- ✅ **2026-12-28:** To ensure scientific rigor and reproducibility, we revised the descriptions of checkpoint selection, learning rates, learning rate scheduling, and loss weighting in the latest [arXiv version (v3)](https://arxiv.org/abs/2606.29716v3).
- ✅ **2026-12-24:** The training code now supports LoRA fine-tuning for MoGe-2 ViT-Small and ViT-Base.
- ✅ **2026-10-3:** The training scripts are now publicly available, Oblique and Decoupleds' in/extrinsincs have been uploaded.
- 🔲 Maintain a continuously updated benchmark for aerial monocular depth estimation, covering state-of-the-art models and public aerial depth datasets.
- ✅ **2026-07-24:** The code repository is now publicly available and includes both inference and benchmark scripts.
- 🎉 **2026-06-18:** AerialMetric was accepted to ECCV 2026.

## 🎉 Research Impact & Adoption

We are excited to see **AerialMetric** and **MoGe2-Aerial** supporting research across geometric foundation models, 3D reconstruction, metric depth estimation, and UAV visual localization.

| Project | Institution | Research Direction | Adoption & Impact |
| :--- | :--- | :--- | :--- |
| [**SpatialArena**](https://arxiv.org/abs/2611.32816) | **MVP Lab, Imperial College London** | Geometric Foundation Models | **Benchmark Adoption:** Selected as the sole aerial-domain dataset for monocular depth estimation in a large-scale benchmark of 40 geometric foundation models. |
| [**CityCode**](https://arxiv.org/abs/2610.18342) | **Nanjing University & Shanghai AI Lab** | 3D City Reconstruction | **Model Adaptation:** Fine-tuning MoGe2-Aerial to develop CityCode-Depth for urban-scale reconstruction. |
| [**AnyCity**](https://arxiv.org/abs/2605.19949v2) | **HKUST (Guangzhou), Peking University & Ohio State University** | Feed-Forward 3D Reconstruction | **Evaluation Reference:** Using MoGe2-Aerial to generate reference depth maps for geometric accuracy evaluation on GoogleEarth. |
| [**What the Averages Hide**](https://arxiv.org/abs/2611.20518) | **Insta360** | Monocular Metric Depth Estimation | **Research Findings:** Referencing AerialMetric's findings on aerial depth and scale generalization. |
| [**DECO**](https://arxiv.org/abs/2608.22289) & [**LDVP-SAC**](https://arxiv.org/abs/2610.14945) | **NUDT** | UAV Visual Localization | **Baseline & Core Component:** Evaluating MoGe2-Aerial against leading metric depth models in DECO and integrating it as the default depth estimator in LDVP-SAC. |

<details>
<summary><b>Other Citations</b></summary>
  
- [EgoDepth-Bench: Benchmarking Metric Depth for Egocentric Manipulation](https://arxiv.org/abs/2611.30734) — **GenRobot**
- [Rapid Debris-Volume Estimation from Post-Hurricane Aerial Imagery](https://arxiv.org/abs/2608.17165) — **Rice University**
- [CF-RCP for Metric Inter-Pedestrian Distance Estimation from Hovering UAVs](https://www.cantaycaliskan.net/papers/cf-rcp.pdf) — **University of Rochester & Brown University**

</details>




## Benchmark Entry Points

```bash
cd /path/to/AerialMetric
```

The repository is organized into three benchmark interfaces:

| Directory | Purpose |
|---|---|
| `MoGe/` | Aerial benchmark for MoGe2 and AerialMetric  |
| `Ground_MoGe/` | Ground benchmark for MoGe2 and AerialMetric |
| `Depth_Baselines/` | Ground benchmark wrappers for UniDepth, DepthPro, and ZoeDepth |

Dataset layout requirements are documented in `DATA_ORGANIZATION.md`.

## Datasets & Weights
<p align="center">
  <table>
    <tr>
      <td width="50%" align="center">
        <img src="static/images/figure-piplinefcy0304.jpg" width="100%">
      </td>
      <td width="50%" align="center">
        <img src="static/images/fig3dataset.jpg" width="100%">
      </td>
    </tr>
    <tr>
      <td align="center">
        <em>Pipeline of AerialMetric.</em>
      </td>
      <td align="center">
        <em>Dataset composition of AerialMetric.</em>
      </td>
    </tr>
  </table>
</p>

| Resource | Link |
|---|---|
| Dataset & Weights | [Kuiee/AerialMetric-ECCV2026](https://huggingface.co/datasets/Kuiee/AerialMetric-ECCV2026) |

## Environment Setup

```bash
conda create -n mogefresh3 python=3.10 -y
conda activate mogefresh3
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e MoGe/
```

Verify:

```bash
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "from moge.model.v2 import MoGeModel; print('MoGe OK')"
```

## Reproduction

Use [train.sh](Moge2-Aerial-LoraFT/train.sh) to fine-tune MoGe-2. Choose `vits` (Small), `vitb` (Base), or `vitl` (Large, default). Set `--r` and `--alpha` independently (defaults 96 and 192). Set `BASE_CHECKPOINT` to the matching MoGe-2 checkpoint and adjust the data paths in [train.json](Moge2-Aerial-LoraFT/configs/train.json).

```bash
cd Moge2-Aerial-LoraFT
CUDA_VISIBLE_DEVICES=0,1 BASE_CHECKPOINT=/path/to/vits-normal.pt \
  bash train.sh --model_size vits --r 32 --alpha 64 --seed 42 --num_iterations 1800
cd ..
```

Edit paths in `benchmark.sh` to match your local setup, then run:

```bash
# 4 GPUs in parallel (recommended)
bash benchmark.sh 0,1,2,3

# Single GPU
bash benchmark.sh 0
```

The script runs all experiments automatically:



| Type          | Experiment | Datasets                    | Intrinsics             | Mask | Models                       |
| ------------- | ---------: | --------------------------- | ---------------------- | ---- | ---------------------------- |
| Aerial Scenes |          1 | Decoupled + Oblique + Wild  | none                   | load | Baseline + MoGe2-Aerial LoRA |
| Aerial Scenes |          2 | Decoupled + Oblique (norm)  | load                   | load | Baseline + MoGe2-Aerial LoRA |
| Ground Scenes |          3 | Ground ×7 (NYUv2, KITTI, …) | no oracle              | —    | Baseline + MoGe2-Aerial LoRA |
| Ground Scenes |          4 | Ground ×7                   | oracle (GT intrinsics) | —    | Baseline + MoGe2-Aerial LoRA |


Results are saved to `OUTPUT_ROOT` (default: `/data1/szq/622-freash3`) with per-dataset evaluation reports (`.txt` / `.json`).

Weights:
- MoGe2(Baseline): [MoGe-2 ViT-Large](https://huggingface.co/Ruicheng/moge-2-vitl-normal)
- MoG2-Aerial(LoRA Type): [AerialMetric-ECCV2026](https://huggingface.co/datasets/Kuiee/AerialMetric-ECCV2026)

Dataset layout: see `DATA_ORGANIZATION.md`. Ground config: edit `Ground_MoGe/configs/eval/ground_metric_benchmarks_local.json`.

## Quick Demo — Single Image / Video / Folder Inference

LoRA inference uses the same built-in model configuration as the benchmark; no additional config JSON is required.

```bash
# Base model (single image)
python demo_infer.py \
  --input photo.jpg \
  --model vitl \
  --checkpoint /path/to/vitl-normal.pt \
  --output ./demo_output

# Aerial LoRA model (video, every 5th frame)
python demo_infer.py \
  --input video.mp4 \
  --model lora \
  --checkpoint /path/to/Moge2-Aerial.pt \
  --output ./demo_output \
  --stride 5

# Full options example
python demo_infer.py \
  --input ./images/ \
  --model lora \
  --checkpoint /path/to/Moge2-Aerial.pt \
  --output ./demo_output \
  --resize 1024 \
  --resolution_level 9 \
  --cmap inferno \
  --save_components
```

### CLI Reference

| Category | Argument | Default | Description |
|---|---|---|---|
| **Required** | `--input` | — | Image / video / folder path |
| | `--model` | — | `vitl` (base) or `lora` (LoRA fine-tuned) |
| | `--checkpoint` | — | Path to `.pt` checkpoint |
| **LoRA** | `--lora_rank` | 96 | LoRA rank |
| | `--lora_config` | Built-in | Optional custom model config JSON; unnecessary for the released weights |
| **Inference** | `--resize` | 0 | Long-edge resize target (0=original). Padded to ×14 |
| | `--resolution_level` | 9 | MoGe2 quality/speed: 0 (fastest) ~ 9 (best) |
| | `--force_projection` | on | Recompute point map from depth for consistency |
| | `--apply_mask` | on | Mask invalid depth regions |
| | `--fov_x` | auto | Override horizontal FoV (degrees), auto-estimate if omitted |
| | `--device` | cuda | `cuda` / `cpu` |
| | `--fp16` / `--no_fp16` | on | FP16 inference |
| **Output** | `--output` | `./demo_output` | Output directory |
| | `--save_npy` / `--no_npy` | on | Save raw `.npy` depth array |
| | `--save_components` | off | Also save standalone `_depth_vis.png` |
| **Visualization** | `--cmap` | Spectral | Colormap shared by depth visualization and both colorbars: `Spectral` / `jet` / `inferno` / `plasma` / `viridis` / `turbo` |
| | `--vmin` / `--vmax` | auto | Depth range clamp for colormap |
| | `--seed` | 42 | Random seed for point picking |
| | `--point_margin` | 20 | Edge margin for point sampling |
| **Video** | `--stride` | 1 | Process every N-th frame |

### Output per frame

| File | Description |
|---|---|
| `*_depth.npy` | Raw float32 depth array |
| `*_depth_annotated.png` | **Composite**: depth colormap + 2 random point depth markers + colorbar |
| `*_colorbar.png` | Standalone depth scale bar |
| `*_meta.json` | Per-frame metadata (see below) |


Weights:
- MoGe2(Baseline): [MoGe-2 ViT-Large](https://huggingface.co/Ruicheng/moge-2-vitl-normal)
- MoG2-Aerial(LoRA Type): [AerialMetric-ECCV2026](https://huggingface.co/datasets/Kuiee/AerialMetric-ECCV2026)



## Acknowledgments

### Models & Tools

- **[MoGe-2](https://github.com/microsoft/MoGe)** (Wang et al., 2025) — the core monocular geometry estimation model used in this work.
- **[UniDepthV2](https://github.com/lpiccinelli-eth/UniDepth)** (Piccinelli et al., 2025) — used to evaluate the cross-architecture generalization of models adapted using AerialMetric.
- **[DJI Terra](https://enterprise.dji.com/dji-terra)** — the primary software used for aerial photogrammetric reconstruction and geometric data processing.
- **[Unreal Engine 4.27](https://dev.epicgames.com/documentation/en-us/unreal-engine/unreal-engine-4-27-documentation?application_version=4.27)**, **[AirSim](https://github.com/microsoft/AirSim)**, **[Cesium for Unreal](https://cesium.com/learn/unreal/)**, and **[Google Earth Studio](https://www.google.com/earth/studio/)** — used for virtual scene construction, UAV flight simulation, geospatial environment integration, and aerial data generation in the AerialMetric-Synthetic subset.
- **[Google Earth Pro](https://www.google.com/earth/about/versions/)**, **[Gemini](https://deepmind.google/models/gemini/)**, and **[Depth Anything 3](https://depth-anything-3.github.io/)** — used to assist with geolocation, scale calibration, and data processing for the AerialMetric-Wild subset.







### Oblique：Data Sources

We gratefully acknowledge the following datasets or works for providing raw UAV imagery, scene assets

- **[GauU-Scene](https://saliteta.github.io/CUHKSZ_SMBU/)** — large-scale UAV aerial scene dataset.
- **[UrbanBIS](https://vcc.tech/UrbanBIS)** (Yang et al., SIGGRAPH 2023) — benchmark for fine-grained urban building instance segmentation.
- **[UrbanScene3D](https://vcc.tech/UrbanScene3D/)** (Lin et al., ECCV 2022) — large-scale urban scene dataset with high-resolution aerial images.
- **[UAVScenes](https://github.com/sijieaaa/UAVScenes)** (Wang et al., ICCV 2025) — multi-modal UAV dataset with frame-wise semantic annotations.
- **[OpenDroneMap](https://opendronemap.org/odm/datasets/)** — open-source toolkit for generating maps, point clouds, 3D models, and DEMs from drone images.
- **[ArcGIS Drone2Map](https://www.esri.com/zh-cn/arcgis/products/arcgis-reality/resources/sample-drone-datasets)** (ESRI) — create 3D products from drone imagery.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{song2026aerialmetric,
  title={AerialMetric: Benchmarking and Adapting UAV Monocular Metric Depth Estimation in the Real World},
  author={Song, Zhongqiang and Chen, Guanying and Zhang, Yuqi and Zou, Yin and Fu, Chuanyu and Yuan, Zhiyuan and Huang, Chuan and Cui, Shuguang and Cao, Xiaochun},
  booktitle={European Conference on Computer Vision},
  pages={360--380},
  year={2026},
  organization={Springer}
}
```



# License
The MIT License applies to the original AerialMetric code, MoGe2-Aerial, and benchmark tools in this repository unless otherwise specified, Please see MoGe2-Aerial+Benchmark_LICENSE.md. 
 It does not apply to datasets, imagery, model components, or other materials listed in DATA_LICENSE.md and THIRD_PARTY_LICENSES.md.

 # Website License
<a rel="license" href="http://creativecommons.org/licenses/by-sa/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by-sa/4.0/88x31.png" /></a><br />This work is licensed under a <a rel="license" href="http://creativecommons.org/licenses/by-sa/4.0/">Creative Commons Attribution-ShareAlike 4.0 International License</a>.
