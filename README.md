# ACE-SLAM

This repository is a compact ACE-SLAM research implementation that stays close to the paper method while keeping the main system components visible:

- frozen ACE feature extractor `F`
- SCR implicit map `M`
- `TriMLP` / `HomMLP` scene-coordinate map heads
- RANSAC + Kabsch/Umeyama pose relocalization
- keyframe insertion and optimization window `W`
- online self-supervised mapping from RGB-D observations

The default configuration targets real-time CUDA execution: mapping uses CUDA Graphs, and RANSAC hypothesis generation and scoring use a custom Kabsch CUDA extension by default. A pure PyTorch path is also available for debugging or for machines where the CUDA extension is unavailable.

## Repository Layout

```text
aceslam/                 # Main SLAM implementation
configs/                 # Default, dataset, and scene configs
kabsch_cuda/             # Kabsch/Horn + RANSAC scoring CUDA extension
tools/                   # Dataset inspection and helper scripts
cmd.sh                   # Batch-run example; edit local paths before use
```

## Environment Setup

Linux + Conda + an NVIDIA GPU is recommended. Pure PyTorch mode does not require compiling the CUDA extension, but the default config expects CUDA.

```bash
conda create -n aceslam python=3.10
conda activate aceslam

pip install torch --index-url https://download.pytorch.org/whl/cu121

pip install numpy opencv-python pyyaml tqdm evo matplotlib ninja
```

If you use `kabsch_cuda`, PyTorch will JIT compile `kabsch_cuda/*.cu` on the first run. The machine needs a working CUDA Toolkit / `nvcc` and a C++ compiler.

If `TORCH_CUDA_ARCH_LIST` is not set, the code defaults to `8.6`. If your GPU is not an Ampere RTX 30-series GPU, set the architecture manually, for example:

```bash
export TORCH_CUDA_ARCH_LIST="8.9"  # common for RTX 40 series
# export TORCH_CUDA_ARCH_LIST="8.6"  # common for RTX 30 series
# export TORCH_CUDA_ARCH_LIST="7.5"  # common for Turing
```

You can compile-test the CUDA extension before running SLAM:

```bash
python -c "from aceslam.kabsch_cuda import load_kabsch_cuda_extension; load_kabsch_cuda_extension(verbose=True)"
```

## Required Manual Configuration

The YAML files in this repository contain local path examples from the author's machine. After cloning, you must edit them for your own environment. At minimum, check the following fields.

| Field | Required | Description |
|---|---:|---|
| `scr_map.encoder_path` | Yes | Path to the pretrained ACE encoder checkpoint, for example `ace_encoder_pretrained.pt`. This file is not included in the repository; prepare it from ACE/ACE0 or your own checkpoint source. |
| `data.input_folder` | Yes | Root folder of the current scene. Each scene YAML should point to its own dataset directory. |
| `data.output` or CLI `--output` | Recommended | Output directory. CLI `--output` overrides the YAML value. |
| `scr_map.device` | Usually | Defaults to `cuda:0`. If CUDA is unavailable, set it to `cpu` and disable CUDA Graphs and CUDA RANSAC. |
| `camera.*` | Required for new datasets | Image size, intrinsics, depth scale, distortion, and crop settings. Intrinsics must match the preprocessed image. |
| `dataset` | Required for built-in loaders | Supported values: `replica`, `tumrgbd`, `scannet`, `euroc`. |

Configs are loaded with inheritance. Scene configs typically only override the fields that differ:

```yaml
inherit_from: replica.yaml
data:
  input_folder: /path/to/Replica/office0
  output: outputs/office0/aceslam
```

`inherit_from` is first resolved relative to the current YAML file. If that path does not exist, it is resolved relative to the repository root.

## Dataset Layouts

The built-in loaders assume fixed directory layouts.

### Replica

`data.input_folder` should point to a single scene directory:

```text
/path/to/Replica/office0/
  traj.txt
  results/
    frame000000.jpg
    depth000000.png
    ...
```

Base config: `configs/Replica/replica.yaml`. Example scene config: `configs/Replica/office0.yaml`.

### TUM RGB-D

`data.input_folder` should point to a TUM RGB-D sequence directory:

```text
/path/to/rgbd_dataset_freiburg1_desk/
  rgb.txt
  depth.txt
  groundtruth.txt   # or pose.txt
  rgb/
  depth/
```

The TUM loader associates RGB, depth, and pose by timestamp, then subsamples using `data.frame_rate`. Base config: `configs/TUM_RGBD/tum.yaml`.

### ScanNet

`data.input_folder` should point to a ScanNet scene directory:

```text
/path/to/scannet/scene0169_00/
  frames/
    color/
      0.jpg
      ...
    depth/
      0.png
      ...
    pose/
      0.txt
      ...
```

Frames with non-finite ScanNet poses are skipped. For large scenes, set `scr_map.mean_global_coordinate` so the TriMLP prediction center is close to the scene center. Some scene configs include commented example values.

### EuRoC

The EuRoC config assumes you already have an externally generated RGB-D frame directory, for example from stereo or a depth network:

```text
/path/to/euroc_depth_output/
  K.txt                         # optional; overrides camera intrinsics if present
  data/
    1403636579763555584/
      left_rect.png
      depth_mm.png
      ...
```

You also need the original EuRoC MAV directory. `data.euroc_mav_folder` is used to read `cam0/sensor.yaml` and `cam1/sensor.yaml`, then convert body poses to rectified left-camera poses.

## Quick Start

Copy the closest scene YAML for your dataset, then edit `scr_map.encoder_path`, `data.input_folder`, and any required camera parameters.

Run a small smoke test first:

```bash
python -m aceslam.system \
  --config configs/Replica/office0.yaml \
  --output outputs/office0/debug \
  --max_frames 100
```

Run a full sequence:

```bash
python -m aceslam.system \
  --config configs/Replica/office0.yaml \
  --output outputs/office0/aceslam
```

Command-line arguments:

| Argument | Description |
|---|---|
| `--config` | YAML config path. Default: `configs/Replica/office0.yaml`. |
| `--output` | Output directory. If omitted, `data.output` is used. |
| `--max_frames` | Maximum number of frames to process. Use this for quick debugging. |

`cmd.sh` is a batch experiment template. Edit the scene list and YAML paths before running it.

## Pure PyTorch / CPU Debug Mode

If the CUDA extension is unavailable, or if you want to debug dataset and config issues first, edit the YAML as follows:

```yaml
scr_map:
  device: "cuda:0"      # use "cpu" if no GPU is available
  cuda_graph: false
  half_precision: false

tracking:
  ransac_backend: torch
  ransac_hypothesis_backend: torch

features:
  queue_size: 0
  cpu_queue_size: 0
  cuda_stream: false
```

Notes:

- The `torch` backend does not require compiling `kabsch_cuda`, but it is slower.
- CPU mode must disable `scr_map.cuda_graph` and set both RANSAC backends to `torch`.
- The implementation raises an error if a requested CUDA path is unavailable; it does not silently fall back.

## Output Files

Each run writes the following files to the output directory:

| File | Description |
|---|---|
| `metrics.json` | Frame count, keyframe count, ATE RMSE, mean inlier ratio, mean mapping loss, equivalent FPS, and related statistics. |
| `online_trajectory.txt` | Online estimated trajectory. Each line is a flattened `4x4` pose matrix. |
| `keyframe_trajectory.txt` | Final keyframe trajectory after relocalizing keyframes against the final map. |
| `keyframe_indices.txt` | Frame indices kept as keyframes. |
| `online_metrics.csv` | Per-frame inlier ratio and mapping loss. |
| `online_trajectory.png` | XY plot of the online trajectory aligned to ground truth. |
| `keyframe_trajectory.png` | XY plot of the keyframe trajectory aligned to ground truth. |
| `online_inlier_ratio.png` | Per-frame inlier ratio curve. |
| `mapping_loss.png` | Mapping loss curve. |

`online_trajectory.txt` and `keyframe_trajectory.txt` are not in TUM trajectory format. Each row contains 16 matrix values.

## Current Reproduction Results

The following tables summarize the Replica and TUM-RGBD results currently present under `outputs/aceslam`. The metric is `final_keyframe_ate_rmse` from each run's `metrics.json`, matching the paper evaluation based on the final-map-relocated keyframe trajectory. Values are ATE RMSE in meters; lower is better.

Detailed result files and visualization figures are available in this Google Drive folder: [ACE-SLAM results and visualizations](https://drive.google.com/drive/folders/1KJkLPoCQrsfFKfTvzAIFMNbwGwKeFnoU?usp=sharing).

`Run 0/1/2` correspond to the `0/1/2` run directories for each scene. `Mean` is the average of the three runs. `Paper ACE-SLAM` is the original ACE-SLAM (ours) result reported in `aceslam_paper/sec/4_experiments.tex`.

### Replica Static

| Sequence | Run 0 | Run 1 | Run 2 | Mean | Paper ACE-SLAM |
|---|---:|---:|---:|---:|---:|
| R0 | 0.040 | 0.051 | 0.045 | 0.046 | 0.027 |
| R1 | 0.108 | 0.272 | 0.057 | 0.146 | 0.044 |
| R2 | 0.113 | 0.143 | 0.100 | 0.119 | 0.034 |
| O0 | 0.031 | 0.031 | 0.029 | 0.030 | 0.030 |
| O1 | 0.049 | 0.120 | 0.187 | 0.118 | 0.044 |
| O2 | 0.080 | 0.072 | 0.063 | 0.071 | 0.049 |
| O3 | 0.077 | 0.096 | 0.067 | 0.080 | 0.043 |
| O4 | 0.188 | 0.106 | 0.220 | 0.171 | 0.039 |
| Mean | - | - | - | 0.098 | 0.039 |

### TUM-RGBD Static

| Sequence | Run 0 | Run 1 | Run 2 | Mean | Paper ACE-SLAM |
|---|---:|---:|---:|---:|---:|
| fr1/desk | 0.053 | 0.071 | 0.080 | 0.068 | 0.083 |
| fr2/xyz | 0.017 | 0.016 | 0.018 | 0.017 | 0.016 |
| fr3/office | 0.774 | 0.431 | 0.520 | 0.575 | 0.082 |
| Mean | - | - | - | 0.220 | 0.060 |

### TUM-RGBD Dynamic

| Sequence | Run 0 | Run 1 | Run 2 | Mean | Paper ACE-SLAM |
|---|---:|---:|---:|---:|---:|
| fr3/s/xyz | 0.059 | 0.059 | 0.060 | 0.060 | 0.037 |
| fr3/s/rpy | 1.097 | 1.097 | 1.097 | 1.097 | 0.119 |
| fr3/s/static | 0.011 | 0.011 | 0.011 | 0.011 | 0.007 |
| fr3/s/half | 0.090 | 0.090 | 0.090 | 0.090 | 0.049 |
| fr3/w/xyz | 0.115 | 0.117 | 0.115 | 0.116 | 0.072 |
| fr3/w/rpy | 2.279 | 2.279 | 2.279 | 2.279 | 0.253 |
| fr3/w/static | 0.027 | 0.027 | 0.027 | 0.027 | 0.012 |
| Mean | - | - | - | 0.526 | 0.078 |

`outputs/aceslam/tumrgbd` does not currently contain three runs for `freiburg3_walking_halfsphere`, so the dynamic mean above does not include the paper's `fr3/w/half` sequence.

## Main Configuration Fields

The core experimental parameters from the paper are summarized in `aceslam_paper/supp.md`. The fields below are the ones most commonly edited in this repository, including additional engineering parameters introduced by this implementation.

### Global And Camera

| Field | Default | Description |
|---|---:|---|
| `scale` | `1` | Uniform scale applied to depth and ground-truth translation. Usually keep this at `1`. |
| `seed` | `1` | Random seed for sampling, RANSAC hypotheses, and old-keyframe window sampling. |
| `dataset` | `replica` | Dataset loader selection. |
| `frame_rate_hz` | `30.0` | Used to convert keyframe insertion time intervals into frame counts. |
| `camera.H/W` | dataset-specific | Original image size, or the image size before `crop_size`. |
| `camera.fx/fy/cx/cy` | dataset-specific | Camera intrinsics. If `crop_size` / `crop_edge` is set, the code adjusts intrinsics accordingly. |
| `camera.png_depth_scale` | dataset-specific | Divisor used to convert depth PNG values to meters. Common values: TUM `5000`, ScanNet `1000`. |
| `camera.crop_size` | optional | Resize target `[H, W]` before feature extraction and depth unprojection. |
| `camera.crop_edge` | `0` | Number of pixels cropped from each image border after resize. |
| `camera.distortion` | optional | OpenCV distortion coefficients. If present, color images are first undistorted with `cv2.undistort`. |

### SCR Map

| Field | Default | Description |
|---|---:|---|
| `scr_map.encoder_path` | local example path | ACE encoder checkpoint. You must replace this after cloning. |
| `scr_map.device` | `cuda:0` | Device for the model, features, RANSAC, and mapping. |
| `scr_map.type` | `trimlp` | Map-head type: `trimlp` or `hommlp`. |
| `scr_map.hidden_dim` | `256` | MLP hidden width. The ScanNet base config uses `512`. |
| `scr_map.hidden_layers` | `3` | Number of MLP hidden layers. |
| `scr_map.batch_size` | `8192` | Number of sampled features per mapping batch. |
| `scr_map.bootstrap_batches` | `200` | Number of optimization batches used to initialize the map from the first frame. |
| `scr_map.mapping_batches` | `5` | Number of optimization batches after each processed frame. |
| `scr_map.feature_noise_std` | `0.01` | Standard deviation of Gaussian noise added to descriptors during map-head training. |
| `scr_map.learning_rate` | `0.01` | AdamW learning rate. |
| `scr_map.weight_decay` | `0.01` | AdamW weight decay. |
| `scr_map.trimlp_grid_resolution` | `[6, 6, 3]` | TriMLP triplane voting-grid resolution. |
| `scr_map.trimlp_grid_bounds_m` | `[8, 8, 8]` | TriMLP coordinate prediction range in meters. Increase this for larger scenes. |
| `scr_map.mean_global_coordinate` | `[0, 0, 0]` | Center offset for map predictions. For large scenes or ScanNet, set this near the scene center. |

### Tracking / RANSAC

| Field | Default | Description |
|---|---:|---|
| `tracking.inlier_threshold_m` | `0.1` | RANSAC inlier distance threshold in meters. |
| `tracking.tracking_failure_threshold` | `0` | Frames with inlier ratio below this value are marked tracking-invalid. The default `0` accepts any successful RANSAC result. |
| `tracking.ransac_hypotheses` | `500` | Number of pose hypotheses sampled by RANSAC per frame. |
| `tracking.track_samples` | `8192` | Maximum number of features sampled per frame for tracking. |
| `tracking.ransac_hypothesis_backend` | `kabsch_cuda` | Backend used to generate each RANSAC Kabsch/Horn pose hypothesis. |
| `tracking.ransac_backend` | `kabsch_cuda` | Backend used to score all RANSAC hypotheses by inlier count. |
| `tracking.ransac_score_chunk` | `500` | Used only with `ransac_backend: torch`; controls scoring chunk size to limit memory usage. |

`ransac_hypothesis_backend` and `ransac_backend` can be configured independently:

| Combination | Description |
|---|---|
| `kabsch_cuda` / `kabsch_cuda` | Default fastest path. Both hypothesis generation and scoring use the custom CUDA extension. Requires CUDA, `nvcc`, and a working PyTorch extension build environment. |
| `torch` / `torch` | Pure PyTorch. More portable and easier to debug; no extension compilation required, but usually slower. |
| `kabsch_cuda` / `torch` | CUDA extension for pose hypotheses, PyTorch chunked scoring. Useful for isolating CUDA scoring issues. |
| `torch` / `kabsch_cuda` | PyTorch SVD for pose hypotheses, CUDA extension for scoring. Useful for comparing Kabsch numerical behavior. |

Kabsch CUDA parameters:

| Field | Default | Description |
|---|---:|---|
| `tracking.ransac_kabsch_cuda_sweeps` | `8` | Number of Horn/Kabsch CUDA iteration sweeps. Larger values are usually more stable but slower. |
| `tracking.ransac_kabsch_cuda_area_eps` | `1.0e-10` | Degeneracy threshold for three-point samples. Very small triangles are rejected as invalid hypotheses. |

### Keyframing

| Field | Default | Description |
|---|---:|---|
| `keyframing.window_frames` | `30` | Maximum total number of frames in each mapping optimization window. |
| `keyframing.newest_keyframes` | `5` | Number of newest keyframes prioritized in the window. |
| `keyframing.old_keyframes` | `25` | Maximum number of old keyframes sampled from the historical keyframe pool. |
| `keyframing.min_insert_interval_sec` | `1.0` | Time-based keyframe insertion interval. The code multiplies this by `frame_rate_hz` to get frame count. |
| `keyframing.insertion_inlier_threshold` | `0.2` | Quality-triggered keyframe insertion when the current frame's inlier ratio is below this value. |
| `keyframing.feature_sampling_beta` | `1.0` | Weighting strength for low-inlier-ratio frames during mapping sampling. Larger values focus more on frames with poor tracking. |
| `keyframing.quality_min_insert_interval_sec` | `0.5` | Reserved config field. The current main loop does not use this interval; quality insertion directly uses `insertion_inlier_threshold`. |

### Features / Data Preprocessing

| Field | Default | Description |
|---|---:|---|
| `features.min_depth_m` | `0.1` | Points closer than this depth are filtered out. |
| `features.max_depth_m` | optional | Points farther than this depth are filtered out. Disabled by default. |
| `features.queue_size` | `2` | GPU feature prefetch queue size. Set to `0` to disable asynchronous feature prefetching. |
| `features.cpu_queue_size` | `4` | CPU image loading / preprocessing queue size. Only active when `queue_size > 0`. |
| `features.cuda_stream` | `true` | Whether to extract features on a separate CUDA stream. |
| `features.cuda_stream_priority` | `low` | Feature CUDA stream priority: `low` or `high`. |
| `data.fast_preprocess` | `true` | Use OpenCV / NumPy for resize, crop, and RGB conversion. If `false`, use the torch interpolation path. |
| `data.parallel_image_read` | `true` | Read color/depth images in parallel using a thread pool. Usually helpful when I/O is slow. |

### CUDA Graph / Mixed Precision

| Field | Default | Description |
|---|---:|---|
| `scr_map.cuda_graph` | `true` | Capture the full mapping step: `zero_grad -> forward -> loss -> backward -> optimizer step`. This reduces Python and launch overhead and requires CUDA. |
| `scr_map.cuda_graph_warmup` | `3` | Number of warmup iterations before graph capture. |
| `scr_map.half_precision` | `true` | Use AMP half precision for feature extraction and map-head training on CUDA. Automatically disabled on CPU. |

`scr_map.cuda_graph: true` requires:

- `scr_map.device` to be a CUDA device;
- PyTorch support for `AdamW(capturable=True)`;
- stable mapping batch shapes, which this implementation enforces through the fixed `scr_map.batch_size`.

## Citation

If you use this repository for experiments, please cite the original ACE / ACE-SLAM works.
