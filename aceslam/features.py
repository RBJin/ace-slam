from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch.cuda.amp import autocast

from .scr_map import SceneCoordinateMap


@dataclass
class FrameFeatures:
    descriptors: torch.Tensor
    local_points: torch.Tensor
    colors_rgb: torch.Tensor


def rgb_to_ace_input(color_hwc: torch.Tensor) -> torch.Tensor:
    if color_hwc.ndim != 3 or color_hwc.shape[-1] != 3:
        raise ValueError(f"Expected HxWx3 RGB tensor, got {tuple(color_hwc.shape)}")
    color_chw = color_hwc.permute(2, 0, 1).float()
    gray = 0.2989 * color_chw[0:1] + 0.5870 * color_chw[1:2] + 0.1140 * color_chw[2:3]
    gray = (gray - 0.4) / 0.25
    return gray.unsqueeze(0)


def feature_pixel_grid(
    out_h: int,
    out_w: int,
    image_h: int,
    image_w: int,
    subsample: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    ys = (torch.arange(out_h, device=device, dtype=torch.float32) + 0.5) * subsample
    xs = (torch.arange(out_w, device=device, dtype=torch.float32) + 0.5) * subsample
    ys = ys.clamp(max=image_h - 1)
    xs = xs.clamp(max=image_w - 1)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return xx, yy


def unproject_depth_to_local_points(
    depth_hw: torch.Tensor,
    out_h: int,
    out_w: int,
    camera: dict,
    subsample: int,
    min_depth_m: float,
    max_depth_m: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    image_h, image_w = depth_hw.shape
    xx, yy = feature_pixel_grid(out_h, out_w, image_h, image_w, subsample, depth_hw.device)
    depth_y = yy.round().long().clamp(0, image_h - 1)
    depth_x = xx.round().long().clamp(0, image_w - 1)
    depth = depth_hw[depth_y, depth_x]

    x = (xx - float(camera["cx"])) / float(camera["fx"]) * depth
    y = -(yy - float(camera["cy"])) / float(camera["fy"]) * depth
    z = -depth
    local_points = torch.stack([x, y, z], dim=-1).reshape(-1, 3)
    flat_depth = depth.reshape(-1)
    valid = (
        torch.isfinite(local_points).all(dim=-1)
        & torch.isfinite(flat_depth)
        & (flat_depth >= float(min_depth_m))
    )
    if max_depth_m is not None:
        valid = valid & (flat_depth <= float(max_depth_m))
    return local_points, valid


def sample_rgb_at_features(color_hwc: torch.Tensor, out_h: int, out_w: int, subsample: int) -> torch.Tensor:
    image_h, image_w = color_hwc.shape[:2]
    xx, yy = feature_pixel_grid(out_h, out_w, image_h, image_w, subsample, color_hwc.device)
    color_y = yy.round().long().clamp(0, image_h - 1)
    color_x = xx.round().long().clamp(0, image_w - 1)
    return color_hwc[color_y, color_x].reshape(-1, 3).float().clamp(0.0, 1.0)


def extract_frame_features(
    scene_map: SceneCoordinateMap,
    color_hwc: torch.Tensor,
    depth_hw: torch.Tensor,
    camera: dict,
    min_depth_m: float,
    max_depth_m: Optional[float],
    half_precision: bool,
) -> FrameFeatures:
    ace_input = rgb_to_ace_input(color_hwc).to(color_hwc.device)
    if half_precision:
        ace_input = ace_input.half()

    with torch.no_grad(), autocast(enabled=half_precision):
        dense_features = scene_map.extract_features(ace_input)

    _, channels, out_h, out_w = dense_features.shape
    local_points, valid = unproject_depth_to_local_points(
        depth_hw,
        out_h,
        out_w,
        camera,
        scene_map.output_subsample,
        min_depth_m,
        max_depth_m,
    )
    colors_rgb = sample_rgb_at_features(color_hwc, out_h, out_w, scene_map.output_subsample)
    features = dense_features[0].permute(1, 2, 0).reshape(-1, channels)

    return FrameFeatures(
        descriptors=features[valid].contiguous(),
        local_points=local_points[valid].float().contiguous(),
        colors_rgb=colors_rgb[valid].float().contiguous(),
    )
