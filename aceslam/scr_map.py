import logging
import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_logger = logging.getLogger(__name__)


class ACEFeatureExtractor(nn.Module):
    OUTPUT_SUBSAMPLE = 8

    def __init__(self, out_channels: int = 512):
        super().__init__()
        self.out_channels = int(out_channels)

        self.conv1 = nn.Conv2d(1, 32, 3, 1, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 2, 1)
        self.conv3 = nn.Conv2d(64, 128, 3, 2, 1)
        self.conv4 = nn.Conv2d(128, 256, 3, 2, 1)

        self.res1_conv1 = nn.Conv2d(256, 256, 3, 1, 1)
        self.res1_conv2 = nn.Conv2d(256, 256, 1, 1, 0)
        self.res1_conv3 = nn.Conv2d(256, 256, 3, 1, 1)

        self.res2_conv1 = nn.Conv2d(256, 512, 3, 1, 1)
        self.res2_conv2 = nn.Conv2d(512, 512, 1, 1, 0)
        self.res2_conv3 = nn.Conv2d(512, self.out_channels, 3, 1, 1)
        self.res2_skip = nn.Conv2d(256, self.out_channels, 1, 1, 0)

    def forward(self, image_gray_normalized: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(image_gray_normalized))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        residual = F.relu(self.conv4(x))

        x = F.relu(self.res1_conv1(residual))
        x = F.relu(self.res1_conv2(x))
        x = F.relu(self.res1_conv3(x))
        residual = residual + x

        x = F.relu(self.res2_conv1(residual))
        x = F.relu(self.res2_conv2(x))
        x = F.relu(self.res2_conv3(x))
        return self.res2_skip(residual) + x


class HomMLPMapHead(nn.Module):
    def __init__(
        self,
        mean_global_coordinate: torch.Tensor,
        feature_dim: int = 512,
        hidden_dim: int = 256,
        hidden_layers: int = 3,
        homogeneous_min_scale: float = 0.01,
        homogeneous_max_scale: float = 4.0,
    ):
        super().__init__()
        layers = []
        current_dim = int(feature_dim)
        for _ in range(int(hidden_layers)):
            layers.append(nn.Linear(current_dim, int(hidden_dim)))
            layers.append(nn.LeakyReLU(inplace=True))
            current_dim = int(hidden_dim)
        layers.append(nn.Linear(current_dim, 4))
        self.net = nn.Sequential(*layers)

        self.h_beta_value = math.log(2) / (1.0 - (1.0 / homogeneous_max_scale))
        self.min_inv_scale_value = 1.0 / homogeneous_min_scale
        self.register_buffer("max_inv_scale", torch.tensor([1.0 / homogeneous_max_scale]))
        self.register_buffer("mean_global_coordinate", mean_global_coordinate.clone().detach().view(1, 3))

    def forward(self, descriptors: torch.Tensor) -> torch.Tensor:
        sc_h = self.net(descriptors)
        h = F.softplus(sc_h[:, 3:4], beta=self.h_beta_value) + self.max_inv_scale
        h = h.clamp(max=self.min_inv_scale_value)
        return sc_h[:, :3] / h + self.mean_global_coordinate.to(sc_h)


class TriMLPMapHead(nn.Module):
    def __init__(
        self,
        mean_global_coordinate: torch.Tensor,
        feature_dim: int = 512,
        hidden_dim: int = 256,
        hidden_layers: int = 3,
        grid_resolution: Tuple[int, int, int] = (6, 6, 3),
        grid_bounds_m: Tuple[float, float, float] = (8.0, 8.0, 8.0),
    ):
        super().__init__()
        self.grid_resolution = tuple(int(v) for v in grid_resolution)
        self.grid_bounds_m = tuple(float(v) for v in grid_bounds_m)
        rx, ry, rz = self.grid_resolution
        if min(rx, ry, rz) <= 0:
            raise ValueError(f"TriMLP grid resolution must be positive: {self.grid_resolution}")

        self.xy_bins = rx * ry
        self.xz_bins = rx * rz
        self.yz_bins = ry * rz
        output_dim = self.xy_bins + self.xz_bins + self.yz_bins

        layers = []
        current_dim = int(feature_dim)
        for _ in range(int(hidden_layers)):
            layers.append(nn.Linear(current_dim, int(hidden_dim)))
            layers.append(nn.LeakyReLU(inplace=True))
            current_dim = int(hidden_dim)
        layers.append(nn.Linear(current_dim, output_dim))
        self.net = nn.Sequential(*layers)

        bx, by, bz = self.grid_bounds_m
        xs = torch.linspace(-0.5 * bx, 0.5 * bx, rx)
        ys = torch.linspace(-0.5 * by, 0.5 * by, ry)
        zs = torch.linspace(-0.5 * bz, 0.5 * bz, rz)

        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        zz_xz, xx_xz = torch.meshgrid(zs, xs, indexing="ij")
        zz_yz, yy_yz = torch.meshgrid(zs, ys, indexing="ij")
        self.register_buffer("basis_B_xy", torch.stack([xx, yy], dim=-1).reshape(-1, 2).float())
        self.register_buffer("basis_B_xz", torch.stack([xx_xz, zz_xz], dim=-1).reshape(-1, 2).float())
        self.register_buffer("basis_B_yz", torch.stack([yy_yz, zz_yz], dim=-1).reshape(-1, 2).float())
        self.register_buffer("mean_global_coordinate", mean_global_coordinate.clone().detach().view(1, 3).float())

    def forward(self, descriptors: torch.Tensor) -> torch.Tensor:
        logits = self.net(descriptors)
        logits_xy, logits_xz, logits_yz = torch.split(
            logits,
            [self.xy_bins, self.xz_bins, self.yz_bins],
            dim=-1,
        )
        votes_xy = F.softmax(logits_xy.float(), dim=-1)
        votes_xz = F.softmax(logits_xz.float(), dim=-1)
        votes_yz = F.softmax(logits_yz.float(), dim=-1)

        xy = votes_xy @ self.basis_B_xy
        xz = votes_xz @ self.basis_B_xz
        yz = votes_yz @ self.basis_B_yz
        global_coordinates = torch.stack(
            [
                0.5 * (xy[:, 0] + xz[:, 0]),
                0.5 * (xy[:, 1] + yz[:, 0]),
                0.5 * (xz[:, 1] + yz[:, 1]),
            ],
            dim=-1,
        )
        return global_coordinates + self.mean_global_coordinate


class SceneCoordinateMap(nn.Module):
    def __init__(self, feature_extractor: ACEFeatureExtractor, map_head: nn.Module):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.map_head = map_head

    @classmethod
    def from_pretrained_ace_encoder(cls, encoder_path: str, map_cfg: dict):
        state = torch.load(encoder_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if any(key.startswith("encoder.") for key in state.keys()):
            state = {
                key.removeprefix("encoder."): value
                for key, value in state.items()
                if key.startswith("encoder.")
            }

        feature_dim = int(state["res2_conv3.weight"].shape[0])
        feature_extractor = ACEFeatureExtractor(out_channels=feature_dim)
        feature_extractor.load_state_dict(state)

        mean_values = map_cfg.get("mean_global_coordinate", [0.0, 0.0, 0.0])
        mean = torch.as_tensor(mean_values, dtype=torch.float32)
        if mean.numel() != 3:
            raise ValueError(f"scr_map.mean_global_coordinate must contain 3 values, got {mean_values!r}")
        mean = mean.view(3)
        map_type = str(map_cfg.get("type", "trimlp")).lower()
        if map_type == "trimlp":
            map_head = TriMLPMapHead(
                mean,
                feature_dim=feature_dim,
                hidden_dim=int(map_cfg.get("hidden_dim", 256)),
                hidden_layers=int(map_cfg.get("hidden_layers", 3)),
                grid_resolution=tuple(map_cfg.get("trimlp_grid_resolution", [6, 6, 3])),
                grid_bounds_m=tuple(map_cfg.get("trimlp_grid_bounds_m", [8.0, 8.0, 8.0])),
            )
        elif map_type == "hommlp":
            map_head = HomMLPMapHead(
                mean,
                feature_dim=feature_dim,
                hidden_dim=int(map_cfg.get("hidden_dim", 256)),
                hidden_layers=int(map_cfg.get("hidden_layers", 3)),
            )
        else:
            raise ValueError(f"Unknown SCR map type: {map_type!r}")

        _logger.info("Loaded ACE feature extractor F from %s", encoder_path)
        _logger.info("SCR map mean_global_coordinate: %s", mean.tolist())
        return cls(feature_extractor, map_head)

    @property
    def output_subsample(self) -> int:
        return self.feature_extractor.OUTPUT_SUBSAMPLE

    def extract_features(self, ace_input: torch.Tensor) -> torch.Tensor:
        return self.feature_extractor(ace_input)

    def regress_global_coordinates(self, descriptors: torch.Tensor) -> torch.Tensor:
        if descriptors.ndim == 4:
            batch, channels, height, width = descriptors.shape
            flat = descriptors.permute(0, 2, 3, 1).reshape(-1, channels)
            coords = self.map_head(flat)
            return coords.reshape(batch, height, width, 3).permute(0, 3, 1, 2).contiguous()
        if descriptors.ndim != 2:
            raise ValueError(f"Expected NxC or BxCxHxW features, got {tuple(descriptors.shape)}")
        return self.map_head(descriptors)

    def forward(self, ace_input: torch.Tensor) -> torch.Tensor:
        return self.regress_global_coordinates(self.extract_features(ace_input))
