import argparse
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from .config import load_config
from .dataset import apply_dataset_camera_overrides, get_rgbd_stream
from .feature_prefetcher import FeaturePrefetcher
from .features import FrameFeatures, extract_frame_features
from .geometry import (
    estimate_poses_with_ransac_batched,
    estimate_pose_with_ransac,
    transform_local_to_global,
)
from .kabsch_cuda import load_kabsch_cuda_extension
from .mapping_graph import MappingGraphRunner
from .results import save_results
from .scr_map import SceneCoordinateMap


@dataclass
class FrameState:
    t: int
    dataset_index: int
    features: Optional[FrameFeatures]
    pose: torch.Tensor
    ground_truth_pose: torch.Tensor
    inlier_ratio: float = 0.0
    inlier_count: int = 0
    tracking_valid: bool = True
    ready_event: Optional[torch.cuda.Event] = None


class ACESLAMSystem:
    def __init__(self, cfg: Dict[str, Any], args: argparse.Namespace):
        self.cfg = cfg
        self.args = args
        self.device = torch.device(cfg["scr_map"].get("device", "cuda:0"))
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device requested ({self.device}) but torch.cuda.is_available() is False.")

        self.output_dir = args.output or cfg["data"].get("output", "output/aceslam")
        os.makedirs(self.output_dir, exist_ok=True)

        self.seed = int(cfg.get("seed", 1))
        self.configure_randomness(self.seed)

        apply_dataset_camera_overrides(cfg)
        self.scale = float(cfg.get("scale", 1.0))
        self.camera = self._camera_after_preprocessing(cfg["camera"])
        self.map_cfg = cfg["scr_map"]
        self.tracking_cfg = cfg["tracking"]
        self.keyframe_cfg = cfg["keyframing"]
        self.feature_cfg = cfg["features"]
        self.debug_frames = bool(self.tracking_cfg.get("debug_frames", False))
        self.frame_debug_rows: List[Dict[str, Any]] = []
        self.half_precision = bool(self.map_cfg.get("half_precision", False) and self.device.type == "cuda")
        self.mapping_cuda_graph = bool(self.map_cfg.get("cuda_graph", True))
        self.mapping_cuda_graph_warmup = int(self.map_cfg.get("cuda_graph_warmup", 3))
        if self.mapping_cuda_graph and self.device.type != "cuda":
            raise RuntimeError("scr_map.cuda_graph=true requires a CUDA device. Set scr_map.cuda_graph=false to use torch mode.")

        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(self.seed)
        self.cpu_generator = torch.Generator()
        self.cpu_generator.manual_seed(self.seed)

        encoder_path = self.map_cfg.get("encoder_path")
        if not encoder_path:
            raise ValueError("Set scr_map.encoder_path in the config.")
        self.scene_map = SceneCoordinateMap.from_pretrained_ace_encoder(encoder_path, self.map_cfg).to(self.device)
        self.scene_map.feature_extractor.eval()
        self.scene_map.feature_extractor.requires_grad_(False)
        self.scene_map.map_head.train()

        self.optimizer = self.create_optimizer()
        self.scaler = GradScaler(enabled=self.half_precision)
        self.mapping_graph_runner = MappingGraphRunner(
            self.scene_map,
            self.optimizer,
            self.device,
            self.half_precision,
            self.mapping_cuda_graph,
            self.mapping_cuda_graph_warmup,
        )

        self.rgbd_stream = get_rgbd_stream(cfg, self.scale, self.device)
        self.num_frames = len(self.rgbd_stream)
        self.max_frames = self.num_frames if args.max_frames is None else min(int(args.max_frames), self.num_frames)
        self.kabsch_cuda_ext = None
        ransac_backend = str(self.tracking_cfg.get("ransac_backend", "kabsch_cuda")).lower()
        ransac_hypothesis_backend = str(self.tracking_cfg.get("ransac_hypothesis_backend", "kabsch_cuda")).lower()
        if "kabsch_cuda" in {ransac_backend, ransac_hypothesis_backend}:
            if self.device.type != "cuda":
                raise RuntimeError(
                    "tracking.ransac_backend='kabsch_cuda' and "
                    "tracking.ransac_hypothesis_backend='kabsch_cuda' require CUDA."
                )
            self.kabsch_cuda_ext = load_kabsch_cuda_extension()

        self.feature_prefetcher = FeaturePrefetcher(
            feature_cfg=self.feature_cfg,
            device=self.device,
            rgbd_stream=self.rgbd_stream,
            max_frames=self.max_frames,
            load_observation=self.load_observation,
            load_observation_from_tensors=self.load_observation_from_tensors,
        )

    def configure_randomness(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def create_optimizer(self):
        kwargs = {
            "lr": float(self.map_cfg.get("learning_rate", 1.0e-2)),
            "weight_decay": float(self.map_cfg.get("weight_decay", 1.0e-2)),
        }
        if self.mapping_cuda_graph:
            try:
                return torch.optim.AdamW(self.scene_map.map_head.parameters(), capturable=True, **kwargs)
            except TypeError as exc:
                raise RuntimeError("scr_map.cuda_graph=true requires torch.optim.AdamW(capturable=True).") from exc
            except RuntimeError as exc:
                raise RuntimeError("Failed to create capturable AdamW for full mapping CUDA Graph.") from exc
        return torch.optim.AdamW(self.scene_map.map_head.parameters(), **kwargs)

    def _camera_after_preprocessing(self, camera_cfg: Dict[str, Any]) -> Dict[str, float]:
        camera = dict(camera_cfg)
        height = int(camera["H"])
        width = int(camera["W"])
        if "crop_size" in camera:
            crop_h, crop_w = map(int, camera["crop_size"])
            sx = crop_w / width
            sy = crop_h / height
            camera["fx"] = float(camera["fx"]) * sx
            camera["fy"] = float(camera["fy"]) * sy
            camera["cx"] = float(camera["cx"]) * sx
            camera["cy"] = float(camera["cy"]) * sy
            camera["W"] = crop_w
            camera["H"] = crop_h
            width, height = crop_w, crop_h
        edge = int(camera.get("crop_edge", 0))
        if edge > 0:
            camera["H"] = height - 2 * edge
            camera["W"] = width - 2 * edge
            camera["cx"] = float(camera["cx"]) - edge
            camera["cy"] = float(camera["cy"]) - edge
        return camera

    def load_observation(self, t: int) -> FrameState:
        dataset_index, color, depth, gt_pose = self.rgbd_stream[t]
        return self.load_observation_from_tensors(t, dataset_index, color, depth, gt_pose, non_blocking=False)

    def load_observation_from_tensors(
        self,
        t: int,
        dataset_index: int,
        color: torch.Tensor,
        depth: torch.Tensor,
        gt_pose: torch.Tensor,
        non_blocking: bool = True,
    ) -> FrameState:
        color = color.to(self.device, non_blocking=non_blocking)
        depth = depth.to(self.device, non_blocking=non_blocking)
        gt_pose = gt_pose.to(self.device, non_blocking=non_blocking)
        features = extract_frame_features(
            self.scene_map,
            color,
            depth,
            self.camera,
            min_depth_m=float(self.feature_cfg.get("min_depth_m", 0.1)),
            max_depth_m=(
                float(self.feature_cfg["max_depth_m"]) if self.feature_cfg.get("max_depth_m") is not None else None
            ),
            half_precision=self.half_precision,
        )
        return FrameState(
            t=int(t),
            dataset_index=int(dataset_index),
            features=features,
            pose=torch.eye(4, device=self.device),
            ground_truth_pose=gt_pose.float(),
        )

    def start_feature_queue(self, start_t: int = 0) -> None:
        self.feature_prefetcher.start(start_t)

    def stop_feature_queue(self) -> None:
        self.feature_prefetcher.stop()

    def get_observation(self, t: int) -> FrameState:
        return self.feature_prefetcher.get_observation(t)

    def sample_features(self, frame: FrameState, sample_count: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if frame.features is None:
            raise RuntimeError(f"Frame {frame.t} features were released.")
        descriptors = frame.features.descriptors
        local_points = frame.features.local_points
        total = int(descriptors.shape[0])
        sample_count = min(int(sample_count), total)
        if sample_count >= total or (sample_count / max(1, total)) > 0.95:
            return descriptors[:sample_count], local_points[:sample_count]
        indices = torch.randperm(total, device=self.device, generator=self.generator)[:sample_count]
        return descriptors[indices], local_points[indices]

    def predict_scene_points(self, descriptors: torch.Tensor) -> torch.Tensor:
        self.scene_map.map_head.eval()
        with torch.no_grad(), autocast(enabled=self.half_precision):
            scene_points = self.scene_map.regress_global_coordinates(descriptors)
        return scene_points.float()

    def run_full_mapping_graph(self, sample_features: torch.Tensor, sample_targets: torch.Tensor) -> float:
        return self.mapping_graph_runner.run_full_graph(sample_features, sample_targets)

    def estimate_pose(self, frame: FrameState) -> Tuple[Optional[torch.Tensor], float, int]:
        descriptors, local_points = self.sample_features(
            frame,
            int(self.tracking_cfg.get("track_samples", 8192)),
        )
        if int(descriptors.shape[0]) < 3:
            return None, 0.0, 0

        scene_points = self.predict_scene_points(descriptors)
        pose, inlier_ratio, inlier_count = estimate_pose_with_ransac(
            local_points.float(),
            scene_points,
            int(self.tracking_cfg.get("ransac_hypotheses", 500)),
            float(self.tracking_cfg.get("inlier_threshold_m", 0.1)),
            self.generator,
            ransac_backend=str(self.tracking_cfg.get("ransac_backend", "kabsch_cuda")),
            hypothesis_backend=str(self.tracking_cfg.get("ransac_hypothesis_backend", "kabsch_cuda")),
            kabsch_cuda_ext=self.kabsch_cuda_ext,
            kabsch_cuda_sweeps=int(self.tracking_cfg.get("ransac_kabsch_cuda_sweeps", 8)),
            kabsch_cuda_area_eps=float(self.tracking_cfg.get("ransac_kabsch_cuda_area_eps", 1.0e-10)),
            score_chunk=int(self.tracking_cfg.get("ransac_score_chunk", 64)),
        )
        if pose is None or not torch.isfinite(pose).all():
            return None, 0.0, 0
        return pose.detach().float(), float(inlier_ratio), int(inlier_count)

    def estimate_poses_batched(
        self,
        frames: List[FrameState],
    ) -> List[Tuple[Optional[torch.Tensor], float, int]]:
        if not frames:
            return []
        if any(frame.features is None for frame in frames):
            missing = [int(frame.t) for frame in frames if frame.features is None]
            raise RuntimeError(f"Cannot estimate poses for frames with released features: {missing}.")
        min_features = min(int(frame.features.descriptors.shape[0]) for frame in frames)
        sample_count = min(int(self.tracking_cfg.get("track_samples", 8192)), min_features)
        assert sample_count >= 3, "At least 3 features are required for pose estimation."

        feature_batches = []
        local_batches = []
        for frame in frames:
            descriptors, local_points = self.sample_features(frame, sample_count)
            feature_batches.append(descriptors)
            local_batches.append(local_points)

        batch_features = torch.stack(feature_batches, dim=0)
        batch_local_points = torch.stack(local_batches, dim=0).float()
        flat_features = batch_features.reshape(-1, batch_features.shape[-1])
        flat_scene_points = self.predict_scene_points(flat_features)
        batch_scene_points = flat_scene_points.reshape(len(frames), sample_count, 3)

        poses, ratios, counts = estimate_poses_with_ransac_batched(
            batch_local_points,
            batch_scene_points,
            int(self.tracking_cfg.get("ransac_hypotheses", 500)),
            float(self.tracking_cfg.get("inlier_threshold_m", 0.1)),
            self.generator,
            ransac_backend=str(self.tracking_cfg.get("ransac_backend", "kabsch_cuda")),
            hypothesis_backend=str(self.tracking_cfg.get("ransac_hypothesis_backend", "kabsch_cuda")),
            kabsch_cuda_ext=self.kabsch_cuda_ext,
            kabsch_cuda_sweeps=int(self.tracking_cfg.get("ransac_kabsch_cuda_sweeps", 8)),
            kabsch_cuda_area_eps=float(self.tracking_cfg.get("ransac_kabsch_cuda_area_eps", 1.0e-10)),
            score_chunk=int(self.tracking_cfg.get("ransac_score_chunk", 64)),
        )
        results = []
        for pose, ratio, count in zip(poses, ratios, counts):
            inlier_count = int(count.item())
            if inlier_count < 0 or not torch.isfinite(pose).all():
                results.append((None, 0.0, 0))
            else:
                results.append((pose.float().detach(), float(ratio.item()), inlier_count))
        return results

    def relocalize_frame(self, frame: FrameState) -> bool:
        pose, inlier_ratio, inlier_count = self.estimate_pose(frame)
        if pose is None:
            frame.inlier_ratio = 0.0
            frame.inlier_count = 0
            frame.tracking_valid = False
            return False
        frame.pose = pose
        frame.inlier_ratio = inlier_ratio
        frame.inlier_count = inlier_count
        frame.tracking_valid = self.is_tracking_usable(inlier_ratio)
        return frame.tracking_valid

    def relocalize_window_batched(
        self,
        frames: List[FrameState],
    ):
        results = self.estimate_poses_batched(frames)
        latest_t = int(frames[0].t) if frames else -1
        for frame, (pose, inlier_ratio, inlier_count) in zip(frames, results):
            previous_pose = frame.pose.detach().float()
            previous_inlier_ratio = float(frame.inlier_ratio)
            previous_inlier_count = int(frame.inlier_count)
            previous_tracking_valid = bool(frame.tracking_valid)
            if pose is None:
                raise KeyError(f"Frame {frame.t}: Pose estimation failed.")
            frame.pose = pose
            frame.inlier_ratio = inlier_ratio
            frame.inlier_count = inlier_count
            frame.tracking_valid = self.is_tracking_usable(inlier_ratio)
            if not frame.tracking_valid and int(frame.t) != latest_t and previous_tracking_valid:
                frame.pose = previous_pose
                frame.inlier_ratio = previous_inlier_ratio
                frame.inlier_count = previous_inlier_count
                frame.tracking_valid = True

    def is_tracking_usable(self, inlier_ratio: float) -> bool:
        failure_threshold = float(self.tracking_cfg.get("tracking_failure_threshold", 0.0))
        return float(inlier_ratio) >= failure_threshold

    def mark_tracking_invalid(self, frame: FrameState, fallback_pose: torch.Tensor) -> None:
        frame.pose = fallback_pose.detach().clone()
        frame.inlier_ratio = 0.0
        frame.inlier_count = 0
        frame.tracking_valid = False

    def should_insert_keyframe(self, frame: FrameState, keyframes: List[FrameState]) -> bool:
        if not frame.tracking_valid:
            return False
        if not keyframes:
            return True
        frame_rate = max(1.0e-6, float(self.cfg.get("frame_rate_hz", 30.0)))
        min_sec = float(self.keyframe_cfg.get("min_insert_interval_sec", 1.0))
        min_interval = max(1, int(round(min_sec * frame_rate)))
        frames_since_last = int(frame.t) - int(keyframes[-1].t)
        due_by_time = frames_since_last >= min_interval
        due_by_quality = frame.inlier_ratio < float(self.keyframe_cfg.get("insertion_inlier_threshold", 0.2))
        # quality_min_sec = float(self.keyframe_cfg.get("quality_min_insert_interval_sec", min_sec))
        # quality_min_interval = max(1, int(round(quality_min_sec * frame_rate)))
        # due_by_quality = (
        #     frames_since_last >= quality_min_interval
        #     and frame.inlier_ratio < float(self.keyframe_cfg.get("insertion_inlier_threshold", 0.2))
        # )
        return due_by_time or due_by_quality

    def sample_optimization_window(
        self,
        latest_frame: FrameState,
        keyframes: List[FrameState],
    ) -> List[FrameState]:
        window_size = max(1, int(self.keyframe_cfg.get("window_frames", 30)))
        newest_count = min(window_size, max(1, int(self.keyframe_cfg.get("newest_keyframes", 5))))
        old_count = min(max(0, int(self.keyframe_cfg.get("old_keyframes", 25))), max(0, window_size - newest_count))

        selected = [latest_frame]
        selected_ids = {int(latest_frame.t)}
        for frame in reversed(keyframes):
            if len(selected) >= newest_count:
                break
            if int(frame.t) not in selected_ids:
                selected.append(frame)
                selected_ids.add(int(frame.t))

        old_pool = [frame for frame in keyframes if int(frame.t) not in selected_ids]
        if old_count <= 0 or not old_pool:
            return selected

        count = min(old_count, len(old_pool), max(0, window_size - len(selected)))
        if count <= 0:
            return selected
        weights = torch.tensor(
            [1.0 / max(1, len(old_pool)) + max(0.0, 1.0 - float(frame.inlier_ratio)) for frame in old_pool],
            dtype=torch.float32,
        )
        weights = weights / weights.sum()
        picks = torch.multinomial(weights, count, replacement=False, generator=self.cpu_generator)
        selected.extend(old_pool[int(idx)] for idx in picks.tolist())
        return selected

    def build_mapping_pool(self, window_frames: List[FrameState]):
        window_frames = [frame for frame in window_frames if frame.tracking_valid and frame.features is not None]
        total_features = sum(int(frame.features.descriptors.shape[0]) for frame in window_frames)
        if total_features <= 0:
            raise RuntimeError("No features in optimization window W.")

        beta = float(self.keyframe_cfg.get("feature_sampling_beta", 1.0))
        uniform_weight = 1.0 / float(total_features)
        all_features = []
        all_targets = []
        all_weights = []
        for frame in window_frames:
            features = frame.features.descriptors
            local_points = frame.features.local_points
            targets = transform_local_to_global(frame.pose, local_points).detach().contiguous()
            feature_weight = uniform_weight + beta * (1.0 - float(frame.inlier_ratio))
            weights = torch.full((features.shape[0],), feature_weight, device=self.device, dtype=torch.float32)
            all_features.append(features.contiguous())
            all_targets.append(targets)
            all_weights.append(weights)

        feature_pool = torch.cat(all_features, dim=0)
        target_pool = torch.cat(all_targets, dim=0)
        sampling_weights = torch.cat(all_weights, dim=0)
        sampling_weights = sampling_weights / sampling_weights.sum()
        return feature_pool, target_pool, sampling_weights

    def optimize_scene_map(self, window_frames: List[FrameState], num_batches: int) -> float:
        feature_pool, target_pool, sampling_weights = self.build_mapping_pool(window_frames)
        self.scene_map.map_head.train()
        loss_sum = 0.0
        batch_size = int(self.map_cfg.get("batch_size", 8192))
        feature_noise_std = float(self.map_cfg.get("feature_noise_std", 0.0))

        for _ in range(int(num_batches)):
            indices = torch.multinomial(sampling_weights, batch_size, replacement=True, generator=self.generator)
            sample_features = feature_pool[indices]
            sample_targets = target_pool[indices]
            if feature_noise_std > 0.0:
                noise = torch.randn(
                    sample_features.shape,
                    generator=self.generator,
                    device=sample_features.device,
                    dtype=sample_features.dtype,
                )
                sample_features = sample_features + noise * feature_noise_std

            if self.mapping_cuda_graph:
                batch_loss = self.run_full_mapping_graph(sample_features, sample_targets)
            else:
                self.optimizer.zero_grad(set_to_none=True)
                with autocast(enabled=self.half_precision, cache_enabled=not self.mapping_cuda_graph):
                    predicted = self.scene_map.regress_global_coordinates(sample_features)
                    loss = torch.mean((predicted - sample_targets) ** 2)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                batch_loss = float(loss.detach().item())
            loss_sum += batch_loss
        self.scene_map.map_head.eval()
        return loss_sum / float(num_batches)

    @staticmethod
    def release_frame_features(frame: FrameState) -> None:
        frame.features = None

    def run(self) -> Dict[str, Any]:
        if self.max_frames <= 0:
            raise RuntimeError("No frames available.")

        start_time = time.perf_counter()
        processed_frames: List[FrameState] = []
        online_poses: List[torch.Tensor] = []
        online_inlier_ratios: List[float] = []
        online_mapping_losses: List[float] = []
        keyframes: List[FrameState] = []

        try:
            if self.mapping_cuda_graph:
                first = self.load_observation(0)
            else:
                self.start_feature_queue(start_t=0)
                first = self.get_observation(0)

            first.pose = torch.eye(4, device=self.device)
            first.inlier_ratio = 1.0
            first.inlier_count = int(first.features.descriptors.shape[0])
            first.tracking_valid = True
            last_loss = self.optimize_scene_map([first], int(self.map_cfg.get("bootstrap_batches", 50)))
            keyframes.append(first)
            processed_frames.append(first)
            online_poses.append(first.pose.detach().clone())
            online_inlier_ratios.append(float(first.inlier_ratio))
            online_mapping_losses.append(float(last_loss))

            if self.mapping_cuda_graph:
                self.start_feature_queue(start_t=1)

            for t in tqdm(range(1, self.max_frames), desc="ACE-SLAM"):
                frame_seed = self.seed + 1000 + int(t)
                self.generator.manual_seed(frame_seed)
                self.cpu_generator.manual_seed(frame_seed)
                frame = self.get_observation(t)

                window_frames = self.sample_optimization_window(frame, keyframes)

                self.relocalize_window_batched(window_frames)

                inserted_keyframe = self.should_insert_keyframe(frame, keyframes)
                if inserted_keyframe:
                    keyframes.append(frame)

                last_loss = self.optimize_scene_map(
                    window_frames,
                    int(self.map_cfg.get("mapping_batches", 5)),
                )
                if not inserted_keyframe:
                    self.release_frame_features(frame)
                processed_frames.append(frame)
                online_poses.append(frame.pose.detach().clone())
                online_inlier_ratios.append(float(frame.inlier_ratio))
                online_mapping_losses.append(float(last_loss))
        finally:
            self.stop_feature_queue()
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

        final_keyframes = keyframes
        final_keyframe_poses = self.relocalize_final_keyframes(final_keyframes)
        stats = save_results(
            self.output_dir,
            processed_frames,
            online_poses,
            online_inlier_ratios,
            online_mapping_losses,
            final_keyframes,
            final_keyframe_poses,
            self.frame_debug_rows,
            last_loss,
            time.perf_counter() - start_time,
        )
        return stats

    def relocalize_final_keyframes(self, keyframes: List[FrameState]) -> List[torch.Tensor]:
        poses = []
        for frame in tqdm(keyframes, desc="Final keyframe relocalization"):
            pose, inlier_ratio, inlier_count = self.estimate_pose(frame)
            if pose is not None:
                frame.pose = pose.detach()
                frame.inlier_ratio = float(inlier_ratio)
                frame.inlier_count = int(inlier_count)
                frame.tracking_valid = self.is_tracking_usable(inlier_ratio)
            else:
                frame.inlier_ratio = 0.0
                frame.inlier_count = 0
                frame.tracking_valid = False
            poses.append(frame.pose.detach().clone())
        return poses


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ACE-SLAM.")
    parser.add_argument("--config", default="configs/Replica/office0.yaml")
    parser.add_argument("--output", default=None)
    parser.add_argument("--max_frames", type=int, default=None)
    return parser


def main() -> Dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args()
    cfg = load_config(args.config)
    system = ACESLAMSystem(cfg, args)
    return system.run()


if __name__ == "__main__":
    main()
