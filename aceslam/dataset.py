import glob
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import Dataset

_logger = logging.getLogger(__name__)


def apply_dataset_camera_overrides(cfg) -> None:
    dataset_name = str(cfg["dataset"]).lower()
    if dataset_name != "euroc":
        return

    data = cfg["data"]
    camera = cfg["camera"]
    input_folder = data["input_folder"]
    k_path = os.path.join(input_folder, "K.txt")
    if os.path.isfile(k_path):
        with open(k_path, "r", encoding="utf-8") as handle:
            lines = [line.strip() for line in handle if line.strip()]
        if lines:
            K = np.fromstring(lines[0], sep=" ", dtype=np.float64).reshape(3, 3)
            camera["fx"] = float(K[0, 0])
            camera["fy"] = float(K[1, 1])
            camera["cx"] = float(K[0, 2])
            camera["cy"] = float(K[1, 2])

    data_dir = os.path.join(input_folder, str(data.get("frames_dir", "data")))
    first_color = EuRoCRGBDStream.first_existing_frame_file(data_dir, str(data.get("color_file", "left_rect.png")))
    if first_color is not None:
        image = cv2.imread(first_color, cv2.IMREAD_UNCHANGED)
        if image is not None:
            camera["H"], camera["W"] = map(int, image.shape[:2])


def get_rgbd_stream(cfg, scale: float, device: torch.device):
    dataset_name = str(cfg["dataset"]).lower()
    dataset_dict = {
        "euroc": EuRoCRGBDStream,
        "replica": ReplicaRGBDStream,
        "scannet": ScanNetRGBDStream,
        "tumrgbd": TUMRGBDStream,
    }
    if dataset_name not in dataset_dict:
        raise ValueError(f"Unsupported dataset {cfg['dataset']!r}. Expected one of {sorted(dataset_dict)}.")
    return dataset_dict[dataset_name](cfg, scale, device)


class BaseRGBDStream(Dataset):
    def __init__(self, cfg, scale: float, device: torch.device):
        super().__init__()
        camera = cfg["camera"]
        data = cfg["data"]
        self.device = device
        self.scale = float(scale)
        self.png_depth_scale = float(camera["png_depth_scale"])
        self.crop_size = camera.get("crop_size")
        self.crop_edge = int(camera.get("crop_edge", 0))
        self.distortion = np.array(camera["distortion"], dtype=np.float32) if "distortion" in camera else None
        self.camera_matrix = np.array(
            [
                [float(camera["fx"]), 0.0, float(camera["cx"])],
                [0.0, float(camera["fy"]), float(camera["cy"])],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        self.input_folder = data["input_folder"]
        self.fast_preprocess = bool(data.get("fast_preprocess", True))
        self._read_executor = ThreadPoolExecutor(max_workers=2) if bool(data.get("parallel_image_read", True)) else None

        self.color_paths: List[str] = []
        self.depth_paths: List[str] = []
        self.ground_truth_poses: List[torch.Tensor] = []
        self.dataset_indices: List[int] = []
        self.num_frames = 0

    def __len__(self) -> int:
        return self.num_frames

    def __getitem__(self, index: int):
        dataset_index, color, depth, pose = self.get_item_cpu(index)
        return dataset_index, color.to(self.device), depth.to(self.device), pose.to(self.device)

    def read_images(self, index: int):
        color_path = self.color_paths[index]
        depth_path = self.depth_paths[index]
        if self._read_executor is None:
            color_bgr = cv2.imread(color_path)
            depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        else:
            color_future = self._read_executor.submit(cv2.imread, color_path)
            depth_future = self._read_executor.submit(cv2.imread, depth_path, cv2.IMREAD_UNCHANGED)
            color_bgr = color_future.result()
            depth_raw = depth_future.result()
        return color_bgr, depth_raw

    def get_item_cpu(self, index: int):
        color_bgr, depth_raw = self.read_images(index)
        if color_bgr is None:
            raise RuntimeError(f"Failed to read color image: {self.color_paths[index]}")
        if depth_raw is None:
            raise RuntimeError(f"Failed to read depth image: {self.depth_paths[index]}")
        if depth_raw.ndim == 3:
            depth_raw = depth_raw[..., 0]
        if self.distortion is not None:
            color_bgr = cv2.undistort(color_bgr, self.camera_matrix, self.distortion)

        if self.fast_preprocess:
            color_bgr, depth_raw = self._resize_color_to_depth(color_bgr, depth_raw)
            if self.crop_size is not None:
                crop_h, crop_w = map(int, self.crop_size)
                color_bgr = cv2.resize(color_bgr, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
                depth_raw = cv2.resize(depth_raw, (crop_w, crop_h), interpolation=cv2.INTER_NEAREST)
            edge = self.crop_edge
            if edge > 0:
                color_bgr = color_bgr[edge:-edge, edge:-edge]
                depth_raw = depth_raw[edge:-edge, edge:-edge]
            color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            depth_m = depth_raw.astype(np.float32) / self.png_depth_scale * self.scale
            color = torch.from_numpy(np.ascontiguousarray(color_rgb))
            depth = torch.from_numpy(np.ascontiguousarray(depth_m))
        else:
            color_bgr, depth_raw = self._resize_color_to_depth(color_bgr, depth_raw)
            color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            depth_m = depth_raw.astype(np.float32) / self.png_depth_scale * self.scale

            color = torch.from_numpy(np.ascontiguousarray(color_rgb))
            depth = torch.from_numpy(np.ascontiguousarray(depth_m))
            color, depth = self._apply_camera_crop(color, depth)

        pose = self.ground_truth_poses[index].clone()
        pose[:3, 3] *= self.scale
        dataset_index = self.dataset_indices[index] if self.dataset_indices else index
        return dataset_index, color, depth, pose

    def _resize_color_to_depth(self, color_bgr: np.ndarray, depth_raw: np.ndarray):
        depth_h, depth_w = depth_raw.shape[:2]
        if color_bgr.shape[:2] != (depth_h, depth_w):
            color_bgr = cv2.resize(color_bgr, (depth_w, depth_h), interpolation=cv2.INTER_LINEAR)
        return color_bgr, depth_raw

    def _apply_camera_crop(self, color: torch.Tensor, depth: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.crop_size is not None:
            color = color.permute(2, 0, 1)
            color = F.interpolate(color[None], self.crop_size, mode="bilinear", align_corners=True)[0]
            depth = F.interpolate(depth[None, None], self.crop_size, mode="nearest")[0, 0]
            color = color.permute(1, 2, 0).contiguous()

        if self.crop_edge > 0:
            edge = self.crop_edge
            color = color[edge:-edge, edge:-edge]
            depth = depth[edge:-edge, edge:-edge]
        return color, depth

    @staticmethod
    def _convert_c2w_to_aceslam_numpy(c2w: np.ndarray) -> np.ndarray:
        c2w = c2w.astype(np.float32, copy=True)
        c2w[:3, 1] *= -1
        c2w[:3, 2] *= -1
        return c2w

    @staticmethod
    def _convert_c2w_to_aceslam(c2w: np.ndarray) -> torch.Tensor:
        c2w = BaseRGBDStream._convert_c2w_to_aceslam_numpy(c2w)
        return torch.from_numpy(c2w).float()

    @staticmethod
    def _pose_matrix_from_quaternion_wxyz(translation: np.ndarray, quaternion_wxyz: np.ndarray):
        quaternion = np.asarray(quaternion_wxyz, dtype=np.float64)
        quaternion /= np.linalg.norm(quaternion)
        qw, qx, qy, qz = quaternion

        rotation = np.array(
            [
                [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
                [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
                [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
            ],
            dtype=np.float64,
        )
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = rotation
        pose[:3, 3] = translation
        return pose

    def _validate_frame_counts(self, dataset_label: str) -> None:
        if not self.color_paths:
            raise RuntimeError(f"{dataset_label} has no color frames under input folder: {self.input_folder}")
        if len(self.color_paths) != len(self.depth_paths):
            raise RuntimeError(
                f"{dataset_label} color/depth count mismatch: {len(self.color_paths)} vs {len(self.depth_paths)}."
            )
        if len(self.ground_truth_poses) != len(self.color_paths):
            raise RuntimeError(
                f"{dataset_label} has {len(self.ground_truth_poses)} poses for {len(self.color_paths)} frames."
            )
        if self.dataset_indices and len(self.dataset_indices) != len(self.color_paths):
            raise RuntimeError(
                f"{dataset_label} has {len(self.dataset_indices)} dataset indices for {len(self.color_paths)} frames."
            )
        self.num_frames = len(self.color_paths)
        if not self.dataset_indices:
            self.dataset_indices = list(range(self.num_frames))


class ReplicaRGBDStream(BaseRGBDStream):
    def __init__(self, cfg, scale: float, device: torch.device):
        super().__init__(cfg, scale, device)
        results_dir = os.path.join(self.input_folder, "results")
        self.color_paths = sorted(glob.glob(os.path.join(results_dir, "frame*.jpg")))
        self.depth_paths = sorted(glob.glob(os.path.join(results_dir, "depth*.png")))
        self.ground_truth_poses = self._load_replica_poses(os.path.join(self.input_folder, "traj.txt"))
        self._validate_frame_counts("Replica")

    def _load_replica_poses(self, path: str):
        with open(path, "r", encoding="utf-8") as handle:
            lines = handle.readlines()
        poses = []
        for line in lines:
            c2w = np.array(list(map(float, line.split())), dtype=np.float32).reshape(4, 4)
            poses.append(self._convert_c2w_to_aceslam(c2w))
        return poses


class ScanNetRGBDStream(BaseRGBDStream):
    def __init__(self, cfg, scale: float, device: torch.device):
        super().__init__(cfg, scale, device)
        frames_dir = os.path.join(self.input_folder, "frames")
        (
            self.dataset_indices,
            self.color_paths,
            self.depth_paths,
            self.ground_truth_poses,
        ) = self._load_scannet_frames(frames_dir)
        self._validate_frame_counts("ScanNet")

    @staticmethod
    def _indexed_paths(pattern: str):
        return {
            int(os.path.splitext(os.path.basename(path))[0]): path
            for path in glob.glob(pattern)
        }

    def _load_scannet_frames(self, frames_dir: str):
        color_paths_by_index = self._indexed_paths(os.path.join(frames_dir, "color", "*.jpg"))
        depth_paths_by_index = self._indexed_paths(os.path.join(frames_dir, "depth", "*.png"))
        pose_paths_by_index = self._indexed_paths(os.path.join(frames_dir, "pose", "*.txt"))
        common_indices = sorted(set(color_paths_by_index) & set(depth_paths_by_index) & set(pose_paths_by_index))
        if not common_indices:
            raise RuntimeError(f"ScanNet has no complete RGB-D-pose frames under: {frames_dir}")

        missing_count = len(set(color_paths_by_index) | set(depth_paths_by_index) | set(pose_paths_by_index)) - len(
            common_indices
        )
        invalid_pose_count = 0
        dataset_indices = []
        color_paths = []
        depth_paths = []
        poses = []
        for frame_index in common_indices:
            pose_path = pose_paths_by_index[frame_index]
            c2w = np.loadtxt(pose_path, dtype=np.float32).reshape(4, 4)
            if not np.isfinite(c2w).all():
                invalid_pose_count += 1
                continue
            dataset_indices.append(frame_index)
            color_paths.append(color_paths_by_index[frame_index])
            depth_paths.append(depth_paths_by_index[frame_index])
            poses.append(self._convert_c2w_to_aceslam(c2w))

        if missing_count > 0:
            _logger.warning("ScanNet skipped %d incomplete RGB-D-pose frame(s).", missing_count)
        if invalid_pose_count > 0:
            _logger.warning("ScanNet skipped %d frame(s) with non-finite poses.", invalid_pose_count)
        return dataset_indices, color_paths, depth_paths, poses


class EuRoCRGBDStream(BaseRGBDStream):
    def __init__(self, cfg, scale: float, device: torch.device):
        super().__init__(cfg, scale, device)
        (
            self.dataset_indices,
            self.color_paths,
            self.depth_paths,
            self.ground_truth_poses,
        ) = self._load_euroc_frames(cfg["data"])
        self._validate_frame_counts("EuRoC")

    def _load_euroc_frames(self, data_cfg: dict):
        data_dir = os.path.join(self.input_folder, str(data_cfg.get("frames_dir", "data")))
        gt_path = os.path.join(
            self.input_folder,
            str(data_cfg.get("groundtruth_dir", "state_groundtruth_estimate0")),
            "data.csv",
        )
        if not os.path.isdir(data_dir):
            raise RuntimeError(f"EuRoC depth output data folder does not exist: {data_dir}")
        if not os.path.isfile(gt_path):
            raise RuntimeError(f"EuRoC ground truth CSV does not exist: {gt_path}")

        timestamps, body_poses = self._load_euroc_body_poses(gt_path)
        if len(timestamps) == 0:
            raise RuntimeError(f"EuRoC ground truth CSV has no poses: {gt_path}")

        T_BC = self._load_rectified_left_camera_extrinsic(data_cfg)
        max_dt_ns = int(data_cfg.get("pose_max_dt_ns", 10_000_000))
        relative_to_first_pose = bool(data_cfg.get("relative_to_first_pose", True))

        dataset_indices = []
        color_paths = []
        depth_paths = []
        poses = []
        initial_pose_inv: Optional[np.ndarray] = None
        skipped_without_pose = 0
        skipped_incomplete = 0

        for frame_dir in self._sorted_timestamp_dirs(data_dir):
            timestamp = int(os.path.basename(frame_dir))
            color_path = os.path.join(frame_dir, str(data_cfg.get("color_file", "left_rect.png")))
            depth_path = os.path.join(frame_dir, str(data_cfg.get("depth_file", "depth_mm.png")))
            if not os.path.isfile(color_path) or not os.path.isfile(depth_path):
                skipped_incomplete += 1
                continue

            pose_index = self._nearest_timestamp_index(timestamps, timestamp)
            if pose_index is None or abs(int(timestamps[pose_index]) - timestamp) > max_dt_ns:
                skipped_without_pose += 1
                continue

            c2w = self._convert_c2w_to_aceslam_numpy(body_poses[pose_index] @ T_BC)
            if relative_to_first_pose:
                if initial_pose_inv is None:
                    initial_pose_inv = np.linalg.inv(c2w)
                    c2w = np.eye(4, dtype=np.float64)
                else:
                    c2w = initial_pose_inv @ c2w

            dataset_indices.append(timestamp)
            color_paths.append(color_path)
            depth_paths.append(depth_path)
            poses.append(torch.from_numpy(c2w.astype(np.float32, copy=False)).float())

        if skipped_incomplete > 0:
            _logger.warning("EuRoC skipped %d incomplete RGB-D frame(s).", skipped_incomplete)
        if skipped_without_pose > 0:
            _logger.warning("EuRoC skipped %d frame(s) without nearby ground truth pose.", skipped_without_pose)
        return dataset_indices, color_paths, depth_paths, poses

    @staticmethod
    def _sorted_timestamp_dirs(data_dir: str):
        frame_dirs = []
        for path in glob.glob(os.path.join(data_dir, "*")):
            if not os.path.isdir(path):
                continue
            try:
                int(os.path.basename(path))
            except ValueError:
                continue
            frame_dirs.append(path)
        return sorted(frame_dirs, key=lambda path: int(os.path.basename(path)))

    @classmethod
    def first_existing_frame_file(cls, data_dir: str, filename: str):
        for frame_dir in cls._sorted_timestamp_dirs(data_dir):
            path = os.path.join(frame_dir, filename)
            if os.path.isfile(path):
                return path
        return None

    def _load_euroc_body_poses(self, gt_path: str):
        data = np.loadtxt(gt_path, dtype=np.float64, delimiter=",", comments="#")
        data = np.atleast_2d(data)
        timestamps = data[:, 0].astype(np.int64)
        poses = []
        for row in data:
            translation = row[1:4]
            quaternion_wxyz = row[4:8]
            poses.append(self._pose_matrix_from_quaternion_wxyz(translation, quaternion_wxyz))
        return timestamps, poses

    @staticmethod
    def _nearest_timestamp_index(timestamps: np.ndarray, timestamp: int):
        insert_at = int(np.searchsorted(timestamps, timestamp))
        candidates = []
        if insert_at < len(timestamps):
            candidates.append(insert_at)
        if insert_at > 0:
            candidates.append(insert_at - 1)
        if not candidates:
            return None
        return min(candidates, key=lambda i: abs(int(timestamps[i]) - timestamp))

    def _load_rectified_left_camera_extrinsic(self, data_cfg: dict):
        explicit_T_BC = data_cfg.get("T_BC")
        if explicit_T_BC is not None:
            return np.array(explicit_T_BC, dtype=np.float64).reshape(4, 4)

        mav_folder = data_cfg.get("euroc_mav_folder")
        if not mav_folder:
            raise RuntimeError(
                "EuRoC requires data.euroc_mav_folder so IMU/body ground truth can be converted to left-camera poses."
            )
        mav_folder = os.path.expanduser(str(mav_folder))
        cam0_sensor = os.path.join(mav_folder, "cam0", "sensor.yaml")
        cam1_sensor = os.path.join(mav_folder, "cam1", "sensor.yaml")
        T_BC0 = self._load_T_BS(cam0_sensor)

        if not bool(data_cfg.get("apply_rectification_to_pose", True)):
            return T_BC0
        if not os.path.isfile(cam1_sensor):
            raise RuntimeError(f"EuRoC rectified pose conversion requires cam1 sensor.yaml: {cam1_sensor}")

        R0 = self._compute_left_rectification_rotation(
            cam0_sensor,
            cam1_sensor,
            float(data_cfg.get("rectification_alpha", 0.0)),
        )
        T_C0_Crect = np.eye(4, dtype=np.float64)
        T_C0_Crect[:3, :3] = R0.T
        return T_BC0 @ T_C0_Crect

    @staticmethod
    def _load_sensor_yaml(path: str):
        if not os.path.isfile(path):
            raise RuntimeError(f"Missing EuRoC sensor.yaml: {path}")
        with open(path, "r", encoding="utf-8") as handle:
            return yaml.safe_load(handle)

    @classmethod
    def _load_T_BS(cls, sensor_path: str):
        sensor = cls._load_sensor_yaml(sensor_path)
        return np.array(sensor["T_BS"]["data"], dtype=np.float64).reshape(4, 4)

    @classmethod
    def _load_camera_calibration(cls, sensor_path: str):
        sensor = cls._load_sensor_yaml(sensor_path)
        fu, fv, cu, cv = map(float, sensor["intrinsics"])
        K = np.array([[fu, 0.0, cu], [0.0, fv, cv], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.array(sensor["distortion_coefficients"], dtype=np.float64)
        width, height = map(int, sensor["resolution"])
        return K, dist, (width, height), np.array(sensor["T_BS"]["data"], dtype=np.float64).reshape(4, 4)

    @classmethod
    def _compute_left_rectification_rotation(cls, cam0_sensor: str, cam1_sensor: str, alpha: float):
        K0, dist0, image_size, T_BC0 = cls._load_camera_calibration(cam0_sensor)
        K1, dist1, image_size1, T_BC1 = cls._load_camera_calibration(cam1_sensor)
        if image_size != image_size1:
            raise RuntimeError(f"EuRoC cam0/cam1 resolution mismatch: {image_size} vs {image_size1}")
        T_10 = np.linalg.inv(T_BC1) @ T_BC0
        R0, _, _, _, _, _, _ = cv2.stereoRectify(
            K0,
            dist0,
            K1,
            dist1,
            image_size,
            T_10[:3, :3],
            T_10[:3, 3],
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=alpha,
        )
        return R0


class TUMRGBDStream(BaseRGBDStream):
    def __init__(self, cfg, scale: float, device: torch.device):
        super().__init__(cfg, scale, device)
        frame_rate = float(cfg["data"].get("frame_rate", 32.0))
        self.color_paths, self.depth_paths, self.ground_truth_poses = self._load_tumrgbd(frame_rate)
        self._validate_frame_counts("TUM RGB-D")

    def _load_tumrgbd(self, frame_rate: float):
        pose_list = self._tum_pose_list_path()
        image_data = self._parse_tum_list(os.path.join(self.input_folder, "rgb.txt"))
        depth_data = self._parse_tum_list(os.path.join(self.input_folder, "depth.txt"))
        pose_data = self._parse_tum_list(pose_list)

        image_timestamps = image_data[:, 0].astype(np.float64)
        depth_timestamps = depth_data[:, 0].astype(np.float64)
        pose_timestamps = pose_data[:, 0].astype(np.float64)
        associations = self._associate_frames(image_timestamps, depth_timestamps, pose_timestamps)
        if not associations:
            raise RuntimeError(f"No associated RGB/depth/pose frames found in TUM RGB-D folder: {self.input_folder}")

        selected = [0]
        min_dt = 1.0 / frame_rate if frame_rate > 0 else 0.0
        for i in range(1, len(associations)):
            previous_timestamp = image_timestamps[associations[selected[-1]][0]]
            current_timestamp = image_timestamps[associations[i][0]]
            if current_timestamp - previous_timestamp > min_dt:
                selected.append(i)

        pose_vecs = pose_data[:, 1:].astype(np.float64)
        color_paths = []
        depth_paths = []
        poses = []
        initial_pose_inv: Optional[np.ndarray] = None
        for association_index in selected:
            image_index, depth_index, pose_index = associations[association_index]
            color_paths.append(os.path.join(self.input_folder, image_data[image_index, 1]))
            depth_paths.append(os.path.join(self.input_folder, depth_data[depth_index, 1]))

            c2w = self._convert_c2w_to_aceslam_numpy(self._pose_matrix_from_tum_quaternion(pose_vecs[pose_index]))
            if initial_pose_inv is None:
                initial_pose_inv = np.linalg.inv(c2w)
                c2w = np.eye(4, dtype=np.float64)
            else:
                c2w = initial_pose_inv @ c2w
            poses.append(torch.from_numpy(c2w.astype(np.float32, copy=False)).float())

        return color_paths, depth_paths, poses

    def _tum_pose_list_path(self) -> str:
        groundtruth_path = os.path.join(self.input_folder, "groundtruth.txt")
        pose_path = os.path.join(self.input_folder, "pose.txt")
        if os.path.isfile(groundtruth_path):
            return groundtruth_path
        if os.path.isfile(pose_path):
            return pose_path
        raise RuntimeError(f"Missing TUM RGB-D pose file: expected groundtruth.txt or pose.txt in {self.input_folder}")

    @staticmethod
    def _parse_tum_list(path: str, skiprows: int = 0):
        data = np.loadtxt(path, dtype=str, comments="#", skiprows=skiprows)
        return np.atleast_2d(data)

    @staticmethod
    def _associate_frames(image_timestamps, depth_timestamps, pose_timestamps, max_dt: float = 0.08):
        associations = []
        for image_index, timestamp in enumerate(image_timestamps):
            depth_index = int(np.argmin(np.abs(depth_timestamps - timestamp)))
            pose_index = int(np.argmin(np.abs(pose_timestamps - timestamp)))
            if (
                np.abs(depth_timestamps[depth_index] - timestamp) < max_dt
                and np.abs(pose_timestamps[pose_index] - timestamp) < max_dt
            ):
                associations.append((image_index, depth_index, pose_index))
        return associations

    @staticmethod
    def _pose_matrix_from_tum_quaternion(pose_vector: np.ndarray):
        translation = pose_vector[:3]
        quaternion_wxyz = np.array([pose_vector[6], pose_vector[3], pose_vector[4], pose_vector[5]], dtype=np.float64)
        return BaseRGBDStream._pose_matrix_from_quaternion_wxyz(translation, quaternion_wxyz)
