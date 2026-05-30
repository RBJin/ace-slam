import argparse
import glob
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

from ..aceslam.config import load_config


class _FlowList(list):
    pass


class _ConfigDumper(yaml.SafeDumper):
    pass


def _represent_flow_list(dumper: yaml.SafeDumper, data: _FlowList):
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)


_ConfigDumper.add_representer(_FlowList, _represent_flow_list)


def _frame_index(path: str) -> int:
    return int(os.path.splitext(os.path.basename(path))[0])


def _indexed_paths(pattern: Path) -> Dict[int, str]:
    return {_frame_index(path): path for path in glob.glob(str(pattern))}


def _convert_c2w_to_aceslam(c2w: np.ndarray) -> np.ndarray:
    pose = c2w.astype(np.float64, copy=True)
    pose[:3, 1] *= -1.0
    pose[:3, 2] *= -1.0
    return pose


def valid_scannet_pose_sequence(input_folder: str) -> Tuple[List[int], List[np.ndarray], int]:
    frames_dir = Path(input_folder) / "frames"
    color_paths = _indexed_paths(frames_dir / "color" / "*.jpg")
    depth_paths = _indexed_paths(frames_dir / "depth" / "*.png")
    pose_paths = _indexed_paths(frames_dir / "pose" / "*.txt")
    common_indices = sorted(set(color_paths) & set(depth_paths) & set(pose_paths))
    if not common_indices:
        raise RuntimeError(f"No complete ScanNet RGB-D-pose frames found under {frames_dir}.")

    valid_indices: List[int] = []
    valid_poses: List[np.ndarray] = []
    invalid_poses = 0
    for index in common_indices:
        pose = np.loadtxt(pose_paths[index], dtype=np.float64).reshape(4, 4)
        if not np.isfinite(pose).all():
            invalid_poses += 1
            continue
        valid_indices.append(index)
        valid_poses.append(_convert_c2w_to_aceslam(pose))

    if not valid_poses:
        raise RuntimeError(f"All ScanNet poses under {frames_dir / 'pose'} are invalid.")
    return valid_indices, valid_poses, invalid_poses


def compute_scannet_mean_global_coordinate(
    input_folder: str,
    scale: float = 1.0,
    relative_to_first: bool = True,
) -> np.ndarray:
    _, poses, _ = valid_scannet_pose_sequence(input_folder)
    first_inv = np.linalg.inv(poses[0]) if relative_to_first else None

    mean_cam_center = np.zeros(3, dtype=np.float64)
    for pose in poses:
        if first_inv is not None:
            pose = first_inv @ pose
        mean_cam_center += pose[:3, 3] * float(scale)
    mean_cam_center /= float(len(poses))
    return mean_cam_center


def update_config_mean_global_coordinate(
    config_path: str,
    *,
    input_folder: Optional[str] = None,
    relative_to_first: bool = True,
    precision: int = 6,
) -> Tuple[np.ndarray, int, int]:
    merged_cfg = load_config(config_path)
    if str(merged_cfg.get("dataset", "")).lower() != "scannet":
        raise ValueError(f"{config_path} is not a ScanNet config.")

    resolved_input_folder = input_folder or merged_cfg["data"]["input_folder"]
    scale = float(merged_cfg.get("scale", 1.0))
    valid_indices, poses, invalid_poses = valid_scannet_pose_sequence(resolved_input_folder)
    first_inv = np.linalg.inv(poses[0]) if relative_to_first else None
    mean = np.zeros(3, dtype=np.float64)
    for pose in poses:
        if first_inv is not None:
            pose = first_inv @ pose
        mean += pose[:3, 3] * scale
    mean /= float(len(poses))

    config_file = Path(config_path)
    with config_file.open("r", encoding="utf-8") as handle:
        local_cfg = yaml.safe_load(handle) or {}
    local_cfg.setdefault("scr_map", {})
    local_cfg["scr_map"]["mean_global_coordinate"] = _FlowList(
        [round(float(value), precision) for value in mean.tolist()]
    )
    with config_file.open("w", encoding="utf-8") as handle:
        yaml.dump(local_cfg, handle, Dumper=_ConfigDumper, sort_keys=False)

    return mean, len(valid_indices), invalid_poses


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute and write ScanNet mean_global_coordinate.")
    parser.add_argument("--config", required=True, help="Path to a ScanNet scene config.")
    parser.add_argument("--input_folder", default=None, help="Override data.input_folder from the config.")
    parser.add_argument(
        "--absolute",
        action="store_true",
        help="Use raw ScanNet/ACE-SLAM pose centers instead of centers relative to the first valid pose.",
    )
    parser.add_argument("--precision", type=int, default=6, help="Decimal places written to YAML.")
    parser.add_argument("--dry_run", action="store_true", help="Print the value without modifying the config.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = load_config(args.config)
    input_folder = args.input_folder or cfg["data"]["input_folder"]
    relative_to_first = not bool(args.absolute)

    if args.dry_run:
        valid_indices, _, invalid_poses = valid_scannet_pose_sequence(input_folder)
        valid_count = len(valid_indices)
        mean = compute_scannet_mean_global_coordinate(
            input_folder,
            scale=float(cfg.get("scale", 1.0)),
            relative_to_first=relative_to_first,
        )
    else:
        mean, valid_count, invalid_poses = update_config_mean_global_coordinate(
            args.config,
            input_folder=input_folder,
            relative_to_first=relative_to_first,
            precision=int(args.precision),
        )

    mode = "relative-to-first" if relative_to_first else "absolute"
    print(f"config: {args.config}")
    print(f"input_folder: {input_folder}")
    print(f"mode: {mode}")
    print(f"valid poses: {valid_count}")
    print(f"invalid poses skipped: {invalid_poses}")
    print("mean_global_coordinate: " + yaml.safe_dump([round(float(v), int(args.precision)) for v in mean.tolist()], default_flow_style=True).strip())


if __name__ == "__main__":
    main()
