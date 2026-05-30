import csv
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from evo.core import metrics
from evo.core.geometry import GeometryException
from evo.core.trajectory import PoseTrajectory3D


def write_trajectory(path: str, poses: List[torch.Tensor]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for pose_tensor in poses:
            pose = pose_tensor.detach().cpu().numpy().reshape(-1)
            handle.write(" ".join(f"{value:.9f}" for value in pose) + "\n")


def write_indices(path: str, indices: List[int]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for index in indices:
            handle.write(f"{int(index)}\n")


def write_frame_debug(output_dir: str, frame_debug_rows: List[Dict[str, Any]]) -> Optional[str]:
    if not frame_debug_rows:
        return None
    path = os.path.join(output_dir, "frame_debug.csv")
    fieldnames = list(frame_debug_rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(frame_debug_rows)
    return path


def write_online_metrics(
    output_dir: str,
    frame_indices: List[int],
    inlier_ratios: List[float],
    mapping_losses: List[float],
) -> Optional[str]:
    if not frame_indices:
        return None
    if len(frame_indices) != len(inlier_ratios) or len(frame_indices) != len(mapping_losses):
        raise ValueError(
            "Expected the same number of frames, inlier ratios, and mapping losses: "
            f"{len(frame_indices)}, {len(inlier_ratios)}, {len(mapping_losses)}."
        )
    path = os.path.join(output_dir, "online_metrics.csv")
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["frame", "inlier_ratio", "mapping_loss"])
        writer.writeheader()
        for frame, inlier_ratio, mapping_loss in zip(frame_indices, inlier_ratios, mapping_losses):
            writer.writerow(
                {
                    "frame": int(frame),
                    "inlier_ratio": float(inlier_ratio),
                    "mapping_loss": float(mapping_loss),
                }
            )
    return path


def build_evo_trajectories(
    frames: List[Any],
    poses: Optional[List[torch.Tensor]] = None,
    align: bool = True,
) -> Optional[Tuple[PoseTrajectory3D, PoseTrajectory3D]]:
    if not frames:
        return None
    if poses is None:
        poses = [frame.pose for frame in frames]
    if len(poses) != len(frames):
        raise ValueError(f"Expected {len(frames)} poses, got {len(poses)}.")

    pred_poses = []
    gt_poses = []
    timestamps = []
    for frame, pose in zip(frames, poses):
        pred_pose = pose.detach().cpu().numpy().astype(np.float64)
        gt_pose = frame.ground_truth_pose.detach().cpu().numpy().astype(np.float64)
        if not (np.isfinite(pred_pose).all() and np.isfinite(gt_pose).all()):
            continue
        pred_poses.append(pred_pose)
        gt_poses.append(gt_pose)
        timestamps.append(float(frame.t))
    if len(pred_poses) < 3:
        return None
    timestamps = np.asarray(timestamps, dtype=np.float64)
    pred_traj = PoseTrajectory3D(poses_se3=pred_poses, timestamps=timestamps)
    gt_traj = PoseTrajectory3D(poses_se3=gt_poses, timestamps=timestamps)
    if align:
        try:
            pred_traj.align(gt_traj, correct_scale=False)
        except (GeometryException, np.linalg.LinAlgError, ValueError):
            return None
    return gt_traj, pred_traj


def compute_ate_rmse(
    frames: List[Any],
    poses: Optional[List[torch.Tensor]] = None,
) -> Optional[float]:
    trajectories = build_evo_trajectories(frames, poses, align=True)
    if trajectories is None:
        return None
    gt_traj, pred_traj = trajectories
    ape = metrics.APE(metrics.PoseRelation.translation_part)
    ape.process_data((gt_traj, pred_traj))
    return float(ape.get_statistic(metrics.StatisticsType.rmse))


def save_evo_trajectory_plot(
    output_dir: str,
    frames: List[Any],
    poses: List[torch.Tensor],
    path: str,
    title: str,
) -> Optional[str]:
    trajectories = build_evo_trajectories(frames, poses, align=True)
    if trajectories is None:
        return None
    gt_traj, pred_traj = trajectories

    matplotlib_config_dir = os.path.join(output_dir, "matplotlib")
    os.makedirs(matplotlib_config_dir, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", matplotlib_config_dir)
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from evo.tools import plot

    fig = plt.figure(figsize=(8, 8))
    ax = plot.prepare_axis(fig, plot.PlotMode.xy)
    plot.traj(ax, plot.PlotMode.xy, gt_traj, "--", "black", "ground truth", alpha=0.8)
    plot.traj(ax, plot.PlotMode.xy, pred_traj, "-", "tab:blue", "estimated", alpha=0.9)
    ax.set_title(title)
    ax.legend()
    ax.set_aspect("equal", adjustable="box")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def save_frame_metric_plot(
    frame_indices: List[int],
    values: List[float],
    path: str,
    title: str,
    ylabel: str,
) -> Optional[str]:
    if not frame_indices or not values:
        return None
    if len(frame_indices) != len(values):
        raise ValueError(f"Expected {len(frame_indices)} values, got {len(values)}.")

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(frame_indices, values, marker=".", linewidth=1.2)
    ax.set_title(title)
    ax.set_xlabel("Frame")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def save_results(
    output_dir: str,
    frames: List[Any],
    online_poses: List[torch.Tensor],
    online_inlier_ratios: List[float],
    online_mapping_losses: List[float],
    final_keyframes: List[Any],
    final_keyframe_poses: List[torch.Tensor],
    frame_debug_rows: List[Dict[str, Any]],
    final_loss: float,
    wall_time_sec: float,
) -> Dict[str, Any]:
    trajectory_path = os.path.join(output_dir, "online_trajectory.txt")
    keyframe_trajectory_path = os.path.join(output_dir, "keyframe_trajectory.txt")
    keyframe_indices_path = os.path.join(output_dir, "keyframe_indices.txt")
    write_trajectory(trajectory_path, online_poses)
    write_trajectory(keyframe_trajectory_path, final_keyframe_poses)
    write_indices(keyframe_indices_path, [frame.t for frame in final_keyframes])

    online_plot_path = save_evo_trajectory_plot(
        output_dir,
        frames,
        online_poses,
        os.path.join(output_dir, "online_trajectory.png"),
        "Online trajectory",
    )
    keyframe_plot_path = save_evo_trajectory_plot(
        output_dir,
        final_keyframes,
        final_keyframe_poses,
        os.path.join(output_dir, "keyframe_trajectory.png"),
        "Final keyframe trajectory",
    )
    frame_indices = [int(frame.t) for frame in frames]
    online_metrics_path = write_online_metrics(
        output_dir,
        frame_indices,
        online_inlier_ratios,
        online_mapping_losses,
    )
    inlier_ratio_plot_path = save_frame_metric_plot(
        frame_indices,
        online_inlier_ratios,
        os.path.join(output_dir, "online_inlier_ratio.png"),
        "Online inlier ratio",
        "Inlier ratio",
    )
    mapping_loss_plot_path = save_frame_metric_plot(
        frame_indices,
        online_mapping_losses,
        os.path.join(output_dir, "mapping_loss.png"),
        "Mapping loss",
        "Mean mapping loss",
    )

    final_keyframe_inlier_ratios = [float(frame.inlier_ratio) for frame in final_keyframes]
    online_valid_count = sum(1 for frame in frames if frame.tracking_valid)
    final_keyframe_valid_count = sum(1 for frame in final_keyframes if frame.tracking_valid)
    frame_debug_path = write_frame_debug(output_dir, frame_debug_rows)
    online_ate_rmse = compute_ate_rmse(frames, online_poses)
    final_keyframe_ate_rmse = compute_ate_rmse(final_keyframes, final_keyframe_poses)
    stats = {
        "frames": len(frames),
        "keyframes": len(final_keyframes),
        "online_valid_frames": int(online_valid_count),
        "online_invalid_frames": int(len(frames) - online_valid_count),
        "final_keyframe_valid_frames": int(final_keyframe_valid_count),
        "final_keyframe_invalid_frames": int(len(final_keyframes) - final_keyframe_valid_count),
        "final_loss": float(final_loss),
        "wall_time_sec": float(wall_time_sec),
        "equivalent_fps": float(len(frames) / wall_time_sec) if wall_time_sec > 0 else None,
        "online_mean_inlier_ratio": float(np.mean(online_inlier_ratios)) if online_inlier_ratios else 0.0,
        "online_mean_mapping_loss": float(np.mean(online_mapping_losses)) if online_mapping_losses else 0.0,
        "keyframe_mean_inlier_ratio": (
            float(np.mean(final_keyframe_inlier_ratios)) if final_keyframe_inlier_ratios else 0.0
        ),
        "final_keyframe_mean_inlier_ratio": (
            float(np.mean(final_keyframe_inlier_ratios)) if final_keyframe_inlier_ratios else 0.0
        ),
        "online_ate_rmse": online_ate_rmse,
        "keyframe_ate_rmse": final_keyframe_ate_rmse,
        "final_keyframe_ate_rmse": final_keyframe_ate_rmse,
        "online_trajectory_path": trajectory_path,
        "keyframe_trajectory_path": keyframe_trajectory_path,
        "final_keyframe_trajectory_path": keyframe_trajectory_path,
        "keyframe_indices_path": keyframe_indices_path,
        "frame_debug_path": frame_debug_path,
        "online_metrics_path": online_metrics_path,
        "online_trajectory_plot_path": online_plot_path,
        "keyframe_trajectory_plot_path": keyframe_plot_path,
        "final_keyframe_trajectory_plot_path": keyframe_plot_path,
        "online_inlier_ratio_plot_path": inlier_ratio_plot_path,
        "mapping_loss_plot_path": mapping_loss_plot_path,
    }
    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)
    print(json.dumps(stats, indent=2))
    return stats
