from typing import Optional, Tuple

import torch

def _sanitize_correspondences(
    local_points: torch.Tensor,
    scene_points: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    finite = torch.isfinite(local_points).all(dim=-1) & torch.isfinite(scene_points).all(dim=-1)
    local_safe = torch.where(finite[..., None], local_points, torch.zeros_like(local_points))
    scene_safe = torch.where(finite[..., None], scene_points, torch.zeros_like(scene_points))
    return local_safe, scene_safe, finite


def _triplet_area_sq(points: torch.Tensor) -> torch.Tensor:
    edge_1 = points[:, 1] - points[:, 0]
    edge_2 = points[:, 2] - points[:, 0]
    return torch.sum(torch.cross(edge_1, edge_2, dim=-1) ** 2, dim=-1)


def _triplet_indices_unique(sample_indices: torch.Tensor) -> torch.Tensor:
    return (
        (sample_indices[..., 0] != sample_indices[..., 1])
        & (sample_indices[..., 0] != sample_indices[..., 2])
        & (sample_indices[..., 1] != sample_indices[..., 2])
    )


def transform_local_to_global(pose: torch.Tensor, local_points: torch.Tensor) -> torch.Tensor:
    return local_points @ pose[:3, :3].T + pose[:3, 3]


def solve_kabsch_umeyama(
    local_points: torch.Tensor,
    scene_points: torch.Tensor,
) -> Optional[torch.Tensor]:
    if local_points.shape[0] < 3:
        return None

    src_mean = local_points.mean(dim=0)
    dst_mean = scene_points.mean(dim=0)
    src_centered = local_points - src_mean
    dst_centered = scene_points - dst_mean
    covariance = src_centered.T @ dst_centered
    try:
        u, _, vh = torch.linalg.svd(covariance, full_matrices=False)
    except RuntimeError:
        return None

    rotation = vh.T @ u.T
    if torch.det(rotation) < 0:
        vh = vh.clone()
        vh[-1] *= -1
        rotation = vh.T @ u.T

    pose = torch.eye(4, device=local_points.device, dtype=local_points.dtype)
    pose[:3, :3] = rotation
    pose[:3, 3] = dst_mean - rotation @ src_mean
    return pose


def solve_kabsch_umeyama_batched(
    local_points: torch.Tensor,
    scene_points: torch.Tensor,
    area_eps: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    local_points, scene_points, finite = _sanitize_correspondences(local_points, scene_points)
    src_mean = local_points.mean(dim=1, keepdim=True)
    dst_mean = scene_points.mean(dim=1, keepdim=True)
    src_centered = local_points - src_mean
    dst_centered = scene_points - dst_mean
    covariance = src_centered.transpose(1, 2) @ dst_centered
    batch_size = local_points.shape[0]
    device = local_points.device
    dtype = local_points.dtype

    try:
        u, _, vh = torch.linalg.svd(covariance, full_matrices=False)
    except RuntimeError:
        rotations = torch.full((batch_size, 3, 3), float("inf"), device=device, dtype=dtype)
        translations = torch.full((batch_size, 3), float("inf"), device=device, dtype=dtype)
        valid = torch.zeros(batch_size, device=device, dtype=torch.bool)
        return rotations, translations, valid

    rotations = vh.transpose(1, 2) @ u.transpose(1, 2)
    det = torch.linalg.det(rotations)
    flip = det < 0
    if flip.any():
        vh = vh.clone()
        vh[flip, -1, :] *= -1
        rotations = vh.transpose(1, 2) @ u.transpose(1, 2)
        det = torch.linalg.det(rotations)

    translations = dst_mean.squeeze(1) - (rotations @ src_mean.squeeze(1).unsqueeze(-1)).squeeze(-1)
    valid = finite.all(dim=1)
    if area_eps > 0.0 and local_points.shape[1] == 3:
        area_eps = float(area_eps)
        valid &= (_triplet_area_sq(local_points) > area_eps) & (_triplet_area_sq(scene_points) > area_eps)
    valid &= torch.isfinite(rotations).reshape(batch_size, -1).all(dim=1)
    valid &= torch.isfinite(translations).all(dim=1) & (det > 0)
    return rotations, translations, valid


def score_hypotheses_kabsch_cuda(
    local_points: torch.Tensor,
    scene_points: torch.Tensor,
    rotations: torch.Tensor,
    translations: torch.Tensor,
    threshold_sq: float,
    kabsch_cuda_ext,
) -> torch.Tensor:
    if kabsch_cuda_ext is None:
        raise RuntimeError("tracking.ransac_backend='kabsch_cuda' requires the CUDA extension.")
    if not local_points.is_cuda:
        raise RuntimeError("tracking.ransac_backend='kabsch_cuda' requires CUDA tensors.")
    return kabsch_cuda_ext.score_hypotheses_forward(
        local_points.contiguous(),
        scene_points.contiguous(),
        rotations.contiguous(),
        translations.contiguous(),
        float(threshold_sq),
    )


def estimate_pose_with_ransac(
    local_points: torch.Tensor,
    scene_points: torch.Tensor,
    num_hypotheses: int,
    inlier_threshold_m: float,
    generator: torch.Generator,
    ransac_backend: str = "kabsch_cuda",
    hypothesis_backend: str = "kabsch_cuda",
    kabsch_cuda_ext=None,
    kabsch_cuda_sweeps: int = 8,
    kabsch_cuda_area_eps: float = 1.0e-10,
    score_chunk: int = 64,
) -> Tuple[Optional[torch.Tensor], float, int]:
    valid = torch.isfinite(local_points).all(dim=-1) & torch.isfinite(scene_points).all(dim=-1)
    local_points = local_points[valid]
    scene_points = scene_points[valid]
    num_points = int(local_points.shape[0])
    if num_points < 3:
        return None, 0.0, 0

    threshold_sq = float(inlier_threshold_m) ** 2
    sample_indices = torch.randint(
        num_points,
        (int(num_hypotheses), 3),
        generator=generator,
        device=local_points.device,
    )

    sample_src = local_points[sample_indices]
    sample_dst = scene_points[sample_indices]
    sample_unique = _triplet_indices_unique(sample_indices)
    hypothesis_backend = str(hypothesis_backend).lower()
    if hypothesis_backend == "kabsch_cuda":
        if kabsch_cuda_ext is None:
            raise RuntimeError("tracking.ransac_hypothesis_backend='kabsch_cuda' requires the CUDA extension.")
        if not local_points.is_cuda:
            raise RuntimeError("tracking.ransac_hypothesis_backend='kabsch_cuda' requires CUDA tensors.")
        rotations, translations, hypothesis_valid = kabsch_cuda_ext.horn_kabsch_forward(
            sample_src,
            sample_dst,
            int(kabsch_cuda_sweeps),
            float(kabsch_cuda_area_eps),
        )
        finite = torch.isfinite(rotations).reshape(rotations.shape[0], -1).all(dim=1)
        finite &= torch.isfinite(translations).all(dim=1)
        hypothesis_valid &= finite
    elif hypothesis_backend == "torch":
        rotations, translations, hypothesis_valid = solve_kabsch_umeyama_batched(
            sample_src,
            sample_dst,
            area_eps=float(kabsch_cuda_area_eps),
        )
    else:
        raise ValueError(f"Unknown RANSAC hypothesis backend: {hypothesis_backend!r}")

    hypothesis_valid &= sample_unique
    if not hypothesis_valid.any():
        return None, 0.0, 0

    ransac_backend = str(ransac_backend).lower()
    if ransac_backend == "kabsch_cuda":
        counts = score_hypotheses_kabsch_cuda(
            local_points[None],
            scene_points[None],
            rotations[None],
            translations[None],
            threshold_sq,
            kabsch_cuda_ext,
        )[0]
    elif ransac_backend == "torch":
        score_chunk = max(1, int(score_chunk))
        counts = torch.empty(int(num_hypotheses), device=local_points.device, dtype=torch.long)
        for start in range(0, int(num_hypotheses), score_chunk):
            end = min(int(num_hypotheses), start + score_chunk)
            predicted_global = local_points[None] @ rotations[start:end].transpose(1, 2)
            predicted_global = predicted_global + translations[start:end, None, :]
            errors_sq = torch.sum((predicted_global - scene_points[None]) ** 2, dim=-1)
            counts[start:end] = (errors_sq < threshold_sq).sum(dim=1)
    else:
        raise ValueError(f"Unknown RANSAC scoring backend: {ransac_backend!r}")

    counts = torch.where(hypothesis_valid, counts, torch.full_like(counts, -1))
    best_count, best_index = torch.max(counts, dim=0)

    best_pose = torch.eye(4, device=local_points.device, dtype=local_points.dtype)
    best_pose[:3, :3] = rotations[best_index]
    best_pose[:3, 3] = translations[best_index]
    predicted_global = transform_local_to_global(best_pose, local_points)
    errors_sq = torch.sum((predicted_global - scene_points) ** 2, dim=-1)
    best_inliers = errors_sq < threshold_sq

    refined = solve_kabsch_umeyama(local_points[best_inliers], scene_points[best_inliers])
    if refined is not None:
        best_pose = refined
        predicted_global = transform_local_to_global(best_pose, local_points)
        errors_sq = torch.sum((predicted_global - scene_points) ** 2, dim=-1)
        best_inliers = errors_sq < threshold_sq
        best_count = int(best_inliers.sum().item())
    else:
        best_count = int(best_count.item())

    return best_pose, best_count / float(num_points), best_count


def solve_kabsch_umeyama_weighted_batched(
    local_points: torch.Tensor,
    scene_points: torch.Tensor,
    weights: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if local_points.ndim != 3 or scene_points.ndim != 3 or weights.ndim != 2:
        raise ValueError("Expected local/global BxNx3 and weights BxN.")
    if local_points.shape != scene_points.shape or local_points.shape[:2] != weights.shape:
        raise ValueError(
            "Shape mismatch: "
            f"local={tuple(local_points.shape)}, "
            f"global={tuple(scene_points.shape)}, "
            f"weights={tuple(weights.shape)}"
        )

    batch_size = local_points.shape[0]
    device = local_points.device
    dtype = local_points.dtype
    local_points, scene_points, finite = _sanitize_correspondences(local_points, scene_points)
    weights = weights.to(dtype=dtype)
    weights = weights * finite.to(dtype=dtype)
    raw_weight_sum = weights.sum(dim=1)
    weight_sum = raw_weight_sum.clamp(min=1.0)
    valid = raw_weight_sum >= 3.0

    src_mean = (local_points * weights[..., None]).sum(dim=1) / weight_sum[:, None]
    dst_mean = (scene_points * weights[..., None]).sum(dim=1) / weight_sum[:, None]
    src_centered = local_points - src_mean[:, None, :]
    dst_centered = scene_points - dst_mean[:, None, :]
    covariance = src_centered.transpose(1, 2) @ (dst_centered * weights[..., None])

    try:
        u, _, vh = torch.linalg.svd(covariance, full_matrices=False)
    except RuntimeError:
        rotations = torch.eye(3, device=device, dtype=dtype).expand(batch_size, 3, 3).clone()
        translations = torch.zeros((batch_size, 3), device=device, dtype=dtype)
        return rotations, translations, torch.zeros(batch_size, device=device, dtype=torch.bool)

    rotations = vh.transpose(1, 2) @ u.transpose(1, 2)
    det = torch.linalg.det(rotations)
    flip = det < 0
    if flip.any():
        vh = vh.clone()
        vh[flip, -1, :] *= -1
        rotations = vh.transpose(1, 2) @ u.transpose(1, 2)
        det = torch.linalg.det(rotations)

    translations = dst_mean - (rotations @ src_mean.unsqueeze(-1)).squeeze(-1)
    finite = torch.isfinite(rotations).reshape(batch_size, -1).all(dim=1)
    finite &= torch.isfinite(translations).all(dim=1)
    valid &= finite & (det > 0)
    return rotations, translations, valid


def estimate_poses_with_ransac_batched(
    local_points: torch.Tensor,
    scene_points: torch.Tensor,
    num_hypotheses: int,
    inlier_threshold_m: float,
    generator: torch.Generator,
    ransac_backend: str = "kabsch_cuda",
    hypothesis_backend: str = "kabsch_cuda",
    kabsch_cuda_ext=None,
    kabsch_cuda_sweeps: int = 8,
    kabsch_cuda_area_eps: float = 1.0e-10,
    score_chunk: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if local_points.ndim != 3 or scene_points.ndim != 3:
        raise ValueError("Expected batched local/global coordinates with shape BxNx3.")
    if local_points.shape != scene_points.shape:
        raise ValueError(f"Shape mismatch: {tuple(local_points.shape)} vs {tuple(scene_points.shape)}.")

    batch_size, num_points, _ = local_points.shape
    device = local_points.device
    dtype = local_points.dtype
    assert num_points >= 3, f"At least 3 points are required for pose estimation."

    threshold_sq = float(inlier_threshold_m) ** 2
    safe_local_points, safe_scene_points, valid = _sanitize_correspondences(local_points, scene_points)
    valid_counts = valid.sum(dim=1).clamp(min=1)

    sample_indices = torch.randint(
        num_points,
        (batch_size, int(num_hypotheses), 3),
        generator=generator,
        device=device,
    )
    batch_indices = torch.arange(batch_size, device=device)[:, None, None]
    sample_src = safe_local_points[batch_indices, sample_indices].reshape(batch_size * int(num_hypotheses), 3, 3)
    sample_dst = safe_scene_points[batch_indices, sample_indices].reshape(batch_size * int(num_hypotheses), 3, 3)
    sample_valid = valid[batch_indices, sample_indices].all(dim=-1)
    sample_unique = _triplet_indices_unique(sample_indices)

    hypothesis_backend = str(hypothesis_backend).lower()
    if hypothesis_backend == "kabsch_cuda":
        if kabsch_cuda_ext is None:
            raise RuntimeError("tracking.ransac_hypothesis_backend='kabsch_cuda' requires the CUDA extension.")
        if not local_points.is_cuda:
            raise RuntimeError("tracking.ransac_hypothesis_backend='kabsch_cuda' requires CUDA tensors.")
        rotations, translations, hypothesis_valid = kabsch_cuda_ext.horn_kabsch_forward(
            sample_src,
            sample_dst,
            int(kabsch_cuda_sweeps),
            float(kabsch_cuda_area_eps),
        )
        finite = torch.isfinite(rotations).reshape(rotations.shape[0], -1).all(dim=1)
        finite &= torch.isfinite(translations).all(dim=1)
        hypothesis_valid &= finite
    elif hypothesis_backend == "torch":
        rotations, translations, hypothesis_valid = solve_kabsch_umeyama_batched(
            sample_src,
            sample_dst,
            area_eps=float(kabsch_cuda_area_eps),
        )
    else:
        raise ValueError(f"Unknown RANSAC hypothesis backend: {hypothesis_backend!r}")

    rotations = rotations.reshape(batch_size, int(num_hypotheses), 3, 3)
    translations = translations.reshape(batch_size, int(num_hypotheses), 3)
    hypothesis_valid = hypothesis_valid.reshape(batch_size, int(num_hypotheses))
    hypothesis_valid &= sample_valid & sample_unique
    frame_has_hypothesis = hypothesis_valid.any(dim=1)

    ransac_backend = str(ransac_backend).lower()
    if ransac_backend == "kabsch_cuda":
        counts_by_hypothesis = score_hypotheses_kabsch_cuda(
            local_points,
            scene_points,
            rotations,
            translations,
            threshold_sq,
            kabsch_cuda_ext,
        )
    elif ransac_backend == "torch":
        score_chunk = max(1, int(score_chunk))
        counts_by_hypothesis = torch.empty((batch_size, int(num_hypotheses)), device=device, dtype=torch.long)
        local_expanded = safe_local_points[:, None]
        global_expanded = safe_scene_points[:, None]
        valid_expanded = valid[:, None]
        for start in range(0, int(num_hypotheses), score_chunk):
            end = min(int(num_hypotheses), start + score_chunk)
            predicted_global = torch.matmul(local_expanded, rotations[:, start:end].transpose(-1, -2))
            predicted_global = predicted_global + translations[:, start:end, None, :]
            errors_sq = torch.sum((predicted_global - global_expanded) ** 2, dim=-1)
            inliers = (errors_sq < threshold_sq) & valid_expanded
            counts_by_hypothesis[:, start:end] = inliers.sum(dim=-1)
    else:
        raise ValueError(f"Unknown RANSAC scoring backend: {ransac_backend!r}")

    counts_by_hypothesis = torch.where(
        hypothesis_valid,
        counts_by_hypothesis,
        torch.full_like(counts_by_hypothesis, -1),
    )
    _, best_indices = torch.max(counts_by_hypothesis, dim=1)
    frame_indices = torch.arange(batch_size, device=device)

    poses = torch.eye(4, device=device, dtype=dtype).expand(batch_size, 4, 4).clone()
    if frame_has_hypothesis.any():
        active_indices = frame_indices[frame_has_hypothesis]
        active_best = best_indices[frame_has_hypothesis]
        poses[frame_has_hypothesis, :3, :3] = rotations[active_indices, active_best]
        poses[frame_has_hypothesis, :3, 3] = translations[active_indices, active_best]

    predicted_global = torch.matmul(safe_local_points, poses[:, :3, :3].transpose(1, 2)) + poses[:, None, :3, 3]
    errors_sq = torch.sum((predicted_global - safe_scene_points) ** 2, dim=-1)
    inliers = (errors_sq < threshold_sq) & valid & frame_has_hypothesis[:, None]
    refined_rotations, refined_translations, refined_valid = solve_kabsch_umeyama_weighted_batched(
        safe_local_points,
        safe_scene_points,
        inliers,
    )
    if refined_valid.any():
        poses[refined_valid, :3, :3] = refined_rotations[refined_valid]
        poses[refined_valid, :3, 3] = refined_translations[refined_valid]
        predicted_global = torch.matmul(safe_local_points, poses[:, :3, :3].transpose(1, 2)) + poses[:, None, :3, 3]
        errors_sq = torch.sum((predicted_global - safe_scene_points) ** 2, dim=-1)
        inliers = (errors_sq < threshold_sq) & valid

    counts = inliers.sum(dim=1).long()
    counts = torch.where(frame_has_hypothesis, counts, torch.full_like(counts, -1))
    ratios = counts.float() / valid_counts.float()
    ratios = torch.where(frame_has_hypothesis, ratios, torch.zeros_like(ratios))
    return poses, ratios, counts
