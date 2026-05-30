import argparse
import sys
import time
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from benchmark_horn_cuda import (  # noqa: E402
    count_above,
    cuda_time,
    load_extension,
    random_rotations,
    rotation_angle_error_deg,
    summarize,
    torch_kabsch,
)


def make_correspondences(batch: int, points: int, noise: float, outlier_fraction: float, device: torch.device):
    local = torch.randn(batch, points, 3, device=device)
    gt_rot = random_rotations(batch, device)
    gt_trans = torch.randn(batch, 3, device=device)
    scene = torch.matmul(local, gt_rot.transpose(1, 2)) + gt_trans[:, None, :]
    if noise > 0.0:
        scene = scene + noise * torch.randn_like(scene)
    if outlier_fraction > 0.0:
        outlier_mask = torch.rand(batch, points, device=device) < outlier_fraction
        scene[outlier_mask] = torch.randn_like(scene[outlier_mask]) * 3.0
    return local.contiguous(), scene.contiguous(), gt_rot, gt_trans


def gather_samples(local, scene, hypotheses, generator):
    batch, points, _ = local.shape
    sample_idx = torch.randint(points, (batch, hypotheses, 3), generator=generator, device=local.device)
    batch_idx = torch.arange(batch, device=local.device)[:, None, None]
    sample_src = local[batch_idx, sample_idx].reshape(batch * hypotheses, 3, 3)
    sample_dst = scene[batch_idx, sample_idx].reshape(batch * hypotheses, 3, 3)
    return sample_src.contiguous(), sample_dst.contiguous()


def score_hypotheses_torch(local, scene, rotations, translations, threshold, score_chunk):
    batch, hypotheses = rotations.shape[:2]
    threshold_sq = threshold * threshold
    counts = torch.empty(batch, hypotheses, device=local.device, dtype=torch.long)
    for start in range(0, hypotheses, score_chunk):
        end = min(hypotheses, start + score_chunk)
        pred = torch.matmul(local[:, None], rotations[:, start:end].transpose(-1, -2))
        pred = pred + translations[:, start:end, None, :]
        errors_sq = torch.sum((pred - scene[:, None]) ** 2, dim=-1)
        counts[:, start:end] = (errors_sq < threshold_sq).sum(dim=-1)
    return counts


def score_hypotheses_cuda(ext, local, scene, rotations, translations, threshold):
    return ext.score_hypotheses_forward(local, scene, rotations, translations, threshold * threshold)


def refine_pose(local, scene, rotations, translations, threshold):
    threshold_sq = threshold * threshold
    pred = torch.matmul(local, rotations.transpose(1, 2)) + translations[:, None, :]
    inliers = torch.sum((pred - scene) ** 2, dim=-1) < threshold_sq
    refined_rot, refined_trans, refined_valid = weighted_kabsch(local, scene, inliers)
    rotations = rotations.clone()
    translations = translations.clone()
    if refined_valid.any():
        rotations[refined_valid] = refined_rot[refined_valid]
        translations[refined_valid] = refined_trans[refined_valid]
    pred = torch.matmul(local, rotations.transpose(1, 2)) + translations[:, None, :]
    final_counts = (torch.sum((pred - scene) ** 2, dim=-1) < threshold_sq).sum(dim=1)
    return rotations, translations, final_counts


def weighted_kabsch(src, dst, weights):
    batch = src.shape[0]
    dtype = src.dtype
    weights = weights.to(dtype=dtype)
    weight_sum = weights.sum(dim=1).clamp(min=1.0)
    valid = weight_sum >= 3.0
    src_mean = (src * weights[..., None]).sum(dim=1) / weight_sum[:, None]
    dst_mean = (dst * weights[..., None]).sum(dim=1) / weight_sum[:, None]
    src_centered = src - src_mean[:, None]
    dst_centered = dst - dst_mean[:, None]
    covariance = src_centered.transpose(1, 2) @ (dst_centered * weights[..., None])
    u, _, vh = torch.linalg.svd(covariance, full_matrices=False)
    rotations = vh.transpose(1, 2) @ u.transpose(1, 2)
    det = torch.linalg.det(rotations)
    flip = det < 0
    if flip.any():
        vh = vh.clone()
        vh[flip, -1, :] *= -1
        rotations = vh.transpose(1, 2) @ u.transpose(1, 2)
        det = torch.linalg.det(rotations)
    translations = dst_mean - (rotations @ src_mean.unsqueeze(-1)).squeeze(-1)
    finite = torch.isfinite(rotations).reshape(batch, -1).all(dim=1) & torch.isfinite(translations).all(dim=1)
    valid &= finite & (det > 0)
    return rotations, translations, valid


def build_hypotheses_torch(sample_src, sample_dst, batch, hypotheses):
    rotations, translations, valid = torch_kabsch(sample_src, sample_dst)
    return (
        rotations.reshape(batch, hypotheses, 3, 3),
        translations.reshape(batch, hypotheses, 3),
        valid.reshape(batch, hypotheses),
    )


def build_hypotheses_cuda(ext, sample_src, sample_dst, batch, hypotheses, sweeps, area_eps):
    rotations, translations, valid = ext.horn_kabsch_forward(sample_src, sample_dst, sweeps, area_eps)
    return (
        rotations.reshape(batch, hypotheses, 3, 3),
        translations.reshape(batch, hypotheses, 3),
        valid.reshape(batch, hypotheses),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=30)
    parser.add_argument("--points", type=int, default=6346)
    parser.add_argument("--hypotheses", type=int, default=500)
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--noise", type=float, default=0.01)
    parser.add_argument("--outlier_fraction", type=float, default=0.3)
    parser.add_argument("--sweeps", type=int, default=8)
    parser.add_argument("--area_eps", type=float, default=1.0e-10)
    parser.add_argument("--score_chunk", type=int, default=500)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--verbose_build", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark.")
    device = torch.device("cuda")
    torch.manual_seed(7)
    generator = torch.Generator(device=device)
    generator.manual_seed(11)
    ext = load_extension(verbose=args.verbose_build)

    local, scene, gt_rot, gt_trans = make_correspondences(
        args.batch,
        args.points,
        args.noise,
        args.outlier_fraction,
        device,
    )
    sample_src, sample_dst = gather_samples(local, scene, args.hypotheses, generator)

    torch_hyp_time, torch_hyp = cuda_time(
        lambda: build_hypotheses_torch(sample_src, sample_dst, args.batch, args.hypotheses),
        args.warmup,
        args.repeat,
    )
    cuda_hyp_time, cuda_hyp = cuda_time(
        lambda: build_hypotheses_cuda(
            ext,
            sample_src,
            sample_dst,
            args.batch,
            args.hypotheses,
            args.sweeps,
            args.area_eps,
        ),
        args.warmup,
        args.repeat,
    )

    torch_rot, torch_trans, torch_valid = torch_hyp
    cuda_rot, cuda_trans, cuda_valid = cuda_hyp
    valid = torch_valid & cuda_valid
    valid_mismatch = torch.count_nonzero(torch_valid != cuda_valid).item()

    torch_score_time, torch_counts_for_cuda_hyp = cuda_time(
        lambda: score_hypotheses_torch(local, scene, cuda_rot, cuda_trans, args.threshold, args.score_chunk),
        args.warmup,
        args.repeat,
    )
    cuda_score_time, cuda_counts_for_cuda_hyp = cuda_time(
        lambda: score_hypotheses_cuda(ext, local, scene, cuda_rot, cuda_trans, args.threshold),
        args.warmup,
        args.repeat,
    )
    torch_counts_for_torch_hyp = score_hypotheses_torch(
        local,
        scene,
        torch_rot,
        torch_trans,
        args.threshold,
        args.score_chunk,
    )

    score_count_abs_diff = (torch_counts_for_cuda_hyp - cuda_counts_for_cuda_hyp).abs()
    torch_counts = torch.where(torch_valid, torch_counts_for_torch_hyp, torch.full_like(torch_counts_for_torch_hyp, -1))
    cuda_counts = torch.where(cuda_valid, cuda_counts_for_cuda_hyp, torch.full_like(cuda_counts_for_cuda_hyp, -1))
    torch_best_counts, torch_best_idx = torch.max(torch_counts, dim=1)
    cuda_best_counts, cuda_best_idx = torch.max(cuda_counts, dim=1)
    frame_idx = torch.arange(args.batch, device=device)
    torch_best_rot = torch_rot[frame_idx, torch_best_idx]
    torch_best_trans = torch_trans[frame_idx, torch_best_idx]
    cuda_best_rot = cuda_rot[frame_idx, cuda_best_idx]
    cuda_best_trans = cuda_trans[frame_idx, cuda_best_idx]

    torch_ref_rot, torch_ref_trans, torch_ref_counts = refine_pose(
        local,
        scene,
        torch_best_rot,
        torch_best_trans,
        args.threshold,
    )
    cuda_ref_rot, cuda_ref_trans, cuda_ref_counts = refine_pose(
        local,
        scene,
        cuda_best_rot,
        cuda_best_trans,
        args.threshold,
    )

    print(
        f"batch={args.batch} points={args.points} hypotheses={args.hypotheses} "
        f"noise={args.noise} outliers={args.outlier_fraction} threshold={args.threshold}"
    )
    print(f"valid_mismatch={valid_mismatch}")
    print(f"hypothesis_torch_ms={torch_hyp_time * 1000.0:.4f}")
    print(f"hypothesis_cuda_ms={cuda_hyp_time * 1000.0:.4f}")
    print(f"hypothesis_speedup={torch_hyp_time / cuda_hyp_time:.3f}x")
    print(f"score_torch_hyp_ms={torch_score_time * 1000.0:.4f}")
    print(f"score_cuda_hyp_ms={cuda_score_time * 1000.0:.4f}")
    print(f"score_speedup={torch_score_time / cuda_score_time:.3f}x")
    print(f"score_count_abs_diff_max={score_count_abs_diff.max().item()}")
    print(f"score_count_abs_diff_mean={score_count_abs_diff.float().mean().item():.6g}")

    valid_flat = valid.reshape(-1)
    summarize("hyp_rotation_abs_diff", (torch_rot.reshape(-1, 3, 3)[valid_flat] - cuda_rot.reshape(-1, 3, 3)[valid_flat]).abs().amax(dim=(1, 2)))
    summarize("hyp_translation_abs_diff", (torch_trans.reshape(-1, 3)[valid_flat] - cuda_trans.reshape(-1, 3)[valid_flat]).abs().amax(dim=1))

    best_same = torch_best_idx == cuda_best_idx
    print(f"best_idx_same={int(best_same.sum().item())}/{args.batch}")
    print(f"best_count_abs_diff_max={(torch_best_counts - cuda_best_counts).abs().max().item()}")
    print(f"best_count_abs_diff_mean={(torch_best_counts - cuda_best_counts).abs().float().mean().item():.6g}")
    print(f"refined_count_abs_diff_max={(torch_ref_counts - cuda_ref_counts).abs().max().item()}")
    print(f"refined_count_abs_diff_mean={(torch_ref_counts - cuda_ref_counts).abs().float().mean().item():.6g}")

    best_angle = rotation_angle_error_deg(torch_best_rot, cuda_best_rot)
    refined_angle = rotation_angle_error_deg(torch_ref_rot, cuda_ref_rot)
    summarize("best_rotation_angle_diff_deg", best_angle)
    summarize("refined_rotation_angle_diff_deg", refined_angle)
    summarize("best_translation_abs_diff", (torch_best_trans - cuda_best_trans).abs().amax(dim=1))
    summarize("refined_translation_abs_diff", (torch_ref_trans - cuda_ref_trans).abs().amax(dim=1))
    count_above("refined_rotation_angle_diff_deg", refined_angle, [1.0e-3, 1.0e-2, 1.0e-1])
    count_above("refined_translation_abs_diff", (torch_ref_trans - cuda_ref_trans).abs().amax(dim=1), [1.0e-4, 1.0e-3, 1.0e-2])


if __name__ == "__main__":
    main()
