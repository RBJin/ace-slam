import argparse
import time
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


ROOT = Path(__file__).resolve().parent


def load_extension(verbose: bool = False, use_fast_math: bool = False):
    extra_cuda_cflags = ["-O3"]
    if use_fast_math:
        extra_cuda_cflags.append("--use_fast_math")
    return load(
        name=f"kabsch_horn_ext_{'fast' if use_fast_math else 'precise'}",
        sources=[
            str(ROOT / "kabsch_horn_ext.cpp"),
            str(ROOT / "kabsch_horn_kernel.cu"),
        ],
        extra_cuda_cflags=extra_cuda_cflags,
        extra_cflags=["-O3"],
        verbose=verbose,
    )


def torch_kabsch(src: torch.Tensor, dst: torch.Tensor):
    src_mean = src.mean(dim=1, keepdim=True)
    dst_mean = dst.mean(dim=1, keepdim=True)
    src_centered = src - src_mean
    dst_centered = dst - dst_mean
    covariance = src_centered.transpose(1, 2) @ dst_centered
    u, _, vh = torch.linalg.svd(covariance, full_matrices=False)
    rotations = vh.transpose(1, 2) @ u.transpose(1, 2)
    det = torch.linalg.det(rotations)
    flip = det < 0
    if flip.any():
        vh = vh.clone()
        vh[flip, -1, :] *= -1
        rotations = vh.transpose(1, 2) @ u.transpose(1, 2)
        det = torch.linalg.det(rotations)
    translations = dst_mean.squeeze(1) - (rotations @ src_mean.squeeze(1).unsqueeze(-1)).squeeze(-1)
    valid = torch.isfinite(rotations).reshape(rotations.shape[0], -1).all(dim=1)
    valid &= torch.isfinite(translations).all(dim=1) & (det > 0)
    return rotations, translations, valid


def random_rotations(count: int, device: torch.device):
    q, _ = torch.linalg.qr(torch.randn(count, 3, 3, device=device))
    det = torch.linalg.det(q)
    q[det < 0, :, 0] *= -1
    return q


def make_data(count: int, noise: float, device: torch.device, degenerate_fraction: float = 0.0):
    src = torch.randn(count, 3, 3, device=device)
    rotations = random_rotations(count, device)
    translations = torch.randn(count, 3, device=device)
    dst = src @ rotations.transpose(1, 2) + translations[:, None, :]
    if noise > 0.0:
        dst = dst + noise * torch.randn_like(dst)
    if degenerate_fraction > 0.0:
        degenerate = int(round(count * degenerate_fraction))
        if degenerate > 0:
            line = torch.randn(degenerate, 1, 3, device=device)
            direction = torch.randn(degenerate, 1, 3, device=device)
            coeff = torch.tensor([0.0, 1.0, 2.0], device=device).view(1, 3, 1)
            src[:degenerate] = line + coeff * direction
            dst[:degenerate] = src[:degenerate] @ rotations[:degenerate].transpose(1, 2) + translations[:degenerate, None, :]
    return src.contiguous(), dst.contiguous()


def cuda_time(fn, warmup: int, repeat: int):
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeat):
        out = fn()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / repeat
    return elapsed, out


def summarize(name: str, value: torch.Tensor):
    value = value.detach().float().cpu()
    print(
        f"{name}: max={value.max().item():.6g} "
        f"p99={torch.quantile(value, 0.99).item():.6g} "
        f"median={value.median().item():.6g}"
    )


def count_above(name: str, value: torch.Tensor, thresholds):
    value = value.detach().float()
    parts = [f">{threshold:g}={int((value > threshold).sum().item())}" for threshold in thresholds]
    print(f"{name}_counts: " + " ".join(parts))


def rotation_angle_error_deg(reference: torch.Tensor, candidate: torch.Tensor):
    reference = reference.double()
    candidate = candidate.double()
    relative = reference.transpose(1, 2) @ candidate
    trace = relative[:, 0, 0] + relative[:, 1, 1] + relative[:, 2, 2]
    cos_angle = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cos_angle))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=15000)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--sweeps", type=int, default=12)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--degenerate_fraction", type=float, default=0.0)
    parser.add_argument("--area_eps", type=float, default=1.0e-10)
    parser.add_argument("--verbose_build", action="store_true")
    parser.add_argument("--use_fast_math", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark.")
    device = torch.device("cuda")
    torch.manual_seed(1)
    ext = load_extension(verbose=args.verbose_build, use_fast_math=args.use_fast_math)

    src, dst = make_data(args.count, args.noise, device, args.degenerate_fraction)
    torch_time, torch_out = cuda_time(lambda: torch_kabsch(src, dst), args.warmup, args.repeat)
    cuda_time_sec, cuda_out = cuda_time(
        lambda: ext.horn_kabsch_forward(src, dst, args.sweeps, args.area_eps),
        args.warmup,
        args.repeat,
    )

    torch_r, torch_t, torch_valid = torch_out
    cuda_r, cuda_t, cuda_valid = cuda_out
    valid = torch_valid & cuda_valid
    valid_mismatch = torch.count_nonzero(torch_valid != cuda_valid).item()
    print(f"count={args.count} valid={int(valid.sum().item())}/{args.count} sweeps={args.sweeps} noise={args.noise}")
    print(f"valid_mismatch={valid_mismatch}")
    print(f"torch_kabsch_ms={torch_time * 1000.0:.4f}")
    print(f"horn_cuda_ms={cuda_time_sec * 1000.0:.4f}")
    print(f"speedup={torch_time / cuda_time_sec:.3f}x")

    if valid.any():
        rotation_diff = (torch_r[valid] - cuda_r[valid]).abs().amax(dim=(1, 2))
        translation_diff = (torch_t[valid] - cuda_t[valid]).abs().amax(dim=1)
        angle_diff_deg = rotation_angle_error_deg(torch_r[valid], cuda_r[valid])
        summarize("rotation_abs_diff", rotation_diff)
        count_above("rotation_abs_diff", rotation_diff, [1.0e-4, 1.0e-3, 1.0e-2])
        summarize("rotation_angle_diff_deg", angle_diff_deg)
        count_above("rotation_angle_diff_deg", angle_diff_deg, [1.0e-3, 1.0e-2, 1.0e-1])
        summarize("translation_abs_diff", translation_diff)
        count_above("translation_abs_diff", translation_diff, [1.0e-4, 1.0e-3, 1.0e-2])
        identity = torch.eye(3, device=device).expand_as(cuda_r)
        summarize("orthogonality_abs_err", (cuda_r.transpose(1, 2) @ cuda_r - identity).abs().amax(dim=(1, 2)))
        summarize("det_abs_err", (torch.linalg.det(cuda_r[valid]) - 1.0).abs())


if __name__ == "__main__":
    main()
