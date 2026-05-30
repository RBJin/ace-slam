import os
from pathlib import Path


_EXTENSIONS = {}


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load_kabsch_cuda_extension(verbose: bool = False, use_fast_math: bool = False):
    from torch.utils.cpp_extension import load

    use_fast_math = bool(use_fast_math or _env_flag("ACESLAM_KABSCH_CUDA_USE_FAST_MATH", False))
    cache_key = bool(use_fast_math)
    if cache_key in _EXTENSIONS:
        return _EXTENSIONS[cache_key]

    repo_root = Path(__file__).resolve().parents[1]
    source_dir = repo_root / "kabsch_cuda"
    sources = [
        str(source_dir / "kabsch_horn_ext.cpp"),
        str(source_dir / "kabsch_horn_kernel.cu"),
    ]
    if "TORCH_CUDA_ARCH_LIST" not in os.environ:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6"
    extra_cuda_cflags = ["-O3"]
    if use_fast_math:
        extra_cuda_cflags.append("--use_fast_math")
    _EXTENSIONS[cache_key] = load(
        name=f"aceslam_kabsch_horn_ext_{'fast' if use_fast_math else 'precise'}",
        sources=sources,
        extra_cuda_cflags=extra_cuda_cflags,
        extra_cflags=["-O3"],
        verbose=verbose,
    )
    return _EXTENSIONS[cache_key]
