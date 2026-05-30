#include <torch/extension.h>

#include <vector>

std::vector<torch::Tensor> horn_kabsch_forward_cuda(
    torch::Tensor src,
    torch::Tensor dst,
    int sweeps,
    double area_eps);

torch::Tensor score_hypotheses_forward_cuda(
    torch::Tensor local,
    torch::Tensor scene,
    torch::Tensor rotations,
    torch::Tensor translations,
    double threshold_sq);

std::vector<torch::Tensor> horn_kabsch_forward(
    torch::Tensor src,
    torch::Tensor dst,
    int sweeps,
    double area_eps) {
  TORCH_CHECK(src.is_cuda(), "src must be a CUDA tensor");
  TORCH_CHECK(dst.is_cuda(), "dst must be a CUDA tensor");
  TORCH_CHECK(src.dtype() == torch::kFloat32, "src must be float32");
  TORCH_CHECK(dst.dtype() == torch::kFloat32, "dst must be float32");
  TORCH_CHECK(src.dim() == 3 && src.size(1) == 3 && src.size(2) == 3,
              "src must have shape Hx3x3");
  TORCH_CHECK(dst.sizes() == src.sizes(), "dst must have the same shape as src");
  return horn_kabsch_forward_cuda(src.contiguous(), dst.contiguous(), sweeps, area_eps);
}

torch::Tensor score_hypotheses_forward(
    torch::Tensor local,
    torch::Tensor scene,
    torch::Tensor rotations,
    torch::Tensor translations,
    double threshold_sq) {
  TORCH_CHECK(local.is_cuda(), "local must be a CUDA tensor");
  TORCH_CHECK(scene.is_cuda(), "scene must be a CUDA tensor");
  TORCH_CHECK(rotations.is_cuda(), "rotations must be a CUDA tensor");
  TORCH_CHECK(translations.is_cuda(), "translations must be a CUDA tensor");
  TORCH_CHECK(local.dtype() == torch::kFloat32, "local must be float32");
  TORCH_CHECK(scene.dtype() == torch::kFloat32, "scene must be float32");
  TORCH_CHECK(rotations.dtype() == torch::kFloat32, "rotations must be float32");
  TORCH_CHECK(translations.dtype() == torch::kFloat32, "translations must be float32");
  TORCH_CHECK(local.dim() == 3 && local.size(2) == 3, "local must have shape BxNx3");
  TORCH_CHECK(scene.sizes() == local.sizes(), "scene must have the same shape as local");
  TORCH_CHECK(
      rotations.dim() == 4 && rotations.size(0) == local.size(0) &&
          rotations.size(2) == 3 && rotations.size(3) == 3,
      "rotations must have shape BxHx3x3");
  TORCH_CHECK(
      translations.dim() == 3 && translations.size(0) == local.size(0) &&
          translations.size(1) == rotations.size(1) && translations.size(2) == 3,
      "translations must have shape BxHx3");
  return score_hypotheses_forward_cuda(
      local.contiguous(),
      scene.contiguous(),
      rotations.contiguous(),
      translations.contiguous(),
      threshold_sq);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("horn_kabsch_forward", &horn_kabsch_forward,
        "Batched 3-point Kabsch via Horn/Jacobi CUDA");
  m.def("score_hypotheses_forward", &score_hypotheses_forward,
        "Batched RANSAC hypothesis scoring CUDA");
}
