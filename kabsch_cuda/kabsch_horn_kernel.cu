#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace {

__device__ __forceinline__ float sqr(float x) {
  return x * x;
}

__device__ __forceinline__ void write_invalid_hypothesis(
    float* __restrict__ rotations,
    float* __restrict__ translations,
    bool* __restrict__ valid,
    int idx) {
  valid[idx] = false;
  const int rot_base = idx * 9;
  rotations[rot_base + 0] = 1.0f;
  rotations[rot_base + 1] = 0.0f;
  rotations[rot_base + 2] = 0.0f;
  rotations[rot_base + 3] = 0.0f;
  rotations[rot_base + 4] = 1.0f;
  rotations[rot_base + 5] = 0.0f;
  rotations[rot_base + 6] = 0.0f;
  rotations[rot_base + 7] = 0.0f;
  rotations[rot_base + 8] = 1.0f;

  const int trans_base = idx * 3;
  translations[trans_base + 0] = 0.0f;
  translations[trans_base + 1] = 0.0f;
  translations[trans_base + 2] = 0.0f;
}

__device__ __forceinline__ void jacobi_rotate(float a[4][4], float v[4][4], int p, int q) {
  const float apq = a[p][q];
  if (fabsf(apq) < 1.0e-20f) {
    return;
  }

  const float app = a[p][p];
  const float aqq = a[q][q];
  const float tau = (aqq - app) / (2.0f * apq);
  const float sign_tau = tau >= 0.0f ? 1.0f : -1.0f;
  const float t = sign_tau / (fabsf(tau) + sqrtf(1.0f + tau * tau));
  const float c = rsqrtf(1.0f + t * t);
  const float s = t * c;

  for (int k = 0; k < 4; ++k) {
    if (k == p || k == q) {
      continue;
    }
    const float akp = a[k][p];
    const float akq = a[k][q];
    const float new_kp = c * akp - s * akq;
    const float new_kq = s * akp + c * akq;
    a[k][p] = new_kp;
    a[p][k] = new_kp;
    a[k][q] = new_kq;
    a[q][k] = new_kq;
  }

  const float new_app = c * c * app - 2.0f * s * c * apq + s * s * aqq;
  const float new_aqq = s * s * app + 2.0f * s * c * apq + c * c * aqq;
  a[p][p] = new_app;
  a[q][q] = new_aqq;
  a[p][q] = 0.0f;
  a[q][p] = 0.0f;

  for (int k = 0; k < 4; ++k) {
    const float vkp = v[k][p];
    const float vkq = v[k][q];
    v[k][p] = c * vkp - s * vkq;
    v[k][q] = s * vkp + c * vkq;
  }
}

__global__ void horn_kabsch_kernel(
    const float* __restrict__ src,
    const float* __restrict__ dst,
    float* __restrict__ rotations,
    float* __restrict__ translations,
    bool* __restrict__ valid,
    int count,
    int sweeps,
    float area_eps) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) {
    return;
  }

  const int base = idx * 9;
  const float p1x = src[base + 0];
  const float p1y = src[base + 1];
  const float p1z = src[base + 2];
  const float p2x = src[base + 3];
  const float p2y = src[base + 4];
  const float p2z = src[base + 5];
  const float p3x = src[base + 6];
  const float p3y = src[base + 7];
  const float p3z = src[base + 8];

  const float q1x = dst[base + 0];
  const float q1y = dst[base + 1];
  const float q1z = dst[base + 2];
  const float q2x = dst[base + 3];
  const float q2y = dst[base + 4];
  const float q2z = dst[base + 5];
  const float q3x = dst[base + 6];
  const float q3y = dst[base + 7];
  const float q3z = dst[base + 8];

  const bool finite_input =
      isfinite(p1x) && isfinite(p1y) && isfinite(p1z) &&
      isfinite(p2x) && isfinite(p2y) && isfinite(p2z) &&
      isfinite(p3x) && isfinite(p3y) && isfinite(p3z) &&
      isfinite(q1x) && isfinite(q1y) && isfinite(q1z) &&
      isfinite(q2x) && isfinite(q2y) && isfinite(q2z) &&
      isfinite(q3x) && isfinite(q3y) && isfinite(q3z);
  if (!finite_input) {
    write_invalid_hypothesis(rotations, translations, valid, idx);
    return;
  }

  const float e1x = p2x - p1x;
  const float e1y = p2y - p1y;
  const float e1z = p2z - p1z;
  const float e2x = p3x - p1x;
  const float e2y = p3y - p1y;
  const float e2z = p3z - p1z;
  const float cx = e1y * e2z - e1z * e2y;
  const float cy = e1z * e2x - e1x * e2z;
  const float cz = e1x * e2y - e1y * e2x;
  const float src_area_sq = cx * cx + cy * cy + cz * cz;

  const float f1x = q2x - q1x;
  const float f1y = q2y - q1y;
  const float f1z = q2z - q1z;
  const float f2x = q3x - q1x;
  const float f2y = q3y - q1y;
  const float f2z = q3z - q1z;
  const float dx = f1y * f2z - f1z * f2y;
  const float dy = f1z * f2x - f1x * f2z;
  const float dz = f1x * f2y - f1y * f2x;
  const float dst_area_sq = dx * dx + dy * dy + dz * dz;

  const bool is_valid = src_area_sq > area_eps && dst_area_sq > area_eps;
  valid[idx] = is_valid;
  if (!is_valid) {
    write_invalid_hypothesis(rotations, translations, valid, idx);
    return;
  }

  const float pmx = (p1x + p2x + p3x) / 3.0f;
  const float pmy = (p1y + p2y + p3y) / 3.0f;
  const float pmz = (p1z + p2z + p3z) / 3.0f;
  const float qmx = (q1x + q2x + q3x) / 3.0f;
  const float qmy = (q1y + q2y + q3y) / 3.0f;
  const float qmz = (q1z + q2z + q3z) / 3.0f;

  const float a1x = p1x - pmx;
  const float a1y = p1y - pmy;
  const float a1z = p1z - pmz;
  const float a2x = p2x - pmx;
  const float a2y = p2y - pmy;
  const float a2z = p2z - pmz;
  const float a3x = p3x - pmx;
  const float a3y = p3y - pmy;
  const float a3z = p3z - pmz;

  const float b1x = q1x - qmx;
  const float b1y = q1y - qmy;
  const float b1z = q1z - qmz;
  const float b2x = q2x - qmx;
  const float b2y = q2y - qmy;
  const float b2z = q2z - qmz;
  const float b3x = q3x - qmx;
  const float b3y = q3y - qmy;
  const float b3z = q3z - qmz;

  const float sxx = a1x * b1x + a2x * b2x + a3x * b3x;
  const float sxy = a1x * b1y + a2x * b2y + a3x * b3y;
  const float sxz = a1x * b1z + a2x * b2z + a3x * b3z;
  const float syx = a1y * b1x + a2y * b2x + a3y * b3x;
  const float syy = a1y * b1y + a2y * b2y + a3y * b3y;
  const float syz = a1y * b1z + a2y * b2z + a3y * b3z;
  const float szx = a1z * b1x + a2z * b2x + a3z * b3x;
  const float szy = a1z * b1y + a2z * b2y + a3z * b3y;
  const float szz = a1z * b1z + a2z * b2z + a3z * b3z;

  float n[4][4];
  n[0][0] = sxx + syy + szz;
  n[0][1] = syz - szy;
  n[0][2] = szx - sxz;
  n[0][3] = sxy - syx;
  n[1][0] = n[0][1];
  n[1][1] = sxx - syy - szz;
  n[1][2] = sxy + syx;
  n[1][3] = szx + sxz;
  n[2][0] = n[0][2];
  n[2][1] = n[1][2];
  n[2][2] = -sxx + syy - szz;
  n[2][3] = syz + szy;
  n[3][0] = n[0][3];
  n[3][1] = n[1][3];
  n[3][2] = n[2][3];
  n[3][3] = -sxx - syy + szz;

  float eigvec[4][4];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      eigvec[r][c] = r == c ? 1.0f : 0.0f;
    }
  }

  for (int sweep = 0; sweep < sweeps; ++sweep) {
    jacobi_rotate(n, eigvec, 0, 1);
    jacobi_rotate(n, eigvec, 0, 2);
    jacobi_rotate(n, eigvec, 0, 3);
    jacobi_rotate(n, eigvec, 1, 2);
    jacobi_rotate(n, eigvec, 1, 3);
    jacobi_rotate(n, eigvec, 2, 3);
  }

  int best = 0;
  float best_eval = n[0][0];
  if (n[1][1] > best_eval) {
    best = 1;
    best_eval = n[1][1];
  }
  if (n[2][2] > best_eval) {
    best = 2;
    best_eval = n[2][2];
  }
  if (n[3][3] > best_eval) {
    best = 3;
  }

  float qw = eigvec[0][best];
  float qx = eigvec[1][best];
  float qy = eigvec[2][best];
  float qz = eigvec[3][best];
  const float qnorm = rsqrtf(qw * qw + qx * qx + qy * qy + qz * qz + 1.0e-20f);
  qw *= qnorm;
  qx *= qnorm;
  qy *= qnorm;
  qz *= qnorm;

  const float r00 = 1.0f - 2.0f * (qy * qy + qz * qz);
  const float r01 = 2.0f * (qx * qy - qz * qw);
  const float r02 = 2.0f * (qx * qz + qy * qw);
  const float r10 = 2.0f * (qx * qy + qz * qw);
  const float r11 = 1.0f - 2.0f * (qx * qx + qz * qz);
  const float r12 = 2.0f * (qy * qz - qx * qw);
  const float r20 = 2.0f * (qx * qz - qy * qw);
  const float r21 = 2.0f * (qy * qz + qx * qw);
  const float r22 = 1.0f - 2.0f * (qx * qx + qy * qy);

  const int rot_base = idx * 9;
  rotations[rot_base + 0] = r00;
  rotations[rot_base + 1] = r01;
  rotations[rot_base + 2] = r02;
  rotations[rot_base + 3] = r10;
  rotations[rot_base + 4] = r11;
  rotations[rot_base + 5] = r12;
  rotations[rot_base + 6] = r20;
  rotations[rot_base + 7] = r21;
  rotations[rot_base + 8] = r22;

  const int trans_base = idx * 3;
  translations[trans_base + 0] = qmx - (r00 * pmx + r01 * pmy + r02 * pmz);
  translations[trans_base + 1] = qmy - (r10 * pmx + r11 * pmy + r12 * pmz);
  translations[trans_base + 2] = qmz - (r20 * pmx + r21 * pmy + r22 * pmz);
}

__global__ void score_hypotheses_kernel(
    const float* __restrict__ local,
    const float* __restrict__ scene,
    const float* __restrict__ rotations,
    const float* __restrict__ translations,
    int64_t* __restrict__ counts,
    int batch_size,
    int num_points,
    int num_hypotheses,
    float threshold_sq) {
  const int batch_idx = blockIdx.x;
  const int hypothesis_idx = blockIdx.y;
  if (batch_idx >= batch_size || hypothesis_idx >= num_hypotheses) {
    return;
  }

  const int rotation_base = (batch_idx * num_hypotheses + hypothesis_idx) * 9;
  const float r00 = rotations[rotation_base + 0];
  const float r01 = rotations[rotation_base + 1];
  const float r02 = rotations[rotation_base + 2];
  const float r10 = rotations[rotation_base + 3];
  const float r11 = rotations[rotation_base + 4];
  const float r12 = rotations[rotation_base + 5];
  const float r20 = rotations[rotation_base + 6];
  const float r21 = rotations[rotation_base + 7];
  const float r22 = rotations[rotation_base + 8];

  const int translation_base = (batch_idx * num_hypotheses + hypothesis_idx) * 3;
  const float tx = translations[translation_base + 0];
  const float ty = translations[translation_base + 1];
  const float tz = translations[translation_base + 2];

  int local_count = 0;
  for (int point_idx = threadIdx.x; point_idx < num_points; point_idx += blockDim.x) {
    const int point_base = (batch_idx * num_points + point_idx) * 3;
    const float x = local[point_base + 0];
    const float y = local[point_base + 1];
    const float z = local[point_base + 2];
    const float sx = scene[point_base + 0];
    const float sy = scene[point_base + 1];
    const float sz = scene[point_base + 2];

    const float px = x * r00 + y * r01 + z * r02 + tx;
    const float py = x * r10 + y * r11 + z * r12 + ty;
    const float pz = x * r20 + y * r21 + z * r22 + tz;
    const float dx = px - sx;
    const float dy = py - sy;
    const float dz = pz - sz;
    const float error_sq = dx * dx + dy * dy + dz * dz;
    local_count += error_sq < threshold_sq;
  }

  __shared__ int shared_counts[256];
  shared_counts[threadIdx.x] = local_count;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared_counts[threadIdx.x] += shared_counts[threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    counts[batch_idx * num_hypotheses + hypothesis_idx] = static_cast<int64_t>(shared_counts[0]);
  }
}

}  // namespace

std::vector<torch::Tensor> horn_kabsch_forward_cuda(
    torch::Tensor src,
    torch::Tensor dst,
    int sweeps,
    double area_eps) {
  const int count = src.size(0);
  auto rotations = torch::empty({count, 3, 3}, src.options());
  auto translations = torch::empty({count, 3}, src.options());
  auto valid = torch::empty({count}, src.options().dtype(torch::kBool));

  const int threads = 128;
  const int blocks = (count + threads - 1) / threads;
  horn_kabsch_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      src.data_ptr<float>(),
      dst.data_ptr<float>(),
      rotations.data_ptr<float>(),
      translations.data_ptr<float>(),
      valid.data_ptr<bool>(),
      count,
      sweeps,
      static_cast<float>(area_eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return {rotations, translations, valid};
}

torch::Tensor score_hypotheses_forward_cuda(
    torch::Tensor local,
    torch::Tensor scene,
    torch::Tensor rotations,
    torch::Tensor translations,
    double threshold_sq) {
  const int batch_size = local.size(0);
  const int num_points = local.size(1);
  const int num_hypotheses = rotations.size(1);
  auto counts = torch::empty(
      {batch_size, num_hypotheses},
      local.options().dtype(torch::kLong));

  const int threads = 256;
  dim3 blocks(batch_size, num_hypotheses);
  score_hypotheses_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      local.data_ptr<float>(),
      scene.data_ptr<float>(),
      rotations.data_ptr<float>(),
      translations.data_ptr<float>(),
      counts.data_ptr<int64_t>(),
      batch_size,
      num_points,
      num_hypotheses,
      static_cast<float>(threshold_sq));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return counts;
}
