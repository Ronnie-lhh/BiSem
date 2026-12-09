#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>

namespace {

constexpr int kWarpSize = 32;
constexpr int kMTile = 4;
constexpr int kNTile = 16;
constexpr int kBigMTile = 8;
constexpr int kBigNTile = 16;
constexpr int kSubWarpSize = 8;
constexpr int kQuantThreads = 256;

__device__ __forceinline__ int pack_s8x4(
    signed char x0,
    signed char x1,
    signed char x2,
    signed char x3) {
  unsigned int value = static_cast<unsigned char>(x0) |
      (static_cast<unsigned int>(static_cast<unsigned char>(x1)) << 8) |
      (static_cast<unsigned int>(static_cast<unsigned char>(x2)) << 16) |
      (static_cast<unsigned int>(static_cast<unsigned char>(x3)) << 24);
  return static_cast<int>(value);
}

__device__ __forceinline__ int load_s8x4(const int8_t* input, int input_offset) {
  return *reinterpret_cast<const int*>(input + input_offset);
}

__device__ __forceinline__ signed char quant_s8(float value, float scale) {
  int q = __float2int_rn(value * scale);
  q = max(-128, min(127, q));
  return static_cast<signed char>(q);
}

__device__ __forceinline__ int unpack_weight(unsigned char packed_weight) {
  signed char w0 = static_cast<signed char>((packed_weight & 0x03) - 2);
  signed char w1 = static_cast<signed char>(((packed_weight >> 2) & 0x03) - 2);
  signed char w2 = static_cast<signed char>(((packed_weight >> 4) & 0x03) - 2);
  signed char w3 = static_cast<signed char>(((packed_weight >> 6) & 0x03) - 2);
  return pack_s8x4(w0, w1, w2, w3);
}

__device__ __forceinline__ int unpack_w1(unsigned char packed_weight, int shift) {
  unsigned int bits = (packed_weight >> shift) & 0x0f;
  unsigned int expanded =
      (bits & 0x01) |
      ((bits & 0x02) << 7) |
      ((bits & 0x04) << 14) |
      ((bits & 0x08) << 21);
  return static_cast<int>(0xffffffffu ^ (expanded * 0xfeu));
}

__device__ __forceinline__ int dot4(
    const int8_t* input,
    int input_offset,
    int packed_weight,
    int acc) {
  return __dp4a(load_s8x4(input, input_offset), packed_weight, acc);
}

template <bool kWeight1>
__device__ __forceinline__ int dot_group(
    const int8_t* input,
    int row_offset,
    const int8_t* qweight,
    int n,
    int groups,
    int p,
    int acc) {
  const unsigned char* packed = reinterpret_cast<const unsigned char*>(qweight);
  unsigned char weight = packed[n * groups + p];
  if constexpr (kWeight1) {
    int input_offset = row_offset + p * 8;
    acc = dot4(input, input_offset, unpack_w1(weight, 0), acc);
    return dot4(input, input_offset + 4, unpack_w1(weight, 4), acc);
  } else {
    return dot4(input, row_offset + p * 4, unpack_weight(weight), acc);
  }
}

__device__ __forceinline__ int warp_sum(int value) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return value;
}

__device__ __forceinline__ int subwarp_sum(int value) {
#pragma unroll
  for (int offset = kSubWarpSize / 2; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset, kSubWarpSize);
  }
  return value;
}

__global__ void activation_quant_int8_kernel(
    const float* __restrict__ input,
    int8_t* __restrict__ output,
    float* __restrict__ scale,
    int K) {
  __shared__ float partial[kQuantThreads];

  int m = blockIdx.x;
  int tid = threadIdx.x;
  const float* row = input + m * K;
  int K4 = K / 4;

  float max_abs = 0.0f;
  const float4* row4 = reinterpret_cast<const float4*>(row);
  for (int k = tid; k < K4; k += kQuantThreads) {
    float4 value = row4[k];
    max_abs = fmaxf(max_abs, fabsf(value.x));
    max_abs = fmaxf(max_abs, fabsf(value.y));
    max_abs = fmaxf(max_abs, fabsf(value.z));
    max_abs = fmaxf(max_abs, fabsf(value.w));
  }

  partial[tid] = max_abs;
  __syncthreads();

#pragma unroll
  for (int stride = kQuantThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      partial[tid] = fmaxf(partial[tid], partial[tid + stride]);
    }
    __syncthreads();
  }

  float row_scale = 127.0f / fmaxf(partial[0], 1e-5f);
  if (tid == 0) {
    scale[m] = row_scale;
  }

  int8_t* out_row = output + m * K;
  int* out4 = reinterpret_cast<int*>(out_row);
  for (int k = tid; k < K4; k += kQuantThreads) {
    float4 value = row4[k];
    out4[k] = pack_s8x4(
        quant_s8(value.x, row_scale),
        quant_s8(value.y, row_scale),
        quant_s8(value.z, row_scale),
        quant_s8(value.w, row_scale));
  }
}

__global__ void gelu_quant_int8_kernel(
    const float* __restrict__ input,
    int8_t* __restrict__ output,
    float* __restrict__ scale,
    int K) {
  __shared__ float partial[kQuantThreads];

  int m = blockIdx.x;
  int tid = threadIdx.x;
  const float* row = input + m * K;
  int K4 = K / 4;

  float max_abs = 0.0f;
  const float4* row4 = reinterpret_cast<const float4*>(row);
  for (int k = tid; k < K4; k += kQuantThreads) {
    float4 value = row4[k];
    value.x = 0.5f * value.x * (1.0f + erff(value.x * 0.7071067811865476f));
    value.y = 0.5f * value.y * (1.0f + erff(value.y * 0.7071067811865476f));
    value.z = 0.5f * value.z * (1.0f + erff(value.z * 0.7071067811865476f));
    value.w = 0.5f * value.w * (1.0f + erff(value.w * 0.7071067811865476f));
    max_abs = fmaxf(max_abs, fabsf(value.x));
    max_abs = fmaxf(max_abs, fabsf(value.y));
    max_abs = fmaxf(max_abs, fabsf(value.z));
    max_abs = fmaxf(max_abs, fabsf(value.w));
  }

  partial[tid] = max_abs;
  __syncthreads();

#pragma unroll
  for (int stride = kQuantThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      partial[tid] = fmaxf(partial[tid], partial[tid + stride]);
    }
    __syncthreads();
  }

  float row_scale = 127.0f / fmaxf(partial[0], 1e-5f);
  if (tid == 0) {
    scale[m] = row_scale;
  }

  int8_t* out_row = output + m * K;
  int* out4 = reinterpret_cast<int*>(out_row);
  for (int k = tid; k < K4; k += kQuantThreads) {
    float4 value = row4[k];
    value.x = 0.5f * value.x * (1.0f + erff(value.x * 0.7071067811865476f));
    value.y = 0.5f * value.y * (1.0f + erff(value.y * 0.7071067811865476f));
    value.z = 0.5f * value.z * (1.0f + erff(value.z * 0.7071067811865476f));
    value.w = 0.5f * value.w * (1.0f + erff(value.w * 0.7071067811865476f));
    out4[k] = pack_s8x4(
        quant_s8(value.x, row_scale),
        quant_s8(value.y, row_scale),
        quant_s8(value.z, row_scale),
        quant_s8(value.w, row_scale));
  }
}

__global__ void layernorm_quant_int8_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int8_t* __restrict__ output,
    float* __restrict__ scale,
    int K,
    float eps) {
  __shared__ float partial_sum[kQuantThreads];
  __shared__ float partial_sq[kQuantThreads];
  __shared__ float partial_max[kQuantThreads];

  int m = blockIdx.x;
  int tid = threadIdx.x;
  const float* row = input + m * K;
  int K4 = K / 4;

  float sum = 0.0f;
  float sq_sum = 0.0f;
  const float4* row4 = reinterpret_cast<const float4*>(row);
  for (int k = tid; k < K4; k += kQuantThreads) {
    float4 value = row4[k];
    sum += value.x + value.y + value.z + value.w;
    sq_sum += value.x * value.x + value.y * value.y + value.z * value.z + value.w * value.w;
  }

  partial_sum[tid] = sum;
  partial_sq[tid] = sq_sum;
  __syncthreads();

#pragma unroll
  for (int stride = kQuantThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      partial_sum[tid] += partial_sum[tid + stride];
      partial_sq[tid] += partial_sq[tid + stride];
    }
    __syncthreads();
  }

  float mean = partial_sum[0] / K;
  float variance = fmaxf(partial_sq[0] / K - mean * mean, 0.0f);
  float inv_std = rsqrtf(variance + eps);

  const float4* weight4 = reinterpret_cast<const float4*>(weight);
  const float4* bias4 = reinterpret_cast<const float4*>(bias);
  float max_abs = 0.0f;
  for (int k = tid; k < K4; k += kQuantThreads) {
    float4 value = row4[k];
    float4 gamma = weight4[k];
    float4 beta = bias4[k];
    value.x = (value.x - mean) * inv_std * gamma.x + beta.x;
    value.y = (value.y - mean) * inv_std * gamma.y + beta.y;
    value.z = (value.z - mean) * inv_std * gamma.z + beta.z;
    value.w = (value.w - mean) * inv_std * gamma.w + beta.w;
    max_abs = fmaxf(max_abs, fabsf(value.x));
    max_abs = fmaxf(max_abs, fabsf(value.y));
    max_abs = fmaxf(max_abs, fabsf(value.z));
    max_abs = fmaxf(max_abs, fabsf(value.w));
  }

  partial_max[tid] = max_abs;
  __syncthreads();

#pragma unroll
  for (int stride = kQuantThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      partial_max[tid] = fmaxf(partial_max[tid], partial_max[tid + stride]);
    }
    __syncthreads();
  }

  float row_scale = 127.0f / fmaxf(partial_max[0], 1e-5f);
  if (tid == 0) {
    scale[m] = row_scale;
  }

  int8_t* out_row = output + m * K;
  int* out4 = reinterpret_cast<int*>(out_row);
  for (int k = tid; k < K4; k += kQuantThreads) {
    float4 value = row4[k];
    float4 gamma = weight4[k];
    float4 beta = bias4[k];
    value.x = (value.x - mean) * inv_std * gamma.x + beta.x;
    value.y = (value.y - mean) * inv_std * gamma.y + beta.y;
    value.z = (value.z - mean) * inv_std * gamma.z + beta.z;
    value.w = (value.w - mean) * inv_std * gamma.w + beta.w;
    out4[k] = pack_s8x4(
        quant_s8(value.x, row_scale),
        quant_s8(value.y, row_scale),
        quant_s8(value.z, row_scale),
        quant_s8(value.w, row_scale));
  }
}

__global__ void int8mm_epilogue_kernel(
    const int32_t* __restrict__ input,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int M,
    int N,
    int has_bias) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = M * N;
  if (idx >= total) {
    return;
  }

  int m = idx / N;
  int n = idx - m * N;
  float value = static_cast<float>(input[idx]) / x_scale[m] * w_scale[0];
  if (has_bias) {
    value += bias[n];
  }
  output[idx] = value;
}

template <bool kWeight1>
__global__ void bilinear_kernel_m1(
    const int8_t* __restrict__ input,
    const int8_t* __restrict__ qweight,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int N,
    int K,
    int has_bias) {
  __shared__ int partial[16][16];

  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int m = blockIdx.y;
  int n = blockIdx.x * 16 + ty;
  int groups = kWeight1 ? K / 8 : K / 4;

  int acc = 0;
  if (n < N) {
    for (int p = tx; p < groups; p += 16) {
      acc = dot_group<kWeight1>(input, m * K, qweight, n, groups, p, acc);
    }
  }

  partial[ty][tx] = acc;
  __syncthreads();

  if (tx == 0 && n < N) {
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      sum += partial[ty][i];
    }
    float value = static_cast<float>(sum) / x_scale[m] * w_scale[0];
    if (has_bias) {
      value += bias[n];
    }
    output[m * N + n] = value;
  }
}

template <bool kWeight1>
__global__ void bilinear_kernel_m4(
    const int8_t* __restrict__ input,
    const int8_t* __restrict__ qweight,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int M,
    int N,
    int K,
    int has_bias) {
  int lane = threadIdx.x;
  int n = blockIdx.x * kNTile + threadIdx.y;
  int m0 = blockIdx.y * kMTile;
  int groups = kWeight1 ? K / 8 : K / 4;

  int acc0 = 0;
  int acc1 = 0;
  int acc2 = 0;
  int acc3 = 0;

  if (n < N) {
    if (m0 + kMTile <= M) {
      for (int p = lane; p < groups; p += kWarpSize) {
        acc0 = dot_group<kWeight1>(input, (m0 + 0) * K, qweight, n, groups, p, acc0);
        acc1 = dot_group<kWeight1>(input, (m0 + 1) * K, qweight, n, groups, p, acc1);
        acc2 = dot_group<kWeight1>(input, (m0 + 2) * K, qweight, n, groups, p, acc2);
        acc3 = dot_group<kWeight1>(input, (m0 + 3) * K, qweight, n, groups, p, acc3);
      }
    } else {
      for (int p = lane; p < groups; p += kWarpSize) {
        if (m0 + 0 < M) {
          acc0 = dot_group<kWeight1>(input, (m0 + 0) * K, qweight, n, groups, p, acc0);
        }
        if (m0 + 1 < M) {
          acc1 = dot_group<kWeight1>(input, (m0 + 1) * K, qweight, n, groups, p, acc1);
        }
        if (m0 + 2 < M) {
          acc2 = dot_group<kWeight1>(input, (m0 + 2) * K, qweight, n, groups, p, acc2);
        }
        if (m0 + 3 < M) {
          acc3 = dot_group<kWeight1>(input, (m0 + 3) * K, qweight, n, groups, p, acc3);
        }
      }
    }
  }

  acc0 = warp_sum(acc0);
  acc1 = warp_sum(acc1);
  acc2 = warp_sum(acc2);
  acc3 = warp_sum(acc3);

  if (lane == 0 && n < N) {
    float scale = w_scale[0];
    float bias_value = has_bias ? bias[n] : 0.0f;
    if (m0 + 0 < M) {
      output[(m0 + 0) * N + n] =
          static_cast<float>(acc0) / x_scale[m0 + 0] * scale + bias_value;
    }
    if (m0 + 1 < M) {
      output[(m0 + 1) * N + n] =
          static_cast<float>(acc1) / x_scale[m0 + 1] * scale + bias_value;
    }
    if (m0 + 2 < M) {
      output[(m0 + 2) * N + n] =
          static_cast<float>(acc2) / x_scale[m0 + 2] * scale + bias_value;
    }
    if (m0 + 3 < M) {
      output[(m0 + 3) * N + n] =
          static_cast<float>(acc3) / x_scale[m0 + 3] * scale + bias_value;
    }
  }
}

template <bool kWeight1>
__global__ void bilinear_kernel_m8_sub8(
    const int8_t* __restrict__ input,
    const int8_t* __restrict__ qweight,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int M,
    int N,
    int K,
    int has_bias) {
  int lane = threadIdx.x;
  int n = blockIdx.x * kBigNTile + threadIdx.y;
  int m0 = blockIdx.y * kBigMTile;
  int groups = kWeight1 ? K / 8 : K / 4;

  int acc0 = 0;
  int acc1 = 0;
  int acc2 = 0;
  int acc3 = 0;
  int acc4 = 0;
  int acc5 = 0;
  int acc6 = 0;
  int acc7 = 0;

  if (n < N) {
    if (m0 + kBigMTile <= M) {
      for (int p = lane; p < groups; p += kSubWarpSize) {
        acc0 = dot_group<kWeight1>(input, (m0 + 0) * K, qweight, n, groups, p, acc0);
        acc1 = dot_group<kWeight1>(input, (m0 + 1) * K, qweight, n, groups, p, acc1);
        acc2 = dot_group<kWeight1>(input, (m0 + 2) * K, qweight, n, groups, p, acc2);
        acc3 = dot_group<kWeight1>(input, (m0 + 3) * K, qweight, n, groups, p, acc3);
        acc4 = dot_group<kWeight1>(input, (m0 + 4) * K, qweight, n, groups, p, acc4);
        acc5 = dot_group<kWeight1>(input, (m0 + 5) * K, qweight, n, groups, p, acc5);
        acc6 = dot_group<kWeight1>(input, (m0 + 6) * K, qweight, n, groups, p, acc6);
        acc7 = dot_group<kWeight1>(input, (m0 + 7) * K, qweight, n, groups, p, acc7);
      }
    } else {
      for (int p = lane; p < groups; p += kSubWarpSize) {
        if (m0 + 0 < M) {
          acc0 = dot_group<kWeight1>(input, (m0 + 0) * K, qweight, n, groups, p, acc0);
        }
        if (m0 + 1 < M) {
          acc1 = dot_group<kWeight1>(input, (m0 + 1) * K, qweight, n, groups, p, acc1);
        }
        if (m0 + 2 < M) {
          acc2 = dot_group<kWeight1>(input, (m0 + 2) * K, qweight, n, groups, p, acc2);
        }
        if (m0 + 3 < M) {
          acc3 = dot_group<kWeight1>(input, (m0 + 3) * K, qweight, n, groups, p, acc3);
        }
        if (m0 + 4 < M) {
          acc4 = dot_group<kWeight1>(input, (m0 + 4) * K, qweight, n, groups, p, acc4);
        }
        if (m0 + 5 < M) {
          acc5 = dot_group<kWeight1>(input, (m0 + 5) * K, qweight, n, groups, p, acc5);
        }
        if (m0 + 6 < M) {
          acc6 = dot_group<kWeight1>(input, (m0 + 6) * K, qweight, n, groups, p, acc6);
        }
        if (m0 + 7 < M) {
          acc7 = dot_group<kWeight1>(input, (m0 + 7) * K, qweight, n, groups, p, acc7);
        }
      }
    }
  }

  acc0 = subwarp_sum(acc0);
  acc1 = subwarp_sum(acc1);
  acc2 = subwarp_sum(acc2);
  acc3 = subwarp_sum(acc3);
  acc4 = subwarp_sum(acc4);
  acc5 = subwarp_sum(acc5);
  acc6 = subwarp_sum(acc6);
  acc7 = subwarp_sum(acc7);

  if (lane == 0 && n < N) {
    float scale = w_scale[0];
    float bias_value = has_bias ? bias[n] : 0.0f;
    if (m0 + 0 < M) {
      output[(m0 + 0) * N + n] =
          static_cast<float>(acc0) / x_scale[m0 + 0] * scale + bias_value;
    }
    if (m0 + 1 < M) {
      output[(m0 + 1) * N + n] =
          static_cast<float>(acc1) / x_scale[m0 + 1] * scale + bias_value;
    }
    if (m0 + 2 < M) {
      output[(m0 + 2) * N + n] =
          static_cast<float>(acc2) / x_scale[m0 + 2] * scale + bias_value;
    }
    if (m0 + 3 < M) {
      output[(m0 + 3) * N + n] =
          static_cast<float>(acc3) / x_scale[m0 + 3] * scale + bias_value;
    }
    if (m0 + 4 < M) {
      output[(m0 + 4) * N + n] =
          static_cast<float>(acc4) / x_scale[m0 + 4] * scale + bias_value;
    }
    if (m0 + 5 < M) {
      output[(m0 + 5) * N + n] =
          static_cast<float>(acc5) / x_scale[m0 + 5] * scale + bias_value;
    }
    if (m0 + 6 < M) {
      output[(m0 + 6) * N + n] =
          static_cast<float>(acc6) / x_scale[m0 + 6] * scale + bias_value;
    }
    if (m0 + 7 < M) {
      output[(m0 + 7) * N + n] =
          static_cast<float>(acc7) / x_scale[m0 + 7] * scale + bias_value;
    }
  }
}

template <int kK, int kGroups>
__device__ __forceinline__ int dot_group_w1p58_large(
    const int8_t* input,
    int m,
    const int8_t* qweight,
    int n,
    int p,
    int acc) {
  const unsigned char* packed = reinterpret_cast<const unsigned char*>(qweight);
  unsigned char weight = packed[n * kGroups + p];
  return dot4(input, m * kK + p * 4, unpack_weight(weight), acc);
}

template <int kK, int kGroups>
__global__ void bilinear_w1p58_large_kernel(
    const int8_t* __restrict__ input,
    const int8_t* __restrict__ qweight,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int M,
    int N,
    int has_bias) {
  int lane = threadIdx.x;
  int n = blockIdx.x * kBigNTile + threadIdx.y;
  int m0 = blockIdx.y * kBigMTile;

  int acc0 = 0;
  int acc1 = 0;
  int acc2 = 0;
  int acc3 = 0;
  int acc4 = 0;
  int acc5 = 0;
  int acc6 = 0;
  int acc7 = 0;

  if (m0 + kBigMTile <= M) {
#pragma unroll 4
    for (int p = lane; p < kGroups; p += kSubWarpSize) {
      acc0 = dot_group_w1p58_large<kK, kGroups>(input, m0 + 0, qweight, n, p, acc0);
      acc1 = dot_group_w1p58_large<kK, kGroups>(input, m0 + 1, qweight, n, p, acc1);
      acc2 = dot_group_w1p58_large<kK, kGroups>(input, m0 + 2, qweight, n, p, acc2);
      acc3 = dot_group_w1p58_large<kK, kGroups>(input, m0 + 3, qweight, n, p, acc3);
      acc4 = dot_group_w1p58_large<kK, kGroups>(input, m0 + 4, qweight, n, p, acc4);
      acc5 = dot_group_w1p58_large<kK, kGroups>(input, m0 + 5, qweight, n, p, acc5);
      acc6 = dot_group_w1p58_large<kK, kGroups>(input, m0 + 6, qweight, n, p, acc6);
      acc7 = dot_group_w1p58_large<kK, kGroups>(input, m0 + 7, qweight, n, p, acc7);
    }
  } else {
#pragma unroll 4
    for (int p = lane; p < kGroups; p += kSubWarpSize) {
      if (m0 + 0 < M) {
        acc0 = dot_group_w1p58_large<kK, kGroups>(input, m0 + 0, qweight, n, p, acc0);
      }
      if (m0 + 1 < M) {
        acc1 = dot_group_w1p58_large<kK, kGroups>(input, m0 + 1, qweight, n, p, acc1);
      }
      if (m0 + 2 < M) {
        acc2 = dot_group_w1p58_large<kK, kGroups>(input, m0 + 2, qweight, n, p, acc2);
      }
      if (m0 + 3 < M) {
        acc3 = dot_group_w1p58_large<kK, kGroups>(input, m0 + 3, qweight, n, p, acc3);
      }
      if (m0 + 4 < M) {
        acc4 = dot_group_w1p58_large<kK, kGroups>(input, m0 + 4, qweight, n, p, acc4);
      }
      if (m0 + 5 < M) {
        acc5 = dot_group_w1p58_large<kK, kGroups>(input, m0 + 5, qweight, n, p, acc5);
      }
      if (m0 + 6 < M) {
        acc6 = dot_group_w1p58_large<kK, kGroups>(input, m0 + 6, qweight, n, p, acc6);
      }
      if (m0 + 7 < M) {
        acc7 = dot_group_w1p58_large<kK, kGroups>(input, m0 + 7, qweight, n, p, acc7);
      }
    }
  }

  acc0 = subwarp_sum(acc0);
  acc1 = subwarp_sum(acc1);
  acc2 = subwarp_sum(acc2);
  acc3 = subwarp_sum(acc3);
  acc4 = subwarp_sum(acc4);
  acc5 = subwarp_sum(acc5);
  acc6 = subwarp_sum(acc6);
  acc7 = subwarp_sum(acc7);

  if (lane == 0) {
    float scale = w_scale[0];
    float bias_value = has_bias ? bias[n] : 0.0f;
    if (m0 + 0 < M) {
      output[(m0 + 0) * N + n] =
          static_cast<float>(acc0) / x_scale[m0 + 0] * scale + bias_value;
    }
    if (m0 + 1 < M) {
      output[(m0 + 1) * N + n] =
          static_cast<float>(acc1) / x_scale[m0 + 1] * scale + bias_value;
    }
    if (m0 + 2 < M) {
      output[(m0 + 2) * N + n] =
          static_cast<float>(acc2) / x_scale[m0 + 2] * scale + bias_value;
    }
    if (m0 + 3 < M) {
      output[(m0 + 3) * N + n] =
          static_cast<float>(acc3) / x_scale[m0 + 3] * scale + bias_value;
    }
    if (m0 + 4 < M) {
      output[(m0 + 4) * N + n] =
          static_cast<float>(acc4) / x_scale[m0 + 4] * scale + bias_value;
    }
    if (m0 + 5 < M) {
      output[(m0 + 5) * N + n] =
          static_cast<float>(acc5) / x_scale[m0 + 5] * scale + bias_value;
    }
    if (m0 + 6 < M) {
      output[(m0 + 6) * N + n] =
          static_cast<float>(acc6) / x_scale[m0 + 6] * scale + bias_value;
    }
    if (m0 + 7 < M) {
      output[(m0 + 7) * N + n] =
          static_cast<float>(acc7) / x_scale[m0 + 7] * scale + bias_value;
    }
  }
}

}  // namespace

std::vector<torch::Tensor> activation_quant_int8_cuda(torch::Tensor input) {
  int M = input.size(0);
  int K = input.size(1);
  auto qinput = torch::empty({M, K}, input.options().dtype(torch::kInt8));
  auto scale = torch::empty({M}, input.options().dtype(torch::kFloat32));

  activation_quant_int8_kernel<<<
      M,
      kQuantThreads,
      0,
      at::cuda::getCurrentCUDAStream()>>>(
      input.data_ptr<float>(),
      qinput.data_ptr<int8_t>(),
      scale.data_ptr<float>(),
      K);

  return {qinput, scale};
}

std::vector<torch::Tensor> gelu_quant_int8_cuda(torch::Tensor input) {
  int M = input.size(0);
  int K = input.size(1);
  auto qinput = torch::empty({M, K}, input.options().dtype(torch::kInt8));
  auto scale = torch::empty({M}, input.options().dtype(torch::kFloat32));

  gelu_quant_int8_kernel<<<
      M,
      kQuantThreads,
      0,
      at::cuda::getCurrentCUDAStream()>>>(
      input.data_ptr<float>(),
      qinput.data_ptr<int8_t>(),
      scale.data_ptr<float>(),
      K);

  return {qinput, scale};
}

std::vector<torch::Tensor> layernorm_quant_int8_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    double eps) {
  int M = input.size(0);
  int K = input.size(1);
  auto qinput = torch::empty({M, K}, input.options().dtype(torch::kInt8));
  auto scale = torch::empty({M}, input.options().dtype(torch::kFloat32));

  layernorm_quant_int8_kernel<<<
      M,
      kQuantThreads,
      0,
      at::cuda::getCurrentCUDAStream()>>>(
      input.data_ptr<float>(),
      weight.data_ptr<float>(),
      bias.data_ptr<float>(),
      qinput.data_ptr<int8_t>(),
      scale.data_ptr<float>(),
      K,
      static_cast<float>(eps));

  return {qinput, scale};
}

torch::Tensor int8mm_epilogue_cuda(
    torch::Tensor input,
    torch::Tensor x_scale,
    torch::Tensor w_scale,
    torch::Tensor bias) {
  int M = input.size(0);
  int N = input.size(1);
  auto output = torch::empty({M, N}, x_scale.options().dtype(torch::kFloat32));
  int threads = 256;
  int blocks = (M * N + threads - 1) / threads;

  int8mm_epilogue_kernel<<<
      blocks,
      threads,
      0,
      at::cuda::getCurrentCUDAStream()>>>(
      input.data_ptr<int32_t>(),
      x_scale.data_ptr<float>(),
      w_scale.data_ptr<float>(),
      bias.data_ptr<float>(),
      output.data_ptr<float>(),
      M,
      N,
      bias.numel() > 0);

  return output;
}

template <int kK, int kGroups>
void launch_w1p58_large(
    torch::Tensor input,
    torch::Tensor qweight,
    torch::Tensor x_scale,
    torch::Tensor w_scale,
    torch::Tensor bias,
    torch::Tensor output,
    int M,
    int N) {
  dim3 block(kSubWarpSize, kBigNTile);
  dim3 grid(N / kBigNTile, (M + kBigMTile - 1) / kBigMTile);
  bilinear_w1p58_large_kernel<kK, kGroups><<<
      grid,
      block,
      0,
      at::cuda::getCurrentCUDAStream()>>>(
      input.data_ptr<int8_t>(),
      qweight.data_ptr<int8_t>(),
      x_scale.data_ptr<float>(),
      w_scale.data_ptr<float>(),
      bias.data_ptr<float>(),
      output.data_ptr<float>(),
      M,
      N,
      bias.numel() > 0);
}

template <bool kWeight1>
torch::Tensor bilinear_forward_impl(
    torch::Tensor input,
    torch::Tensor qweight,
    torch::Tensor x_scale,
    torch::Tensor w_scale,
    torch::Tensor bias) {
  int M = input.size(0);
  int K = input.size(1);
  int N = qweight.size(0);
  auto output = torch::empty({M, N}, input.options().dtype(torch::kFloat32));
  bool use_m8_shape = (K == 512 && N == 512) || (K == 768 && N == 768);

  if constexpr (!kWeight1) {
    if (K == 768 && (N == 2304 || N == 3072)) {
      launch_w1p58_large<768, 192>(input, qweight, x_scale, w_scale, bias, output, M, N);
      return output;
    }
    if (K == 3072 && N == 768) {
      launch_w1p58_large<3072, 768>(input, qweight, x_scale, w_scale, bias, output, M, N);
      return output;
    }
  }

  dim3 block(kWarpSize, kNTile);
  dim3 grid((N + kNTile - 1) / kNTile, (M + kMTile - 1) / kMTile);

  if (!use_m8_shape && N <= 512 && K <= 1024) {
    dim3 small_block(16, 16);
    dim3 small_grid((N + 15) / 16, M);
    bilinear_kernel_m1<kWeight1><<<
        small_grid,
        small_block,
        0,
        at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<int8_t>(),
        qweight.data_ptr<int8_t>(),
        x_scale.data_ptr<float>(),
        w_scale.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        K,
        bias.numel() > 0);
  } else if (use_m8_shape || N >= 1536 || K >= 1536) {
    dim3 big_block(kSubWarpSize, kBigNTile);
    dim3 big_grid((N + kBigNTile - 1) / kBigNTile, (M + kBigMTile - 1) / kBigMTile);
    bilinear_kernel_m8_sub8<kWeight1><<<
        big_grid,
        big_block,
        0,
        at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<int8_t>(),
        qweight.data_ptr<int8_t>(),
        x_scale.data_ptr<float>(),
        w_scale.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M,
        N,
        K,
        bias.numel() > 0);
  } else {
    bilinear_kernel_m4<kWeight1><<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<int8_t>(),
        qweight.data_ptr<int8_t>(),
        x_scale.data_ptr<float>(),
        w_scale.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M,
        N,
        K,
        bias.numel() > 0);
  }

  return output;
}

template <bool kWeight1>
torch::Tensor bilinear_forward_float_impl(
    torch::Tensor input,
    torch::Tensor qweight,
    torch::Tensor w_scale,
    torch::Tensor bias) {
  auto quantized = activation_quant_int8_cuda(input);
  return bilinear_forward_impl<kWeight1>(
      quantized[0],
      qweight,
      quantized[1],
      w_scale,
      bias);
}

torch::Tensor bilinear_w1p58_forward_cuda(
    torch::Tensor input,
    torch::Tensor qweight,
    torch::Tensor x_scale,
    torch::Tensor w_scale,
    torch::Tensor bias) {
  return bilinear_forward_impl<false>(input, qweight, x_scale, w_scale, bias);
}

torch::Tensor bilinear_w1p58_forward_float_cuda(
    torch::Tensor input,
    torch::Tensor qweight,
    torch::Tensor w_scale,
    torch::Tensor bias) {
  return bilinear_forward_float_impl<false>(input, qweight, w_scale, bias);
}

torch::Tensor bilinear_w1_forward_cuda(
    torch::Tensor input,
    torch::Tensor qweight,
    torch::Tensor x_scale,
    torch::Tensor w_scale,
    torch::Tensor bias) {
  return bilinear_forward_impl<true>(input, qweight, x_scale, w_scale, bias);
}

torch::Tensor bilinear_w1_forward_float_cuda(
    torch::Tensor input,
    torch::Tensor qweight,
    torch::Tensor w_scale,
    torch::Tensor bias) {
  return bilinear_forward_float_impl<true>(input, qweight, w_scale, bias);
}
