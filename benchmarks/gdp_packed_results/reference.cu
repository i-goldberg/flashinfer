// One warp per value row. There is no chunk, matrix inverse, gate approximation
// or tensor-core operation in this oracle. Its output stays FP32.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
using bf = __nv_bfloat16;

__device__ __forceinline__ float dot4(float* a, float* b) {
  float x = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) x = fmaf(a[i], b[i], x);
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) x += __shfl_xor_sync(0xffffffffu, x, d);
  return x;
}
__device__ __forceinline__ void load4(float* dst, const bf* src, int lane, bool norm) {
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[i] = float(src[lane + i * 32]);
  if (norm) {
    float inv = 1.f / sqrtf(dot4(dst, dst) + 1.e-6f);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] *= inv;
  }
}

__global__ void sequential(const bf* q, const bf* k, const bf* v, const float* g, const float* beta,
                           const int* cu, const float* initial, float* o, float* final, int H,
                           float scale, bool norm) {
  int lane = threadIdx.x & 31, row = (threadIdx.x >> 5) + 4 * blockIdx.x;
  int h = blockIdx.y, s = blockIdx.z;
  int64_t offset = ((int64_t(s) * H + h) * 64 + row) * 128 + lane;
  float state[4], x[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) state[i] = initial ? initial[offset + i * 32] : 0.f;
  for (int t = cu[s]; t < cu[s + 1]; ++t) {
    int64_t r = int64_t(t) * H + h;
    float decay = g[r];
#pragma unroll
    for (int i = 0; i < 4; ++i) state[i] *= decay;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      int64_t z = (int64_t(t) * 3 + j) * H + h;
      load4(x, k + z * 128, lane, norm);
      float e = beta[z] * (float(v[z * 64 + row]) - dot4(state, x));
#pragma unroll
      for (int i = 0; i < 4; ++i) state[i] = fmaf(e, x[i], state[i]);
    }
    load4(x, q + r * 128, lane, norm);
    float y = dot4(state, x) * scale;
    if (lane == 0) o[r * 64 + row] = y;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) final[offset + i * 32] = state[i];
}
extern "C" int reference(const bf* q, const bf* k, const bf* v, const float* g, const float* beta,
                         const int* cu, const float* initial, float* o, float* final, int H, int N,
                         float scale, int norm, cudaStream_t stream) {
  if (N)
    sequential<<<dim3(16, H, N), 128, 0, stream>>>(q, k, v, g, beta, cu, initial, o, final, H,
                                                   scale, norm);
  return int(cudaGetLastError());
}
