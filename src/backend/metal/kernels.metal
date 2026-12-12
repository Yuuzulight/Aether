#include <metal_stdlib>
using namespace metal;

kernel void aether_rms_norm_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
  threadgroup float shared_sum[256];
  float local_sq = 0.0f;
  for (uint i = tid; i < dim; i += tg_size) {
    float v = x[i];
    local_sq += v * v;
  }
  shared_sum[tid] = local_sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
    if (tid < stride) shared_sum[tid] += shared_sum[tid + stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float inv_rms = rsqrt(shared_sum[0] / float(dim) + eps);
  for (uint i = tid; i < dim; i += tg_size) {
    out[i] = x[i] * inv_rms * w[i];
  }
}

kernel void aether_rope_inplace_f32(
    device float* vec [[buffer(0)]],
    constant uint& num_heads [[buffer(1)]],
    constant uint& head_dim [[buffer(2)]],
    constant float& pos [[buffer(3)]],
    constant float& rope_theta [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  uint half_dim = head_dim / 2;
  uint total_pairs = num_heads * half_dim;
  if (gid >= total_pairs) return;
  uint h = gid / half_dim;
  uint i = gid % half_dim;
  float freq = pow(rope_theta, -float(2 * i) / float(head_dim));
  float angle = pos * freq;
  float c = cos(angle);
  float s = sin(angle);
  uint base = h * head_dim;
  float x0 = vec[base + i];
  float x1 = vec[base + i + half_dim];
  vec[base + i] = x0 * c - x1 * s;
  vec[base + i + half_dim] = x0 * s + x1 * c;
}

kernel void aether_matvec_f32(
    device const float* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint row [[thread_position_in_grid]]) {
  if (row >= rows) return;
  device const float* rp = w + ulong(row) * ulong(cols);
  float acc = 0.0f;
  for (uint c = 0; c < cols; ++c) {
    acc = fma(rp[c], x[c], acc);
  }
  out[row] = acc;
}

kernel void aether_matvec_bf16(
    device const ushort* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint row [[thread_position_in_grid]]) {
  if (row >= rows) return;
  device const ushort* rp = w + ulong(row) * ulong(cols);
  float acc = 0.0f;
  for (uint c = 0; c < cols; ++c) {
    float wf = as_type<float>(uint(rp[c]) << 16);
    acc = fma(wf, x[c], acc);
  }
  out[row] = acc;
}

kernel void aether_matvec_f16(
    device const half* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint row [[thread_position_in_grid]]) {
  if (row >= rows) return;
  device const half* rp = w + ulong(row) * ulong(cols);
  float acc = 0.0f;
  for (uint c = 0; c < cols; ++c) {
    acc = fma(float(rp[c]), x[c], acc);
  }
  out[row] = acc;
}

kernel void aether_matvec_aq8_0(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint row [[thread_position_in_grid]]) {
  if (row >= rows) return;
  uint nblk = cols / 32;
  device const uchar* rp = w + ulong(row) * ulong(nblk) * 34ul;
  float acc = 0.0f;
  for (uint b = 0; b < nblk; ++b) {
    device const uchar* bp = rp + ulong(b) * 34ul;
    half d_h = *(device const half*)bp;
    float d = float(d_h);
    device const char* qs = (device const char*)(bp + 2);
    float bsum = 0.0f;
    for (uint i = 0; i < 32; ++i) {
      bsum = fma(float(qs[i]), x[b * 32 + i], bsum);
    }
    acc = fma(d, bsum, acc);
  }
  out[row] = acc;
}

kernel void aether_matvec_aq4_0(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint row [[thread_position_in_grid]]) {
  if (row >= rows) return;
  uint nblk = cols / 32;
  device const uchar* rp = w + ulong(row) * ulong(nblk) * 18ul;
  float acc = 0.0f;
  for (uint b = 0; b < nblk; ++b) {
    device const uchar* bp = rp + ulong(b) * 18ul;
    half d_h = *(device const half*)bp;
    float d = float(d_h);
    device const uchar* qs = bp + 2;
    float bsum = 0.0f;
    for (uint i = 0; i < 16; ++i) {
      int q0 = int(qs[i] & 0x0Fu) - 8;
      int q1 = int(qs[i] >> 4) - 8;
      bsum = fma(float(q0), x[b * 32 + i], bsum);
      bsum = fma(float(q1), x[b * 32 + i + 16], bsum);
    }
    acc = fma(d, bsum, acc);
  }
  out[row] = acc;
}

kernel void aether_add_inplace_f32(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
  if (i < n) dst[i] += src[i];
}

kernel void aether_swiglu_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
  if (i < n) {
    float g = gate[i];
    float silu = g / (1.0f + exp(-g));
    out[i] = silu * up[i];
  }
}

kernel void aether_gqa_attention_f32(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& num_q_heads [[buffer(4)]],
    constant uint& num_kv_heads [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    constant uint& seq_len [[buffer(7)]],
    uint qh [[thread_position_in_grid]]) {
  if (qh >= num_q_heads) return;
  uint group = max(1u, num_q_heads / num_kv_heads);
  uint kvh = min(num_kv_heads - 1, qh / group);
  float scale = rsqrt(float(head_dim));
  uint kv_stride = num_kv_heads * head_dim;

  float max_s = -1e30f;
  for (uint t = 0; t < seq_len; ++t) {
    device const float* kp = k_cache + ulong(t) * kv_stride + ulong(kvh) * head_dim;
    float dot = 0.0f;
    for (uint d = 0; d < head_dim; ++d) dot += q[qh * head_dim + d] * kp[d];
    max_s = max(max_s, dot * scale);
  }

  float denom = 0.0f;
  for (uint d = 0; d < head_dim; ++d) out[qh * head_dim + d] = 0.0f;
  for (uint t = 0; t < seq_len; ++t) {
    device const float* kp = k_cache + ulong(t) * kv_stride + ulong(kvh) * head_dim;
    device const float* vp = v_cache + ulong(t) * kv_stride + ulong(kvh) * head_dim;
    float dot = 0.0f;
    for (uint d = 0; d < head_dim; ++d) dot += q[qh * head_dim + d] * kp[d];
    float w = exp(dot * scale - max_s);
    denom += w;
    for (uint d = 0; d < head_dim; ++d) out[qh * head_dim + d] += w * vp[d];
  }
  float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  for (uint d = 0; d < head_dim; ++d) out[qh * head_dim + d] *= inv;
}
