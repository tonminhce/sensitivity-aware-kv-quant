// Project Mnemosyne — Phase 6 / 7 Apple Metal Compute Shaders (MSL 3.1)
//
// Target hardware: Apple Silicon M-series (M4 unified memory, 32-thread SIMDgroups).
// Every numerical kernel mirrors mnemosyne-cpu / mnemosyne-quant Tier-2 semantics:
//   - Accumulate reductions in float (FP32) to prevent FP16 catastrophic overflow/loss.
//   - SplitHalf and Interleaved RoPE pairing conventions.
//   - Fused dequantize+dot for F16, BF16, Q8_0 (34B/32), and Q4_0 (18B/32).

#include <metal_stdlib>
using namespace metal;

// -----------------------------------------------------------------------------
// 1. Elementwise Kernels
// -----------------------------------------------------------------------------

kernel void add_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& len [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < len) {
        out[gid] = a[gid] + b[gid];
    }
}

kernel void mul_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& len [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < len) {
        out[gid] = a[gid] * b[gid];
    }
}

kernel void silu_f32(
    device const float* a [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& len [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < len) {
        float x = a[gid];
        out[gid] = x / (1.0f + exp(-x));
    }
}

// -----------------------------------------------------------------------------
// 2. Row Reductions: RMSNorm & Stable Softmax
// -----------------------------------------------------------------------------

// Note on reductions: threadgroup reduction kernels (rmsnorm_f32, softmax_f32,
// matvec_*) declare `threadgroup float shared[256]`, requiring dispatch
// callers to pass a power-of-2 `tg_size <= 256` (typically 256 on Apple M-series).

kernel void rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& hidden [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    constant uint& has_weight [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float partial[256];
    uint base = row * hidden;

    float sum_sq = 0.0f;
    for (uint i = tid; i < hidden; i += tg_size) {
        float v = x[base + i];
        sum_sq += v * v;
    }
    partial[tid] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float scale = rsqrt(partial[0] / float(hidden) + eps);
    for (uint i = tid; i < hidden; i += tg_size) {
        float w = has_weight ? weight[i] : 1.0f;
        out[base + i] = x[base + i] * scale * w;
    }
}

kernel void softmax_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& axis_len [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float shared[256];
    uint base = row * axis_len;

    float local_max = -INFINITY;
    for (uint i = tid; i < axis_len; i += tg_size) {
        local_max = fmax(local_max, x[base + i]);
    }
    shared[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] = fmax(shared[tid], shared[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_max = shared[0];

    float local_sum = 0.0f;
    for (uint i = tid; i < axis_len; i += tg_size) {
        float e = exp(x[base + i] - row_max);
        out[base + i] = e;
        local_sum += e;
    }
    shared[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sum = 1.0f / shared[0];
    for (uint i = tid; i < axis_len; i += tg_size) {
        out[base + i] *= inv_sum;
    }
}

// -----------------------------------------------------------------------------
// 3. Rotary Position Embeddings (SplitHalf & Interleaved)
// -----------------------------------------------------------------------------

kernel void rope_split_half_f32(
    device float* data [[buffer(0)]],
    constant uint& n_heads [[buffer(1)]],
    constant uint& seq_len [[buffer(2)]],
    constant uint& head_dim [[buffer(3)]],
    constant uint& rotary_dim [[buffer(4)]],
    constant uint& pos_offset [[buffer(5)]],
    constant float& base_theta [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint half_dim = rotary_dim / 2;
    uint j = gid.x;
    uint s = gid.y;
    uint h = gid.z;
    if (j >= half_dim || s >= seq_len || h >= n_heads) {
        return;
    }
    float pos = float(pos_offset + s);
    float freq = pow(base_theta, -2.0f * float(j) / float(rotary_dim));
    float angle = pos * freq;
    float c = cos(angle);
    float sn = sin(angle);
    uint idx_base = (h * seq_len + s) * head_dim;
    float x1 = data[idx_base + j];
    float x2 = data[idx_base + j + half_dim];
    data[idx_base + j] = x1 * c - x2 * sn;
    data[idx_base + j + half_dim] = x2 * c + x1 * sn;
}

kernel void rope_interleaved_f32(
    device float* data [[buffer(0)]],
    constant uint& n_heads [[buffer(1)]],
    constant uint& seq_len [[buffer(2)]],
    constant uint& head_dim [[buffer(3)]],
    constant uint& rotary_dim [[buffer(4)]],
    constant uint& pos_offset [[buffer(5)]],
    constant float& base_theta [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint half_dim = rotary_dim / 2;
    uint j = gid.x;
    uint s = gid.y;
    uint h = gid.z;
    if (j >= half_dim || s >= seq_len || h >= n_heads) {
        return;
    }
    float pos = float(pos_offset + s);
    float freq = pow(base_theta, -2.0f * float(j) / float(rotary_dim));
    float angle = pos * freq;
    float c = cos(angle);
    float sn = sin(angle);
    uint idx_base = (h * seq_len + s) * head_dim;
    uint i0 = 2 * j;
    uint i1 = i0 + 1;
    float x0 = data[idx_base + i0];
    float x1 = data[idx_base + i1];
    data[idx_base + i0] = x0 * c - x1 * sn;
    data[idx_base + i1] = x1 * c + x0 * sn;
}

// -----------------------------------------------------------------------------
// 4. Dense & Quantized Linear / Matmul / Matvec Kernels
// -----------------------------------------------------------------------------

kernel void matmul_f32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint row = gid.y;
    if (row >= M || col >= N) {
        return;
    }
    float acc = 0.0f;
    for (uint k = 0; k < K; ++k) {
        acc += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = acc;
}

kernel void matvec_f32(
    device const float* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& out_features [[buffer(3)]],
    constant uint& in_features [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (row >= out_features) {
        return;
    }
    threadgroup float shared[256];
    ulong base = ulong(row) * ulong(in_features);
    float acc = 0.0f;
    for (uint k = tid; k < in_features; k += tg_size) {
        acc += W[base + ulong(k)] * x[k];
    }
    shared[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        y[row] = shared[0];
    }
}

kernel void matvec_f16_f32(
    device const half* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& out_features [[buffer(3)]],
    constant uint& in_features [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (row >= out_features) {
        return;
    }
    threadgroup float shared[256];
    ulong base = ulong(row) * ulong(in_features);
    float acc = 0.0f;
    for (uint k = tid; k < in_features; k += tg_size) {
        acc += float(W[base + ulong(k)]) * x[k];
    }
    shared[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        y[row] = shared[0];
    }
}

kernel void matvec_bf16_f32(
    device const ushort* W_bits [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& out_features [[buffer(3)]],
    constant uint& in_features [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (row >= out_features) {
        return;
    }
    threadgroup float shared[256];
    ulong base = ulong(row) * ulong(in_features);
    float acc = 0.0f;
    for (uint k = tid; k < in_features; k += tg_size) {
        float w = as_type<float>(uint(W_bits[base + ulong(k)]) << 16);
        acc += w * x[k];
    }
    shared[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        y[row] = shared[0];
    }
}

struct BlockQ8_0 {
    half d;
    char qs[32];
};

kernel void matvec_q8_0_f32(
    device const uchar* W_blocks [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& out_features [[buffer(3)]],
    constant uint& blocks_per_row [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (row >= out_features) {
        return;
    }
    threadgroup float shared[256];
    ulong row_bytes = ulong(blocks_per_row) * 34ul;
    device const uchar* row_ptr = W_blocks + ulong(row) * row_bytes;
    float acc = 0.0f;
    for (uint b = tid; b < blocks_per_row; b += tg_size) {
        device const uchar* bp = row_ptr + ulong(b) * 34ul;
        ushort d_bits = ushort(bp[0]) | (ushort(bp[1]) << 8);
        float d = float(as_type<half>(d_bits));
        float bsum = 0.0f;
        uint x_base = b * 32u;
        for (uint i = 0; i < 32u; ++i) {
            bsum += float(as_type<char>(bp[2u + i])) * x[x_base + i];
        }
        acc += bsum * d;
    }
    shared[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        y[row] = shared[0];
    }
}

kernel void matvec_q4_0_f32(
    device const uchar* W_blocks [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& out_features [[buffer(3)]],
    constant uint& blocks_per_row [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (row >= out_features) {
        return;
    }
    threadgroup float shared[256];
    ulong row_bytes = ulong(blocks_per_row) * 18ul;
    device const uchar* row_ptr = W_blocks + ulong(row) * row_bytes;
    float acc = 0.0f;
    for (uint b = tid; b < blocks_per_row; b += tg_size) {
        device const uchar* bp = row_ptr + ulong(b) * 18ul;
        ushort d_bits = ushort(bp[0]) | (ushort(bp[1]) << 8);
        float d = float(as_type<half>(d_bits));
        float bsum = 0.0f;
        uint x_base = b * 32u;
        for (uint j = 0; j < 16u; ++j) {
            uchar byte_val = bp[2u + j];
            float q0 = float(int(byte_val & 0x0Fu) - 8);
            float q1 = float(int(byte_val >> 4) - 8);
            bsum += q0 * x[x_base + j] + q1 * x[x_base + j + 16u];
        }
        acc += bsum * d;
    }
    shared[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        y[row] = shared[0];
    }
}

// -----------------------------------------------------------------------------
// 5. KV Cache Append & Single-Query GQA Attention
// -----------------------------------------------------------------------------

kernel void kv_cache_append_f32(
    device const float* k_new [[buffer(0)]],
    device const float* v_new [[buffer(1)]],
    device float* k_cache [[buffer(2)]],
    device float* v_cache [[buffer(3)]],
    constant uint& n_kv_heads [[buffer(4)]],
    constant uint& max_seq_len [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    constant uint& past_len [[buffer(7)]],
    constant uint& new_len [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint s = gid.y;
    uint h = gid.z;
    if (d >= head_dim || s >= new_len || h >= n_kv_heads) {
        return;
    }
    uint src_off = (h * new_len + s) * head_dim + d;
    uint dst_off = (h * max_seq_len + past_len + s) * head_dim + d;
    k_cache[dst_off] = k_new[src_off];
    v_cache[dst_off] = v_new[src_off];
}

kernel void gqa_sdpa_decode_f32(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& n_q_heads [[buffer(4)]],
    constant uint& n_kv_heads [[buffer(5)]],
    constant uint& max_seq_len [[buffer(6)]],
    constant uint& kv_len [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint qh [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (qh >= n_q_heads) {
        return;
    }
    uint n_rep = n_q_heads / n_kv_heads;
    uint kvh = qh / n_rep;
    device const float* q_vec = q + qh * head_dim;
    device const float* k_head = k_cache + kvh * max_seq_len * head_dim;
    device const float* v_head = v_cache + kvh * max_seq_len * head_dim;

    // Online softmax per head-dim thread for zero global score scratch allocation.
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float out_acc = 0.0f;

    for (uint pos = 0; pos < kv_len; ++pos) {
        float score = 0.0f;
        for (uint d = 0; d < head_dim; ++d) {
            score += q_vec[d] * k_head[pos * head_dim + d];
        }
        score *= scale;
        float m_next = fmax(m_max, score);
        float alpha = exp(m_max - m_next);
        float beta = exp(score - m_next);
        l_sum = l_sum * alpha + beta;
        if (tid < head_dim) {
            out_acc = out_acc * alpha + beta * v_head[pos * head_dim + tid];
        }
        m_max = m_next;
    }
    if (tid < head_dim) {
        out[qh * head_dim + tid] = out_acc / l_sum;
    }
}

// Phase 8: Threadgroup-tiled IO-aware online-softmax GQA attention supporting
// prefill (q_len >= 1) & decode (q_len = 1) with threadgroup KV tile caching.
kernel void gqa_tiled_attention_f32(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& n_q_heads [[buffer(4)]],
    constant uint& n_kv_heads [[buffer(5)]],
    constant uint& max_seq_len [[buffer(6)]],
    constant uint& q_len [[buffer(7)]],
    constant uint& kv_len [[buffer(8)]],
    constant uint& past_len [[buffer(9)]],
    constant uint& head_dim [[buffer(10)]],
    constant float& scale [[buffer(11)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    uint qh = gid.x;
    uint q_pos = gid.y;
    if (qh >= n_q_heads || q_pos >= q_len || tid >= head_dim) {
        return;
    }
    uint n_rep = n_q_heads / n_kv_heads;
    uint kvh = qh / n_rep;
    device const float* q_vec = q + (qh * q_len + q_pos) * head_dim;
    device const float* k_head = k_cache + kvh * max_seq_len * head_dim;
    device const float* v_head = v_cache + kvh * max_seq_len * head_dim;
    uint allowed_max = past_len + q_pos;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float out_acc = 0.0f;

    constexpr uint TILE_KV = 32u;
    threadgroup float score_tile[TILE_KV];
    threadgroup float q_shared[256];
    if (tid < head_dim && head_dim <= 256u) {
        q_shared[tid] = q_vec[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k_start = 0; k_start < kv_len && k_start <= allowed_max; k_start += TILE_KV) {
        uint bc = min(TILE_KV, kv_len - k_start);
        if (tid < bc) {
            uint k_pos = k_start + tid;
            if (k_pos > allowed_max) {
                score_tile[tid] = -INFINITY;
            } else {
                float dot = 0.0f;
                for (uint d = 0; d < head_dim; ++d) {
                    dot += q_shared[d] * k_head[k_pos * head_dim + d];
                }
                score_tile[tid] = dot * scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float v_elem_acc = 0.0f;
        float tile_max = -INFINITY;
        for (uint c = 0; c < bc; ++c) {
            tile_max = fmax(tile_max, score_tile[c]);
        }
        if (tile_max > -INFINITY) {
            float m_next = fmax(m_max, tile_max);
            float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_next);
            float tile_sum = 0.0f;
            for (uint c = 0; c < bc; ++c) {
                float w = exp(score_tile[c] - m_next);
                tile_sum += w;
                v_elem_acc += w * v_head[(k_start + c) * head_dim + tid];
            }
            out_acc = out_acc * alpha + v_elem_acc;
            l_sum = l_sum * alpha + tile_sum;
            m_max = m_next;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    out[(qh * q_len + q_pos) * head_dim + tid] = (l_sum == 0.0f) ? 0.0f : (out_acc / l_sum);
}
