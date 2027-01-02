// src/models/qwen4exp/kernels/qsa_dec_attn.cu - see include/basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp.
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/kernels/packed_byte.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_fm.cuh"
#include "kernels/cuda/fp4_cvt.cuh"   // e2m1x8_f16x2, nv4_scale_pair: the NVFP4 tile decode (this file builds for the arch-specific target)
#include "fwht256.cuh"   // fwht256_regs: the merge's un-rotation of a rotated pool
#include "smem_opt_in.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <mutex>
#include <type_traits>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

// `ushort` comes from the POSIX sys/types.h where there is one; redeclaring the same type is harmless.
using ushort = unsigned short;

#include "basalt/models/qwen4exp/shape.hpp"

namespace basalt::kernels {
using models::qwen4exp::kFlash;
using models::qwen4exp::kMoe;
using models::qwen4exp::kMoeShape;
using models::qwen4exp::kA3b;
using models::qwen4exp::kA3bShape;
using models::qwen4exp::kShapeCount;
using models::qwen4exp::shape_index;
static_assert(kShapeCount == 3, "each shape runs a copy of this file's code below (its own or one of the same width) and has a case in each entry point");

// the code once for each width it holds: Flash-Next's copy is the code it always had
#define Q4_NS q4_flash
#define Q4_SHAPE kFlash
#include "qsa_dec_attn_body.inc"
// The batched draft rows' wide-window kernel (Flash-Next's copy): draft_attn_chunk with each query's pools taken
// from its slot (grid z is the query), so a row of a batched draft gets the bits a solo draft of its sequence gets.
namespace q4_flash {
namespace {

__global__ void __launch_bounds__(DTHREADS) draft_attn_chunk_seg(AttnArgs a) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    DSmem& sm = *reinterpret_cast<DSmem*>(smem_raw);
    pdl_launch_dependents();
    pdl_wait();
    const int chunk = blockIdx.x, kvh = blockIdx.y, qi = blockIdx.z;
    const QsaAttnPools pools = a.tab.slots[a.tab.rows[qi].slot].pools();   // the query's own slot
    const float* q = a.q + (size_t) qi * (size_t) (a.n_kv_heads * G) * HD + (size_t) kvh * G * HD;
    const int32_t* ids = a.ids + (size_t) qi * (size_t) a.cap;
    const int32_t* step = a.steps + (size_t) qi * kStepCount;
    float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
    float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, c4 = lane & 3, g8 = lane >> 2;
    const int n_ids = __ldg(step + kStepWidth);
    const int c0 = chunk * (DT * draft_tpc(n_ids));
    const int n_here = min(DT * draft_tpc(n_ids), n_ids - c0);
    if (n_here <= 0) return;
    const int slot = kvh * a.n_chunks + chunk;
    for (int i = t; i < DCH; i += DTHREADS) {
        int r = -1;
        if (i < n_here) {
            const int cell = ids[c0 + i];
            const long long page = (long long) pools.page_table[cell / a.page_size];
            if (page >= 0) r = (int) ((page * a.n_kv_heads + kvh) * a.page_size + (cell % a.page_size));
        }
        sm.row[i] = r;
    }
    for (int i = t; i < 16 * (DT + 8); i += DTHREADS) (&sm.p[0][0])[i] = __float2half(0.0f);
    __syncthreads();
    const unsigned char* kb = (const unsigned char*) pools.k_q;
    const unsigned char* vb = (const unsigned char*) pools.v_q;
    auto load_tile = [&](int ti, int buf) {
        for (int i = t; i < DT * (HD / 16); i += DTHREADS) {
            const int c = i / (HD / 16), j = i % (HD / 16);
            const int r = sm.row[ti * DT + c];
            if (r < 0) {
                *reinterpret_cast<uint4*>(&sm.v[buf][c][j * 16]) = make_uint4(0, 0, 0, 0);
                continue;
            }
            cp_async16(&sm.k[buf][c][j * 16], kb + (size_t) r * HD + j * 16);
            cp_async16(&sm.v[buf][c][j * 16], vb + (size_t) r * HD + j * 16);
        }
        if (t < 2 * DT) {
            const int c = t & (DT - 1);
            const int r = sm.row[ti * DT + c];
            if (r >= 0) {
                if (t < DT) cp_async8(&sm.ks[buf][c][0], pools.k_scale + (size_t) r * NSC);
                else cp_async8(&sm.vs[buf][c][0], pools.v_scale + (size_t) r * NSC);
            } else if (t >= DT) {
                *reinterpret_cast<uint2*>(&sm.vs[buf][c][0]) = make_uint2(0, 0);
            }
        }
    };
    // the query rows as the A operand: 12 heads, rows 12..15 zero
    uint32_t qa[HD / 16][4];
#pragma unroll
    for (int s = 0; s < HD / 16; ++s) {
        const int d0 = 16 * s + 2 * c4;
        const float2 x0 = *reinterpret_cast<const float2*>(q + (size_t) g8 * HD + d0);
        const float2 x2 = *reinterpret_cast<const float2*>(q + (size_t) g8 * HD + d0 + 8);
        float2 x1 = make_float2(0.0f, 0.0f), x3 = x1;
        if (g8 + 8 < G) {
            x1 = *reinterpret_cast<const float2*>(q + (size_t) (g8 + 8) * HD + d0);
            x3 = *reinterpret_cast<const float2*>(q + (size_t) (g8 + 8) * HD + d0 + 8);
        }
        qa[s][0] = pack_h2(x0.x, x0.y); qa[s][1] = pack_h2(x1.x, x1.y);
        qa[s][2] = pack_h2(x2.x, x2.y); qa[s][3] = pack_h2(x3.x, x3.y);
    }
    float o[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m_run[2], l_run[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) { m_run[j] = -FLT_MAX; l_run[j] = 0.0f; }
    const int ntiles = (n_here + DT - 1) / DT;
    load_tile(0, 0);
    cp_async_commit();
    for (int ti = 0; ti < ntiles; ++ti) {
        const int buf = ti & 1;
        if (ti + 1 < ntiles) {
            load_tile(ti + 1, buf ^ 1);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        const int base = ti * DT;
        // scores: this warp's 8 cells
        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            const int cell = 8 * warp + g8;
            const unsigned char* kr = sm.k[buf][cell];
#pragma unroll
            for (int s = 0; s < HD / 16; ++s) {
                const float scl = __half2float(__ushort_as_half(sm.ks[buf][cell][s / 4]));
                const ushort w0 = *reinterpret_cast<const ushort*>(kr + 16 * s + 2 * c4);
                const ushort w1 = *reinterpret_cast<const ushort*>(kr + 16 * s + 2 * c4 + 8);
                const uint32_t b0 = pack_h2((float) (int8_t) (w0 & 0xff) * scl, (float) (int8_t) (w0 >> 8) * scl);
                const uint32_t b1 = pack_h2((float) (int8_t) (w1 & 0xff) * scl, (float) (int8_t) (w1 >> 8) * scl);
                mma_16816(sc, qa[s], b0, b1);
            }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int row = g8 + ((e >> 1) << 3), col = 8 * warp + 2 * c4 + (e & 1);
            if (row < G) {
                const bool valid = base + col < n_here && sm.row[base + col] >= 0;
                sm.s[row][col] = valid ? sc[e] * a.scale : -FLT_MAX;
            }
        }
        __syncthreads();
        // online softmax: warp w owns heads w and w + 8 (the second only for w < 4)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h = warp + 8 * j;
            if (h >= G) continue;
            const float x0 = sm.s[h][lane], x1 = sm.s[h][lane + 32];
            const bool v0 = base + lane < n_here && sm.row[base + lane] >= 0;
            const bool v1 = base + lane + 32 < n_here && sm.row[base + lane + 32] >= 0;
            const float m_new = fmaxf(m_run[j], warp_max(fmaxf(x0, x1)));
            const float p0 = v0 ? __expf(x0 - m_new) : 0.0f, p1 = v1 ? __expf(x1 - m_new) : 0.0f;
            const float alpha = __expf(m_run[j] - m_new);
            l_run[j] = l_run[j] * alpha + warp_sum(p0 + p1);
            m_run[j] = m_new;
            sm.p[h][lane] = __float2half(p0);
            sm.p[h][lane + 32] = __float2half(p1);
            if (lane == 0) sm.alpha[h] = alpha;
        }
        __syncthreads();
        const float alA = sm.alpha[g8], alB = g8 + 8 < G ? sm.alpha[g8 + 8] : 1.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o[nt][0] *= alA; o[nt][1] *= alA; o[nt][2] *= alB; o[nt][3] *= alB;
        }
        // P . V: this warp's 64 dimensions, 4 k-steps of 16 cells
#pragma unroll
        for (int ks = 0; ks < DT / 16; ++ks) {
            uint32_t pa[4];
            pa[0] = *reinterpret_cast<const uint32_t*>(&sm.p[g8][16 * ks + 2 * c4]);
            pa[1] = *reinterpret_cast<const uint32_t*>(&sm.p[g8 + 8][16 * ks + 2 * c4]);
            pa[2] = *reinterpret_cast<const uint32_t*>(&sm.p[g8][16 * ks + 2 * c4 + 8]);
            pa[3] = *reinterpret_cast<const uint32_t*>(&sm.p[g8 + 8][16 * ks + 2 * c4 + 8]);
            const int ca = 16 * ks + 2 * c4;
            const float vs0 = __half2float(__ushort_as_half(sm.vs[buf][ca][warp >> 1])),
                        vs1 = __half2float(__ushort_as_half(sm.vs[buf][ca + 1][warp >> 1])),
                        vs2 = __half2float(__ushort_as_half(sm.vs[buf][ca + 8][warp >> 1])),
                        vs3 = __half2float(__ushort_as_half(sm.vs[buf][ca + 9][warp >> 1]));
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int dim = 32 * warp + 8 * nt + g8;
                const float v0 = (float) (int8_t) sm.v[buf][ca][dim] * vs0, v1 = (float) (int8_t) sm.v[buf][ca + 1][dim] * vs1,
                            v2 = (float) (int8_t) sm.v[buf][ca + 8][dim] * vs2, v3 = (float) (int8_t) sm.v[buf][ca + 9][dim] * vs3;
                mma_16816(o[nt], pa, pack_h2(v0, v1), pack_h2(v2, v3));
            }
        }
        __syncthreads();
    }
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (warp + 8 * j < G) {
                part_m[slot * G + warp + 8 * j] = m_run[j];
                part_l[slot * G + warp + 8 * j] = l_run[j];
            }
        }
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int dim = 32 * warp + 8 * nt + 2 * c4;
        *reinterpret_cast<float2*>(&part_acc[((size_t) slot * G + g8) * HD + dim]) = make_float2(o[nt][0], o[nt][1]);
        if (g8 + 8 < G)
            *reinterpret_cast<float2*>(&part_acc[((size_t) slot * G + g8 + 8) * HD + dim]) = make_float2(o[nt][2], o[nt][3]);
    }
}

}  // namespace

void qsa_draft_attn_seg(const float* q, const QsaSegTable& t, const int32_t* ids, const int32_t* steps, int64_t cap,
                        const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream, const float* q_full,
                        float* attn_gated, void* xq) {
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || !scratch || !ids || !steps || n_q > 65535 ||
        t.n_rows < n_q) {
        basalt::log::error("basalt", "qsa_draft_attn_seg: unsupported geometry, table or buffers");
        std::exit(1);
    }
    AttnArgs a;
    a.q = q; a.tab = t; a.ids = ids; a.steps = steps;
    a.n_kv_heads = (int) s.n_head_kv; a.page_size = (int) s.page_size;
    a.cap = (int) cap;
    a.chunk = 0;
    a.n_chunks = max_draft_chunks(cap);   // qsa_dec_attn's draft launch
    a.stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    a.scale = 1.0f / sqrtf((float) HD);
    a.scratch = scratch; a.attn = attn;
    a.q_full = attn_gated != nullptr ? q_full : nullptr;
    a.attn_gated = q_full != nullptr ? attn_gated : nullptr;
    a.xq = a.attn_gated != nullptr ? xq : nullptr;
    cudaStream_t st = (cudaStream_t) stream;
    constexpr size_t bytes = sizeof(DSmem);
    static std::atomic<bool> done[64];
    const int dev = opt_in_device("draft_attn_seg");
    if (!done[dev].load(std::memory_order_acquire)) {
        opt_in_check(cudaFuncSetAttribute(draft_attn_chunk_seg, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes),
                     "draft_attn_seg");
        cudaFuncSetAttribute(draft_attn_chunk_seg, cudaFuncAttributePreferredSharedMemoryCarveout, 100);   // a hint
        done[dev].store(true, std::memory_order_release);
    }
    launch_pdl(draft_attn_chunk_seg, dim3((unsigned) a.n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q), dim3(DTHREADS),
               bytes, st, a);
    const size_t mbytes = (size_t) (2 * a.n_chunks + WARPS) * sizeof(float);
    opt_in_merge<0>(draft_merge, mbytes);
    launch_pdl(draft_merge, dim3((unsigned) s.n_head, (unsigned) n_q), dim3(THREADS), mbytes, st, a);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "qsa_draft_attn_seg: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace q4_flash
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_moe
#define Q4_SHAPE kMoe
#include "qsa_dec_attn_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
// Qwen4-35B-A3B's query heads is Qwen4-MoE's: it runs that copy
static_assert(kA3b.heads == kMoe.heads, "the copy kA3bShape dispatches to has its query heads");

// the entry points, to the active shape's copy
bool qsa_dec_attn_supported(const QsaAttnPools& pools, const QsaShapes& s) {
    switch (shape_index()) {
        case kMoeShape: return q4_moe::qsa_dec_attn_supported(pools, s);
        case kA3bShape: return q4_moe::qsa_dec_attn_supported(pools, s);
        default: return q4_flash::qsa_dec_attn_supported(pools, s);
    }
}
void qsa_dec_attn(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream, const float* q_full, float* attn_gated, void* xq, void* merge_after, bool rotate_out) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::qsa_dec_attn(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, attn_gated, xq, merge_after, rotate_out); break;
        case kA3bShape: q4_moe::qsa_dec_attn(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, attn_gated, xq, merge_after, rotate_out); break;
        default: q4_flash::qsa_dec_attn(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, attn_gated, xq, merge_after, rotate_out);
    }
}
void qsa_dec_attn_seg(const float* q, const QsaSegTable& t, int mode, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream, const float* q_full, float* attn_gated, void* xq, bool rotate_out) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::qsa_dec_attn_seg(q, t, mode, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, attn_gated, xq, rotate_out); break;
        case kA3bShape: q4_moe::qsa_dec_attn_seg(q, t, mode, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, attn_gated, xq, rotate_out); break;
        default: q4_flash::qsa_dec_attn_seg(q, t, mode, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, attn_gated, xq, rotate_out);
    }
}

// The draft layer's attention over batched draft rows: Flash-Next's INT8 pools at a wide window take the wide-window
// draft kernel per query, as qsa_dec_attn does for one row; otherwise (and on the other shapes, which have no
// segmented draft kernel) the segmented chain, whose drafts can differ in their last bits from a solo draft's.
void qsa_draft_attn_seg(const float* q, const QsaSegTable& t, bool int8, const int32_t* ids, const int32_t* steps,
                        int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                        const float* q_full, float* attn_gated, void* xq) {
    if (n_q <= 0) return;
    if (int8 && cap >= 8192 && shape_index() != kMoeShape && shape_index() != kA3bShape)
        q4_flash::qsa_draft_attn_seg(q, t, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, attn_gated, xq);
    else
        qsa_dec_attn_seg(q, t, int8, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, attn_gated, xq);
}

}  // namespace basalt::kernels
