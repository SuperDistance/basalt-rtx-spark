// src/prefill/moe_fp4_batch.cuh - the host-sync-free flat NVFP4 batch of moe_fp4.cu: its GEMM kernel, the W4A16 (BF16
// activation) GEMM, the BF16 quantizer and the launch.
#pragma once

#include "moe_fp4_gemm.cuh"

#include "basalt/kernels/narrow_bf16.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::fp4 {
namespace {
// ----------------------------------------------------------------- host-sync-free flat NVFP4 batch

struct BatchGemmArgs {
    const uint8_t* blob[kMaxBatch];
    size_t w_off;
    int w_cols, half, n;
    const uint8_t* a4;
    const uint8_t* a4s;
    const float* gs;
    const int32_t* bounds;
    const int32_t* tile_off;
    const int32_t* blk_off;
    const int32_t* ids;
    uint16_t* dst_bf16;
    float* dst;
    int64_t ld_dst;
    size_t tail_off;
};

// Two 19 KiB stages leave room for a second block while each expert streams its next tile.
constexpr int kBatchStages = 2;
constexpr int kBatchSmem = kBatchStages * (kBlockTiles * kAStage + kBStage);

template <bool GATHER, bool SWIGLU>
__global__ __launch_bounds__(kThreads, 2) void batch_gemm_kernel(const BatchGemmArgs a) {
    constexpr int TM = 1, NS = kBatchStages;
    const int b0 = a.blk_off[0], b_end = a.blk_off[a.n];
    const int y = b0 + (int) blockIdx.y;
    if (y >= b_end) return;

    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kBlockTiles * kTileTokens];

    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
    }
    const int j = lo, tp = y - a.blk_off[lo];
    const int rb = (int) blockIdx.x;
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBlockTiles * kTileTokens;
    if (first >= cnt) return;
    const int ntiles = first + kTileTokens < cnt ? 2 : 1;
    const int nkt = (a.w_cols + kKTile - 1) / kKTile;
    const size_t row_bytes = (size_t) (a.w_cols / 64) * 36;
    const size_t tile_stride = (size_t) nkt * kAStage;
    const uint8_t* blob = a.blob[j];
    const uint8_t* w_src = blob + a.w_off;
    const int64_t tile0 = GATHER ? 0 : (int64_t) a.tile_off[j] + kBlockTiles * tp;
    const uint8_t* a_src = GATHER ? nullptr : a.a4 + tile0 * (int64_t) tile_stride;
    const int64_t brow0 = a.bounds[j] + first;
    const uint8_t* a_code[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    int a_dst[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    const uint8_t* a_scale = nullptr;
    int s_dst = 0;
    if (GATHER) {
        if (threadIdx.x < kBlockTiles * kTileTokens)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kBlockTiles * kTileTokens * 4 / kThreads; ++i) {
            const int c = (int) threadIdx.x + i * kThreads, r = c >> 2, q = c & 3, rr = r % kTileTokens;
            a_code[i] = a.a4 + (size_t) tok_s[r] * (size_t) (a.w_cols / 2) + 16 * q;
            a_dst[i] = (r / kTileTokens) * kAStage + rr * 64 + ((q ^ ((rr >> 1) & 3)) << 4);
        }
        if (threadIdx.x < kBlockTiles * kTileTokens) {
            const int r = threadIdx.x;
            a_scale = a.a4s + (size_t) tok_s[r] * (size_t) (a.w_cols / 16);
            s_dst = (r / kTileTokens) * kAStage + kACodeBytes + (r % kTileTokens) * 8;
        }
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);

    float acc[4][4][4] = {};
#pragma unroll
    for (int s = 0; s < NS - 1; ++s) {
        if (s < nkt)
            load_stage<GATHER, SWIGLU, TM, NS>(s, s, smem, a_src, tile_stride, ntiles, a_code, a_dst, a_scale, s_dst, w_src,
                                               row_bytes, rb, a.half);
        cp_commit();
    }
    for (int kt = 0; kt < nkt; ++kt) {
        cp_wait<NS - 2>();
        __syncthreads();
        if (kt + NS - 1 < nkt)
            load_stage<GATHER, SWIGLU, TM, NS>((kt + NS - 1) % NS, kt + NS - 1, smem, a_src, tile_stride, ntiles,
                                               a_code, a_dst, a_scale, s_dst, w_src, row_bytes, rb, a.half);
        cp_commit();
        if (!live) continue;
        const int stage = kt % NS;
        const uint8_t* as = smem + stage * kBlockTiles * kAStage + warp_m * kAStage;
        const uint8_t* bs = smem + NS * kBlockTiles * kAStage + stage * kBStage;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            unsigned b0r[4], b1r[4], sb[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
                const int odd = (int) (((uintptr_t) (w_src + (size_t) b_row<SWIGLU>(rb, sr, a.half) * row_bytes + (size_t) kt * kBRowBytes) >> 3) & 1u);
                const uint8_t* p = bs + sr * kBRowStride + (odd << 3) + s * 36;
                b0r[r] = *(const uint32_t*) (p + 4 + 4 * tig);
                b1r[r] = *(const uint32_t*) (p + 20 + 4 * tig);
                unsigned v = *(const uint32_t*) p & 0x7f7f7f7fu;
                sb[r] = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
            }
            unsigned af[4][4], asc[4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int row = mt * 16 + a_row;
                ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                            smem_addr(as + row * 64 + swz(row, s * 32 + a_col)));
                asc[mt] = *(const uint32_t*) (as + kACodeBytes + (mt * 16 + sfa_row) * 8 + 4 * s);
            }
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                for (int r = 0; r < 4; ++r) mma_fp4(acc[mt][r], af[mt], b0r[r], b1r[r], asc[mt], sb[r]);
        }
    }
    cp_wait<0>();
    if (!live) return;

    const int tl = kBlockTiles * tp + warp_m;
    const int64_t tile = tile0 + warp_m;
    const int64_t row0 = a.bounds[j] + (int64_t) tl * kTileTokens;
    float4 tail = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (SWIGLU) tail = *(const float4*) (blob + a.tail_off);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = mt * 16 + group + 8 * h;
            if (tl * kTileTokens + t >= cnt) continue;
            const float g = GATHER ? a.gs[tok_s[warp_m * kTileTokens + t]] : a.gs[tile * kTileTokens + t];
            if constexpr (SWIGLU) {
                uint16_t* out = a.dst_bf16 + (row0 + t) * a.ld_dst + rb * 64 + warp_n * 16 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float v0 = swiglu_tail(__fmul_rn(acc[mt][r][2 * h], g), __fmul_rn(acc[mt][r + 2][2 * h], g), tail);
                    const float v1 = swiglu_tail(__fmul_rn(acc[mt][r][2 * h + 1], g), __fmul_rn(acc[mt][r + 2][2 * h + 1], g), tail);
                    const __nv_bfloat162 bf2 = __floats2bfloat162_rn(v0, v1);
                    *reinterpret_cast<uint32_t*>(out + 8 * r) = *reinterpret_cast<const uint32_t*>(&bf2);
                }
            } else {
                float* out = a.dst + (row0 + t) * a.ld_dst + rb * kRowsPerBlock + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r) *(float2*) (out + 8 * r) = make_float2(acc[mt][r][2 * h] * g, acc[mt][r][2 * h + 1] * g);
            }
        }
}

// ------------------------------------------------------------------------------------- W4A16 (BF16) GEMM

constexpr int kK16 = 128;                                      // values per BF16 pipeline stage
constexpr int kStages16 = 2;
constexpr int kA16Row = kK16 * 2;                              // 256 bytes: sixteen 16-byte chunks
constexpr int kA16Tile = kTileTokens * kA16Row;                // 16384
constexpr int kB16Row = kK16 / 64 * 36;                        // 72: two 64-value NVFP4 blocks per weight row
constexpr int kB16Stage = kRowsPerBlock * kB16Row;             // 9216
constexpr int kSmem16 = kStages16 * (kBlockTiles * kA16Tile + kB16Stage);   // 83968

struct Gemm16Args {
    const uint8_t* blob[kMaxExperts];
    size_t w_off;
    int w_cols, half;
    const __nv_bfloat16* a16;   // activation rows (row-major, w_cols values each)
    const int32_t* bounds;
    const int32_t* ids;         // row -> activation row, or null (row i reads row i)
    void* dst;                  // float, or (SWIGLU) BF16
    int64_t ld_dst;
    size_t tail_off;
};

// c += A (16 tokens x 16 values, BF16) * B (16 x 8 weight rows, BF16), FP32 accumulation
__device__ __forceinline__ void mma_bf16(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// A UE4M3 sub-block scale byte as the FP4 path's MMA reads it (bit 7 ignored, 0x7F, NaN in hardware, as 0), in both
// halves of a bf16x2 (exact: every E4M3 value is a bf16)
__device__ __forceinline__ unsigned ue4m3_scale2(unsigned s) {
    s &= 0x7fu;
    if (s == 0x7fu) s = 0;
    return basalt::kernels::e4m3x2_bf16x2(s | (s << 8));
}

// A B fragment of a 16-value NVFP4 sub-block: the two code bytes at 2 tig (c, low byte first) hold values 2 tig and
// 2 tig + 8 (byte 2 tig, low and high nibble) and 2 tig + 1 and 2 tig + 9 (byte 2 tig + 1); the mma wants
// {2 tig, 2 tig + 1} and {2 tig + 8, 2 tig + 9}, each times the sub-block's scale (exact products)
// cvt.rn.bf16x2.e2m1x2 is newer than the PTX of CUDA 13.0, which cannot assemble it.  An older toolkit widens through
// f16x2 instead: every E2M1 value is exact in FP16, FP32 and BF16, so both routes give the same bits.
#if !defined(BASALT_FP4_BF16_VIA_F16) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5))
#define BASALT_FP4_BF16_NATIVE 1
#endif
#ifndef BASALT_FP4_BF16_NATIVE
__device__ __forceinline__ unsigned f16x2_to_bf16x2(unsigned h) {
    unsigned b;
    asm("{\n"
        ".reg .b16 l, u;\n"
        ".reg .f32 fl, fu;\n"
        "mov.b32 {l, u}, %1;\n"
        "cvt.f32.f16 fl, l;\n"
        "cvt.f32.f16 fu, u;\n"
        "cvt.rn.bf16x2.f32 %0, fu, fl;\n"
        "}\n"
        : "=r"(b)
        : "r"(h));
    return b;
}
#endif

__device__ __forceinline__ void nvfp4_b_frag(unsigned c, unsigned sc2, unsigned& b0, unsigned& b1) {
    unsigned t0, t1;
#ifdef BASALT_FP4_BF16_NATIVE
    asm("{\n"
        ".reg .b8 x0, x1, x2, x3;\n"
        "mov.b32 {x0, x1, x2, x3}, %2;\n"
        "cvt.rn.bf16x2.e2m1x2 %0, x0;\n"
        "cvt.rn.bf16x2.e2m1x2 %1, x1;\n"
        "}\n"
        : "=r"(t0), "=r"(t1)
        : "r"(c));
#else
    unsigned h0, h1;
    asm("{\n"
        ".reg .b8 x0, x1, x2, x3;\n"
        "mov.b32 {x0, x1, x2, x3}, %2;\n"
        "cvt.rn.f16x2.e2m1x2 %0, x0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, x1;\n"
        "}\n"
        : "=r"(h0), "=r"(h1)
        : "r"(c));
    t0 = f16x2_to_bf16x2(h0);
    t1 = f16x2_to_bf16x2(h1);
#endif
    const unsigned lo = __byte_perm(t0, t1, 0x5410), hi = __byte_perm(t0, t1, 0x7632);
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(b0) : "r"(lo), "r"(sc2));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(b1) : "r"(hi), "r"(sc2));
}

// Two BF16 values (the lower index in the low half), rounded to nearest even
__device__ __forceinline__ unsigned bf16x2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *(const unsigned*) &v;
}

// One stage: the block's activation rows (sixteen 16-byte chunks per row, swizzled by row) and the block's weight rows
// (two 36-byte NVFP4 blocks each, in 8-byte copies)
template <bool SWIGLU>
__device__ __forceinline__ void load_stage16(int stage, int kt, uint8_t* smem, const __nv_bfloat16* const* a_row,
                                             const int* a_dst, int na, const uint8_t* w_src, size_t row_bytes, int rb,
                                             int half) {
    uint8_t* as = smem + stage * kBlockTiles * kA16Tile;
    uint8_t* bs = smem + kStages16 * kBlockTiles * kA16Tile + stage * kB16Stage;
#pragma unroll
    for (int i = 0; i < kBlockTiles * kTileTokens * (kA16Row / 16) / kThreads; ++i)
        if (i < na) cp_async16(as + a_dst[i], a_row[i] + (size_t) kt * kK16);
    for (int i = threadIdx.x; i < kRowsPerBlock * (kB16Row / 8); i += kThreads) {
        const int row = i / (kB16Row / 8), c = i % (kB16Row / 8);
        cp_async8(bs + row * kB16Row + 8 * c,
                  w_src + (size_t) b_row<SWIGLU>(rb, row, half) * row_bytes + (size_t) kt * kB16Row + 8 * c);
    }
}

// The weight row behind B tile row r of a warp holding NR 8-row n-tiles: warp `wn` of 4 (NR 4) or of 8 (NR 2); with
// SWIGLU its first NR / 2 n-tiles are gate rows and the rest the up rows of the same outputs
template <bool SWIGLU, int NR> __device__ __forceinline__ int b_tile_row16(int wn, int r) {
    if (!SWIGLU) return wn * NR * 8 + r * 8;
    return r < NR / 2 ? wn * (NR / 2) * 8 + r * 8 : 64 + wn * (NR / 2) * 8 + (r - NR / 2) * 8;
}

template <bool SWIGLU, int NR>
__device__ __forceinline__ void gemm16_body(const Gemm16Args& a, uint8_t* smem, const __nv_bfloat16* const* a_row,
                                            const int* a_dst, int na, const uint8_t* w_src, size_t row_bytes, int rb,
                                            int tp, int j, int cnt, int first, int ntiles, int nkt) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = NR == 4 ? warp >> 2 : 0, wn = NR == 4 ? (warp & 3) : warp;
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    // the 16-row slices of this warp's tile that hold rows (the rest are padding: neither read nor multiplied)
    const int nmt = live ? min(4, (cnt - first - warp_m * kTileTokens + 15) / 16) : 0;
    float acc[4][NR][4] = {};
#pragma unroll
    for (int s = 0; s < kStages16 - 1; ++s) {
        if (s < nkt) load_stage16<SWIGLU>(s, s, smem, a_row, a_dst, na, w_src, row_bytes, rb, a.half);
        cp_commit();
    }
    for (int kt = 0; kt < nkt; ++kt) {
        cp_wait<kStages16 - 2>();
        __syncthreads();
        if (kt + kStages16 - 1 < nkt)
            load_stage16<SWIGLU>((kt + kStages16 - 1) % kStages16, kt + kStages16 - 1, smem, a_row, a_dst, na, w_src,
                                 row_bytes, rb, a.half);
        cp_commit();
        if (!live) continue;
        const int stage = kt % kStages16;
        const uint8_t* as = smem + stage * kBlockTiles * kA16Tile + warp_m * kA16Tile;
        const uint8_t* bs = smem + kStages16 * kBlockTiles * kA16Tile + stage * kB16Stage;
        const uint8_t* bp[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) bp[r] = bs + (b_tile_row16<SWIGLU, NR>(wn, r) + group) * kB16Row;
#pragma unroll
        for (int blk = 0; blk < kK16 / 64; ++blk) {
            unsigned sc4[NR];
#pragma unroll
            for (int r = 0; r < NR; ++r) sc4[r] = *(const uint32_t*) (bp[r] + 36 * blk);
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const int ks = blk * 4 + sb;
                unsigned af[4][4];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (mt >= nmt) continue;
                    const int row = mt * 16 + (lane & 15), chunk = 2 * ks + (lane >> 4);
                    ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                                smem_addr(as + row * kA16Row + ((chunk ^ (row & 7)) << 4)));
                }
                // B fragment: weight row `group` of each n-tile
                unsigned b0[NR], b1[NR];
#pragma unroll
                for (int r = 0; r < NR; ++r)
                    nvfp4_b_frag(*(const uint16_t*) (bp[r] + 36 * blk + 4 + 8 * sb + 2 * tig),
                                 ue4m3_scale2((sc4[r] >> (8 * sb)) & 0xffu), b0[r], b1[r]);
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (mt >= nmt) continue;
#pragma unroll
                    for (int r = 0; r < NR; ++r) mma_bf16(acc[mt][r], af[mt], b0[r], b1[r]);
                }
            }
        }
    }
    cp_wait<0>();
    if (!live) return;

    const int tl = kBlockTiles * tp + warp_m;
    const int64_t row0 = a.bounds[j] + (int64_t) tl * kTileTokens;
    float4 tail = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (SWIGLU) tail = *(const float4*) (a.blob[j] + a.tail_off);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = mt * 16 + group + 8 * h;
            if (tl * kTileTokens + t >= cnt) continue;
            if (SWIGLU) {
                __nv_bfloat16* out = (__nv_bfloat16*) a.dst + (row0 + t) * a.ld_dst + rb * 64 + wn * (NR / 2) * 8 + 2 * tig;
#pragma unroll
                for (int r = 0; r < NR / 2; ++r)
                    *(unsigned*) (out + 8 * r) =
                        bf16x2(swiglu_tail(acc[mt][r][2 * h], acc[mt][r + NR / 2][2 * h], tail),
                               swiglu_tail(acc[mt][r][2 * h + 1], acc[mt][r + NR / 2][2 * h + 1], tail));
            } else {
                float* out = (float*) a.dst + (row0 + t) * a.ld_dst + rb * kRowsPerBlock + wn * NR * 8 + 2 * tig;
#pragma unroll
                for (int r = 0; r < NR; ++r) *(float2*) (out + 8 * r) = make_float2(acc[mt][r][2 * h], acc[mt][r][2 * h + 1]);
            }
        }
}

// The FP4 kernel's block (two 64-token tiles x 128 weight rows, eight warps, each one tile x 32 rows) on BF16 MMAs,
// two 128-value stages deep (the shared memory of the FP4 kernel's four):
// each weight sub-block is widened in registers (cvt.rn.bf16x2.e2m1x2, times the scale) and feeds the token groups of
// the warp's tile that hold rows.  SWIGLU: the gate/up product's outputs leave as BF16 tail-scaled SwiGLU values.
template <bool SWIGLU>
__global__ __launch_bounds__(kThreads, 1) void gemm16_kernel(const Gemm16Args a) {
    extern __shared__ __align__(1024) uint8_t smem[];
    const int j = blockIdx.z, tp = blockIdx.y, rb = blockIdx.x;
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBlockTiles * kTileTokens;
    if (first >= cnt) return;
    const int ntiles = first + kTileTokens < cnt ? 2 : 1;
    const int nkt = a.w_cols / kK16;
    const size_t row_bytes = (size_t) (a.w_cols / 64) * 36;
    const uint8_t* w_src = a.blob[j] + a.w_off;
    const int64_t brow0 = a.bounds[j] + first;
    // this thread's activation chunks: row c / 16 of the block, chunk c % 16; a padded row reads the block's first row
    // (its outputs are never stored)
    constexpr int kChunks = kBlockTiles * kTileTokens * (kA16Row / 16) / kThreads;
    const __nv_bfloat16* a_row[kChunks];
    int a_dst[kChunks];
    int na = 0;
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
        const int c = (int) threadIdx.x + i * kThreads, r = c >> 4, q = c & 15;
        a_row[i] = nullptr;
        a_dst[i] = 0;
        if (r < ntiles * kTileTokens) {
            const int64_t row = brow0 + (first + r < cnt ? r : 0);
            const int64_t src = a.ids ? a.ids[row] : row;
            a_row[i] = a.a16 + src * a.w_cols + 8 * q;
            const int rr = r % kTileTokens;
            a_dst[i] = (r / kTileTokens) * kA16Tile + rr * kA16Row + ((q ^ (rr & 7)) << 4);
            na = i + 1;
        }
    }

    // a block of one tile spreads its 128 weight rows over all eight warps (16 each), two tiles give each warp one tile
    // and 32 rows; either way an output's MMA chain over K is the same
    if (ntiles == 1) gemm16_body<SWIGLU, 2>(a, smem, a_row, a_dst, na, w_src, row_bytes, rb, tp, j, cnt, first, ntiles, nkt);
    else gemm16_body<SWIGLU, 4>(a, smem, a_row, a_dst, na, w_src, row_bytes, rb, tp, j, cnt, first, ntiles, nkt);
}

// rows of x to BF16, eight values per thread
__global__ void to_bf16_kernel(const float* __restrict__ x, int64_t rows, int cols, int64_t ld, __nv_bfloat16* __restrict__ y) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x, per = cols / 8;
    if (i >= rows * per) return;
    const int64_t r = i / per, c = (i % per) * 8;
    const float4 v0 = *(const float4*) (x + r * ld + c), v1 = *(const float4*) (x + r * ld + c + 4);
    uint4 o;
    o.x = bf16x2(v0.x, v0.y); o.y = bf16x2(v0.z, v0.w); o.z = bf16x2(v1.x, v1.y); o.w = bf16x2(v1.z, v1.w);
    *(uint4*) (y + r * cols + c) = o;
}

// Single-pass BF16 -> FP4 quantizer for cols = 640 or 512 (NBL = 2 or 1): reads each row once into registers (half the traffic of FP32
// and no second global load), placing tiles directly at tile_off[lo] for rows [bounds[0], bounds[n]).
template <int kCols>
__global__ void quantize_bf16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ bounds,
                                         const int32_t* __restrict__ tile_off, int n, uint8_t* __restrict__ a4,
                                         float* __restrict__ gs, float* __restrict__ amax_out = nullptr,
                                         const float* __restrict__ amax_in = nullptr) {
    constexpr int kNb = kCols / 16, kNkt = kCols / kKTile, kNbl = (kNb + 31) / 32;
    const int64_t r0 = bounds[0], r1 = bounds[n];
    const int lane = threadIdx.x & 31;
    const int64_t warp_id = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int64_t warp_stride = (int64_t) gridDim.x * (blockDim.x >> 5);
    for (int64_t r = r0 + warp_id; r < r1; r += warp_stride) {
        int lo = 0, hi = n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (bounds[mid] <= r) lo = mid; else hi = mid;
        }
        const int64_t pos = (int64_t) tile_off[lo] * kTileTokens + (r - bounds[lo]);
        const int64_t tile = pos / kTileTokens;
        const int rr = (int) (pos % kTileTokens);
        const uint16_t* xr = x + r * kCols;

        float xv[kNbl][16];
        float bm[kNbl];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < kNbl; ++i) {
            const int b = lane + 32 * i;
            float m = 0.0f;
            if (b < kNb) {
                const uint4* p = reinterpret_cast<const uint4*>(xr + 16 * b);
                const uint4 u0 = p[0], u1 = p[1];
                const uint32_t words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[q]));
                    xv[i][2 * q] = f2.x;
                    xv[i][2 * q + 1] = f2.y;
                    m = fmaxf(m, fmaxf(fabsf(f2.x), fabsf(f2.y)));
                }
            }
            bm[i] = m;
            amax = fmaxf(amax, m);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        if (amax_out != nullptr) {   // TP (run_batches_tp): this rank's half-row amax only
            if (lane == 0) amax_out[r] = amax;
            continue;
        }
        if (amax_in != nullptr) amax = amax_in[r];   // the full row's, both ranks'
        const float g = amax * (1.0f / (6.0f * 448.0f));
        if (lane == 0) gs[pos] = g;
        const float inv_g = amax > 0.0f ? 1.0f / g : 0.0f;
        uint8_t* tbase = a4 + tile * ((int64_t) kNkt * kAStage);
#pragma unroll
        for (int i = 0; i < kNbl; ++i) {
            const int b = lane + 32 * i;
            if (b >= kNb) continue;
            const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(bm[i] * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
            const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
            const float inv = sd > 0.0f ? 1.0f / (sd * g) : 0.0f;
            uint32_t w[2];
            e2m1_block(xv[i], inv, w);
            const int kt = b / 8, lb = (b % 8) * 8;
            uint8_t* ktp = tbase + (int64_t) kt * kAStage;
            *(uint2*) (ktp + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
            ktp[kACodeBytes + rr * 8 + (b % 8)] = (uint8_t) sb;
        }
    }
}

template <bool GATHER, bool SWIGLU> void launch_batch(const BatchGemmArgs& a, dim3 grid, cudaStream_t s) {
    batch_gemm_kernel<GATHER, SWIGLU><<<grid, kThreads, kBatchSmem, s>>>(a);
    ck(cudaGetLastError(), "batch_gemm");
}


}  // namespace
}  // namespace basalt::prefill::fp4
