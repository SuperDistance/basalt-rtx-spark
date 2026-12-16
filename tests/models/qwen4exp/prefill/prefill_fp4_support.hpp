// prefill_fp4_support.hpp - the helpers prefill_fp4_test.cpp builds on: synthetic NVFP4 experts, the CPU references,
// the MMQ / FP4 / W4A16 layer runners and their device buffers.
#pragma once
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include "basalt/ggml/ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
namespace mmq = basalt::prefill::mmq;
namespace fp4 = basalt::prefill::fp4;

constexpr int N = 2560, FF = 640, K = 10, GROUP = 16;
constexpr size_t GU_ROW = (size_t) N / 64 * 36, D_ROW = (size_t) FF / 64 * 36;
constexpr size_t UP_OFF = GU_ROW * FF, DOWN_OFF = 2 * UP_OFF, TAIL_OFF = DOWN_OFF + D_ROW * N, BYTES = TAIL_OFF + 16;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Dev {
    void* p = nullptr;
    size_t bytes = 0;
    explicit Dev(size_t n) : bytes(n) { ck(cudaMalloc(&p, n), "cudaMalloc"); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    template <typename T> T* as() const { return (T*) p; }
};

template <typename F> void parallel(int n, F f) {
    const int nt = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&, t] { for (int i = t; i < n; i += nt) f(i); });
    for (auto& x : th) x.join();
}

// one NVFP4 expert blob [gate | up | down | tail]: each 16 values N(0, 1) times 2^U(-10, 3), so the UE4M3 sub-block
// scales span normals and subnormals
std::vector<uint8_t> make_blob(std::mt19937& rng, float tail[3]) {
    const auto* tr = ggml_get_type_traits(GGML_TYPE_NVFP4);
    std::vector<uint8_t> b(BYTES);
    std::vector<float> row(N);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ex(-10.0f, 3.0f), ts(0.004f, 0.03f);
    auto fill = [&](uint8_t* dst, int rows, int cols, size_t row_bytes) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; c += 16) {
                const float m = std::exp2(ex(rng));
                for (int j = 0; j < 16; ++j) row[(size_t) (c + j)] = nd(rng) * m;
            }
            tr->from_float_ref(row.data(), dst + (size_t) r * row_bytes, cols);
        }
    };
    fill(b.data(), 2 * FF, N, GU_ROW);
    fill(b.data() + DOWN_OFF, N, FF, D_ROW);
    for (int i = 0; i < 3; ++i) tail[i] = ts(rng);
    const float t4[4] = {tail[0], tail[1], tail[2], 0.0f};
    std::memcpy(b.data() + TAIL_OFF, t4, 16);
    return b;
}

// MMQ's activation rounding (quantize.cu): per 32 values d = 1 / (127 / amax), q = round(x * 127 / amax)
void q8_round(const float* x, float* y, int n) {
    for (int b = 0; b < n; b += 32) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b + j]));
        const float d_inv = 127.0f / amax, d = 1.0f / d_inv;
        for (int j = 0; j < 32; ++j) y[b + j] = amax == 0.0f ? 0.0f : std::round(x[b + j] * d_inv) * d;
    }
}
float f16(float v) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(v)); }

// the FP4 activation rounding (quantize_kernel in moe_fp4_quant.cuh): token scale g = amax / (6 * 448), per 16 values a UE4M3
// scale of block amax / (6 g), codes rounded to nearest even on x / (scale * g)
float e4m3_round(float v) {
    static const std::array<float, 127> tab = [] {
        std::array<float, 127> t{};
        for (int c = 0; c < 127; ++c) {
            const int e = c >> 3, m = c & 7;
            t[(size_t) c] = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + m / 8.0f, e - 7);
        }
        return t;
    }();
    if (!(v > 0.0f)) return 0.0f;
    if (v >= 448.0f) return 448.0f;
    int lo = 0, hi = 126;   // the largest code at or below v
    while (hi > lo) {
        const int mid = (lo + hi + 1) >> 1;
        if (tab[(size_t) mid] <= v) lo = mid; else hi = mid - 1;
    }
    if (lo == 126) return tab[(size_t) lo];
    const float a = tab[(size_t) lo], b = tab[(size_t) (lo + 1)], mid = 0.5f * (a + b);
    return v < mid ? a : v > mid ? b : (lo & 1 ? b : a);
}
float e2m1_round(float v) {
    static const float val[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float a = std::fabs(v);
    int c = 7;
    for (int i = 0; i < 7; ++i) {
        const float mid = 0.5f * (val[i] + val[i + 1]);
        if (a < mid || (a == mid && (i & 1) == 0)) { c = i; break; }   // a tie goes to the even code
    }
    return v < 0 ? -val[c] : val[c];
}
void a4_round(const float* x, float* y, int n) {
    float amax = 0.0f;
    for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
    const float g = amax * (1.0f / (6.0f * 448.0f)), inv_g = amax > 0.0f ? 1.0f / g : 0.0f;
    for (int b = 0; b < n; b += 16) {
        float bm = 0.0f;
        for (int j = 0; j < 16; ++j) bm = std::max(bm, std::fabs(x[b + j]));
        const float sd = e4m3_round(bm * inv_g * (1.0f / 6.0f));
        const float inv = sd > 0.0f ? 1.0f / (sd * g) : 0.0f;
        for (int j = 0; j < 16; ++j) y[b + j] = e2m1_round(x[b + j] * inv) * sd * g;
    }
}

struct Err {
    double rms = 0, worst = 0;
};
Err compare(const std::vector<float>& a, const std::vector<float>& ref, size_t rows) {
    double e2 = 0, r2 = 0;
    Err out;
    for (size_t i = 0; i < rows; ++i) {
        double me = 0, mr = 0;
        for (int o = 0; o < N; ++o) {
            const float va = a[i * N + o], vr = ref[i * N + o];
            if (!std::isfinite(va)) throw std::runtime_error("a non-finite output");
            const double d = (double) va - vr;
            e2 += d * d;
            r2 += (double) vr * vr;
            me = std::max(me, std::fabs(d));
            mr = std::max(mr, (double) std::fabs(vr));
        }
        if (mr > 0) out.worst = std::max(out.worst, me / mr);
        else if (me > 0) out.worst = 1e30;
    }
    out.rms = r2 > 0 ? std::sqrt(e2 / r2) : 0;
    return out;
}

struct Layer {
    int T, E;
    std::vector<int32_t> cnt, off, src, order;   // per expert; sorted row -> token; experts with rows
    std::vector<int32_t> bh;                     // bounds: absolute per expert in order, then per group relative
};
Layer route(int T, int E, std::mt19937& rng, int hot) {
    Layer L{T, E, {}, {}, {}, {}, {}};
    std::vector<int32_t> ids((size_t) T * K);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            int e;
            bool dup;
            do {
                e = (hot > 0 && k < 3 && rng() % 4 != 0) ? (int) (rng() % (unsigned) hot) : (int) (rng() % (unsigned) E);
                dup = false;
                for (int j = 0; j < k; ++j) dup |= ids[(size_t) t * K + j] == e;
            } while (dup);
            ids[(size_t) t * K + k] = e;
        }
    L.cnt.assign((size_t) E, 0);
    for (int32_t e : ids) ++L.cnt[(size_t) e];
    L.off.assign((size_t) E + 1, 0);
    for (int e = 0; e < E; ++e) L.off[(size_t) e + 1] = L.off[(size_t) e] + L.cnt[(size_t) e];
    std::vector<int32_t> fill(L.off.begin(), L.off.end() - 1);
    L.src.resize(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) L.src[(size_t) fill[(size_t) ids[i]]++] = (int32_t) (i / K);
    for (int e = 0; e < E; ++e) if (L.cnt[(size_t) e] > 0) L.order.push_back(e);
    const size_t n = L.order.size(), ng = (n + GROUP - 1) / GROUP;
    L.bh.assign(n + 1 + ng * (GROUP + 1), 0);
    for (size_t j = 0; j < n; ++j) L.bh[j] = L.off[(size_t) L.order[j]];
    L.bh[n] = (int32_t) ids.size();
    for (size_t g = 0; g < ng; ++g)
        for (size_t i = 0; i <= GROUP; ++i)
            L.bh[n + 1 + g * (GROUP + 1) + i] = L.bh[std::min(n, g * GROUP + i)] - L.bh[g * GROUP];
    return L;
}

constexpr size_t TAIL = 4096;
struct Bufs {
    Dev xq, gu, h, hq, dm, ident, bounds, grp_gu, grp_d;
    Bufs(int64_t rows, size_t nb)
        : xq(mmq::q8_bytes(rows, N)), gu((size_t) rows * 1280 * 4), h((size_t) rows * FF * 4),
          hq(mmq::q8_bytes(rows, FF)), dm((size_t) rows * N * 4), ident((size_t) rows * 4), bounds(nb * 4),
          grp_gu(GROUP * mmq::matrix_bytes(GGML_TYPE_NVFP4, 1280, N) + TAIL),
          grp_d(GROUP * mmq::matrix_bytes(GGML_TYPE_NVFP4, N, FF) + TAIL + GROUP * 16) {}
    float* scales() const { return (float*) (grp_d.as<uint8_t>() + GROUP * mmq::matrix_bytes(GGML_TYPE_NVFP4, N, FF) + TAIL); }
};

// expert_mmq.cpp's sequence for one layer; `grouped`: one gather launch per group, else one per expert
void run_mmq(mmq::Context& ctx, Bufs& b, const Layer& L, const float* x_dev, const int32_t* src_dev,
             const std::vector<const uint8_t*>& blob, bool grouped, cudaStream_t s) {
    const size_t gub = mmq::matrix_bytes(GGML_TYPE_NVFP4, 1280, N), db = mmq::matrix_bytes(GGML_TYPE_NVFP4, N, FF);
    const int64_t rows = (int64_t) L.T * K;
    const size_t n = L.order.size();
    ck(cudaMemcpyAsync(b.bounds.p, L.bh.data(), L.bh.size() * 4, cudaMemcpyHostToDevice, s), "bounds");
    mmq::iota(b.ident.as<int32_t>(), rows, s);
    mmq::quantize(x_dev, src_dev, b.xq.p, GGML_TYPE_NVFP4, N, N, rows, s);
    mmq::GatherGroup gg;
    for (size_t j = 0; j < n; ++j) {
        const size_t q = j % GROUP;
        const uint8_t* bl = blob[(size_t) L.order[j]];
        if (grouped) {
            gg.blob[q] = bl;
            gg.n = (int) q + 1;
        } else {
            mmq::gather_native(bl, bl + UP_OFF, gub / 2, bl + DOWN_OFF, db, b.grp_gu.as<uint8_t>() + q * gub,
                               b.grp_d.as<uint8_t>() + q * db, s, bl + TAIL_OFF, b.scales() + 4 * q);
        }
        if (q + 1 < GROUP && j + 1 < n) continue;
        if (grouped) {
            if (!mmq::gather_native_group(gg, UP_OFF, gub / 2, DOWN_OFF, db, b.grp_gu.p, gub, b.grp_d.p, db, s, TAIL_OFF,
                                          b.scales()))
                throw std::runtime_error("gather_native_group refused aligned blobs");
            gg = mmq::GatherGroup{};
        }
        const size_t j0 = j - q, g = j0 / GROUP;
        const int ngx = (int) (q + 1);
        const int64_t r0 = L.bh[j0], nr = L.bh[j + 1] - r0;
        int64_t maxr = 0;
        for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, L.cnt[(size_t) L.order[i]]);
        ck(cudaMemsetAsync(b.grp_gu.as<uint8_t>() + (size_t) ngx * gub, 0, TAIL, s), "tail");
        ck(cudaMemsetAsync(b.grp_d.as<uint8_t>() + (size_t) ngx * db, 0, TAIL, s), "tail");
        const int32_t* rel = b.bounds.as<int32_t>() + n + 1 + g * (GROUP + 1);
        mmq::Product gu;
        gu.w = b.grp_gu.p; gu.type = GGML_TYPE_NVFP4; gu.w_rows = 1280; gu.w_cols = N; gu.expert_bytes = gub;
        gu.n = ngx; gu.xq = b.xq.p; gu.bounds = b.bounds.as<int32_t>() + j0; gu.ids = b.ident.as<int32_t>();
        gu.total_rows = rows; gu.max_rows = maxr; gu.dst = b.gu.as<float>(); gu.ld_dst = 1280;
        ctx.run(gu, s);
        mmq::swiglu(b.gu.as<float>() + r0 * 1280, b.h.as<float>() + r0 * FF, nr, FF, false, s, b.scales(), rel, ngx);
        mmq::quantize(b.h.as<float>() + r0 * FF, nullptr, b.hq.p, GGML_TYPE_NVFP4, FF, FF, nr, s);
        mmq::Product dn;
        dn.w = b.grp_d.p; dn.type = GGML_TYPE_NVFP4; dn.w_rows = N; dn.w_cols = FF; dn.expert_bytes = db;
        dn.n = ngx; dn.xq = b.hq.p; dn.bounds = rel; dn.ids = b.ident.as<int32_t>(); dn.total_rows = nr;
        dn.max_rows = maxr; dn.dst = b.dm.as<float>() + r0 * N; dn.ld_dst = N;
        ctx.run(dn, s);
    }
}

std::vector<float> download(const Dev& d, size_t n) {
    std::vector<float> h(n);
    ck(cudaMemcpy(h.data(), d.p, n * 4, cudaMemcpyDeviceToHost), "download");
    return h;
}
// FNV-1a over a float array's bytes: a build's outputs on this layer, to compare builds bit for bit
uint64_t fnv(const std::vector<float>& v) {
    uint64_t h = 1469598103934665603ull;
    const auto* b = (const unsigned char*) v.data();
    for (size_t i = 0; i < v.size() * 4; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// the same layer through the FP4 tensor-core path
struct F4 {
    Dev a4x, gsx, tox, a4h, gsh, toh;
    F4(int64_t rows, size_t n)
        : a4x(fp4::a4_bytes(rows, N, (int) n)), gsx(fp4::scale_count(rows, (int) n) * 4), tox((n + 1) * 4),
          a4h(fp4::a4_bytes(rows, FF, GROUP)), gsh(fp4::scale_count(rows, GROUP) * 4), toh((GROUP + 1) * 4) {}
};
void run_fp4(F4& f, Bufs& b, const Layer& L, const float* x_dev, const int32_t* src_dev,
             const std::vector<const uint8_t*>& blob, cudaStream_t s) {
    const int64_t rows = (int64_t) L.T * K;
    const size_t n = L.order.size();
    ck(cudaMemcpyAsync(b.bounds.p, L.bh.data(), L.bh.size() * 4, cudaMemcpyHostToDevice, s), "bounds");
    fp4::plan(b.bounds.as<int32_t>(), (int) n, f.tox.as<int32_t>(), s);
    fp4::quantize(x_dev, src_dev, b.bounds.as<int32_t>(), f.tox.as<int32_t>(), (int) n, f.a4x.p, f.gsx.as<float>(), N, N,
                  rows, s);
    for (size_t j0 = 0; j0 < n; j0 += GROUP) {
        const size_t j1 = std::min(n, j0 + GROUP), g = j0 / GROUP;
        const int ngx = (int) (j1 - j0);
        const int64_t r0 = L.bh[j0], nr = L.bh[j1] - r0;
        int64_t maxr = 0;
        for (size_t i = j0; i < j1; ++i) maxr = std::max<int64_t>(maxr, L.cnt[(size_t) L.order[i]]);
        const int32_t* rel = b.bounds.as<int32_t>() + n + 1 + g * (GROUP + 1);
        fp4::Product gu;
        for (int q = 0; q < ngx; ++q) gu.blob[q] = blob[(size_t) L.order[j0 + (size_t) q]];
        gu.w_off = 0; gu.w_rows = 1280; gu.w_cols = N; gu.n = ngx; gu.a4 = f.a4x.p; gu.gs = f.gsx.as<float>();
        gu.bounds = b.bounds.as<int32_t>() + j0; gu.tile_off = f.tox.as<int32_t>() + j0; gu.dst = b.gu.as<float>();
        gu.ld_dst = 1280; gu.max_rows = maxr;
        fp4::run(gu, s);
        fp4::gather_tails(gu, TAIL_OFF, b.scales(), s);
        mmq::swiglu(b.gu.as<float>() + r0 * 1280, b.h.as<float>() + r0 * FF, nr, FF, false, s, b.scales(), rel, ngx);
        fp4::plan(rel, ngx, f.toh.as<int32_t>(), s);
        fp4::quantize(b.h.as<float>() + r0 * FF, nullptr, rel, f.toh.as<int32_t>(), ngx, f.a4h.p, f.gsh.as<float>(), FF, FF,
                      nr, s);
        fp4::Product dn = gu;
        dn.w_off = DOWN_OFF; dn.w_rows = N; dn.w_cols = FF; dn.a4 = f.a4h.p; dn.gs = f.gsh.as<float>(); dn.bounds = rel;
        dn.tile_off = f.toh.as<int32_t>(); dn.dst = b.dm.as<float>() + r0 * N; dn.ld_dst = N;
        fp4::run(dn, s);
    }
}

// The token planes against the tiles: every row's codes, sub-block scales and token scale must be the bytes quantize()
// put in its tile (the tile's 16-byte code chunks swizzled by row).
bool token_planes_match(const F4& f, const Layer& L, const float* x_dev, const int32_t* src_dev, cudaStream_t s) {
    const int64_t rows = (int64_t) L.T * K;
    const size_t n = L.order.size();
    constexpr int NKT = N / 128, ST = 4608;
    Dev a4t(fp4::token_bytes(L.T, N)), gst((size_t) L.T * 4), bounds((n + 1) * 4);
    ck(cudaMemcpyAsync(bounds.p, L.bh.data(), (n + 1) * 4, cudaMemcpyHostToDevice, s), "bounds");
    fp4::plan(bounds.as<int32_t>(), (int) n, f.tox.as<int32_t>(), s);
    fp4::quantize(x_dev, src_dev, bounds.as<int32_t>(), f.tox.as<int32_t>(), (int) n, f.a4x.p, f.gsx.as<float>(), N, N,
                  rows, s);
    fp4::quantize_tokens(x_dev, L.T, N, N, a4t.p, gst.as<float>(), s);
    ck(cudaStreamSynchronize(s), "sync planes");
    std::vector<uint8_t> tiles(f.a4x.bytes), tok(a4t.bytes);
    std::vector<float> gs(f.gsx.bytes / 4), gt((size_t) L.T);
    std::vector<int32_t> tox(n + 1);
    ck(cudaMemcpy(tiles.data(), f.a4x.p, tiles.size(), cudaMemcpyDeviceToHost), "d");
    ck(cudaMemcpy(tok.data(), a4t.p, tok.size(), cudaMemcpyDeviceToHost), "d");
    ck(cudaMemcpy(gs.data(), f.gsx.p, gs.size() * 4, cudaMemcpyDeviceToHost), "d");
    ck(cudaMemcpy(gt.data(), gst.p, gt.size() * 4, cudaMemcpyDeviceToHost), "d");
    ck(cudaMemcpy(tox.data(), f.tox.p, tox.size() * 4, cudaMemcpyDeviceToHost), "d");
    const uint8_t* scales = tok.data() + (size_t) L.T * (N / 2);
    int64_t bad = 0;
    for (size_t j = 0; j < n; ++j)
        for (int32_t r = L.bh[j]; r < L.bh[j + 1]; ++r) {
            const int64_t pos = (int64_t) tox[j] * 64 + (r - L.bh[j]), tile = pos / 64;
            const int rr = (int) (pos % 64);
            const int32_t t = L.src[(size_t) r];
            bad += std::memcmp(&gs[(size_t) pos], &gt[(size_t) t], 4) != 0;
            for (int kt = 0; kt < NKT; ++kt) {
                const uint8_t* tp = tiles.data() + (size_t) (tile * NKT + kt) * ST;
                for (int q = 0; q < 4; ++q)
                    bad += std::memcmp(tp + rr * 64 + ((q ^ ((rr >> 1) & 3)) << 4),
                                       tok.data() + (size_t) t * (N / 2) + kt * 64 + 16 * q, 16) != 0;
                bad += std::memcmp(tp + 4096 + rr * 8, scales + (size_t) t * (N / 16) + kt * 8, 8) != 0;
            }
        }
    std::printf("  token planes == the tiles' codes, scales and token scales (bitwise, %lld rows): %s\n", (long long) rows,
                bad == 0 ? "yes" : "NO");
    return bad == 0;
}

// The gate/up product from the token planes with the SwiGLU in its epilogue, every group at once into absolute H rows.
void run_fused_h(const F4& f, Bufs& b, const Layer& L, const float* x_dev, const int32_t* src_dev,
                 const std::vector<const uint8_t*>& blob, float* h_abs, cudaStream_t s) {
    const size_t n = L.order.size();
    ck(cudaMemcpyAsync(b.bounds.p, L.bh.data(), L.bh.size() * 4, cudaMemcpyHostToDevice, s), "bounds");
    fp4::quantize_tokens(x_dev, L.T, N, N, f.a4x.p, f.gsx.as<float>(), s);
    for (size_t j0 = 0; j0 < n; j0 += GROUP) {
        const size_t j1 = std::min(n, j0 + GROUP);
        int64_t maxr = 0;
        for (size_t i = j0; i < j1; ++i) maxr = std::max<int64_t>(maxr, L.cnt[(size_t) L.order[i]]);
        fp4::Product gu;
        for (size_t q = j0; q < j1; ++q) gu.blob[q - j0] = blob[(size_t) L.order[q]];
        gu.w_off = 0; gu.w_rows = 1280; gu.w_cols = N; gu.n = (int) (j1 - j0); gu.a4 = f.a4x.p; gu.gs = f.gsx.as<float>();
        gu.bounds = b.bounds.as<int32_t>() + j0; gu.ids = src_dev; gu.tokens = L.T; gu.swiglu = true; gu.tail_off = TAIL_OFF;
        gu.dst = h_abs; gu.ld_dst = FF; gu.max_rows = maxr;
        fp4::run(gu, s);
    }
}

// The production sequence: `fp4::run_group` over each group of up to 16 experts, GU and H holding only a run's rows,
// in runs of at most `row_cap` rows.  Buffers past the run rows carry guard bytes that must stay untouched.
constexpr size_t kGuardRows = 64, kGuardBytes = 4096;
struct F4Run {
    int64_t cap_rows;
    Dev h, a4h, gsh, th;
    F4Run(int64_t rows)
        : cap_rows(rows), h((size_t) (rows + kGuardRows) * FF * 4), a4h(fp4::a4_bytes(rows, FF, GROUP) + kGuardBytes),
          gsh(fp4::scale_count(rows, GROUP) * 4 + kGuardBytes), th(2 * (GROUP + 1) * 4) {}
};
bool guard_clear(const void* base, size_t from, size_t to) {
    std::vector<uint8_t> v(to - from);
    ck(cudaMemcpy(v.data(), (const uint8_t*) base + from, v.size(), cudaMemcpyDeviceToHost), "guard");
    for (uint8_t c : v) if (c != 0xff) return false;
    return true;
}
// expert_fp4.cpp's FP4 sequence for one layer: the token planes, then each group in runs of at most `row_cap` rows
int enqueue_fp4_group(F4& f, F4Run& r, Bufs& b, const Layer& L, const float* x_dev, const int32_t* src_dev,
                      const std::vector<const uint8_t*>& blob, int64_t row_cap, cudaStream_t s) {
    const size_t n = L.order.size();
    ck(cudaMemcpyAsync(b.bounds.p, L.bh.data(), L.bh.size() * 4, cudaMemcpyHostToDevice, s), "bounds");
    fp4::quantize_tokens(x_dev, L.T, N, N, f.a4x.p, f.gsx.as<float>(), s);
    int runs = 0;
    for (size_t j0 = 0; j0 < n; j0 += GROUP) {
        const int ngx = (int) std::min<size_t>(GROUP, n - j0);
        fp4::Group g;
        g.n_embd = N; g.ff = FF;
        g.n = ngx;
        for (int q = 0; q < ngx; ++q) g.blob[q] = blob[(size_t) L.order[j0 + (size_t) q]];
        g.bounds_host = L.bh.data() + j0;
        g.bounds_dev = b.bounds.as<int32_t>() + j0;
        g.ids = src_dev; g.a4x = f.a4x.p; g.gsx = f.gsx.as<float>(); g.tokens = L.T;
        g.down_off = DOWN_OFF; g.tail_off = TAIL_OFF;
        g.h = r.h.as<float>(); g.dm = b.dm.as<float>();
        g.a4h = r.a4h.p; g.gsh = r.gsh.as<float>(); g.toh = r.th.as<int32_t>(); g.rel = g.toh + (GROUP + 1);
        runs += fp4::run_group(g, row_cap, s);
    }
    return runs;
}
// returns the number of runs; `guards` is cleared when anything wrote past a run's rows
int run_fp4_group(F4& f, F4Run& r, Bufs& b, const Layer& L, const float* x_dev, const int32_t* src_dev,
                  const std::vector<const uint8_t*>& blob, int64_t row_cap, bool& guards, cudaStream_t s) {
    ck(cudaMemsetAsync(r.h.p, 0xff, r.h.bytes, s), "guard");
    ck(cudaMemsetAsync(r.a4h.p, 0xff, r.a4h.bytes, s), "guard");
    ck(cudaMemsetAsync(r.gsh.p, 0xff, r.gsh.bytes, s), "guard");
    const int runs = enqueue_fp4_group(f, r, b, L, x_dev, src_dev, blob, row_cap, s);
    ck(cudaStreamSynchronize(s), "sync group");
    guards = guard_clear(r.h.p, (size_t) r.cap_rows * FF * 4, r.h.bytes) &&
             guard_clear(r.a4h.p, fp4::a4_bytes(r.cap_rows, FF, GROUP), r.a4h.bytes) &&
             guard_clear(r.gsh.p, fp4::scale_count(r.cap_rows, GROUP) * 4, r.gsh.bytes);
    return runs;
}

// BF16 rounding to nearest even (the device's __float2bfloat16_rn on finite values)
float bf16r(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}
std::vector<float> download_bf16(const void* p, size_t n) {
    std::vector<uint16_t> h(n);
    ck(cudaMemcpy(h.data(), p, n * 2, cudaMemcpyDeviceToHost), "download bf16");
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t) h[i] << 16;
        std::memcpy(&out[i], &u, 4);
    }
    return out;
}

// The W4A16 sequence (expert_fp4.cpp with BF16 activations): the token rows in BF16, then each group in runs of at most
// `row_cap` rows, H holding a run's rows as BF16.
struct W16 {
    int64_t cap_rows;
    Dev a16x, h, th;
    W16(int64_t T, int64_t rows) : cap_rows(rows), a16x(fp4::bf16_bytes(T, N)), h(fp4::bf16_bytes(rows + kGuardRows, FF)),
                                   th(2 * (GROUP + 1) * 4) {}
};
// `h_abs` (optional, with an unsplit cap: one run per group): every row's H, absolute, read back after each group
int run_w4a16(W16& w, Bufs& b, const Layer& L, const float* x_dev, const int32_t* src_dev,
              const std::vector<const uint8_t*>& blob, int64_t row_cap, cudaStream_t s,
              std::vector<float>* h_abs = nullptr) {
    const size_t n = L.order.size();
    ck(cudaMemcpyAsync(b.bounds.p, L.bh.data(), L.bh.size() * 4, cudaMemcpyHostToDevice, s), "bounds");
    fp4::to_bf16(x_dev, L.T, N, N, w.a16x.p, s);
    int runs = 0;
    for (size_t j0 = 0; j0 < n; j0 += GROUP) {
        fp4::Group g;
        g.n_embd = N; g.ff = FF;
        g.n = (int) std::min<size_t>(GROUP, n - j0);
        for (int q = 0; q < g.n; ++q) g.blob[q] = blob[(size_t) L.order[j0 + (size_t) q]];
        g.bounds_host = L.bh.data() + j0;
        g.bounds_dev = b.bounds.as<int32_t>() + j0;
        g.ids = src_dev; g.a16x = w.a16x.p; g.tokens = L.T;
        g.down_off = DOWN_OFF; g.tail_off = TAIL_OFF;
        g.h = w.h.as<float>(); g.dm = b.dm.as<float>();
        g.toh = w.th.as<int32_t>(); g.rel = g.toh + (GROUP + 1);
        const int nr = fp4::run_group(g, row_cap, s);
        runs += nr;
        if (h_abs) {
            if (nr != 1) throw std::runtime_error("h_abs needs one run per group");
            const int64_t r0 = L.bh[j0], rn = L.bh[j0 + (size_t) g.n] - r0;
            ck(cudaStreamSynchronize(s), "sync group H");
            const std::vector<float> hg = download_bf16(w.h.p, (size_t) rn * FF);
            std::copy(hg.begin(), hg.end(), h_abs->begin() + r0 * FF);
        }
    }
    return runs;
}
}  // namespace
