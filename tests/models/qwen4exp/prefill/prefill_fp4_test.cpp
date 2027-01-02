// prefill_fp4_test - the prompt path's NVFP4 experts on the FP4 block-scaled tensor cores (moe_fp4.hpp) next to the MMQ
// path they replace, at the real geometry (gate/up 1280 x 2560, down 2560 x 640) on synthetic NVFP4 experts (sub-block
// scales over 13 binades, UE4M3 subnormals included; tails {s_gate, s_up, s_down} in 0.004..0.03), in expert_fp4.cpp's
// sequence (16-expert groups, activations to codes, gate/up, SwiGLU, H to codes, down).  Checked against CPU references:
//   - FP4: the same A4 roundings (token scale amax / (6 * 448), UE4M3 per 16, E2M1 codes) in double: gate/up RMS 1e-5,
//     down RMS 1e-4; and an output that does not depend on the token's tile or neighbours (bitwise).  The unrounded
//     activations in double: layer output RMS 0.2 (the W4A4 rounding error itself).  The MMQ output: RMS 0.2.
//   - MMQ: `same`, double-precision math on MMQ's own int8 roundings (gate/up RMS 1e-5, worst row 1e-4; after the down
//     product RMS 2e-4, worst row 1e-2); `double` on the unrounded activations (RMS 2.5e-2); the FP16 fallback it
//     replaced (RMS 2e-2).  The per-expert gather and the grouped gather give bitwise equal outputs; a zero token stays 0.
// The production gate/up reads each row's token from token planes (fp4::quantize_tokens) and leaves the tail-scaled
// SwiGLU from its epilogue: the planes must hold the bytes quantize() puts in the tiles, H the bits of the plain
// product followed by mmq::swiglu (and the A4 reference in double to RMS 1e-5).  The group path (`fp4::run_group`, what
// expert_fp4.cpp runs) with H holding only a run's rows must equal the absolute-row sequence of the plain kernels bitwise,
// and so must every split of a group into runs (a row cap from one expert to none), on two routings with hot experts,
// with nothing written past the run's rows.  W4A16 (BF16 activations): the layer against double math on the same
// roundings (x and H to BF16) to RMS 4e-3, its down product on its own H to 1e-5, the unrounded double to 1e-2, every
// split into runs bitwise equal, a zero token exactly 0.  Edge activations: zero sub-blocks
// next to non-zero ones, tokens scaled by 1e-30 and 1e30, one huge sub-block in a tiny token: finite, zero stays zero,
// and the gate/up product follows the A4 reference.  Then a microbench line (--no-bench skips it).  Exit 77 without a
// CUDA device.
#include "prefill_fp4_support.hpp"
#include "basalt/kernels/bf16_bits.hpp"

namespace {

// Every split of a group into runs must give the absolute-row sequence's output bit for bit.
bool split_equivalence(const char* name, const Layer& L, const float* x_dev, const std::vector<const uint8_t*>& blob,
                       cudaStream_t s) {
    const int64_t rows = (int64_t) L.T * K;
    const size_t n = L.order.size(), groups = (n + GROUP - 1) / GROUP;
    Dev src_dev((size_t) rows * 4);
    ck(cudaMemcpyAsync(src_dev.p, L.src.data(), L.src.size() * 4, cudaMemcpyHostToDevice, s), "src");
    Bufs b(rows, L.bh.size());
    F4 f(rows, n);
    ck(cudaMemsetAsync(b.dm.p, 0xff, (size_t) rows * N * 4, s), "clr");
    run_fp4(f, b, L, x_dev, src_dev.as<int32_t>(), blob, s);
    ck(cudaStreamSynchronize(s), "sync abs");
    const std::vector<float> ref = download(b.dm, (size_t) rows * N);
    int64_t maxcnt = 0;
    for (int32_t c : L.cnt) maxcnt = std::max<int64_t>(maxcnt, c);
    bool ok = true;
    int runs_unsplit = 0, runs_small = 0;
    for (int64_t cap : {(int64_t) 1 << 40, (int64_t) 2 * 64 + 1, (int64_t) 65, maxcnt, (int64_t) 1}) {
        F4Run r(std::min<int64_t>(rows, std::max(cap, maxcnt)));
        ck(cudaMemsetAsync(b.dm.p, 0xff, (size_t) rows * N * 4, s), "clr");
        bool guards = true;
        const int runs = run_fp4_group(f, r, b, L, x_dev, src_dev.as<int32_t>(), blob, cap, guards, s);
        const std::vector<float> y = download(b.dm, (size_t) rows * N);
        const bool same = std::memcmp(y.data(), ref.data(), ref.size() * 4) == 0;
        if (cap > rows) runs_unsplit = runs;
        if (cap == 65) runs_small = runs;
        std::printf("  %s: cap %lld rows: %d runs over %zu groups, bitwise equal to the absolute-row sequence: %s, guards: %s\n",
                    name, (long long) std::min<int64_t>(cap, rows), runs, groups, same ? "yes" : "NO", guards ? "clear" : "WRITTEN");
        ok &= same && guards;
        if (cap == 1) ok &= runs == (int) n;
    }
    ok &= runs_unsplit == (int) groups && runs_small > (int) groups;   // the split really happened, and only when capped
    return ok;
}

// Edge activations through the quantizer and the gate/up product (the A4 reference in double), and the whole group path
// on those without the 1e30 tokens (SwiGLU of a 1e30 gate and up overflows by itself).
bool edge_activations(const std::vector<std::vector<uint8_t>>& host, const std::vector<const uint8_t*>& blob,
                      cudaStream_t s) {
    constexpr int R = 8;   // tokens: 0 zero, 1 zero sub-blocks between non-zero, 2 first half zero, 3 x 1e-30, 4 x 1e30,
                           // 5 one 1e30 sub-block in a 1e-30 token, 6 normal, 7 a lone 1e-30 value in a zero token
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) R * N);
    for (float& v : x) v = nd(rng);
    for (int c = 0; c < N; ++c) {
        float* t0 = x.data();
        float* t1 = x.data() + (size_t) N;
        float* t2 = x.data() + (size_t) 2 * N;
        float* t3 = x.data() + (size_t) 3 * N;
        float* t4 = x.data() + (size_t) 4 * N;
        float* t5 = x.data() + (size_t) 5 * N;
        float* t7 = x.data() + (size_t) 7 * N;
        t0[c] = 0.0f;
        if ((c / 16) % 2 == 1) t1[c] = 0.0f;
        if (c < N / 2) t2[c] = 0.0f;
        t3[c] *= 1e-30f;
        t4[c] *= 1e30f;
        t5[c] *= (c / 16 == 7) ? 1e30f : 1e-30f;
        t7[c] = c == 1234 ? 1e-30f : 0.0f;
    }
    Dev x_dev((size_t) R * N * 4);
    ck(cudaMemcpyAsync(x_dev.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice, s), "x");
    const int32_t bounds[2] = {0, R};
    Dev bd(8);
    ck(cudaMemcpyAsync(bd.p, bounds, 8, cudaMemcpyHostToDevice, s), "bounds");
    F4 f(R, 1);
    fp4::plan(bd.as<int32_t>(), 1, f.tox.as<int32_t>(), s);
    fp4::quantize(x_dev.as<float>(), nullptr, bd.as<int32_t>(), f.tox.as<int32_t>(), 1, f.a4x.p, f.gsx.as<float>(), N, N, R, s);
    Dev gu((size_t) R * 1280 * 4);
    ck(cudaMemsetAsync(gu.p, 0xff, gu.bytes, s), "clr");
    fp4::Product p;
    p.blob[0] = blob[0];
    p.w_off = 0; p.w_rows = 1280; p.w_cols = N; p.n = 1;
    p.a4 = f.a4x.p; p.gs = f.gsx.as<float>(); p.bounds = bd.as<int32_t>(); p.tile_off = f.tox.as<int32_t>();
    p.dst = gu.as<float>(); p.ld_dst = 1280; p.max_rows = R;
    fp4::run(p, s);
    ck(cudaStreamSynchronize(s), "sync edge");
    const std::vector<float> y = download(gu, (size_t) R * 1280);
    std::vector<float> w((size_t) 2 * FF * N);
    const auto* tr = ggml_get_type_traits(GGML_TYPE_NVFP4);
    for (int r = 0; r < 2 * FF; ++r) tr->to_float(host[0].data() + (size_t) r * GU_ROW, w.data() + (size_t) r * N, N);
    bool ok = true;
    std::vector<float> x4(N);
    for (int t = 0; t < R; ++t) {
        a4_round(x.data() + (size_t) t * N, x4.data(), N);
        double e2 = 0, r2 = 0;
        bool finite = true, zero = true;
        for (int o = 0; o < 1280; ++o) {
            double ref = 0;
            for (int c = 0; c < N; ++c) ref += (double) w[(size_t) o * N + c] * x4[(size_t) c];
            const float v = y[(size_t) t * 1280 + o];
            finite &= std::isfinite(v);
            zero &= v == 0.0f;
            e2 += ((double) v - ref) * ((double) v - ref);
            r2 += ref * ref;
        }
        const double rel = r2 > 0 ? std::sqrt(e2 / r2) : (e2 > 0 ? 1e30 : 0.0);
        // a token whose A4 reference is exactly zero must give exactly zero
        const bool ref_zero = r2 == 0;
        const bool good = finite && rel <= 1e-4 && (!ref_zero || zero);
        std::printf("  edge token %d: gate/up vs A4 reference rel rms %.3e, finite %s%s -> %s\n", t, rel, finite ? "yes" : "NO",
                    ref_zero ? ", reference exactly zero" : "", good ? "ok" : "FAIL");
        ok &= good;
    }
    // the whole path on the tokens without the huge values
    {
        const int keep[6] = {0, 1, 2, 3, 6, 7};
        constexpr int RK = 6;
        std::vector<float> xk((size_t) RK * N);
        for (int i = 0; i < RK; ++i) std::memcpy(xk.data() + (size_t) i * N, x.data() + (size_t) keep[i] * N, N * 4);
        Dev xk_dev(xk.size() * 4);
        ck(cudaMemcpyAsync(xk_dev.p, xk.data(), xk.size() * 4, cudaMemcpyHostToDevice, s), "x");
        Layer L;
        L.T = RK;
        L.E = 1;
        L.cnt = {RK};
        L.off = {0, RK};
        L.src.resize(RK);
        for (int i = 0; i < RK; ++i) L.src[(size_t) i] = i;
        L.order = {0};
        L.bh = {0, RK, 0, RK};
        // rows = T * K in the helpers: this layer has RK rows, so describe it with K = 1 rows by hand
        Dev src_dev((size_t) RK * 4), bdev(L.bh.size() * 4), dm((size_t) RK * N * 4);
        ck(cudaMemcpyAsync(src_dev.p, L.src.data(), RK * 4, cudaMemcpyHostToDevice, s), "src");
        ck(cudaMemcpyAsync(bdev.p, L.bh.data(), L.bh.size() * 4, cudaMemcpyHostToDevice, s), "bounds");
        F4 fk(RK, 1);
        fp4::quantize_tokens(xk_dev.as<float>(), RK, N, N, fk.a4x.p, fk.gsx.as<float>(), s);
        F4Run r(RK);
        ck(cudaMemsetAsync(dm.p, 0xff, dm.bytes, s), "clr");
        fp4::Group g;
        g.n_embd = N; g.ff = FF;
        g.n = 1;
        g.blob[0] = blob[0];
        g.bounds_host = L.bh.data();
        g.bounds_dev = bdev.as<int32_t>();
        g.ids = src_dev.as<int32_t>(); g.a4x = fk.a4x.p; g.gsx = fk.gsx.as<float>(); g.tokens = RK;
        g.down_off = DOWN_OFF; g.tail_off = TAIL_OFF;
        g.h = r.h.as<float>(); g.dm = dm.as<float>();
        g.a4h = r.a4h.p; g.gsh = r.gsh.as<float>(); g.toh = r.th.as<int32_t>(); g.rel = g.toh + (GROUP + 1);
        fp4::run_group(g, 1 << 20, s);
        ck(cudaStreamSynchronize(s), "sync edge path");
        const std::vector<float> o = download(dm, (size_t) RK * N);
        for (int i = 0; i < RK; ++i) {
            bool finite = true, zero = true;
            double mx = 0;
            for (int c = 0; c < N; ++c) {
                const float v = o[(size_t) i * N + c];
                finite &= std::isfinite(v);
                zero &= v == 0.0f;
                mx = std::max(mx, (double) std::fabs(v));
            }
            const bool must_zero = keep[i] == 0;   // the all-zero token
            const bool good = finite && (!must_zero || zero) && (keep[i] != 3 || mx < 1e-20);
            std::printf("  edge token %d through the whole path: finite %s, max |out| %.3e%s -> %s\n", keep[i],
                        finite ? "yes" : "NO", mx, must_zero ? " (must be exactly 0)" : "", good ? "ok" : "FAIL");
            ok &= good;
        }
    }
    return ok;
}

int parity(cudaStream_t s) {
    constexpr int T = 160, E = 40, ZERO = 33;
    std::mt19937 rng(4040);
    std::vector<std::vector<uint8_t>> host((size_t) E);
    std::vector<std::array<float, 3>> tails((size_t) E);
    for (int e = 0; e < E; ++e) host[(size_t) e] = make_blob(rng, tails[(size_t) e].data());
    std::vector<std::unique_ptr<Dev>> dev;
    std::vector<const uint8_t*> blob((size_t) E);
    for (int e = 0; e < E; ++e) {
        dev.push_back(std::make_unique<Dev>(BYTES));
        ck(cudaMemcpy(dev.back()->p, host[(size_t) e].data(), BYTES, cudaMemcpyHostToDevice), "blob");
        blob[(size_t) e] = dev.back()->as<uint8_t>();
    }
    std::vector<float> x((size_t) T * N);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : x) v = nd(rng) * (rng() % 200 == 0 ? 12.0f : 1.0f);
    std::fill(x.begin() + (size_t) ZERO * N, x.begin() + (size_t) (ZERO + 1) * N, 0.0f);
    const Layer L = route(T, E, rng, 2);   // experts 0, 1 hot: several 64-row tiles
    const int64_t rows = (int64_t) T * K;
    std::printf("parity: %d tokens, %d experts, %zu with rows, max rows per expert %d\n", T, E, L.order.size(),
                *std::max_element(L.cnt.begin(), L.cnt.end()));

    Dev x_dev(x.size() * 4), src_dev((size_t) rows * 4);
    ck(cudaMemcpy(x_dev.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(src_dev.p, L.src.data(), L.src.size() * 4, cudaMemcpyHostToDevice), "src");
    ck(cudaDeviceSynchronize(), "uploads");
    mmq::Context ctx;
    Bufs b(rows, L.bh.size());
    run_mmq(ctx, b, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, false, s);
    ck(cudaStreamSynchronize(s), "sync");
    const std::vector<float> y1 = download(b.dm, (size_t) rows * N);
    ck(cudaMemsetAsync(b.dm.p, 0xff, (size_t) rows * N * 4, s), "sentinel");
    ck(cudaMemsetAsync(b.scales(), 0xff, GROUP * 16, s), "sentinel");
    run_mmq(ctx, b, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, true, s);
    ck(cudaStreamSynchronize(s), "sync");
    const std::vector<float> y = download(b.dm, (size_t) rows * N), ygu = download(b.gu, (size_t) rows * 1280);
    F4 f4(rows, L.order.size());
    ck(cudaMemsetAsync(b.dm.p, 0, (size_t) rows * N * 4, s), "clr");
    ck(cudaMemsetAsync(b.gu.p, 0, (size_t) rows * 1280 * 4, s), "clr");
    run_fp4(f4, b, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, s);
    ck(cudaStreamSynchronize(s), "sync fp4");
    const std::vector<float> fy = download(b.dm, (size_t) rows * N), fgu = download(b.gu, (size_t) rows * 1280),
                             fh = download(b.h, (size_t) rows * FF);
    const bool same_gather = std::memcmp(y.data(), y1.data(), y.size() * 4) == 0;
    // the production gate/up: token planes, SwiGLU in the epilogue; H must be the plain product + mmq::swiglu's bits
    const bool planes_ok = token_planes_match(f4, L, x_dev.as<float>(), src_dev.as<int32_t>(), s);
    Dev hf_dev((size_t) rows * FF * 4);
    ck(cudaMemsetAsync(hf_dev.p, 0xff, hf_dev.bytes, s), "clr");
    run_fused_h(f4, b, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, hf_dev.as<float>(), s);
    ck(cudaStreamSynchronize(s), "sync fused");
    const std::vector<float> hf = download(hf_dev, (size_t) rows * FF);
    const bool fused_same = std::memcmp(hf.data(), fh.data(), hf.size() * 4) == 0;
    std::printf("  fused SwiGLU H == plain gate/up product + mmq::swiglu (bitwise, %lld x %d): %s\n", (long long) rows, FF,
                fused_same ? "yes" : "NO");

    // The flat batch stores SwiGLU in BF16 before it re-quantizes the hidden rows.
    // Compare every hidden element with the grouped result rounded at that boundary.
    // Insert an empty expert between the two hot experts without changing the reference rows.
    constexpr int batch_n = E + 1;
    static_assert(batch_n <= fp4::kMaxBatch);
    std::array<int32_t, batch_n + 1> bounds{};
    bounds[1] = L.off[1];
    std::copy(L.off.begin() + 1, L.off.end(), bounds.begin() + 2);
    Dev bx(fp4::token_bytes(T, N)), gx(T * 4), bh((size_t) rows * FF * 2);
    Dev ah(fp4::a4_bytes(rows, FF, batch_n)), gh(fp4::scale_count(rows, batch_n) * 4), bd((size_t) rows * N * 4);
    Dev off((batch_n + 1) * 4), tile((batch_n + 1) * 4), block((batch_n + 1) * 4);
    ck(cudaMemcpy(off.p, bounds.data(), off.bytes, cudaMemcpyHostToDevice), "batch bounds");
    fp4::Batch batch{};
    batch.n_embd = N; batch.ff = FF; batch.n = batch_n;
    batch.blob[0] = blob[0];
    for (int i = 1; i < batch_n; ++i) batch.blob[i] = blob[(size_t) i - 1];
    batch.bounds = off.as<int32_t>(); batch.ids = src_dev.as<int32_t>();
    batch.tile_off = tile.as<int32_t>(); batch.blk_off = block.as<int32_t>();
    batch.tokens = T; batch.total_rows = rows; batch.down_off = DOWN_OFF; batch.tail_off = TAIL_OFF;
    batch.a4x = bx.p; batch.gsx = gx.as<float>(); batch.h_bf16 = bh.as<uint16_t>();
    batch.a4h = ah.p; batch.gsh = gh.as<float>(); batch.dm = bd.as<float>();
    fp4::quantize_tokens(x_dev.as<float>(), T, N, N, bx.p, gx.as<float>(), s);
    fp4::plan_blocks(off.as<int32_t>(), batch_n, tile.as<int32_t>(), block.as<int32_t>(), s);
    fp4::run_batch(batch, s);
    ck(cudaStreamSynchronize(s), "flat batch");
    std::vector<uint16_t> hidden(hf.size());
    ck(cudaMemcpy(hidden.data(), bh.p, bh.bytes, cudaMemcpyDeviceToHost), "batch hidden");
    bool hidden_ok = true;
    for (size_t i = 0; i < hf.size(); ++i) hidden_ok &= hidden[i] == basalt::kernels::bf16_from_f32(hf[i]);
    const auto batch_down = download(bd, (size_t) rows * N);
    std::vector<float> batch_ref(batch_down.size());

    // the references, an expert at a time on all cores
    std::vector<float> r_same((size_t) rows * N), r_dbl((size_t) rows * N), r_f16((size_t) rows * N),
                       r_gu((size_t) rows * 1280), r_gu4((size_t) rows * 1280), r_dn4((size_t) rows * N),
                       r_h4((size_t) rows * FF);
    const auto* tr = ggml_get_type_traits(GGML_TYPE_NVFP4);
    parallel(E, [&](int e) {
        if (L.cnt[(size_t) e] == 0) return;
        const float sg = tails[(size_t) e][0], su = tails[(size_t) e][1], sd = tails[(size_t) e][2];
        std::vector<float> wgu((size_t) 2 * FF * N), wd((size_t) N * FF);
        for (int r = 0; r < 2 * FF; ++r) tr->to_float(host[(size_t) e].data() + (size_t) r * GU_ROW, wgu.data() + (size_t) r * N, N);
        for (int r = 0; r < N; ++r) tr->to_float(host[(size_t) e].data() + DOWN_OFF + (size_t) r * D_ROW, wd.data() + (size_t) r * FF, FF);
        std::vector<float> wgu16(wgu.size()), wd16(wd.size());
        for (size_t i = 0; i < wgu.size(); ++i) wgu16[i] = f16(wgu[i] * (i < (size_t) FF * N ? sg : su));
        for (size_t i = 0; i < wd.size(); ++i) wd16[i] = f16(wd[i] * sd);
        std::vector<float> xr(N), x16(N), h(FF), hr(FF), hd(FF), h16(FF), x4(N), h4(FF), h4r(FF);
        for (int32_t p = L.off[(size_t) e]; p < L.off[(size_t) e + 1]; ++p) {
            const float* xt = x.data() + (size_t) L.src[(size_t) p] * N;
            q8_round(xt, xr.data(), N);
            a4_round(xt, x4.data(), N);
            for (int c = 0; c < N; ++c) x16[(size_t) c] = f16(xt[c]);
            for (int k = 0; k < FF; ++k) {
                const float* wg = wgu.data() + (size_t) k * N;
                const float* wu = wgu.data() + (size_t) (FF + k) * N;
                const float* wg16 = wgu16.data() + (size_t) k * N;
                const float* wu16 = wgu16.data() + (size_t) (FF + k) * N;
                double g = 0, u = 0, gd = 0, ud = 0, g16 = 0, u16 = 0, g4 = 0, u4 = 0;
                for (int c = 0; c < N; ++c) {
                    g += (double) wg[c] * xr[(size_t) c];
                    u += (double) wu[c] * xr[(size_t) c];
                    gd += (double) wg[c] * xt[c];
                    ud += (double) wu[c] * xt[c];
                    g16 += (double) wg16[c] * x16[(size_t) c];
                    u16 += (double) wu16[c] * x16[(size_t) c];
                    g4 += (double) wg[c] * x4[(size_t) c];
                    u4 += (double) wu[c] * x4[(size_t) c];
                }
                r_gu[(size_t) p * 1280 + k] = (float) g;
                r_gu[(size_t) p * 1280 + FF + k] = (float) u;
                r_gu4[(size_t) p * 1280 + k] = (float) g4;
                r_gu4[(size_t) p * 1280 + FF + k] = (float) u4;
                g4 *= sg; u4 *= su;
                h4[(size_t) k] = (float) (g4 / (1.0 + std::exp(-g4)) * u4 * sd);
                r_h4[(size_t) p * FF + k] = h4[(size_t) k];
                g *= sg; u *= su; gd *= sg; ud *= su;
                h[(size_t) k] = (float) (g / (1.0 + std::exp(-g)) * u * sd);   // MMQ's H carries s_down
                hd[(size_t) k] = (float) (gd / (1.0 + std::exp(-gd)) * ud);
                h16[(size_t) k] = f16((float) (g16 / (1.0 + std::exp(-g16)) * u16));
            }
            q8_round(h.data(), hr.data(), FF);
            a4_round(h4.data(), h4r.data(), FF);
            for (int o = 0; o < N; ++o) {
                const float* w = wd.data() + (size_t) o * FF;
                double a = 0;
                for (int k = 0; k < FF; ++k) a += (double) w[k] * h4r[(size_t) k];
                r_dn4[(size_t) p * N + o] = (float) a;
            }
            for (int k = 0; k < FF; ++k) h4[(size_t) k] = basalt::kernels::f32_from_bf16(hidden[(size_t) p * FF + k]);
            a4_round(h4.data(), h4r.data(), FF);
            for (int o = 0; o < N; ++o) {
                const float* w = wd.data() + (size_t) o * FF;
                double a = 0;
                for (int k = 0; k < FF; ++k) a += (double) w[k] * h4r[(size_t) k];
                batch_ref[(size_t) p * N + o] = (float) a;
            }
            float* ys = r_same.data() + (size_t) p * N;
            float* yd = r_dbl.data() + (size_t) p * N;
            float* yf = r_f16.data() + (size_t) p * N;
            for (int o = 0; o < N; ++o) {
                const float* w = wd.data() + (size_t) o * FF;
                const float* w16 = wd16.data() + (size_t) o * FF;
                double a = 0, ad = 0, af = 0;
                for (int k = 0; k < FF; ++k) {
                    a += (double) w[k] * hr[(size_t) k];
                    ad += (double) w[k] * hd[(size_t) k];
                    af += (double) w16[k] * h16[(size_t) k];
                }
                ys[o] = (float) a;
                yd[o] = (float) (ad * sd);
                yf[o] = (float) af;
            }
        }
    });
    const Err es = compare(y, r_same, (size_t) rows), ed = compare(y, r_dbl, (size_t) rows),
              ef = compare(y, r_f16, (size_t) rows), fd = compare(r_f16, r_dbl, (size_t) rows);
    double ge2 = 0, gr2 = 0, gworst = 0;
    for (int64_t p = 0; p < rows; ++p) {
        double me = 0, mr = 0;
        for (int c = 0; c < 1280; ++c) {
            const double d = (double) ygu[(size_t) p * 1280 + c] - r_gu[(size_t) p * 1280 + c];
            ge2 += d * d;
            gr2 += (double) r_gu[(size_t) p * 1280 + c] * r_gu[(size_t) p * 1280 + c];
            me = std::max(me, std::fabs(d));
            mr = std::max(mr, (double) std::fabs(r_gu[(size_t) p * 1280 + c]));
        }
        if (mr > 0) gworst = std::max(gworst, me / mr);
    }
    const double grms = gr2 > 0 ? std::sqrt(ge2 / gr2) : 0;
    const Err fe = compare(fy, r_dbl, (size_t) rows), fm = compare(fy, y, (size_t) rows);
    {
        double e2 = 0, r2 = 0, w = 0;
        for (int64_t p = 0; p < rows; ++p) {
            double me = 0, mr = 0;
            for (int c = 0; c < 1280; ++c) {
                const double d = (double) fgu[(size_t) p * 1280 + c] - r_gu[(size_t) p * 1280 + c];
                e2 += d * d; r2 += (double) r_gu[(size_t) p * 1280 + c] * r_gu[(size_t) p * 1280 + c];
                me = std::max(me, std::fabs(d)); mr = std::max(mr, (double) std::fabs(r_gu[(size_t) p * 1280 + c]));
            }
            if (mr > 0) w = std::max(w, me / mr);
        }
        std::printf("  FP4 gate/up vs MMQ-rounding reference: rms %.3e worst row %.3e;  FP4 vs double: rms %.3e worst row %.3e\n",
                    std::sqrt(e2 / r2), w, fe.rms, fe.worst);
    }
    // the FP4 path against the same A4 roundings in double (only fp32 accumulation order and rounding ties differ),
    // and its output for a token must not depend on the token's tile or its neighbours: every expert's rows reversed
    double a2 = 0, b2 = 0;
    for (size_t i = 0; i < (size_t) rows * 1280; ++i) {
        const double d = (double) fgu[i] - r_gu4[i];
        a2 += d * d; b2 += (double) r_gu4[i] * r_gu4[i];
    }
    const double f4gu = b2 > 0 ? std::sqrt(a2 / b2) : 0;
    const Err f4dn = compare(fy, r_dn4, (size_t) rows);
    bool indep = true;
    {
        Layer L2 = L;
        for (int e = 0; e < E; ++e) std::reverse(L2.src.begin() + L.off[(size_t) e], L2.src.begin() + L.off[(size_t) e + 1]);
        Dev src2((size_t) rows * 4);
        ck(cudaMemcpyAsync(src2.p, L2.src.data(), L2.src.size() * 4, cudaMemcpyHostToDevice, s), "src2");
        ck(cudaMemsetAsync(b.dm.p, 0xff, (size_t) rows * N * 4, s), "clr");
        run_fp4(f4, b, L2, x_dev.as<float>(), src2.as<int32_t>(), blob, s);
        ck(cudaStreamSynchronize(s), "sync fp4 reversed");
        const std::vector<float> ry = download(b.dm, (size_t) rows * N);
        for (int e = 0; e < E; ++e)
            for (int i = 0; i < L.cnt[(size_t) e]; ++i)
                indep &= std::memcmp(fy.data() + (size_t) (L.off[(size_t) e] + i) * N,
                                     ry.data() + (size_t) (L.off[(size_t) e] + L.cnt[(size_t) e] - 1 - i) * N, N * 4) == 0;
    }
    std::printf("  FP4 layer output vs double:  rms %.3e worst row %.3e (tol rms 0.2);  vs MMQ output: rms %.3e (tol 0.2)\n",
                fe.rms, fe.worst, fm.rms);
    std::printf("  FP4 gate/up vs A4-rounding reference: rms %.3e (tol 1e-5)\n", f4gu);
    std::printf("  FP4 down vs A4-rounding reference:    rms %.3e worst row %.3e (tol rms 1e-4)\n", f4dn.rms, f4dn.worst);
    std::printf("  FP4 output independent of tile position and neighbours (bitwise): %s\n", indep ? "yes" : "NO");
    std::printf("  FP4 output hashes (FNV-1a): H %016llx, layer %016llx\n", (unsigned long long) fnv(fh),
                (unsigned long long) fnv(fy));
    double h2 = 0, hr2 = 0, hw = 0;
    for (int64_t p = 0; p < rows; ++p) {
        double me = 0, mr = 0;
        for (int k = 0; k < FF; ++k) {
            const double d = (double) hf[(size_t) p * FF + k] - r_h4[(size_t) p * FF + k];
            h2 += d * d; hr2 += (double) r_h4[(size_t) p * FF + k] * r_h4[(size_t) p * FF + k];
            me = std::max(me, std::fabs(d)); mr = std::max(mr, (double) std::fabs(r_h4[(size_t) p * FF + k]));
        }
        if (mr > 0) hw = std::max(hw, me / mr);
    }
    const double hrms = hr2 > 0 ? std::sqrt(h2 / hr2) : 0;
    std::printf("  fused SwiGLU H vs A4-rounding reference: rms %.3e worst row %.3e (tol rms 1e-5)\n", hrms, hw);
    bool zero_ok = true;
    for (int64_t p = 0; p < rows; ++p)
        if (L.src[(size_t) p] == ZERO)
            for (int o = 0; o < N; ++o) zero_ok &= y[(size_t) p * N + o] == 0.0f;
    std::printf("  gate/up vs same-rounding reference: rms %.3e  worst row %.3e   (tol 1e-5, 1e-4)\n", grms, gworst);
    std::printf("  MMQ vs same-rounding reference: rms %.3e  worst row %.3e   (tol 2e-4, 1e-2)\n", es.rms, es.worst);
    std::printf("  MMQ vs double reference:        rms %.3e  worst row %.3e   (tol rms 2.5e-2)\n", ed.rms, ed.worst);
    std::printf("  MMQ vs FP16 fallback:           rms %.3e  worst row %.3e   (tol rms 2e-2)\n", ef.rms, ef.worst);
    std::printf("  FP16 fallback vs double:        rms %.3e  worst row %.3e\n", fd.rms, fd.worst);
    std::printf("  grouped gather == per-expert gather (bitwise): %s; zero token exactly 0: %s\n",
                same_gather ? "yes" : "NO", zero_ok ? "yes" : "NO");
    // W4A16: the same layer with BF16 activations, against double math on the same roundings (x and H to BF16; the
    // weights exact), on the unrounded activations, and split into runs every way (bitwise)
    bool w16_ok = true;
    {
        W16 w(T, rows);
        ck(cudaMemset(b.dm.p, 0xff, (size_t) rows * N * 4), "clr");
        std::vector<float> wh((size_t) rows * FF);
        run_w4a16(w, b, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, (int64_t) 1 << 40, s, &wh);
        ck(cudaStreamSynchronize(s), "sync w4a16");
        const std::vector<float> wy = download(b.dm, (size_t) rows * N);
        std::vector<float> r_y16((size_t) rows * N), r_h16((size_t) rows * FF), r_dn((size_t) rows * N);
        parallel(E, [&](int e) {
            if (L.cnt[(size_t) e] == 0) return;
            const float sg = tails[(size_t) e][0], su = tails[(size_t) e][1], sd = tails[(size_t) e][2];
            std::vector<float> wgu((size_t) 2 * FF * N), wd((size_t) N * FF), x16(N), h16(FF);
            for (int r = 0; r < 2 * FF; ++r) tr->to_float(host[(size_t) e].data() + (size_t) r * GU_ROW, wgu.data() + (size_t) r * N, N);
            for (int r = 0; r < N; ++r) tr->to_float(host[(size_t) e].data() + DOWN_OFF + (size_t) r * D_ROW, wd.data() + (size_t) r * FF, FF);
            for (int32_t p = L.off[(size_t) e]; p < L.off[(size_t) e + 1]; ++p) {
                const float* xt = x.data() + (size_t) L.src[(size_t) p] * N;
                for (int c = 0; c < N; ++c) x16[(size_t) c] = bf16r(xt[c]);
                for (int k = 0; k < FF; ++k) {
                    double g = 0, u = 0;
                    for (int c = 0; c < N; ++c) {
                        g += (double) wgu[(size_t) k * N + c] * x16[(size_t) c];
                        u += (double) wgu[(size_t) (FF + k) * N + c] * x16[(size_t) c];
                    }
                    g *= sg; u *= su;
                    const float hv = (float) (g / (1.0 + std::exp(-g)) * u * sd);
                    r_h16[(size_t) p * FF + k] = hv;
                    h16[(size_t) k] = bf16r(hv);
                }
                for (int o = 0; o < N; ++o) {
                    double a = 0, ad = 0;
                    for (int k = 0; k < FF; ++k) {
                        a += (double) wd[(size_t) o * FF + k] * h16[(size_t) k];
                        ad += (double) wd[(size_t) o * FF + k] * wh[(size_t) p * FF + k];
                    }
                    r_y16[(size_t) p * N + o] = (float) a;
                    r_dn[(size_t) p * N + o] = (float) ad;   // on the device's own H
                }
            }
        });
        double h2 = 0, hr2 = 0;
        for (size_t i = 0; i < (size_t) rows * FF; ++i) {
            const double d = (double) wh[i] - r_h16[i];
            h2 += d * d; hr2 += (double) r_h16[i] * r_h16[i];
        }
        const double w_hrms = hr2 > 0 ? std::sqrt(h2 / hr2) : 0;
        const Err wdn = compare(wy, r_dn, (size_t) rows), wr = compare(wy, r_y16, (size_t) rows),
                  wd = compare(wy, r_dbl, (size_t) rows);
        bool wzero = true;
        for (int64_t p = 0; p < rows; ++p)
            if (L.src[(size_t) p] == ZERO)
                for (int o = 0; o < N; ++o) wzero &= wy[(size_t) p * N + o] == 0.0f;
        bool wsplit = true, wguards = true;
        int64_t maxcnt = 0;
        for (int32_t c : L.cnt) maxcnt = std::max<int64_t>(maxcnt, c);
        for (int64_t cap : {(int64_t) 2 * 64 + 1, (int64_t) 65, maxcnt, (int64_t) 1}) {
            W16 w2(T, std::min<int64_t>(rows, std::max(cap, maxcnt)));
            ck(cudaMemset(w2.h.p, 0xff, w2.h.bytes), "guard");
            ck(cudaMemset(b.dm.p, 0xff, (size_t) rows * N * 4), "clr");
            run_w4a16(w2, b, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, cap, s);
            ck(cudaStreamSynchronize(s), "sync w4a16 split");
            const std::vector<float> y2 = download(b.dm, (size_t) rows * N);
            wsplit &= std::memcmp(y2.data(), wy.data(), wy.size() * 4) == 0;
            wguards &= guard_clear(w2.h.p, fp4::bf16_bytes(w2.cap_rows, FF), w2.h.bytes);
        }
        std::printf("  W4A16 H vs double on BF16 activations: rms %.3e (tol 4e-3: H itself is BF16)\n", w_hrms);
        std::printf("  W4A16 down vs double on its own H:     rms %.3e worst row %.3e (tol rms 1e-5)\n", wdn.rms, wdn.worst);
        std::printf("  W4A16 layer vs double on BF16 roundings: rms %.3e worst row %.3e (tol rms 4e-3)\n", wr.rms, wr.worst);
        std::printf("  W4A16 layer vs double (unrounded):     rms %.3e worst row %.3e (tol rms 1e-2; MMQ %.3e, FP4 %.3e)\n",
                    wd.rms, wd.worst, ed.rms, fe.rms);
        std::printf("  W4A16 split into runs every way == unsplit (bitwise): %s, guards: %s; zero token exactly 0: %s\n",
                    wsplit ? "yes" : "NO", wguards ? "clear" : "WRITTEN", wzero ? "yes" : "NO");
        std::printf("  W4A16 output hash (FNV-1a): layer %016llx\n", (unsigned long long) fnv(wy));
        w16_ok = w_hrms <= 4e-3 && wdn.rms <= 1e-5 && wr.rms <= 4e-3 && wd.rms <= 1e-2 && wsplit && wguards && wzero;
    }
    // the group path, split every way, on this routing and on one with more hot experts
    Layer Lb = route(T, E, rng, 5);
    bool split_ok = split_equivalence("routing A (2 hot experts)", L, x_dev.as<float>(), blob, s);
    split_ok &= split_equivalence("routing B (5 hot experts)", Lb, x_dev.as<float>(), blob, s);
    const bool edge_ok = edge_activations(host, blob, s);
    const Err batch_err = compare(batch_down, batch_ref, (size_t) rows);
    std::printf("  flat batch H vs rounded group: %s, down vs double rms %.3e worst row %.3e, hash %016llx\n",
                hidden_ok ? "bitwise" : "FAIL", batch_err.rms, batch_err.worst, (unsigned long long) fnv(batch_down));
    const bool ok = hidden_ok && batch_err.rms <= 1e-4 &&
                    split_ok && edge_ok && w16_ok && fe.rms <= 0.2 && fm.rms <= 0.2 && grms <= 1e-5 && gworst <= 1e-4 && es.rms <= 2e-4 && es.worst <= 1e-2 && ed.rms <= 2.5e-2 &&
                    ef.rms <= 2e-2 && same_gather && zero_ok &&
                    f4gu <= 1e-5 && f4dn.rms <= 1e-4 && indep && planes_ok && fused_same && hrms <= 1e-5;
    std::printf("parity: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

void bench(int T, cudaStream_t s) {
    constexpr int E = 512;
    std::mt19937 rng(77);
    // random code bytes with sane sub-block scales (timing only): one blob copied to every slot
    std::vector<uint8_t> h(BYTES);
    for (auto& v : h) v = (uint8_t) (rng() & 0x77);
    const float t4[4] = {0.01f, 0.01f, 0.01f, 0.0f};
    std::memcpy(h.data() + TAIL_OFF, t4, 16);
    const size_t stride = (BYTES + 255) / 256 * 256;
    Dev all(stride * E);
    for (int e = 0; e < E; ++e) ck(cudaMemcpy(all.as<uint8_t>() + stride * e, h.data(), BYTES, cudaMemcpyHostToDevice), "blob");
    std::vector<const uint8_t*> blob((size_t) E);
    for (int e = 0; e < E; ++e) blob[(size_t) e] = all.as<uint8_t>() + stride * e;
    std::vector<float> x((size_t) T * N);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : x) v = nd(rng);
    const Layer L = route(T, E, rng, 0);
    const int64_t rows = (int64_t) T * K;
    Dev x_dev(x.size() * 4), src_dev((size_t) rows * 4);
    ck(cudaMemcpy(x_dev.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(src_dev.p, L.src.data(), L.src.size() * 4, cudaMemcpyHostToDevice), "src");
    ck(cudaDeviceSynchronize(), "uploads");
    mmq::Context ctx;
    Bufs b(rows, L.bh.size());
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int w = 0; w < 2; ++w) run_mmq(ctx, b, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, true, s);
    constexpr int R = 10;
    cudaEventRecord(e0, s);
    for (int r = 0; r < R; ++r) run_mmq(ctx, b, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, true, s);
    cudaEventRecord(e1, s);
    ck(cudaEventSynchronize(e1), "bench");
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    const double us = 1e3 * ms / R, flop = 2.0 * (double) rows * (1280.0 * N + (double) N * FF);
    const size_t cmp_rows = 4096;
    std::vector<float> m_gu(cmp_rows * 1280), m_dm(cmp_rows * N);
    ck(cudaMemcpy(m_gu.data(), b.gu.p, m_gu.size() * 4, cudaMemcpyDeviceToHost), "d");
    ck(cudaMemcpy(m_dm.data(), b.dm.p, m_dm.size() * 4, cudaMemcpyDeviceToHost), "d");
    F4 f(rows, L.order.size());
    for (int w = 0; w < 2; ++w) run_fp4(f, b, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, s);
    cudaEventRecord(e0, s);
    for (int r = 0; r < R; ++r) run_fp4(f, b, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, s);
    cudaEventRecord(e1, s);
    ck(cudaEventSynchronize(e1), "bench fp4");
    float ms4 = 0;
    cudaEventElapsedTime(&ms4, e0, e1);
    std::vector<float> f_gu(cmp_rows * 1280), f_dm(cmp_rows * N);
    ck(cudaMemcpy(f_gu.data(), b.gu.p, f_gu.size() * 4, cudaMemcpyDeviceToHost), "d");
    ck(cudaMemcpy(f_dm.data(), b.dm.p, f_dm.size() * 4, cudaMemcpyDeviceToHost), "d");
    auto rel = [](const std::vector<float>& a, const std::vector<float>& r) {
        double e = 0, q = 0;
        for (size_t i = 0; i < a.size(); ++i) { e += (double) (a[i] - r[i]) * (a[i] - r[i]); q += (double) r[i] * r[i]; }
        return std::sqrt(e / q);
    };
    std::printf("bench: FP4 layer %.1f us (x%.2f vs MMQ); rel rms fp4 vs mmq: gate/up %.3e (tail-free), down %.3e\n",
                1e3 * ms4 / R, ms / ms4, rel(f_gu, m_gu), rel(f_dm, m_dm));
    // the production path: token planes, the gate/up product with the SwiGLU in its epilogue, a group per run
    F4Run run(rows);
    auto prod = [&]() { enqueue_fp4_group(f, run, b, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, (int64_t) 1 << 40, s); };
    for (int w = 0; w < 2; ++w) prod();
    cudaEventRecord(e0, s);
    for (int r = 0; r < R; ++r) prod();
    cudaEventRecord(e1, s);
    ck(cudaEventSynchronize(e1), "bench production");
    float msp = 0;
    cudaEventElapsedTime(&msp, e0, e1);
    const double flop4 = 2.0 * (double) rows * (1280.0 * N + (double) N * FF);
    std::printf("bench: FP4 expert path, %d tokens x top %d over %d experts: quantize per row + plain gate/up + SwiGLU "
                "%.1f us (%.1f TFLOP/s), token planes + fused SwiGLU %.1f us (%.1f TFLOP/s), x%.2f\n", T, K, E,
                1e3 * ms4 / R, flop4 / (1e3 * ms4 / R) * 1e-6, 1e3 * msp / R, flop4 / (1e3 * msp / R) * 1e-6, ms4 / msp);
    {
        std::vector<float> p_dm(cmp_rows * N);
        ck(cudaMemcpy(p_dm.data(), b.dm.p, p_dm.size() * 4, cudaMemcpyDeviceToHost), "p_dm");
        Dev a4x_b(fp4::token_bytes(T, N)), gsx_b((size_t) T * 4);
        Dev h_bf((size_t) rows * FF * 2);
        Dev a4h_b(fp4::a4_bytes(rows, FF, E)), gsh_b(fp4::scale_count(rows, E) * 4);
        Dev to_b((size_t) (E + 1) * 4), bo_b((size_t) (E + 1) * 4), dm_b((size_t) rows * N * 4);
        std::vector<int32_t> bounds_all((size_t) (E + 1), 0);
        for (size_t j = 0; j < L.order.size(); ++j) bounds_all[(size_t) L.order[j] + 1] = L.bh[j + 1] - L.bh[j];
        for (int e = 0; e < E; ++e) bounds_all[(size_t) (e + 1)] += bounds_all[(size_t) e];
        Dev bounds_dev((size_t) (E + 1) * 4);
        ck(cudaMemcpy(bounds_dev.p, bounds_all.data(), (size_t) (E + 1) * 4, cudaMemcpyHostToDevice), "bounds");
        auto run_batched = [&]() {
            fp4::quantize_tokens(x_dev.as<float>(), T, N, N, a4x_b.p, gsx_b.as<float>(), s);
            fp4::plan_blocks(bounds_dev.as<int32_t>(), E, to_b.as<int32_t>(), bo_b.as<int32_t>(), s);
            for (int e0 = 0; e0 < E; e0 += fp4::kMaxBatch) {
                const int n = std::min(fp4::kMaxBatch, E - e0);
                fp4::Batch fb;
                fb.n_embd = N; fb.ff = FF;
                fb.n = n;
                for (int i = 0; i < n; ++i) fb.blob[i] = blob[(size_t) (e0 + i)];
                fb.bounds = bounds_dev.as<int32_t>() + e0;
                fb.tile_off = to_b.as<int32_t>() + e0;
                fb.blk_off = bo_b.as<int32_t>() + e0;
                fb.ids = src_dev.as<int32_t>();
                fb.a4x = a4x_b.p; fb.gsx = gsx_b.as<float>();
                fb.tokens = T; fb.total_rows = rows;
                fb.down_off = DOWN_OFF; fb.tail_off = TAIL_OFF;
                fb.h_bf16 = h_bf.as<uint16_t>();
                fb.a4h = a4h_b.p; fb.gsh = gsh_b.as<float>();
                fb.dm = dm_b.as<float>();
                fp4::run_batch(fb, s);
            }
        };
        for (int w = 0; w < 2; ++w) run_batched();
        cudaEventRecord(e0, s);
        for (int r = 0; r < R; ++r) run_batched();
        cudaEventRecord(e1, s);
        ck(cudaEventSynchronize(e1), "bench batch");
        float msb = 0;
        cudaEventElapsedTime(&msb, e0, e1);
        std::vector<float> b_dm(cmp_rows * N);
        ck(cudaMemcpy(b_dm.data(), dm_b.p, b_dm.size() * 4, cudaMemcpyDeviceToHost), "b_dm");
        std::printf("bench: FP4 flat batch (4x128, BF16 H): %.1f us (%.1f TFLOP/s), x%.2f vs group; rel rms vs group %.3e\n",
                    1e3 * msb / R, flop4 / (1e3 * msb / R) * 1e-6, msp / msb, rel(b_dm, p_dm));
    }
    std::printf("bench: NVFP4 MMQ layer, %d tokens x top %d over %d experts (%zu with rows): %.1f us, %.1f TFLOP/s "
                "(gathers + q8_1 + gate/up + SwiGLU + down)\n", T, K, E, L.order.size(), us, flop / us * 1e-6);
    W16 w16(T, rows);
    auto prod16 = [&]() { run_w4a16(w16, b, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, (int64_t) 1 << 40, s); };
    for (int w = 0; w < 2; ++w) prod16();
    cudaEventRecord(e0, s);
    for (int r = 0; r < R; ++r) prod16();
    cudaEventRecord(e1, s);
    ck(cudaEventSynchronize(e1), "bench w4a16");
    float ms16 = 0;
    cudaEventElapsedTime(&ms16, e0, e1);
    std::printf("bench: W4A16 expert path, %d tokens: BF16 rows + gate/up with SwiGLU + down %.1f us (%.1f TFLOP/s); "
                "x%.2f vs MMQ, x%.2f vs the FP4 path\n", T, 1e3 * ms16 / R, flop4 / (1e3 * ms16 / R) * 1e-6,
                us / (1e3 * ms16 / R), msp / ms16);
}

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    bool do_bench = true;
    for (int i = 1; i < argc; ++i) if (std::strcmp(argv[i], "--no-bench") == 0) do_bench = false;
    try {
        if (!mmq::fits(GGML_TYPE_NVFP4, 1280) || !mmq::fits(GGML_TYPE_NVFP4, N)) {
            std::printf("MMQ has no NVFP4 tile on this device\n");
            return 1;
        }
        cudaStream_t s;
        ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
        int rc = parity(s);
        if (do_bench) for (int t : {716, 2048, 16384}) bench(t, s);
        cudaStreamDestroy(s);
        // the GEMM launch's shared-memory opt-in is per device: every other device must run it too
        for (int d = 1; d < ndev && rc == 0; ++d) {
            ck(cudaSetDevice(d), "set device");
            std::printf("device %d\n", d);
            cudaStream_t s2;
            ck(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking), "stream");
            rc = parity(s2);
            cudaStreamDestroy(s2);
        }
        ck(cudaSetDevice(0), "set device");
        return rc;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "prefill_mmq_nvfp4_test: %s\n", ex.what());
        return 1;
    }
}
