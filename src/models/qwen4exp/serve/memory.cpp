// src/models/qwen4exp/serve/memory.cpp - memory operations for the persistent engine.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/core/diag.hpp"
#include "engine.hpp"

#include "basalt/core/host_plan.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/core/loader.hpp"

namespace basalt::models::qwen4exp::serve {

// THE DENSE PROJECTIONS' FP16 COPIES. The prompt path multiplies every native dense projection (GDN, QSA, shared
// expert) in FP16, dequantizing its blocks into the scratch first, for every chunk: at a short chunk that traffic is
// most of the projection's time. When the VRAM left after loading holds the copies with the reserve and 2 GiB
// besides, they are made and the products read them instead (Gemm::native: the same products, so the same bits).
// They are the first thing the elastic KV takes back (kv_fit) and a VRAM give-back drops them first; they come back
// between requests once the room does, with 4 GiB more to spare so the next KV growth does not drop them again at
// once.  --exp f16_elastic=0 keeps the older rule: room for every session's KV at full context besides them.
void Engine::dense_f16_build() {
    if (dense_f16 != nullptr || multi_gpu || !stages.empty() || o.prefill_chunk <= 0 || kv_floor <= 0) return;
    static const char* const kNames[] = {"attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "attn_q.weight",
                                         "attn_k.weight", "attn_v.weight", "attn_output.weight", "ffn_gate_shexp.weight",
                                         "ffn_up_shexp.weight", "ffn_down_shexp.weight"};
    std::vector<const basalt::core::WeightRef*> refs;
    uint64_t total = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const basalt::core::LayerView v(wt, l);
        for (const char* name : kNames) {
            const basalt::core::WeightRef* r = v.get(name);
            if (r == nullptr || r->native_data == nullptr || r->native_type < 0) continue;
            // a form the dequantizer does not take (an NVFP4 pack's dense weights) has its own product, not an FP16 copy
            if (!basalt::kernels::dequant_f16_supported(r->native_type)) continue;
            refs.push_back(r);
            total += ((uint64_t) r->ne0 * (uint64_t) r->ne1 * 2 + 255) / 256 * 256;
        }
    }
    if (refs.empty()) return;
    // the reserve and 2 GiB stay free besides the copies (with --exp f16_elastic=0, every session's KV at full context too)
    static const bool elastic = basalt::core::exp_flag("f16_elastic", 1.0) != 0.0;
    std::vector<basalt::core::SessionState*> sess = {&ss};
    for (size_t b = 0; !bslot_ss.empty() && b < bslot_ss[0].size(); ++b)
        if (bslot_ss[0][b].get() != &ss) sess.push_back(bslot_ss[0][b].get());
    int64_t kv_full = 0;
    for (const basalt::core::SessionState* s : sess) kv_full += (int64_t) basalt::core::session_kv_grow_bytes(*s, s->max_cells);
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const int64_t keep = ((int64_t) o.vram_reserve_mib << 20) + (elastic ? 0 : kv_full) +
                         ((elastic && dense_f16_retry ? 6ll : 2ll) << 30);
    if ((int64_t) free_b - keep < (int64_t) total) {
        if (dense_f16_retry) return;
        basalt::log::info("basalt prefill", "dense projections dequantized per chunk: their FP16 copies (%.2f GiB) do "
                          "not fit (%.2f GiB to keep free beside them, %.2f GiB free)",
                          (double) total / 1073741824.0, (double) keep / 1073741824.0, (double) free_b / 1073741824.0);
        return;
    }
    void* base = nullptr;
    if (cudaMalloc(&base, total) != cudaSuccess) {
        (void) cudaGetLastError();
        if (dense_f16_retry) return;
        basalt::log::info("basalt prefill", "dense projections dequantized per chunk: %.2f GiB for their FP16 copies "
                          "could not be had", (double) total / 1073741824.0);
        return;
    }
    std::vector<std::pair<const void*, const uint16_t*>> copies;
    uint64_t at = 0;
    for (const basalt::core::WeightRef* r : refs) {
        uint16_t* dst = (uint16_t*) ((uint8_t*) base + at);
        basalt::kernels::dequant_f16(r->native_type, r->native_data, 0, r->ne1, r->ne0, dst, nullptr);
        copies.emplace_back(r->native_data, dst);
        at += ((uint64_t) r->ne0 * (uint64_t) r->ne1 * 2 + 255) / 256 * 256;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFree(base);
        basalt::log::warn("basalt prefill", "the dense projections' FP16 copies failed; dequantized per chunk");
        return;
    }
    basalt::prefill::Gemm::set_f16_copies(copies);
    dense_f16 = base;
    dense_f16_bytes = total;
    dense_f16_retry = false;
    basalt::log::info("basalt prefill", "dense projections: %zu FP16 copies in VRAM (%.2f GiB), not dequantized per chunk",
                      copies.size(), (double) total / 1073741824.0);
}

// Between requests, while no slot decodes and no prompt is being read: the copies the elastic KV or a give-back took
// back are made again once the room is there.  (A parked engine takes no request; UNPARK makes them itself.)
void Engine::between_requests() {
    if (dense_f16_retry && !weights_parked && reading_claims.empty()) {
        release_kept_own();   // the FP16 copies come before a held read region
        dense_f16_build();
    }
}

void Engine::dense_f16_drop() {
    if (dense_f16 == nullptr) return;
    basalt::prefill::Gemm::set_f16_copies({});
    (void) cudaDeviceSynchronize();
    cudaFree(dense_f16);
    dense_f16 = nullptr;
    dense_f16_retry = true;
    basalt::log::info("basalt prefill", "dense projections' FP16 copies dropped; dequantized per chunk");
}

// the prompt path's loan with `live` slots: its chunk as large as fits, and the first slot it covers
int32_t Engine::loan_plan(const PfPart& p, int64_t live, int64_t& chunk) {
    auto fits = [&](int64_t c) {
        const int64_t k = part_slots(p, c);
        return k > 0 && k + 128 <= live && !(o.prefill_auto && k * 100 > auto_lend_pct * live);
    };
    // auto: the largest chunk on the start-up's 256-token grid, so a few slots lent away cost a few tokens
    // of chunk, not half of it
    int64_t c = chunk_full;
    if (o.prefill_auto && !fits(c)) {
        c = engine_local::biggest_chunk(chunk_full, fits);
        if (c == 0) c = 256;
    }
    while (c > 256 && !fits(c)) c = std::max<int64_t>(256, c / 2 / 256 * 256);
    chunk = c;
    return (int32_t) std::max<int64_t>(0, live - part_slots(p, c));
}

void Engine::relend() {   // the prompt path's loans: each part's end of the slots left; one chunk for all of them
    bool any = false;
    for (const PfPart& p : pf_parts) any = any || p.first >= 0;
    if (!any) return;
    // each loaned part's largest chunk on its own card and cache; the shared chunk is the least of them
    int64_t shared = INT64_MAX;
    for (const PfPart& p : pf_parts) {
        if (p.first < 0) continue;
        const basalt::core::OnDevice on(p.dev);   // a stage's card (CUDA0: no switch)
        int64_t c = 0;
        loan_plan(p, p.cache->slots(), c);
        shared = std::min<int64_t>(shared, c);
    }
    for (PfPart& p : pf_parts) {
        if (p.first < 0) continue;
        const basalt::core::OnDevice on(p.dev);
        p.first = (int32_t) std::max<int64_t>(0, p.cache->slots() - part_slots(p, shared));
        p.first_now = -1;   // laid out again at the next loan
    }
    o.prefill_chunk = shared;
}

// The resident RAM mode holds only the experts no slot holds, so an expert in a slot about to go has no RAM
// copy: it is copied from its slot into a RAM home first and read from there like the compact copy's.  Refused
// (nothing copied) when the RAM above the floor cannot take them.  `live`: the slots that stay.
bool Engine::home_given_up(int64_t live, std::string& e) {
    if (!src.complement_ready()) return true;
    // the slots the loan will overwrite keep a RAM copy too, so a prompt never costs a file read
    int64_t from = live;
    if (!pf_parts.empty() && pf_parts[0].first >= 0) {
        int64_t c = 0;
        from = std::min<int64_t>(live, loan_plan(pf_parts[0], live, c));
    }
    std::vector<std::pair<int32_t, int32_t>> give;
    std::vector<int32_t> slots;
    for (size_t i = 0; i < host_res.size(); ++i) {
        const int64_t layer = (int64_t) i / g.n_expert, ex = (int64_t) i % g.n_expert;
        if (host_res[i] >= from && !src.has_resident(layer, ex)) {
            give.emplace_back((int32_t) layer, (int32_t) ex);
            slots.push_back(host_res[i]);
        }
    }
    if (give.empty()) return true;
    std::vector<uint8_t*> dst;
    if (!src.homes_take(give, e, dst)) return false;
    for (size_t k = 0; k < give.size(); ++k) {
        const size_t bytes = (size_t) basalt::kernels::cpu::expert_layout().blob_size(give[k].first, give[k].second);
        if (cudaMemcpyAsync(dst[k], xcache.device_slot(slots[k]), bytes, cudaMemcpyDeviceToHost, 0) != cudaSuccess) {
            e = std::string("copying an expert to RAM failed: ") + cudaGetErrorString(cudaGetLastError());
            (void) cudaDeviceSynchronize();   // queued copies stop writing before their regions are freed
            (void) cudaGetLastError();
            src.homes_abort();
            return false;
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("copying the experts to RAM failed: ") + cudaGetErrorString(cudaGetLastError());
        (void) cudaDeviceSynchronize();
        (void) cudaGetLastError();
        src.homes_abort();
        return false;
    }
    src.homes_commit();
    basalt::log::info("basalt serve", "VRAM: %zu experts moved from the cache to RAM (%.0f MiB held)", give.size(),
                 (double) src.homes_bytes() / 1048576.0);
    return true;
}

// `for_sleep` (SLEEP and WAKE): the cache goes to its smallest size and comes back to the same placement, with no
// request between the two, so neither --vram-elastic (any segmented cache does) nor a peer card's tier stands in
// the way
bool Engine::vram_command(const std::string& cmd, std::string& e, bool for_sleep, std::string* reply,
                          const std::function<bool(std::string&)>& before_reclaim) {
    // `VRAM` alone: the reserve the engine started with (--vram-reserve-mib)
    char* end = nullptr;
    const bool bare = cmd.find_first_not_of(' ', 4) == std::string::npos;
    const long long reserve = bare ? (long long) o.vram_reserve_mib : std::strtoll(cmd.c_str() + 4, &end, 10);
    if (!bare && (end == cmd.c_str() + 4 || reserve < 0)) { e = "expected: VRAM [reserve_mib]"; return false; }
    if (reserve < vram_floor_mib() && !for_sleep) {
        e = "VRAM: a reserve below " + std::to_string(vram_floor_mib()) + " MiB is too small for what is allocated "
            "after loading; the smallest safe value is " + std::to_string(vram_floor_mib());
        return false;
    }
    // a layer split: each card's cache and its rows of the residency table are its own, and this command walks CUDA0's
    // cache over the whole table
    if (!stages.empty()) {
        e = for_sleep ? "SLEEP and WAKE: not with a layer split (--gpu-mode split)" : "VRAM: not with a layer split (--gpu-mode split)";
        return false;
    }
    if ((!o.vram_elastic && !for_sleep) || !xcache.segmented()) {
        e = for_sleep ? "SLEEP needs a segmented expert cache (an elastic KV cache or --vram-elastic)"
                      : "VRAM needs an engine started with --vram-elastic (one NVIDIA GPU, --serve)";
        return false;
    }
    if (peer.valid() && !for_sleep) { e = "VRAM: not with a peer card (gpu-mode peer)"; return false; }
    if (!finish_loan_return(true, e) || !vis_loan_return(e)) return false;
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty()) { e = "VRAM: a prompt's loan is still out"; return false; }
    if (!ver.wait_commit(e)) return false;
    apply_pending(true);                     // the adaptive tier's swaps in flight land first
    if (!xq_drain()) { e = "VRAM: an adaptive swap failed"; return false; }
    release_kept_own();   // a held read region is not part of what VRAM keeps free
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("VRAM: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const auto t0 = Clock::now();
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const int64_t want_free = (int64_t) reserve << 20;
    if ((int64_t) free_b < want_free && dense_f16 != nullptr) {   // the copies go before any expert does
        dense_f16_drop();
        basalt::core::gpu_mem_info(&free_b, &total_b);
    }
    const int64_t mapped = xcache.mapped_bytes();
    const int64_t before = xcache.slots();
    // Release homes of victim-quota-reserved experts (and occupants of reserved slots): they must stay
    // unbacked across SLEEP/WAKE and reclaim cycles, or the reserve silently converts to backed experts.
    auto release_quota_homes = [&]() {
        if (!src.complement_ready()) return;
        const int64_t quota_hi = src.quota_floor_slots();
        if (quota_hi <= 0) return;
        for (size_t j = 0; j < host_res.size(); ++j) {
            const int64_t layer = (int64_t) j / g.n_expert, ex = (int64_t) j % g.n_expert;
            if (src.quota_reserved(layer, ex) || (host_res[j] >= 0 && host_res[j] < quota_hi))
                src.home_release(layer, ex);
        }
        for (const auto& [i, slot] : vram_evicted)
            if (slot < quota_hi)
                src.home_release((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);
    };
    // what stays at least: the prompt path's smallest loan (256 tokens) and the 128 slots it must leave
    const int64_t floor_slots = std::min<int64_t>(xcache.full_slots(),
        128 + (pf_parts.empty() || pf_parts[0].first < 0 ? 0 : part_slots(pf_parts[0], 256)));
    std::string note;
    if ((int64_t) free_b < want_free) {
        const int64_t floor_b = xcache.bytes_of(floor_slots) + (int64_t) basalt::core::ExpertCache::kReadPast;
        int64_t keep = mapped - (want_free - (int64_t) free_b);
        if (keep < floor_b) {
            keep = floor_b;
            note = " (the cache keeps its smallest size: the prompt path's buffers)";
        }
        if (!home_given_up(xcache.slots_after_shrink(keep), e)) { e = "VRAM: " + e + " (nothing changed)"; return false; }
        // the homes are committed by now: whatever the shrink left or took is followed from the cache itself
        const bool shrunk = xcache.shrink(keep, e);
        const int64_t live = xcache.slots();
        for (size_t i = 0; i < host_res.size(); ++i)
            if (host_res[i] >= live) {
                vram_evicted.emplace_back((int32_t) i, host_res[i]);
                host_res[i] = basalt::core::kNotResident;
            }
        res_upload();
        if (!shrunk) { release_quota_homes(); return false; }
    } else if (mapped < xcache.full_mapped_bytes() || !vram_evicted.empty()) {
        std::string gerr;
        if (!xcache.grow(mapped + ((int64_t) free_b - want_free), gerr)) note = " (" + gerr + ")";
        const int64_t live = xcache.slots();
        const auto& lay = basalt::kernels::cpu::expert_layout();
        const uint64_t* soff = xcache.slot_offsets();
        auto fits_slot = [&](int32_t sl, int64_t l, int64_t ex) {
            if (soff == nullptr) return true;
            const uint64_t end = sl + 1 < xcache.full_slots() ? soff[sl + 1] : (uint64_t) xcache.full_bytes();
            return lay.blob_size(l, ex) <= end - soff[sl];
        };
        std::string ferr;
        std::vector<std::pair<int32_t, int32_t>> keep_out;
        struct Fill { int32_t slot; const uint8_t* b; int64_t bytes; int64_t pick; };
        std::vector<Fill> fills;
        std::vector<char> filled(host_res.size(), 0);   // picks queued below; host_res updates land after the sync
        for (const auto& [i, slot] : vram_evicted) {
            if (slot >= live) { keep_out.emplace_back(i, slot); continue; }
            const int64_t layer = i / g.n_expert;
            int64_t pick = (host_res[(size_t) i] < 0 && !filled[(size_t) i] &&
                            fits_slot(slot, layer, i % g.n_expert)) ? i : -1;
            // Below the victim quota's floor, only the slot's own expert may refill it: a backed
            // substitute would spend the reserve the quota exists to keep.
            if (pick < 0 && slot < src.quota_floor_slots()) { keep_out.emplace_back(i, slot); continue; }
            if (pick < 0) {   // back already (the adaptive tier): the layer's most-routed miss that fits the slot
                float best = -1.0f;
                for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                    const size_t j = (size_t) (layer * g.n_expert + ex);
                    if (host_res[j] >= 0 || filled[j] || (src.complement_ready() && !src.has_resident(layer, ex)) ||
                        !fits_slot(slot, layer, ex)) continue;
                    const float u = drive.d.usage.empty() ? 0.0f : drive.d.usage[j];
                    if (u > best) { best = u; pick = (int64_t) j; }
                }
            }
            if (pick < 0) continue;
            const uint8_t* b = srcp->blob(layer, pick % g.n_expert);
            if (b == nullptr) {
                e = "VRAM: refilling the cache failed: an expert has no RAM copy";
                release_quota_homes();
                return false;
            }
            fills.push_back({slot, b, (int64_t) lay.blob_size(layer, pick % g.n_expert), pick});
            filled[(size_t) pick] = 1;
        }
        // Without a RAM complement, faulting in thousands of individual blobs on wake serializes the disk reads.
        // Reuse the startup loader's parallel reads, and publish the slots only once the whole pass succeeds.
        if (!fills.empty() && o.resident_cpu_experts && srcp == &src && !src.complement_ready()) {
            std::vector<std::pair<int32_t, int32_t>> pairs;
            std::vector<int32_t> slots;
            for (const Fill& f : fills) {
                pairs.emplace_back((int32_t) (f.pick / g.n_expert), (int32_t) (f.pick % g.n_expert));
                slots.push_back(f.slot);
            }
            basalt::core::LoadPlan reads;
            basalt::core::Loader loader;
            if (!basalt::core::plan_cache_slots(reads, src, xcache, 0, pairs.data(), slots.data(),
                                                (int64_t) pairs.size(), ferr) || !loader.run(reads, ferr)) {
                e = "VRAM: refilling the cache failed: " + ferr;
                return false;
            }
        } else {
            // after a SLEEP the RAM copy is registered again in address order (WAKE): the copies follow it
            const bool repinning = src.complement_unpinned();
            if (repinning)
                std::sort(fills.begin(), fills.end(),
                          [](const Fill& x, const Fill& y) { return std::less<const uint8_t*>()(x.b, y.b); });
            for (const Fill& f : fills) {
                if (repinning && !src.repin_wait(f.b, (uint64_t) f.bytes)) {
                    e = "VRAM: the RAM copy could not be registered again";
                    release_quota_homes();
                    return false;
                }
                if (!xcache.fill_slot_queued(f.slot, f.b, ferr, f.bytes)) {
                    e = "VRAM: refilling the cache failed: " + ferr;
                    release_quota_homes();
                    return false;
                }
            }
            if (!xcache.sync_queued(ferr)) { e = "VRAM: " + ferr; release_quota_homes(); return false; }
        }
        for (const Fill& f : fills) {
            host_res[(size_t) f.pick] = f.slot;
            xcache.restore(f.pick / g.n_expert, f.pick % g.n_expert, f.slot);   // the shrink retired the cache's entry
        }
        vram_evicted.swap(keep_out);
        res_upload();
        relend();
        // the slots hold the experts again: every expert in a slot below the loan has its RAM home freed (the
        // copy is the slots' now: those given up, those the loan range kept, and those the adaptive tier moved
        // back).  The loan's own slots keep theirs: a prompt overwrites them and reads those experts from RAM.
        // Quota-reserved experts (and occupants of reserved slots) release theirs here too: regrow must not
        // restore them backed, or the victim reserve is lost.
        if (src.complement_ready()) {
            // Peer wake copies may still refer to these RAM homes. Wait before moving or freeing them.
            if (before_reclaim && !before_reclaim(e)) return false;
            const int64_t loan_from = pf_parts.empty() || pf_parts[0].first < 0 ? INT64_MAX : pf_parts[0].first;
            const int64_t quota_hi = src.quota_floor_slots();
            size_t released = 0;
            for (size_t j = 0; j < host_res.size(); ++j) {
                const int64_t layer = (int64_t) j / g.n_expert, ex = (int64_t) j % g.n_expert;
                if (src.quota_reserved(layer, ex) ||
                        (host_res[j] >= 0 && (host_res[j] < loan_from || host_res[j] < quota_hi))) {
                    if (src.home_release(layer, ex)) ++released;
                }
            }
            // Deferred (not refilled) experts whose slot is in the reserve range lose their homes too:
            // KV regrow would otherwise restore them backed and spend the reserve.
            for (const auto& [i, slot] : vram_evicted)
                if (slot < quota_hi)
                    src.home_release((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);
            const uint64_t freed = src.homes_reclaim() + src.homes_compact();
            basalt::log::info("basalt serve", "VRAM: %zu RAM homes released, %.0f MiB freed, %.0f MiB kept for the "
                              "prompt loan (slots from %lld)", released, (double) freed / 1048576.0,
                              (double) src.homes_bytes() / 1048576.0,
                              (long long) std::min<int64_t>(loan_from, xcache.slots()));
        }
    }
    release_quota_homes();
    relend();
    basalt::core::gpu_mem_info(&free_b, &total_b);
    // a SLEEP asks for all the cache can give: the reserve it passes for that is no figure to print
    const std::string asked = for_sleep && !bare ? std::string("VRAM given back for the sleep")
                                                 : "VRAM " + std::to_string(reserve) + " MiB kept free";
    basalt::log::info("basalt serve", "%s: the expert cache %lld -> %lld of %lld slots "
                         "(%.2f of %.2f GiB), %lld MiB free now, prompt chunk %lld, in %.0f ms%s",
                 asked.c_str(), (long long) before, (long long) xcache.slots(), (long long) xcache.full_slots(),
                 (double) xcache.mapped_bytes() / 1073741824.0, (double) xcache.full_bytes() / 1073741824.0,
                 (long long) (free_b >> 20), (long long) o.prefill_chunk,
                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), note.c_str());
    char line[400];
    std::snprintf(line, sizeof line, "VRAM reserve_mib=%lld expert_slots=%lld expert_slots_full=%lld "
                  "expert_cache_mib=%lld expert_cache_full_mib=%lld vram_free_mib=%lld prompt_chunk=%lld "
                  "ram_homes_mib=%lld\n", reserve, (long long) gpu_slots(), (long long) xcache.full_slots(),
                  (long long) (xcache.mapped_bytes() >> 20), (long long) (xcache.full_bytes() >> 20),
                  (long long) (free_b >> 20), (long long) o.prefill_chunk, (long long) (src.homes_bytes() >> 20));
    if (reply != nullptr) *reply = line;
    else std::fputs(line, stdout);
    return true;
}

int Engine::init_memory() {
    // the load's own buffers and the RAM held for buffers nothing made are gone: RAM still free keeps the next-hottest
    // experts the copy left out
    if (const uint64_t held = basalt::core::host_plan_release(); held > 0)
        basalt::log::info("basalt serve", "RAM: %.2f GiB held for host buffers not made, given back",
                          (double) held / 1073741824.0);
    if (g.dense()) return 0;   // no experts: no RAM copy to top up, no tiers to report
    if (srcp == &src && src.complement_ready() && o.resident_budget == 0) {
        int64_t n_top = 0;
        const uint64_t add = src.top_up(stages.empty() ? profile : profile_all, [&](int32_t l, int32_t e) {
            return host_res[(size_t) l * g.n_expert + (size_t) e] >= 0 || (peer.valid() && peer.has(l, e));
        }, o.resident_pin, n_top);
        if (add > 0) {
            basalt::platform::watch_resident_ram(true, src.resident_bytes() + add);
            basalt::log::info("basalt generate", "RAM top-up: +%.2f GiB, %lld experts (total %.2f GiB)",
                         (double) add / 1073741824.0, (long long) n_top,
                         (double) (src.resident_bytes() + add) / 1073741824.0);
        }
    }
    report_expert_tiers();
    // a VRAM shrink's RAM homes stop 256 MiB above the reserve
    src.set_homes_reserve(256ull << 20);
    if (const uint64_t avail = basalt::platform::available_memory(); avail > 0)
        basalt::log::info("basalt serve", "RAM %.2f GiB free", (double) avail / 1073741824.0);
    return 0;
}

}  // namespace basalt::models::qwen4exp::serve
