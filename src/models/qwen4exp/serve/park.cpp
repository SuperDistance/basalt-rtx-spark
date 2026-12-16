// src/models/qwen4exp/serve/park.cpp - PARK and UNPARK: the expert cache's VRAM handed back to the machine, its experts
// read again from the model file.
//
// Upstream's sleep keeps the GPU state in host memory (a driver checkpoint, or a RAM snapshot of the weights).  On a
// unified-memory laptop such as the RTX Spark N1X the RAM Windows sees is smaller than the expert cache, and every
// expert the cache holds is in the model file anyway, so PARK copies nothing: it unmaps the cache's segments (their
// address range stays reserved, so the captured graphs and the residency table's slot numbers stay valid) and drops the
// prompt path's FP16 copies.  UNPARK maps the same range again and reads each slot's expert back from the file in the
// start's pass, then checks one slot against its source.  The placement is the one the engine parked with, so the
// tokens are the same as before the park.
//
// The shared server sends PARK and UNPARK only while no slot decodes, and refuses every other command in between
// (program/serve/commands.cpp); it reaches the engine through the loaded model (ServedModel in serve.cpp).
#include "basalt/core/device_memory.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "engine.hpp"

namespace basalt::models::qwen4exp::serve {

namespace {
double since_ms(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
}  // namespace

uint64_t Engine::parkable_weight_bytes() const {
    // one card, a segmented cache (the elastic KV makes one), no peer tier or layer split: what PARK hands back
    if (weights_parked) return parked_bytes;
    if (!xcache.segmented() || multi_gpu || !stages.empty() || peer.valid() || !xpeers.empty() || srcp == nullptr)
        return 0;
    return (uint64_t) xcache.mapped_bytes() + (dense_f16 != nullptr ? dense_f16_bytes : 0);
}

basalt::model::Result Engine::park_weights(bool down) {
    using basalt::model::Status;
    std::string e;
    const auto t0 = Clock::now();
    if (down) {
        if (weights_parked) return {};
        // the background loan return and the adaptive tier's copies land first: both write cache slots
        if (!finish_loan_return(true, e)) return {Status::Error, "PARK: " + e};
        ba_join();
        for (const PfPart& p : pf_parts)
            if (!p.lent.empty()) return {Status::Error, "PARK: a prompt's loan is still out"};
        if (!ver.wait_commit(e)) return {Status::Error, "PARK: " + e};
        apply_pending(true);   // the adaptive tier's swaps in flight land first
        if (!xq_drain()) return {Status::Error, "PARK: an adaptive swap failed"};
        if (cudaDeviceSynchronize() != cudaSuccess)
            return {Status::Error, std::string("PARK: ") + cudaGetErrorString(cudaGetLastError())};
        const uint64_t bytes = parkable_weight_bytes();
        if (bytes == 0) return {Status::NotImplemented, "PARK: this engine's expert cache cannot be released"};
        size_t free0 = 0, total = 0;
        basalt::core::device_mem_info(&free0, &total);
        const int64_t mapped = xcache.mapped_bytes();
        const int64_t slots = xcache.slots();
        // the residency the engine parks with: every slot's expert, read back from the file at UNPARK
        parked_res.clear();
        for (size_t i = 0; i < host_res.size(); ++i)
            if (host_res[i] >= 0) parked_res.emplace_back((int32_t) i, host_res[i]);
        // a read's own buffers kept for an admission that would have followed go back too: none follows now
        keep_own_ = false;
        release_kept_own();
        parked_f16 = dense_f16 != nullptr;
        dense_f16_drop();
        if (!xcache.shrink(0, e)) return {Status::Error, "PARK: " + e};   // (the caller ends the engine on an error)
        for (const auto& [i, slot] : parked_res) host_res[(size_t) i] = basalt::core::kNotResident;
        res_upload();   // nothing runs while parked; a stray read would find misses, not unmapped memory
        // the RAM copy of the other experts goes back to Windows too (host VMM keeps its addresses for the UNPARK)
        const uint64_t ram = src.parkable_ram_bytes();
        std::string rerr;
        if (ram > 0 && !src.park_ram(rerr))
            basalt::log::warn("basalt serve", "PARK: the RAM copy of the experts stays (%s)", rerr.c_str());
        parked_ram = src.ram_parked() ? ram : 0;
        parked_mapped = mapped;
        parked_bytes = bytes;
        weights_parked = true;
        size_t free1 = 0;
        basalt::core::device_mem_info(&free1, &total);
        basalt::log::info("basalt serve", "PARK: %lld expert-cache slots (%.2f GiB) and the FP16 copies released in "
                          "%.0f ms, %.2f GiB of VRAM and %.2f GiB of RAM handed back; the experts stay in the model file",
                          (long long) slots, (double) mapped / 1073741824.0, since_ms(t0),
                          (double) ((int64_t) free1 - (int64_t) free0) / 1073741824.0, (double) parked_ram / 1073741824.0);
        return {};
    }
    if (!weights_parked) return {};
    // UNPARK: the same range mapped again, as far as the driver has VRAM for it
    if (!xcache.grow(parked_mapped, e))
        basalt::log::warn("basalt serve", "UNPARK: %.2f of %.2f GiB of the expert cache mapped again (%s); the rest "
                          "of its experts are read from RAM or the file until VRAM frees up",
                          (double) xcache.mapped_bytes() / 1073741824.0, (double) parked_mapped / 1073741824.0, e.c_str());
    e.clear();
    const int64_t live = xcache.slots();
    std::vector<std::pair<int32_t, int32_t>> pairs;
    std::vector<int32_t> slots;
    pairs.reserve(parked_res.size());
    slots.reserve(parked_res.size());
    for (const auto& [i, slot] : parked_res) {
        if (slot >= live) {   // its slot did not come back: a miss, like a slot an elastic KV took
            vram_evicted.emplace_back(i, slot);
            continue;
        }
        pairs.emplace_back((int32_t) (i / g.n_expert), (int32_t) (i % g.n_expert));
        slots.push_back(slot);
    }
    const auto& lay = basalt::kernels::cpu::expert_layout();
    uint64_t bytes = 0, ram_bytes = 0;
    for (const auto& pr : pairs) bytes += lay.blob_size(pr.first, pr.second);
    basalt::core::LoadPlan plan;
    // the RAM copy first: a cache slot whose expert has a RAM copy is copied from it after the file reads land
    if (!src.plan_unpark_ram(plan, ram_bytes, e)) return {Status::Error, "UNPARK: " + e};
    if (!pairs.empty() &&
        !basalt::core::plan_cache_slots(plan, *srcp, xcache, 0, pairs.data(), slots.data(), (int64_t) pairs.size(), e))
        return {Status::Error, "UNPARK: " + e};
    if (!plan.empty()) {
        basalt::core::Loader loader(8);
        if (!loader.prepare({0}, e) || !loader.run(plan, e)) return {Status::Error, "UNPARK: reading the experts failed: " + e};
        loader.release_staging();
    }
    if (!pairs.empty()) {
        // the check the start makes: one slot read back and compared with its source
        if (!xcache.verify_slot(slots[0], srcp->blob(pairs[0].first, pairs[0].second), e,
                                (int64_t) lay.blob_size(pairs[0].first, pairs[0].second)))
            return {Status::Error, "UNPARK: " + e};
    }
    for (size_t k = 0; k < pairs.size(); ++k)
        host_res[(size_t) pairs[k].first * (size_t) g.n_expert + (size_t) pairs[k].second] = slots[k];
    res_upload();
    relend();
    weights_parked = false;
    const double read_ms = since_ms(t0);
    // the VRAM is as it was at the PARK: copies that were there then come back by the start's rule (the reserve and
    // 2 GiB), not by the 6 GiB a drop for the KV waits for
    if (parked_f16) dense_f16_retry = false;
    parked_f16 = false;
    dense_f16_build();
    basalt::log::info("basalt serve", "UNPARK: %zu experts (%.2f GiB) read back into the cache and %.2f GiB into the RAM "
                      "copy in %.0f ms (%.0f MB/s), %zu left out, ready in %.0f ms",
                      pairs.size(), (double) bytes / 1073741824.0, (double) ram_bytes / 1073741824.0, read_ms,
                      read_ms > 0 ? (double) (bytes + ram_bytes) / 1e3 / read_ms : 0.0, parked_res.size() - pairs.size(),
                      since_ms(t0));
    parked_ram = 0;
    parked_res.clear();
    parked_res.shrink_to_fit();
    parked_mapped = 0;
    parked_bytes = 0;
    return {};
}

}  // namespace basalt::models::qwen4exp::serve
