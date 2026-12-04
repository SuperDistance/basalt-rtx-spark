// src/models/qwen4exp/serve/prompt_read.cpp - request prompt_read operations.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_request.hpp"
#include "../../../program/serve/prompt_window.hpp"

#include <cstdlib>

namespace basalt::models::qwen4exp::serve {

namespace {
// Beside a prompt read the windows leave the GPU to the read for this many times their own length between them.
constexpr double kBesideIdle = 2.0;
// A window beside the read that takes longer than this has waited for the read's kernels: deep in a long prompt each
// prompt kernel's blocks run long, and a window's kernels get the SMs only as those blocks end. From then on the read
// parks at its next layer and the window runs with the GPU to itself (the same kernels on independent state, so the
// output is unchanged), for up to kGatedShareMs of windows per park.
constexpr double kGateAfterMs = 500.0;
constexpr double kGatedShareMs = 150.0;
// Neither side waits for the other without a bound: a read that has not parked this long after the windows asked is
// left reading (the window then runs beside it), and a parked read goes on when the windows keep the GPU this long.
// Three misses in one read end the parking for it.
constexpr double kParkAskMaxMs = 3000.0;
constexpr double kParkHoldMaxMs = 2000.0;
// BASALT_BESIDE_GATE_MS overrides kGateAfterMs: 0 parks the read for every window, a negative value never does
double gate_after_ms() {
    static const double ms = [] {
        const char* e = std::getenv("BASALT_BESIDE_GATE_MS");
        return e != nullptr && *e != '\0' ? std::atof(e) : kGateAfterMs;
    }();
    return ms;
}
}  // namespace

bool QfnRequest::read_part(int64_t a0, int64_t b0, std::string& e) {
    // (a layer split reads its stages as a pipeline over one run's chunks, and always exclusively: a read beside
    // decoding slots evicts experts at every boundary, so on a split a read owns the cards and the windows wait)
    // lend() decides whether the part is read beside the decoding slots; one it does not share the card with reads
    // alone, with the CPU pool free
    if (runtime_.o.batch <= 0 || !runtime_.stages.empty() || !beside_) {
        // no window runs meanwhile, so the CPU pool is free: it takes its share of the streamed experts
        const bool lend_pool = runtime_.o.batch > 0 && !runtime_.multi_gpu && !runtime_.o.no_pool;
        if (lend_pool) { runtime_.sp.set_cpu_pool(&runtime_.pool); runtime_.sp.set_cpu_share(runtime_.o.prefill_cpu_share); }
        const bool ok = runtime_.sp.run(ids.data() + a0, b0 - a0, a0, e);
        if (lend_pool) runtime_.sp.set_cpu_pool(nullptr);
        return ok;
    }
    if (runtime_.batch_on() && runtime_.stages.empty()) {
        // the whole range is read on a side thread, in the prompt path's own chunks, while this thread keeps
        // running the slots' windows; the work that touches the draft layer or the output runs here, between
        // two windows, when the prompt path asks for it
        if (!runtime_.xq_drain()) { e = "an adaptive refill failed"; return false; }
        runtime_.apply_pending(true);
        struct Mail {
            std::mutex mu;
            std::condition_variable cv;
            std::function<void()> job;
            bool job_done = false, fin = false;
            bool gate_parked = false;       // the read waits at a layer boundary, its stream drained
        } mail;
        std::atomic<bool> gate_want{false};   // the windows want the GPU to themselves at the read's next layer
        std::atomic<uint64_t> gate_ask{0};    // which ask that is (a read that waited out an ask skips the rest of it)
        std::atomic<int> gate_stage{0};       // where the read is: 0 reading, 1 draining its stream, 2 parked
        int64_t gate_lapsed = 0;              // parks the windows held past kParkHoldMaxMs (read side, under mail.mu)
        cudaEvent_t gate_ev = nullptr;
        (void) cudaEventCreateWithFlags(&gate_ev, cudaEventDisableTiming);
        std::atomic<bool> abort_read{false};
        bool ok = false;
        std::string terr;
        int yield_req = -1;                 // a BYIELD <slot> not acted on yet
        int64_t yield_q = -1;               // the chunk boundary the read stopped at, to give way
        int yield_slot = -1;
        auto orig_chunk = runtime_.sp.on_chunk;
        auto orig_stop = runtime_.sp.should_stop;
        runtime_.sp.on_chunk = [&](const float* R_rows, int64_t T, int64_t p0, std::string& ce) -> bool {
            bool r = false;
            std::unique_lock<std::mutex> lk(mail.mu);
            mail.job = [&] {
                r = orig_chunk ? orig_chunk(R_rows, T, p0, ce) : true;
                if (!r || yield_req < 0) return;
                // a shorter request waits: the read stops after this chunk (the draft layer has it) when the
                // slot can take what was read, or goes on
                const int ys = yield_req;
                yield_req = -1;
                if (can_yield(p0 + T, b0, ys, true)) {
                    yield_q = p0 + T;
                    yield_slot = ys;
                    abort_read.store(true);
                } else {
                    basalt::log::info("basalt batch", "BYIELD %d not taken at %lld of %lld", ys,
                                 (long long) (p0 + T), (long long) n);
                }
            };
            mail.job_done = false;
            mail.cv.wait(lk, [&] { return mail.job_done; });
            return r;
        };
        runtime_.sp.should_stop = [&] { return abort_read.load() || (orig_stop && orig_stop()); };
        runtime_.sp.layer_gate = [&, skip_ask = (uint64_t) 0](void* stream) mutable {
            if (!gate_want.load(std::memory_order_acquire)) return;
            const uint64_t ask = gate_ask.load(std::memory_order_acquire);
            if (ask == skip_ask) return;
            // the read's queued kernels end first (polled: an ask the windows give up on lets the read go on)
            gate_stage.store(1, std::memory_order_release);
            bool drained = gate_ev == nullptr || cudaEventRecord(gate_ev, (cudaStream_t) stream) != cudaSuccess;
            if (drained) (void) cudaStreamSynchronize((cudaStream_t) stream);
            while (!drained) {
                if (cudaEventQuery(gate_ev) != cudaErrorNotReady) { drained = true; break; }
                if (!gate_want.load(std::memory_order_acquire)) break;
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
            std::unique_lock<std::mutex> lk(mail.mu);
            if (!drained || !gate_want.load(std::memory_order_acquire)) { gate_stage.store(0); return; }
            mail.gate_parked = true;
            gate_stage.store(2, std::memory_order_release);
            mail.cv.notify_all();
            if (!mail.cv.wait_for(lk, std::chrono::microseconds((int64_t) (kParkHoldMaxMs * 1000.0)),
                                  [&] { return !gate_want.load(std::memory_order_acquire); })) {
                ++gate_lapsed;
                skip_ask = ask;
            }
            mail.gate_parked = false;
            gate_stage.store(0, std::memory_order_release);
        };
        auto release_gate = [&] {
            {
                std::lock_guard<std::mutex> lk(mail.mu);
                gate_want.store(false, std::memory_order_release);
            }
            mail.cv.notify_all();
        };
        runtime_.ov_active = true;
        std::thread th([&] {
            const basalt::core::OnDevice on(0);
            ok = runtime_.sp.run(ids.data() + a0, b0 - a0, a0, terr);
            if (ok && runtime_.ov_post) {   // (the lent slots' experts back beside the windows)
                ok = runtime_.ov_post();
                if (!ok) terr = "returning the lent slots their experts failed" + runtime_.ckpt_why;
            }
            std::lock_guard<std::mutex> lk(mail.mu);
            mail.fin = true;
            mail.cv.notify_all();
        });
        bool fatal = false;
        bool gated = false;                  // windows wait for the read to park (see kGateAfterMs)
        bool gate_pass = false;              // the read did not park in time: this window runs beside it
        int64_t gate_misses = 0;
        int64_t ov_jobs = 0, ov_wins = 0, gated_wins = 0, gates = 0;
        double gate_wait_ms = 0, gate_wait_max = 0;
        Clock::time_point next_win = Clock::now();   // the next window: after kBesideIdle of the last one's length
        double ov_job_ms = 0, ov_job_max = 0, ov_win_ms = 0, ov_win_max = 0;
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lk(mail.mu);
                if (mail.job && !mail.job_done) job = mail.job;
                else if (mail.fin) break;
            }
            if (job) {
                const auto tj = Clock::now();
                job();
                const double jm = std::chrono::duration<double, std::milli>(Clock::now() - tj).count();
                ++ov_jobs; ov_job_ms += jm; ov_job_max = std::max(ov_job_max, jm);
                std::lock_guard<std::mutex> lk(mail.mu);
                mail.job = nullptr;
                mail.job_done = true;
                mail.cv.notify_all();
                continue;
            }
            {   // a BSTOP that came meanwhile ends its slot at its next window; a BYIELD is for this read
                std::lock_guard<std::mutex> lk(runtime_.in_mu);
                for (auto it = runtime_.in_lines.begin(); it != runtime_.in_lines.end();) {
                    if (it->rfind("BSTOP ", 0) == 0) {
                        const int b = std::atoi(it->c_str() + 6);
                        if (b >= 0 && b < (int) runtime_.bs.size()) runtime_.bs[(size_t) b].stop = true;
                        it = runtime_.in_lines.erase(it);
                    } else if (it->rfind("BYIELD ", 0) == 0) {
                        yield_req = std::atoi(it->c_str() + 7);
                        it = runtime_.in_lines.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            if (!fatal && runtime_.batch_on() && Clock::now() < next_win) {   // the read has the GPU meanwhile
                std::unique_lock<std::mutex> lk(mail.mu);
                mail.cv.wait_until(lk, next_win, [&] { return mail.fin || (mail.job && !mail.job_done); });
            } else if (!fatal && runtime_.batch_on() && gated && !gate_pass) {
                // ask the read to park at its next layer; a chunk job or the read's end comes first if it is sooner
                const auto tg = Clock::now();
                gate_ask.fetch_add(1, std::memory_order_acq_rel);
                gate_want.store(true, std::memory_order_release);
                bool parked = false, answered = false;
                {
                    std::unique_lock<std::mutex> lk(mail.mu);
                    answered = mail.cv.wait_for(lk, std::chrono::microseconds((int64_t) (kParkAskMaxMs * 1000.0)), [&] {
                        return mail.gate_parked || mail.fin || (mail.job && !mail.job_done);
                    });
                    parked = mail.gate_parked;
                }
                if (!parked) {   // a chunk job first (then ask again), the read's end, or a read that did not park
                    const int st = gate_stage.load(std::memory_order_acquire);
                    release_gate();
                    if (!answered) {
                        gate_pass = true;
                        ++gate_misses;
                        basalt::log::warn("basalt batch", "the prompt read did not park within %.0f ms (it was %s): "
                                          "the window runs beside it%s", kParkAskMaxMs,
                                          st == 1 ? "draining its stream" : st == 2 ? "parking" : "inside a layer",
                                          gate_misses >= 3 ? ", and the read no longer parks" : "");
                        if (gate_misses >= 3) gated = false;
                    }
                    continue;
                }
                const double gw = std::chrono::duration<double, std::milli>(Clock::now() - tg).count();
                ++gates; gate_wait_ms += gw; gate_wait_max = std::max(gate_wait_max, gw);
                const auto tw = Clock::now();
                double solo = 0;
                do {
                    const auto t1 = Clock::now();
                    if (!runtime_.next_batch_window()) { fatal = true; abort_read.store(true); break; }
                    const double wm = std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
                    ++ov_wins; ++gated_wins; ov_win_ms += wm; ov_win_max = std::max(ov_win_max, wm);
                    solo = std::chrono::duration<double, std::milli>(Clock::now() - tw).count();
                } while (runtime_.batch_on() && solo < kGatedShareMs);
                release_gate();
                next_win = Clock::now() + std::chrono::microseconds((int64_t) (solo * 1000.0 * kBesideIdle));
            } else if (!fatal && runtime_.batch_on()) {
                gate_pass = false;
                const auto tw = Clock::now();
                if (!runtime_.next_batch_window()) { fatal = true; abort_read.store(true); }
                const double wm = std::chrono::duration<double, std::milli>(Clock::now() - tw).count();
                ++ov_wins; ov_win_ms += wm; ov_win_max = std::max(ov_win_max, wm);
                if (gate_after_ms() >= 0 && wm > gate_after_ms() && !gated && gate_misses < 3) {
                    gated = true;
                    basalt::log::info("basalt batch", "a window beside the prompt read took %.0f ms: the read now parks at "
                                         "a layer boundary for the slots' windows", wm);
                }
                // (gated: the next window asks for the GPU right away; the read keeps it until its next layer)
                next_win = Clock::now() + std::chrono::microseconds((int64_t) (gated ? 0 : wm * 1000.0 * kBesideIdle));
            } else {
                std::unique_lock<std::mutex> lk(mail.mu);
                mail.cv.wait_for(lk, std::chrono::milliseconds(2), [&] { return mail.fin || (mail.job && !mail.job_done); });
            }
        }
        release_gate();                      // (a fatal window or a stopped slot leaves no read waiting)
        th.join();
        runtime_.ov_active = false;
        runtime_.sp.layer_gate = nullptr;
        if (gate_ev != nullptr) (void) cudaEventDestroy(gate_ev);
        if (gates > 0 || gate_misses > 0)
            basalt::log::info("basalt batch", "the read parked %lld times for %lld windows, %.0f ms avg (%.0f ms max) "
                                 "from asking to parked; %lld asks not met in %.0f ms, %lld parks held past %.0f ms",
                         (long long) gates, (long long) gated_wins, gates ? gate_wait_ms / (double) gates : 0.0,
                         gate_wait_max, (long long) gate_misses, kParkAskMaxMs, (long long) gate_lapsed,
                         kParkHoldMaxMs);
        basalt::log::info("basalt batch", "overlapped prompt read: %lld windows (%.1f ms avg, %.0f ms max) beside "
                             "%lld chunk jobs run between windows (%.1f ms avg, %.0f ms max)",
                     (long long) ov_wins, ov_wins ? ov_win_ms / (double) ov_wins : 0.0, ov_win_max,
                     (long long) ov_jobs, ov_jobs ? ov_job_ms / (double) ov_jobs : 0.0, ov_job_max);
        runtime_.sp.on_chunk = std::move(orig_chunk);
        runtime_.sp.should_stop = std::move(orig_stop);
        if (yield_q >= 0 && !fatal) {   // the read stopped at a chunk boundary to give way (BYIELD)
            std::string ye;
            const auto ty = Clock::now();
            if (yield_q >= 2) {   // a run that ends early leaves the token window of the PLE hash where it began
                runtime_.rsp->ple_prev[0] = (int32_t) ids[(size_t) yield_q - 2];
                runtime_.rsp->ple_prev[1] = (int32_t) ids[(size_t) yield_q - 1];
            }
            // the park backs the slot's cells out of free VRAM, so the read's own buffers go back first: the side
            // thread has been joined above, and `free_own` leaves the chunk alone (taken here all the same)
            const int64_t park_chunk = runtime_.sp.chunk();
            for (PfPart& p : runtime_.pf_parts) free_own(p);
            if (!park_read(yield_q, yield_slot, ye, park_chunk)) {
                e = "BYIELD: parking the prompt read failed: " + ye;
                return false;
            }
            basalt::log::info("basalt batch", "the prompt read gives way at %lld of %lld tokens; slot %d "
                                 "holds it (copied in %.1f ms)", (long long) yield_q, (long long) n, yield_slot,
                         std::chrono::duration<double, std::milli>(Clock::now() - ty).count());
            e = "yield";
            return false;
        }
        if (fatal) { batch_fatal = true; e = "a batch window failed"; return false; }
        if (!ok) e = terr;
        return ok;
    }
    const int64_t C = std::max<int64_t>(runtime_.sp.chunk(), 1);
    // while slots are decoding the prompt goes in chunks of a fixed small size, so a long prompt holds the
    // slots' windows back for one short chunk at a time
    constexpr int64_t live_chunk = 1024;
    for (int64_t q = a0; q < b0;) {
        const int64_t r = std::min(b0, q + (runtime_.batch_on() ? std::min(C, live_chunk) : C));
        const auto tq = Clock::now();
        // each chunk runs as a prefill of its own here, so the next chunk's n-gram rows would wait for it: once
        // this chunk has its rows, the rows that follow it are read into the row cache beside it
        runtime_.sp.set_ple_warm(ids.data(), q, r, n - 1);
        if (!runtime_.sp.run(ids.data() + q, r - q, q, e)) return false;
        q = r;
        if (q >= b0) continue;
        int ys = -1;
        {   // a BSTOP that came meanwhile ends its slot at its next window; a BYIELD is for this read
            std::lock_guard<std::mutex> lk(runtime_.in_mu);
            for (auto it = runtime_.in_lines.begin(); it != runtime_.in_lines.end();) {
                if (it->rfind("BSTOP ", 0) == 0) {
                    const int b = std::atoi(it->c_str() + 6);
                    if (b >= 0 && b < (int) runtime_.bs.size()) runtime_.bs[(size_t) b].stop = true;
                    it = runtime_.in_lines.erase(it);
                } else if (it->rfind("BYIELD ", 0) == 0) {
                    ys = std::atoi(it->c_str() + 7);
                    it = runtime_.in_lines.erase(it);
                } else {
                    ++it;
                }
            }
        }
        if (ys >= 0) {
            std::string ye;
            const auto ty = Clock::now();
            if (can_yield(q, b0, ys) && park_read(q, ys, ye)) {
                basalt::log::info("basalt batch", "the prompt read gives way at %lld of %lld tokens; slot %d "
                                     "holds it (copied in %.1f ms)", (long long) q, (long long) n, ys,
                             std::chrono::duration<double, std::milli>(Clock::now() - ty).count());
                e = "yield";
                return false;
            }
            basalt::log::info("basalt batch", "BYIELD %d not taken at %lld of %lld%s%s", ys, (long long) q,
                         (long long) n, ye.empty() ? "" : ": ", ye.c_str());
        }
        if (!runtime_.batch_on()) continue;
        const auto td = Clock::now();
        if (!prompt_decode_windows(tq, [&] { return runtime_.batch_on(); }, [&] { return runtime_.next_batch_window(); })) {
            batch_fatal = true; e = "a batch window failed"; return false;
        }
        ++il_parts;
        il_ms += std::chrono::duration<double, std::milli>(Clock::now() - td).count();
    }
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
