// src/models/qwen4exp/kernels/ple_dev.cu - see include/basalt/models/qwen4exp/kernels/ple_dev.hpp.
#include "basalt/models/qwen4exp/kernels/ple_dev.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/throw.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <memory>
#include <mutex>
#include <utility>
#include <stdexcept>
#include <vector>
#include <string>

namespace basalt::kernels {
namespace {

__constant__ int8_t kIq4NlDev[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ int exl3_bytesum_dev(uint32_t state) {
    const uint32_t x = state * 0x83DCD12Du;
    return (int) ((x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + (x >> 24));
}

// row `row` of the table into o[0, hd): the block's threads, one per value (read_row: an out-of-range row reads as
// zeros).  `row` is the same for every thread of the block, so the barriers below are reached by all of them.
__device__ __forceinline__ void ple_dev_decode(const PleDev& d, uint32_t row, float* __restrict__ o, uint16_t* s_w) {
    const int hd = d.hd;
    if (row >= d.n_rows) {
        if ((int) threadIdx.x < hd) o[threadIdx.x] = 0.0f;
        return;
    }
    const uint16_t* src = (const uint16_t*) (d.rows + (size_t) row * d.row_bytes);
    for (int i = threadIdx.x; i < (int) d.row_bytes / 2; i += blockDim.x) s_w[i] = src[i];
    __syncthreads();
    const int i = threadIdx.x;
    if (i >= hd) return;
    if (d.fmt == 0) {   // IQ4_NL: 18-byte blocks, an f16 scale then split halves
        const uint8_t* blk = (const uint8_t*) s_w + (size_t) (i / 32) * 18;
        const int j = i % 32;
        const float sc = f32_from_f16((uint16_t) (blk[0] | (blk[1] << 8)));
        const uint8_t q = blk[2 + (j & 15)];
        o[i] = __fmul_rn(sc, (float) kIq4NlDev[j < 16 ? (q & 15) : (q >> 4)]);
        return;
    }
    if (d.fmt == 2) {   // Q8_0: 34-byte blocks, an f16 scale then 32 int8
        const uint8_t* blk = (const uint8_t*) s_w + (size_t) (i / 32) * 34;
        const float sc = f32_from_f16((uint16_t) (blk[0] | (blk[1] << 8)));
        o[i] = __fmul_rn((float) (int8_t) blk[2 + i % 32], sc);
        return;
    }
    // EXL3 tail-biting ring: step i's 16-bit state is its own K bits lowest, the earlier steps' above
    const int k = d.exl3_k, words = hd * k / 16;
    const uint32_t mask = (1u << k) - 1;
    const uint16_t* st = s_w + 1;
    auto symbol = [&](int s) {
        const int bit = s * k, lo = bit >> 4, hi = lo + 1 == words ? 0 : lo + 1;
        return ((((uint32_t) st[hi] << 16) | st[lo]) >> (bit & 15)) & mask;
    };
    const int back = (15 + k) / k;
    uint32_t state = 0;
    for (int s = i - back; s <= i; ++s) state = (state << k) | symbol(s < 0 ? s + hd : s);
    state &= 0xffffu;
    const float scale = f32_from_f16(s_w[0]);
    float v = __fmul_rn(d.mul1[exl3_bytesum_dev(state)], scale);
    int hb = PLE_N_HEADS - 1;
    while (hb > 0 && row < d.consts.offset[hb]) --hb;
    v = __fadd_rn(v, d.bias[(size_t) hb * hd + i]);
    o[i] = v;
}

// one block per (head, token), one thread per value
__global__ void __launch_bounds__(PLE_HEAD_DIM) ple_dev_gather_kernel(PleDev d, const int32_t* __restrict__ tokens,
                                                                      const int32_t* __restrict__ prev2,
                                                                      float* __restrict__ out) {
    const int h = blockIdx.x, t = blockIdx.y;
    __shared__ uint32_t s_row;
    __shared__ uint16_t s_w[(PLE_ROW_BYTES_MAX + 1) / 2];
    if (threadIdx.x == 0) {
        // the token's predecessors, oldest first: prev2, then the window's earlier tokens
        int32_t p[2];
        for (int s = 0; s < 2; ++s) {
            const int j = t - 2 + s;   // index into the window; negative reads prev2
            p[s] = j >= 0 ? tokens[j] : *(const volatile int32_t*) (prev2 + 2 + j);
        }
        int64_t ctx[NGRAM_SIZE];
        ctx[0] = tokens[t];
        bool cut = false;
        for (int s = 1; s < NGRAM_SIZE; ++s) {
            const int32_t v = cut ? TOKEN_NULL : p[(NGRAM_SIZE - 1) - s];
            cut = cut || v < 0 || v == d.consts.eos;
            ctx[s] = cut ? d.consts.eos : v;
        }
        const int n = h / HEADS_PER_NGRAM + 2;
        uint64_t mixed = (uint64_t) ctx[0] * d.consts.mult[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * d.consts.mult[j];
        s_row = (uint32_t) (mixed % d.consts.vocab[h] + d.consts.offset[h]);
    }
    __syncthreads();
    ple_dev_decode(d, s_row, out + ((size_t) t * PLE_N_HEADS + h) * d.hd, s_w);
}

// rows whose indices the host has hashed already (PleTable::gather_rows): one block per row, row i into out + i hd
__global__ void __launch_bounds__(PLE_HEAD_DIM) ple_dev_rows_kernel(PleDev d, const uint32_t* __restrict__ rows,
                                                                    float* __restrict__ out) {
    __shared__ uint16_t s_w[(PLE_ROW_BYTES_MAX + 1) / 2];
    const size_t i = blockIdx.x;
    ple_dev_decode(d, rows[i], out + i * d.hd, s_w);
}

std::mutex g_mu;
PleDev g_dev;
const uint8_t* g_base = nullptr;
bool g_failed = false;
// the view's rows fit the device decode
bool view_fits(const PleHostView& v, std::string& why) {
    if (v.hd > PLE_HEAD_DIM || v.row_bytes > (uint32_t) PLE_ROW_BYTES_MAX || (v.row_bytes & 1) != 0 ||
        ((uintptr_t) v.data & 1) != 0) {
        why = "the table's rows do not fit the device decode";
        return false;
    }
    return true;
}

// A device view from the view and the device's copy (or view) of the rows: an EXL3 table's codebook and biases go to the device
cudaError_t set_dev(PleDev& d, const PleHostView& v, const PleConsts& consts, const uint8_t* rows) {
    float *bias = nullptr, *mul1 = nullptr;
    cudaError_t e = cudaSuccess;
    if (v.fmt == 1) {
        e = cudaMalloc((void**) &bias, sizeof(float) * PLE_N_HEADS * v.hd);
        if (e == cudaSuccess) e = cudaMalloc((void**) &mul1, sizeof(float) * 1021);
        if (e == cudaSuccess) e = cudaMemcpy(bias, v.head_bias, sizeof(float) * PLE_N_HEADS * v.hd, cudaMemcpyHostToDevice);
        if (e == cudaSuccess) e = cudaMemcpy(mul1, v.mul1_by_sum, sizeof(float) * 1021, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            if (bias != nullptr) cudaFree(bias);
            if (mul1 != nullptr) cudaFree(mul1);
            return e;
        }
    }
    d.rows = rows;
    d.n_rows = v.n_rows;
    d.row_bytes = v.row_bytes;
    d.hd = v.hd;
    d.fmt = v.fmt;
    d.exl3_k = v.exl3_k;
    d.bias = bias;
    d.mul1 = mul1;
    d.consts = consts;
    return cudaSuccess;
}

// --ple-io vram's host gathers: a few streams with device buffers, made with the copy so that a gather never allocates
// once the expert cache has taken the card's free memory.  A prompt read gathers on up to 8 threads at once; a caller
// past the slots waits for one.  Each slot takes kSlotTokens tokens a pass.
constexpr size_t kSlotTokens = 1024;
constexpr int kSlots = 10;
struct VramSlot {
    cudaStream_t stream = nullptr;
    uint32_t* ids = nullptr;   // kSlotTokens x 16
    float* out = nullptr;      // kSlotTokens x 16 x hd
};
struct VramTable final : PleTable::DeviceGather {
    int card = -1;
    PleDev d;
    uint8_t* storage = nullptr;
    VramSlot slots[kSlots];
    std::mutex mu;
    std::condition_variable cv;
    std::vector<VramSlot*> available;

    ~VramTable() override {
        const basalt::core::OnDevice cur(card);
        for (auto& s : slots) {
            if (s.stream != nullptr) cudaStreamDestroy(s.stream);
            if (s.ids != nullptr) cudaFree(s.ids);
            if (s.out != nullptr) cudaFree(s.out);
        }
        if (storage != nullptr) cudaFree(storage);
        if (d.bias != nullptr) cudaFree(const_cast<float*>(d.bias));
        if (d.mul1 != nullptr) cudaFree(const_cast<float*>(d.mul1));
    }
    const PleDev& view() const override { return d; }
    bool gather(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) override;
};

bool VramTable::gather(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) {
    if (n_tokens == 0) return true;
    const basalt::core::OnDevice cur(card);
    if (!cur.ok()) { err = "the n-gram table's GPU could not be selected"; return false; }
    VramSlot* s = nullptr;
    {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [this] { return !available.empty(); });
        s = available.back();
        available.pop_back();
    }
    cudaError_t e = cudaSuccess;
    for (size_t t0 = 0; e == cudaSuccess && t0 < n_tokens; t0 += kSlotTokens) {
        const size_t n = std::min(kSlotTokens, n_tokens - t0) * PLE_N_HEADS;
        e = cudaMemcpyAsync(s->ids, rows + t0 * PLE_N_HEADS, n * sizeof(uint32_t), cudaMemcpyHostToDevice, s->stream);
        if (e != cudaSuccess) break;
        ple_dev_rows_kernel<<<(unsigned) n, PLE_HEAD_DIM, 0, s->stream>>>(d, s->ids, s->out);
        e = cudaGetLastError();
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(out + t0 * PLE_N_HEADS * (size_t) d.hd, s->out, n * (size_t) d.hd * sizeof(float),
                                cudaMemcpyDeviceToHost, s->stream);
        if (e == cudaSuccess) e = cudaStreamSynchronize(s->stream);
    }
    if (e != cudaSuccess) (void) cudaStreamSynchronize(s->stream);
    {
        std::lock_guard<std::mutex> lk(mu);
        available.push_back(s);
    }
    cv.notify_one();
    if (e != cudaSuccess) {
        err = std::string("the n-gram rows' gather on the GPU failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace

const PleDev* ple_dev_get(const PleTable& table, const PleConsts& consts, std::string& why) {
    if (const auto* copy = table.device_copy()) return copy;
    std::lock_guard<std::mutex> lk(g_mu);
    PleHostView v;
    if (!table.host_view(v)) {
        why = std::string("the table (") + table.format() + (table.mode() == PleIo::Mmap ? ", in memory" : ", read from the SSD") +
              ") has no device decode";
        return nullptr;
    }
    if (!view_fits(v, why)) return nullptr;
    if (g_base == v.data && g_dev.rows != nullptr) return &g_dev;
    if (g_failed) { why = "the table's registration failed earlier"; return nullptr; }
    const auto t0 = std::chrono::steady_clock::now();
    const size_t page = 4096;
    // a table held in RAM by its registration with the driver is read through that one; any other is registered here
    const bool held = v.device != nullptr;
    const uintptr_t b0 = held ? (uintptr_t) v.data : (uintptr_t) v.data & ~(uintptr_t) (page - 1);
    const uintptr_t b1 = ((uintptr_t) v.data + (size_t) v.n_rows * v.row_bytes + page - 1) & ~(uintptr_t) (page - 1);
    void* dp = (void*) v.device;
    cudaError_t e = held ? cudaSuccess : cudaHostRegister((void*) b0, b1 - b0, cudaHostRegisterMapped | cudaHostRegisterPortable);
    if (e == cudaSuccess && !held) e = cudaHostGetDevicePointer(&dp, (void*) b0, 0);
    if (e == cudaSuccess) e = set_dev(g_dev, v, consts, (const uint8_t*) dp + ((uintptr_t) v.data - b0));
    if (e == cudaSuccess) g_base = v.data;
    if (e != cudaSuccess) {
        cudaGetLastError();
        g_failed = true;
        why = std::string("the table's registration failed: ") + cudaGetErrorString(e);
        return nullptr;
    }
    if (held)
        basalt::log::info("basalt ple", "device gather: reads the %.1f GiB table through the registration that holds it in RAM",
                          (double) (b1 - b0) / (1u << 30));
    else
        basalt::log::info("basalt ple", "device gather: %.1f GiB table registered in %.2f s",
                          (double) (b1 - b0) / (1u << 30),
                          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return &g_dev;
}

bool ple_dev_hold_in_vram(PleTable& table, const PleConsts& consts, uint64_t keep_free, std::string& why) {
    if (table.device_copy()) return true;
    PleHostView v;
    if (!table.host_view(v)) {
        why = std::string("the table (") + table.format() + ") has no GPU decode";
        return false;
    }
    if (!view_fits(v, why)) return false;
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t bytes = v.n_rows * (uint64_t) v.row_bytes;
    const uint64_t slot_bytes = (uint64_t) kSlots * kSlotTokens * PLE_N_HEADS * (sizeof(uint32_t) + (uint64_t) v.hd * sizeof(float));
    size_t free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        why = "the card's free memory could not be read";
        return false;
    }
    if (free_b < keep_free || free_b - keep_free < bytes || free_b - keep_free - bytes < slot_bytes) {
        char buf[256];
        std::snprintf(buf, sizeof buf, "the card has %.1f GiB free; the %.1f GiB table needs %.1f GiB beside it for the "
                      "experts, the KV and the reserve", (double) free_b / (1ull << 30), (double) bytes / (1ull << 30),
                      (double) keep_free / (1ull << 30));
        why = buf;
        return false;
    }
    auto hold = std::make_unique<VramTable>();
    auto fail = [&](cudaError_t e, const char* what) {
        cudaGetLastError();
        why = std::string(what) + ": " + cudaGetErrorString(e);
        return false;
    };
    cudaError_t e = cudaGetDevice(&hold->card);
    if (e != cudaSuccess) return fail(e, "the table's device");
    e = cudaMalloc((void**) &hold->storage, bytes);
    if (e != cudaSuccess) return fail(e, "the table's device memory");
    // the copy reads the mapped file once, in pieces; each piece's pages then leave this process's working set, so
    // they are file cache the system can take back rather than RAM the table holds
    constexpr uint64_t kPiece = 256ull << 20;
    for (uint64_t at = 0; at < bytes && e == cudaSuccess; at += kPiece) {
        const uint64_t n = std::min(kPiece, bytes - at);
        e = cudaMemcpy(hold->storage + at, v.data + at, (size_t) n, cudaMemcpyHostToDevice);
        if (e == cudaSuccess) (void) basalt::platform::drop_mapped_view(v.data, bytes, at, n);
    }
    if (e != cudaSuccess) return fail(e, "the table's copy to the card");
    for (auto& s : hold->slots) {
        e = cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking);
        if (e == cudaSuccess) e = cudaMalloc((void**) &s.ids, kSlotTokens * PLE_N_HEADS * sizeof(uint32_t));
        if (e == cudaSuccess) e = cudaMalloc((void**) &s.out, kSlotTokens * PLE_N_HEADS * (size_t) v.hd * sizeof(float));
        if (e != cudaSuccess) return fail(e, "the gather's buffers");
        hold->available.push_back(&s);
    }
    e = set_dev(hold->d, v, consts, hold->storage);
    if (e != cudaSuccess) return fail(e, "the table's decode constants");
    table.set_device_gather(std::move(hold));
    basalt::log::info("basalt ple", "the %.1f GiB n-gram table is held in VRAM (copied in %.1f s): its rows are decoded on "
                      "the GPU and it takes no RAM", (double) bytes / (1ull << 30),
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

void ple_dev_gather(const PleDev& d, const int32_t* tokens, const int32_t* prev2, int T, float* out, void* stream) {
    if (T < 1 || d.rows == nullptr) basalt::throw_invalid("ple_dev_gather: no table or no tokens");
    ple_dev_gather_kernel<<<dim3(PLE_N_HEADS, (unsigned) T), PLE_HEAD_DIM, 0, (cudaStream_t) stream>>>(d, tokens, prev2, out);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::throw_runtime("ple_dev_gather: %s", cudaGetErrorString(e));
}

}  // namespace basalt::kernels
