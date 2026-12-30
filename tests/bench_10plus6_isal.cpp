// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Additive 10+6 (K=10, R=6, N=16) Storage Stripe Shootout vs Full 512-Bit Intel ISA-L:
//   - Sizes: S in {32 KiB, 64 KiB, 256 KiB, 1 MiB} (configurable via --sizes)
//   - Regimes: warm (L2/L3-resident) & cold (512 MiB default rotating DRAM ring; 32 MiB under --smoke), 1T & MT
//   - ISAs: Cheetah (AVX512_GFNI, AVX512, AVX2_GFNI, AVX2) vs
//           Intel ISA-L v2.31+ (AVX512_GFNI, AVX512, AVX2_GFNI, AVX2) in BOTH:
//             (a) default unchunked ec_encode_data*(S, 10, 6, ...)
//             (b) manually L1/L2 strip-chunked (sweeping {4K, 8K, 16K, 32K}, reporting best)
//   - Operations: encode, repair_1loss, decode_6loss, decode_random,
//                 update_parity (old,new -> 6 parities), update_parity_delta (delta -> 6 parities)
//   - Programmatically audits Intel ISA-L's runtime multibinary jump slot on startup to prove
//     real 512-bit AVX-512+GFNI assembly (ec_encode_data_avx512_gfni -> gf_6vect_dot_prod_avx512_gfni)
//     is active, and verifies bit-exact output (memcmp == 0) on every operation before timing.

#include "cheetah.h"

#include <cstdio>
#include <cstdlib>
// --- Zero-allocation CHEETAH_2.0 10+6 helpers (fixed local arrays, zero heap traffic) ---
namespace cheetah_test_v2 {
inline size_t require_scratch_bytes(const CheetahPlan* p, size_t s, uint32_t op_mask, uint32_t max_u) noexcept {
    size_t out = 0u;
    const CheetahResult rc = cheetah_plan_scratch_bytes(p, s, op_mask, max_u, &out);
    if (rc != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "FATAL: cheetah_plan_scratch_bytes(s=%zu, mask=0x%x, u=%u) failed: %s\n",
                     s, op_mask, max_u, cheetah_result_string(rc));
        std::abort();
    }
    return out;
}
inline size_t plan_ws_bytes(const CheetahPlan* p, size_t s) noexcept {
    return require_scratch_bytes(p, s, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER, 0u);
}
inline size_t plan_upd_ws_bytes(const CheetahPlan* p, size_t s, uint32_t u) noexcept {
    return require_scratch_bytes(p, s, CHEETAH_OP_UPDATE, u);
}
inline CheetahResult plan_create_s(uint32_t k, uint32_t r, size_t s,
                                   const CheetahOptions* opts, CheetahPlan** out) noexcept {
    CheetahOptions o = opts ? *opts : cheetah_options_default();
    o.hint_shard_bytes = (s <= 0xFFFFFFFFu) ? static_cast<uint32_t>(s) : 0u;
    return cheetah_plan_create(k, r, &o, out);
}
inline CheetahResult plan_decode_10plus6(const CheetahPlan* p, size_t s,
                                         const void* const* orig_in, const void* const* rec_in,
                                         void* const* out_orig, void* const* out_rec,
                                         uint32_t rflags, void* ws, size_t ws_bytes) noexcept {
    void* shards[16];
    uint8_t erased[16];
    for (uint32_t i = 0u; i < 10u; ++i) {
        if (orig_in[i] != nullptr) {
            shards[i] = const_cast<void*>(orig_in[i]);
            erased[i] = 0u;
        } else {
            shards[i] = out_orig ? out_orig[i] : nullptr;
            erased[i] = 1u;
        }
    }
    for (uint32_t r = 0u; r < 6u; ++r) {
        if (rec_in && rec_in[r] != nullptr) {
            shards[10u + r] = const_cast<void*>(rec_in[r]);
            erased[10u + r] = 0u;
        } else {
            shards[10u + r] = ((rflags & CHEETAH_RECOVER_ALL) != 0u && out_rec) ? out_rec[r] : nullptr;
            erased[10u + r] = 1u;
        }
    }
    return cheetah_plan_recover(p, s, shards, erased, rflags, ws, ws_bytes);
}
inline CheetahResult plan_decode_data(const CheetahPlan* p, size_t s,
                                      const void* const* orig_in, const void* const* rec_in,
                                      void* const* out_orig, void* ws, size_t ws_bytes) noexcept {
    return plan_decode_10plus6(p, s, orig_in, rec_in, out_orig, nullptr, CHEETAH_RECOVER_DATA_ONLY, ws, ws_bytes);
}
}  // namespace cheetah_test_v2


#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

#ifndef CHEETAH_BENCH_HAS_ISAL
#define CHEETAH_BENCH_HAS_ISAL 0
#endif

#if CHEETAH_BENCH_HAS_ISAL
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

#if defined(CHEETAH_ISAL_HEADER_SUBDIR) && CHEETAH_ISAL_HEADER_SUBDIR
#include <isa-l/erasure_code.h>
#include <isa-l/raid.h>
#else
#include <erasure_code.h>
#include <raid.h>
#endif

extern "C" {
void ec_init_tables_gfni(int k, int rows, unsigned char* a, unsigned char* gftbls);
void ec_encode_data_avx512_gfni(int len, int k, int rows, unsigned char* gftbls,
                                unsigned char** data, unsigned char** coding);
void ec_encode_data_avx2_gfni(int len, int k, int rows, unsigned char* gftbls,
                              unsigned char** data, unsigned char** coding);
void ec_encode_data_avx512(int len, int k, int rows, unsigned char* gftbls,
                           unsigned char** data, unsigned char** coding);
void ec_encode_data_update_avx512_gfni(int len, int k, int rows, int vec_i, unsigned char* gftbls,
                                       unsigned char* data, unsigned char** coding);
void ec_encode_data_update_avx2_gfni(int len, int k, int rows, int vec_i, unsigned char* gftbls,
                                     unsigned char* data, unsigned char** coding);
void ec_encode_data_update_avx512(int len, int k, int rows, int vec_i, unsigned char* gftbls,
                                  unsigned char* data, unsigned char** coding);
int xor_gen_avx512(int vects, int len, void** array);
}
#endif

namespace cheetah_internal {
bool isa_is_available(CheetahCpuIsa isa) noexcept;
}  // namespace cheetah_internal

namespace {

using Clock = std::chrono::steady_clock;

constexpr uint32_t kK = 10u;
constexpr uint32_t kR = 6u;
constexpr uint32_t kN = kK + kR;  // 16

struct CliConfig {
    bool smoke = false;
    uint32_t mt_threads = 8u;
    uint32_t reps = 21u;
    uint32_t warmup = 4u;
    uint64_t cold_ring_bytes = 512ULL * 1024ULL * 1024ULL;  // 512 MiB (> 16x per-CCD 32 MiB L3)
    std::string cache_filter = "both";                      // both | warm | cold
    std::string thread_filter = "both";                     // both | 1t | mt
    std::string csv_path;
    std::vector<size_t> sizes = {32768u, 65536u, 262144u, 1048576u};
};

bool parse_u32(const char* s, uint32_t& out) noexcept {
    if (!s || s[0] < '0' || s[0] > '9') return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long v = std::strtoul(s, &end, 10);
    if (errno == ERANGE || !end || *end != '\0' || v > 0xFFFFFFFFUL) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_sizes_csv(const char* s, std::vector<size_t>& out) {
    out.clear();
    if (!s || !*s) return false;
    const char* p = s;
    while (*p) {
        errno = 0;
        char* end = nullptr;
        const unsigned long long v = std::strtoull(p, &end, 10);
        if (errno == ERANGE || end == p || v < 64ULL || (v % 64ULL) != 0ULL) return false;
        out.push_back(static_cast<size_t>(v));
        if (*end == ',') {
            p = end + 1;
        } else if (*end == '\0') {
            break;
        } else {
            return false;
        }
    }
    return !out.empty();
}

[[nodiscard]] bool get_initial_allowed_cpus(std::vector<int>& cpus) {
    cpus.clear();
#if defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) {
        std::fprintf(stderr, "ERROR: sched_getaffinity failed (errno=%d)\n", errno);
        return false;
    }
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &mask)) cpus.push_back(c);
    }
    if (cpus.empty()) {
        std::fprintf(stderr, "ERROR: sched_getaffinity returned empty CPU set\n");
        return false;
    }
    return true;
#else
    std::fprintf(stderr, "ERROR: Pinned benchmark requires Linux sched_getaffinity/sched_setaffinity\n");
    return false;
#endif
}

[[nodiscard]] bool set_thread_cpus(const std::vector<int>& cpus) noexcept {
#if defined(__linux__)
    if (cpus.empty()) return false;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    bool any = false;
    for (int c : cpus) {
        if (c >= 0 && c < CPU_SETSIZE) {
            CPU_SET(c, &mask);
            any = true;
        }
    }
    if (!any) return false;
    if (sched_setaffinity(0, sizeof(mask), &mask) != 0) {
        std::fprintf(stderr, "ERROR: sched_setaffinity failed (errno=%d)\n", errno);
        return false;
    }
    return true;
#else
    (void)cpus;
    std::fprintf(stderr, "ERROR: set_thread_cpus is unsupported on non-Linux hosts\n");
    return false;
#endif
}

void fill_prng(uint8_t* dst, size_t len, uint64_t seed) noexcept {
    uint64_t st = seed ^ 0x9E3779B97F4A7C15ULL;
    size_t off = 0u;
    while (off + 8u <= len) {
        st ^= st >> 12u;
        st ^= st << 25u;
        st ^= st >> 27u;
        const uint64_t w = st * 2685821657736338717ULL;
        std::memcpy(dst + off, &w, 8u);
        off += 8u;
    }
    if (off < len) {
        st ^= st >> 12u;
        st ^= st << 25u;
        st ^= st >> 27u;
        const uint64_t w = st * 2685821657736338717ULL;
        std::memcpy(dst + off, &w, len - off);
    }
}

double median_of(std::vector<double>& v) noexcept {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if ((n & 1u) != 0u) return v[n / 2u];
    return 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

// Deterministic mixed 6-of-16 erasure pattern table (every pattern has 1..6 erased data shards).
struct RandomPattern16 {
    uint8_t erased[kN];
    uint32_t erased_data_idx[kR];
    uint32_t erased_data_cnt;
    uint32_t surv_idx[kK];
};

void build_random_patterns(RandomPattern16 pats[16]) noexcept {
    uint64_t st = 0x26011006CAFEBABEULL;
    auto next_u64 = [&]() noexcept -> uint64_t {
        st ^= st >> 12u;
        st ^= st << 25u;
        st ^= st >> 27u;
        return st * 2685821657736338717ULL;
    };
    for (uint32_t p = 0u; p < 16u; ++p) {
        for (;;) {
            uint32_t perm[kN];
            for (uint32_t i = 0u; i < kN; ++i) perm[i] = i;
            for (uint32_t i = 0u; i < kR; ++i) {
                const uint32_t j = i + static_cast<uint32_t>(next_u64() % (kN - i));
                const uint32_t tmp = perm[i];
                perm[i] = perm[j];
                perm[j] = tmp;
            }
            std::memset(pats[p].erased, 0, sizeof(pats[p].erased));
            for (uint32_t i = 0u; i < kR; ++i) pats[p].erased[perm[i]] = 1u;
            uint32_t dc = 0u;
            for (uint32_t d = 0u; d < kK; ++d) {
                if (pats[p].erased[d] != 0u) pats[p].erased_data_idx[dc++] = d;
            }
            if (dc >= 1u) {
                pats[p].erased_data_cnt = dc;
                uint32_t sc = 0u;
                for (uint32_t s = 0u; s < kN && sc < kK; ++s) {
                    if (pats[p].erased[s] == 0u) pats[p].surv_idx[sc++] = s;
                }
                break;
            }
        }
    }
}

#if CHEETAH_BENCH_HAS_ISAL
struct MbinTarget {
    void* target;
    uint32_t hops;
};

// Follow up to 4 RIP-relative indirect jump hops ([endbr64] [bnd/ds] jmpq *disp32(%rip))
// so runtime multibinary verification succeeds identically for static libisal.a (1 hop)
// and shared libisal.so via PLT/GOT stubs (1-2 hops).
MbinTarget resolve_mbin_target(void* fn_addr) noexcept {
    void* cur = fn_addr;
    uint32_t hops = 0u;
    while (cur != nullptr && hops < 4u) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(cur);
        if (p[0] == 0xf3u && p[1] == 0x0fu && p[2] == 0x1eu && p[3] == 0xfau) {
            p += 4;  // endbr64
        }
        if (p[0] == 0xf2u || p[0] == 0x3eu) {
            p += 1;  // optional bnd / branch-hint prefix on PLT indirect jump
        }
        if (p[0] == 0xffu && p[1] == 0x25u) {
            int32_t disp = 0;
            std::memcpy(&disp, p + 2, 4u);
            void* const* slot = reinterpret_cast<void* const*>(p + 6 + disp);
            void* next = *slot;
            if (next == nullptr || next == cur) break;
            cur = next;
            ++hops;
            continue;
        }
        break;
    }
    return MbinTarget{cur, hops};
}

struct IsalTier {
    const char* name;
    CheetahCpuIsa required_isa;
    void (*init_tables)(int, int, unsigned char*, unsigned char*);
    void (*encode_data)(int, int, int, unsigned char*, unsigned char**, unsigned char**);
    void (*encode_update)(int, int, int, int, unsigned char*, unsigned char*, unsigned char**);
    int (*xor_3way)(int, int, void**);
};

// Zero-alloc persistent spin-barrier thread pool to give Intel ISA-L an apples-to-apples MT driver.
class IsalPinnedSlicePool {
public:
    using TaskFn = void (*)(void* ctx, uint32_t tid, size_t byte_off, size_t byte_len);

    IsalPinnedSlicePool(uint32_t num_threads, const std::vector<int>& cpus)
        : nthreads_(std::max<uint32_t>(1u, num_threads)) {
        if (nthreads_ <= 1u) return;
        workers_.reserve(nthreads_ - 1u);
        for (uint32_t t = 1u; t < nthreads_; ++t) {
            const int cpu = cpus[t % cpus.size()];
            workers_.emplace_back([this, t, cpu]() {
                if (!set_thread_cpus({cpu})) {
                    pin_failed_.store(true, std::memory_order_release);
                }
                ready_cnt_.fetch_add(1u, std::memory_order_release);
                uint64_t seen = 0u;
                for (;;) {
                    uint64_t e = epoch_.load(std::memory_order_acquire);
                    while (e == seen) {
                        if (stop_.load(std::memory_order_acquire)) return;
#if defined(__x86_64__)
                        __builtin_ia32_pause();
#endif
                        e = epoch_.load(std::memory_order_acquire);
                    }
                    seen = e;
                    if (stop_.load(std::memory_order_acquire)) return;
                    run_slice(t);
                    done_cnt_.fetch_add(1u, std::memory_order_release);
                }
            });
        }
        while (ready_cnt_.load(std::memory_order_acquire) != nthreads_ - 1u) {
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
    }

    [[nodiscard]] bool pin_ok() const noexcept {
        return !pin_failed_.load(std::memory_order_acquire);
    }

    ~IsalPinnedSlicePool() {
        if (nthreads_ <= 1u) return;
        stop_.store(true, std::memory_order_release);
        epoch_.fetch_add(1u, std::memory_order_acq_rel);
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    void dispatch(size_t total_bytes, TaskFn fn, void* ctx) noexcept {
        if (nthreads_ <= 1u || total_bytes < 64u * nthreads_) {
            fn(ctx, 0u, 0u, total_bytes);
            return;
        }
        total_bytes_ = total_bytes;
        fn_ = fn;
        ctx_ = ctx;
        done_cnt_.store(0u, std::memory_order_relaxed);
        epoch_.fetch_add(1u, std::memory_order_acq_rel);
        run_slice(0u);
        const uint32_t target = nthreads_ - 1u;
        while (done_cnt_.load(std::memory_order_acquire) != target) {
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
    }

private:
    void run_slice(uint32_t tid) const noexcept {
        const size_t blocks64 = total_bytes_ / 64u;
        const size_t b0 = (blocks64 * tid) / nthreads_;
        const size_t b1 = (blocks64 * (tid + 1u)) / nthreads_;
        const size_t off = b0 * 64u;
        const size_t len = (tid + 1u == nthreads_) ? (total_bytes_ - off) : ((b1 - b0) * 64u);
        if (len > 0u) fn_(ctx_, tid, off, len);
    }

    uint32_t nthreads_ = 1u;
    size_t total_bytes_ = 0u;
    TaskFn fn_ = nullptr;
    void* ctx_ = nullptr;
    std::atomic<uint64_t> epoch_{0u};
    std::atomic<uint32_t> done_cnt_{0u};
    std::atomic<uint32_t> ready_cnt_{0u};
    std::atomic<bool> pin_failed_{false};
    std::atomic<bool> stop_{false};
    std::vector<std::thread> workers_;
};
#endif

struct ShootoutRow {
    std::string cache_mode;
    uint32_t threads;
    size_t shard_bytes;
    std::string op;
    std::string codec;
    std::string isa_tier;
    size_t chunk_bytes;  // 0 = unchunked / internal
    double p50_us;
    double goodput_gbs;  // K * S / p50_time (decimal GB/s)
};

void emit_row(std::vector<ShootoutRow>& rows, FILE* csv_fp, const ShootoutRow& r) {
    rows.push_back(r);
    if (csv_fp) {
        std::fprintf(csv_fp, "%s,%u,%zu,%s,%s,%s,%zu,%.3f,%.4f\n",
                     r.cache_mode.c_str(), r.threads, r.shard_bytes, r.op.c_str(),
                     r.codec.c_str(), r.isa_tier.c_str(), r.chunk_bytes,
                     r.p50_us, r.goodput_gbs);
        std::fflush(csv_fp);
    }
}

}  // namespace

int main(int argc, char** argv) {
    CliConfig cli;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--smoke") {
            // Fast 1T warm smoke preset (reduces cold_ring_bytes to 32 MiB if overridden with `--cache cold`).
            cli.smoke = true;
            cli.sizes = {32768u, 65536u};
            cli.reps = 5u;
            cli.warmup = 1u;
            cli.cold_ring_bytes = 32ULL * 1024ULL * 1024ULL;
            cli.cache_filter = "warm";
            cli.thread_filter = "1t";
        } else if (a == "--threads" && i + 1 < argc) {
            if (!parse_u32(argv[++i], cli.mt_threads) || cli.mt_threads == 0u) return 2;
        } else if (a == "--reps" && i + 1 < argc) {
            if (!parse_u32(argv[++i], cli.reps) || cli.reps == 0u) return 2;
        } else if (a == "--sizes" && i + 1 < argc) {
            if (!parse_sizes_csv(argv[++i], cli.sizes)) return 2;
        } else if (a == "--cache" && i + 1 < argc) {
            cli.cache_filter = argv[++i];
        } else if (a == "--thread-mode" && i + 1 < argc) {
            cli.thread_filter = argv[++i];
        } else if (a == "--csv" && i + 1 < argc) {
            cli.csv_path = argv[++i];
        } else if (a == "--help" || a == "-h") {
            std::printf(
                "Usage: %s [--smoke] [--threads T] [--reps N] [--sizes S1,S2,...] "
                "[--cache both|warm|cold] [--thread-mode both|1t|mt] [--csv PATH]\n",
                argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            return 2;
        }
    }


    std::vector<int> initial_cpus;
    if (!get_initial_allowed_cpus(initial_cpus)) return 1;
    const uint32_t eff_mt = std::min<uint32_t>(
        cli.mt_threads, static_cast<uint32_t>(std::max<size_t>(1u, initial_cpus.size())));
    std::vector<int> mt_cpus(initial_cpus.begin(), initial_cpus.begin() + eff_mt);

    std::printf("=== Cheetah v3.0 (CHEETAH_2.0) vs Intel ISA-L 10+6 (K=10, R=6, N=16) Storage Shootout ===\n");
    std::printf("Allowed CPUs discovered: %zu (1T pinned to CPU %d; MT=%uT pinned to %u CPUs)\n",
                initial_cpus.size(), initial_cpus[0], eff_mt, eff_mt);
    std::printf(
        "[Methodology Note] goodput_gbs (stripe_10S_GBs) reports stripe-equivalent K*S/p50 (10*S/p50) "
        "across all ops (including 1-shard update_parity [8*S physical I/O] and update_parity_delta "
        "[7*S physical I/O]). ISA-L decode rows (repair_1loss, decode_6loss, decode_random) include "
        "online 10x10 gf_invert_matrix + ec_init_tables per stripe call.\n");

#if !CHEETAH_BENCH_HAS_ISAL
    std::printf("NOTE: Built without libisal (CHEETAH_BENCH_HAS_ISAL=0); running Cheetah tiers only.\n");
#else
    // Audit Intel ISA-L's runtime multibinary dispatch slots before benchmarking.
    {
        alignas(64) uint8_t a[kN * kK];
        alignas(64) uint8_t g_auto[kK * kR * 32u];
        alignas(64) uint8_t g_gfni[kK * kR * 32u];
        alignas(64) uint8_t dummy_buf[(kN + 1u) * 64u]{};
        unsigned char* dptrs[kK];
        unsigned char* cptrs[kR];
        for (uint32_t i = 0u; i < kK; ++i) dptrs[i] = dummy_buf + i * 64u;
        for (uint32_t r = 0u; r < kR; ++r) cptrs[r] = dummy_buf + (kK + r) * 64u;
        void* xptrs[3] = {dummy_buf, dummy_buf + 64u, dummy_buf + 16u * 64u};

        gf_gen_cauchy1_matrix(a, kN, kK);
        ec_init_tables(kK, kR, &a[kK * kK], g_auto);
        ec_encode_data(64, kK, kR, g_auto, dptrs, cptrs);
        ec_encode_data_update(64, kK, kR, 0, g_auto, dptrs[0], cptrs);
        if (xor_gen(3, 64, xptrs) != 0) {
            std::fprintf(stderr, "ERROR: ISA-L xor_gen preflight failed\n");
            return 1;
        }

        const MbinTarget t_init = resolve_mbin_target(reinterpret_cast<void*>(&ec_init_tables));
        const MbinTarget t_enc  = resolve_mbin_target(reinterpret_cast<void*>(&ec_encode_data));
        const MbinTarget t_upd  = resolve_mbin_target(reinterpret_cast<void*>(&ec_encode_data_update));
        const MbinTarget t_xor  = resolve_mbin_target(reinterpret_cast<void*>(&xor_gen));

        const bool has_512_gfni = cheetah_internal::isa_is_available(CHEETAH_ISA_AVX512_GFNI);
        if (has_512_gfni) {
            // Prime direct ISA-specific symbols once as well so lazy PLT slots in shared-libisal
            // builds resolve to their target code bodies before comparing resolved addresses.
            ec_init_tables_gfni(kK, kR, &a[kK * kK], g_gfni);
            ec_encode_data_avx512_gfni(64, kK, kR, g_gfni, dptrs, cptrs);
            ec_encode_data_update_avx512_gfni(64, kK, kR, 0, g_gfni, dptrs[0], cptrs);
            if (xor_gen_avx512(3, 64, xptrs) != 0) {
                std::fprintf(stderr, "ERROR: ISA-L xor_gen_avx512 preflight failed\n");
                return 1;
            }

            const MbinTarget r_enc = resolve_mbin_target(reinterpret_cast<void*>(&ec_encode_data_avx512_gfni));
            const MbinTarget r_upd = resolve_mbin_target(reinterpret_cast<void*>(&ec_encode_data_update_avx512_gfni));
            const MbinTarget r_xor = resolve_mbin_target(reinterpret_cast<void*>(&xor_gen_avx512));

            const bool ok_tbl = (std::memcmp(g_auto, g_gfni, sizeof(g_auto)) == 0);
            const bool ok_enc = (t_enc.hops >= 1u && t_enc.target != nullptr && t_enc.target == r_enc.target);
            const bool ok_upd = (t_upd.hops >= 1u && t_upd.target != nullptr && t_upd.target == r_upd.target);
            const bool ok_xor = (t_xor.hops >= 1u && t_xor.target != nullptr && t_xor.target == r_xor.target);
            std::printf(
                "[ISA-L Assembly Audit] ec_init_tables->gfni=%s | ec_encode_data->ec_encode_data_avx512_gfni "
                "(gf_6vect_dot_prod_avx512_gfni)=%s | ec_encode_data_update->avx512_gfni=%s | xor_gen->avx512=%s\n",
                ok_tbl ? "YES" : "NO", ok_enc ? "YES" : "NO", ok_upd ? "YES" : "NO", ok_xor ? "YES" : "NO");
            if (!ok_tbl || !ok_enc || !ok_upd) {
                std::fprintf(stderr, "FATAL: Intel ISA-L did NOT dispatch 512-bit AVX-512+GFNI!\n");
                return 1;
            }
        } else {
            std::printf("[ISA-L Assembly Audit] Host lacks AVX512_GFNI; runtime target=%p (hops=%u)\n",
                        (t_enc.hops >= 1u) ? t_enc.target : nullptr, t_enc.hops);
            (void)t_init;
        }
    }
#endif

    FILE* csv_fp = nullptr;
    if (!cli.csv_path.empty()) {
        csv_fp = std::fopen(cli.csv_path.c_str(), "w");
        if (!csv_fp) {
            std::fprintf(stderr, "ERROR: Failed to open CSV %s\n", cli.csv_path.c_str());
            return 1;
        }
        std::fprintf(csv_fp, "cache_mode,threads,shard_bytes,op,codec,isa_tier,chunk_bytes,p50_us,goodput_gbs\n");
    }

    RandomPattern16 rnd_pats[16];
    build_random_patterns(rnd_pats);

    struct CheetahTier {
        const char* codec_label;
        const char* name;
        CheetahEngine engine;
        CheetahCpuIsa isa;
    };
    const CheetahTier cheetah_tiers[] = {
        {"cheetah_direct", "AVX512_GFNI", CHEETAH_ENGINE_DIRECT, CHEETAH_ISA_AVX512_GFNI},
        {"cheetah_auto",   "AVX512_GFNI", CHEETAH_ENGINE_AUTO,   CHEETAH_ISA_AVX512_GFNI},
        {"cheetah_direct", "AVX512",      CHEETAH_ENGINE_DIRECT, CHEETAH_ISA_AVX512},
        {"cheetah_direct", "AVX2_GFNI",   CHEETAH_ENGINE_DIRECT, CHEETAH_ISA_AVX2_GFNI},
        {"cheetah_direct", "AVX2",        CHEETAH_ENGINE_DIRECT, CHEETAH_ISA_AVX2},
        {"cheetah_auto",   "AVX2",        CHEETAH_ENGINE_AUTO,   CHEETAH_ISA_AVX2},
        {"cheetah_direct", "NEON",        CHEETAH_ENGINE_DIRECT, CHEETAH_ISA_NEON},
        {"cheetah_auto",   "NEON",        CHEETAH_ENGINE_AUTO,   CHEETAH_ISA_NEON},
    };
    const CheetahTier scalar_fallback_tiers[] = {
        {"cheetah_direct", "SCALAR",      CHEETAH_ENGINE_DIRECT, CHEETAH_ISA_SCALAR},
        {"cheetah_auto",   "SCALAR",      CHEETAH_ENGINE_AUTO,   CHEETAH_ISA_SCALAR},
    };
    bool has_any_simd_tier = false;
    for (const auto& ct : cheetah_tiers) {
        if (cheetah_internal::isa_is_available(ct.isa)) {
            has_any_simd_tier = true;
            break;
        }
    }

#if CHEETAH_BENCH_HAS_ISAL
    const IsalTier isal_tiers[] = {
        {"AVX512_GFNI", CHEETAH_ISA_AVX512_GFNI, &ec_init_tables_gfni, &ec_encode_data_avx512_gfni,
         &ec_encode_data_update_avx512_gfni, &xor_gen_avx512},
        {"AVX512",      CHEETAH_ISA_AVX512,      &ec_init_tables_base, &ec_encode_data_avx512,
         &ec_encode_data_update_avx512,      &xor_gen_avx512},
        {"AVX2_GFNI",   CHEETAH_ISA_AVX2_GFNI,        &ec_init_tables_gfni, &ec_encode_data_avx2_gfni,
         &ec_encode_data_update_avx2_gfni,   &xor_gen_avx},
        {"AVX2",        CHEETAH_ISA_AVX2,        &ec_init_tables_base, &ec_encode_data_avx2,
         &ec_encode_data_update_avx2,        &xor_gen_avx},
    };
    const size_t isal_chunks[] = {4096u, 8192u, 16384u, 32768u};
#endif

    std::vector<uint32_t> thread_modes;
    if (cli.thread_filter == "both" || cli.thread_filter == "1t") thread_modes.push_back(1u);
    if ((cli.thread_filter == "both" || cli.thread_filter == "mt") && eff_mt > 1u) {
        thread_modes.push_back(eff_mt);
    }

    std::vector<std::string> cache_modes;
    if (cli.cache_filter == "both" || cli.cache_filter == "warm") cache_modes.push_back("warm");
    if (cli.cache_filter == "both" || cli.cache_filter == "cold") cache_modes.push_back("cold");

    std::vector<ShootoutRow> all_rows;

    for (uint32_t nt : thread_modes) {
        if (nt == 1u) {
            if (!set_thread_cpus({initial_cpus[0]})) return 1;
        } else {
            if (!set_thread_cpus(mt_cpus)) return 1;
        }



        for (const std::string& cmode : cache_modes) {
            for (size_t S : cli.sizes) {
                // Cold ring is sized so total full-stripe capacity (rot * 16 * S) is >= cli.cold_ring_bytes
                // (512 MiB default); note 1-shard update_parity touches 8/16 (>= 256 MiB) and
                // update_parity_delta touches 7/16 (>= 224 MiB) of that ring per full rotation.
                const size_t stripe_bytes = static_cast<size_t>(kN) * S;
                const size_t rot = (cmode == "warm")
                                       ? size_t{1u}
                                       : std::max<size_t>(
                                             size_t{2u},
                                             static_cast<size_t>((cli.cold_ring_bytes + stripe_bytes - 1u) /
                                                                 stripe_bytes));
                const uint32_t iters_per_rep =
                    cli.smoke ? 1u : ((S <= 65536u && cmode == "warm") ? 8u : ((S <= 262144u && cmode == "warm") ? 4u : 1u));

                // Allocate 64B-aligned slabs for data, parity, recovered output, and update new_data/delta.
                // Size scratch_delta dynamically for arbitrary --threads (tid < nt, 32 KiB per worker)
                // and pre-touch every page of every slab before timing to prevent first-touch page faults.
                const size_t data_slab_b     = rot * kK * S;
                const size_t par_slab_b      = rot * kR * S;
                const size_t rec_slab_b      = rot * kR * S;
                const size_t upd_slab_b      = rot * S;
                const size_t scratch_delta_b =
                    std::max<size_t>(S, static_cast<size_t>(std::max<uint32_t>(1u, nt)) * 32768u);
                auto* data_slab     = static_cast<uint8_t*>(cheetah_alloc_aligned(data_slab_b));
                auto* par_slab      = static_cast<uint8_t*>(cheetah_alloc_aligned(par_slab_b));
                auto* rec_slab      = static_cast<uint8_t*>(cheetah_alloc_aligned(rec_slab_b));
                auto* new0_slab     = static_cast<uint8_t*>(cheetah_alloc_aligned(upd_slab_b));
                auto* del0_slab     = static_cast<uint8_t*>(cheetah_alloc_aligned(upd_slab_b));
                auto* scratch_delta = static_cast<uint8_t*>(cheetah_alloc_aligned(scratch_delta_b));
                if (!data_slab || !par_slab || !rec_slab || !new0_slab || !del0_slab || !scratch_delta) {
                    std::fprintf(stderr, "ERROR: Slab allocation failed at S=%zu rot=%zu\n", S, rot);
                    return 1;
                }
                std::memset(par_slab, 0, par_slab_b);
                std::memset(rec_slab, 0, rec_slab_b);
                std::memset(scratch_delta, 0, scratch_delta_b);

                fill_prng(data_slab, kK * S, 0x10060000ULL + S);
                for (size_t sl = 1u; sl < rot; ++sl) {
                    std::memcpy(data_slab + sl * kK * S, data_slab, kK * S);
                    data_slab[sl * kK * S] ^= static_cast<uint8_t>(sl & 0xFFu);
                    data_slab[sl * kK * S + 7u] ^= static_cast<uint8_t>((sl >> 8u) & 0xFFu);
                }
                fill_prng(new0_slab, rot * S, 0x20060000ULL + S);
                for (size_t sl = 0u; sl < rot; ++sl) {
                    const uint8_t* old0 = data_slab + sl * kK * S;
                    const uint8_t* nw0  = new0_slab + sl * S;
                    uint8_t* dl0        = del0_slab + sl * S;
                    for (size_t b = 0u; b < S; ++b) dl0[b] = static_cast<uint8_t>(old0[b] ^ nw0[b]);
                }

                auto goodput = [S](double us) noexcept -> double {
                    return (static_cast<double>(kK) * static_cast<double>(S)) / (us * 1e3);
                };

                // -----------------------------------------------------------------
                // 1. Benchmark Cheetah across available ISA tiers
                // -----------------------------------------------------------------
                const CheetahTier* active_tiers =
                    has_any_simd_tier ? cheetah_tiers : scalar_fallback_tiers;
                const size_t active_tier_cnt =
                    has_any_simd_tier ? (sizeof(cheetah_tiers) / sizeof(cheetah_tiers[0]))
                                      : (sizeof(scalar_fallback_tiers) / sizeof(scalar_fallback_tiers[0]));
                for (size_t ti = 0u; ti < active_tier_cnt; ++ti) {
                    const auto& ct = active_tiers[ti];
                    if (!cheetah_internal::isa_is_available(ct.isa)) continue;
                    // For MT, limit ISA sweep to primary host tiers so runtime stays crisp.
                    if (nt > 1u && ct.isa != CHEETAH_ISA_AVX512_GFNI && ct.isa != CHEETAH_ISA_AVX2 &&
                        ct.isa != CHEETAH_ISA_NEON && ct.isa != CHEETAH_ISA_SCALAR) {
                        continue;
                    }

                    if (nt > 1u && !set_thread_cpus(mt_cpus)) return 1;
                    CheetahOptions opts = cheetah_options_default();
                    opts.engine = ct.engine;
                    opts.cpu_isa = ct.isa;
                    opts.num_threads = nt;
                    CheetahPlan* plan = nullptr;
                    if (cheetah_test_v2::plan_create_s(kK, kR, S, &opts, &plan) != CHEETAH_SUCCESS) {
                        std::fprintf(stderr, "ERROR: cheetah_plan_create failed (%s)\n", ct.name);
                        return 1;
                    }
                    const size_t ws_b = std::max<size_t>(64u, cheetah_test_v2::plan_ws_bytes(plan, S));
                    void* ws = cheetah_alloc_aligned(ws_b);
                    const size_t upd_ws_b = cheetah_test_v2::plan_upd_ws_bytes(plan, S, 1u);
                    if (upd_ws_b != 0u) {
                        std::fprintf(stderr, "ERROR: expected 0 B update workspace on 10+6 U=1, got %zu\n", upd_ws_b);
                        return 1;
                    }

                    // Pre-encode all rotating slots and verify 1-loss, 6-loss, random-loss, update_parity, update_delta!
                    for (size_t sl = 0u; sl < rot; ++sl) {
                        const void* d_in[kK];
                        void* p_out[kR];
                        for (uint32_t d = 0u; d < kK; ++d) d_in[d] = data_slab + (sl * kK + d) * S;
                        for (uint32_t r = 0u; r < kR; ++r) p_out[r] = par_slab + (sl * kR + r) * S;
                        if (cheetah_plan_encode(plan, S, d_in, p_out, ws, ws_b) != CHEETAH_SUCCESS) return 1;
                    }
                    // Bit-exact preflight on slot 0
                    {
                        const void* avail_d[kK];
                        const void* avail_p[kR];
                        void* rec_d[kK]{};
                        // 1-loss (shard 0)
                        for (uint32_t d = 0u; d < kK; ++d) avail_d[d] = (d == 0u) ? nullptr : (data_slab + d * S);
                        for (uint32_t r = 0u; r < kR; ++r) avail_p[r] = par_slab + r * S;
                        rec_d[0] = rec_slab;
                        std::memset(rec_slab, 0xA5, S);
                        if (cheetah_test_v2::plan_decode_data(plan, S, avail_d, avail_p, rec_d, ws, ws_b) != CHEETAH_SUCCESS ||
                            std::memcmp(rec_slab, data_slab, S) != 0) {
                            std::fprintf(stderr, "ERROR: Cheetah 1-loss bit-exact check failed (%s)\n", ct.name);
                            return 1;
                        }
                        // 6-loss (shards 0..5)
                        for (uint32_t d = 0u; d < kK; ++d) {
                            avail_d[d] = (d < 6u) ? nullptr : (data_slab + d * S);
                            rec_d[d]   = (d < 6u) ? (rec_slab + d * S) : nullptr;
                        }
                        std::memset(rec_slab, 0x5A, 6u * S);
                        if (cheetah_test_v2::plan_decode_data(plan, S, avail_d, avail_p, rec_d, ws, ws_b) != CHEETAH_SUCCESS) return 1;
                        for (uint32_t d = 0u; d < 6u; ++d) {
                            if (std::memcmp(rec_slab + d * S, data_slab + d * S, S) != 0) {
                                std::fprintf(stderr, "ERROR: Cheetah 6-loss bit-exact check failed (%s)\n", ct.name);
                                return 1;
                            }
                        }
                        // update_parity & update_parity_delta roundtrip check
                        void* p0[kR];
                        for (uint32_t r = 0u; r < kR; ++r) p0[r] = rec_slab + r * S;
                        for (uint32_t r = 0u; r < kR; ++r) std::memcpy(p0[r], par_slab + r * S, S);
                        if (([&]() { CheetahParityUpdate u{data_slab, new0_slab, 0u}; return cheetah_plan_update_parity(plan, S, &u, 1u, p0, nullptr, 0u); }()) !=
                            CHEETAH_SUCCESS) {
                            return 1;
                        }
                        if (([&]() { CheetahParityUpdate u{nullptr, del0_slab, 0u}; return cheetah_plan_update_parity(plan, S, &u, 1u, p0, nullptr, 0u); }()) !=
                            CHEETAH_SUCCESS) {
                            return 1;
                        }
                        for (uint32_t r = 0u; r < kR; ++r) {
                            if (std::memcmp(p0[r], par_slab + r * S, S) != 0) {
                                std::fprintf(stderr, "ERROR: Cheetah update_parity roundtrip mismatch (%s)\n", ct.name);
                                return 1;
                            }
                        }
                        // Preflight all 16 random loss masks on slot 0 for bit-exact recovery
                        for (uint32_t pi = 0u; pi < 16u; ++pi) {
                            const RandomPattern16& rp = rnd_pats[pi];
                            void* shards[16];
                            uint8_t erased[16];
                            uint32_t out_i = 0u;
                            for (uint32_t d = 0u; d < kK; ++d) {
                                if (rp.erased[d] != 0u) {
                                    shards[d] = rec_slab + (out_i++) * S;
                                    erased[d] = 1u;
                                } else {
                                    shards[d] = data_slab + d * S;
                                    erased[d] = 0u;
                                }
                            }
                            for (uint32_t r = 0u; r < kR; ++r) {
                                if (rp.erased[kK + r] != 0u) {
                                    shards[kK + r] = nullptr;
                                    erased[kK + r] = 1u;
                                } else {
                                    shards[kK + r] = par_slab + r * S;
                                    erased[kK + r] = 0u;
                                }
                            }
                            std::memset(rec_slab, 0xCC, static_cast<size_t>(out_i) * S);
                            if (cheetah_plan_recover(plan, S, shards, erased,
                                                     CHEETAH_RECOVER_DATA_ONLY, ws, ws_b) != CHEETAH_SUCCESS) {
                                std::fprintf(stderr, "ERROR: Cheetah random-mask %u preflight failed (%s)\n", pi, ct.name);
                                return 1;
                            }
                            for (uint32_t e = 0u; e < rp.erased_data_cnt; ++e) {
                                const uint32_t didx = rp.erased_data_idx[e];
                                if (std::memcmp(rec_slab + e * S, data_slab + didx * S, S) != 0) {
                                    std::fprintf(stderr, "ERROR: Cheetah random-mask %u mismatch (%s)\n", pi, ct.name);
                                    return 1;
                                }
                            }
                        }
                    }

                    // Ring cursor starts past slot 0 (just touched in preflight) for encode, restarts at
                    // slot 0 once after the full-ring parity restore loop below (where slot 0 is oldest at
                    // full rot-slot distance), and advances monotonically across all decode/update ops
                    // (default 512 MiB cold ring => >= 512 MiB stripe / >= 224 MiB 1-shard update working set;
                    // `--smoke --cache cold` uses a 32 MiB ring).
                    size_t slot_cursor = (rot > 1u) ? size_t{1u} : size_t{0u};
                    auto time_cheetah_op = [&](const char* op_name, auto&& body) -> bool {
                        size_t mask_cursor = 0u;
                        for (uint32_t w = 0u; w < cli.warmup; ++w) {
                            const size_t sl = (slot_cursor++) % rot;
                            const size_t seq = mask_cursor++;
                            const CheetahResult rc = body(sl, seq);
                            if (rc != CHEETAH_SUCCESS) {
                                std::fprintf(stderr, "ERROR: Cheetah warmup %s failed (%s): %s\n",
                                             op_name, ct.name, cheetah_result_string(rc));
                                return false;
                            }
                        }
                        std::vector<double> samples;
                        samples.reserve(cli.reps);
                        for (uint32_t rep = 0u; rep < cli.reps; ++rep) {
                            const auto t0 = Clock::now();
                            for (uint32_t it = 0u; it < iters_per_rep; ++it) {
                                const size_t sl = (slot_cursor++) % rot;
                                const size_t seq = mask_cursor++;
                                const CheetahResult rc = body(sl, seq);
                                if (rc != CHEETAH_SUCCESS) {
                                    std::fprintf(stderr, "ERROR: Cheetah timed %s failed (%s): %s\n",
                                                 op_name, ct.name, cheetah_result_string(rc));
                                    return false;
                                }
                            }
                            const auto t1 = Clock::now();
                            const double us =
                                std::chrono::duration<double, std::micro>(t1 - t0).count() /
                                static_cast<double>(iters_per_rep);
                            samples.push_back(us);
                        }
                        const double p50 = median_of(samples);
                        emit_row(all_rows, csv_fp,
                                 ShootoutRow{cmode, nt, S, op_name, ct.codec_label, ct.name, 0u, p50, goodput(p50)});
                        return true;
                    };

                    if (!time_cheetah_op("encode", [&](size_t sl, size_t) -> CheetahResult {
                        const void* d_in[kK];
                        void* p_out[kR];
                        for (uint32_t d = 0u; d < kK; ++d) d_in[d] = data_slab + (sl * kK + d) * S;
                        for (uint32_t r = 0u; r < kR; ++r) p_out[r] = par_slab + (sl * kR + r) * S;
                        return cheetah_plan_encode(plan, S, d_in, p_out, ws, ws_b);
                    })) return 1;

                    // Restore valid parities on all slots before decode timings (ends at rot - 1,
                    // so restarting slot_cursor = 0u visits the oldest cold-ring slot first!).
                    for (size_t sl = 0u; sl < rot; ++sl) {
                        const void* d_in[kK];
                        void* p_out[kR];
                        for (uint32_t d = 0u; d < kK; ++d) d_in[d] = data_slab + (sl * kK + d) * S;
                        for (uint32_t r = 0u; r < kR; ++r) p_out[r] = par_slab + (sl * kR + r) * S;
                        const CheetahResult rc = cheetah_plan_encode(plan, S, d_in, p_out, ws, ws_b);
                        if (rc != CHEETAH_SUCCESS) {
                            std::fprintf(stderr, "ERROR: Cheetah parity restore failed (%s): %s\n",
                                         ct.name, cheetah_result_string(rc));
                            return 1;
                        }
                    }
                    slot_cursor = 0u;

                    if (!time_cheetah_op("repair_1loss", [&](size_t sl, size_t) -> CheetahResult {
                        void* shards[16];
                        uint8_t erased[16]{};
                        shards[0] = rec_slab + sl * kR * S;
                        erased[0] = 1u;
                        for (uint32_t d = 1u; d < kK; ++d) shards[d] = data_slab + (sl * kK + d) * S;
                        for (uint32_t r = 0u; r < kR; ++r) shards[kK + r] = par_slab + (sl * kR + r) * S;
                        return cheetah_plan_recover(plan, S, shards, erased,
                                                    CHEETAH_RECOVER_DATA_ONLY, ws, ws_b);
                    })) return 1;

                    if (!time_cheetah_op("decode_6loss", [&](size_t sl, size_t) -> CheetahResult {
                        void* shards[16];
                        uint8_t erased[16]{};
                        for (uint32_t d = 0u; d < kK; ++d) {
                            if (d < 6u) {
                                shards[d] = rec_slab + (sl * kR + d) * S;
                                erased[d] = 1u;
                            } else {
                                shards[d] = data_slab + (sl * kK + d) * S;
                            }
                        }
                        for (uint32_t r = 0u; r < kR; ++r) shards[kK + r] = par_slab + (sl * kR + r) * S;
                        return cheetah_plan_recover(plan, S, shards, erased,
                                                    CHEETAH_RECOVER_DATA_ONLY, ws, ws_b);
                    })) return 1;

                    if (!time_cheetah_op("decode_random", [&](size_t sl, size_t seq) -> CheetahResult {
                        const RandomPattern16& rp = rnd_pats[seq & 15u];
                        void* shards[16];
                        uint8_t erased[16];
                        uint32_t out_i = 0u;
                        for (uint32_t d = 0u; d < kK; ++d) {
                            if (rp.erased[d] != 0u) {
                                shards[d] = rec_slab + (sl * kR + out_i++) * S;
                                erased[d] = 1u;
                            } else {
                                shards[d] = data_slab + (sl * kK + d) * S;
                                erased[d] = 0u;
                            }
                        }
                        for (uint32_t r = 0u; r < kR; ++r) {
                            if (rp.erased[kK + r] != 0u) {
                                shards[kK + r] = nullptr;
                                erased[kK + r] = 1u;
                            } else {
                                shards[kK + r] = par_slab + (sl * kR + r) * S;
                                erased[kK + r] = 0u;
                            }
                        }
                        return cheetah_plan_recover(plan, S, shards, erased,
                                                    CHEETAH_RECOVER_DATA_ONLY, ws, ws_b);
                    })) return 1;

                    if (!time_cheetah_op("update_parity", [&](size_t sl, size_t) -> CheetahResult {
                        void* p_io[kR];
                        for (uint32_t r = 0u; r < kR; ++r) p_io[r] = par_slab + (sl * kR + r) * S;
                        CheetahParityUpdate u{data_slab + (sl * kK) * S, new0_slab + sl * S, 0u};
                        return cheetah_plan_update_parity(plan, S, &u, 1u, p_io, nullptr, 0u);
                    })) return 1;

                    // 1-shard delta update reads 1*S delta + updates 6*S parities (7*S/slot -> >= 224 MiB on default 512 MiB ring)
                    if (!time_cheetah_op("update_parity_delta", [&](size_t sl, size_t) -> CheetahResult {
                        void* p_io[kR];
                        for (uint32_t r = 0u; r < kR; ++r) p_io[r] = par_slab + (sl * kR + r) * S;
                        CheetahParityUpdate u{nullptr, del0_slab + sl * S, 0u};
                        return cheetah_plan_update_parity(plan, S, &u, 1u, p_io, nullptr, 0u);
                    })) return 1;

                    cheetah_free_aligned(ws);
                    cheetah_plan_destroy(plan);
                }

#if CHEETAH_BENCH_HAS_ISAL
                // -----------------------------------------------------------------
                // 2. Benchmark Intel ISA-L across matching ISA tiers (unchunked + L1/L2 chunk sweep)
                //    Instantiate IsalPinnedSlicePool strictly here (after Cheetah plans are destroyed)
                //    so spin-waiting ISA-L workers never contend with Cheetah's PinnedThreadPool!
                // -----------------------------------------------------------------
                IsalPinnedSlicePool isal_pool(nt, (nt == 1u) ? std::vector<int>{initial_cpus[0]} : mt_cpus);
                if (!isal_pool.pin_ok()) return 1;
                if (nt == 1u) {
                    if (!set_thread_cpus({initial_cpus[0]})) return 1;
                } else {
                    if (!set_thread_cpus({mt_cpus[0]})) return 1;
                }

                alignas(64) uint8_t cauchy_mat[kN * kK];
                gf_gen_cauchy1_matrix(cauchy_mat, kN, kK);

                for (const auto& it : isal_tiers) {
                    if (!cheetah_internal::isa_is_available(it.required_isa)) continue;
                    if (nt > 1u && it.required_isa != CHEETAH_ISA_AVX512_GFNI &&
                        it.required_isa != CHEETAH_ISA_AVX2) {
                        continue;
                    }

                    alignas(64) uint8_t g_tbls[kK * kR * 32u];
                    it.init_tables(kK, kR, &cauchy_mat[kK * kK], g_tbls);

                    // Pre-encode all slots with ISA-L Cauchy matrix and verify 1-loss, 6-loss, update bit-exactness!
                    for (size_t sl = 0u; sl < rot; ++sl) {
                        unsigned char* d_in[kK];
                        unsigned char* p_out[kR];
                        for (uint32_t d = 0u; d < kK; ++d) d_in[d] = data_slab + (sl * kK + d) * S;
                        for (uint32_t r = 0u; r < kR; ++r) p_out[r] = par_slab + (sl * kR + r) * S;
                        it.encode_data(static_cast<int>(S), kK, kR, g_tbls, d_in, p_out);
                    }
                    // Verify ISA-L 6-loss & update_parity bit-exactness on slot 0
                    {
                        uint8_t bmat[kK * kK], inv[kK * kK], dec_mat[kR * kK];
                        alignas(64) uint8_t dec_tbls[kK * kR * 32u];
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            std::memcpy(&bmat[i * kK], &cauchy_mat[(6u + i) * kK], kK);
                        }
                        for (uint32_t i = 0u; i < 6u; ++i) {
                            std::memcpy(&bmat[(4u + i) * kK], &cauchy_mat[(kK + i) * kK], kK);
                        }
                        if (gf_invert_matrix(bmat, inv, kK) != 0) return 1;
                        for (uint32_t e = 0u; e < 6u; ++e) {
                            std::memcpy(&dec_mat[e * kK], &inv[e * kK], kK);
                        }
                        it.init_tables(kK, 6, dec_mat, dec_tbls);
                        unsigned char* surv[kK];
                        unsigned char* outs[6];
                        for (uint32_t i = 0u; i < 4u; ++i) surv[i] = data_slab + (6u + i) * S;
                        for (uint32_t i = 0u; i < 6u; ++i) surv[4u + i] = par_slab + i * S;
                        for (uint32_t e = 0u; e < 6u; ++e) outs[e] = rec_slab + e * S;
                        std::memset(rec_slab, 0x33, 6u * S);
                        it.encode_data(static_cast<int>(S), kK, 6, dec_tbls, surv, outs);
                        for (uint32_t e = 0u; e < 6u; ++e) {
                            if (std::memcmp(outs[e], data_slab + e * S, S) != 0) {
                                std::fprintf(stderr, "ERROR: ISA-L 6-loss check failed (%s)\n", it.name);
                                return 1;
                            }
                        }
                        // Verify ISA-L xor_gen + ec_encode_data_update roundtrip
                        unsigned char* p_tmp[kR];
                        for (uint32_t r = 0u; r < kR; ++r) {
                            p_tmp[r] = rec_slab + r * S;
                            std::memcpy(p_tmp[r], par_slab + r * S, S);
                        }
                        void* xarr[3] = {data_slab, new0_slab, scratch_delta};
                        if (it.xor_3way(3, static_cast<int>(S), xarr) != 0) {
                            std::fprintf(stderr, "ERROR: ISA-L xor_3way preflight failed (%s)\n", it.name);
                            return 1;
                        }
                        it.encode_update(static_cast<int>(S), kK, kR, 0, g_tbls, scratch_delta, p_tmp);
                        it.encode_update(static_cast<int>(S), kK, kR, 0, g_tbls, del0_slab, p_tmp);
                        for (uint32_t r = 0u; r < kR; ++r) {
                            if (std::memcmp(p_tmp[r], par_slab + r * S, S) != 0) {
                                std::fprintf(stderr, "ERROR: ISA-L update roundtrip mismatch (%s)\n", it.name);
                                return 1;
                            }
                        }
                        // Preflight all 16 random loss masks on slot 0 for ISA-L Cauchy
                        for (uint32_t pi = 0u; pi < 16u; ++pi) {
                            const RandomPattern16& rp = rnd_pats[pi];
                            unsigned char* r_surv[kK];
                            for (uint32_t i = 0u; i < kK; ++i) {
                                const uint32_t sidx = rp.surv_idx[i];
                                std::memcpy(&bmat[i * kK], &cauchy_mat[sidx * kK], kK);
                                r_surv[i] = (sidx < kK) ? (data_slab + sidx * S)
                                                        : (par_slab + (sidx - kK) * S);
                            }
                            if (gf_invert_matrix(bmat, inv, kK) != 0) {
                                std::fprintf(stderr, "ERROR: ISA-L random-mask %u singular (%s)\n", pi, it.name);
                                return 1;
                            }
                            unsigned char* r_outs[kR];
                            for (uint32_t e = 0u; e < rp.erased_data_cnt; ++e) {
                                const uint32_t didx = rp.erased_data_idx[e];
                                std::memcpy(&dec_mat[e * kK], &inv[didx * kK], kK);
                                r_outs[e] = rec_slab + e * S;
                            }
                            std::memset(rec_slab, 0x33, static_cast<size_t>(rp.erased_data_cnt) * S);
                            it.init_tables(kK, static_cast<int>(rp.erased_data_cnt), dec_mat, dec_tbls);
                            it.encode_data(static_cast<int>(S), kK, static_cast<int>(rp.erased_data_cnt),
                                           dec_tbls, r_surv, r_outs);
                            for (uint32_t e = 0u; e < rp.erased_data_cnt; ++e) {
                                const uint32_t didx = rp.erased_data_idx[e];
                                if (std::memcmp(r_outs[e], data_slab + didx * S, S) != 0) {
                                    std::fprintf(stderr, "ERROR: ISA-L random-mask %u mismatch (%s)\n", pi, it.name);
                                    return 1;
                                }
                            }
                        }
                    }

                    auto run_isal_coded = [&](int rows, unsigned char* tbls,
                                              unsigned char* const* src_base,
                                              unsigned char* const* dst_base,
                                              size_t chunk_b) noexcept {
                        struct SliceCtx {
                            const IsalTier* tier;
                            int rows;
                            unsigned char* tbls;
                            unsigned char* const* src_base;
                            unsigned char* const* dst_base;
                            size_t chunk_b;
                        } ctx{&it, rows, tbls, src_base, dst_base, chunk_b};

                        isal_pool.dispatch(
                            S,
                            [](void* vctx, uint32_t, size_t off, size_t len) {
                                const auto& c = *static_cast<const SliceCtx*>(vctx);
                                unsigned char* s_p[kK];
                                unsigned char* d_p[kR];
                                if (c.chunk_b == 0u || c.chunk_b >= len) {
                                    for (uint32_t j = 0u; j < kK; ++j) s_p[j] = c.src_base[j] + off;
                                    for (int r = 0; r < c.rows; ++r) d_p[r] = c.dst_base[r] + off;
                                    c.tier->encode_data(static_cast<int>(len), kK, c.rows, c.tbls, s_p, d_p);
                                } else {
                                    for (size_t co = 0u; co < len; co += c.chunk_b) {
                                        const size_t step = std::min<size_t>(c.chunk_b, len - co);
                                        for (uint32_t j = 0u; j < kK; ++j) s_p[j] = c.src_base[j] + off + co;
                                        for (int r = 0; r < c.rows; ++r) d_p[r] = c.dst_base[r] + off + co;
                                        c.tier->encode_data(static_cast<int>(step), kK, c.rows, c.tbls, s_p, d_p);
                                    }
                                }
                            },
                            &ctx);
                    };

                    auto run_isal_upd = [&](bool need_xor,
                                            unsigned char* old_p,
                                            unsigned char* new_p,
                                            unsigned char* del_p,
                                            unsigned char* const* par_base,
                                            size_t chunk_b) noexcept -> bool {
                        struct UpdCtx {
                            const IsalTier* tier;
                            bool need_xor;
                            unsigned char* tbls;
                            unsigned char* old_p;
                            unsigned char* new_p;
                            unsigned char* del_p;
                            unsigned char* scratch_base;
                            unsigned char* const* par_base;
                            size_t chunk_b;
                            std::atomic<bool> xor_failed{false};
                        } ctx{&it, need_xor, g_tbls, old_p, new_p, del_p, scratch_delta, par_base, chunk_b};

                        isal_pool.dispatch(
                            S,
                            [](void* vctx, uint32_t tid, size_t off, size_t len) {
                                auto& c = *static_cast<UpdCtx*>(vctx);
                                unsigned char* d_p[kR];
                                // R2-P0-13: Never mix offset-addressed and tid-addressed scratch across workers!
                                if (c.chunk_b == 0u) {
                                    unsigned char* dp = c.del_p + off;
                                    if (c.need_xor) {
                                        dp = c.scratch_base + off;
                                        void* xarr[3] = {c.old_p + off, c.new_p + off, dp};
                                        if (c.tier->xor_3way(3, static_cast<int>(len), xarr) != 0) {
                                            c.xor_failed.store(true, std::memory_order_release);
                                            return;
                                        }
                                    }
                                    for (uint32_t r = 0u; r < kR; ++r) d_p[r] = c.par_base[r] + off;
                                    c.tier->encode_update(static_cast<int>(len), kK, kR, 0, c.tbls, dp, d_p);
                                } else {
                                    unsigned char* l1_buf = c.scratch_base + static_cast<size_t>(tid) * 32768u;
                                    for (size_t co = 0u; co < len; co += c.chunk_b) {
                                        const size_t step = std::min<size_t>(c.chunk_b, len - co);
                                        unsigned char* dp = c.del_p + off + co;
                                        if (c.need_xor) {
                                            dp = l1_buf;
                                            void* xarr[3] = {c.old_p + off + co, c.new_p + off + co, dp};
                                            if (c.tier->xor_3way(3, static_cast<int>(step), xarr) != 0) {
                                                c.xor_failed.store(true, std::memory_order_release);
                                                return;
                                            }
                                        }
                                        for (uint32_t r = 0u; r < kR; ++r) d_p[r] = c.par_base[r] + off + co;
                                        c.tier->encode_update(static_cast<int>(step), kK, kR, 0, c.tbls, dp, d_p);
                                    }
                                }
                            },
                            &ctx);
                        return !ctx.xor_failed.load(std::memory_order_acquire) && isal_pool.pin_ok();
                    };

                    // Ring slot cursor skips slot 0 (just touched by ISA-L preflight) for encode, restarts
                    // at slot 0 once after the full-ring parity restore, and advances monotonically across
                    // all decode/update ops and chunk widths while mask_cursor resets per measurement.
                    size_t isal_slot_cursor = (rot > 1u) ? size_t{1u} : size_t{0u};
                    auto measure_isal_chunks = [&](const char* op_name, auto&& single_call) -> bool {
                        {
                            size_t mask_cursor = 0u;
                            for (uint32_t w = 0u; w < cli.warmup; ++w) {
                                const size_t sl = (isal_slot_cursor++) % rot;
                                const size_t seq = mask_cursor++;
                                if (!single_call(sl, seq, 0u)) {
                                    std::fprintf(stderr, "ERROR: ISA-L warmup %s failed (%s)\n", op_name, it.name);
                                    return false;
                                }
                            }
                            std::vector<double> samples;
                            samples.reserve(cli.reps);
                            for (uint32_t rep = 0u; rep < cli.reps; ++rep) {
                                const auto t0 = Clock::now();
                                for (uint32_t ii = 0u; ii < iters_per_rep; ++ii) {
                                    const size_t sl = (isal_slot_cursor++) % rot;
                                    const size_t seq = mask_cursor++;
                                    if (!single_call(sl, seq, 0u)) {
                                        std::fprintf(stderr, "ERROR: ISA-L timed %s failed (%s)\n", op_name, it.name);
                                        return false;
                                    }
                                }
                                const auto t1 = Clock::now();
                                samples.push_back(
                                    std::chrono::duration<double, std::micro>(t1 - t0).count() /
                                    static_cast<double>(iters_per_rep));
                            }
                            const double p50 = median_of(samples);
                            emit_row(all_rows, csv_fp,
                                     ShootoutRow{cmode, nt, S, op_name, "isal_unchunked", it.name, 0u, p50, goodput(p50)});
                        }
                        // (b) L1/L2 chunk sweep {4K, 8K, 16K, 32K}, emit best!
                        double best_us = std::numeric_limits<double>::infinity();
                        size_t best_ch = 0u;
                        for (size_t ch : isal_chunks) {
                            if (ch > S) continue;
                            size_t mask_cursor = 0u;
                            for (uint32_t w = 0u; w < cli.warmup; ++w) {
                                const size_t sl = (isal_slot_cursor++) % rot;
                                const size_t seq = mask_cursor++;
                                if (!single_call(sl, seq, ch)) {
                                    std::fprintf(stderr, "ERROR: ISA-L warmup %s (ch=%zu) failed (%s)\n",
                                                 op_name, ch, it.name);
                                    return false;
                                }
                            }
                            std::vector<double> samples;
                            samples.reserve(cli.reps);
                            for (uint32_t rep = 0u; rep < cli.reps; ++rep) {
                                const auto t0 = Clock::now();
                                for (uint32_t ii = 0u; ii < iters_per_rep; ++ii) {
                                    const size_t sl = (isal_slot_cursor++) % rot;
                                    const size_t seq = mask_cursor++;
                                    if (!single_call(sl, seq, ch)) {
                                        std::fprintf(stderr, "ERROR: ISA-L timed %s (ch=%zu) failed (%s)\n",
                                                     op_name, ch, it.name);
                                        return false;
                                    }
                                }
                                const auto t1 = Clock::now();
                                samples.push_back(
                                    std::chrono::duration<double, std::micro>(t1 - t0).count() /
                                    static_cast<double>(iters_per_rep));
                            }
                            const double p50 = median_of(samples);
                            if (p50 < best_us) {
                                best_us = p50;
                                best_ch = ch;
                            }
                        }
                        if (best_ch != 0u) {
                            emit_row(all_rows, csv_fp,
                                     ShootoutRow{cmode, nt, S, op_name, "isal_best_chunked", it.name, best_ch, best_us,
                                                 goodput(best_us)});
                        }
                        return true;
                    };

                    if (!measure_isal_chunks("encode", [&](size_t sl, size_t, size_t ch) -> bool {
                        unsigned char* d_in[kK];
                        unsigned char* p_out[kR];
                        for (uint32_t d = 0u; d < kK; ++d) d_in[d] = data_slab + (sl * kK + d) * S;
                        for (uint32_t r = 0u; r < kR; ++r) p_out[r] = par_slab + (sl * kR + r) * S;
                        run_isal_coded(kR, g_tbls, d_in, p_out, ch);
                        return true;
                    })) return 1;

                    // Restore valid ISA-L Cauchy parities before decode timings (ends at rot - 1).
                    for (size_t sl = 0u; sl < rot; ++sl) {
                        unsigned char* d_in[kK];
                        unsigned char* p_out[kR];
                        for (uint32_t d = 0u; d < kK; ++d) d_in[d] = data_slab + (sl * kK + d) * S;
                        for (uint32_t r = 0u; r < kR; ++r) p_out[r] = par_slab + (sl * kR + r) * S;
                        it.encode_data(static_cast<int>(S), kK, kR, g_tbls, d_in, p_out);
                    }
                    isal_slot_cursor = 0u;

                    if (!measure_isal_chunks("repair_1loss", [&](size_t sl, size_t, size_t ch) -> bool {
                        uint8_t bmat[kK * kK], inv[kK * kK];
                        alignas(64) uint8_t dec_tbls[kK * 1u * 32u];
                        for (uint32_t i = 0u; i < 9u; ++i) {
                            std::memcpy(&bmat[i * kK], &cauchy_mat[(1u + i) * kK], kK);
                        }
                        std::memcpy(&bmat[9u * kK], &cauchy_mat[kK * kK], kK);
                        if (gf_invert_matrix(bmat, inv, kK) != 0) return false;
                        it.init_tables(kK, 1, &inv[0], dec_tbls);
                        unsigned char* surv[kK];
                        for (uint32_t i = 0u; i < 9u; ++i) surv[i] = data_slab + (sl * kK + 1u + i) * S;
                        surv[9] = par_slab + (sl * kR + 0u) * S;
                        unsigned char* out0[1] = {rec_slab + (sl * kR) * S};
                        run_isal_coded(1, dec_tbls, surv, out0, ch);
                        return true;
                    })) return 1;

                    if (!measure_isal_chunks("decode_6loss", [&](size_t sl, size_t, size_t ch) -> bool {
                        uint8_t bmat[kK * kK], inv[kK * kK], dec_mat[kR * kK];
                        alignas(64) uint8_t dec_tbls[kK * kR * 32u];
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            std::memcpy(&bmat[i * kK], &cauchy_mat[(6u + i) * kK], kK);
                        }
                        for (uint32_t i = 0u; i < 6u; ++i) {
                            std::memcpy(&bmat[(4u + i) * kK], &cauchy_mat[(kK + i) * kK], kK);
                        }
                        if (gf_invert_matrix(bmat, inv, kK) != 0) return false;
                        for (uint32_t e = 0u; e < 6u; ++e) {
                            std::memcpy(&dec_mat[e * kK], &inv[e * kK], kK);
                        }
                        it.init_tables(kK, 6, dec_mat, dec_tbls);
                        unsigned char* surv[kK];
                        unsigned char* outs[6];
                        for (uint32_t i = 0u; i < 4u; ++i) surv[i] = data_slab + (sl * kK + 6u + i) * S;
                        for (uint32_t i = 0u; i < 6u; ++i) surv[4u + i] = par_slab + (sl * kR + i) * S;
                        for (uint32_t e = 0u; e < 6u; ++e) outs[e] = rec_slab + (sl * kR + e) * S;
                        run_isal_coded(6, dec_tbls, surv, outs, ch);
                        return true;
                    })) return 1;

                    if (!measure_isal_chunks("decode_random", [&](size_t sl, size_t seq, size_t ch) -> bool {
                        const RandomPattern16& rp = rnd_pats[seq & 15u];
                        uint8_t bmat[kK * kK], inv[kK * kK], dec_mat[kR * kK];
                        alignas(64) uint8_t dec_tbls[kK * kR * 32u];
                        unsigned char* surv[kK];
                        for (uint32_t i = 0u; i < kK; ++i) {
                            const uint32_t sidx = rp.surv_idx[i];
                            std::memcpy(&bmat[i * kK], &cauchy_mat[sidx * kK], kK);
                            surv[i] = (sidx < kK) ? (data_slab + (sl * kK + sidx) * S)
                                                  : (par_slab + (sl * kR + (sidx - kK)) * S);
                        }
                        if (gf_invert_matrix(bmat, inv, kK) != 0) return false;
                        unsigned char* outs[kR];
                        for (uint32_t e = 0u; e < rp.erased_data_cnt; ++e) {
                            const uint32_t didx = rp.erased_data_idx[e];
                            std::memcpy(&dec_mat[e * kK], &inv[didx * kK], kK);
                            outs[e] = rec_slab + (sl * kR + e) * S;
                        }
                        it.init_tables(kK, static_cast<int>(rp.erased_data_cnt), dec_mat, dec_tbls);
                        run_isal_coded(static_cast<int>(rp.erased_data_cnt), dec_tbls, surv, outs, ch);
                        return true;
                    })) return 1;

                    if (!measure_isal_chunks("update_parity", [&](size_t sl, size_t, size_t ch) -> bool {
                        unsigned char* p_io[kR];
                        for (uint32_t r = 0u; r < kR; ++r) p_io[r] = par_slab + (sl * kR + r) * S;
                        return run_isal_upd(true, data_slab + (sl * kK) * S, new0_slab + sl * S,
                                            del0_slab + sl * S, p_io, ch);
                    })) return 1;

                    if (!measure_isal_chunks("update_parity_delta", [&](size_t sl, size_t, size_t ch) -> bool {
                        unsigned char* p_io[kR];
                        for (uint32_t r = 0u; r < kR; ++r) p_io[r] = par_slab + (sl * kR + r) * S;
                        return run_isal_upd(false, data_slab + (sl * kK) * S, new0_slab + sl * S,
                                            del0_slab + sl * S, p_io, ch);
                    })) return 1;
                }
#endif

                cheetah_free_aligned(scratch_delta);
                cheetah_free_aligned(del0_slab);
                cheetah_free_aligned(new0_slab);
                cheetah_free_aligned(rec_slab);
                cheetah_free_aligned(par_slab);
                cheetah_free_aligned(data_slab);

                // Print live progress summary for this (nt, cmode, S) block
                std::printf("\n--- [10+6 | %s | %uT | S=%zu KiB (rot=%zu) | stripe_10S_GBs = 10*S/p50] ---\n",
                            cmode.c_str(), nt, S / 1024u, rot);
                std::printf("%-20s %-18s %-12s %8s %11s %15s\n",
                            "op", "codec", "isa_tier", "chunk", "p50_us", "stripe_10S_GBs");
                for (const auto& r : all_rows) {
                    if (r.threads == nt && r.cache_mode == cmode && r.shard_bytes == S) {
                        std::printf("%-20s %-18s %-12s %8zu %11.3f %15.4f\n",
                                    r.op.c_str(), r.codec.c_str(), r.isa_tier.c_str(),
                                    r.chunk_bytes, r.p50_us, r.goodput_gbs);
                    }
                }
                std::fflush(stdout);
            }
        }
    }

    if (csv_fp) std::fclose(csv_fp);
    if (all_rows.empty()) {
        std::fprintf(stderr, "ERROR: 10+6 shootout executed zero codec rows!\n");
        return 1;
    }
    std::printf("\nALL 10+6 SHOOTOUT VERIFICATIONS & TIMINGS PASSED.\n");
    return 0;
}

#if CHEETAH_BENCH_HAS_ISAL && (defined(__GNUC__) || defined(__clang__))
#pragma GCC diagnostic pop
#endif
