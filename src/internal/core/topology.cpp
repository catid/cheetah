#include "core/topology.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#if defined(CHEETAH_ENABLE_POOL_DIAG)
# include <mutex>
#endif
#include <new>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>

#if defined(__linux__)
# include <dirent.h>
# include <sched.h>
# include <sys/mman.h>
# if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 35))
#  include <sys/rseq.h>
# endif
# include <unistd.h>
#elif (defined(__unix__) || defined(__APPLE__)) && !defined(__wasm__)
# include <pthread.h>
# if defined(__APPLE__)
#  include <pthread/qos.h>
#  include <sys/sysctl.h>
# endif
# include <unistd.h>
#elif defined(_WIN32)
# ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
# endif
# ifndef NOMINMAX
#  define NOMINMAX
# endif
# include <malloc.h>
# include <process.h>
# include <windows.h>
#endif

namespace cheetah_core {

namespace {

size_t query_runtime_page_size() noexcept;

#if defined(CHEETAH_ENABLE_POOL_DIAG)
struct PoolDiagAtomics {
    std::atomic<uint64_t> dispatch_calls{0u};
    std::atomic<uint64_t> worker_wakeups{0u};
    std::atomic<uint64_t> futex_wakeups{0u};
    std::atomic<uint64_t> evictions{0u};
    std::atomic<uint64_t> ccd0_team_dispatches{0u};
    std::atomic<bool> trace_enabled{false};
};
struct InternalPoolTrace {
    uint32_t active_threads = 0u;
    int caller_cpu = -1;
    uint64_t dispatch_start_ns = 0u;
    uint64_t join_complete_ns = 0u;
    NothrowVec<PoolRankTimestamp> ranks;
};
PoolDiagAtomics g_pool_diag{};
std::atomic<uint64_t> g_pool_trace_lock{0ull};
InternalPoolTrace g_pool_last_trace{};

struct PoolTraceLockGuard {
    PoolTraceLockGuard() noexcept {
        const uint32_t pid = current_process_id();
        const uint64_t claim = (static_cast<uint64_t>(pid) << 1u) | 1ull;
        uint64_t expected = 0ull;
        while (!g_pool_trace_lock.compare_exchange_strong(expected, claim,
                                                          std::memory_order_acq_rel,
                                                          std::memory_order_acquire)) {
            if ((expected & 1ull) != 0ull && static_cast<uint32_t>(expected >> 1u) != pid) {
                continue;  // Fork-recoverable takeover if vanished parent thread held trace lock
            }
            expected = 0ull;
        }
    }
    ~PoolTraceLockGuard() noexcept {
        g_pool_trace_lock.store(0ull, std::memory_order_release);
    }
};
#endif

#if defined(__linux__)

// All callers pin the calling thread, including the owner-only restore.
// Bionic exposes the sched_* API and lacks the pthread_*affinity_np pair.
int set_current_affinity(size_t bytes, const cpu_set_t* set) noexcept {
#if defined(__ANDROID__)
    if (::sched_setaffinity(0, bytes, set) == 0) return 0;
    return errno != 0 ? errno : EIO;
#else
    return pthread_setaffinity_np(pthread_self(), bytes, set);
#endif
}

struct ReusableCpuSet {
    cpu_set_t stack_set{};
    cpu_set_t* dyn_set = nullptr;
    size_t set_bytes = sizeof(cpu_set_t);
    size_t ncpus = static_cast<size_t>(CPU_SETSIZE);

    explicit ReusableCpuSet(int max_cpu) noexcept {
        if (max_cpu >= CPU_SETSIZE) {
            const size_t need = static_cast<size_t>(max_cpu) + 1u;
            dyn_set = CPU_ALLOC(need);
            if (dyn_set) {
                ncpus = need;
                set_bytes = CPU_ALLOC_SIZE(need);
            } else {
                ncpus = 0u;
                set_bytes = 0u;
            }
        }
    }

    ~ReusableCpuSet() noexcept {
        if (dyn_set) {
            CPU_FREE(dyn_set);
        }
    }

    ReusableCpuSet(const ReusableCpuSet&) = delete;
    ReusableCpuSet& operator=(const ReusableCpuSet&) = delete;

    bool valid() const noexcept { return set_bytes > 0u; }

    bool pin_single(int cpu_id, int* err_out = nullptr) noexcept {
        if (err_out) *err_out = 0;
        if (cpu_id < 0 || !valid() || static_cast<size_t>(cpu_id) >= ncpus) {
            if (err_out) *err_out = EINVAL;
            return false;
        }
        cpu_set_t* s = dyn_set ? dyn_set : &stack_set;
        if (dyn_set) {
            CPU_ZERO_S(set_bytes, s);
            CPU_SET_S(static_cast<size_t>(cpu_id), set_bytes, s);
        } else {
            CPU_ZERO(s);
            CPU_SET(cpu_id, s);
        }
        const int rc = set_current_affinity(set_bytes, s);
        if (err_out) *err_out = rc;
        return rc == 0;
    }

    bool pin_many(const std::vector<int>& cpu_ids, int* err_out = nullptr) noexcept {
        if (err_out) *err_out = 0;
        if (!valid() || cpu_ids.empty()) {
            if (err_out) *err_out = EINVAL;
            return false;
        }
        cpu_set_t* s = dyn_set ? dyn_set : &stack_set;
        if (dyn_set) {
            CPU_ZERO_S(set_bytes, s);
        } else {
            CPU_ZERO(s);
        }
        bool any = false;
        for (int c : cpu_ids) {
            if (c < 0 || static_cast<size_t>(c) >= ncpus) {
                if (err_out) *err_out = EINVAL;
                return false;
            }
            if (dyn_set) {
                CPU_SET_S(static_cast<size_t>(c), set_bytes, s);
            } else {
                CPU_SET(c, s);
            }
            any = true;
        }
        if (!any) {
            if (err_out) *err_out = EINVAL;
            return false;
        }
        const int rc = set_current_affinity(set_bytes, s);
        if (err_out) *err_out = rc;
        return rc == 0;
    }
};

int linux_sched_getaffinity_cb(size_t set_sz, cpu_set_t* set, void*) noexcept {
    if (sched_getaffinity(0, set_sz, set) == 0) {
        return 0;
    }
    return (errno != 0) ? errno : EIO;
}

std::optional<std::vector<int>> query_allowed_cpus(int max_cpu_hint) {
    return detail::query_allowed_cpus_with_fn(max_cpu_hint, linux_sched_getaffinity_cb, nullptr);
}

bool read_sysfs_string(const std::string& path, std::string& out) {
    std::ifstream f(path);
    if (!f.is_open()) {
        return false;
    }
    std::getline(f, out);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) {
        out.pop_back();
    }
    return !out.empty();
}

bool parse_signed_int_prefix(const char* p, int& out) noexcept {
    if (!p) return false;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    bool neg = false;
    if (*p == '-') { neg = true; ++p; }
    else if (*p == '+') { ++p; }
    if (*p < '0' || *p > '9') return false;
    uint64_t acc = 0u;
    const uint64_t lim = neg
        ? (static_cast<uint64_t>(std::numeric_limits<int>::max()) + UINT64_C(1))
        : static_cast<uint64_t>(std::numeric_limits<int>::max());
    while (*p >= '0' && *p <= '9') {
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (acc > (lim - d) / UINT64_C(10)) return false;
        acc = acc * UINT64_C(10) + d;
        ++p;
    }
    if (neg) {
        out = (acc == lim) ? std::numeric_limits<int>::min() : -static_cast<int>(acc);
    } else {
        out = static_cast<int>(acc);
    }
    return true;
}

bool read_sysfs_int(const std::string& path, int& out) {
    std::string s;
    if (!read_sysfs_string(path, s)) {
        return false;
    }
    return parse_signed_int_prefix(s.c_str(), out);
}

size_t parse_cache_size_bytes(const std::string& s) {
    if (s.empty()) {
        return 0;
    }
    size_t idx = 0;
    while (idx < s.size() && (s[idx] == ' ' || s[idx] == '\t')) ++idx;
    if (idx >= s.size() || s[idx] < '0' || s[idx] > '9') {
        return 0;
    }
    uint64_t val = 0u;
    while (idx < s.size() && s[idx] >= '0' && s[idx] <= '9') {
        const uint64_t d = static_cast<uint64_t>(s[idx] - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - d) / UINT64_C(10)) {
            return 0;
        }
        val = val * UINT64_C(10) + d;
        ++idx;
    }
    uint64_t mult = 1u;
    if (idx < s.size()) {
        const char u = static_cast<char>(std::toupper(static_cast<unsigned char>(s[idx])));
        if (u == 'K') {
            mult = UINT64_C(1024);
        } else if (u == 'M') {
            mult = UINT64_C(1024) * UINT64_C(1024);
        } else if (u == 'G') {
            mult = UINT64_C(1024) * UINT64_C(1024) * UINT64_C(1024);
        }
    }
    if (val > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / mult) {
        return 0;
    }
    return static_cast<size_t>(val * mult);
}

struct ScopedDir {
    DIR* dir = nullptr;
    explicit ScopedDir(DIR* d) noexcept : dir(d) {}
    ~ScopedDir() noexcept {
        if (dir) {
            closedir(dir);
        }
    }
    ScopedDir(const ScopedDir&) = delete;
    ScopedDir& operator=(const ScopedDir&) = delete;
};

struct ScopedCpuSet {
    cpu_set_t* set = nullptr;
    explicit ScopedCpuSet(cpu_set_t* s) noexcept : set(s) {}
    ~ScopedCpuSet() noexcept {
        if (set) {
            CPU_FREE(set);
        }
    }
    ScopedCpuSet(const ScopedCpuSet&) = delete;
    ScopedCpuSet& operator=(const ScopedCpuSet&) = delete;
};

std::vector<int> list_online_cpus() {
    std::vector<int> cpus;
    ScopedDir dir(opendir("/sys/devices/system/cpu"));
    if (!dir.dir) {
        return cpus;
    }
    while (dirent* ent = readdir(dir.dir)) {
        const char* name = ent->d_name;
        if (std::strncmp(name, "cpu", 3) != 0 || !std::isdigit(static_cast<unsigned char>(name[3]))) {
            continue;
        }
        bool all_digits = true;
        for (const char* p = name + 3; *p != '\0'; ++p) {
            if (!std::isdigit(static_cast<unsigned char>(*p))) {
                all_digits = false;
                break;
            }
        }
        if (!all_digits) {
            continue;
        }
        int cpu = 0;
        if (!parse_signed_int_prefix(name + 3, cpu) || cpu < 0) {
            continue;
        }
        int online = 1;
        if (read_sysfs_int("/sys/devices/system/cpu/" + std::string(name) + "/online", online)) {
            if (online == 0) {
                continue;
            }
        }
        cpus.push_back(cpu);
    }
    std::sort(cpus.begin(), cpus.end());
    return cpus;
}

std::map<int, int> discover_cpu_to_numa(int& num_numa_nodes_out) {
    std::map<int, int> cpu_numa;
    int count = 0;
    ScopedDir dir(opendir("/sys/devices/system/node"));
    if (!dir.dir) {
        num_numa_nodes_out = 1;
        return cpu_numa;
    }
    while (dirent* ent = readdir(dir.dir)) {
        const char* name = ent->d_name;
        if (std::strncmp(name, "node", 4) != 0 || !std::isdigit(static_cast<unsigned char>(name[4]))) {
            continue;
        }
        bool all_digits = true;
        for (const char* p = name + 4; *p != '\0'; ++p) {
            if (!std::isdigit(static_cast<unsigned char>(*p))) {
                all_digits = false;
                break;
            }
        }
        if (!all_digits) {
            continue;
        }
        int node_id = 0;
        if (!parse_signed_int_prefix(name + 4, node_id) || node_id < 0) {
            continue;
        }
        std::string cpulist;
        if (read_sysfs_string("/sys/devices/system/node/" + std::string(name) + "/cpulist", cpulist)) {
            ++count;
            for (int c : parse_cpu_list(cpulist.c_str())) {
                cpu_numa[c] = node_id;
            }
        }
    }
    num_numa_nodes_out = (count > 0) ? count : 1;
    return cpu_numa;
}

#endif  // defined(__linux__)

#if defined(__APPLE__)
size_t read_apple_sysctl_size(const char* name) noexcept {
    uint64_t v64 = 0u;
    size_t sz = sizeof(v64);
    if (::sysctlbyname(name, &v64, &sz, nullptr, 0) == 0) {
        if (sz == sizeof(uint64_t)) {
            return static_cast<size_t>(v64);
        }
        if (sz == sizeof(uint32_t)) {
            uint32_t v32 = 0u;
            std::memcpy(&v32, &v64, sizeof(v32));
            return static_cast<size_t>(v32);
        }
    }
    return 0u;
}

bool read_apple_sysctl_string(const char* name, char* buf, size_t cap) noexcept {
    if (!buf || cap == 0u) return false;
    size_t sz = cap;
    if (::sysctlbyname(name, buf, &sz, nullptr, 0) != 0 || sz == 0u) {
        buf[0] = '\0';
        return false;
    }
    buf[cap - 1u] = '\0';
    return true;
}
#endif

HardwareTopology make_fallback_topology() {
    HardwareTopology topo{};
#if defined(__wasm__)
    const unsigned hc = 1u;
#else
    const unsigned hc = std::max(1u, std::thread::hardware_concurrency());
#endif
    topo.num_logical_cpus = static_cast<int>(hc);
    topo.num_physical_cores = static_cast<int>(hc);
    topo.num_ccds = 1;
    topo.num_numa_nodes = 1;
    topo.smt_enabled = false;
    topo.caches.cache_line_bytes = kCacheLineBytes;

#if defined(__APPLE__)
    const size_t line_sz = read_apple_sysctl_size("hw.cachelinesize");
    if (line_sz >= 32u && line_sz <= 256u) {
        topo.caches.cache_line_bytes = line_sz;
    }
    const size_t phys_cpus = read_apple_sysctl_size("hw.physicalcpu");
    const size_t log_cpus = read_apple_sysctl_size("hw.logicalcpu");
    if (log_cpus >= 1u) {
        topo.num_logical_cpus = static_cast<int>(log_cpus);
    }
    if (phys_cpus >= 1u && static_cast<int>(phys_cpus) <= topo.num_logical_cpus) {
        topo.num_physical_cores = static_cast<int>(phys_cpus);
    } else {
        topo.num_physical_cores = topo.num_logical_cpus;
    }

    const size_t nlevels = read_apple_sysctl_size("hw.nperflevels");
    size_t fast_phys = 0u;
    size_t fast_total_l2 = 0u;
    if (nlevels >= 1u && nlevels <= 8u) {
        for (size_t lvl = 0u; lvl < nlevels; ++lvl) {
            char key[64]{};
            char lvl_name[32]{};
            std::snprintf(key, sizeof(key), "hw.perflevel%zu.name", lvl);
            const bool got_name = read_apple_sysctl_string(key, lvl_name, sizeof(lvl_name));
            const bool is_eff = got_name && std::strstr(lvl_name, "Efficiency") != nullptr;

            std::snprintf(key, sizeof(key), "hw.perflevel%zu.physicalcpu", lvl);
            const size_t lvl_phys = read_apple_sysctl_size(key);
            std::snprintf(key, sizeof(key), "hw.perflevel%zu.cpusperl2", lvl);
            const size_t lvl_perl2 = std::max<size_t>(1u, read_apple_sysctl_size(key));
            std::snprintf(key, sizeof(key), "hw.perflevel%zu.l2cachesize", lvl);
            const size_t lvl_l2 = read_apple_sysctl_size(key);

            if (lvl == 0u) {
                std::snprintf(key, sizeof(key), "hw.perflevel%zu.l1dcachesize", lvl);
                topo.caches.l1d_bytes = read_apple_sysctl_size(key);
                std::snprintf(key, sizeof(key), "hw.perflevel%zu.l1icachesize", lvl);
                topo.caches.l1i_bytes = read_apple_sysctl_size(key);
                if (lvl_l2 > 0u) {
                    topo.caches.l2_bytes = lvl_l2 / lvl_perl2;
                }
            }
            if (!is_eff && lvl_phys > 0u) {
                fast_phys += lvl_phys;
                if (lvl_l2 > 0u) {
                    const size_t clusters = (lvl_phys + lvl_perl2 - 1u) / lvl_perl2;
                    fast_total_l2 += clusters * lvl_l2;
                }
            }
        }
    }
    if (topo.caches.l1d_bytes == 0u) {
        topo.caches.l1d_bytes = read_apple_sysctl_size("hw.l1dcachesize");
    }
    if (topo.caches.l1i_bytes == 0u) {
        topo.caches.l1i_bytes = read_apple_sysctl_size("hw.l1icachesize");
    }
    if (topo.caches.l2_bytes == 0u) {
        topo.caches.l2_bytes = read_apple_sysctl_size("hw.l2cachesize");
    }
    const size_t hw_l3 = read_apple_sysctl_size("hw.l3cachesize");
    if (hw_l3 > 0u) {
        topo.caches.l3_bytes_per_ccd = hw_l3;
    } else if (fast_total_l2 > 0u) {
        topo.caches.l3_bytes_per_ccd = fast_total_l2;
    }
    if (fast_phys > 0u && fast_phys < static_cast<size_t>(topo.num_physical_cores)) {
        topo.num_fast_cores = static_cast<int>(fast_phys);
    }
#endif

    CcdDomain ccd{};
    ccd.ccd_id = 0;
    ccd.l3_bytes = topo.caches.l3_bytes_per_ccd;
    const int phys = std::max(1, topo.num_physical_cores);
    const int logc = std::max(phys, topo.num_logical_cpus);
    topo.smt_enabled = (logc > phys);
    for (int c = 0; c < phys; ++c) {
        PhysicalCoreInfo core{};
        core.physical_core_id = c;
        core.ccd_id = 0;
        core.numa_node = 0;
        core.primary_cpu = c;
        core.smt_sibling_cpu = -1;
        for (int sib = phys + c; sib < logc; sib += phys) {
            if (core.smt_sibling_cpu < 0) core.smt_sibling_cpu = sib;
            core.smt_sibling_cpus.push_back(sib);
            ccd.smt_cpus.push_back(sib);
        }
        topo.cores.push_back(std::move(core));
        ccd.physical_core_indices.push_back(c);
        ccd.primary_cpus.push_back(c);
    }
    ccd.all_cpus = ccd.primary_cpus;
    ccd.all_cpus.insert(ccd.all_cpus.end(), ccd.smt_cpus.begin(), ccd.smt_cpus.end());
    topo.ccds.push_back(std::move(ccd));
    return topo;
}

#if defined(__linux__)
#if defined(__aarch64__) || defined(__arm__)
int count_fast_cores(const std::vector<PhysicalCoreInfo>& cores) noexcept {
    if (cores.empty()) return 0;
    const auto slow = std::min_element(cores.begin(), cores.end(), [](const auto& a, const auto& b) {
        return a.cpu_capacity < b.cpu_capacity;
    });
    if (slow->cpu_capacity <= 0) return 0;
    return static_cast<int>(std::count_if(cores.begin(), cores.end(), [&](const auto& c) {
        return c.cpu_capacity > slow->cpu_capacity;
    }));
}
#endif

HardwareTopology discover_topology_for_cpus(const std::vector<int>& cpus) {
    if (cpus.empty()) {
        return detail::make_single_thread_fallback_topology();
    }
    HardwareTopology topo{};
    topo.num_logical_cpus = static_cast<int>(cpus.size());
    const auto cpu_numa = discover_cpu_to_numa(topo.num_numa_nodes);

    std::map<int, std::string> cpu_l3_key;
    std::map<std::string, size_t> l3_key_size;
    std::map<std::string, size_t> l2_cluster_size;
    std::map<std::string, std::vector<int>> l3_groups;

    for (int c : cpus) {
        const std::string cache_root = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cache";
        ScopedDir cdir(opendir(cache_root.c_str()));
        if (!cdir.dir) {
            continue;
        }
        while (dirent* ent = readdir(cdir.dir)) {
            if (std::strncmp(ent->d_name, "index", 5) != 0) {
                continue;
            }
            const std::string idx_dir = cache_root + "/" + ent->d_name;
            int level = 0;
            std::string type;
            std::string size_str;
            if (!read_sysfs_int(idx_dir + "/level", level) ||
                !read_sysfs_string(idx_dir + "/type", type) ||
                !read_sysfs_string(idx_dir + "/size", size_str)) {
                continue;
            }
            const size_t bytes = parse_cache_size_bytes(size_str);
            int line_sz = 0;
            if (read_sysfs_int(idx_dir + "/coherency_line_size", line_sz) && line_sz > 0) {
                topo.caches.cache_line_bytes = static_cast<size_t>(line_sz);
            }
            if (level == 1 && type == "Data" && topo.caches.l1d_bytes == 0) {
                topo.caches.l1d_bytes = bytes;
            } else if (level == 1 && type == "Instruction" && topo.caches.l1i_bytes == 0) {
                topo.caches.l1i_bytes = bytes;
            } else if (level == 2) {
                if (topo.caches.l2_bytes == 0) {
                    topo.caches.l2_bytes = bytes;
                }
                std::string l2_scl;
                if (bytes > 0u && read_sysfs_string(idx_dir + "/shared_cpu_list", l2_scl)) {
                    l2_cluster_size[l2_scl] = std::max(l2_cluster_size[l2_scl], bytes);
                }
            } else if (level == 3) {
                if (topo.caches.l3_bytes_per_ccd == 0) {
                    topo.caches.l3_bytes_per_ccd = bytes;
                }
                std::string scl;
                if (read_sysfs_string(idx_dir + "/shared_cpu_list", scl)) {
                    cpu_l3_key[c] = scl;
                    l3_key_size[scl] = bytes;
                    l3_groups[scl].push_back(c);
                }
            }
        }
    }

#if defined(__aarch64__) || defined(__arm__)
    // Some Android sandboxes restrict cache sysfs. Leave unknown sizes at
    // zero when libc also has no information, rather than guessing a model.
# if defined(_SC_LEVEL1_DCACHE_SIZE)
    if (!topo.caches.l1d_bytes) {
        const long bytes = ::sysconf(_SC_LEVEL1_DCACHE_SIZE);
        if (bytes > 0) topo.caches.l1d_bytes = static_cast<size_t>(bytes);
    }
# endif
# if defined(_SC_LEVEL2_CACHE_SIZE)
    if (!topo.caches.l2_bytes) {
        const long bytes = ::sysconf(_SC_LEVEL2_CACHE_SIZE);
        if (bytes > 0) topo.caches.l2_bytes = static_cast<size_t>(bytes);
    }
# endif
#endif

    std::vector<std::pair<int, std::string>> sorted_l3;
    for (auto& [key, members] : l3_groups) {
        std::sort(members.begin(), members.end());
        sorted_l3.emplace_back(members.front(), key);
    }
    std::sort(sorted_l3.begin(), sorted_l3.end());

    std::map<std::string, int> l3_key_to_ccd;
    if (sorted_l3.empty()) {
        if (topo.caches.l3_bytes_per_ccd == 0u && !l2_cluster_size.empty()) {
            size_t total_l2 = 0u;
            for (const auto& kv : l2_cluster_size) {
                total_l2 += kv.second;
            }
            topo.caches.l3_bytes_per_ccd = total_l2;
        }
        topo.num_ccds = 1;
        CcdDomain ccd{};
        ccd.ccd_id = 0;
        ccd.l3_bytes = topo.caches.l3_bytes_per_ccd;
        topo.ccds.push_back(std::move(ccd));
    } else {
        topo.num_ccds = static_cast<int>(sorted_l3.size());
        topo.ccds.resize(static_cast<size_t>(topo.num_ccds));
        for (int i = 0; i < topo.num_ccds; ++i) {
            const std::string& key = sorted_l3[static_cast<size_t>(i)].second;
            l3_key_to_ccd[key] = i;
            topo.ccds[static_cast<size_t>(i)].ccd_id = i;
            topo.ccds[static_cast<size_t>(i)].l3_bytes = l3_key_size[key];
        }
    }

    using CoreKey = std::tuple<int, int, std::vector<int>>;
    std::map<CoreKey, std::vector<int>> core_groups;
    for (int c : cpus) {
        const std::string tdir = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology";
        int pkg = 0;
        int cid = c;
        read_sysfs_int(tdir + "/physical_package_id", pkg);
        read_sysfs_int(tdir + "/core_id", cid);
        std::string sib_str;
        std::vector<int> sibs;
        if (read_sysfs_string(tdir + "/thread_siblings_list", sib_str)) {
            sibs = parse_cpu_list(sib_str.c_str());
        } else {
            sibs.push_back(c);
        }
        core_groups[CoreKey{pkg, cid, sibs}].push_back(c);
    }

    std::vector<PhysicalCoreInfo> cores;
    cores.reserve(core_groups.size());
    for (auto& [key, members] : core_groups) {
        std::sort(members.begin(), members.end());
        PhysicalCoreInfo info{};
        info.physical_core_id = std::get<1>(key);
        info.primary_cpu = members[0];
        info.smt_sibling_cpu = (members.size() >= 2) ? members[1] : -1;
        if (members.size() >= 2) {
            info.smt_sibling_cpus.assign(members.begin() + 1, members.end());
            topo.smt_enabled = true;
        }
        auto it_numa = cpu_numa.find(info.primary_cpu);
        info.numa_node = (it_numa != cpu_numa.end()) ? it_numa->second : 0;
        auto it_l3 = cpu_l3_key.find(info.primary_cpu);
        if (it_l3 != cpu_l3_key.end()) {
            info.ccd_id = l3_key_to_ccd[it_l3->second];
        } else {
            info.ccd_id = 0;
        }
#if defined(__aarch64__) || defined(__arm__)
        read_sysfs_int("/sys/devices/system/cpu/cpu" + std::to_string(info.primary_cpu) +
                       "/cpu_capacity", info.cpu_capacity);
#endif
        cores.push_back(info);
    }

#if defined(__aarch64__) || defined(__arm__)
    // Use scheduler capacity only when all CPUs report it. Homogeneous Pi
    // and server cores keep their established CPU order.
    if (std::any_of(cores.begin(), cores.end(), [](const auto& c) { return c.cpu_capacity <= 0; })) {
        for (auto& c : cores) c.cpu_capacity = 0;
    }
    topo.num_fast_cores = count_fast_cores(cores);
#endif
    std::sort(cores.begin(), cores.end(), [](const PhysicalCoreInfo& a, const PhysicalCoreInfo& b) {
        if (a.ccd_id != b.ccd_id) return a.ccd_id < b.ccd_id;
#if defined(__aarch64__) || defined(__arm__)
        if (a.cpu_capacity != b.cpu_capacity) return a.cpu_capacity > b.cpu_capacity;
#endif
        return a.primary_cpu < b.primary_cpu;
    });

    topo.cores = std::move(cores);
    topo.num_physical_cores = static_cast<int>(topo.cores.size());

    for (size_t i = 0; i < topo.cores.size(); ++i) {
        const auto& core = topo.cores[i];
        auto& ccd = topo.ccds[static_cast<size_t>(core.ccd_id)];
        ccd.numa_node = core.numa_node;
        ccd.physical_core_indices.push_back(static_cast<int>(i));
        ccd.primary_cpus.push_back(core.primary_cpu);
        for (int sib : core.smt_sibling_cpus) {
            ccd.smt_cpus.push_back(sib);
        }
    }
    for (auto& ccd : topo.ccds) {
        ccd.all_cpus = ccd.primary_cpus;
        ccd.all_cpus.insert(ccd.all_cpus.end(), ccd.smt_cpus.begin(), ccd.smt_cpus.end());
    }
    return topo;
}
#endif  // defined(__linux__)

// Portable frequency-exact ~1.5 ms spin-hold deadline helper for worker_loop.
// Uses steady_clock (Linux vDSO CLOCK_MONOTONIC / macOS mach_absolute_time / Win32 QPC —
// zero kernel syscalls) so idle spinning stays strictly below Linux EEVDF's 3 ms base slice
// on every CPU regardless of TSC frequency, while keeping back-to-back dispatches hot.
inline uint64_t read_spin_clock_ns() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}
inline uint64_t spin_hold_window_ns() noexcept {
    return 1500000ULL;  // Exact 1.5 ms in nanoseconds
}

inline uint64_t waiter_spin_window_ns() noexcept {
    return 150000ULL;   // Exact 150 us frequency-independent barrier/join spin deadline
}

#if !defined(_WIN32)
void cheetah_atfork_prepare_pid_fallback() noexcept {
    // 100% lock-free, 0-mutex prepare hook (CH-R8-P1-01):
    // On Linux 4.14+ (MADV_WIPEONFORK active): immediate 1-cycle no-op (0 syscalls).
    // On non-Linux / pre-4.14 PID fallback: ensures g_fork_epoch_pid reflects the forking
    // parent PID P BEFORE clone() (even if P was an untouched skipped-callback child).
    // Because P stays alive during clone(), pid(child) != pid(P) ALWAYS, preventing recycled
    // ancestor PIDs from ever matching inherited g_fork_epoch_pid!
    if (detail::g_wipe_marker.load(std::memory_order_acquire) != nullptr) {
        return;
    }
    (void)detail::sync_fork_epoch_for_pid(
        detail::g_fork_epoch_pid, detail::g_fork_epoch, current_process_id(), 50u);
}

void cheetah_atfork_child() noexcept {
    // 100% lock-free, async-signal-safe, and idempotent (CH-P1-01/02, CH-R6-P1-01, CH-R7-P1-01):
    // ONLY the first claimant in this child advances g_fork_epoch:
    //  - With Linux MADV_WIPEONFORK: ONLY the successful 0u -> 2u CAS advances g_fork_epoch
    //    (if an earlier-registered child atfork callback already rearmed marker to 1u, do NOT
    //    double-bump or invalidate live child-owned pools!).
    //  - Without MADV_WIPEONFORK (PID fallback): sync_fork_epoch_for_pid() advances g_fork_epoch
    //    at most once per child PID via 2-phase (pid << 1) | 1 -> epoch++ -> (pid << 1).
    if (std::atomic<uint32_t>* marker = detail::g_wipe_marker.load(std::memory_order_acquire)) {
        uint32_t expected = detail::kWipeMarkerWiped;
        if (marker->compare_exchange_strong(expected, detail::kWipeMarkerRearming,
                                            std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
            detail::g_fork_epoch.fetch_add(1ull, std::memory_order_seq_cst);
            marker->store(detail::kWipeMarkerArmed, std::memory_order_release);
        }
    } else {
        (void)detail::sync_fork_epoch_for_pid(
            detail::g_fork_epoch_pid, detail::g_fork_epoch, current_process_id(), 50u);
    }
    detail::g_atfork_state.store(detail::kAtforkRegistered, std::memory_order_release);
}
#endif

}  // namespace

uint32_t current_process_id() noexcept {
#if defined(_WIN32)
    return static_cast<uint32_t>(::_getpid());
#elif defined(__wasm__)
    return 1u;
#else
    return static_cast<uint32_t>(::getpid());
#endif
}

namespace detail {

// Constant-initialized .data/.bss fork-epoch, atfork registry & MADV_WIPEONFORK marker (ZERO .init_array, ZERO locks).
constinit std::atomic<uint64_t> g_fork_epoch{1ull};
constinit std::atomic<uint64_t> g_atfork_state{0ull};
constinit std::atomic<uint64_t> g_fork_epoch_pid{0ull};
constinit std::atomic<std::atomic<uint32_t>*> g_wipe_marker{nullptr};
constinit std::atomic<uint32_t> g_cached_online_cpus{0u};

bool sync_fork_epoch_for_pid(std::atomic<uint64_t>& epoch_pid_state,
                             std::atomic<uint64_t>& fork_epoch,
                             uint32_t cur_pid,
                             uint64_t wait_limit_ms) noexcept {
    if (cur_pid == 0u) {
        return false;
    }
    const uint64_t target_done = static_cast<uint64_t>(cur_pid) << 1u;
    const uint64_t target_busy = target_done | 1ull;
    uint64_t cur = epoch_pid_state.load(std::memory_order_acquire);
    if (cur == target_done) {
        return true;
    }
    bool wait_started = false;
    std::chrono::steady_clock::time_point wait_start{};
    uint32_t wait_iters = 0u;
    const auto wait_limit = std::chrono::milliseconds(wait_limit_ms);
    while (cur != target_done) {
        if (cur != target_busy) {
            if (epoch_pid_state.compare_exchange_strong(cur, target_busy,
                                                        std::memory_order_acq_rel,
                                                        std::memory_order_acquire)) {
                if (cur != 0ull) {
                    fork_epoch.fetch_add(1ull, std::memory_order_seq_cst);
                }
                epoch_pid_state.store(target_done, std::memory_order_release);
                return true;
            }
            continue;
        }
        const auto now = std::chrono::steady_clock::now();
        if (!wait_started) {
            wait_start = now;
            wait_started = true;
        } else if (now - wait_start >= wait_limit) {
            return false;
        }
        if (wait_iters < 64u) {
            ++wait_iters;
            cpu_relax();
        } else {
            #if defined(__wasm__)
            cpu_relax();
#else
            std::this_thread::yield();
#endif
        }
        cur = epoch_pid_state.load(std::memory_order_acquire);
    }
    return true;
}

bool rearm_wipe_marker(std::atomic<uint32_t>* marker, uint64_t wait_limit_ms) noexcept {
    if (!marker) {
        return true;
    }
    uint32_t cur = marker->load(std::memory_order_acquire);
    if (cur == kWipeMarkerArmed) {
        return true;
    }
    bool wait_started = false;
    std::chrono::steady_clock::time_point wait_start{};
    uint32_t wait_iters = 0u;
    const auto wait_limit = std::chrono::milliseconds(wait_limit_ms);
    while (cur != kWipeMarkerArmed) {
        if (cur == kWipeMarkerWiped) {
            uint32_t expected = kWipeMarkerWiped;
            if (marker->compare_exchange_strong(expected, kWipeMarkerRearming,
                                                std::memory_order_acq_rel,
                                                std::memory_order_acquire)) {
                g_fork_epoch.fetch_add(1ull, std::memory_order_seq_cst);
                marker->store(kWipeMarkerArmed, std::memory_order_release);
                return true;
            }
            cur = expected;
            continue;
        }
        const auto now = std::chrono::steady_clock::now();
        if (!wait_started) {
            wait_start = now;
            wait_started = true;
        } else if (now - wait_start >= wait_limit) {
            return false;
        }
        if (wait_iters < 64u) {
            ++wait_iters;
            cpu_relax();
        } else {
            #if defined(__wasm__)
            cpu_relax();
#else
            std::this_thread::yield();
#endif
        }
        cur = marker->load(std::memory_order_acquire);
    }
    return true;
}

bool ensure_fork_tracking_registered_with_state(
    std::atomic<uint64_t>& state,
    uint32_t cur_pid,
    uint64_t cur_epoch,
    ForkAtforkRegisterFn register_fn,
    void* user,
    uint64_t wait_limit_ms) noexcept {
    if (state.load(std::memory_order_acquire) == kAtforkRegistered) {
        return true;
    }
    if (!register_fn) {
        return false;
    }
    const uint64_t my_claim =
        (static_cast<uint64_t>(cur_pid) << 32u) | ((cur_epoch & 0x3FFFFFFFull) << 2u) | 1ull;
    uint64_t expected = 0ull;
    bool wait_started = false;
    std::chrono::steady_clock::time_point wait_start{};
    uint32_t wait_iters = 0u;
    const auto claim_wait_limit = std::chrono::milliseconds(wait_limit_ms);
    while (!state.compare_exchange_strong(expected, my_claim,
                                          std::memory_order_acq_rel,
                                          std::memory_order_acquire)) {
        if (expected == kAtforkRegistered) {
            return true;
        }
        if (expected == 0ull) {
            continue;
        }
        // Fork-recoverable: if a forked child inherited an in-progress claim from a parent thread
        // whose pthread_atfork() had NOT completed prior to fork(), take over registration.
        if ((expected & 3ull) == 1ull && expected != my_claim) {
            continue;
        }
        // Bounded contention wait on same-(PID, fork_epoch) claim (or unexpected state) so an
        // abandoned claim across PID reuse cannot spin forever (CH-P1-02).
        const auto now = std::chrono::steady_clock::now();
        if (!wait_started) {
            wait_start = now;
            wait_started = true;
        } else if (now - wait_start >= claim_wait_limit) {
            return false;
        }
        if (wait_iters < 64u) {
            ++wait_iters;
            cpu_relax();
        } else {
            #if defined(__wasm__)
            cpu_relax();
#else
            std::this_thread::yield();
#endif
        }
        expected = 0ull;
    }
    if (register_fn(user) == 0) {
        state.store(kAtforkRegistered, std::memory_order_release);
        return true;
    }
    state.store(0ull, std::memory_order_release);
    return false;
}

bool ensure_fork_tracking_registered_slow() noexcept {
#if defined(_WIN32)
    return true;
#else
    if (g_atfork_state.load(std::memory_order_acquire) == kAtforkRegistered) {
        if (std::atomic<uint32_t>* marker = g_wipe_marker.load(std::memory_order_acquire)) {
            return rearm_wipe_marker(marker, 50u);
        }
        return sync_fork_epoch_for_pid(g_fork_epoch_pid, g_fork_epoch, current_process_id(), 50u);
    }
    auto register_posix = [](void*) noexcept -> int {
#if defined(__linux__) && defined(MADV_WIPEONFORK)
        // Map a single kernel-enforced MADV_WIPEONFORK marker page BEFORE pthread_atfork()
        // and BEFORE publishing kAtforkRegistered. On madvise failure, munmap immediately and
        // fall back cleanly to g_wipe_marker == nullptr (PID+epoch check).
        if (g_wipe_marker.load(std::memory_order_acquire) == nullptr) {
            const size_t page_bytes = query_runtime_page_size();
            void* page = ::mmap(nullptr, page_bytes, PROT_READ | PROT_WRITE,
                                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (page != MAP_FAILED) {
                if (::madvise(page, page_bytes, MADV_WIPEONFORK) == 0) {
                    auto* m = new (page) std::atomic<uint32_t>(kWipeMarkerArmed);
                    std::atomic<uint32_t>* expected = nullptr;
                    if (!g_wipe_marker.compare_exchange_strong(expected, m,
                                                               std::memory_order_acq_rel,
                                                               std::memory_order_acquire)) {
                        ::munmap(page, page_bytes);
                    }
                } else {
                    ::munmap(page, page_bytes);
                }
            }
        }
#endif
#if defined(__wasm__)
        (void)&cheetah_atfork_prepare_pid_fallback;
        (void)&cheetah_atfork_child;
        return 0;
#else
        return ::pthread_atfork(&cheetah_atfork_prepare_pid_fallback, nullptr, &cheetah_atfork_child);
#endif
    };
    if (!ensure_fork_tracking_registered_with_state(
            g_atfork_state, current_process_id(), current_fork_epoch(),
            register_posix, nullptr, 50u)) {
        return false;
    }
    if (std::atomic<uint32_t>* marker = g_wipe_marker.load(std::memory_order_acquire)) {
        return rearm_wipe_marker(marker, 50u);
    }
    return sync_fork_epoch_for_pid(g_fork_epoch_pid, g_fork_epoch, current_process_id(), 50u);
#endif
}

}  // namespace detail

std::vector<int> parse_cpu_list(const char* text) {
    std::vector<int> out;
    if (!text) {
        return out;
    }
    auto parse_nonneg_int = [](const char*& cur, int& val_out) noexcept -> bool {
        if (*cur < '0' || *cur > '9') {
            return false;
        }
        uint64_t acc = 0u;
        while (*cur >= '0' && *cur <= '9') {
            const uint64_t d = static_cast<uint64_t>(*cur - '0');
            if (acc > (static_cast<uint64_t>(std::numeric_limits<int>::max()) - d) / UINT64_C(10)) {
                return false;
            }
            acc = acc * UINT64_C(10) + d;
            ++cur;
        }
        val_out = static_cast<int>(acc);
        return true;
    };
    const char* p = text;
    while (*p != '\0') {
        while (*p != '\0' && (std::isspace(static_cast<unsigned char>(*p)) || *p == ',')) {
            ++p;
        }
        if (*p == '\0') {
            break;
        }
        int lo = 0;
        if (!parse_nonneg_int(p, lo)) {
            break;
        }
        if (*p == '-') {
            ++p;
            int hi = 0;
            if (!parse_nonneg_int(p, hi) || hi < lo || (hi - lo) > 65536) {
                break;
            }
            for (int64_t c = static_cast<int64_t>(lo); c <= static_cast<int64_t>(hi); ++c) {
                out.push_back(static_cast<int>(c));
            }
        } else {
            out.push_back(lo);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

namespace detail {

#if defined(__linux__)
std::optional<std::vector<int>> query_allowed_cpus_with_fn(
    int max_cpu_hint, AffinityQueryFn fn, void* user) {
    if (!fn) {
        return std::nullopt;
    }
    constexpr size_t kMaxCpus = size_t{1u} << 20u;  // Up to 1,048,576 CPUs (128 KiB mask)
    size_t ncpus = static_cast<size_t>(CPU_SETSIZE);
    if (max_cpu_hint >= 0) {
        const size_t hint_cpus = static_cast<size_t>(max_cpu_hint) + 1u;
        while (ncpus < hint_cpus && ncpus <= (kMaxCpus / 2u)) {
            ncpus *= 2u;
        }
        if (ncpus < hint_cpus) {
            ncpus = std::min<size_t>(hint_cpus, kMaxCpus);
        }
    }
    while (ncpus <= kMaxCpus) {
        ScopedCpuSet set(CPU_ALLOC(ncpus));
        if (!set.set) {
            return std::nullopt;
        }
        const size_t set_sz = CPU_ALLOC_SIZE(ncpus);
        CPU_ZERO_S(set_sz, set.set);
        const int err = fn(set_sz, set.set, user);
        if (err == 0) {
            std::vector<int> allowed;
            for (size_t c = 0u; c < ncpus; ++c) {
                if (CPU_ISSET_S(c, set_sz, set.set)) {
                    allowed.push_back(static_cast<int>(c));
                }
            }
            if (allowed.empty()) {
                return std::nullopt;
            }
            return allowed;
        }
        if (err != EINVAL || ncpus > (kMaxCpus / 2u)) {
            return std::nullopt;
        }
        ncpus *= 2u;
    }
    return std::nullopt;
}
#endif

HardwareTopology make_single_thread_fallback_topology(const CacheSummary* caches) {
    HardwareTopology topo{};
    topo.num_logical_cpus = 1;
    topo.num_physical_cores = 1;
    topo.num_ccds = 1;
    topo.num_numa_nodes = 1;
    topo.smt_enabled = false;
    if (caches) {
        topo.caches = *caches;
    } else {
        topo.caches.cache_line_bytes = 64;
    }
    const int cur = current_cpu_id();
    const int cpu = (cur >= 0) ? cur : 0;
    PhysicalCoreInfo core{};
    core.physical_core_id = cpu;
    core.ccd_id = 0;
    core.numa_node = 0;
    core.primary_cpu = cpu;
    core.smt_sibling_cpu = -1;
    topo.cores.push_back(core);

    CcdDomain ccd{};
    ccd.ccd_id = 0;
    ccd.numa_node = 0;
    ccd.l3_bytes = topo.caches.l3_bytes_per_ccd;
    ccd.physical_core_indices.push_back(0);
    ccd.primary_cpus.push_back(cpu);
    ccd.all_cpus.push_back(cpu);
    topo.ccds.push_back(std::move(ccd));
    return topo;
}

HardwareTopology filter_topology_with_optional_affinity(
    const HardwareTopology& base,
    const std::optional<std::vector<int>>& allowed_opt) {
    // BUG-05: Never silently broaden to all CPUs on affinity query failure!
    // Fall back safely to 1-thread unpinned execution, honoring kernel cpuset limits.
    if (!allowed_opt.has_value() || allowed_opt->empty()) {
        return make_single_thread_fallback_topology(&base.caches);
    }
    const std::vector<int>& allowed = *allowed_opt;
    auto is_allowed = [&](int cpu) -> bool {
        return std::binary_search(allowed.begin(), allowed.end(), cpu);
    };

    HardwareTopology out{};
    out.caches = base.caches;
    out.num_numa_nodes = base.num_numa_nodes;
    out.num_fast_cores = base.num_fast_cores;

    std::map<int, int> old_to_new_ccd;
    int total_logical = 0;
    for (const auto& core : base.cores) {
        std::vector<int> members;
        if (is_allowed(core.primary_cpu)) members.push_back(core.primary_cpu);
        for (int sib : core.smt_sibling_cpus) {
            if (is_allowed(sib)) members.push_back(sib);
        }
        if (members.empty()) continue;

        auto [it, inserted] = old_to_new_ccd.emplace(core.ccd_id, static_cast<int>(out.ccds.size()));
        if (inserted) {
            CcdDomain ccd{};
            ccd.ccd_id = it->second;
            ccd.numa_node = core.numa_node;
            if (core.ccd_id >= 0 && static_cast<size_t>(core.ccd_id) < base.ccds.size()) {
                ccd.l3_bytes = base.ccds[static_cast<size_t>(core.ccd_id)].l3_bytes;
            } else {
                ccd.l3_bytes = base.caches.l3_bytes_per_ccd;
            }
            out.ccds.push_back(std::move(ccd));
        }

        PhysicalCoreInfo info{};
        info.physical_core_id = core.physical_core_id;
#if defined(__linux__) && (defined(__aarch64__) || defined(__arm__))
        info.cpu_capacity = core.cpu_capacity;
#endif
        info.ccd_id = it->second;
        info.numa_node = core.numa_node;
        info.primary_cpu = members[0];
        info.smt_sibling_cpu = (members.size() >= 2) ? members[1] : -1;
        if (members.size() >= 2) {
            info.smt_sibling_cpus.assign(members.begin() + 1, members.end());
            out.smt_enabled = true;
        }
        const int new_core_idx = static_cast<int>(out.cores.size());
        out.cores.push_back(info);

        auto& ccd = out.ccds[static_cast<size_t>(info.ccd_id)];
        ccd.physical_core_indices.push_back(new_core_idx);
        ccd.primary_cpus.push_back(info.primary_cpu);
        for (int sib : info.smt_sibling_cpus) {
            ccd.smt_cpus.push_back(sib);
        }
        total_logical += static_cast<int>(members.size());
    }

    if (out.cores.empty()) {
        return make_single_thread_fallback_topology(&base.caches);
    }

    for (auto& ccd : out.ccds) {
        ccd.all_cpus = ccd.primary_cpus;
        ccd.all_cpus.insert(ccd.all_cpus.end(), ccd.smt_cpus.begin(), ccd.smt_cpus.end());
    }
    out.num_logical_cpus = total_logical;
    out.num_physical_cores = static_cast<int>(out.cores.size());
#if defined(__linux__) && (defined(__aarch64__) || defined(__arm__))
    out.num_fast_cores = count_fast_cores(out.cores);
#endif
    out.num_ccds = static_cast<int>(out.ccds.size());
    return out;
}

}  // namespace detail

#if defined(CHEETAH_ENABLE_POOL_DIAG)
PoolDiagCounters get_pool_diag() noexcept {
    PoolDiagCounters out{};
    out.dispatch_calls = g_pool_diag.dispatch_calls.load(std::memory_order_relaxed);
    out.worker_wakeups = g_pool_diag.worker_wakeups.load(std::memory_order_relaxed);
    out.futex_wakeups = g_pool_diag.futex_wakeups.load(std::memory_order_relaxed);
    out.evictions = g_pool_diag.evictions.load(std::memory_order_relaxed);
    out.ccd0_team_dispatches = g_pool_diag.ccd0_team_dispatches.load(std::memory_order_relaxed);
    return out;
}

void reset_pool_diag() noexcept {
    g_pool_diag.dispatch_calls.store(0u, std::memory_order_relaxed);
    g_pool_diag.worker_wakeups.store(0u, std::memory_order_relaxed);
    g_pool_diag.futex_wakeups.store(0u, std::memory_order_relaxed);
    g_pool_diag.evictions.store(0u, std::memory_order_relaxed);
    g_pool_diag.ccd0_team_dispatches.store(0u, std::memory_order_relaxed);
}

void PinnedThreadPool::record_ccd0_team_dispatch() noexcept {
    g_pool_diag.ccd0_team_dispatches.fetch_add(1u, std::memory_order_relaxed);
}

void set_pool_trace_enabled(bool enabled) noexcept {
    g_pool_diag.trace_enabled.store(enabled, std::memory_order_release);
}

PoolDispatchTrace get_last_pool_dispatch_trace() {
    PoolTraceLockGuard lock;
    PoolDispatchTrace out{};
    out.active_threads = g_pool_last_trace.active_threads;
    out.caller_cpu = g_pool_last_trace.caller_cpu;
    out.dispatch_start_ns = g_pool_last_trace.dispatch_start_ns;
    out.join_complete_ns = g_pool_last_trace.join_complete_ns;
    out.ranks.assign(g_pool_last_trace.ranks.begin(), g_pool_last_trace.ranks.end());
    return out;
}
#endif

HardwareTopology discover_online_topology() {
#if !defined(__linux__)
    return make_fallback_topology();
#else
    const std::vector<int> online = list_online_cpus();
    if (online.empty()) {
        return make_fallback_topology();
    }
    return discover_topology_for_cpus(online);
#endif
}

HardwareTopology discover_topology() {
#if !defined(__linux__)
    return make_fallback_topology();
#else
    const std::vector<int> online = list_online_cpus();
    if (online.empty()) {
        // BUG-05: Even if sysfs online CPU enumeration fails, NEVER broaden to unrestricted
        // hardware_concurrency(); derive strictly from live sched_getaffinity or 1T fallback.
        const auto allowed_only = query_allowed_cpus(CPU_SETSIZE - 1);
        if (!allowed_only.has_value() || allowed_only->empty()) {
            return detail::make_single_thread_fallback_topology();
        }
        return discover_topology_for_cpus(*allowed_only);
    }
    const auto allowed_opt = query_allowed_cpus(online.back());
    // BUG-05: Never silently broaden to all online CPUs on affinity query failure!
    if (!allowed_opt.has_value() || allowed_opt->empty()) {
        return detail::make_single_thread_fallback_topology();
    }
    std::vector<int> eligible;
    eligible.reserve(std::min(online.size(), allowed_opt->size()));
    std::set_intersection(online.begin(), online.end(),
                          allowed_opt->begin(), allowed_opt->end(),
                          std::back_inserter(eligible));
    if (eligible.empty()) {
        return detail::make_single_thread_fallback_topology();
    }
    return discover_topology_for_cpus(eligible);
#endif
}

HardwareTopology filter_topology_by_affinity(const HardwareTopology& base) {
#if !defined(__linux__)
    return base;
#else
    int max_cpu = 0;
    for (const auto& core : base.cores) {
        max_cpu = std::max(max_cpu, core.primary_cpu);
        for (int sib : core.smt_sibling_cpus) {
            max_cpu = std::max(max_cpu, sib);
        }
    }
    const auto allowed_opt = query_allowed_cpus(max_cpu);
    if (!allowed_opt.has_value() || allowed_opt->empty()) {
        return detail::make_single_thread_fallback_topology(&base.caches);
    }

    // Check if any allowed CPU is missing from `base` (e.g., CPU hot-plugged online after
    // cached snapshot or caller passed an already-narrowed topology): if so, fall back to
    // fresh discovery intersected strictly with `allowed_opt` (never broadening!).
    bool all_allowed_in_base = true;
    for (int c : *allowed_opt) {
        bool found = false;
        for (const auto& core : base.cores) {
            if (core.primary_cpu == c) {
                found = true;
                break;
            }
            for (int sib : core.smt_sibling_cpus) {
                if (sib == c) {
                    found = true;
                    break;
                }
            }
            if (found) break;
        }
        if (!found) {
            all_allowed_in_base = false;
            break;
        }
    }
    if (!all_allowed_in_base) {
        const std::vector<int> online = list_online_cpus();
        if (!online.empty()) {
            std::vector<int> eligible;
            eligible.reserve(std::min(online.size(), allowed_opt->size()));
            std::set_intersection(online.begin(), online.end(),
                                  allowed_opt->begin(), allowed_opt->end(),
                                  std::back_inserter(eligible));
            if (!eligible.empty()) {
                return discover_topology_for_cpus(eligible);
            }
        }
    }

    return detail::filter_topology_with_optional_affinity(base, allowed_opt);
#endif
}

int HardwareTopology::cpu_to_ccd(int cpu_id) const noexcept {
    for (const auto& core : cores) {
        if (core.primary_cpu == cpu_id || core.smt_sibling_cpu == cpu_id) {
            return core.ccd_id;
        }
        for (int sib : core.smt_sibling_cpus) {
            if (sib == cpu_id) {
                return core.ccd_id;
            }
        }
    }
    return 0;
}

// Note: PhysicalCallerCcdFirst observes the calling thread's current CPU at pool/plan creation
// time (`current_cpu_id()`). If the calling thread is later migrated across CCDs (or a plan is
// invoked from a different thread on another CCD), hot paths verify `caller_on_slot0_ccd()`
// before narrowing multi-CCD pools to slot 0's CCD team.
bool HardwareTopology::try_select_cpus(int num_threads,
                                       PinningPolicy policy,
                                       NothrowVec<int>& out) const noexcept {
    const int caller_cpu =
        (policy == PinningPolicy::PhysicalCallerCcdFirst) ? current_cpu_id() : -1;
    return try_select_cpus_for_caller(num_threads, policy, caller_cpu, out);
}

bool HardwareTopology::try_select_cpus_for_caller(int num_threads,
                                                  PinningPolicy policy,
                                                  int caller_cpu,
                                                  NothrowVec<int>& out) const noexcept {
    out.clear();
    const int target = std::clamp(num_threads, 1, std::max(1, num_logical_cpus));
    if (!out.try_reserve(static_cast<size_t>(target))) {
        return false;
    }
    if (ccds.empty()) {
        for (int c = 0; c < target; ++c) {
            if (!out.try_push_back(c)) return false;
        }
        return true;
    }
    auto push_if_room = [&](int cpu) noexcept -> bool {
        if (cpu >= 0 && static_cast<int>(out.size()) < target) {
            return out.try_push_back(cpu);
        }
        return true;
    };
    switch (policy) {
        case PinningPolicy::PhysicalPackedByCcd:
        case PinningPolicy::PhysicalCallerCcdFirst: {
            NothrowVec<size_t> ccd_order;
            if (!ccd_order.try_resize(ccds.size())) return false;
            for (size_t i = 0; i < ccds.size(); ++i) ccd_order[i] = i;
            size_t preferred_ccd = ccds.size();
            if (policy == PinningPolicy::PhysicalCallerCcdFirst && caller_cpu >= 0) {
                size_t max_prim = 0u;
                for (size_t i = 0; i < ccds.size(); ++i) {
                    max_prim = std::max(max_prim, ccds[i].primary_cpus.size());
                    if (preferred_ccd == ccds.size()) {
                        const auto& prim = ccds[i].primary_cpus;
                        const auto& smt = ccds[i].smt_cpus;
                        if (std::find(prim.begin(), prim.end(), caller_cpu) != prim.end() ||
                            std::find(smt.begin(), smt.end(), caller_cpu) != smt.end()) {
                            preferred_ccd = i;
                        }
                    }
                }
                if (preferred_ccd < ccds.size()) {
                    const size_t caller_prim = ccds[preferred_ccd].primary_cpus.size();
                    const size_t desired_local =
                        std::min<size_t>(static_cast<size_t>(target), max_prim);
                    if (caller_prim == 0u ||
                        (caller_prim < static_cast<size_t>(target) &&
                         caller_prim * size_t{2u} < desired_local)) {
                        preferred_ccd = ccds.size();
                    }
                }
            }
            std::sort(ccd_order.begin(), ccd_order.end(), [&](size_t a, size_t b) {
                if (preferred_ccd < ccds.size()) {
                    const bool pa = (a == preferred_ccd);
                    const bool pb = (b == preferred_ccd);
                    if (pa != pb) return pa;
                }
                const size_t sa = ccds[a].primary_cpus.size();
                const size_t sb = ccds[b].primary_cpus.size();
                return (sa != sb) ? (sa > sb) : (a < b);
            });
            for (size_t idx : ccd_order) {
                for (int c : ccds[idx].primary_cpus) {
                    if (!push_if_room(c)) return false;
                }
            }
            for (size_t idx : ccd_order) {
                for (int c : ccds[idx].smt_cpus) {
                    if (!push_if_room(c)) return false;
                }
            }
            break;
        }
        case PinningPolicy::PhysicalSpreadAcrossCcds: {
            size_t max_prim = 0, max_smt = 0;
            for (const auto& ccd : ccds) {
                max_prim = std::max(max_prim, ccd.primary_cpus.size());
                max_smt = std::max(max_smt, ccd.smt_cpus.size());
            }
            for (size_t k = 0; k < max_prim && static_cast<int>(out.size()) < target; ++k) {
                for (const auto& ccd : ccds) {
                    if (k < ccd.primary_cpus.size() && !push_if_room(ccd.primary_cpus[k])) return false;
                }
            }
            for (size_t k = 0; k < max_smt && static_cast<int>(out.size()) < target; ++k) {
                for (const auto& ccd : ccds) {
                    if (k < ccd.smt_cpus.size() && !push_if_room(ccd.smt_cpus[k])) return false;
                }
            }
            break;
        }
        case PinningPolicy::SmtPackedByCcd: {
            for (const auto& ccd : ccds) {
                for (int core_idx : ccd.physical_core_indices) {
                    const auto& core = cores[static_cast<size_t>(core_idx)];
                    if (!push_if_room(core.primary_cpu)) return false;
                    for (int sib : core.smt_sibling_cpus) {
                        if (!push_if_room(sib)) return false;
                    }
                }
            }
            break;
        }
        case PinningPolicy::SmtSpreadAcrossCcds: {
            size_t max_cores = 0;
            for (const auto& ccd : ccds) {
                max_cores = std::max(max_cores, ccd.physical_core_indices.size());
            }
            for (size_t k = 0; k < max_cores && static_cast<int>(out.size()) < target; ++k) {
                for (const auto& ccd : ccds) {
                    if (k < ccd.physical_core_indices.size()) {
                        const auto& core = cores[static_cast<size_t>(ccd.physical_core_indices[k])];
                        if (!push_if_room(core.primary_cpu)) return false;
                        for (int sib : core.smt_sibling_cpus) {
                            if (!push_if_room(sib)) return false;
                        }
                    }
                }
            }
            break;
        }
    }
    return true;
}

std::vector<int> HardwareTopology::select_cpus(int num_threads, PinningPolicy policy) const {
    const int caller_cpu =
        (policy == PinningPolicy::PhysicalCallerCcdFirst) ? current_cpu_id() : -1;
    return select_cpus_for_caller(num_threads, policy, caller_cpu);
}

std::vector<int> HardwareTopology::select_cpus_for_caller(int num_threads,
                                                          PinningPolicy policy,
                                                          int caller_cpu) const {
    const int target = std::clamp(num_threads, 1, std::max(1, num_logical_cpus));
    std::vector<int> out;
    out.reserve(static_cast<size_t>(target));

    if (ccds.empty()) {
        for (int c = 0; c < target; ++c) {
            out.push_back(c);
        }
        return out;
    }

    auto push_if_room = [&](int cpu) {
        if (cpu >= 0 && static_cast<int>(out.size()) < target) {
            out.push_back(cpu);
        }
    };

    switch (policy) {
        case PinningPolicy::PhysicalPackedByCcd:
        case PinningPolicy::PhysicalCallerCcdFirst: {
            std::vector<size_t> ccd_order(ccds.size());
            for (size_t i = 0; i < ccds.size(); ++i) {
                ccd_order[i] = i;
            }
            size_t preferred_ccd = ccds.size();
            if (policy == PinningPolicy::PhysicalCallerCcdFirst && caller_cpu >= 0) {
                size_t max_prim = 0u;
                for (size_t i = 0; i < ccds.size(); ++i) {
                    max_prim = std::max(max_prim, ccds[i].primary_cpus.size());
                    if (preferred_ccd == ccds.size()) {
                        const auto& prim = ccds[i].primary_cpus;
                        const auto& smt = ccds[i].smt_cpus;
                        if (std::find(prim.begin(), prim.end(), caller_cpu) != prim.end() ||
                            std::find(smt.begin(), smt.end(), caller_cpu) != smt.end()) {
                            preferred_ccd = i;
                        }
                    }
                }
                if (preferred_ccd < ccds.size()) {
                    const size_t caller_prim = ccds[preferred_ccd].primary_cpus.size();
                    const size_t desired_local =
                        std::min<size_t>(static_cast<size_t>(target), max_prim);
                    // Prefer the caller's own CCD whenever it has physical cores covering
                    // the requested count or at least half of the fullest CCD (e.g. CCD 0
                    // with 7/8 cores under taskset -c 1-63), falling back to fullest CCD
                    // only when the caller sits on a tiny sliver or SMT-only domain.
                    if (caller_prim == 0u ||
                        (caller_prim < static_cast<size_t>(target) &&
                         caller_prim * size_t{2u} < desired_local)) {
                        preferred_ccd = ccds.size();
                    }
                }
            }
            // Prefer caller's CCD first (when opted in and viable), then fuller CCDs first
            // when a lower CCD is partially masked (e.g. CPU 0 excluded under taskset -c 1-63),
            // preserving exact CCD order on ties without temporary heap allocation.
            std::sort(ccd_order.begin(), ccd_order.end(), [&](size_t a, size_t b) {
                if (preferred_ccd < ccds.size()) {
                    const bool pa = (a == preferred_ccd);
                    const bool pb = (b == preferred_ccd);
                    if (pa != pb) return pa;
                }
                const size_t sa = ccds[a].primary_cpus.size();
                const size_t sb = ccds[b].primary_cpus.size();
                return (sa != sb) ? (sa > sb) : (a < b);
            });
            for (size_t idx : ccd_order) {
                for (int c : ccds[idx].primary_cpus) push_if_room(c);
            }
            for (size_t idx : ccd_order) {
                for (int c : ccds[idx].smt_cpus) push_if_room(c);
            }
            break;
        }
        case PinningPolicy::PhysicalSpreadAcrossCcds: {
            size_t max_prim = 0;
            size_t max_smt = 0;
            for (const auto& ccd : ccds) {
                max_prim = std::max(max_prim, ccd.primary_cpus.size());
                max_smt = std::max(max_smt, ccd.smt_cpus.size());
            }
            for (size_t k = 0; k < max_prim && static_cast<int>(out.size()) < target; ++k) {
                for (const auto& ccd : ccds) {
                    if (k < ccd.primary_cpus.size()) push_if_room(ccd.primary_cpus[k]);
                }
            }
            for (size_t k = 0; k < max_smt && static_cast<int>(out.size()) < target; ++k) {
                for (const auto& ccd : ccds) {
                    if (k < ccd.smt_cpus.size()) push_if_room(ccd.smt_cpus[k]);
                }
            }
            break;
        }
        case PinningPolicy::SmtPackedByCcd: {
            for (const auto& ccd : ccds) {
                for (int core_idx : ccd.physical_core_indices) {
                    const auto& core = cores[static_cast<size_t>(core_idx)];
                    push_if_room(core.primary_cpu);
                    for (int sib : core.smt_sibling_cpus) {
                        push_if_room(sib);
                    }
                }
            }
            break;
        }
        case PinningPolicy::SmtSpreadAcrossCcds: {
            size_t max_cores = 0;
            for (const auto& ccd : ccds) {
                max_cores = std::max(max_cores, ccd.physical_core_indices.size());
            }
            for (size_t k = 0; k < max_cores && static_cast<int>(out.size()) < target; ++k) {
                for (const auto& ccd : ccds) {
                    if (k < ccd.physical_core_indices.size()) {
                        const auto& core = cores[static_cast<size_t>(ccd.physical_core_indices[k])];
                        push_if_room(core.primary_cpu);
                        for (int sib : core.smt_sibling_cpus) {
                            push_if_room(sib);
                        }
                    }
                }
            }
            break;
        }
    }
    return out;
}

bool pin_current_thread_to_cpu(int cpu_id) noexcept {
#if defined(__linux__)
    if (cpu_id < 0) {
        return false;
    }
    if (cpu_id < CPU_SETSIZE) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu_id, &set);
        return set_current_affinity(sizeof(set), &set) == 0;
    }
    const size_t ncpus = static_cast<size_t>(cpu_id) + 1u;
    cpu_set_t* set = CPU_ALLOC(ncpus);
    if (!set) {
        return false;
    }
    const size_t set_sz = CPU_ALLOC_SIZE(ncpus);
    CPU_ZERO_S(set_sz, set);
    CPU_SET_S(static_cast<size_t>(cpu_id), set_sz, set);
    const int rc = set_current_affinity(set_sz, set);
    CPU_FREE(set);
    return rc == 0;
#else
    (void)cpu_id;
    return false;
#endif
}

bool pin_current_thread_to_cpus(const std::vector<int>& cpu_ids) noexcept {
#if defined(__linux__)
    int max_cpu = -1;
    for (int c : cpu_ids) {
        if (c > max_cpu) {
            max_cpu = c;
        }
    }
    if (max_cpu < 0) {
        return false;
    }
    if (max_cpu < CPU_SETSIZE) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int c : cpu_ids) {
            if (c >= 0) {
                CPU_SET(c, &set);
            }
        }
        return set_current_affinity(sizeof(set), &set) == 0;
    }
    const size_t ncpus = static_cast<size_t>(max_cpu) + 1u;
    cpu_set_t* set = CPU_ALLOC(ncpus);
    if (!set) {
        return false;
    }
    const size_t set_sz = CPU_ALLOC_SIZE(ncpus);
    CPU_ZERO_S(set_sz, set);
    for (int c : cpu_ids) {
        if (c >= 0) {
            CPU_SET_S(static_cast<size_t>(c), set_sz, set);
        }
    }
    const int rc = set_current_affinity(set_sz, set);
    CPU_FREE(set);
    return rc == 0;
#else
    (void)cpu_ids;
    return false;
#endif
}

int current_cpu_id() noexcept {
#if defined(__linux__)
# if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 35))
    if (__rseq_size >= 32u) {
        const auto* rseq_ptr = reinterpret_cast<const volatile struct rseq*>(
            reinterpret_cast<const char*>(__builtin_thread_pointer()) + __rseq_offset);
        const int cpu = static_cast<int>(rseq_ptr->cpu_id);
        if (cpu >= 0) {
            return cpu;
        }
    }
# endif
    return sched_getcpu();
#else
    return -1;
#endif
}

// ============================================================================
// AlignedBuffer Implementation
// ============================================================================

AlignedBuffer::~AlignedBuffer() {
    reset();
}

AlignedBuffer::AlignedBuffer(AlignedBuffer&& other) noexcept
    : ptr(other.ptr),
      size(other.size),
      capacity(other.capacity),
      raw_mapping(other.raw_mapping),
      raw_mapping_bytes(other.raw_mapping_bytes),
      mmap_backed(other.mmap_backed),
      hugepage_advised(other.hugepage_advised) {
    other.ptr = nullptr;
    other.size = 0;
    other.capacity = 0;
    other.raw_mapping = nullptr;
    other.raw_mapping_bytes = 0;
    other.mmap_backed = false;
    other.hugepage_advised = false;
}

AlignedBuffer& AlignedBuffer::operator=(AlignedBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        ptr = other.ptr;
        size = other.size;
        capacity = other.capacity;
        raw_mapping = other.raw_mapping;
        raw_mapping_bytes = other.raw_mapping_bytes;
        mmap_backed = other.mmap_backed;
        hugepage_advised = other.hugepage_advised;
        other.ptr = nullptr;
        other.size = 0;
        other.capacity = 0;
        other.raw_mapping = nullptr;
        other.raw_mapping_bytes = 0;
        other.mmap_backed = false;
        other.hugepage_advised = false;
    }
    return *this;
}

void AlignedBuffer::reset() noexcept {
    if (raw_mapping != nullptr && raw_mapping_bytes > 0) {
#if defined(__linux__)
        if (mmap_backed) {
            munmap(raw_mapping, raw_mapping_bytes);
        } else {
            std::free(raw_mapping);
        }
#elif defined(_WIN32)
        _aligned_free(raw_mapping);
#else
        std::free(raw_mapping);
#endif
    }
    ptr = nullptr;
    size = 0;
    capacity = 0;
    raw_mapping = nullptr;
    raw_mapping_bytes = 0;
    mmap_backed = false;
    hugepage_advised = false;
}

namespace {

size_t query_runtime_page_size() noexcept {
    // If sysconf is unavailable, over-align to a common multiple of the
    // supported page sizes so mmap trimming and posix_memalign stay valid.
    constexpr size_t kFallbackPageSize = 64u * 1024u;
    static std::atomic<size_t> s_page_size{0u};
    if (const size_t hit = s_page_size.load(std::memory_order_relaxed); hit != 0u) {
        return hit;
    }
    size_t psz = kFallbackPageSize;
#if !defined(_WIN32) && defined(_SC_PAGESIZE)
    const long raw = ::sysconf(_SC_PAGESIZE);
    if (raw > 0) {
        const size_t cand = static_cast<size_t>(raw);
        if (cand >= kCacheLineBytes && (cand & (cand - 1u)) == 0u) {
            psz = cand;
        }
    }
#endif
    s_page_size.store(psz, std::memory_order_relaxed);
    return psz;
}

#if defined(__linux__)
size_t query_linux_thp_pmd_size(size_t base_page_size) noexcept {
    constexpr size_t kDefaultHugeSize = 2ULL * 1024ULL * 1024ULL;
    constexpr size_t kMaxSupportedPmdAlign = 1ULL * 1024ULL * 1024ULL * 1024ULL;
    static std::atomic<size_t> s_pmd_size{0u};
    if (const size_t hit = s_pmd_size.load(std::memory_order_relaxed); hit != 0u) {
        return hit;
    }
    size_t pmd = std::max<size_t>(kDefaultHugeSize, base_page_size);
    if (FILE* f = std::fopen("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size", "r")) {
        char buf[64]{};
        if (std::fgets(buf, sizeof(buf), f) != nullptr) {
            unsigned long long val = 0ULL;
            const char* p = buf;
            while (*p == ' ' || *p == '\t') ++p;
            bool any_digit = false;
            while (*p >= '0' && *p <= '9') {
                any_digit = true;
                const unsigned long long d = static_cast<unsigned long long>(*p - '0');
                if (val > (std::numeric_limits<unsigned long long>::max() - d) / 10ULL) {
                    any_digit = false;
                    break;
                }
                val = val * 10ULL + d;
                ++p;
            }
            if (any_digit && val >= static_cast<unsigned long long>(pmd) &&
                val <= static_cast<unsigned long long>(kMaxSupportedPmdAlign) &&
                (val & (val - 1ULL)) == 0ULL) {
                pmd = static_cast<size_t>(val);
            }
        }
        std::fclose(f);
    }
    s_pmd_size.store(pmd, std::memory_order_relaxed);
    return pmd;
}
#endif

}  // namespace

AlignedBuffer allocate_aligned_buffer(size_t size_bytes, bool use_hugepage, bool populate) {
    AlignedBuffer buf{};
    if (size_bytes == 0) {
        return buf;
    }

    const size_t page_size = query_runtime_page_size();
#if defined(__linux__)
    constexpr size_t kMinContigHugeSize = 2ULL * 1024ULL * 1024ULL;
    const size_t contig_huge_size = std::max<size_t>(kMinContigHugeSize, page_size);
    const size_t pmd_huge_size = use_hugepage ? query_linux_thp_pmd_size(page_size) : contig_huge_size;
    const size_t max_align_pad = std::max<size_t>(contig_huge_size, pmd_huge_size);
    if (size_bytes > (static_cast<size_t>(-1) - 2u * max_align_pad)) {
        return buf;
    }
    const size_t rounded = (size_bytes + page_size - 1u) & ~(page_size - 1u);

    if (use_hugepage && rounded >= contig_huge_size) {
        // Round physical populated capacity up to 2 MiB (covering 4K PMD THP and ARM64 64K
        // 32-page Contiguous-PTE / mTHP without wasting physical RAM on 512 MiB PMD kernels),
        // while aligning the virtual base address to full `pmd_huge_size` whenever the
        // allocation reaches `pmd_huge_size` (e.g. >= 32 MiB on 16K or >= 512 MiB on 64K).
        const size_t hp_rounded = (size_bytes + contig_huge_size - 1u) & ~(contig_huge_size - 1u);
        const size_t hp_align =
            (pmd_huge_size > contig_huge_size && hp_rounded >= pmd_huge_size)
                ? pmd_huge_size
                : contig_huge_size;
        const size_t raw_len = hp_rounded + hp_align;
        void* raw = mmap(nullptr, raw_len, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) {
            return buf;
        }
        const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
        const uintptr_t aligned_addr = (raw_addr + hp_align - 1u) & ~(hp_align - 1u);
        auto* aligned_ptr = reinterpret_cast<uint8_t*>(aligned_addr);

        bool advised = false;
# if defined(MADV_HUGEPAGE)
        advised = (madvise(aligned_ptr, hp_rounded, MADV_HUGEPAGE) == 0);
# endif
        if (populate) {
            for (size_t off = 0; off < hp_rounded; off += page_size) {
                volatile uint8_t* p = aligned_ptr + off;
                *p = 0;
            }
        }
        buf.ptr = aligned_ptr;
        buf.size = size_bytes;
        buf.capacity = hp_rounded;
        buf.raw_mapping = raw;
        buf.raw_mapping_bytes = raw_len;
        buf.mmap_backed = true;
        buf.hugepage_advised = advised;
        return buf;
    }

    int flags = MAP_PRIVATE | MAP_ANONYMOUS;
# if defined(MAP_POPULATE)
    if (populate) {
        flags |= MAP_POPULATE;
    }
# endif
    void* raw = mmap(nullptr, rounded, PROT_READ | PROT_WRITE, flags, -1, 0);
    if (raw == MAP_FAILED) {
        return buf;
    }
    bool advised = false;
# if defined(MADV_HUGEPAGE)
    if (use_hugepage) {
        advised = (madvise(raw, rounded, MADV_HUGEPAGE) == 0);
    }
# endif
# if !defined(MAP_POPULATE)
    if (populate) {
        std::memset(raw, 0, rounded);
    }
# endif

    buf.ptr = static_cast<uint8_t*>(raw);
    buf.size = size_bytes;
    buf.capacity = rounded;
    buf.raw_mapping = raw;
    buf.raw_mapping_bytes = rounded;
    buf.mmap_backed = true;
    buf.hugepage_advised = advised;
    return buf;
#else
    (void)use_hugepage;
    if (size_bytes > (static_cast<size_t>(-1) - page_size)) {
        return buf;
    }
    const size_t rounded = (size_bytes + page_size - 1u) & ~(page_size - 1u);
    void* raw = nullptr;
# if defined(_WIN32)
    raw = _aligned_malloc(rounded, page_size);
    if (!raw) {
        return buf;
    }
# else
    if (posix_memalign(&raw, page_size, rounded) != 0 || !raw) {
        return buf;
    }
# endif
    if (populate) {
        std::memset(raw, 0, rounded);
    }
    buf.ptr = static_cast<uint8_t*>(raw);
    buf.size = size_bytes;
    buf.capacity = rounded;
    buf.raw_mapping = raw;
    buf.raw_mapping_bytes = rounded;
    buf.mmap_backed = false;
    buf.hugepage_advised = false;
    return buf;
#endif
}

// ============================================================================
// SpinBarrier Implementation
// ============================================================================

#if defined(__GNUC__) || defined(__clang__)
__attribute__((aligned(64)))
#endif
bool SpinBarrier::try_arrive_and_wait() noexcept {
    if (expected_ <= 1u) {
        return (generation_.load(std::memory_order_acquire) & kAbortedBit) == 0u;
    }
    const uint32_t gen = generation_.load(std::memory_order_acquire);
    if ((gen & kAbortedBit) != 0u) {
        return false;
    }
#if defined(__SANITIZE_THREAD__)
    constexpr uint32_t kFastSpinChunk = 0u;
#elif defined(__has_feature)
# if __has_feature(thread_sanitizer)
    constexpr uint32_t kFastSpinChunk = 0u;
# else
    constexpr uint32_t kFastSpinChunk = 128u;
# endif
#else
    constexpr uint32_t kFastSpinChunk = 128u;
#endif
    if (arrived_.fetch_add(1u, std::memory_order_acq_rel) + 1u == expected_) {
        arrived_.store(0u, std::memory_order_relaxed);
        uint32_t exp = gen;
        const uint32_t next_gen = (gen + 1u) & ~kAbortedBit;
        const bool completed =
            generation_.compare_exchange_strong(exp, next_gen, std::memory_order_seq_cst);
        if (waiters_.load(std::memory_order_seq_cst) != 0u) {
            generation_.notify_all();
        }
        return completed;
    } else {
        // Zero-clock fast chunk (128 iterations) for hot uncontended barriers, followed by
        // frequency-independent steady_clock-bounded spin (~150 us) before Dekker futex block.
        uint32_t observed = gen;
        if constexpr (kFastSpinChunk > 0u) {
            for (uint32_t s = 0u; s < kFastSpinChunk; ++s) {
                observed = generation_.load(std::memory_order_acquire);
                if (observed != gen) {
                    return (observed & ~kAbortedBit) != gen;
                }
                cpu_relax();
            }
#if defined(__linux__)
            const uint64_t spin_window = waiter_spin_window_ns();
#else
            const uint32_t hw_cpus = detail::g_cached_online_cpus.load(std::memory_order_relaxed);
            const bool oversub = (hw_cpus > 0u) && (expected_ > hw_cpus);
            const bool full_machine = (hw_cpus == 0u) || (expected_ >= hw_cpus);
            const uint64_t spin_window =
                oversub ? 6000ULL : (full_machine ? 50000ULL : waiter_spin_window_ns());
            const uint64_t yield_after_ns =
                oversub ? 3000ULL : (full_machine ? 35000ULL : spin_window);
#endif
            const uint64_t t_start = read_spin_clock_ns();
            uint64_t elapsed_ns = 0ULL;
            for (;;) {
#if !defined(__linux__)
                if (elapsed_ns >= yield_after_ns) {
                    #if defined(__wasm__)
            cpu_relax();
#else
            std::this_thread::yield();
#endif
                }
#endif
                for (uint32_t s = 0u; s < kFastSpinChunk; ++s) {
                    observed = generation_.load(std::memory_order_acquire);
                    if (observed != gen) {
                        return (observed & ~kAbortedBit) != gen;
                    }
                    cpu_relax();
                }
                elapsed_ns = read_spin_clock_ns() - t_start;
                if (elapsed_ns >= spin_window) {
                    break;
                }
            }
        }
        observed = generation_.load(std::memory_order_acquire);
        if (observed != gen) {
            return (observed & ~kAbortedBit) != gen;
        }
        waiters_.fetch_add(1u, std::memory_order_seq_cst);
        while ((observed = generation_.load(std::memory_order_seq_cst)) == gen) {
            generation_.wait(gen, std::memory_order_acquire);
        }
        waiters_.fetch_sub(1u, std::memory_order_relaxed);
        return (observed & ~kAbortedBit) != gen;
    }
}


void SpinBarrier::abort_local() noexcept {
    generation_.fetch_or(kAbortedBit, std::memory_order_seq_cst);
    if (waiters_.load(std::memory_order_seq_cst) != 0u) {
        generation_.notify_all();
    }
}

void SpinBarrier::abort() noexcept {
    abort_local();
    if (owner_pool_ != nullptr) {
        owner_pool_->abort_barriers();
    }
}

void SpinBarrier::reset() noexcept {
    arrived_.store(0u, std::memory_order_relaxed);
    const uint32_t cur = generation_.load(std::memory_order_relaxed);
    generation_.store((cur + 1u) & ~kAbortedBit, std::memory_order_release);
}

// ============================================================================
// PinnedThreadPool Implementation
// ============================================================================

static inline uint64_t resolve_spin_hold_ns(uint32_t spin_hold_us) noexcept {
    if (spin_hold_us == 0u) return spin_hold_window_ns();
    if (spin_hold_us == 0xFFFFFFFFu) return 0ULL;
    const uint64_t capped = (spin_hold_us > 1000000u) ? 1000000ULL : static_cast<uint64_t>(spin_hold_us);
    return capped * 1000ULL;
}

PinnedThreadPool::PinnedThreadPool(int num_threads,
                                   PinningPolicy policy,
                                   const HardwareTopology* topo,
                                   bool pin_caller_thread,
                                   uint32_t spin_hold_us)
    : spin_hold_ns_(resolve_spin_hold_ns(spin_hold_us)),
      explicit_spin_hold_(spin_hold_us != 0u) {
    HardwareTopology discovered;
    const HardwareTopology& t = topo ? *topo : (discovered = discover_topology());
    NothrowVec<int> cpus;
    if (!t.try_select_cpus(num_threads, policy, cpus)) {
        reset_to_failed_1t();
        return;
    }
    init_pool_nothrow(cpus.data(), cpus.size(), t, pin_caller_thread);
}

PinnedThreadPool::PinnedThreadPool(const std::vector<int>& explicit_cpus,
                                   const HardwareTopology* topo,
                                   bool pin_caller_thread,
                                   uint32_t spin_hold_us)
    : spin_hold_ns_(resolve_spin_hold_ns(spin_hold_us)),
      explicit_spin_hold_(spin_hold_us != 0u) {
    HardwareTopology discovered;
    const HardwareTopology& t = topo ? *topo : (discovered = discover_topology());
    init_pool_nothrow(explicit_cpus.data(), explicit_cpus.size(), t, pin_caller_thread);
}

std::unique_ptr<PinnedThreadPool> PinnedThreadPool::create_nothrow(
    const int* explicit_cpus,
    size_t num_cpus,
    const HardwareTopology& topo,
    bool pin_caller_thread,
    uint32_t spin_hold_us) noexcept {
    std::unique_ptr<PinnedThreadPool> p(new (std::nothrow) PinnedThreadPool(
        explicit_cpus, num_cpus, topo, pin_caller_thread, spin_hold_us));
    if (!p || !p->init_valid()) {
        return nullptr;
    }
    return p;
}

PinnedThreadPool::PinnedThreadPool(const int* explicit_cpus,
                                   size_t num_cpus,
                                   const HardwareTopology& topo,
                                   bool pin_caller_thread,
                                   uint32_t spin_hold_us) noexcept
    : spin_hold_ns_(resolve_spin_hold_ns(spin_hold_us)),
      explicit_spin_hold_(spin_hold_us != 0u) {
    init_pool_nothrow(explicit_cpus, num_cpus, topo, pin_caller_thread);
}

PinnedThreadPool::PinnedThreadPool(const std::vector<int>& explicit_cpus,
                                   const HardwareTopology& topo,
                                   bool pin_caller_thread,
                                   detail::ForkTrackingCheckFn fork_tracking_fn,
                                   void* fork_tracking_user) {
    init_pool_nothrow(explicit_cpus.data(), explicit_cpus.size(), topo, pin_caller_thread,
                      fork_tracking_fn, fork_tracking_user);
}

namespace detail {
std::unique_ptr<PinnedThreadPool> make_pinned_thread_pool_with_fork_tracker(
    const std::vector<int>& explicit_cpus,
    const HardwareTopology& topo,
    bool pin_caller_thread,
    ForkTrackingCheckFn fork_tracking_fn,
    void* user) {
    std::unique_ptr<PinnedThreadPool> p(
        new (std::nothrow) PinnedThreadPool(explicit_cpus, topo, pin_caller_thread, fork_tracking_fn, user));
    if (!p || !p->init_valid()) {
        return nullptr;
    }
    return p;
}
}  // namespace detail

void PinnedThreadPool::reset_to_failed_1t() noexcept {
    init_ok_ = false;
    num_threads_ = 1u;
    num_active_ccds_ = 1u;
    slot0_hw_ccd_ = -1;
    max_pin_cpu_ = 0;
    pin_caller_thread_ = false;
    pinning_ok_.store(false, std::memory_order_relaxed);
    vacant_cpu_.store(-1, std::memory_order_relaxed);
    fallback_ctx0_ = ThreadContext{};
    global_barrier_.reset();
    ccd_barriers_.reset();
    worker_slots_.reset();
    workers_.reset();
    launched_workers_ = 0u;
    assigned_cpus_.clear();
    cpu_to_ccd_lut_.clear();
    cpu_to_core_lut_.clear();
    ccd_thread_prefix_.clear();
    ccd_local_order_.clear();
    ccd_local_ccd_rank_.clear();
    ccd_local_prefix_threads_.clear();
    contexts_.clear();
}

#if defined(_WIN32)
unsigned __stdcall PinnedThreadPool::worker_thread_entry(void* arg) noexcept {
    auto* w = static_cast<WorkerThreadSlot*>(arg);
    w->pool->worker_loop(w->tid, w->pin_caller, *w->ready);
    return 0u;
}
#else
void* PinnedThreadPool::worker_thread_entry(void* arg) noexcept {
    auto* w = static_cast<WorkerThreadSlot*>(arg);
    w->pool->worker_loop(w->tid, w->pin_caller, *w->ready);
    return nullptr;
}
#endif

void PinnedThreadPool::init_pool_nothrow(const int* cpus,
                                         size_t num_cpus,
                                         const HardwareTopology& topo,
                                         bool pin_caller_thread,
                                         detail::ForkTrackingCheckFn fork_tracking_fn,
                                         void* fork_tracking_user) noexcept {
    if (cpus != nullptr && num_cpus > 0u) {
        if (!assigned_cpus_.copy_from_span(cpus, num_cpus)) {
            reset_to_failed_1t();
            return;
        }
    } else {
        if (!topo.try_select_cpus(1, PinningPolicy::PhysicalPackedByCcd, assigned_cpus_)) {
            reset_to_failed_1t();
            return;
        }
    }
    num_threads_ = static_cast<uint32_t>(assigned_cpus_.size());
    online_cpus_ = static_cast<uint32_t>(std::max(1, topo.num_logical_cpus));
    detail::g_cached_online_cpus.store(online_cpus_, std::memory_order_relaxed);
    if (num_threads_ == 0u) {
        if (!assigned_cpus_.try_push_back(0)) {
            reset_to_failed_1t();
            return;
        }
        num_threads_ = 1u;
    }
    const bool requested_pin_caller = pin_caller_thread;
    if ((num_threads_ > 1u || pin_caller_thread) &&
        !(fork_tracking_fn ? fork_tracking_fn(fork_tracking_user)
                           : ensure_fork_tracking_registered())) {
        // Never launch background workers or narrow caller affinity unless child fork-epoch
        // tracking is registered; otherwise PID reuse across fork() could alias owner_pid_ (CH-R4-P1-01).
        (void)assigned_cpus_.try_resize(1u);
        num_threads_ = 1u;
        pin_caller_thread = false;
    }
    pin_caller_thread_ = pin_caller_thread;

    // Build logical CPU -> physical core ID & CCD ID lookup tables BEFORE the caller-CPU swap
    // so an unpinned caller running on an SMT sibling (e.g. CPU 71 = sibling of CPU 7) is
    // matched to its physical core and swapped into slot 0 instead of colliding with a worker!
    int max_cpu_id = -1;
    for (const auto& core : topo.cores) {
        max_cpu_id = std::max(max_cpu_id, core.primary_cpu);
        max_cpu_id = std::max(max_cpu_id, core.smt_sibling_cpu);
        for (int sib : core.smt_sibling_cpus) {
            max_cpu_id = std::max(max_cpu_id, sib);
        }
    }
    for (int cpu : assigned_cpus_) {
        max_cpu_id = std::max(max_cpu_id, cpu);
    }
    const size_t lut_sz =
        (max_cpu_id >= 0) ? (static_cast<size_t>(max_cpu_id) + size_t{1u}) : size_t{0u};
    if (!cpu_to_ccd_lut_.try_assign(lut_sz, -1) ||
        !cpu_to_core_lut_.try_assign(lut_sz, -1)) {
        reset_to_failed_1t();
        return;
    }
    for (size_t ci = 0u; ci < topo.cores.size(); ++ci) {
        const auto& core = topo.cores[ci];
        const int core_key = static_cast<int>(ci);
        auto map_cpu = [&](int cpu) noexcept {
            if (cpu >= 0 && static_cast<size_t>(cpu) < lut_sz) {
                cpu_to_ccd_lut_[static_cast<size_t>(cpu)] = core.ccd_id;
                cpu_to_core_lut_[static_cast<size_t>(cpu)] = core_key;
            }
        };
        map_cpu(core.primary_cpu);
        map_cpu(core.smt_sibling_cpu);
        for (int sib : core.smt_sibling_cpus) {
            map_cpu(sib);
        }
    }
    auto phys_core_of = [&](int cpu) noexcept -> int {
        if (cpu >= 0 && static_cast<size_t>(cpu) < cpu_to_core_lut_.size()) {
            return cpu_to_core_lut_[static_cast<size_t>(cpu)];
        }
        return -1;
    };

    int initial_caller_cpu = -1;
    if (!pin_caller_thread && num_threads_ > 1u) {
        initial_caller_cpu = current_cpu_id();
        if (initial_caller_cpu > max_cpu_id) {
            max_cpu_id = initial_caller_cpu;
        }
        if (initial_caller_cpu >= 0) {
            bool matched = false;
            for (uint32_t tid = 0u; tid < num_threads_; ++tid) {
                if (assigned_cpus_[tid] == initial_caller_cpu) {
                    if (tid != 0u) {
                        std::swap(assigned_cpus_[0], assigned_cpus_[tid]);
                    }
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                const int caller_core = phys_core_of(initial_caller_cpu);
                if (caller_core >= 0 && phys_core_of(assigned_cpus_[0]) != caller_core) {
                    for (uint32_t tid = 1u; tid < num_threads_; ++tid) {
                        if (phys_core_of(assigned_cpus_[tid]) == caller_core) {
                            std::swap(assigned_cpus_[0], assigned_cpus_[tid]);
                            break;
                        }
                    }
                }
            }
        }
    }
    max_pin_cpu_ = std::max(0, max_cpu_id);
    vacant_cpu_.store(assigned_cpus_[0], std::memory_order_relaxed);

    // Group tids by ascending hardware CCD ID using a single flat NothrowVec (0 std::map nodes, 0 throws).
    struct CcdTidPair {
        int hw_ccd;
        uint32_t tid;
    };
    NothrowVec<CcdTidPair> ccd_tids;
    if (!ccd_tids.try_resize(num_threads_)) {
        reset_to_failed_1t();
        return;
    }
    for (uint32_t tid = 0u; tid < num_threads_; ++tid) {
        ccd_tids[tid] = CcdTidPair{topo.cpu_to_ccd(assigned_cpus_[tid]), tid};
    }
    std::sort(ccd_tids.begin(), ccd_tids.end(), [](const CcdTidPair& a, const CcdTidPair& b) noexcept {
        return (a.hw_ccd != b.hw_ccd) ? (a.hw_ccd < b.hw_ccd) : (a.tid < b.tid);
    });

    uint32_t unique_ccds = 0u;
    for (uint32_t i = 0u; i < num_threads_;) {
        const int cur_ccd = ccd_tids[i].hw_ccd;
        ++unique_ccds;
        while (i < num_threads_ && ccd_tids[i].hw_ccd == cur_ccd) {
            ++i;
        }
    }

    num_active_ccds_ = std::max<uint32_t>(1u, unique_ccds);
    ccd_barriers_.reset(new (std::nothrow) std::unique_ptr<SpinBarrier>[num_active_ccds_]);
    global_barrier_.reset(new (std::nothrow) SpinBarrier(num_threads_));
    worker_slots_.reset(new (std::nothrow) WorkerSlot[num_threads_]());
    if (!ccd_barriers_ || !global_barrier_ || !worker_slots_ ||
        !ccd_thread_prefix_.try_assign(num_active_ccds_, 0u) ||
        !contexts_.try_resize(num_threads_)) {
        reset_to_failed_1t();
        return;
    }
    global_barrier_->set_owner_pool(this);

    uint32_t ccd_idx = 0u;
    uint32_t prefix = 0u;
    for (uint32_t i = 0u; i < num_threads_;) {
        const int hw_ccd = ccd_tids[i].hw_ccd;
        uint32_t j = i;
        while (j < num_threads_ && ccd_tids[j].hw_ccd == hw_ccd) {
            ++j;
        }
        const uint32_t team_sz = j - i;
        std::unique_ptr<SpinBarrier> cbar(new (std::nothrow) SpinBarrier(team_sz));
        if (!cbar) {
            reset_to_failed_1t();
            return;
        }
        cbar->set_owner_pool(this);
        ccd_barriers_[ccd_idx] = std::move(cbar);
        ccd_thread_prefix_[ccd_idx] = prefix;
        prefix += team_sz;

        for (uint32_t local_id = 0u; local_id < team_sz; ++local_id) {
            const uint32_t tid = ccd_tids[i + local_id].tid;
            auto& ctx = contexts_[tid];
            ctx.global_tid = tid;
            ctx.num_threads = num_threads_;
            ctx.ccd_index = ccd_idx;
            ctx.num_active_ccds = num_active_ccds_;
            ctx.hardware_ccd_id = hw_ccd;
            ctx.local_tid = local_id;
            ctx.ccd_team_size = team_sz;
            ctx.cpu_id = assigned_cpus_[tid];
            ctx.ccd_barrier = ccd_barriers_[ccd_idx].get();
            ctx.global_barrier = global_barrier_.get();
        }
        ++ccd_idx;
        i = j;
    }

    ccd_local_order_.clear();
    ccd_local_prefix_threads_.clear();
    if (!ccd_local_order_.try_reserve(num_threads_) ||
        !ccd_local_ccd_rank_.try_assign(num_active_ccds_, 0u) ||
        !ccd_local_prefix_threads_.try_reserve(num_active_ccds_ + 1u) ||
        !ccd_local_prefix_threads_.try_push_back(0u)) {
        reset_to_failed_1t();
        return;
    }

    uint32_t local_ccd_rank = 0u;
    const int slot0_ccd = contexts_[0].hardware_ccd_id;
    slot0_hw_ccd_ = slot0_ccd;
    for (uint32_t tid = 0u; tid < num_threads_; ++tid) {
        const int cpu = assigned_cpus_[tid];
        if (cpu >= 0 && static_cast<size_t>(cpu) < cpu_to_ccd_lut_.size() &&
            cpu_to_ccd_lut_[static_cast<size_t>(cpu)] < 0) {
            cpu_to_ccd_lut_[static_cast<size_t>(cpu)] = contexts_[tid].hardware_ccd_id;
        }
    }
    const uint32_t slot0_ccd_idx = contexts_[0].ccd_index;
    ccd_local_ccd_rank_[slot0_ccd_idx] = local_ccd_rank++;
    (void)ccd_local_order_.try_push_back(0u);
    for (uint32_t i = 0u; i < num_threads_; ++i) {
        if (ccd_tids[i].hw_ccd == slot0_ccd && ccd_tids[i].tid != 0u) {
            (void)ccd_local_order_.try_push_back(ccd_tids[i].tid);
        }
    }
    (void)ccd_local_prefix_threads_.try_push_back(static_cast<uint32_t>(ccd_local_order_.size()));

    uint32_t scan_ccd_idx = 0u;
    for (uint32_t i = 0u; i < num_threads_;) {
        const int hw_ccd = ccd_tids[i].hw_ccd;
        uint32_t j = i;
        while (j < num_threads_ && ccd_tids[j].hw_ccd == hw_ccd) {
            ++j;
        }
        if (hw_ccd != slot0_ccd) {
            ccd_local_ccd_rank_[scan_ccd_idx] = local_ccd_rank++;
            for (uint32_t k = i; k < j; ++k) {
                if (ccd_tids[k].tid != 0u) {
                    (void)ccd_local_order_.try_push_back(ccd_tids[k].tid);
                }
            }
            (void)ccd_local_prefix_threads_.try_push_back(static_cast<uint32_t>(ccd_local_order_.size()));
        }
        ++scan_ccd_idx;
        i = j;
    }

    if ((num_threads_ > 1u || pin_caller_thread) && !fork_tracking_fn &&
        !ensure_fork_tracking_registered()) {
        (void)assigned_cpus_.try_resize(1u);
        num_threads_ = 1u;
        num_active_ccds_ = 1u;
        contexts_[0].num_threads = 1u;
        contexts_[0].ccd_index = 0u;
        contexts_[0].num_active_ccds = 1u;
        contexts_[0].local_tid = 0u;
        contexts_[0].ccd_team_size = 1u;
        contexts_[0].ccd_barrier = nullptr;
        contexts_[0].global_barrier = nullptr;
        pin_caller_thread = false;
        pin_caller_thread_ = false;
    }
    owner_pid_ = current_process_id();
    owner_fork_epoch_ = current_fork_epoch();

    std::atomic<uint32_t> ready{0};
    struct StartupRollback {
        PinnedThreadPool* self;
        std::atomic<uint32_t>& ready_ref;
        bool committed = false;
        ~StartupRollback() noexcept {
            if (!committed) {
                const uint32_t launched = self->launched_workers_;
                if (launched > 0u) {
                    while (ready_ref.load(std::memory_order_acquire) < launched) {
                        cpu_relax();
                    }
                    self->stop_.store(true, std::memory_order_release);
                    for (uint32_t w = 1u; w <= launched; ++w) {
                        auto& slot = self->worker_slots_[w];
                        slot.wake_epoch.fetch_add(1u, std::memory_order_seq_cst);
                        slot.wake_epoch.notify_one();
                    }
                    for (uint32_t i = 0u; i < launched; ++i) {
                        if (self->workers_[i].started) {
#if defined(__wasm__)
                            ((void)0);
#elif defined(_WIN32)
                            HANDLE h = reinterpret_cast<HANDLE>(self->workers_[i].handle);
                            if (h != nullptr) {
                                (void)WaitForSingleObject(h, INFINITE);
                                (void)CloseHandle(h);
                            }
#else
                            (void)pthread_join(self->workers_[i].handle, nullptr);
#endif
                            self->workers_[i].started = false;
                        }
                    }
                    self->launched_workers_ = 0u;
                    self->workers_.reset();
                }
                self->restore_caller_affinity();
                self->reset_to_failed_1t();
            }
        }
    } guard{this, ready};

    bool caller_pin_ok = !requested_pin_caller;
#if defined(__linux__)
    if (pin_caller_thread) {
        owner_pthread_ = pthread_self();
        size_t ncpus = static_cast<size_t>(CPU_SETSIZE);
        constexpr size_t kMaxCpus = size_t{1u} << 20u;
        while (ncpus <= kMaxCpus) {
            cpu_set_t* set = CPU_ALLOC(ncpus);
            if (!set) {
                break;
            }
            const size_t set_sz = CPU_ALLOC_SIZE(ncpus);
            CPU_ZERO_S(set_sz, set);
            const int rc = linux_sched_getaffinity_cb(set_sz, set, nullptr);
            if (rc == 0) {
                saved_caller_cpuset_ = set;
                saved_caller_cpuset_bytes_ = set_sz;
                caller_affinity_saved_ = true;
                break;
            }
            CPU_FREE(set);
            if (rc != EINVAL) {
                break;
            }
            ncpus *= 2u;
        }
        if (caller_affinity_saved_) {
            caller_pin_ok = pin_current_thread_to_cpu(assigned_cpus_[0]);
        }
    }
#else
    (void)pin_caller_thread;
#endif

    pinning_ok_.store(caller_pin_ok, std::memory_order_relaxed);
    if (num_threads_ > 1u) {
        workers_.reset(new (std::nothrow) WorkerThreadSlot[num_threads_ - 1u]());
        if (!workers_) {
            return;
        }
        for (uint32_t tid = 1u; tid < num_threads_; ++tid) {
            WorkerThreadSlot& wslot = workers_[launched_workers_];
            wslot.pool = this;
            wslot.ready = &ready;
            wslot.tid = tid;
            wslot.pin_caller = pin_caller_thread;
            wslot.started = false;
#if defined(__wasm__)
            return;
#elif defined(_WIN32)
            const uintptr_t h =
                _beginthreadex(nullptr, 0u, &PinnedThreadPool::worker_thread_entry, &wslot, 0u, nullptr);
            if (h == 0u) {
                return;
            }
            wslot.handle = h;
#else
            const int rc = pthread_create(&wslot.handle, nullptr,
                                          &PinnedThreadPool::worker_thread_entry, &wslot);
            if (rc != 0) {
                return;
            }
#endif
            wslot.started = true;
            ++launched_workers_;
        }
        while (ready.load(std::memory_order_acquire) < num_threads_ - 1u) {
            cpu_relax();
        }
        bool all_workers_pinned = true;
        for (uint32_t tid = 1u; tid < num_threads_; ++tid) {
            if (worker_slots_[tid].pinning_ok.load(std::memory_order_relaxed) == 0u) {
                all_workers_pinned = false;
                break;
            }
        }
        pinning_ok_.store(caller_pin_ok && all_workers_pinned, std::memory_order_relaxed);
    }
    guard.committed = true;
}

bool PinnedThreadPool::caller_on_slot0_ccd() const noexcept {
    if (num_active_ccds_ <= 1u || slot0_hw_ccd_ < 0) {
        return true;
    }
    const int cpu = current_cpu_id();
    if (cpu < 0 || static_cast<size_t>(cpu) >= cpu_to_ccd_lut_.size()) {
        return false;
    }
    return cpu_to_ccd_lut_[static_cast<size_t>(cpu)] == slot0_hw_ccd_;
}

void PinnedThreadPool::restore_caller_affinity() noexcept {
#if defined(__linux__)
    if (saved_caller_cpuset_ != nullptr) {
        if (!is_forked_child_cold() && caller_affinity_saved_ &&
            pthread_equal(pthread_self(), owner_pthread_)) {
            (void)set_current_affinity(saved_caller_cpuset_bytes_, saved_caller_cpuset_);
        }
        CPU_FREE(saved_caller_cpuset_);
        saved_caller_cpuset_ = nullptr;
        saved_caller_cpuset_bytes_ = 0;
        caller_affinity_saved_ = false;
    }
#endif
}

void PinnedThreadPool::abort_barriers() noexcept {
    if (global_barrier_) {
        global_barrier_->abort_local();
    }
    if (ccd_barriers_) {
        for (uint32_t i = 0u; i < num_active_ccds_; ++i) {
            if (ccd_barriers_[i]) {
                ccd_barriers_[i]->abort_local();
            }
        }
    }
}

void PinnedThreadPool::reset_barriers() noexcept {
    if (global_barrier_) {
        global_barrier_->reset();
    }
    if (ccd_barriers_) {
        for (uint32_t i = 0u; i < num_active_ccds_; ++i) {
            if (ccd_barriers_[i]) {
                ccd_barriers_[i]->reset();
            }
        }
    }
}

bool PinnedThreadPool::has_aborted_barriers() const noexcept {
    if (global_barrier_ && global_barrier_->is_aborted()) {
        return true;
    }
    if (ccd_barriers_) {
        for (uint32_t i = 0u; i < num_active_ccds_; ++i) {
            if (ccd_barriers_[i] && ccd_barriers_[i]->is_aborted()) {
                return true;
            }
        }
    }
    return false;
}

bool PinnedThreadPool::consume_aborted_barriers() noexcept {
    const bool any_aborted = has_aborted_barriers();
    if (any_aborted) {
        reset_barriers();
    }
    return any_aborted;
}

void PinnedThreadPool::complete_empty_dispatch() noexcept {
    uint32_t expected_idle = 0u;
    if (active_dispatches_.compare_exchange_strong(
            expected_idle, 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
        (void)consume_aborted_barriers();
        active_dispatches_.fetch_sub(1u, std::memory_order_release);
    }
}

bool PinnedThreadPool::begin_serial_dispatch() noexcept {
    const uint32_t prev = active_dispatches_.fetch_add(1u, std::memory_order_acq_rel);
    const bool outermost = (prev == 0u);
    if (outermost) {
        (void)consume_aborted_barriers();
    }
    return outermost;
}

bool PinnedThreadPool::end_serial_dispatch(bool outermost) noexcept {
    if (outermost) {
        const bool aborted = consume_aborted_barriers();
        active_dispatches_.fetch_sub(1u, std::memory_order_acq_rel);
        return !aborted;
    }
    const bool aborted = has_aborted_barriers();
    active_dispatches_.fetch_sub(1u, std::memory_order_acq_rel);
    return !aborted;
}

PinnedThreadPool::~PinnedThreadPool() {
    if (launched_workers_ > 0u) {
        if (!is_forked_child_cold()) {
            stop_.store(true, std::memory_order_release);
            for (uint32_t tid = 1u; tid <= launched_workers_; ++tid) {
                auto& slot = worker_slots_[tid];
                slot.wake_epoch.fetch_add(1u, std::memory_order_seq_cst);
                slot.wake_epoch.notify_one();
            }
            for (uint32_t i = 0u; i < launched_workers_; ++i) {
                if (workers_[i].started) {
#if defined(__wasm__)
                    ((void)0);
#elif defined(_WIN32)
                    HANDLE h = reinterpret_cast<HANDLE>(workers_[i].handle);
                    if (h != nullptr) {
                        (void)WaitForSingleObject(h, INFINITE);
                        (void)CloseHandle(h);
                    }
#else
                    (void)pthread_join(workers_[i].handle, nullptr);
#endif
                    workers_[i].started = false;
                }
            }
        }
        // In a forked child, worker OS threads vanished at fork(): skipping pthread_join() avoids
        // UB on stale pthread_t handles while workers_.reset() frees WorkerThreadSlot[] (0 leaks).
        launched_workers_ = 0u;
        workers_.reset();
    }
    restore_caller_affinity();
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((aligned(64)))
#endif
void PinnedThreadPool::worker_loop(uint32_t tid,
                                   bool pin_caller_thread,
                                   std::atomic<uint32_t>& ready) noexcept {
    const uint64_t spin_window = spin_hold_ns_;
    constexpr int kSpinCheckChunk = 128;
    const ThreadContext& ctx = contexts_[tid];
    WorkerSlot& slot = worker_slots_[tid];
    const bool allow_evict = !pin_caller_thread;

    // BUG-06: Pre-allocate reusable cpu_set_t ONCE at worker startup (zero hot-path
    // CPU_ALLOC/CPU_FREE even when assigned or alternate CPU IDs >= CPU_SETSIZE) and
    // track pinning_ok cleanly so EPERM/EACCES never spams futile repin syscalls.
    bool worker_pinning_ok = false;
#if defined(__linux__)
    const int max_pin_cpu = std::max(max_pin_cpu_, assigned_cpus_[tid]);
    ReusableCpuSet pin_set(max_pin_cpu);
    int pin_err = 0;
    worker_pinning_ok = pin_set.pin_single(assigned_cpus_[tid], &pin_err);
    (void)pin_caller_thread;
    (void)pin_err;
#else
    (void)pin_caller_thread;
# if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
# endif
#endif
#if !defined(__linux__)
    const bool oversub_pool = (num_threads_ > online_cpus_);
    const bool full_machine_pool = (num_threads_ >= online_cpus_);
    const uint64_t default_unpinned_spin =
        oversub_pool ? 6000ULL : (full_machine_pool ? 50000ULL : 300000ULL);
    const uint64_t eff_spin_window =
        (worker_pinning_ok || explicit_spin_hold_) ? spin_window : default_unpinned_spin;
    const uint64_t default_unpinned_yield =
        oversub_pool ? 3000ULL : (full_machine_pool ? 35000ULL : eff_spin_window);
    const uint64_t worker_yield_after_ns =
        worker_pinning_ok ? spin_window : std::min<uint64_t>(eff_spin_window, default_unpinned_yield);
#endif
    slot.pinning_ok.store(worker_pinning_ok ? uint8_t{1u} : uint8_t{0u},
                          std::memory_order_relaxed);
    slot.last_cpu.store(current_cpu_id(), std::memory_order_relaxed);
    ready.fetch_add(1u, std::memory_order_release);

    uint32_t seen_epoch = 0;
    // Sleep immediately at pool creation until the first dispatch arrives so newly created
    // workers do not generate 100% fake spin load on the caller's CCD during plan setup
    // (which can prompt Linux EEVDF to migrate an unpinned caller off its CCD).
    bool skip_next_spin = true;

    for (;;) {
        bool woke = (slot.wake_epoch.load(std::memory_order_acquire) != seen_epoch);
#if defined(__linux__)
        const bool can_spin_now = (spin_window > 0ULL);
#else
        const bool can_spin_now = (eff_spin_window > 0ULL);
#endif
        if (!woke && !skip_next_spin && can_spin_now) {
            const uint64_t t_start = read_spin_clock_ns();
#if defined(__linux__)
            for (;;) {
                for (int s = 0; s < kSpinCheckChunk; ++s) {
                    if (slot.wake_epoch.load(std::memory_order_acquire) != seen_epoch) {
                        woke = true;
                        break;
                    }
                    cpu_relax();
                }
                if (woke) {
                    break;
                }
                if ((read_spin_clock_ns() - t_start) >= spin_window) {
                    break;
                }
            }
#else
            uint64_t elapsed_ns = 0ULL;
            for (;;) {
                if (!worker_pinning_ok && elapsed_ns >= worker_yield_after_ns) {
                    #if defined(__wasm__)
            cpu_relax();
#else
            std::this_thread::yield();
#endif
                }
                for (int s = 0; s < kSpinCheckChunk; ++s) {
                    if (slot.wake_epoch.load(std::memory_order_acquire) != seen_epoch) {
                        woke = true;
                        break;
                    }
                    cpu_relax();
                }
                if (woke) {
                    break;
                }
                elapsed_ns = read_spin_clock_ns() - t_start;
                if (elapsed_ns >= eff_spin_window) {
                    break;
                }
            }
#endif
        }
        skip_next_spin = false;
        if (!woke) {
            slot.sleeping.store(1u, std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            while (slot.wake_epoch.load(std::memory_order_acquire) == seen_epoch) {
                slot.wake_epoch.wait(seen_epoch, std::memory_order_acquire);
            }
            slot.sleeping.store(0u, std::memory_order_relaxed);
        }
        seen_epoch = slot.wake_epoch.load(std::memory_order_acquire);
        if (stop_.load(std::memory_order_acquire)) {
            return;
        }
        const int exec_cpu = current_cpu_id();
        slot.last_cpu.store(exec_cpu, std::memory_order_relaxed);
#if defined(CHEETAH_ENABLE_POOL_DIAG)
        const bool diag_trace = slot.diag_trace_active;
        if (diag_trace) {
            slot.diag_exec_cpu = exec_cpu;
            slot.diag_start_ns = read_spin_clock_ns();
        }
#endif
        current_fn_(current_data_, slot.task_rank, slot.task_count, ctx);
#if defined(CHEETAH_ENABLE_POOL_DIAG)
        if (diag_trace) {
            slot.diag_done_ns = read_spin_clock_ns();
        }
#endif
        slot.done_epoch.store(seen_epoch, std::memory_order_seq_cst);
        const bool caller_was_waiting = (slot.caller_waiting.load(std::memory_order_seq_cst) != 0u);
        if (caller_was_waiting) {
            slot.done_epoch.notify_one();
        }
        if (slot.evict_cpu.load(std::memory_order_relaxed) >= 0) {
            const int avoid_cpu = slot.evict_cpu.exchange(-1, std::memory_order_relaxed);
            const int my_cpu = current_cpu_id();
            auto same_phys_core = [&](int a, int b) noexcept -> bool {
                if (a < 0 || b < 0) return false;
                if (a == b) return true;
                if (static_cast<size_t>(a) < cpu_to_core_lut_.size() &&
                    static_cast<size_t>(b) < cpu_to_core_lut_.size()) {
                    const int ca = cpu_to_core_lut_[static_cast<size_t>(a)];
                    const int cb = cpu_to_core_lut_[static_cast<size_t>(b)];
                    return ca >= 0 && ca == cb;
                }
                return false;
            };
            if (avoid_cpu >= 0 && same_phys_core(my_cpu, avoid_cpu)) {
                bool migrated = false;
#if defined(__linux__)
                if (allow_evict && worker_pinning_ok) {
                    constexpr int kVacantBusy = -2;
                    int free_cpu = vacant_cpu_.load(std::memory_order_acquire);
                    // Preserve CCD L3 & ccd_barrier locality: only swap into vacant_cpu_ when
                    // it resides on the same hardware CCD as this worker! Allow moving off an
                    // exact logical collision onto a vacant sibling under SmtPackedByCcd.
                    auto on_my_ccd = [&](int c) noexcept -> bool {
                        if (c < 0) return false;
                        if (num_active_ccds_ <= 1u) return true;
                        if (static_cast<size_t>(c) < cpu_to_ccd_lut_.size()) {
                            return cpu_to_ccd_lut_[static_cast<size_t>(c)] == ctx.hardware_ccd_id;
                        }
                        return false;
                    };
                    auto is_better_target = [&](int c) noexcept -> bool {
                        return !same_phys_core(c, avoid_cpu) ||
                               (my_cpu == avoid_cpu && c != avoid_cpu);
                    };
                    while (free_cpu >= 0 && is_better_target(free_cpu) && on_my_ccd(free_cpu)) {
                        // Transactionally claim vacant_cpu_ via kVacantBusy so a failed pin_single
                        // never loses the vacant slot or double-pins two workers on one core!
                        if (vacant_cpu_.compare_exchange_weak(
                                free_cpu, kVacantBusy,
                                std::memory_order_acq_rel, std::memory_order_acquire)) {
                            int ev_err = 0;
                            if (pin_set.pin_single(free_cpu, &ev_err)) {
                                slot.last_cpu.store(free_cpu, std::memory_order_relaxed);
                                migrated = true;
# if defined(CHEETAH_ENABLE_POOL_DIAG)
                                g_pool_diag.evictions.fetch_add(1u, std::memory_order_relaxed);
# endif
                            } else if (ev_err == EPERM || ev_err == EACCES) {
                                worker_pinning_ok = false;
                                slot.pinning_ok.store(0u, std::memory_order_relaxed);
                                pinning_ok_.store(false, std::memory_order_relaxed);
                            }
                            vacant_cpu_.store(migrated ? my_cpu : free_cpu,
                                              std::memory_order_release);
                            break;
                        }
                    }
                }
#else
                (void)allow_evict;
#endif
                if (!migrated && caller_was_waiting) {
                    skip_next_spin = true;
                }
            }
        }
    }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((aligned(64)))
#endif
bool PinnedThreadPool::dispatch_subset_erased(uint32_t active_t,
                                              ErasedSubsetTaskFn fn,
                                              void* user_data) noexcept {
    if (!init_ok_ || active_t <= 1u || num_threads_ <= 1u || is_forked_child()) {
        return false;
    }
    const uint32_t nt = std::min<uint32_t>(active_t, num_threads_);
    uint32_t expected_idle = 0u;
    if (!active_dispatches_.compare_exchange_strong(
            expected_idle, 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
        return false;
    }
    (void)consume_aborted_barriers();
#if defined(CHEETAH_ENABLE_POOL_DIAG)
    g_pool_diag.dispatch_calls.fetch_add(1u, std::memory_order_relaxed);
    g_pool_diag.worker_wakeups.fetch_add(static_cast<uint64_t>(nt - 1u),
                                         std::memory_order_relaxed);
    bool diag_trace = g_pool_diag.trace_enabled.load(std::memory_order_acquire);
    InternalPoolTrace local_trace{};
    if (diag_trace) {
        if (!local_trace.ranks.try_resize(nt)) {
            diag_trace = false;
        } else {
            local_trace.active_threads = nt;
            local_trace.caller_cpu = current_cpu_id();
            local_trace.dispatch_start_ns = read_spin_clock_ns();
            local_trace.ranks[0].rank = 0u;
            local_trace.ranks[0].tid = 0u;
            local_trace.ranks[0].cpu_id = local_trace.caller_cpu;
            local_trace.ranks[0].wake_send_ns = local_trace.dispatch_start_ns;
        }
    }
#endif
    current_fn_ = fn;
    current_data_ = user_data;

    // `nt >= 2u` is guaranteed above; use `do { ... } while (++k < nt)` across all three
    // worker loops so compilers never peel a dead `nt <= 1` bypass duplicating `fn(...)`.
    // Publish wake_epoch across all active workers with release stores first, then execute
    // ONE shared seq_cst Dekker fence before checking sleeping flags (cutting (nt-1) serial
    // MFENCE/XCHG stalls down to 1 fence while keeping 100% race-free wake-vs-sleep order).
    {
        uint32_t k = 1u;
        do {
            const uint32_t tid = ccd_local_order_[k];
            WorkerSlot& slot = worker_slots_[tid];
            slot.task_rank = k;
            slot.task_count = nt;
            const uint32_t target = slot.target_epoch + 1u;
            slot.target_epoch = target;
#if defined(CHEETAH_ENABLE_POOL_DIAG)
            slot.diag_trace_active = diag_trace;
            if (diag_trace) {
                local_trace.ranks[k].rank = k;
                local_trace.ranks[k].tid = tid;
                local_trace.ranks[k].wake_send_ns = read_spin_clock_ns();
            }
#endif
            slot.wake_epoch.store(target, std::memory_order_release);
        } while (++k < nt);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    {
        uint32_t k = 1u;
        do {
            const uint32_t tid = ccd_local_order_[k];
            WorkerSlot& slot = worker_slots_[tid];
            if (slot.sleeping.load(std::memory_order_relaxed) != 0u) {
#if defined(CHEETAH_ENABLE_POOL_DIAG)
                g_pool_diag.futex_wakeups.fetch_add(1u, std::memory_order_relaxed);
                if (diag_trace) {
                    local_trace.ranks[k].futex_woke = 1u;
                }
#endif
                slot.wake_epoch.notify_one();
            }
        } while (++k < nt);
    }
#if defined(CHEETAH_ENABLE_POOL_DIAG)
    if (diag_trace) {
        local_trace.ranks[0].start_ns = read_spin_clock_ns();
    }
#endif
    fn(user_data, 0u, nt, std::as_const(contexts_[0]));
#if defined(CHEETAH_ENABLE_POOL_DIAG)
    if (diag_trace) {
        const uint64_t t_caller_done = read_spin_clock_ns();
        local_trace.ranks[0].done_ns = t_caller_done;
        local_trace.ranks[0].join_seen_ns = t_caller_done;
    }
#endif

#if defined(__SANITIZE_THREAD__)
    constexpr uint32_t kDoneFastChunk = 64u;
    constexpr bool kDoneClockBound = false;
    constexpr uint32_t kSameCpuSpinThreshold = 0u;
#elif defined(__has_feature)
# if __has_feature(thread_sanitizer)
    constexpr uint32_t kDoneFastChunk = 64u;
    constexpr bool kDoneClockBound = false;
    constexpr uint32_t kSameCpuSpinThreshold = 0u;
# else
    constexpr uint32_t kDoneFastChunk = 128u;
    constexpr bool kDoneClockBound = true;
    constexpr uint32_t kSameCpuSpinThreshold = 256u;
# endif
#else
    constexpr uint32_t kDoneFastChunk = 128u;
    constexpr bool kDoneClockBound = true;
    constexpr uint32_t kSameCpuSpinThreshold = 256u;
#endif
    const int cached_caller_cpu = (!pin_caller_thread_) ? current_cpu_id() : -1;
    const int cached_caller_core =
        (cached_caller_cpu >= 0 &&
         static_cast<size_t>(cached_caller_cpu) < cpu_to_core_lut_.size())
            ? cpu_to_core_lut_[static_cast<size_t>(cached_caller_cpu)]
            : -1;
    uint32_t k = 1u;
    do {
        const uint32_t tid = ccd_local_order_[k];
        WorkerSlot& slot = worker_slots_[tid];
        const uint32_t target = slot.target_epoch;
        uint32_t cur = slot.done_epoch.load(std::memory_order_acquire);
        bool same_cpu = false;
        if (!pin_caller_thread_ && cached_caller_cpu >= 0) {
            const int w_cpu = slot.last_cpu.load(std::memory_order_relaxed);
            if (w_cpu == cached_caller_cpu) {
                same_cpu = true;
            } else if (cached_caller_core >= 0 && w_cpu >= 0 &&
                       static_cast<size_t>(w_cpu) < cpu_to_core_lut_.size()) {
                same_cpu = (cpu_to_core_lut_[static_cast<size_t>(w_cpu)] == cached_caller_core);
            }
        }
        if (cur != target) {
            if (same_cpu || !kDoneClockBound) {
                const uint32_t spin_limit = same_cpu ? kSameCpuSpinThreshold : kDoneFastChunk;
                uint32_t spins = 0u;
                while (cur != target && spins < spin_limit) {
                    ++spins;
                    cpu_relax();
                    cur = slot.done_epoch.load(std::memory_order_acquire);
                }
            } else {
                for (uint32_t s = 0u; cur != target && s < kDoneFastChunk; ++s) {
                    cpu_relax();
                    cur = slot.done_epoch.load(std::memory_order_acquire);
                }
                if (cur != target) {
#if defined(__linux__)
                    const uint64_t spin_window = waiter_spin_window_ns();
                    const uint64_t t_start = read_spin_clock_ns();
                    while (cur != target) {
                        for (uint32_t s = 0u; cur != target && s < kDoneFastChunk; ++s) {
                            cpu_relax();
                            cur = slot.done_epoch.load(std::memory_order_acquire);
                        }
                        if (cur == target || (read_spin_clock_ns() - t_start) >= spin_window) {
                            break;
                        }
                    }
#else
                    const bool is_pinned = pinning_ok_.load(std::memory_order_relaxed);
                    const bool oversub_disp = !is_pinned && (nt > online_cpus_);
                    const bool full_machine_disp = !is_pinned && (nt >= online_cpus_);
                    const uint64_t spin_window =
                        is_pinned ? waiter_spin_window_ns()
                                  : (oversub_disp ? 6000ULL
                                                  : (full_machine_disp ? 50000ULL
                                                                       : waiter_spin_window_ns()));
                    const uint64_t yield_after_ns =
                        is_pinned ? spin_window
                                  : (oversub_disp ? 3000ULL
                                                  : (full_machine_disp ? 35000ULL : spin_window));
                    const uint64_t t_start = read_spin_clock_ns();
                    uint64_t elapsed_ns = 0ULL;
                    while (cur != target) {
                        if (!is_pinned && elapsed_ns >= yield_after_ns) {
                            #if defined(__wasm__)
            cpu_relax();
#else
            std::this_thread::yield();
#endif
                        }
                        for (uint32_t s = 0u; cur != target && s < kDoneFastChunk; ++s) {
                            cpu_relax();
                            cur = slot.done_epoch.load(std::memory_order_acquire);
                        }
                        if (cur == target) {
                            break;
                        }
                        elapsed_ns = read_spin_clock_ns() - t_start;
                        if (elapsed_ns >= spin_window) {
                            break;
                        }
                    }
#endif
                }
            }
            if (cur != target) {
                slot.evict_cpu.store(current_cpu_id(), std::memory_order_relaxed);
                slot.caller_waiting.store(1u, std::memory_order_seq_cst);
                for (;;) {
                    cur = slot.done_epoch.load(std::memory_order_seq_cst);
                    if (cur == target) {
                        break;
                    }
                    slot.done_epoch.wait(cur, std::memory_order_acquire);
                }
                slot.caller_waiting.store(0u, std::memory_order_relaxed);
            } else if (same_cpu) {
                slot.evict_cpu.store(cached_caller_cpu, std::memory_order_relaxed);
            }
        } else if (same_cpu) {
            slot.evict_cpu.store(cached_caller_cpu, std::memory_order_relaxed);
        }

#if defined(CHEETAH_ENABLE_POOL_DIAG)
        if (diag_trace) {
            local_trace.ranks[k].cpu_id = slot.diag_exec_cpu;
            local_trace.ranks[k].start_ns = slot.diag_start_ns;
            local_trace.ranks[k].done_ns = slot.diag_done_ns;
            local_trace.ranks[k].join_seen_ns = read_spin_clock_ns();
        }
#endif
    } while (++k < nt);
#if defined(CHEETAH_ENABLE_POOL_DIAG)
    if (diag_trace) {
        local_trace.join_complete_ns = read_spin_clock_ns();
        PoolTraceLockGuard lock;
        g_pool_last_trace = std::move(local_trace);
    }
#endif
    const bool aborted = consume_aborted_barriers();
    active_dispatches_.fetch_sub(1u, std::memory_order_release);
    return !aborted;
}

}  // namespace cheetah_core
