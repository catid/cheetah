#include "fafft/topology.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iterator>
#include <map>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>

#if defined(__linux__)
# include <dirent.h>
# include <sched.h>
# include <sys/mman.h>
# include <unistd.h>
#elif defined(_WIN32)
# include <malloc.h>
#endif

#if (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
# include <x86intrin.h>
#endif

namespace fafft {

namespace {

#if defined(__linux__)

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

bool read_sysfs_int(const std::string& path, int& out) {
    std::string s;
    if (!read_sysfs_string(path, s)) {
        return false;
    }
    try {
        out = std::stoi(s);
        return true;
    } catch (...) {
        return false;
    }
}

size_t parse_cache_size_bytes(const std::string& s) {
    if (s.empty()) {
        return 0;
    }
    size_t idx = 0;
    const unsigned long long val = std::stoull(s, &idx);
    size_t mult = 1;
    if (idx < s.size()) {
        const char u = static_cast<char>(std::toupper(static_cast<unsigned char>(s[idx])));
        if (u == 'K') {
            mult = 1024ULL;
        } else if (u == 'M') {
            mult = 1024ULL * 1024ULL;
        } else if (u == 'G') {
            mult = 1024ULL * 1024ULL * 1024ULL;
        }
    }
    return static_cast<size_t>(val) * mult;
}

std::vector<int> list_online_cpus() {
    std::vector<int> cpus;
    DIR* dir = opendir("/sys/devices/system/cpu");
    if (!dir) {
        return cpus;
    }
    while (dirent* ent = readdir(dir)) {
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
        const int cpu = std::atoi(name + 3);
        int online = 1;
        if (read_sysfs_int("/sys/devices/system/cpu/" + std::string(name) + "/online", online)) {
            if (online == 0) {
                continue;
            }
        }
        cpus.push_back(cpu);
    }
    closedir(dir);
    std::sort(cpus.begin(), cpus.end());
    return cpus;
}

std::vector<int> query_allowed_cpus(int max_cpu_hint) {
    std::vector<int> allowed;
    const size_t ncpus = static_cast<size_t>(std::max<int>(CPU_SETSIZE, max_cpu_hint + 1));
    cpu_set_t* set = CPU_ALLOC(ncpus);
    if (!set) {
        return allowed;
    }
    const size_t set_sz = CPU_ALLOC_SIZE(ncpus);
    CPU_ZERO_S(set_sz, set);
    if (sched_getaffinity(0, set_sz, set) == 0) {
        for (size_t c = 0; c < ncpus; ++c) {
            if (CPU_ISSET_S(c, set_sz, set)) {
                allowed.push_back(static_cast<int>(c));
            }
        }
    }
    CPU_FREE(set);
    return allowed;
}

std::vector<int> intersect_with_affinity(const std::vector<int>& online) {
    if (online.empty()) {
        return online;
    }
    const std::vector<int> allowed = query_allowed_cpus(online.back());
    if (allowed.empty()) {
        return online;
    }
    std::vector<int> out;
    out.reserve(std::min(online.size(), allowed.size()));
    std::set_intersection(online.begin(), online.end(),
                          allowed.begin(), allowed.end(),
                          std::back_inserter(out));
    return out.empty() ? online : out;
}

std::map<int, int> discover_cpu_to_numa(int& num_numa_nodes_out) {
    std::map<int, int> cpu_numa;
    int count = 0;
    DIR* dir = opendir("/sys/devices/system/node");
    if (!dir) {
        num_numa_nodes_out = 1;
        return cpu_numa;
    }
    while (dirent* ent = readdir(dir)) {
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
        const int node_id = std::atoi(name + 4);
        std::string cpulist;
        if (read_sysfs_string("/sys/devices/system/node/" + std::string(name) + "/cpulist", cpulist)) {
            ++count;
            for (int c : parse_cpu_list(cpulist.c_str())) {
                cpu_numa[c] = node_id;
            }
        }
    }
    closedir(dir);
    num_numa_nodes_out = (count > 0) ? count : 1;
    return cpu_numa;
}

#endif  // defined(__linux__)

HardwareTopology make_fallback_topology() {
    HardwareTopology topo{};
    const unsigned hc = std::max(1u, std::thread::hardware_concurrency());
    topo.num_logical_cpus = static_cast<int>(hc);
    topo.num_physical_cores = static_cast<int>(hc);
    topo.num_ccds = 1;
    topo.num_numa_nodes = 1;
    topo.smt_enabled = false;
    topo.caches.cache_line_bytes = 64;
    CcdDomain ccd{};
    ccd.ccd_id = 0;
    for (int c = 0; c < topo.num_logical_cpus; ++c) {
        PhysicalCoreInfo core{};
        core.physical_core_id = c;
        core.ccd_id = 0;
        core.numa_node = 0;
        core.primary_cpu = c;
        core.smt_sibling_cpu = -1;
        topo.cores.push_back(core);
        ccd.physical_core_indices.push_back(c);
        ccd.primary_cpus.push_back(c);
        ccd.all_cpus.push_back(c);
    }
    topo.ccds.push_back(std::move(ccd));
    return topo;
}

// Portable ~15 ms spin-hold deadline helper for worker_loop (zero syscalls on x86/ARM64).
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
inline uint64_t read_spin_clock() noexcept {
    return __rdtsc();
}
inline uint64_t spin_hold_window_ticks() noexcept {
    return 50000000ULL;  // ~15 ms at ~3.2 GHz TSC
}
#elif defined(__aarch64__) && !defined(_MSC_VER)
inline uint64_t read_spin_clock() noexcept {
    uint64_t v = 0;
    __asm__ __volatile__("mrs %0, cntvct_el0" : "=r"(v));
    return v;
}
inline uint64_t spin_hold_window_ticks() noexcept {
    uint64_t freq = 0;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(freq));
    if (freq == 0u) return 360000ULL;
    return (freq * 15ULL) / 1000ULL;  // exact 15 ms on Pi / Apple Silicon / Graviton
}
#else
inline uint64_t read_spin_clock() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}
inline uint64_t spin_hold_window_ticks() noexcept {
    return 15000000ULL;  // 15 ms in nanoseconds
}
#endif

}  // namespace

std::vector<int> parse_cpu_list(const char* text) {
    std::vector<int> out;
    if (!text) {
        return out;
    }
    const char* p = text;
    while (*p != '\0') {
        while (*p != '\0' && (std::isspace(static_cast<unsigned char>(*p)) || *p == ',')) {
            ++p;
        }
        if (*p == '\0') {
            break;
        }
        char* end1 = nullptr;
        long lo = std::strtol(p, &end1, 10);
        if (end1 == p) {
            break;
        }
        p = end1;
        if (*p == '-') {
            ++p;
            char* end2 = nullptr;
            long hi = std::strtol(p, &end2, 10);
            if (end2 == p) {
                break;
            }
            p = end2;
            for (long c = lo; c <= hi; ++c) {
                out.push_back(static_cast<int>(c));
            }
        } else {
            out.push_back(static_cast<int>(lo));
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

HardwareTopology discover_topology() {
#if !defined(__linux__)
    return make_fallback_topology();
#else
    HardwareTopology topo{};
    std::vector<int> cpus = intersect_with_affinity(list_online_cpus());
    if (cpus.empty()) {
        return make_fallback_topology();
    }

    topo.num_logical_cpus = static_cast<int>(cpus.size());
    const auto cpu_numa = discover_cpu_to_numa(topo.num_numa_nodes);

    std::map<int, std::string> cpu_l3_key;
    std::map<std::string, size_t> l3_key_size;
    std::map<std::string, std::vector<int>> l3_groups;

    for (int c : cpus) {
        const std::string cache_root = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cache";
        DIR* cdir = opendir(cache_root.c_str());
        if (!cdir) {
            continue;
        }
        while (dirent* ent = readdir(cdir)) {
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
            } else if (level == 2 && topo.caches.l2_bytes == 0) {
                topo.caches.l2_bytes = bytes;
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
        closedir(cdir);
    }

    std::vector<std::pair<int, std::string>> sorted_l3;
    for (auto& [key, members] : l3_groups) {
        std::sort(members.begin(), members.end());
        sorted_l3.emplace_back(members.front(), key);
    }
    std::sort(sorted_l3.begin(), sorted_l3.end());

    std::map<std::string, int> l3_key_to_ccd;
    if (sorted_l3.empty()) {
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
        cores.push_back(info);
    }

    std::sort(cores.begin(), cores.end(), [](const PhysicalCoreInfo& a, const PhysicalCoreInfo& b) {
        if (a.ccd_id != b.ccd_id) return a.ccd_id < b.ccd_id;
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
    const std::vector<int> allowed = query_allowed_cpus(max_cpu);
    if (allowed.empty()) {
        return base;
    }
    auto is_allowed = [&](int cpu) -> bool {
        return std::binary_search(allowed.begin(), allowed.end(), cpu);
    };

    HardwareTopology out{};
    out.caches = base.caches;
    out.num_numa_nodes = base.num_numa_nodes;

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
        // Fallback if current affinity contains CPUs absent from cached base topology.
        return discover_topology();
    }

    for (auto& ccd : out.ccds) {
        ccd.all_cpus = ccd.primary_cpus;
        ccd.all_cpus.insert(ccd.all_cpus.end(), ccd.smt_cpus.begin(), ccd.smt_cpus.end());
    }
    out.num_logical_cpus = total_logical;
    out.num_physical_cores = static_cast<int>(out.cores.size());
    out.num_ccds = static_cast<int>(out.ccds.size());
    return out;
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

std::vector<int> HardwareTopology::select_cpus(int num_threads, PinningPolicy policy) const {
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
        case PinningPolicy::PhysicalPackedByCcd: {
            for (const auto& ccd : ccds) {
                for (int c : ccd.primary_cpus) push_if_room(c);
            }
            for (const auto& ccd : ccds) {
                for (int c : ccd.smt_cpus) push_if_room(c);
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
        return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
    }
    const size_t ncpus = static_cast<size_t>(cpu_id) + 1u;
    cpu_set_t* set = CPU_ALLOC(ncpus);
    if (!set) {
        return false;
    }
    const size_t set_sz = CPU_ALLOC_SIZE(ncpus);
    CPU_ZERO_S(set_sz, set);
    CPU_SET_S(static_cast<size_t>(cpu_id), set_sz, set);
    const int rc = pthread_setaffinity_np(pthread_self(), set_sz, set);
    CPU_FREE(set);
    return rc == 0;
#else
    (void)cpu_id;
    return false;
#endif
}

int current_cpu_id() noexcept {
#if defined(__linux__)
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

AlignedBuffer allocate_aligned_buffer(size_t size_bytes, bool use_hugepage, bool populate) {
    AlignedBuffer buf{};
    if (size_bytes == 0) {
        return buf;
    }

    constexpr size_t kPageSize = 4096;
#if defined(__linux__)
    constexpr size_t kHugePageSize = 2ULL * 1024ULL * 1024ULL;
    if (size_bytes > (static_cast<size_t>(-1) - 2u * kHugePageSize)) {
        throw std::bad_alloc();
    }
    const size_t rounded = (size_bytes + kPageSize - 1u) & ~(kPageSize - 1u);

    if (use_hugepage && rounded >= kHugePageSize) {
        const size_t hp_rounded = (size_bytes + kHugePageSize - 1u) & ~(kHugePageSize - 1u);
        const size_t raw_len = hp_rounded + kHugePageSize;
        void* raw = mmap(nullptr, raw_len, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) {
            throw std::bad_alloc();
        }
        const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
        const uintptr_t aligned_addr = (raw_addr + kHugePageSize - 1u) & ~(kHugePageSize - 1u);
        auto* aligned_ptr = reinterpret_cast<uint8_t*>(aligned_addr);

        bool advised = false;
# if defined(MADV_HUGEPAGE)
        advised = (madvise(aligned_ptr, hp_rounded, MADV_HUGEPAGE) == 0);
# endif
        if (populate) {
            for (size_t off = 0; off < hp_rounded; off += kPageSize) {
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
        throw std::bad_alloc();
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
    if (size_bytes > (static_cast<size_t>(-1) - kPageSize)) {
        throw std::bad_alloc();
    }
    const size_t rounded = (size_bytes + kPageSize - 1u) & ~(kPageSize - 1u);
    void* raw = nullptr;
# if defined(_WIN32)
    raw = _aligned_malloc(rounded, kPageSize);
    if (!raw) {
        throw std::bad_alloc();
    }
# else
    if (posix_memalign(&raw, kPageSize, rounded) != 0 || !raw) {
        throw std::bad_alloc();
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
// PinnedThreadPool Implementation
// ============================================================================

PinnedThreadPool::PinnedThreadPool(int num_threads,
                                   PinningPolicy policy,
                                   const HardwareTopology* topo,
                                   bool pin_caller_thread) {
    HardwareTopology discovered;
    const HardwareTopology& t = topo ? *topo : (discovered = discover_topology());
    const auto cpus = t.select_cpus(num_threads, policy);
    init_pool(cpus, t, pin_caller_thread);
}

PinnedThreadPool::PinnedThreadPool(const std::vector<int>& explicit_cpus,
                                   const HardwareTopology* topo,
                                   bool pin_caller_thread) {
    HardwareTopology discovered;
    const HardwareTopology& t = topo ? *topo : (discovered = discover_topology());
    if (explicit_cpus.empty()) {
        init_pool(t.select_cpus(1, PinningPolicy::PhysicalPackedByCcd), t, pin_caller_thread);
    } else {
        init_pool(explicit_cpus, t, pin_caller_thread);
    }
}

void PinnedThreadPool::init_pool(const std::vector<int>& cpus,
                                 const HardwareTopology& topo,
                                 bool pin_caller_thread) {
    assigned_cpus_ = cpus;
    num_threads_ = static_cast<uint32_t>(assigned_cpus_.size());
    if (num_threads_ == 0) {
        assigned_cpus_.push_back(0);
        num_threads_ = 1;
    }

    // When the caller thread is not pinned (library mode), avoid pinning a
    // worker onto the caller's current CPU (e.g. num_threads == allowed CPUs
    // under cgroups/taskset) by swapping the caller's CPU into slot 0.
    if (!pin_caller_thread && num_threads_ > 1u) {
        const int caller_cpu = current_cpu_id();
        if (caller_cpu >= 0) {
            for (uint32_t tid = 1u; tid < num_threads_; ++tid) {
                if (assigned_cpus_[tid] == caller_cpu) {
                    std::swap(assigned_cpus_[0], assigned_cpus_[tid]);
                    break;
                }
            }
        }
    }

    std::map<int, std::vector<uint32_t>> hw_ccd_to_tids;
    for (uint32_t tid = 0; tid < num_threads_; ++tid) {
        const int hw_ccd = topo.cpu_to_ccd(assigned_cpus_[tid]);
        hw_ccd_to_tids[hw_ccd].push_back(tid);
    }

    num_active_ccds_ = static_cast<uint32_t>(hw_ccd_to_tids.size());
    ccd_barriers_.reserve(num_active_ccds_);
    ccd_thread_prefix_.resize(num_active_ccds_, 0);
    global_barrier_ = std::make_unique<SpinBarrier>(num_threads_);
    contexts_.resize(num_threads_);
    worker_done_ = std::make_unique<WorkerDoneSlot[]>(num_threads_);

    uint32_t ccd_idx = 0;
    uint32_t prefix = 0;
    for (const auto& [hw_ccd, tids] : hw_ccd_to_tids) {
        const uint32_t team_sz = static_cast<uint32_t>(tids.size());
        ccd_barriers_.push_back(std::make_unique<SpinBarrier>(team_sz));
        ccd_thread_prefix_[ccd_idx] = prefix;
        prefix += team_sz;

        for (uint32_t local_id = 0; local_id < team_sz; ++local_id) {
            const uint32_t tid = tids[local_id];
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
    }

#if defined(__linux__)
    if (pin_caller_thread) {
        owner_pthread_ = pthread_self();
        CPU_ZERO(&saved_caller_cpuset_);
        if (pthread_getaffinity_np(owner_pthread_, sizeof(saved_caller_cpuset_),
                                   &saved_caller_cpuset_) == 0) {
            caller_affinity_saved_ = true;
        }
        (void)pin_current_thread_to_cpu(assigned_cpus_[0]);
    }
#else
    (void)pin_caller_thread;
#endif

    if (num_threads_ > 1u) {
        std::atomic<uint32_t> ready{0};
        workers_.reserve(num_threads_ - 1u);

        // Exception-safe startup guard: if any std::thread creation throws,
        // wait for all already-launched workers to finish touching `ready`,
        // stop/wake/join them, and restore caller affinity so std::terminate
        // can never be triggered during unwind.
        struct StartupRollback {
            PinnedThreadPool* self;
            std::atomic<uint32_t>& ready_ref;
            bool committed = false;
            ~StartupRollback() noexcept {
                if (!committed) {
                    const uint32_t launched = static_cast<uint32_t>(self->workers_.size());
                    while (ready_ref.load(std::memory_order_acquire) < launched) {
                        cpu_relax();
                    }
                    self->stop_.store(true, std::memory_order_release);
                    self->epoch_.fetch_add(1u, std::memory_order_seq_cst);
                    self->epoch_.notify_all();
                    for (auto& t : self->workers_) {
                        if (t.joinable()) {
                            t.join();
                        }
                    }
                    self->workers_.clear();
#if defined(__linux__)
                    if (self->caller_affinity_saved_ &&
                        pthread_equal(pthread_self(), self->owner_pthread_)) {
                        (void)pthread_setaffinity_np(self->owner_pthread_,
                                                     sizeof(self->saved_caller_cpuset_),
                                                     &self->saved_caller_cpuset_);
                        self->caller_affinity_saved_ = false;
                    }
#endif
                }
            }
        } guard{this, ready};

        for (uint32_t tid = 1; tid < num_threads_; ++tid) {
            workers_.emplace_back([this, tid, &ready]() {
                (void)pin_current_thread_to_cpu(assigned_cpus_[tid]);
                ready.fetch_add(1u, std::memory_order_release);
                worker_loop(tid);
            });
        }
        while (ready.load(std::memory_order_acquire) < num_threads_ - 1u) {
            cpu_relax();
        }
        guard.committed = true;
    }
}

PinnedThreadPool::~PinnedThreadPool() {
    if (!workers_.empty()) {
        stop_.store(true, std::memory_order_release);
        epoch_.fetch_add(1u, std::memory_order_seq_cst);
        epoch_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
    }
#if defined(__linux__)
    if (caller_affinity_saved_ && pthread_equal(pthread_self(), owner_pthread_)) {
        (void)pthread_setaffinity_np(owner_pthread_, sizeof(saved_caller_cpuset_),
                                     &saved_caller_cpuset_);
    }
#endif
}

void PinnedThreadPool::worker_loop(uint32_t tid) {
    const uint64_t spin_window = spin_hold_window_ticks();
    constexpr int kSpinCheckChunk = 128;
    const ThreadContext& ctx = contexts_[tid];
    uint64_t seen_epoch = 0;

    for (;;) {
        const uint64_t next_epoch = seen_epoch + 1u;
        bool woke = (epoch_.load(std::memory_order_acquire) >= next_epoch);
        if (!woke) {
            const uint64_t t_start = read_spin_clock();
            for (;;) {
                for (int s = 0; s < kSpinCheckChunk; ++s) {
                    if (epoch_.load(std::memory_order_acquire) >= next_epoch) {
                        woke = true;
                        break;
                    }
                    cpu_relax();
                }
                if (woke) {
                    break;
                }
                if ((read_spin_clock() - t_start) >= spin_window) {
                    break;
                }
            }
        }
        if (!woke) {
            sleeping_workers_.fetch_add(1u, std::memory_order_seq_cst);
            while (epoch_.load(std::memory_order_seq_cst) < next_epoch) {
                epoch_.wait(seen_epoch, std::memory_order_seq_cst);
            }
            sleeping_workers_.fetch_sub(1u, std::memory_order_seq_cst);
        }
        seen_epoch = epoch_.load(std::memory_order_acquire);
        if (stop_.load(std::memory_order_acquire)) {
            return;
        }
        current_fn_(current_data_, ctx);
        worker_done_[tid].done_epoch.store(seen_epoch, std::memory_order_release);
    }
}

void PinnedThreadPool::dispatch_erased(ErasedTaskFn fn, void* user_data) {
    current_fn_ = fn;
    current_data_ = user_data;

    const uint64_t target_epoch = epoch_.fetch_add(1u, std::memory_order_seq_cst) + 1u;
    if (sleeping_workers_.load(std::memory_order_seq_cst) > 0u) {
        epoch_.notify_all();
    }

    std::exception_ptr ep;
    try {
        fn(user_data, contexts_[0]);
    } catch (...) {
        ep = std::current_exception();
    }

    constexpr uint32_t kDoneYieldThreshold = 8192u;
    for (uint32_t tid = 1u; tid < num_threads_; ++tid) {
        uint32_t spins = 0u;
        while (worker_done_[tid].done_epoch.load(std::memory_order_acquire) < target_epoch) {
            if (spins < kDoneYieldThreshold) {
                ++spins;
                cpu_relax();
            } else {
                std::this_thread::yield();
                spins = kDoneYieldThreshold - 256u;
            }
        }
    }
    if (ep) {
        std::rethrow_exception(ep);
    }
}

}  // namespace fafft
