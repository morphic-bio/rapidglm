#pragma once
// Linux x86-64 only. Interrupt just this single-threaded fit loop, save
// instruction pointers in preallocated storage, symbolize after disarming.
#include <atomic>
#include <csignal>
#include <cstdint>
#include <dlfcn.h>
#include <fstream>
#include <map>
#include <stdexcept>
#include <sys/syscall.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

namespace sample_pc {
inline volatile sig_atomic_t used = 0;
static_assert(std::atomic<std::uintptr_t>::is_always_lock_free);
inline std::atomic<std::uintptr_t> pcs[2000000]{};
inline timer_t timer;
inline void collect(int, siginfo_t *, void *ctx) {
    const auto pos = used;
    if (pos < 2000000) {
        pcs[pos].store(static_cast<ucontext_t *>(ctx)->uc_mcontext.gregs[REG_RIP],
                       std::memory_order_relaxed);
        used = pos + 1;
    }
}
inline void start(int hz) {
    struct sigaction sa{};
    sa.sa_sigaction = collect;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&sa.sa_mask);
    sigevent ev{};
    ev.sigev_notify = SIGEV_THREAD_ID;
    ev.sigev_signo = SIGPROF;
    ev._sigev_un._tid = syscall(SYS_gettid);
    if (sigaction(SIGPROF, &sa, nullptr) || timer_create(CLOCK_MONOTONIC, &ev, &timer))
        throw std::runtime_error("cannot install sampler");
    used = 0;
    const timespec dt{0, 1000000000L / hz};
    const itimerspec ts{dt, dt};
    if (timer_settime(timer, 0, &ts, nullptr))
        throw std::runtime_error("cannot arm timer");
}
inline void stop(const char *file) {
    timer_delete(timer);
    if (used == 2000000)
        throw std::runtime_error("sampler full");
    std::map<std::uintptr_t, int> hist;
    for (int i = 0; i < used; ++i)
        ++hist[pcs[i].load(std::memory_order_relaxed)];
    std::ofstream out(file);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (auto [pc, count] : hist) {
        Dl_info info{};
        dladdr(reinterpret_cast<void *>(pc), &info);
        out << count << '\t' << std::hex << pc << std::dec << '\t'
            << (info.dli_fname ? info.dli_fname : "?") << '\t'
            << (info.dli_sname ? info.dli_sname : "?") << '\n';
    }
}
} // namespace sample_pc
