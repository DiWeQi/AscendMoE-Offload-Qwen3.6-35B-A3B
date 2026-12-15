// Caller serializes submissions. Workers share a single immutable descriptor table
// until everyone has left the copy loop. No ACL on the reporting thread.
#include <acl/acl.h>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <new>
#include <ctime>
#include <cstdint>
#include <algorithm>
#include "policy.h"

namespace {
int64_t timestamp_ns(clockid_t id = CLOCK_MONOTONIC) {
    timespec t{};
    clock_gettime(id, &t);
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}
struct Piece {
    char *src, *dst;
    size_t bytes;
};
struct CopyPool {
    std::thread workers[4];
    int threads = 0, ready = 0, active = 0, error = 0, count = 0;
    aclrtContext context{};
    bool quit = false, pending = false, poison = false, profile = false;
    std::mutex mu;
    std::condition_variable start, done;
    uint64_t epoch = 0;
    std::atomic<int> ticket{0};
    Piece pieces[92];
    int64_t first = 0, last = 0, cpu = 0, calls = 0;
    void worker() {
        int rc = aclrtSetCurrentContext(context), device = -1;
        if (!rc)
            rc = aclrtGetDevice(&device);
        if (!rc && device != 0)
            rc = -20;
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lock(mu);
        if (rc)
            error = rc;
        ready++;
        done.notify_one();
        for (;;) {
            start.wait(lock, [&] { return quit || epoch != seen; });
            if (quit)
                return;
            seen = epoch;
            lock.unlock();
            const auto a = profile ? timestamp_ns() : 0;
            const auto c = profile ? timestamp_ns(CLOCK_THREAD_CPUTIME_ID) : 0;
            int completed = 0;
            while (!rc) {
                int k = ticket.fetch_add(1, std::memory_order_relaxed);
                if (k >= count)
                    break;
                const auto &p = pieces[k];
                rc = aclrtMemcpy(p.dst, p.bytes, p.src, p.bytes, ACL_MEMCPY_HOST_TO_DEVICE);
                if (!rc)
                    ++completed;
            }
            auto used = profile ? timestamp_ns(CLOCK_THREAD_CPUTIME_ID) - c : 0;
            auto b = profile ? timestamp_ns() : 0;
            lock.lock();
            if (rc && !error)
                error = rc;
            if (completed && (!first || a < first))
                first = a;
            last = std::max(last, b);
            cpu += used;
            calls += completed;
            if (!--active)
                done.notify_one();
        }
    }
    ~CopyPool() {
        {
            std::lock_guard<std::mutex> lock(mu);
            quit = true;
        }
        start.notify_all();
        for (auto &w : workers)
            if (w.joinable())
                w.join();
    }
};
} // namespace
extern "C" CopyPool *create_pool(int threads, int profile) {
    if (threads != 1 && threads != 2 && threads != 4)
        return nullptr;
    CopyPool *p = nullptr;
    try {
        p = new CopyPool;
        if (aclrtGetCurrentContext(&p->context) || !p->context) {
            delete p;
            return nullptr;
        }
        p->threads = threads;
        p->profile = profile;
        for (int i = 0; i < threads; i++)
            p->workers[i] = std::thread(&CopyPool::worker, p);
        std::unique_lock<std::mutex> lock(p->mu);
        p->done.wait(lock, [&] { return p->ready == threads; });
        if (p->error) {
            lock.unlock();
            delete p;
            return nullptr;
        }
        return p;
    } catch (...) {
        delete p;
        return nullptr;
    }
}
extern "C" int destroy_pool(CopyPool *p) {
    if (!p)
        return -1;
    {
        std::lock_guard<std::mutex> lock(p->mu);
        if (p->active || p->pending)
            return -2;
    }
    delete p;
    return 0;
}
extern "C" int issue_copies(CopyPool *p, void **src, void **dst, const int32_t *changes, int n,
                            int cap) {
    if (!p || !src || !dst || !changes || cap != 210 || n < 0 || n > 256 - cap)
        return -1;
    std::unique_lock<std::mutex> lock(p->mu);
    if (p->pending || p->active || p->poison || p->error)
        return -2;
    bool used[256]{}, written[256]{};
    for (int i = 0; i < n; i++) {
        int x = changes[i * 2], d = changes[i * 2 + 1];
        if (x < 0 || x >= 256 || d < 0 || d >= cap || used[x] || written[d])
            return -3;
        used[x] = written[d] = true;
        for (int j = 0; j < 2; j++) {
            auto a = static_cast<char *>(src[8 * j + x / 32]);
            auto b = static_cast<char *>(dst[j]);
            if (!a || !b || ((uintptr_t(a) | uintptr_t(b)) & 63))
                return -4;
            size_t len = (j ? 2 : 4) * size_t(1 << 20);
            // Longest pieces first. A W13 and W2 never share storage.
            p->pieces[j * n + i] = {a + len * (x % 32), b + len * d, len};
        }
    }
    p->first = p->last = p->cpu = p->calls = 0;
    p->count = 2 * n;
    p->pending = true;
    if (!n)
        return 0;
    p->ticket.store(0, std::memory_order_relaxed);
    p->active = p->threads;
    p->epoch++;
    lock.unlock();
    p->start.notify_all();
    return 0;
}
extern "C" int wait_for_copies(CopyPool *p, int64_t *metrics) {
    if (!p)
        return -1;
    std::unique_lock<std::mutex> lock(p->mu);
    if (!p->pending)
        return -2;
    p->done.wait(lock, [&] { return !p->active; });
    if (metrics) {
        metrics[0] = p->first;
        metrics[1] = p->last;
        metrics[2] = p->cpu;
        metrics[3] = p->calls;
    }
    p->pending = false;
    if (!p->error && p->calls != p->count)
        p->error = -5;
    if (p->error)
        p->poison = true;
    return p->error;
}

// Serialized graph only. Advance private policy first. Publish after all copies finish.
namespace {
struct LayerState {
    explicit LayerState(int cap) : live(cap), future(cap) {
        // Policy initializes the resident prefix. Shadow assignment copies all 256.
        std::fill(live.owner + cap, live.owner + 256, -1);
        std::fill(future.owner + cap, future.owner + 256, -1);
    }
    Policy live, future;
    CopyPool *pending = nullptr;
    int64_t map[256]{};
    int32_t changes[256]{};
    bool poisoned = false;
};
} // namespace
extern "C" LayerState *create_layer(int cap) {
    return cap == 210 ? new (std::nothrow) LayerState(cap) : nullptr;
}
extern "C" int destroy_layer(LayerState *s) {
    if (!s || s->pending)
        return -1;
    delete s;
    return 0;
}
extern "C" int finish_loads(LayerState *s, int64_t *publish) {
    if (!s || !s->pending || s->poisoned)
        return -1;
    int rc = wait_for_copies(s->pending, nullptr);
    s->pending = nullptr;
    if (rc) {
        s->poisoned = true;
        return rc;
    }
    s->live = s->future;
    if (publish)
        std::copy_n(s->map, 256, publish);
    return 0;
}
extern "C" int cancel_loads(LayerState *s) {
    if (!s)
        return -1;
    s->poisoned = true;
    int rc = s->pending ? wait_for_copies(s->pending, nullptr) : 0;
    s->pending = nullptr;
    return rc;
}
extern "C" int begin_loads(LayerState *s, CopyPool *pool, int rows, const int32_t *ids,
                           const float *scores, int32_t *parts, void **src, void **dst,
                           int32_t *out) {
    if (!s || !pool || !ids || !scores || !parts || !src || !dst || !out ||
        (rows != 8 && rows != 16) || s->pending || s->poisoned)
        return -1;
    s->future = s->live;
    int cap = s->live.cap;
    int n = plan(&s->future, ids, scores, s->map, s->changes, rows);
    if (n < 0 || n > 256 - cap)
        return -2;
    bool used[256]{}, written[256]{};
    for (int i = 0; i < 8 * rows; i++)
        used[ids[i]] = true;
    for (int i = 0; i < n; i++) {
        int x = s->changes[2 * i], d = s->changes[2 * i + 1];
        if (x < 0 || x >= 256 || d < 0 || d >= cap || written[d] || used[s->live.owner[d]] ||
            !used[x] || s->map[x] != d)
            return -3;
        written[d] = true;
    }
    // A padded hit must never read a slot being overwritten by a worker.
    int pad = 0;
    while (pad < cap && written[pad])
        ++pad;
    if (pad == cap)
        return -4;
    for (int i = 0; i < 8 * rows; i++) {
        int d = s->map[ids[i]];
        if (d < 0 || d >= cap || s->future.owner[d] != ids[i])
            return -5;
        parts[i] = written[d] ? pad : d;
        parts[rows * 8 + i] = written[d] ? d : (n ? s->changes[1] : pad);
        parts[rows * 16 + i] = written[d];
    }
    std::copy_n(s->changes, 2 * n, out);
    int rc = issue_copies(pool, src, dst, s->changes, n, cap);
    if (rc) {
        s->poisoned = true;
        return -6;
    }
    s->pending = pool;
    return n;
}
