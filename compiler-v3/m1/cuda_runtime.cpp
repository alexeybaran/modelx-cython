#include "cuda_api.h"
#include "cuda_driver.hpp"
#include "cuda_layout.h"
#include "model.hpp"
#include "cubin.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <vector>

using Key = std::pair<int, int64_t>;
struct Cached {
    Inputs input;
    std::vector<Slot> slots;
    uint64_t epoch;
};
using Cache = std::map<Key, Cached>;
constexpr size_t max_cached_rows = 1024;

struct mx_cuda_session {
    CUcontext context{};
    CUmodule module{};
    CUfunction recursive{}, ready{}, stack{}, produce{}, consume{}, backward{};
    unsigned placement{};
    mutable std::mutex mutex;
    std::mutex publication;
    std::atomic<uint64_t> cancellation{};
    Cache cache;
    uint64_t cache_epoch{};
    mx_cuda_evidence evidence{};
#ifdef MX_CUDA_RECURSIVE
    std::vector<mx_cuda_coordinate> completed;
#endif
    ~mx_cuda_session() { if (context) cuCtxDestroy_v2(context); }
};

static void check(CUresult result) {
    if (result) throw MX_CUDA_DRIVER;
}

struct ActiveContext {
    explicit ActiveContext(CUcontext ctx) { check(cuCtxPushCurrent_v2(ctx)); }
    ~ActiveContext() { CUcontext ignored{}; cuCtxPopCurrent_v2(&ignored); }
};

struct Buffers {
    CUdeviceptr input{}, slots{}, evidence{}, tasks{};
    ~Buffers() { release(); }
    CUresult release() {
        CUresult error = 0;
        for (auto *pointer : {&input, &slots, &evidence, &tasks})
            if (*pointer) {
                const CUresult status = cuMemFree_v2(*pointer);
                if (status) error = status;
                *pointer = 0;
            }
        return error;
    }
    void allocate(size_t n, size_t coordinates) {
        check(cuMemAlloc_v2(&input, n * sizeof(Inputs)));
        check(cuMemAlloc_v2(&slots, coordinates * sizeof(Slot)));
        check(cuMemAlloc_v2(&evidence, n * sizeof(WorkEvidence)));
        check(cuMemAlloc_v2(&tasks, n * sizeof(Task)));
    }
};

int mx_cuda_open_v1(unsigned placement, mx_cuda_session **out) {
    if (!out || placement > MX_CUDA_STACK || (is_report && placement != MX_CUDA_DEVICE))
        return MX_CUDA_INPUT;
    mx_cuda_session *session = nullptr;
    try {
        session = new mx_cuda_session;
        session->placement = placement;
        CUdevice device{};
        check(cuInit(0));
        check(cuDeviceGet(&device, 0));
        check(cuCtxCreate_v2(&session->context, 0, device));
        check(cuCtxSetLimit(0, 16384));  // CU_LIMIT_STACK_SIZE
        check(cuModuleLoadData(&session->module, cubin));
        const auto load = [&](CUfunction &kernel, const char *name) {
            check(cuModuleGetFunction(&kernel, session->module, name));
        };
        if constexpr (!is_report) {
            load(session->recursive, "mx_recursive");
            load(session->ready, "mx_ready");
            load(session->stack, "mx_stack");
        } else if constexpr (schedule_mode == ordinary) {
            load(session->recursive, "mx_recursive");
        } else {
            load(session->produce, "mx_produce");
            if constexpr (schedule_mode == reverse) load(session->backward, "mx_reverse");
            else load(session->consume, "mx_consume");
        }
        CUcontext popped{};
        check(cuCtxPopCurrent_v2(&popped));
        *out = session;
        return MX_CUDA_OK;
    } catch (decltype(MX_CUDA_OK) error) {
        delete session;
        return error;
    } catch (const std::bad_alloc &) {
        delete session;
        return MX_CUDA_CAPACITY;
    }
}

void mx_cuda_close_v1(mx_cuda_session *session) { delete session; }
void mx_cuda_cancel_v1(mx_cuda_session *session) {
    if (session) {
        const std::lock_guard lock(session->publication);
        ++session->cancellation;
    }
}
int mx_cuda_evidence_v1(mx_cuda_session *session, mx_cuda_evidence *out) {
    if (!session || !out) return MX_CUDA_INPUT;
    const std::lock_guard lock(session->mutex);
    *out = session->evidence;
    return MX_CUDA_OK;
}

#ifdef MX_CUDA_RECURSIVE
int mx_cuda_completed_v1(mx_cuda_session *session, size_t index, mx_cuda_coordinate *out) {
    if (!session || !out) return MX_CUDA_INPUT;
    const std::lock_guard lock(session->mutex);
    if (index >= session->completed.size()) return MX_CUDA_INPUT;
    *out = session->completed[index];
    return MX_CUDA_OK;
}
#endif

template<size_t N>
static int lookup(const char *value, const char *const (&names)[N]) {
    if (value)
        for (size_t i = 0; i < N; ++i)
            if (std::strcmp(value, names[i]) == 0) return int(i);
    return -1;
}

static uint64_t bits(double value) {
    uint64_t result{};
    static_assert(sizeof(result) == sizeof(value));
    std::memcpy(&result, &value, sizeof(value));
    return result;
}

static bool same_inputs(const Inputs &a, const Inputs &b) {
    return a.H == b.H && bits(a.opening) == bits(b.opening) && bits(a.g) == bits(b.g);
}

static uint64_t free_vram() {
    size_t free{}, total{};
    check(cuMemGetInfo_v2(&free, &total));
    return free;
}

static size_t workspace(size_t rows, int span, size_t stacks) {
    return rows * (span * cell_count * sizeof(Slot) + sizeof(Inputs) +
                   sizeof(Task) + sizeof(WorkEvidence)) + stacks * 256 * sizeof(Task);
}

struct PrefixFault {};

template<class Read>
struct Discover {
    Read read;

    double operator()(int cell, int month) const { return read(cell, month); }
    bool stopped() const { return false; }
    double checked(double value) const {
        if (!std::isfinite(value)) throw PrefixFault{};
        return value;
    }
};

template<class Read> Discover(Read) -> Discover<Read>;

struct Execution {
    mx_cuda_session &session;
    mx_cuda_control control;
    uint64_t ticket;
    int span = 1;
    std::vector<Inputs> inputs;
    std::vector<Key> keys;
    std::vector<Task> roots;
    std::vector<Slot> slots, before;
    std::vector<WorkEvidence> metrics;
    mx_cuda_evidence evidence{};

    Execution(mx_cuda_session &s, mx_cuda_control c)
        : session(s), control(c), ticket(s.cancellation.load()) {}

    Slot &position(Task task) {
        return slots[(task.row * cell_count + task.cell) * span +
                     std::max(task.month, 0)];
    }

    Task next(Task request, unsigned depth) {
        if (!valid_month(request.cell, request.month, inputs[request.row].H))
            throw MX_CUDA_UNFINISHED;
        if (depth > control.depth_limit) throw MX_CUDA_DEPTH;
        try {
            dependencies(inputs[request.row], request.cell, request.month, Discover{[&](int cell, int month) {
                const Task child{request.row, cell, month};
                if (!valid_month(cell, month, inputs[request.row].H))
                    throw MX_CUDA_UNFINISHED;
                const Slot &slot = position(child);
                if (!slot.origin) throw child;
                return slot.value;
            }});
        } catch (const Task &child) {
            return next(child, depth + 1);
        } catch (const PrefixFault &) {
            // The device evaluates this prefix and records the failure before any later read.
        }
        return request;
    }

    template<class T>
    void upload(CUdeviceptr pointer, const std::vector<T> &values) {
        const size_t bytes = values.size() * sizeof(T);
        check(cuMemcpyHtoD_v2(pointer, values.data(), bytes));
        evidence.uploaded += bytes;
    }

    template<class T>
    void download(std::vector<T> &values, CUdeviceptr pointer) {
        const size_t bytes = values.size() * sizeof(T);
        check(cuMemcpyDtoH_v2(values.data(), pointer, bytes));
        evidence.downloaded += bytes;
    }

    void launch(Buffers &buffers, CUfunction kernel, const std::vector<Task> &tasks) {
        if (session.cancellation.load() != ticket) throw MX_CUDA_CANCELLED;
        upload(buffers.tasks, tasks);
        int count = int(tasks.size()), limit = int(control.depth_limit);
        void *args[] = {&buffers.input, &buffers.slots, &buffers.evidence, &buffers.tasks,
                        &count, &span, &limit};
        constexpr unsigned width = 32;
        check(cuLaunchKernel(kernel, (count + width - 1) / width, 1, 1, width, 1, 1,
                             0, nullptr, args, nullptr));
        ++evidence.launches;
        check(cuCtxSynchronize());
        ++evidence.syncs;
        download(metrics, buffers.evidence);
        for (const auto &m : metrics)
            if (m.error) throw static_cast<decltype(MX_CUDA_OK)>(m.error);
    }

    void run() {
        if (roots.empty()) return;
        evidence.workspace = workspace(inputs.size(), span,
                                       session.placement == MX_CUDA_STACK ? roots.size() : 0);
        const ActiveContext active(session.context);
        Buffers buffers;
        evidence.vram_before = free_vram();
        buffers.allocate(inputs.size(), slots.size());
        evidence.vram_during = free_vram();
        upload(buffers.input, inputs);
        upload(buffers.slots, slots);
        upload(buffers.evidence, metrics);
        if (session.placement == MX_CUDA_HOST) {
            std::vector<Task> ready;
            for (;;) {
                ready.clear();
                for (Task root : roots)
                    if (!position(root).origin) ready.push_back(next(root, 1));
                if (ready.empty()) break;
                evidence.continuations += static_cast<uint32_t>(ready.size());
                launch(buffers, session.ready, ready);
                download(slots, buffers.slots);
            }
        } else {
            if constexpr (schedule_mode == ordinary)
                launch(buffers, session.placement == MX_CUDA_STACK ? session.stack :
                       session.recursive, roots);
            else {
                launch(buffers, session.produce, roots);
                launch(buffers, schedule_mode == reverse ? session.backward : session.consume,
                       roots);
            }
            download(slots, buffers.slots);
        }
        check(buffers.release());
        evidence.vram_after = free_vram();
    }
};

static int evaluate(mx_cuda_session *session, const mx_cuda_row *rows, size_t count,
                    int cell, int month, const mx_cuda_control *options, double *out) {
    if (!session || !valid_month(cell, month, 120) || (count && (!rows || !out)))
        return MX_CUDA_INPUT;
    if (count > 8192) return MX_CUDA_CAPACITY;
    mx_cuda_control control = options ? *options : mx_cuda_control{};
    if (!control.depth_limit) control.depth_limit = 256;
    if (!control.workspace_limit) control.workspace_limit = 16u * 1024u * 1024u;
    if (control.depth_limit > 256 || control.mode > MX_CUDA_CANCEL_BEFORE_PUBLISH)
        return MX_CUDA_INPUT;
    if (control.mode == MX_CUDA_DISABLE_LAUNCH) return MX_CUDA_DISABLED;
    const std::lock_guard lock(session->mutex);
    try {
        Execution work(*session, control);
        std::map<Key, int> index;
        std::vector<Task> ordered;
        for (size_t i = 0; i < count; ++i) {
            const auto &row = rows[i];
            const int receiver = lookup(row.receiver, receiver_names);
            if (receiver < 0 || row.key < 0 || row.horizon > 120 ||
                !std::isfinite(row.opening) || !std::isfinite(row.growth) ||
                row.growth <= -1 ||
                !valid_month(cell, month, int(row.horizon))) return MX_CUDA_INPUT;
            const Inputs in{row.opening, row.growth, receiver, int(row.horizon)};
            const Key key{receiver, row.key};
            const auto [hit, inserted] = index.try_emplace(key, int(work.inputs.size()));
            ordered.push_back({hit->second, cell, month});
            if (inserted) {
                work.inputs.push_back(in);
                work.keys.push_back(key);
                work.span = std::max(work.span, in.H + 1);
            } else if (!same_inputs(work.inputs[hit->second], in)) return MX_CUDA_INPUT;
        }
        const int pitch = work.span * cell_count;
        const size_t stacks = session->placement == MX_CUDA_STACK ? work.inputs.size() : 0;
        if (workspace(work.inputs.size(), work.span, stacks) > control.workspace_limit)
            return MX_CUDA_CAPACITY;
        work.slots.resize(pitch * work.inputs.size());
        work.metrics.resize(work.inputs.size());
        for (size_t i = 0; i < work.inputs.size(); ++i) {
            const Inputs &in = work.inputs[i];
            const auto old = session->cache.find(work.keys[i]);
            if (old != session->cache.end() && same_inputs(old->second.input, in))
                for (int c = 0; c < cell_count; ++c)
                    std::copy_n(old->second.slots.begin() + c * (in.H + 1), in.H + 1,
                                work.slots.begin() + i * pitch + c * work.span);
            const Task task{int(i), cell, month};
            if (!work.position(task).origin) work.roots.push_back(task);
        }
        work.before = work.slots;
        for (Task task : ordered)
            if (work.position(task).origin) ++work.evidence.cache_hits;
        work.run();

        Cache staged;
        std::vector<double> values;
#ifdef MX_CUDA_RECURSIVE
        std::vector<mx_cuda_coordinate> completed;
#endif
        for (Task task : ordered) {
            const Slot &slot = work.position(task);
            if (!slot.origin || !std::isfinite(slot.value)) return MX_CUDA_UNFINISHED;
            values.push_back(slot.value);
            work.evidence.root_depth = std::max(work.evidence.root_depth, unsigned(slot.depth));
        }
        for (size_t i = 0; i < work.inputs.size(); ++i) {
            const Inputs &in = work.inputs[i];
            const auto &metrics = work.metrics[i];
            work.evidence.depth = std::max(work.evidence.depth, unsigned(metrics.depth));
            work.evidence.device_writes += metrics.completed;
            work.evidence.handoff_reads += metrics.handoff_reads;
            work.evidence.handoff_writes += metrics.handoff_writes;
            work.evidence.reverse_writes += metrics.reverse_writes;
            auto &cache = staged.try_emplace(work.keys[i], Cached{in, {}, session->cache_epoch + 1})
                              .first->second.slots;
            for (int c = 0; c < cell_count; ++c) {
                for (int t = 0; t <= in.H; ++t) {
                    const size_t coordinate = i * pitch + c * work.span + t;
                    const Slot &slot = work.slots[coordinate];
                    cache.push_back(slot);
                    if (!slot.origin || work.before[coordinate].origin) continue;
                    ++work.evidence.completed;
#ifdef MX_CUDA_RECURSIVE
                    completed.push_back({receiver_names[in.receiver], work.keys[i].second,
                                         cell_names[c], min_month(c) < 0 ? -1 : t,
                                         unsigned(slot.depth)});
#endif
                }
            }
        }
        if (work.evidence.device_writes != work.evidence.completed) return MX_CUDA_UNFINISHED;
        std::vector<std::pair<uint64_t, Key>> eviction_order;
        if (session->cache.size() + staged.size() > max_cached_rows) {
            for (const auto &entry : session->cache)
                if (!staged.count(entry.first))
                    eviction_order.emplace_back(entry.second.epoch, entry.first);
            for (const auto &entry : staged)
                eviction_order.emplace_back(entry.second.epoch, entry.first);
            std::sort(eviction_order.begin(), eviction_order.end());
        }
        if (control.mode == MX_CUDA_CANCEL_BEFORE_PUBLISH) mx_cuda_cancel_v1(session);
        const std::lock_guard publish(session->publication);
        if (session->cancellation.load() != work.ticket) return MX_CUDA_CANCELLED;
        for (const auto &entry : staged) session->cache.erase(entry.first);
        session->cache.merge(staged);
        ++session->cache_epoch;
        for (size_t i = 0; session->cache.size() > max_cached_rows; ++i)
            session->cache.erase(eviction_order[i].second);
        for (const auto &entry : session->cache)
            work.evidence.retained += entry.second.slots.size() * sizeof(Slot);
        work.evidence.consumed = static_cast<uint32_t>(values.size());
        session->evidence = work.evidence;
#ifdef MX_CUDA_RECURSIVE
        session->completed = std::move(completed);
#endif
        if (!values.empty()) std::copy(values.begin(), values.end(), out);
        return MX_CUDA_OK;
    } catch (decltype(MX_CUDA_OK) error) {
        return error;
    } catch (const std::bad_alloc &) {
        return MX_CUDA_CAPACITY;
    }
}

#ifdef MX_CUDA_RECURSIVE
int mx_cuda_cells_v1(mx_cuda_session *session, const mx_cuda_row *rows, size_t count,
                     const char *cell, int32_t month, const mx_cuda_control *control, double *out) {
    return evaluate(session, rows, count, lookup(cell, cell_names), month, control, out);
}
#else
int mx_cuda_report_v1(mx_cuda_session *session, const mx_cuda_row *rows, size_t count,
                      const char *report, const mx_cuda_control *control, double *out) {
    if (!report || std::strcmp(report, report_name) != 0) return MX_CUDA_INPUT;
    return evaluate(session, rows, count, report_cell, report_month, control, out);
}
#endif
