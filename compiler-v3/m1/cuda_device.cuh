struct Work {
    const Inputs &in;
    Slot *slots;
    WorkEvidence &evidence;
    int span, limit, phase;
};

__device__ Slot *address(Work &work, int cell, int t) {
    if (!valid_month(cell, t, work.in.H)) {
        work.evidence.error = unfinished_error;
        return nullptr;
    }
    return work.slots + cell * work.span + (t < 0 ? 0 : t);
}

__device__ double read(Work &work, Slot &slot) {
    if ((work.phase == consumer || work.phase == reverse) && slot.origin == producer)
        ++work.evidence.handoff_reads;
    return slot.value;
}

__device__ void finish(Work &work, Slot &slot, double value, int depth, int cell, int origin) {
    if (work.evidence.error) return;
    if (!isfinite(value)) {
        work.evidence.error = numeric_error;
        return;
    }
    slot = {value, origin, depth};
    ++work.evidence.completed;
    if (depth > work.evidence.depth) work.evidence.depth = depth;
    if (origin == producer && crosses_handoff(work.in.receiver, cell)) ++work.evidence.handoff_writes;
    if (origin == reverse) ++work.evidence.reverse_writes;
}

__device__ __noinline__ double demand(Work &work, int cell, int t, int depth);

struct Arithmetic {
    Work &work;

    __device__ bool stopped() const { return work.evidence.error != 0; }

    __device__ double checked(double value) const {
        if (!stopped() && !isfinite(value)) work.evidence.error = numeric_error;
        return value;
    }
};

struct Demand : Arithmetic {
    int depth;
    __device__ double operator()(int cell, int t) {
        return demand(work, cell, t, depth + 1);
    }
};

__device__ __noinline__ double demand(Work &work, int cell, int t, int depth) {
    if (work.evidence.error) return 0;
    Slot *slot = address(work, cell, t);
    if (!slot) return 0;
    if (slot->origin) return read(work, *slot);
    if (depth > work.limit) {
        work.evidence.error = depth_error;
        return 0;
    }
    if ((work.phase != ordinary && forward_cell(cell)) ||
        (work.phase == reverse && reverse_cell(cell))) {
        work.evidence.error = unfinished_error;
        return 0;
    }
    const double value = method(work.in, cell, t, Demand{{work}, depth});
    finish(work, *slot, value, depth, cell, ordinary);
    return value;
}

struct Ready : Arithmetic {
    __device__ double operator()(int cell, int t) {
        if (stopped()) return 0;
        Slot *slot = address(work, cell, t);
        if (!slot || !slot->origin) {
            work.evidence.error = unfinished_error;
            return 0;
        }
        return read(work, *slot);
    }
};

__device__ void write(Work &work, int cell, int t, int origin, int depth = 1) {
    if (work.evidence.error) return;
    Slot *slot = address(work, cell, t);
    if (!slot || slot->origin) {
        work.evidence.error = unfinished_error;
        return;
    }
    const double value = origin == ordinary ? method(work.in, cell, t, Ready{{work}})
                                            : method(work.in, cell, t, Demand{{work}, 1});
    finish(work, *slot, value, depth, cell, origin);
}

struct Find : Arithmetic {
    Task &missing;

    __device__ bool stopped() const { return Arithmetic::stopped() || missing.cell >= 0; }

    __device__ double checked(double value) const {
        return stopped() ? value : Arithmetic::checked(value);
    }

    __device__ double operator()(int cell, int t) {
        if (stopped()) return 0;
        const Slot *slot = address(work, cell, t);
        if (!slot) return 0;
        if (slot->origin) return slot->value;
        missing = {0, cell, t};
        return 0;
    }
};

__device__ void stack_demand(Work &work, Task root) {
    Task stack[256];
    stack[0] = root;
    int depth = 1;
    while (depth && !work.evidence.error) {
        const Task current = stack[depth - 1];
        Task missing{0, -1, 0};
        dependencies(work.in, current.cell, current.month, Find{{work}, missing});
        if (missing.cell < 0) {
            write(work, current.cell, current.month, ordinary, depth);
            --depth;
        } else if (depth == work.limit) {
            work.evidence.error = depth_error;
        } else {
            stack[depth++] = missing;
        }
    }
}

template<int phase>
__device__ void run(const Inputs *inputs, Slot *slots, WorkEvidence *evidence,
                    const Task *tasks, int count, int span, int limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const Task task = tasks[i];
    Work work{inputs[task.row], slots + task.row * span * cell_count,
              evidence[task.row], span, limit, phase};
    if (phase == ordinary || phase == consumer) demand(work, task.cell, task.month, 1);
    if (phase == 0) write(work, task.cell, task.month, ordinary);
    if (phase == -1) stack_demand(work, task);
    if (phase == producer && skip_empty_forward(work.in.receiver) && work.in.H == 0) return;
    if (phase == producer || phase == reverse) {
        for (int i = 0; i <= work.in.H && !work.evidence.error; ++i) {
            const int t = phase == producer ? i : work.in.H - i;
            for (int j = 0; j < region_size(phase); ++j) {
                const int cell = region_cell(phase, work.in.receiver, j);
                if (valid_month(cell, t, work.in.H)) write(work, cell, t, phase);
            }
        }
    }
}

#define MX_KERNEL(name, phase) \
    extern "C" __global__ void name(const Inputs *inputs, Slot *slots, \
                                    WorkEvidence *evidence, const Task *tasks, \
                                    int count, int span, int limit) { \
        run<phase>(inputs, slots, evidence, tasks, count, span, limit); \
    }
#if defined(MX_DEVICE_RECURSIVE) || defined(MX_DEVICE_ORDINARY)
MX_KERNEL(mx_recursive, ordinary)
#endif
#if defined(MX_DEVICE_RECURSIVE)
MX_KERNEL(mx_ready, 0)
MX_KERNEL(mx_stack, -1)
#endif
#if defined(MX_DEVICE_FORWARD) || defined(MX_DEVICE_REVERSE)
MX_KERNEL(mx_produce, producer)
#endif
#if defined(MX_DEVICE_FORWARD)
MX_KERNEL(mx_consume, consumer)
#endif
#if defined(MX_DEVICE_REVERSE)
MX_KERNEL(mx_reverse, reverse)
#endif
