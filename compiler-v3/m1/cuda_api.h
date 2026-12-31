#ifndef MX_M1_CUDA_API_H
#define MX_M1_CUDA_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(MX_CUDA_BUILD_DLL)
#define MX_CUDA_API __declspec(dllexport)
#elif defined(__GNUC__)
#define MX_CUDA_API __attribute__((visibility("default")))
#else
#define MX_CUDA_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mx_cuda_session mx_cuda_session;
typedef struct {
    const char *receiver;
    int64_t key;
    double opening;
    uint32_t horizon;
    double growth;
} mx_cuda_row;

typedef struct {
    uint64_t workspace_limit;
    uint32_t depth_limit;
    uint32_t mode;
} mx_cuda_control;

enum { MX_CUDA_ENABLED, MX_CUDA_DISABLE_LAUNCH, MX_CUDA_CANCEL_BEFORE_PUBLISH };
enum { MX_CUDA_DEVICE, MX_CUDA_HOST, MX_CUDA_STACK };
enum {
    MX_CUDA_OK, MX_CUDA_INPUT, MX_CUDA_CAPACITY, MX_CUDA_NUMERIC,
    MX_CUDA_DEPTH, MX_CUDA_UNFINISHED, MX_CUDA_DRIVER, MX_CUDA_DISABLED,
    MX_CUDA_CANCELLED
};

typedef struct {
    uint64_t workspace, retained, uploaded, downloaded;
    uint64_t vram_before, vram_during, vram_after;
    uint32_t launches, syncs, continuations, cache_hits, completed;
    uint32_t device_writes, depth, root_depth, handoff_writes, handoff_reads;
    uint32_t reverse_writes, consumed;
} mx_cuda_evidence;

MX_CUDA_API int mx_cuda_open_v1(unsigned placement, mx_cuda_session **session);
MX_CUDA_API void mx_cuda_close_v1(mx_cuda_session *session);
MX_CUDA_API void mx_cuda_cancel_v1(mx_cuda_session *session);
MX_CUDA_API int mx_cuda_evidence_v1(mx_cuda_session *session, mx_cuda_evidence *out);

#if defined(MX_CUDA_RECURSIVE)
typedef struct {
    const char *receiver;
    int64_t key;
    const char *cell;
    int32_t month;
    uint32_t depth;
} mx_cuda_coordinate;
MX_CUDA_API int mx_cuda_completed_v1(mx_cuda_session *session, size_t index, mx_cuda_coordinate *out);
MX_CUDA_API int mx_cuda_cells_v1(mx_cuda_session *session, const mx_cuda_row *rows, size_t count,
                                const char *cell, int32_t month, const mx_cuda_control *control,
                                double *out);
#elif defined(MX_CUDA_REPORT)
MX_CUDA_API int mx_cuda_report_v1(mx_cuda_session *session, const mx_cuda_row *rows, size_t count,
                                 const char *report, const mx_cuda_control *control, double *out);
#endif

#ifdef __cplusplus
}
#endif
#undef MX_CUDA_API
#endif
