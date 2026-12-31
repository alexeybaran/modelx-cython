#ifndef MX_PROBE_H
#define MX_PROBE_H
#include <stdint.h>

typedef struct { double opening; uint32_t months; } mx_row_v1;
typedef struct {
    uint32_t bytes, workers, count;
    uint64_t revision;
    double growth;
    const mx_row_v1 *rows;
} mx_request_v1;

typedef struct {
    uint32_t bytes, capacity;
    double *values;
    uint64_t revision;
    uint32_t workers_used;
} mx_result_v1;

enum { MX_OK, MX_ABI, MX_INPUT, MX_CAPACITY, MX_NUMERIC };
enum { MX_ROWS = 1024, MX_MONTHS = 120 };

/* Synchronous. Caller owns disjoint buffers. A failed call publishes nothing. */
#ifdef __cplusplus
extern "C"
#endif
#ifndef _WIN32
__attribute__((visibility("default")))
#endif
int mx_project_v1(const mx_request_v1 *q, mx_result_v1 *out);
#endif
