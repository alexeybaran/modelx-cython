#include "mx.h"
#include <cmath>
#include <omp.h>

namespace {
// Residual method consumes the exact active prefix produced by the loop.
double pv(const double *fee, uint32_t months) noexcept {
    if (months == 0) return 0;
    return (*fee + pv(fee + 1, months - 1)) / 1.002;
}

double policy(const mx_row_v1 &row, double growth) noexcept {
    double fee[MX_MONTHS];
    double balance = row.opening;
    for (uint32_t t = 0; t < row.months; ++t) {
        balance *= 1 + growth;
        fee[t] = 0.01 * balance;
    }
    return pv(fee, row.months);
}
}

extern "C" int mx_project_v1(const mx_request_v1 *q, mx_result_v1 *out) {
    if (!q || !out || q->bytes != sizeof(*q) || out->bytes != sizeof(*out))
        return MX_ABI;
    const uint32_t n = q->count;
    if (n > MX_ROWS || (n && !q->rows) || q->workers < 1 || q->workers > 8 ||
        !std::isfinite(q->growth) || q->growth <= -1) return MX_INPUT;
    if (n > out->capacity || (n && !out->values)) return MX_CAPACITY;
    for (uint32_t i = 0; i < n; ++i)
        if (q->rows[i].months > MX_MONTHS || !std::isfinite(q->rows[i].opening))
            return MX_INPUT;

    double pending[MX_ROWS];
    uint32_t team = 1;
    if (q->workers == 1 || n == 0) {
        for (uint32_t i = 0; i < n; ++i)
            pending[i] = policy(q->rows[i], q->growth);
    } else {
        #pragma omp parallel num_threads(q->workers)
        {
            #pragma omp single
            team = omp_get_num_threads();
            #pragma omp for schedule(static)
            for (int i = 0; i < static_cast<int>(n); ++i)
                pending[i] = policy(q->rows[i], q->growth);
        }
    }
    for (uint32_t i = 0; i < n; ++i)
        if (!std::isfinite(pending[i])) return MX_NUMERIC;
    for (uint32_t i = 0; i < n; ++i) out->values[i] = pending[i];
    out->revision = q->revision;
    out->workers_used = team;
    return MX_OK;
}
