#include "mx.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

static double expected(mx_row_v1 row, double growth) {
    double result = 0;
    for (unsigned t = 1; t <= row.months; ++t)
        result += 0.01 * row.opening * pow((1 + growth) / 1.002, t);
    return result;
}

int main(void) {
    mx_row_v1 rows[] = {{100,0}, {250,1}, {100,3}, {500,12}, {120,120}};
    double values[5];
    mx_request_v1 q = {sizeof(q), 1, 5, 0, 0, rows};
    mx_result_v1 out = {sizeof(out), 5, values, 0, 0};
    const double rates[] = {0.01, -0.01, 0.002, 0.01};
    for (unsigned speed = 1; speed <= 8; speed *= 2) {
        q.workers = speed;
        for (unsigned j = 0; j < 4; ++j) {
            q.growth = rates[j];
            ++q.revision;
            assert(mx_project_v1(&q, &out) == MX_OK);
            assert(out.workers_used == speed && out.revision == q.revision);
            for (unsigned i = 0; i < 5; ++i) {
                double ref = expected(rows[i], q.growth);
                assert(fabs(ref-values[i]) <= 1e-6 + 1e-10*fabs(ref));
            }
        }
        fprintf(stderr, "team=%u, 20 reference comparisons passed\n", speed);
    }
    for (unsigned i = 0; i < 5; ++i) printf("%.17g\n", values[i]);
    q.revision = 20;
    q.growth = -0.02;
    for (unsigned i = 0; i < 5; ++i) values[i] = -42;
    q.bytes = 1;
    assert(mx_project_v1(&q, &out) == MX_ABI);
    q.bytes = sizeof(q);
    q.workers = 9;
    assert(mx_project_v1(&q, &out) == MX_INPUT);
    q.workers = 1;
    out.capacity = 4;
    assert(mx_project_v1(&q, &out) == MX_CAPACITY);
    out.capacity = 5;
    rows[4].months = 121;
    assert(mx_project_v1(&q, &out) == MX_INPUT);
    assert(out.revision == 16 && out.workers_used == 8);
    for (unsigned i = 0; i < 5; ++i) assert(values[i] == -42);
    q.count = 0;
    q.rows = NULL;
    assert(mx_project_v1(&q, &out) == MX_OK && out.revision == 20);
}
