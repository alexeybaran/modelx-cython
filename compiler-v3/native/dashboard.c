#include "mx.h"
#include <inttypes.h>
#include <stdio.h>

/* Simulate the order in which the event loop receives completed jobs.
   Each line supplies current selection, job revision and the job's growth. */
int main(void) {
    const mx_row_v1 book[] = {{100,0}, {250,1}, {100,3}, {500,12}, {120,120}};
    enum { COUNT = sizeof(book) / sizeof(*book) };
    double data[COUNT];
    mx_request_v1 q = {sizeof(q), 1, COUNT, 0, 0, book};
    mx_result_v1 out = {sizeof(out), COUNT, data, 0, 0};
    uint64_t selected;
    int fields;
    while ((fields = scanf("%" SCNu64 " %" SCNu64 " %lf", &selected,
                           &q.revision, &q.growth)) == 3) {
        int code = mx_project_v1(&q, &out);
        if (code) printf("error %d\n", code);
        else if (out.revision != selected) printf("stale %" PRIu64 "\n", out.revision);
        else {
            double total = 0;
            for (unsigned i = 0; i < COUNT; ++i) total += data[i];
            printf("show %" PRIu64 " %.17g\n", out.revision, total);
        }
        fflush(stdout);
    }
    return fields == EOF ? 0 : 1;
}
