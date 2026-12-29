#include "mx.h"
#include <iomanip>
#include <iostream>

int main() {
    mx_row_v1 rows[MX_ROWS];
    double values[MX_ROWS];
    mx_request_v1 q{sizeof(q), 0, 0, 1, 0, rows};
    mx_result_v1 out{sizeof(out), MX_ROWS, values, 0, 0};
    if (!(std::cin >> q.workers >> q.growth >> q.count) || q.count > MX_ROWS) return 1;
    for (uint32_t i = 0; i < q.count; ++i)
        if (!(std::cin >> rows[i].opening >> rows[i].months)) return 1;
    if (int status = mx_project_v1(&q, &out)) return 10 + status;
    std::cout << std::setprecision(17);
    for (uint32_t i = 0; i < q.count; ++i) std::cout << values[i] << '\n';
}
