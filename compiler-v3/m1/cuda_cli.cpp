#include "cuda_api.h"
#include <charconv>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string_view>
#include <vector>

template<class Number>
static bool parse(std::string_view text, Number &number) {
    const auto result = std::from_chars(text.data(), text.data() + text.size(), number);
    return result.ptr == text.data() + text.size() && result.ec == std::errc{};
}

static int error(int status) {
    const char *messages[] = {"ok", "invalid request", "workspace capacity", "nonfinite result",
                              "depth limit", "unfinished coordinate", "CUDA driver failure",
                              "required CUDA launch disabled", "request cancelled"};
    std::cerr << messages[status] << '\n';
    return status;
}

int main(int argc, char **argv) {
    mx_cuda_control control{};
    int i = 1;
    bool evidence = false;
    for (; i < argc; ++i) {
        const std::string_view option = argv[i];
        if (option.substr(0, 2) != "--") break;
        if (option == "--evidence") evidence = true;
        else if (option == "--disable-launch") control.mode = MX_CUDA_DISABLE_LAUNCH;
        else if (option == "--cancel") control.mode = MX_CUDA_CANCEL_BEFORE_PUBLISH;
        else if (option.substr(0, 8) == "--depth=" && parse(option.substr(8), control.depth_limit)) {}
        else if (option.substr(0, 12) == "--workspace=" &&
                 parse(option.substr(12), control.workspace_limit)) {}
        else return error(MX_CUDA_INPUT);
    }
    if (argc - i < 2) return error(MX_CUDA_INPUT);
    const std::string_view placement = argv[i++];
    if (placement != "device" && placement != "host" && placement != "stack")
        return error(MX_CUDA_INPUT);
    const char *root = argv[i++];
#ifdef MX_CUDA_RECURSIVE
    int32_t month{};
    if (i == argc || !parse(argv[i++], month)) return error(MX_CUDA_INPUT);
#endif
    if ((argc - i) % 5 != 0) return error(MX_CUDA_INPUT);
    std::vector<mx_cuda_row> rows;
    while (i < argc) {
        mx_cuda_row row{};
        row.receiver = argv[i++];
        if (!parse(argv[i++], row.key) || !parse(argv[i++], row.opening) ||
            !parse(argv[i++], row.horizon) || !parse(argv[i++], row.growth))
            return error(MX_CUDA_INPUT);
        rows.push_back(row);
    }
    mx_cuda_session *raw = nullptr;
    const unsigned route = placement == "host" ? MX_CUDA_HOST :
                           placement == "stack" ? MX_CUDA_STACK : MX_CUDA_DEVICE;
    const int open = mx_cuda_open_v1(route, &raw);
    if (open) return error(open);
    const std::unique_ptr<mx_cuda_session, decltype(&mx_cuda_close_v1)> session(raw, mx_cuda_close_v1);
    std::vector<double> values(rows.size());
#ifdef MX_CUDA_RECURSIVE
    const int status = mx_cuda_cells_v1(raw, rows.data(), rows.size(), root, month, &control, values.data());
#else
    const int status = mx_cuda_report_v1(raw, rows.data(), rows.size(), root, &control, values.data());
#endif
    if (status) return error(status);
    std::cout << std::setprecision(17);
    for (double value : values) std::cout << value << '\n';
    if (evidence) {
        mx_cuda_evidence ev{};
        if (mx_cuda_evidence_v1(raw, &ev)) return error(MX_CUDA_INPUT);
        std::cout << "launches=" << ev.launches << " syncs=" << ev.syncs
                  << " writes=" << ev.device_writes << " depth=" << ev.depth
                  << " continuations=" << ev.continuations << " consumed=" << ev.consumed
                  << " handoff_writes=" << ev.handoff_writes << " handoff_reads=" << ev.handoff_reads
                  << " reverse_writes=" << ev.reverse_writes << " workspace=" << ev.workspace << '\n';
#ifdef MX_CUDA_RECURSIVE
        for (unsigned index = 0; index < ev.completed; ++index) {
            mx_cuda_coordinate c{};
            if (mx_cuda_completed_v1(raw, index, &c)) return error(MX_CUDA_INPUT);
            std::cout << c.receiver << ' ' << c.key << ' ' << c.cell << ' ' << c.month
                      << ' ' << c.depth << '\n';
        }
#endif
    }
}
