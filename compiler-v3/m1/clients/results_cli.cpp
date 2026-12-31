#include "../results.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

void check(int32_t status, const char *operation) {
    if (status != MXR_OK)
        throw std::runtime_error(std::string(operation) + " failed (status " +
                                 std::to_string(status) + ')');
}

void json_string(std::string_view value) {
    const char *hex = "0123456789abcdef";
    std::cout << '"';
    for (unsigned char ch : value) {
        if (ch == '"' || ch == '\\') std::cout << '\\' << ch;
        else if (ch < 32) std::cout << "\\u00" << hex[ch >> 4] << hex[ch & 15];
        else std::cout << ch;
    }
    std::cout << '"';
}

const char *type_name(uint32_t type) {
    switch (type) {
        case MXR_F64: return "f64";
        case MXR_I64: return "i64";
        case MXR_U64: return "u64";
        default: throw std::runtime_error("unknown column type");
    }
}

void schema_json(const mxr_schema_v1 &schema) {
    std::cout << "{\"name\":";
    json_string(schema.name);
    std::cout << ",\"schemaVersion\":" << schema.schema_version << ",\"fields\":[";
    for (uint32_t i = 0; i < schema.field_count; ++i) {
        if (i) std::cout << ',';
        const auto &field = schema.fields[i];
        std::cout << "{\"name\":";
        json_string(field.name);
        std::cout << ",\"unit\":";
        json_string(field.unit);
        std::cout << ",\"type\":";
        json_string(type_name(field.type));
        std::cout << ",\"key\":" << (field.is_key ? "true}" : "false}");
    }
    std::cout << "]}";
}

std::vector<const mxr_schema_v1 *> schemas() {
    std::vector<const mxr_schema_v1 *> result(mxr_report_count_v1());
    for (uint32_t i = 0; i < result.size(); ++i)
        check(mxr_describe_v1(i, &result[i]), "describe report");
    return result;
}

void describe() {
    auto reports = schemas();
    std::cout << "{\"reports\":[";
    for (std::size_t i = 0; i < reports.size(); ++i) {
        if (i) std::cout << ',';
        schema_json(*reports[i]);
    }
    std::cout << "]}\n";
}

void identity_json(const mxr_identity_v1 &id) {
    std::cout << "{\"source\":";
    json_string(id.source);
    std::cout << ",\"build\":";
    json_string(id.build);
    std::cout << ",\"book\":";
    json_string(id.book);
    std::cout << ",\"scenario\":";
    json_string(id.scenario);
    std::cout << ",\"requestMask\":\"" << id.request_mask << "\"}";
}

template <class T>
T read_value(const mxr_view_v1 &view, uint64_t index) {
    T value;
    const auto *bytes = static_cast<const unsigned char *>(view.data);
    std::memcpy(&value, bytes + index * view.stride_bytes, sizeof(T));
    return value;
}

void value_json(const mxr_view_v1 &view, uint64_t index) {
    switch (view.type) {
        case MXR_F64: {
            auto value = read_value<double>(view, index);
            if (!std::isfinite(value)) throw std::runtime_error("non-finite result");
            std::cout << value;
            break;
        }
        case MXR_I64: std::cout << '"' << read_value<int64_t>(view, index) << '"'; break;
        case MXR_U64: std::cout << '"' << read_value<uint64_t>(view, index) << '"'; break;
    }
}

void report_json(const mxr_result_v1 *result, const mxr_schema_v1 &schema,
                 uint64_t offset, uint64_t limit) {
    std::vector<mxr_view_v1> views(schema.field_count);
    for (uint32_t i = 0; i < schema.field_count; ++i) {
        auto &view = views[i];
        check(mxr_column_v1(result, schema.name, schema.fields[i].name, &view), "open column");
        type_name(view.type);
        if (view.type != schema.fields[i].type || view.length != views.front().length ||
            (view.length && (!view.data || view.stride_bytes < 8 ||
             view.length - 1 > (std::numeric_limits<std::size_t>::max() - 8) / view.stride_bytes)))
            throw std::runtime_error("invalid result view");
    }
    uint64_t rows = views.empty() ? 0 : views.front().length;
    uint64_t begin = std::min(offset, rows);
    uint64_t shown = std::min(limit, rows - begin);
    std::cout << "{\"schema\":";
    schema_json(schema);
    std::cout << ",\"rowCount\":\"" << rows << "\",\"offset\":\"" << begin << "\",\"columns\":[";
    for (std::size_t col = 0; col < views.size(); ++col) {
        if (col) std::cout << ',';
        std::cout << '[';
        for (uint64_t i = 0; i < shown; ++i) {
            if (i) std::cout << ',';
            value_json(views[col], begin + i);
        }
        std::cout << ']';
    }
    std::cout << "]}";
}

void run(const std::string &path, std::vector<const char *> names, uint64_t offset, uint64_t limit) {
    const auto all = schemas();
    std::vector<const mxr_schema_v1 *> selected;
    for (const auto *name : names) {
        auto match = std::find_if(all.begin(), all.end(), [name](auto *schema) {
            return std::string_view(schema->name) == name;
        });
        if (match == all.end()) throw std::runtime_error("unknown report");
        if (std::find(selected.begin(), selected.end(), *match) != selected.end())
            throw std::runtime_error("duplicate report");
        selected.push_back(*match);
    }

    mxr_model_v1 *input = nullptr;
    check(mxr_open_v1(path.c_str(), &input), "open book");
    std::unique_ptr<mxr_model_v1, decltype(&mxr_close_v1)> model(input, mxr_close_v1);
    mxr_result_v1 *output = nullptr;
    check(mxr_run_v1(model.get(), names.data(), static_cast<uint32_t>(names.size()), &output),
          "run reports");
    std::unique_ptr<mxr_result_v1, decltype(&mxr_release_v1)> result(output, mxr_release_v1);
    mxr_identity_v1 identity{};
    check(mxr_get_identity_v1(result.get(), &identity), "read identity");

    std::cout << "{\"identity\":";
    identity_json(identity);
    std::cout << ",\"reports\":[";
    for (std::size_t i = 0; i < selected.size(); ++i) {
        if (i) std::cout << ',';
        report_json(result.get(), *selected[i], offset, limit);
    }
    std::cout << "]}\n";
}

uint64_t count(std::string_view value) {
    uint64_t result = 0;
    auto end = value.data() + value.size();
    auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::runtime_error("expected an unsigned row count");
    return result;
}

} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
#else
int main(int argc, char **argv) {
#endif
    try {
        std::vector<std::string> args;
        for (int i = 1; i < argc; ++i) args.push_back(std::filesystem::path(argv[i]).u8string());
        std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
        if (args.size() == 1 && args[0] == "describe") {
            describe();
        } else if ((args.size() >= 3 && args[0] == "run") ||
                   (args.size() >= 5 && args[0] == "page")) {
            const bool page = args[0] == "page";
            std::vector<const char *> reports;
            for (std::size_t i = page ? 4 : 2; i < args.size(); ++i) reports.push_back(args[i].c_str());
            run(args[1], reports, page ? count(args[2]) : 0,
                page ? count(args[3]) : std::numeric_limits<uint64_t>::max());
        } else {
            std::cerr << "Usage: results_cli describe | run BOOK REPORT... | "
                         "page BOOK OFFSET LIMIT REPORT...\n";
            return 2;
        }
        return std::cout ? 0 : 1;
    } catch (const std::exception &failure) {
        std::cerr << failure.what() << '\n';
        return 1;
    }
}
