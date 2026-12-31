#define MXR_BUILD
#include "results.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

extern "C" {
int32_t mxn_v1_bind(uint32_t months, const double *tau, uint32_t tau_count,
                    const double *values, uint64_t value_count, void **out) noexcept;
void mxn_v1_close(void *row) noexcept;
int32_t mxn_v1_project(const void *row, double *values, uint64_t extent,
                       uint64_t output_mask) noexcept;
}

namespace {

enum class reduction { monthly_sum, policy_sum };

struct report {
    mxr_schema_v1 schema;
    reduction reduce;
    const uint32_t *outputs;

    bool monthly() const { return reduce == reduction::monthly_sum; }
    uint32_t keys() const { return monthly() ? 1 : 2; }
};

#include "results_config.inc"

constexpr uint32_t report_count = sizeof(reports) / sizeof(reports[0]);
static_assert(report_count > 0 && report_count <= 64);
static_assert(computed_outputs > 0 && computed_outputs <= 64);
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

void require(bool valid) {
    if (!valid) throw std::invalid_argument("invalid report, book or projection domain");
}

template <class Call>
int32_t status(Call call) {
    try {
        call();
        return MXR_OK;
    } catch (const std::invalid_argument &) {
        return MXR_INVALID;
    } catch (...) {
        return MXR_FAILED;
    }
}

class book_reader {
    std::ifstream stream;
    uint64_t remaining;
    uint64_t hash = 14695981039346656037ull;

public:
    explicit book_reader(const char *path)
        : stream(std::filesystem::u8path(path), std::ios::binary | std::ios::ate) {
        auto size = stream.tellg();
        if (size < 0 || !stream.seekg(0))
            throw std::runtime_error("cannot read book");
        remaining = static_cast<uint64_t>(size);
    }

    void read(void *output, size_t bytes) {
        require(bytes <= remaining);
        if (!bytes) return;
        if (!stream.read(static_cast<char *>(output), static_cast<std::streamsize>(bytes)))
            throw std::runtime_error("cannot read book");
        for (size_t i = 0; i < bytes; ++i) {
            hash ^= static_cast<const unsigned char *>(output)[i];
            hash *= 1099511628211ull;
        }
        remaining -= bytes;
    }

    template <class T>
    T read() {
        T value;
        read(&value, sizeof(T));
        return value;
    }

    uint64_t left() const { return remaining; }

    std::vector<double> series(uint64_t count) {
        require(count <= left() / sizeof(double) &&
                count <= std::numeric_limits<size_t>::max() / sizeof(double));
        std::vector<double> values(static_cast<size_t>(count));
        read(values.data(), values.size() * sizeof(double));
        return values;
    }

    std::string id() const {
        char hex[16];
        auto result = std::to_chars(hex, hex + sizeof(hex), hash, 16);
        return std::string(hex, result.ptr);
    }
};

using projection = std::unique_ptr<void, decltype(&mxn_v1_close)>;

struct policy {
    int64_t id;
    uint32_t months;
    projection row;
    std::vector<double> prebound;
};

struct book {
    std::vector<policy> policies;
    uint32_t months = 0;
    std::string id;
};

book load_book(const char *path) {
    require(path && *path);
    const uint16_t endian = 1;
    require(*reinterpret_cast<const uint8_t *>(&endian) == 1);
    book_reader input(path);
    char magic[8], schema[64];
    input.read(magic, sizeof(magic));
    input.read(schema, sizeof(schema));
    require(std::string_view(magic, sizeof(magic)) == std::string_view("MXRBK1\0\0", 8));
    require(std::string_view(schema, sizeof(schema)) == book_schema);
    auto count = input.read<uint64_t>();
    constexpr size_t record_bytes = sizeof(int64_t) + 2 * sizeof(uint32_t) + sizeof(uint64_t);
    require(count <= input.left() / record_bytes && count <= std::numeric_limits<size_t>::max());
    book result;
    result.policies.reserve(static_cast<size_t>(count));
    for (uint64_t i = 0; i < count; ++i) {
        auto id = input.read<int64_t>();
        auto months = input.read<uint32_t>();
        auto tau_count = input.read<uint32_t>();
        auto value_count = input.read<uint64_t>();
        require(months <= max_months);
        require(value_count == scalar_inputs + static_cast<uint64_t>(monthly_inputs) * months);
        auto tau = input.series(tau_count);
        auto values = input.series(value_count);
        auto prebound = input.series(static_cast<uint64_t>(prebound_outputs) * months);
        void *row = nullptr;
        auto code = mxn_v1_bind(months, tau_count ? tau.data() : nullptr, tau_count,
                                value_count ? values.data() : nullptr, value_count, &row);
        projection bound(row, mxn_v1_close);
        require(code != 1);
        if (code != 0 || !bound) throw std::runtime_error("cannot bind projection");
        result.policies.push_back({id, months, std::move(bound), std::move(prebound)});
        result.months = std::max(result.months, months);
    }
    require(input.left() == 0);
    result.id = input.id();
    return result;
}

uint32_t find_report(std::string_view name) {
    for (uint32_t i = 0; i < report_count; ++i)
        if (name == reports[i].schema.name) return i;
    return report_count;
}

struct table {
    const report &spec;
    std::vector<uint64_t> ordinals;
    std::vector<int64_t> point_ids;
    std::vector<std::vector<double>> columns;

    table(const report &description, const book &input)
        : spec(description),
          ordinals(spec.monthly() ? input.months : input.policies.size()),
          columns(spec.schema.field_count - spec.keys(), std::vector<double>(ordinals.size())) {
        std::iota(ordinals.begin(), ordinals.end(), uint64_t{0});
        if (!spec.monthly()) {
            point_ids.reserve(ordinals.size());
            for (const auto &item : input.policies) point_ids.push_back(item.id);
        }
    }

    uint64_t computed_mask() const {
        uint64_t mask = 0;
        for (size_t col = 0; col < columns.size(); ++col) {
            auto source = spec.outputs[col];
            if (source < computed_outputs) mask |= uint64_t{1} << source;
        }
        return mask;
    }

    void add(size_t position, const policy &item, const std::vector<double> &projected) {
        for (size_t col = 0; col < columns.size(); ++col) {
            uint32_t source = spec.outputs[col];
            bool computed = source < computed_outputs;
            const auto &series = computed ? projected : item.prebound;
            auto stride = computed ? computed_outputs : prebound_outputs;
            auto field = computed ? source : source - computed_outputs;
            for (uint32_t month = 0; month < item.months; ++month) {
                size_t index = static_cast<size_t>(month) * stride + field;
                require(computed || std::isfinite(series[index]));
                auto &sum = columns[col][spec.monthly() ? month : position];
                sum += series[index];
                if (!std::isfinite(sum)) throw std::runtime_error("nonfinite report total");
            }
        }
    }

    mxr_view_v1 column(std::string_view name) const {
        for (uint32_t i = 0; i < spec.schema.field_count; ++i) {
            const auto &info = spec.schema.fields[i];
            if (name != info.name) continue;
            const void *data = i == 0 ? static_cast<const void *>(ordinals.data()) :
                               i < spec.keys() ? static_cast<const void *>(point_ids.data()) :
                               columns[i - spec.keys()].data();
            return {data, ordinals.size(), sizeof(uint64_t), info.type, 0};
        }
        throw std::invalid_argument("unknown report field");
    }
};

} // namespace

struct mxr_model_v1 {
    std::mutex mutex;
    std::shared_ptr<const book> input;
};

struct mxr_result_v1 {
    std::atomic<size_t> references{1};
    std::unique_ptr<table> tables[report_count];
    std::string book_id;
    uint64_t mask = 0;
};

uint32_t mxr_report_count_v1(void) { return report_count; }

int32_t mxr_describe_v1(uint32_t ordinal, const mxr_schema_v1 **out) {
    if (!out) return MXR_INVALID;
    *out = nullptr;
    if (ordinal >= report_count) return MXR_INVALID;
    *out = &reports[ordinal].schema;
    return MXR_OK;
}

int32_t mxr_open_v1(const char *path, mxr_model_v1 **out) {
    if (!out) return MXR_INVALID;
    *out = nullptr;
    return status([&] {
        auto model = std::make_unique<mxr_model_v1>();
        model->input = std::make_shared<book>(load_book(path));
        *out = model.release();
    });
}

int32_t mxr_rebind_v1(mxr_model_v1 *model, const char *path) {
    if (!model) return MXR_INVALID;
    return status([&] {
        std::lock_guard<std::mutex> lock(model->mutex);
        model->input.reset();
        model->input = std::make_shared<book>(load_book(path));
    });
}

void mxr_close_v1(mxr_model_v1 *model) { delete model; }

int32_t mxr_run_v1(mxr_model_v1 *model, const char *const *names, uint32_t count,
                   mxr_result_v1 **out) {
    if (!out) return MXR_INVALID;
    *out = nullptr;
    if (!model || !names || !count || count > report_count) return MXR_INVALID;
    return status([&] {
        uint64_t mask = 0;
        for (uint32_t i = 0; i < count; ++i) {
            require(names[i]);
            auto ordinal = find_report(names[i]);
            require(ordinal < report_count && !(mask & (uint64_t{1} << ordinal)));
            mask |= uint64_t{1} << ordinal;
        }
        std::shared_ptr<const book> input;
        {
            std::lock_guard<std::mutex> lock(model->mutex);
            input = model->input;
        }
        require(static_cast<bool>(input));
        auto result = std::make_unique<mxr_result_v1>();
        result->mask = mask;
        result->book_id = input->id;
        std::vector<table *> selected;
        uint64_t computed_mask = 0;
        for (uint32_t i = 0; i < report_count; ++i) {
            if (!(mask & (uint64_t{1} << i))) continue;
            result->tables[i] = std::make_unique<table>(reports[i], *input);
            selected.push_back(result->tables[i].get());
            computed_mask |= selected.back()->computed_mask();
        }
        std::vector<double> projected;
        for (size_t position = 0; position < input->policies.size(); ++position) {
            const auto &item = input->policies[position];
            if (item.months && computed_mask) {
                projected.resize(static_cast<size_t>(item.months) * computed_outputs);
                if (mxn_v1_project(item.row.get(), projected.data(), projected.size(), computed_mask))
                    throw std::runtime_error("projection failed");
            }
            for (auto *output : selected) output->add(position, item, projected);
        }
        *out = result.release();
    });
}

void mxr_retain_v1(mxr_result_v1 *result) {
    if (result) result->references.fetch_add(1, std::memory_order_relaxed);
}

void mxr_release_v1(mxr_result_v1 *result) {
    if (result && result->references.fetch_sub(1, std::memory_order_acq_rel) == 1) delete result;
}

int32_t mxr_column_v1(const mxr_result_v1 *result, const char *name, const char *field,
                      mxr_view_v1 *out) {
    if (!out) return MXR_INVALID;
    *out = {};
    if (!result || !name || !field) return MXR_INVALID;
    return status([&] {
        auto ordinal = find_report(name);
        require(ordinal < report_count && result->tables[ordinal]);
        *out = result->tables[ordinal]->column(field);
    });
}

int32_t mxr_get_identity_v1(const mxr_result_v1 *result, mxr_identity_v1 *out) {
    if (!out) return MXR_INVALID;
    *out = {};
    if (!result) return MXR_INVALID;
    *out = {source_id, build_id, result->book_id.c_str(), scenario_id, result->mask};
    return MXR_OK;
}
