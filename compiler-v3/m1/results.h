#ifndef MXR_RESULTS_H
#define MXR_RESULTS_H

#include <stdint.h>

#if defined(_WIN32)
#  if defined(MXR_BUILD)
#    define MXR_API __declspec(dllexport)
#  else
#    define MXR_API __declspec(dllimport)
#  endif
#else
#  define MXR_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mxr_model_v1 mxr_model_v1;
typedef struct mxr_result_v1 mxr_result_v1;

enum { MXR_OK = 0, MXR_INVALID = 1, MXR_FAILED = 2 };
enum { MXR_F64 = 1, MXR_I64 = 2, MXR_U64 = 3 };

typedef struct {
    const char *name;
    const char *unit;
    uint32_t type;
    uint32_t is_key;
} mxr_field_v1;

typedef struct {
    const char *name;
    const mxr_field_v1 *fields;
    uint32_t field_count;
    uint32_t schema_version;
} mxr_schema_v1;

typedef struct {
    const void *data;
    uint64_t length;
    uint64_t stride_bytes;
    uint32_t type;
    uint32_t reserved;
} mxr_view_v1;

typedef struct {
    const char *source;
    const char *build;
    const char *book;
    const char *scenario;
    uint64_t request_mask;
} mxr_identity_v1;

/* Names and paths are UTF-8. Schemas live as long as the loaded library. */
MXR_API uint32_t mxr_report_count_v1(void);
MXR_API int32_t mxr_describe_v1(uint32_t ordinal, const mxr_schema_v1 **out);
MXR_API int32_t mxr_open_v1(const char *book_path, mxr_model_v1 **out);
/* Replace the whole book on success. After a failed rebind, the model rejects
   new runs until a successful rebind. Previously returned results remain valid.
   Close the model after concurrent run and rebind calls have finished. */
MXR_API int32_t mxr_rebind_v1(mxr_model_v1 *model, const char *book_path);
MXR_API void mxr_close_v1(mxr_model_v1 *model);
MXR_API int32_t mxr_run_v1(mxr_model_v1 *model, const char *const *reports,
                          uint32_t count, mxr_result_v1 **out);

/* Columns and identity strings live through the last retained result handle.
   A column has no missing coordinates. An empty column has length zero. */
MXR_API void mxr_retain_v1(mxr_result_v1 *result);
MXR_API void mxr_release_v1(mxr_result_v1 *result);
MXR_API int32_t mxr_column_v1(const mxr_result_v1 *result, const char *report,
                             const char *field, mxr_view_v1 *out);
MXR_API int32_t mxr_get_identity_v1(const mxr_result_v1 *result, mxr_identity_v1 *out);

#ifdef __cplusplus
}
#endif
#endif
