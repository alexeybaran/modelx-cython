/*
MIT License

Copyright (c) 2022 lifelib Developers

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
// Built-ins of the neutral schedule (BACKEND-SPEC 6, 7), hand-written, model independent, for C (the Cython loop
// form and the CPU check of the GPU form) and CUDA C++ (PILOT_GPU: the kernel). Python semantics where the spec
// asks for them (// and % floor, CPython pow special cases, truncating f64 -> i64); native round, pow and floor as the
// owner's rule allows (no decimal-round emulation).
#pragma once
#ifdef PILOT_GPU
#define PILOT_DEV static __device__ __forceinline__
#define PILOT_CONST static __constant__
typedef long long i64;
typedef unsigned long long u64;
#define INFINITY __longlong_as_double(0x7ff0000000000000LL)
#define NAN __longlong_as_double(0x7ff8000000000000LL)
#else
#include <math.h>
#include <stdint.h>
// PILOT_NO_BOUNDS (analysis only, off: the coordinator's ruling): no index / history-window range checks. The checks
// set the specification's INDEX and HIST flags, which are outputs; they stay on every path where they could fire.
#ifdef PILOT_CPU_NOFORCEINLINE  // speed round: the built-ins and generated functions are always inlined on the CPU
#define PILOT_DEV static inline
#else
#define PILOT_DEV static inline __attribute__((always_inline))
#endif
#define PILOT_CONST static const
typedef long long i64;
typedef unsigned long long u64;
#endif
#define PY_INDEX 1
#define PY_DIV0 2
#define PY_POW 4
#define PY_ROUND 64

// ---- 5a and 5b are the rule (BACKEND-TASK 3 rule 3, spec 2a); the switches stay for analysis only -------------
// PILOT_RED_F64:   5a off: the f32 build's per-thread value, warp tree and warp-order adds in binary64
// PILOT_ROUND_F64: 5b off: the f32 build's round(x, n), round(x) and float-to-int casts through binary64
// pilot_out_t: a month's quantity as Month hands it to a driver; pilot_red_t: the in-block reduction's type. Both
// are binary32 in an all-binary32 build with 5a on: the per-thread value is exact either way.
#if defined(PILOT_PREC_F32) && !defined(PILOT_RED_F64)
typedef float pilot_out_t;
typedef float pilot_red_t;
#else
typedef double pilot_out_t;
typedef double pilot_red_t;
#endif

// the State is generated per model; the built-ins only touch its flags through these macros
#define PY_FLAG(s, f) ((s)->err |= (f))

PILOT_DEV i64 f2i(double x) {
    if (x != x) return 0;
    if (x >= 9.223372036854775807e18) return (i64)0x7fffffffffffffffLL;
    if (x <= -9.223372036854775808e18) return (i64)(-0x7fffffffffffffffLL - 1);
    return (i64)x;
}
PILOT_DEV double max_d(double a, double b) { return b > a ? b : a; }
PILOT_DEV double min_d(double a, double b) { return b < a ? b : a; }
PILOT_DEV float max_r(float a, float b) { return b > a ? b : a; }
PILOT_DEV float min_r(float a, float b) { return b < a ? b : a; }
PILOT_DEV i64 max_i(i64 a, i64 b) { return b > a ? b : a; }
PILOT_DEV i64 min_i(i64 a, i64 b) { return b < a ? b : a; }
PILOT_DEV double fabs_d(double x) { return fabs(x); }
PILOT_DEV float fabs_r(float x) { return fabsf(x); }
// exp(x) - 1 and log(1 + x) without cancellation (the converter's stable forms, BACKEND-SPEC 6 and 6b): native
// functions, libm on the CPU, CUDA's expm1/log1p and expm1f/log1pf on the GPU. Domain error and overflow give the
// native result and set no flag (log1p(-1) = -inf, log1p(x < -1) = NaN, expm1 overflow = +inf).
PILOT_DEV double expm1_d(double x) { return expm1(x); }
PILOT_DEV float expm1_r(float x) { return expm1f(x); }
#define log1p_d(s, x) log1p((double)(x))
#define log1p_r(s, x) log1pf((float)(x))
PILOT_DEV i64 abs_i(i64 x) { return x < 0 ? (i64)(0ULL - (u64)x) : x; }

// table index with Python's negative-index rule, checked
#define ix(s, i, n) ix_((&(s)->err), (i), (n))
PILOT_DEV i64 ix_(i64* err, i64 i, i64 n) {
    if (i < 0) i += n;
#ifndef PILOT_NO_BOUNDS
    if (i < 0 || i >= n) { *err |= PY_INDEX; return 0; }
#else
    (void)err;
#endif
    return i;
}

// a / b with the division-by-zero flag
#define divc_d(s, a, b) divc_d_((&(s)->err), (a), (b))
#define divc_r(s, a, b) divc_r_((&(s)->err), (a), (b))
PILOT_DEV double divc_d_(i64* err, double a, double b) { if (b == 0.0) { *err |= PY_DIV0; return 0.0; } return a / b; }
PILOT_DEV float divc_r_(i64* err, float a, float b) { if (b == 0.0f) { *err |= PY_DIV0; return 0.0f; } return a / b; }

// Python's // and % (CPython float_divmod; integer floor division), flag on a zero divisor
#define floordiv_d(s, a, b) floordiv_d_((&(s)->err), (a), (b))
#define floordiv_r(s, a, b) floordiv_r_((&(s)->err), (a), (b))
#define floordiv_i(s, a, b) floordiv_i_((&(s)->err), (a), (b))
#define mod_d(s, a, b) mod_d_((&(s)->err), (a), (b))
#define mod_r(s, a, b) mod_r_((&(s)->err), (a), (b))
#define mod_i(s, a, b) mod_i_((&(s)->err), (a), (b))
PILOT_DEV double floordiv_d_(i64* err, double vx, double wx) {
    if (wx == 0.0) { *err |= PY_DIV0; return 0.0; }
    double mod = fmod(vx, wx), div = (vx - mod) / wx, fd;
    if (mod != 0.0) { if ((wx < 0.0) != (mod < 0.0)) { mod += wx; div -= 1.0; } }
    if (div != 0.0) { fd = floor(div); if (div - fd > 0.5) fd += 1.0; }
    else fd = copysign(0.0, vx / wx);
    return fd;
}
PILOT_DEV float floordiv_r_(i64* err, float vx, float wx) {
    if (wx == 0.0f) { *err |= PY_DIV0; return 0.0f; }
    float mod = fmodf(vx, wx), div = (vx - mod) / wx, fd;
    if (mod != 0.0f) { if ((wx < 0.0f) != (mod < 0.0f)) { mod += wx; div -= 1.0f; } }
    if (div != 0.0f) { fd = floorf(div); if (div - fd > 0.5f) fd += 1.0f; }
    else fd = copysignf(0.0f, vx / wx);
    return fd;
}
PILOT_DEV i64 floordiv_i_(i64* err, i64 a, i64 b) {
    if (b == 0) { *err |= PY_DIV0; return 0; }
    i64 q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) q -= 1;
    return q;
}
PILOT_DEV double mod_d_(i64* err, double vx, double wx) {
    if (wx == 0.0) { *err |= PY_DIV0; return 0.0; }
    double mod = fmod(vx, wx);
    if (mod != 0.0) { if ((wx < 0.0) != (mod < 0.0)) mod += wx; }
    else mod = copysign(0.0, wx);
    return mod;
}
PILOT_DEV float mod_r_(i64* err, float vx, float wx) {
    if (wx == 0.0f) { *err |= PY_DIV0; return 0.0f; }
    float mod = fmodf(vx, wx);
    if (mod != 0.0f) { if ((wx < 0.0f) != (mod < 0.0f)) mod += wx; }
    else mod = copysignf(0.0f, wx);
    return mod;
}
PILOT_DEV i64 mod_i_(i64* err, i64 a, i64 b) {
    if (b == 0) { *err |= PY_DIV0; return 0; }
    i64 r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) r += b;
    return r;
}

// float ** float: CPython float_pow's special cases, then the maths library's pow / powf
#if !defined(PILOT_GPU) && !defined(PILOT_CPU_LIBM_POW) && defined(__GLIBC__)
// speed round: glibc's pow core without the errno wrapper (__pow_finite@GLIBC_2.15 is an alias of __ieee754_pow: the
// same values; the special cases are handled above it, CPython's in pow_d_). PILOT_CPU_LIBM_POW=1: plain pow.
#include <dlfcn.h>
typedef double (*pilot_pow_fn)(double, double);
static pilot_pow_fn pilot_pow_resolve() {   // once, at start-up; plain pow if the symbol is absent
    void* p = dlvsym(RTLD_DEFAULT, "__pow_finite", "GLIBC_2.15");
    return p ? (pilot_pow_fn)p : (pilot_pow_fn)&pow;
}
static const pilot_pow_fn pilot_pow_core = pilot_pow_resolve();
#define PILOT_POW_CORE pilot_pow_core
#else
#define PILOT_POW_CORE pow
#endif
#define pow_d(s, a, b) pow_d_((&(s)->err), (a), (b))
#define pow_r(s, a, b) pow_r_((&(s)->err), (a), (b))
#define ipow_i(s, a, b) ipow_i_((&(s)->err), (a), (b))
PILOT_DEV double pow_d_(i64* err, double iv, double iw) {
    if (iw == 0.0) return 1.0;
    if (iv != iv) return iv;
    if (iw != iw) return iv == 1.0 ? 1.0 : iw;
    if (iv == 0.0 && iw < 0.0) { *err |= PY_POW; return 0.0; }
    int neg = 0;
    if (iv < 0.0) {
        if (iw != floor(iw)) { *err |= PY_POW; return 0.0; }
        iv = -iv;
        neg = fmod(fabs(iw), 2.0) == 1.0;
    }
    if (iv == 1.0) return neg ? -1.0 : 1.0;
    double r = PILOT_POW_CORE(iv, iw);
    return neg ? -r : r;
}
PILOT_DEV float pow_r_(i64* err, float iv, float iw) {
    if (iw == 0.0f) return 1.0f;
    if (iv != iv) return iv;
    if (iw != iw) return iv == 1.0f ? 1.0f : iw;
    if (iv == 0.0f && iw < 0.0f) { *err |= PY_POW; return 0.0f; }
    int neg = 0;
    if (iv < 0.0f) {
        if (iw != floorf(iw)) { *err |= PY_POW; return 0.0f; }
        iv = -iv;
        neg = fmodf(fabsf(iw), 2.0f) == 1.0f;
    }
    if (iv == 1.0f) return neg ? -1.0f : 1.0f;
    float r = powf(iv, iw);
    return neg ? -r : r;
}
PILOT_DEV i64 ipow_i_(i64* err, i64 a, i64 b) {
    if (b < 0) { *err |= PY_POW; return 0; }
    u64 r = 1, x = (u64)a;
    while (b > 0) { if (b & 1) r *= x; x *= x; b >>= 1; }
    return (i64)r;
}

// round(x, n) and round(x): native (round half to even through nearbyint in the default rounding mode)
#define round_n(s, x, n) round_n_((&(s)->err), (x), (n))
#define round_i(s, x) round_i_((&(s)->err), (x))
PILOT_DEV double round_n_(i64* err, double x, i64 n) {
    if (x != x || isinf(x) || n > 323) return x;
    if (n < 0) { *err |= PY_ROUND; return x; }
    if (n > 22) return x;                    // 10**n is not exact beyond 22: x is already that precise
    double p = 1.0;
    for (i64 k = 0; k < n; ++k) p *= 10.0;
    double y = x * p;
    if (isinf(y)) return x;
    return nearbyint(y) / p;
}
PILOT_DEV i64 round_i_(i64* err, double x) {
    if (x != x || isinf(x)) { *err |= PY_ROUND; return 0; }
    return f2i(nearbyint(x));
}
// 5b: the same in binary32 (rintf(x * 10^n) / 10^n; 10^n exact in binary32 up to n = 10)
#define round_n_r(s, x, n) round_n_r_((&(s)->err), (x), (n))
#define round_i_r(s, x) round_i_r_((&(s)->err), (x))
PILOT_DEV i64 f2i_r(float x) {
#ifdef PILOT_ROUND_F64
    return f2i((double)x);
#else
    if (x != x) return 0;
    if (x >= 9.223372036854775807e18f) return (i64)0x7fffffffffffffffLL;
    if (x <= -9.223372036854775808e18f) return (i64)(-0x7fffffffffffffffLL - 1);
    return (i64)x;
#endif
}
PILOT_DEV float round_n_r_(i64* err, float x, i64 n) {
#ifdef PILOT_ROUND_F64
    return (float)round_n_(err, (double)x, n);
#else
    if (x != x || isinf(x) || n > 323) return x;
    if (n < 0) { *err |= PY_ROUND; return x; }
    if (n > 22) return x;
    float p = 1.0f;
    for (i64 k = 0; k < n; ++k) p *= 10.0f;
    const float y = x * p;
    if (isinf(y)) return x;
    return rintf(y) / p;
#endif
}
PILOT_DEV i64 round_i_r_(i64* err, float x) {
#ifdef PILOT_ROUND_F64
    return round_i_(err, (double)x);
#else
    if (x != x || isinf(x)) { *err |= PY_ROUND; return 0; }
    return f2i_r(rintf(x));
#endif
}
