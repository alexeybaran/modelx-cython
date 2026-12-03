# cython: boundscheck=False, wraparound=False, freethreading_compatible=True
cpdef double step(const double[::1] x, long long t) noexcept nogil:
    return x[t % x.shape[0]] * 2.0

cpdef double scale(double a, double b) noexcept nogil:
    return a * b
