# cython: language_level=3, cdivision=True, boundscheck=False, wraparound=False
# distutils: language = c++
import numpy as np
from Term_US_SEC_nomx_cy._mx_classes cimport _c_Projection
from libc.math cimport fabs, expm1, log1p, NAN, INFINITY

ctypedef long long i64
ctypedef unsigned long long u64

cdef extern from "_mx_loop_arithmetic.h" nogil:
    i64 ix_(i64 *, i64, i64)
    i64 f2i(double)
    i64 max_i(i64, i64)
    i64 min_i(i64, i64)
    double max_d(double, double)
    double min_d(double, double)
    double pow_d_(i64 *, double, double)
    i64 ipow_i_(i64 *, i64, i64)
    i64 abs_i(i64)
    double divc_d_(i64 *, double, double)
    double floordiv_d_(i64 *, double, double)
    i64 floordiv_i_(i64 *, i64, i64)
    double mod_d_(i64 *, double, double)
    i64 mod_i_(i64 *, i64, i64)
    double round_n_(i64 *, double, i64)
    i64 round_i_(i64 *, double)

cdef struct Book:
    i64 nrows
    const i64 * v_age_at_entry
    const double * v_class_factor
    const i64 * v_duration_mth
    const i64 * v_has_plt_mort_factor_override
    i64 v_mort_age_first
    i64 v_mort_age_last
    const double * v_mort_table_array
    const double * v_plt_mort_factor_override
    const i64 * v_point_id
    const double * v_policy_count
    const i64 * v_policy_term
    const i64 * v_prem_cycle
    const i64 * v_premium_first_year
    const i64 * v_premium_last_year
    const double * v_premium_rates_array
    const i64 * v_premium_schedule
    const double * v_shock_lapse_bucket_rate
    i64 v_shock_lapse_buckets
    const double * v_shock_lapse_jump_hi
    const double * v_shock_lapse_jump_lo
    const double * v_sum_assured
    double *assumption_mort_rate_mth

from libc.math cimport erf, exp, log, sqrt

cdef struct State:
    i64 length, err, cell_error
    i64 k_policy_term
    i64 k_premium_schedule
    double k_jump_ratio
    double k_shock_lapse_rate
    i64 k_age_at_entry
    i64 k_expiry_mth
    i64 k_duration_mth_init
    i64 k_proj_len
    bint ready_proj_len
    i64 k_t_entry
    double k_policy_count
    double k_pols_if_init
    double k_plt_mort_factor_init_formula
    double k_plt_mort_factor_init
    double k_sum_assured
    i64 k_prem_cycle
    double k_modal_factor
    double k_class_factor
    i64 v_duration_mth
    bint v_is_active
    i64 v_duration
    i64 v_policy_year
    bint v_conv_elig
    double v_conv_rate
    double v_conv_rate_mth
    double r_conv_rate_mth[2]
    double v_pols_if_at_BEF_NB
    double r_pols_if_at_BEF_NB[2]
    double v_pols_new_biz
    double r_pols_new_biz[2]
    double v_pols_if_at_BEF_DECR
    double v_pols_if
    double v_inflation_factor
    double v_expenses
    double v_premiums
    double v_premium_taxes
    double v_comm_rate
    double v_commissions
    double v_pols_surv
    bint done_pols_surv
    double v_pols_conv
    double v_conv_credits
    double v_pols_death
    bint done_pols_death
    double v_claims
    double v_net_cf
    i64 time_mort_rate
    double value_mort_rate
    i64 time_lapse_rate_mth
    double value_lapse_rate_mth
    i64 time_mort_rate_base
    double value_mort_rate_base
    i64 time_lapse_rate
    double value_lapse_rate
    i64 time_premium_pp_ann
    double value_premium_pp_ann
    i64 time_premium_pp
    double value_premium_pp
    i64 time_mort_rate_mth
    double value_mort_rate_mth

cdef inline double h_conv_rate_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_conv_rate_mth[month & 1]

cdef inline double h_pols_if_at_BEF_NB(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_pols_if_at_BEF_NB[month & 1]

cdef inline double h_pols_new_biz(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_pols_new_biz[month & 1]
cdef inline i64 constant_policy_term(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_term[nd]

cdef inline i64 constant_premium_schedule(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_premium_schedule[nd]

cdef inline double constant_jump_ratio(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_n = 0
    l_n = s.k_policy_term
    return divc_d_(&s.err, call_keyed_premium_pp_ann_py(b, nd, s, t, (<i64>(<u64>(l_n) + <u64>(<i64>1)))), call_keyed_premium_pp_ann_py(b, nd, s, t, l_n))

cdef inline double constant_shock_lapse_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_i = 0
    cdef double l_j = 0
    cdef i64 l_n = 0
    l_j = s.k_jump_ratio
    l_n = b.v_shock_lapse_buckets
    for l_i in range(<i64>0, l_n, 1):
        if (((b.v_shock_lapse_jump_lo[1 * ix_(&s.err, l_i, 5)]) < (l_j)) and ((l_j) <= (b.v_shock_lapse_jump_hi[1 * ix_(&s.err, l_i, 5)]))):
            return b.v_shock_lapse_bucket_rate[1 * ix_(&s.err, l_i, 5)]
    return b.v_shock_lapse_bucket_rate[1 * ix_(&s.err, (<i64>(<u64>(l_n) - <u64>(<i64>1))), 5)]

cdef inline i64 constant_age_at_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_age_at_entry[nd]

cdef inline i64 constant_expiry_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(<i64>95) - <u64>(s.k_age_at_entry))))))

cdef inline i64 constant_duration_mth_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_duration_mth[nd]

cdef inline i64 constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_n = 0
    l_n = (<i64>(<u64>(s.k_expiry_mth) - <u64>(s.k_duration_mth_init)))
    if ((l_n) <= (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if ((s.k_policy_term) < (<i64>10)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if ((s.k_age_at_entry) < (<i64>18)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    return l_n

cdef inline i64 lazy_constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_proj_len:
        s.k_proj_len = constant_proj_len(b, nd, s, 0)
        s.ready_proj_len = True
    return s.k_proj_len

cdef inline i64 constant_t_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_i(<i64>0, (<i64>(0 - <u64>(s.k_duration_mth_init))))

cdef inline double constant_policy_count(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_count[nd]

cdef inline double constant_pols_if_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.k_duration_mth_init) > (<i64>0)) else 0.0)

cdef inline double constant_plt_mort_factor_init_formula(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return min_d(((1.0) + (((0.55) * (((s.k_jump_ratio) - (1.0)))))), 8.0)

cdef inline double constant_plt_mort_factor_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_plt_mort_factor_override[nd]) != (<i64>0)):
        return b.v_plt_mort_factor_override[nd]
    return s.k_plt_mort_factor_init_formula

cdef inline double constant_sum_assured(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_sum_assured[nd]

cdef inline i64 constant_prem_cycle(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_prem_cycle[nd]

cdef inline double constant_modal_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_c = 0
    l_c = s.k_prem_cycle
    if ((l_c) == (<i64>12)):
        return 1.0
    else:
        if ((l_c) == (<i64>6)):
            return 0.52
        else:
            if ((l_c) == (<i64>3)):
                return 0.27
            else:
                return 0.08333

cdef inline double constant_class_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_class_factor[nd]

cdef inline i64 phase_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline bint phase_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (s.v_duration_mth)) and ((s.v_duration_mth) < (s.k_expiry_mth)))

cdef inline i64 phase_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, s.v_duration_mth, <i64>12)

cdef inline i64 phase_policy_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.v_duration) + <u64>(<i64>1)))

cdef inline bint phase_conv_elig(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.v_is_active and call_keyed_conv_elig_py(b, nd, s, t, s.v_policy_year))

cdef inline double phase_conv_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef bint l_final = 0
    if (not (s.v_conv_elig)):
        return 0.0
    l_final = (not (call_keyed_conv_elig_py(b, nd, s, t, (<i64>(<u64>(s.v_policy_year) + <u64>(<i64>1))))))
    return (0.0 if l_final else 0.0)

cdef inline double phase_conv_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (s.v_conv_rate)), 0.08333333333333333)))

cdef inline double phase_pols_if_at_BEF_NB(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return s.k_pols_if_init
    return ((((((((h_pols_if_at_BEF_NB(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (h_pols_new_biz(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))) * ((((<double>(<i64>1))) - (bound_input_mort_rate_mth(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))) * ((((<double>(<i64>1))) - (h_conv_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))) * ((((<double>(<i64>1))) - (call_pure_lapse_rate_mth(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))

cdef inline double phase_pols_new_biz(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.v_duration_mth) == (<i64>0)) else 0.0)

cdef inline double phase_pols_if_at_BEF_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_pols_if_at_BEF_NB) + (s.v_pols_new_biz))

cdef inline double phase_pols_if(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_pols_if_at_BEF_DECR

cdef inline double phase_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return pow_d_(&s.err, 1.02, (((<double>(t))) / ((<double>(<i64>12)))))

cdef inline double phase_expenses(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((300.0) * (s.v_pols_new_biz))) + (((((2.5) * (s.v_inflation_factor))) * (s.v_pols_if))))

cdef inline double phase_premiums(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((cached_premium_pp(b, nd, s, t)) * (s.v_pols_if))

cdef inline double phase_premium_taxes(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((0.02) * (s.v_premiums))

cdef inline double phase_comm_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_y = 0
    if (not (s.v_is_active)):
        return 0.0
    l_y = s.v_duration
    return (0.8 if ((l_y) == (<i64>0)) else (0.05 if ((l_y) < (s.k_policy_term)) else 0.02))

cdef inline double phase_commissions(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_comm_rate) * (s.v_premiums))

cdef inline double phase_pols_surv(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((s.v_pols_if) * ((((<double>(<i64>1))) - (bound_input_mort_rate_mth(b, nd, s, t))))) if s.v_is_active else 0.0)

cdef inline double conditional_pols_surv(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_pols_surv:
        s.v_pols_surv = phase_pols_surv(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_pols_surv = True
    return s.v_pols_surv

cdef inline double phase_pols_conv(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((conditional_pols_surv(b, nd, s, t + (0))) * (s.v_conv_rate_mth)) if s.v_is_active else 0.0)

cdef inline double phase_conv_credits(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((cached_premium_pp_ann(b, nd, s, t)) * (s.v_pols_conv)) if ((s.v_duration) >= (<i64>1)) else 0.0)

cdef inline double phase_pols_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((s.v_pols_if) * (bound_input_mort_rate_mth(b, nd, s, t))) if s.v_is_active else 0.0)

cdef inline double conditional_pols_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_pols_death:
        s.v_pols_death = phase_pols_death(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_pols_death = True
    return s.v_pols_death

cdef inline double phase_claims(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.k_sum_assured) * (conditional_pols_death(b, nd, s, t + (0))))

cdef inline double phase_net_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((((((((s.v_premiums) - (s.v_commissions))) - (s.v_premium_taxes))) - (s.v_expenses))) - (s.v_claims))) - (s.v_conv_credits))

cdef inline i64 call_pure_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline bint call_pure_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (call_pure_duration_mth(b, nd, s, t))) and ((call_pure_duration_mth(b, nd, s, t)) < (s.k_expiry_mth)))

cdef inline i64 call_pure_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, call_pure_duration_mth(b, nd, s, t), <i64>12)

cdef inline i64 call_pure_policy_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(call_pure_duration(b, nd, s, t)) + <u64>(<i64>1)))

cdef inline double call_pure_mort_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    l_d = (<i64>(<u64>(call_pure_policy_year(b, nd, s, t)) - <u64>(s.k_policy_term)))
    return min_d(((((cached_mort_rate_base(b, nd, s, t)) * (s.k_class_factor))) * ((call_keyed_plt_mort_factor(b, nd, s, t, l_d) if ((l_d) >= (<i64>1)) else 1.0))), 1.0)

cdef inline double cached_mort_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate != t:
        s.value_mort_rate = call_pure_mort_rate(b, nd, s, t)
        s.time_mort_rate = t
    return s.value_mort_rate

cdef inline double call_pure_lapse_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_n = 0
    l_n = s.k_policy_term
    if ((call_pure_duration(b, nd, s, t)) == ((<i64>(<u64>(l_n) - <u64>(<i64>1))))):
        return (s.k_shock_lapse_rate if ((call_pure_duration_mth(b, nd, s, t)) == ((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>(l_n)))) - <u64>(<i64>1))))) else 0.0)
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (cached_lapse_rate(b, nd, s, t))), 0.08333333333333333)))

cdef inline double cached_lapse_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_lapse_rate_mth != t:
        s.value_lapse_rate_mth = call_pure_lapse_rate_mth(b, nd, s, t)
        s.time_lapse_rate_mth = t
    return s.value_lapse_rate_mth

cdef inline i64 call_pure_age(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_age_at_entry) + <u64>(call_pure_duration(b, nd, s, t))))

cdef inline double call_pure_mort_rate_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_a = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    l_a = call_pure_age(b, nd, s, t)
    if (((l_a) < (b.v_mort_age_first)) or ((l_a) > (b.v_mort_age_last))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 2
        return 0
    return b.v_mort_table_array[1 * ix_(&s.err, l_a, 95)]

cdef inline double cached_mort_rate_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_base != t:
        s.value_mort_rate_base = call_pure_mort_rate_base(b, nd, s, t)
        s.time_mort_rate_base = t
    return s.value_mort_rate_base

cdef inline double call_pure_lapse_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_n = 0
    cdef i64 l_y = 0
    l_n = s.k_policy_term
    l_y = call_pure_duration(b, nd, s, t)
    if ((l_y) < ((<i64>(<u64>(l_n) - <u64>(<i64>1))))):
        if ((l_y) == (<i64>0)):
            return 0.06
        if ((l_y) == (<i64>1)):
            return 0.05
        if ((l_y) == ((<i64>(<u64>(l_n) - <u64>(<i64>2))))):
            return 0.06
        return 0.04
    if ((l_y) == ((<i64>(<u64>(l_n) - <u64>(<i64>1))))):
        return s.k_shock_lapse_rate
    l_d = (<i64>(<u64>(call_pure_policy_year(b, nd, s, t)) - <u64>(l_n)))
    return (0.3 if ((l_d) == (<i64>1)) else (0.15 if ((l_d) == (<i64>2)) else 0.1))

cdef inline double cached_lapse_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_lapse_rate != t:
        s.value_lapse_rate = call_pure_lapse_rate(b, nd, s, t)
        s.time_lapse_rate = t
    return s.value_lapse_rate

cdef inline double call_pure_premium_pp_ann(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (call_keyed_premium_pp_ann_py(b, nd, s, t, call_pure_policy_year(b, nd, s, t)) if call_pure_is_active(b, nd, s, t) else 0.0)

cdef inline double cached_premium_pp_ann(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_premium_pp_ann != t:
        s.value_premium_pp_ann = call_pure_premium_pp_ann(b, nd, s, t)
        s.time_premium_pp_ann = t
    return s.value_premium_pp_ann

cdef inline bint call_pure_prem_due(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (call_pure_is_active(b, nd, s, t) and ((mod_i_(&s.err, call_pure_duration_mth(b, nd, s, t), s.k_prem_cycle)) == (<i64>0)))

cdef inline double call_pure_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((s.k_modal_factor) * (cached_premium_pp_ann(b, nd, s, t))) if call_pure_prem_due(b, nd, s, t) else 0.0)

cdef inline double cached_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_premium_pp != t:
        s.value_premium_pp = call_pure_premium_pp(b, nd, s, t)
        s.time_premium_pp = t
    return s.value_premium_pp

cdef inline double call_pure_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (cached_mort_rate(b, nd, s, t))), 0.08333333333333333)))

cdef inline double cached_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_mth != t:
        s.value_mort_rate_mth = call_pure_mort_rate_mth(b, nd, s, t)
        s.time_mort_rate_mth = t
    return s.value_mort_rate_mth

cdef inline double bound_input_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double value
    if b.assumption_mort_rate_mth != NULL and 0 <= t < 723:
        value = b.assumption_mort_rate_mth[nd * 723 + t]
        if value == value:
            return value
    return call_pure_mort_rate_mth(b, nd, s, t)

cdef inline bint call_keyed_conv_elig_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    return (((p_y) <= (s.k_policy_term)) and (((<i64>(<u64>((<i64>(<u64>(s.k_age_at_entry) + <u64>(p_y)))) - <u64>(<i64>1)))) < (<i64>70)))

cdef inline double call_keyed_plt_mort_factor(Book *b, i64 nd, State *s, i64 t, i64 p_d) noexcept nogil:
    return (max_d(((s.k_plt_mort_factor_init) - (((0.15) * ((<double>((<i64>(<u64>(p_d) - <u64>(<i64>1))))))))), 2.0) if ((p_d) >= (<i64>1)) else 1.0)

cdef inline double call_keyed_premium_pp_ann_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_s = 0
    l_s = s.k_premium_schedule
    if (((p_y) < (b.v_premium_first_year[1 * ix_(&s.err, l_s, 2)])) or ((p_y) > (b.v_premium_last_year[1 * ix_(&s.err, l_s, 2)]))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 3
        return 0
    return b.v_premium_rates_array[1 * ix_(&s.err, l_s, 2) + 1 * 2 * ix_(&s.err, p_y, 61)]

cdef inline void initialize(Book *b, i64 nd, State *s, i64 horizon) noexcept nogil:
    s.err = 0
    s.cell_error = 0
    s.time_mort_rate = -1
    s.time_lapse_rate_mth = -1
    s.time_mort_rate_base = -1
    s.time_lapse_rate = -1
    s.time_premium_pp_ann = -1
    s.time_premium_pp = -1
    s.time_mort_rate_mth = -1
    s.ready_proj_len = False
    s.k_policy_term = constant_policy_term(b, nd, s, 0)
    s.k_premium_schedule = constant_premium_schedule(b, nd, s, 0)
    s.k_jump_ratio = constant_jump_ratio(b, nd, s, 0)
    s.k_shock_lapse_rate = constant_shock_lapse_rate(b, nd, s, 0)
    s.k_age_at_entry = constant_age_at_entry(b, nd, s, 0)
    s.k_expiry_mth = constant_expiry_mth(b, nd, s, 0)
    s.k_duration_mth_init = constant_duration_mth_init(b, nd, s, 0)
    s.k_t_entry = constant_t_entry(b, nd, s, 0)
    s.k_policy_count = constant_policy_count(b, nd, s, 0)
    s.k_pols_if_init = constant_pols_if_init(b, nd, s, 0)
    s.k_plt_mort_factor_init_formula = constant_plt_mort_factor_init_formula(b, nd, s, 0)
    s.k_plt_mort_factor_init = constant_plt_mort_factor_init(b, nd, s, 0)
    s.k_sum_assured = constant_sum_assured(b, nd, s, 0)
    s.k_prem_cycle = constant_prem_cycle(b, nd, s, 0)
    s.k_modal_factor = constant_modal_factor(b, nd, s, 0)
    s.k_class_factor = constant_class_factor(b, nd, s, 0)
    s.length = lazy_constant_proj_len(b, nd, s, 0)
    if not 0 <= s.length <= horizon:
        s.err |= 32

cdef void bind_input_mort_rate_mth(Book *b, i64 row, State *s, double *out) noexcept nogil:
    cdef i64 t, when, written = 0
    cdef double value
    if s.err:
        for t in range(723):
            out[t] = NAN
        return
    for t in range(s.length):
        value = call_pure_mort_rate_mth(b, row, s, t)
        if s.err:
            break
        out[t] = value
        written = t + 1
    for t in range(written, 723):
        out[t] = NAN

cdef void bind_inputs(Book *b) noexcept nogil:
    cdef Book available = b[0]
    cdef State state
    cdef i64 row
    for row in range(b.nrows):
        available.assumption_mort_rate_mth = NULL
        initialize(&available, row, &state, 723)
        bind_input_mort_rate_mth(&available, row, &state, b.assumption_mort_rate_mth + row * 723)
        available.assumption_mort_rate_mth = b.assumption_mort_rate_mth


cdef inline void report_boundary(State *s, i64 tick, i64 horizon, double *out) noexcept nogil:
    if 0 <= tick - 0 < s.length:
        out[0 * horizon + tick - 0] += s.v_pols_if
    if 0 <= tick - 0 < s.length:
        out[1 * horizon + tick - 0] += s.v_premiums
    if 0 <= tick - 0 < s.length:
        out[2 * horizon + tick - 0] += s.v_claims
    if 0 <= tick - 0 < s.length:
        out[3 * horizon + tick - 0] += s.v_commissions
    if 0 <= tick - 0 < s.length:
        out[4 * horizon + tick - 0] += s.v_expenses
    if 0 <= tick - 0 < s.length:
        out[5 * horizon + tick - 0] += s.v_premium_taxes
    if 0 <= tick - 0 < s.length:
        out[6 * horizon + tick - 0] += s.v_conv_credits
    if 0 <= tick - 0 < s.length:
        out[7 * horizon + tick - 0] += s.v_net_cf

cdef inline void decisions_boundary(State *s, i64 tick, i64 horizon, i64 *out) noexcept nogil:
    if 0 <= tick - 0 < s.length:
        out[0 * horizon + tick - 0] = s.v_duration_mth
    if 0 <= tick - 0 < s.length:
        out[1 * horizon + tick - 0] = s.v_is_active
    if 0 <= tick - 0 < s.length:
        out[2 * horizon + tick - 0] = s.v_duration
    if 0 <= tick - 0 < s.length:
        out[3 * horizon + tick - 0] = s.v_policy_year
    if 0 <= tick - 0 < s.length:
        out[4 * horizon + tick - 0] = s.v_conv_elig

cdef void project(Book *b, State *s, i64 nd, i64 horizon, double *out,
                  i64 *decisions) noexcept nogil:
    cdef i64 t, _mx_loop_N, _mx_loop_c0
    initialize(b, nd, s, horizon)
    if s.err:
        return
    _mx_loop_N = s.length
    for _mx_loop_c0 in range(0, _mx_loop_N, 1):
        s.done_pols_death = False
        s.done_pols_surv = False
        t = _mx_loop_c0
        s.v_duration_mth = phase_duration_mth(b, nd, s, t)
        t = _mx_loop_c0
        s.v_is_active = phase_is_active(b, nd, s, t)
        t = _mx_loop_c0
        s.v_duration = phase_duration(b, nd, s, t)
        t = _mx_loop_c0
        s.v_policy_year = phase_policy_year(b, nd, s, t)
        t = _mx_loop_c0
        s.v_conv_elig = phase_conv_elig(b, nd, s, t)
        t = _mx_loop_c0
        s.v_conv_rate = phase_conv_rate(b, nd, s, t)
        t = _mx_loop_c0
        s.v_conv_rate_mth = phase_conv_rate_mth(b, nd, s, t)
        s.r_conv_rate_mth[t & 1] = s.v_conv_rate_mth
        t = _mx_loop_c0
        s.v_pols_if_at_BEF_NB = phase_pols_if_at_BEF_NB(b, nd, s, t)
        s.r_pols_if_at_BEF_NB[t & 1] = s.v_pols_if_at_BEF_NB
        t = _mx_loop_c0
        s.v_pols_new_biz = phase_pols_new_biz(b, nd, s, t)
        s.r_pols_new_biz[t & 1] = s.v_pols_new_biz
        t = _mx_loop_c0
        s.v_pols_if_at_BEF_DECR = phase_pols_if_at_BEF_DECR(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_if = phase_pols_if(b, nd, s, t)
        t = _mx_loop_c0
        s.v_inflation_factor = phase_inflation_factor(b, nd, s, t)
        t = _mx_loop_c0
        s.v_expenses = phase_expenses(b, nd, s, t)
        t = _mx_loop_c0
        s.v_premiums = phase_premiums(b, nd, s, t)
        t = _mx_loop_c0
        s.v_premium_taxes = phase_premium_taxes(b, nd, s, t)
        t = _mx_loop_c0
        s.v_comm_rate = phase_comm_rate(b, nd, s, t)
        t = _mx_loop_c0
        s.v_commissions = phase_commissions(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_conv = phase_pols_conv(b, nd, s, t)
        t = _mx_loop_c0
        s.v_conv_credits = phase_conv_credits(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims = phase_claims(b, nd, s, t)
        t = _mx_loop_c0
        s.v_net_cf = phase_net_cf(b, nd, s, t)
        report_boundary(s, _mx_loop_c0, horizon, out)
        if decisions != NULL:
            decisions_boundary(s, _mx_loop_c0, horizon, decisions)

ctypedef void (*ProjectionFn)(Book *, State *, i64, i64, double *, i64 *) noexcept nogil
cdef volatile ProjectionFn run_projection = project

QUANTITIES = ('pols_if', 'premiums', 'claims', 'commissions', 'expenses', 'premium_taxes', 'conv_credits', 'net_cf')
DECISIONS = ('duration_mth', 'is_active', 'duration', 'policy_year', 'conv_elig')

cdef class PreparedLoop:
    cdef Book book
    cdef list owners
    cdef _c_Projection space
    cdef object data
    cdef bint ready

    cdef void check_binding(self) except *:
        if self.space is None or self.data is not self.space.data:
            raise ValueError("The scheduled input space changed. Bind the report again.")
        if self.space.BEF_NB != 0:
            raise ValueError("Scheduled reference BEF_NB has changed")
        if self.space.BEF_DECR != 1:
            raise ValueError("Scheduled reference BEF_DECR has changed")
        if self.space.PRE_ISSUE != 0:
            raise ValueError("Scheduled reference PRE_ISSUE has changed")
        if self.space.LEVEL != 1:
            raise ValueError("Scheduled reference LEVEL has changed")
        if self.space.PLT != 2:
            raise ValueError("Scheduled reference PLT has changed")
        if self.space.EXPIRED != 3:
            raise ValueError("Scheduled reference EXPIRED has changed")
        if self.space.expiry_age != 95:
            raise ValueError("Scheduled reference expiry_age has changed")
        if self.space.issue_age_min != 18:
            raise ValueError("Scheduled reference issue_age_min has changed")
        if self.space.policy_term_min != 10:
            raise ValueError("Scheduled reference policy_term_min has changed")
        if float(self.space.modal_factor_a).hex() != '0x1.0000000000000p+0':
            raise ValueError("Scheduled reference modal_factor_a has changed")
        if float(self.space.modal_factor_sa).hex() != '0x1.0a3d70a3d70a4p-1':
            raise ValueError("Scheduled reference modal_factor_sa has changed")
        if float(self.space.modal_factor_q).hex() != '0x1.147ae147ae148p-2':
            raise ValueError("Scheduled reference modal_factor_q has changed")
        if float(self.space.modal_factor_m).hex() != '0x1.5551d68c692f7p-4':
            raise ValueError("Scheduled reference modal_factor_m has changed")
        if float(self.space.premium_tax_rate).hex() != '0x1.47ae147ae147bp-6':
            raise ValueError("Scheduled reference premium_tax_rate has changed")
        if float(self.space.expense_acq).hex() != '0x1.2c00000000000p+8':
            raise ValueError("Scheduled reference expense_acq has changed")
        if float(self.space.expense_maint).hex() != '0x1.e000000000000p+4':
            raise ValueError("Scheduled reference expense_maint has changed")
        if float(self.space.inflation_rate).hex() != '0x1.47ae147ae147bp-6':
            raise ValueError("Scheduled reference inflation_rate has changed")
        if float(self.space.conv_rate_base).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference conv_rate_base has changed")
        if float(self.space.conv_rate_final).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference conv_rate_final has changed")

    cdef void check_ready(self) except *:
        if not self.ready:
            raise ValueError("Incomplete report binding")
        self.check_binding()

    def __init__(self, _c_Projection space not None):
        cdef const unsigned char[::1] storage
        cdef double[:, ::1] assumption
        if self.space is not None or type(space) is not _c_Projection:
            raise TypeError("Expected an exact compiled space and a new report binding")
        self.space = space
        self.data = space.data
        self.check_binding()
        self.owners = []
        self.book.nrows = len(self.data.model_point_table())
        if not self.book.nrows:
            raise ValueError("The book is empty")
        array = np.require(self.data.age_at_entry(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for age_at_entry")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_age_at_entry = <const i64 *>&storage[0]
        array = np.require(self.data.class_factor(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for class_factor")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_class_factor = <const double *>&storage[0]
        array = np.require(self.data.duration_mth(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for duration_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_duration_mth = <const i64 *>&storage[0]
        array = np.require(self.data.has_plt_mort_factor_override(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for has_plt_mort_factor_override")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_has_plt_mort_factor_override = <const i64 *>&storage[0]
        self.book.v_mort_age_first = self.data.mort_age_first()
        self.book.v_mort_age_last = self.data.mort_age_last()
        array = np.require(self.data.mort_table_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (95,):
            raise ValueError("Invalid table shape for mort_table_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_table_array = <const double *>&storage[0]
        array = np.require(self.data.plt_mort_factor_override(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for plt_mort_factor_override")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_plt_mort_factor_override = <const double *>&storage[0]
        array = np.require(self.data.point_id(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for point_id")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_point_id = <const i64 *>&storage[0]
        array = np.require(self.data.policy_count(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for policy_count")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_policy_count = <const double *>&storage[0]
        array = np.require(self.data.policy_term(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for policy_term")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_policy_term = <const i64 *>&storage[0]
        array = np.require(self.data.prem_cycle(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for prem_cycle")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_prem_cycle = <const i64 *>&storage[0]
        array = np.require(self.data.premium_first_year(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2,):
            raise ValueError("Invalid table shape for premium_first_year")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium_first_year = <const i64 *>&storage[0]
        array = np.require(self.data.premium_last_year(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2,):
            raise ValueError("Invalid table shape for premium_last_year")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium_last_year = <const i64 *>&storage[0]
        array = np.require(self.data.premium_rates_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2, 61):
            raise ValueError("Invalid table shape for premium_rates_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium_rates_array = <const double *>&storage[0]
        array = np.require(self.data.premium_schedule(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for premium_schedule")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium_schedule = <const i64 *>&storage[0]
        array = np.require(self.data.shock_lapse_bucket_rate(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (5,):
            raise ValueError("Invalid table shape for shock_lapse_bucket_rate")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_shock_lapse_bucket_rate = <const double *>&storage[0]
        self.book.v_shock_lapse_buckets = self.data.shock_lapse_buckets()
        array = np.require(self.data.shock_lapse_jump_hi(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (5,):
            raise ValueError("Invalid table shape for shock_lapse_jump_hi")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_shock_lapse_jump_hi = <const double *>&storage[0]
        array = np.require(self.data.shock_lapse_jump_lo(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (5,):
            raise ValueError("Invalid table shape for shock_lapse_jump_lo")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_shock_lapse_jump_lo = <const double *>&storage[0]
        array = np.require(self.data.sum_assured(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for sum_assured")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_sum_assured = <const double *>&storage[0]
        array = np.empty((self.book.nrows, 723), dtype=np.float64)
        assumption = array
        self.owners.append(array)
        self.book.assumption_mort_rate_mth = &assumption[0, 0]
        bind_inputs(&self.book)
        self.ready = True

    def totals(self, i64 count):
        cdef State state
        cdef i64 item
        self.check_ready()
        if count < 0:
            raise ValueError("Negative policy count")
        out = np.zeros((8, 723), dtype=np.float64)
        cdef double[:, ::1] view = out
        for item in range(count):
            run_projection(&self.book, &state, item % self.book.nrows, 723, &view[0, 0], NULL)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        return out

    def shipped(self, bint include_decisions=False):
        cdef State state
        cdef i64 item
        cdef i64 *trace = NULL
        cdef i64[:, :, ::1] discrete
        self.check_ready()
        out = np.zeros((self.book.nrows, 8, 723), dtype=np.float64)
        cdef double[:, :, ::1] view = out
        if include_decisions:
            decisions = np.zeros((self.book.nrows, 5, 723), dtype=np.int64)
            discrete = decisions
        for item in range(self.book.nrows):
            if include_decisions and 5:
                trace = &discrete[item, 0, 0]
            run_projection(&self.book, &state, item, 723, &view[item, 0, 0], trace)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        if include_decisions:
            return out, decisions
        return out
