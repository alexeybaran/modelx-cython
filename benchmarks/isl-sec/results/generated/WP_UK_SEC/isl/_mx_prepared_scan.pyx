# cython: language_level=3, cdivision=True, boundscheck=False, wraparound=False
# distutils: language = c++
import numpy as np
from WP_UK_SEC_nomx_cy._mx_classes cimport _c_Projection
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
    const i64 * v__mx_bound_fund_exhaust_mth
    const i64 * v_age_at_entry
    const double * v_asset_share_init
    const double * v_attaching_bonus_init
    const double * v_bonus_rate_init
    const i64 * v_chassis_code
    const i64 * v_duration_mth
    const double * v_fund_return
    const double * v_guar_charge_cum_pp_init
    const i64 * v_guarantee_flags
    i64 v_guarantee_year_last
    const i64 * v_lapse_last_year
    const double * v_lapse_table_array
    i64 v_mort_age_first
    i64 v_mort_age_last
    const i64 * v_mort_schedule
    const double * v_mort_table_array
    const i64 * v_point_id
    const double * v_policy_count
    const i64 * v_policy_term
    const double * v_premium_regular
    const double * v_premium_single
    const double * v_smoothed_payout_init
    const double * v_sum_assured
    const double * v_unit_price_init
    const double * v_units_init
    const double * v_wd_rate

from libc.math cimport erf, exp, log, sqrt

cdef struct State:
    i64 length, err, cell_error
    double k_unit_price_init
    i64 k_fund_exhaust_mth
    i64 k_age_at_entry
    i64 k_policy_term
    i64 k_chassis_code
    bint k_is_unitised
    i64 k_cover_end_mth
    double k_amc_rate_mth
    i64 k_duration_mth_init
    i64 k_proj_len
    bint ready_proj_len
    i64 k_t_entry
    double k_premium_regular_pp
    double k_sum_assured
    double k_attaching_bonus_init
    double k_wd_rate
    double k_bonus_rate_init
    double k_units_init
    double k_premium_single_pp
    i64 v_duration_mth
    bint v_is_active
    double v_guar_benefit_open
    bint done_guar_benefit_open
    double v_wd_pp
    i64 v_duration
    i64 v_policy_year
    double v_bonus_rate
    double v_units_refusal
    bint done_units_refusal
    double v_units
    double r_units[16]
    bint v_is_declaration_month
    double v_unit_price_refusal
    bint done_unit_price_refusal
    double v_unit_price
    double r_unit_price[16]
    double v_guar_benefit_refusal
    bint done_guar_benefit_refusal
    double v_guar_benefit_pp
    double r_guar_benefit_pp[16]
    i64 time_premium_pp
    double value_premium_pp

cdef inline double h_units(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_units[month & 15]

cdef inline double h_unit_price(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_unit_price[month & 15]

cdef inline double h_guar_benefit_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_guar_benefit_pp[month & 15]
cdef inline double constant_unit_price_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_unit_price_init[nd]

cdef inline i64 constant_fund_exhaust_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v__mx_bound_fund_exhaust_mth[nd]

cdef inline i64 constant_age_at_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_age_at_entry[nd]

cdef inline i64 constant_policy_term(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_term[nd]

cdef inline i64 constant_chassis_code(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_chassis_code[nd]

cdef inline bint constant_is_unitised(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.k_chassis_code) == (<i64>0))

cdef inline i64 constant_cover_end_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.k_is_unitised)):
        return (<i64>(<u64>(<i64>12) * <u64>(s.k_policy_term)))
    return (<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(<i64>120) - <u64>(s.k_age_at_entry))))))

cdef inline double constant_amc_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, 0.99, 0.08333333333333333)))

cdef inline i64 constant_duration_mth_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_duration_mth[nd]

cdef inline i64 constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_charged = 0
    cdef i64 l_d = 0
    cdef i64 l_exhaust = 0
    cdef i64 l_n = 0
    cdef i64 l_x = 0
    if (not (((<i64>18) == (floordiv_i_(&s.err, <i64>18, <i64>1))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    l_x = s.k_age_at_entry
    if ((l_x) < (<i64>18)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if (not (((<i64>120) == (floordiv_i_(&s.err, <i64>120, <i64>1))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if (not (((<i64>120) <= ((<i64>(<u64>(b.v_mort_age_last) + <u64>(<i64>1))))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if s.k_is_unitised:
        if ((s.k_cover_end_mth) <= (<i64>0)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 1
            return 0
    else:
        if (((<i64>(<u64>(l_x) + <u64>(s.k_policy_term)))) > (<i64>120)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 1
            return 0
    if ((s.k_cover_end_mth) > (<i64>1236)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    l_d = s.k_duration_mth_init
    if ((l_d) >= (s.k_cover_end_mth)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    l_charged = ((s.k_amc_rate_mth) + (((1.0) - (pow_d_(&s.err, 0.999, 0.08333333333333333)))))
    if (not (((l_charged) <= (1.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if (not (((<i64>10) == (floordiv_i_(&s.err, <i64>10, <i64>1))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    l_exhaust = s.k_fund_exhaust_mth
    if ((l_exhaust) <= (max_i(l_d, <i64>0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    l_n = (<i64>(<u64>(min_i(s.k_cover_end_mth, l_exhaust)) - <u64>(l_d)))
    if ((l_n) > (<i64>1356)):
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

cdef inline double constant_premium_regular_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_premium_regular[nd]

cdef inline double constant_sum_assured(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_sum_assured[nd]

cdef inline double constant_attaching_bonus_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_attaching_bonus_init[nd]

cdef inline double constant_wd_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_wd_rate[nd]

cdef inline double constant_bonus_rate_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_bonus_rate_init[nd]

cdef inline double constant_units_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_units_init[nd]

cdef inline double constant_premium_single_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_premium_single[nd]

cdef inline i64 phase_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline bint phase_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (s.v_duration_mth)) and ((s.v_duration_mth) < (s.k_cover_end_mth)))

cdef inline double phase_guar_benefit_open(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((t) > (s.k_t_entry)):
        return h_guar_benefit_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    if s.k_is_unitised:
        l_v = ((s.k_units_init) * (s.k_unit_price_init))
        if (not (((((l_v) - (l_v))) == (0.0)))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 2
            return 0
        return l_v
    l_v = ((s.k_sum_assured) + (s.k_attaching_bonus_init))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 2
        return 0
    return l_v

cdef inline double conditional_guar_benefit_open(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_guar_benefit_open:
        s.v_guar_benefit_open = phase_guar_benefit_open(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_guar_benefit_open = True
    return s.v_guar_benefit_open

cdef inline double phase_wd_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_w = 0
    if (not (s.v_is_active)):
        return 0.0
    l_w = ((((s.k_wd_rate) * (s.k_premium_single_pp))) / (12.0))
    if ((l_w) <= (0.0)):
        return 0.0
    return min_d(l_w, max_d(0.0, conditional_guar_benefit_open(b, nd, s, t + (0))))

cdef inline i64 phase_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, s.v_duration_mth, <i64>12)

cdef inline i64 phase_policy_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.v_duration) + <u64>(<i64>1)))

cdef inline double phase_bonus_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return s.k_bonus_rate_init

cdef inline double phase_units_refusal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_q = 0
    cdef double l_u = 0
    cdef double l_v = 0
    if ((not (s.k_is_unitised)) or (not (s.v_is_active))):
        return 0.0
    if ((t) == (s.k_t_entry)):
        l_u = s.k_units_init
    else:
        if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
            l_u = call_keyed_units_py(b, nd, s, t, s.v_policy_year)
        else:
            l_u = h_units(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    l_q = (s.k_unit_price_init if ((t) == (s.k_t_entry)) else h_unit_price(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)))
    if ((l_q) <= (0.0)):
        return l_u
    l_v = ((((l_u) + (divc_d_(&s.err, ((1.0) * (cached_premium_pp(b, nd, s, t))), l_q)))) - (divc_d_(&s.err, s.v_wd_pp, l_q)))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 4
        return 0
    return l_v

cdef inline double conditional_units_refusal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_units_refusal:
        s.v_units_refusal = phase_units_refusal(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_units_refusal = True
    return s.v_units_refusal

cdef inline double phase_units(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_q = 0
    cdef double l_u = 0
    cdef double l_v = 0
    if ((not (s.k_is_unitised)) or (not (s.v_is_active))):
        return 0.0
    if ((t) == (s.k_t_entry)):
        l_u = s.k_units_init
    else:
        if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
            l_u = call_keyed_units_py(b, nd, s, t, s.v_policy_year)
        else:
            l_u = h_units(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    l_q = (s.k_unit_price_init if ((t) == (s.k_t_entry)) else h_unit_price(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)))
    if ((l_q) <= (0.0)):
        return l_u
    l_v = ((((l_u) + (divc_d_(&s.err, ((1.0) * (cached_premium_pp(b, nd, s, t))), l_q)))) - (divc_d_(&s.err, s.v_wd_pp, l_q)))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        return conditional_units_refusal(b, nd, s, t + (0))
    return l_v

cdef inline bint phase_is_declaration_month(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.v_is_active and ((mod_i_(&s.err, (<i64>(<u64>(s.v_duration_mth) + <u64>(<i64>1))), <i64>12)) == (<i64>0)))

cdef inline double phase_unit_price_refusal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_q = 0
    cdef double l_v = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        l_q = s.k_unit_price_init
    else:
        if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
            l_q = call_keyed_unit_price_py(b, nd, s, t, s.v_policy_year)
        else:
            l_q = h_unit_price(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    l_v = (((l_q) * (((1.0) + (s.v_bonus_rate)))) if s.v_is_declaration_month else l_q)
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 5
        return 0
    return l_v

cdef inline double conditional_unit_price_refusal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_unit_price_refusal:
        s.v_unit_price_refusal = phase_unit_price_refusal(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_unit_price_refusal = True
    return s.v_unit_price_refusal

cdef inline double phase_unit_price(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_q = 0
    cdef double l_v = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        l_q = s.k_unit_price_init
    else:
        if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
            l_q = call_keyed_unit_price_py(b, nd, s, t, s.v_policy_year)
        else:
            l_q = h_unit_price(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    l_v = (((l_q) * (((1.0) + (s.v_bonus_rate)))) if s.v_is_declaration_month else l_q)
    if (not (((((l_v) - (l_v))) == (0.0)))):
        return conditional_unit_price_refusal(b, nd, s, t + (0))
    return l_v

cdef inline double phase_guar_benefit_refusal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_g = 0
    cdef double l_v = 0
    if (not (s.v_is_active)):
        return 0.0
    if s.k_is_unitised:
        l_v = ((s.v_units) * (s.v_unit_price))
        if (not (((((l_v) - (l_v))) == (0.0)))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 6
            return 0
        return l_v
    if ((t) == (s.k_t_entry)):
        l_g = ((s.k_sum_assured) + (s.k_attaching_bonus_init))
    else:
        if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
            l_g = call_keyed_guar_benefit_pp_py(b, nd, s, t, s.v_policy_year)
        else:
            l_g = h_guar_benefit_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    l_v = (((l_g) * (((1.0) + (s.v_bonus_rate)))) if s.v_is_declaration_month else l_g)
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 6
        return 0
    return l_v

cdef inline double conditional_guar_benefit_refusal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_guar_benefit_refusal:
        s.v_guar_benefit_refusal = phase_guar_benefit_refusal(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_guar_benefit_refusal = True
    return s.v_guar_benefit_refusal

cdef inline double phase_guar_benefit_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_g = 0
    cdef double l_v = 0
    if (not (s.v_is_active)):
        return 0.0
    if s.k_is_unitised:
        l_v = ((s.v_units) * (s.v_unit_price))
    else:
        if ((t) == (s.k_t_entry)):
            l_g = ((s.k_sum_assured) + (s.k_attaching_bonus_init))
        else:
            if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
                l_g = call_keyed_guar_benefit_pp_py(b, nd, s, t, s.v_policy_year)
            else:
                l_g = h_guar_benefit_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
        l_v = (((l_g) * (((1.0) + (s.v_bonus_rate)))) if s.v_is_declaration_month else l_g)
    if (not (((((l_v) - (l_v))) == (0.0)))):
        return conditional_guar_benefit_refusal(b, nd, s, t + (0))
    return l_v

cdef inline i64 call_pure_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline bint call_pure_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (call_pure_duration_mth(b, nd, s, t))) and ((call_pure_duration_mth(b, nd, s, t)) < (s.k_cover_end_mth)))

cdef inline double call_pure_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_p = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    l_p = ((s.k_premium_regular_pp) / (12.0))
    if ((call_pure_duration_mth(b, nd, s, t)) == (<i64>0)):
        l_p = ((l_p) + (s.k_premium_single_pp))
        if (not (((((l_p) - (l_p))) == (0.0)))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 25
            return 0
    return l_p

cdef inline double cached_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_premium_pp != t:
        s.value_premium_pp = call_pure_premium_pp(b, nd, s, t)
        s.time_premium_pp = t
    return s.value_premium_pp

cdef inline double call_keyed_guar_benefit_pp_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_first = 0
    cdef i64 l_last = 0
    cdef i64 l_s = 0
    l_d = s.k_duration_mth_init
    l_first = max_i(s.k_t_entry, (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>2))))))) - <u64>(l_d))))
    l_last = (<i64>(<u64>((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>1))))))) - <u64>(<i64>1)))) - <u64>(l_d)))
    for l_s in range(l_first, l_last, 1):
        h_guar_benefit_pp(s, l_s, t + (0))
    return h_guar_benefit_pp(s, l_last, t + (0))

cdef inline double call_keyed_unit_price_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_first = 0
    cdef i64 l_last = 0
    cdef i64 l_s = 0
    l_d = s.k_duration_mth_init
    l_first = max_i(s.k_t_entry, (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>2))))))) - <u64>(l_d))))
    l_last = (<i64>(<u64>((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>1))))))) - <u64>(<i64>1)))) - <u64>(l_d)))
    for l_s in range(l_first, l_last, 1):
        h_unit_price(s, l_s, t + (0))
    return h_unit_price(s, l_last, t + (0))

cdef inline double call_keyed_units_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_first = 0
    cdef i64 l_last = 0
    cdef i64 l_s = 0
    l_d = s.k_duration_mth_init
    l_first = max_i(s.k_t_entry, (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>2))))))) - <u64>(l_d))))
    l_last = (<i64>(<u64>((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>1))))))) - <u64>(<i64>1)))) - <u64>(l_d)))
    for l_s in range(l_first, l_last, 1):
        h_units(s, l_s, t + (0))
    return h_units(s, l_last, t + (0))

cdef inline void initialize(Book *b, i64 nd, State *s, i64 horizon) noexcept nogil:
    s.err = 0
    s.cell_error = 0
    s.time_premium_pp = -1
    s.ready_proj_len = False
    s.k_unit_price_init = constant_unit_price_init(b, nd, s, 0)
    s.k_fund_exhaust_mth = constant_fund_exhaust_mth(b, nd, s, 0)
    s.k_age_at_entry = constant_age_at_entry(b, nd, s, 0)
    s.k_policy_term = constant_policy_term(b, nd, s, 0)
    s.k_chassis_code = constant_chassis_code(b, nd, s, 0)
    s.k_is_unitised = constant_is_unitised(b, nd, s, 0)
    s.k_cover_end_mth = constant_cover_end_mth(b, nd, s, 0)
    s.k_amc_rate_mth = constant_amc_rate_mth(b, nd, s, 0)
    s.k_duration_mth_init = constant_duration_mth_init(b, nd, s, 0)
    s.k_t_entry = constant_t_entry(b, nd, s, 0)
    s.k_premium_regular_pp = constant_premium_regular_pp(b, nd, s, 0)
    s.k_sum_assured = constant_sum_assured(b, nd, s, 0)
    s.k_attaching_bonus_init = constant_attaching_bonus_init(b, nd, s, 0)
    s.k_wd_rate = constant_wd_rate(b, nd, s, 0)
    s.k_bonus_rate_init = constant_bonus_rate_init(b, nd, s, 0)
    s.k_units_init = constant_units_init(b, nd, s, 0)
    s.k_premium_single_pp = constant_premium_single_pp(b, nd, s, 0)
    s.length = lazy_constant_proj_len(b, nd, s, 0)
    if not 0 <= s.length <= horizon:
        s.err |= 32


cdef inline void report_boundary(State *s, i64 tick, i64 horizon, double *out) noexcept nogil:
    if 0 <= tick - 0 < s.length:
        out[0 * horizon + tick - 0] += s.v_units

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
        out[4 * horizon + tick - 0] = s.v_is_declaration_month

cdef inline void interior(Book *b, i64 nd, State *s, i64 _mx_loop_c0) noexcept nogil:
    cdef i64 t
    s.done_guar_benefit_open = False
    s.done_guar_benefit_refusal = False
    s.done_unit_price_refusal = False
    s.done_units_refusal = False
    t = _mx_loop_c0
    s.v_duration_mth = phase_duration_mth(b, nd, s, t)
    t = _mx_loop_c0
    s.v_is_active = phase_is_active(b, nd, s, t)
    t = _mx_loop_c0
    s.v_wd_pp = phase_wd_pp(b, nd, s, t)
    t = _mx_loop_c0
    s.v_duration = phase_duration(b, nd, s, t)
    t = _mx_loop_c0
    s.v_policy_year = phase_policy_year(b, nd, s, t)
    t = _mx_loop_c0
    s.v_bonus_rate = phase_bonus_rate(b, nd, s, t)
    t = _mx_loop_c0
    s.v_units = phase_units(b, nd, s, t)
    s.r_units[t & 15] = s.v_units
    t = _mx_loop_c0
    s.v_is_declaration_month = phase_is_declaration_month(b, nd, s, t)
    t = _mx_loop_c0
    s.v_unit_price = phase_unit_price(b, nd, s, t)
    s.r_unit_price[t & 15] = s.v_unit_price
    t = _mx_loop_c0
    s.v_guar_benefit_pp = phase_guar_benefit_pp(b, nd, s, t)
    s.r_guar_benefit_pp[t & 15] = s.v_guar_benefit_pp

cdef void project(Book *b, State *s, i64 nd, i64 horizon, double *out,
                  i64 *decisions) noexcept nogil:
    cdef i64 t, _mx_loop_N, _mx_loop_c0
    initialize(b, nd, s, horizon)
    if s.err:
        return
    _mx_loop_N = s.length
    for _mx_loop_c0 in range(0, _mx_loop_N, 1):
        interior(b, nd, s, _mx_loop_c0)
        report_boundary(s, _mx_loop_c0, horizon, out)
        if decisions != NULL:
            decisions_boundary(s, _mx_loop_c0, horizon, decisions)

ctypedef void (*ProjectionFn)(Book *, State *, i64, i64, double *, i64 *) noexcept nogil
cdef volatile ProjectionFn run_projection = project

QUANTITIES = ('units',)
DECISIONS = ('duration_mth', 'is_active', 'duration', 'policy_year', 'is_declaration_month')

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
        if self.space.BEF_SURR != 2:
            raise ValueError("Scheduled reference BEF_SURR has changed")
        if self.space.AFT_DECR != 3:
            raise ValueError("Scheduled reference AFT_DECR has changed")
        if self.space.BEF_PREM != 4:
            raise ValueError("Scheduled reference BEF_PREM has changed")
        if self.space.BEF_RETURN != 5:
            raise ValueError("Scheduled reference BEF_RETURN has changed")
        if self.space.AFT_RETURN != 6:
            raise ValueError("Scheduled reference AFT_RETURN has changed")
        if self.space.AFT_CHARGE != 7:
            raise ValueError("Scheduled reference AFT_CHARGE has changed")
        if self.space.AFT_ST != 8:
            raise ValueError("Scheduled reference AFT_ST has changed")
        if self.space.AFT_MC != 9:
            raise ValueError("Scheduled reference AFT_MC has changed")
        if self.space.DEATH != 0:
            raise ValueError("Scheduled reference DEATH has changed")
        if self.space.SURRENDER != 1:
            raise ValueError("Scheduled reference SURRENDER has changed")
        if self.space.GUARANTEE != 2:
            raise ValueError("Scheduled reference GUARANTEE has changed")
        if self.space.MATURITY != 3:
            raise ValueError("Scheduled reference MATURITY has changed")
        if self.space.ALL != 4:
            raise ValueError("Scheduled reference ALL has changed")
        if self.space.UWP_BOND != 0:
            raise ValueError("Scheduled reference UWP_BOND has changed")
        if self.space.CWP_ENDOWMENT != 1:
            raise ValueError("Scheduled reference CWP_ENDOWMENT has changed")
        if self.space.issue_age_min != 18:
            raise ValueError("Scheduled reference issue_age_min has changed")
        if self.space.omega_age != 120:
            raise ValueError("Scheduled reference omega_age has changed")
        if float(self.space.mort_be_factor).hex() != '0x1.3333333333333p-1':
            raise ValueError("Scheduled reference mort_be_factor has changed")
        if float(self.space.amc_rate).hex() != '0x1.47ae147ae147bp-7':
            raise ValueError("Scheduled reference amc_rate has changed")
        if float(self.space.guar_charge_rate_base).hex() != '0x1.0624dd2f1a9fcp-10':
            raise ValueError("Scheduled reference guar_charge_rate_base has changed")
        if float(self.space.guar_charge_cap).hex() != '0x1.47ae147ae147bp-6':
            raise ValueError("Scheduled reference guar_charge_cap has changed")
        if float(self.space.misc_surplus_rate).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference misc_surplus_rate has changed")
        if float(self.space.prem_alloc_rate).hex() != '0x1.0000000000000p+0':
            raise ValueError("Scheduled reference prem_alloc_rate has changed")
        if float(self.space.death_benefit_factor).hex() != '0x1.028f5c28f5c29p+0':
            raise ValueError("Scheduled reference death_benefit_factor has changed")
        if float(self.space.shareholder_transfer_divisor).hex() != '0x1.2000000000000p+3':
            raise ValueError("Scheduled reference shareholder_transfer_divisor has changed")
        if float(self.space.surr_disc_rate).hex() != '0x1.47ae147ae147bp-5':
            raise ValueError("Scheduled reference surr_disc_rate has changed")
        if float(self.space.smooth_cap).hex() != '0x1.999999999999ap-4':
            raise ValueError("Scheduled reference smooth_cap has changed")
        if float(self.space.corridor_lo).hex() != '0x1.999999999999ap-1':
            raise ValueError("Scheduled reference corridor_lo has changed")
        if float(self.space.corridor_hi).hex() != '0x1.3333333333333p+0':
            raise ValueError("Scheduled reference corridor_hi has changed")
        if self.space.bonus_rule_on != False:
            raise ValueError("Scheduled reference bonus_rule_on has changed")
        if float(self.space.guar_fill_target).hex() != '0x1.999999999999ap-1':
            raise ValueError("Scheduled reference guar_fill_target has changed")
        if float(self.space.bonus_speed).hex() != '0x1.0000000000000p-1':
            raise ValueError("Scheduled reference bonus_speed has changed")
        if float(self.space.bonus_change_cap).hex() != '0x1.47ae147ae147bp-7':
            raise ValueError("Scheduled reference bonus_change_cap has changed")
        if self.space.bonus_horizon != 10:
            raise ValueError("Scheduled reference bonus_horizon has changed")
        if float(self.space.mvr_deterrent_factor).hex() != '0x1.3333333333333p-1':
            raise ValueError("Scheduled reference mvr_deterrent_factor has changed")
        if float(self.space.guarantee_exercise_rate).hex() != '0x1.3333333333333p-4':
            raise ValueError("Scheduled reference guarantee_exercise_rate has changed")
        if float(self.space.guarantee_imminent_factor).hex() != '0x1.999999999999ap-1':
            raise ValueError("Scheduled reference guarantee_imminent_factor has changed")
        if float(self.space.expense_maint).hex() != '0x1.e000000000000p+4':
            raise ValueError("Scheduled reference expense_maint has changed")
        if float(self.space.inflation_rate).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference inflation_rate has changed")

    cdef void check_ready(self) except *:
        if not self.ready:
            raise ValueError("Incomplete report binding")
        self.check_binding()

    def __init__(self, _c_Projection space not None, bound_values_override=None):
        cdef const unsigned char[::1] storage
        if self.space is not None or type(space) is not _c_Projection:
            raise TypeError("Expected an exact compiled space and a new report binding")
        self.space = space
        self.data = space.data
        self.check_binding()
        self.owners = []
        self.book.nrows = len(self.data.model_point_table())
        if not self.book.nrows:
            raise ValueError("The book is empty")
        if bound_values_override is None:
            bound_values = np.empty(self.book.nrows, dtype=np.int64)
            for row in range(self.book.nrows):
                count = self.space[row].fund_exhaust_mth()
                if not isinstance(count, (int, np.integer)):
                    raise TypeError("Bound policy Cell fund_exhaust_mth must return an integer")
                bound_values[row] = count
        else:
            bound_values = bound_values_override
        array = np.require(bound_values, dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for _mx_bound_fund_exhaust_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v__mx_bound_fund_exhaust_mth = <const i64 *>&storage[0]
        array = np.require(self.data.age_at_entry(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for age_at_entry")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_age_at_entry = <const i64 *>&storage[0]
        array = np.require(self.data.asset_share_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for asset_share_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_asset_share_init = <const double *>&storage[0]
        array = np.require(self.data.attaching_bonus_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for attaching_bonus_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_attaching_bonus_init = <const double *>&storage[0]
        array = np.require(self.data.bonus_rate_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for bonus_rate_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_bonus_rate_init = <const double *>&storage[0]
        array = np.require(self.data.chassis_code(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for chassis_code")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_chassis_code = <const i64 *>&storage[0]
        array = np.require(self.data.duration_mth(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for duration_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_duration_mth = <const i64 *>&storage[0]
        array = np.require(self.data.fund_return(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for fund_return")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_fund_return = <const double *>&storage[0]
        array = np.require(self.data.guar_charge_cum_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for guar_charge_cum_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_guar_charge_cum_pp_init = <const double *>&storage[0]
        array = np.require(self.data.guarantee_flags(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, 123, ):
            raise ValueError("Invalid table shape for guarantee_flags")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_guarantee_flags = <const i64 *>&storage[0]
        self.book.v_guarantee_year_last = self.data.guarantee_year_last()
        array = np.require(self.data.lapse_last_year(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2,):
            raise ValueError("Invalid table shape for lapse_last_year")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_lapse_last_year = <const i64 *>&storage[0]
        array = np.require(self.data.lapse_table_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2, 5):
            raise ValueError("Invalid table shape for lapse_table_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_lapse_table_array = <const double *>&storage[0]
        self.book.v_mort_age_first = self.data.mort_age_first()
        self.book.v_mort_age_last = self.data.mort_age_last()
        array = np.require(self.data.mort_schedule(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for mort_schedule")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_schedule = <const i64 *>&storage[0]
        array = np.require(self.data.mort_table_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2, 121):
            raise ValueError("Invalid table shape for mort_table_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_table_array = <const double *>&storage[0]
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
        array = np.require(self.data.premium_regular(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for premium_regular")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium_regular = <const double *>&storage[0]
        array = np.require(self.data.premium_single(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for premium_single")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium_single = <const double *>&storage[0]
        array = np.require(self.data.smoothed_payout_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for smoothed_payout_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_smoothed_payout_init = <const double *>&storage[0]
        array = np.require(self.data.sum_assured(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for sum_assured")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_sum_assured = <const double *>&storage[0]
        array = np.require(self.data.unit_price_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for unit_price_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_unit_price_init = <const double *>&storage[0]
        array = np.require(self.data.units_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for units_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_units_init = <const double *>&storage[0]
        array = np.require(self.data.wd_rate(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for wd_rate")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wd_rate = <const double *>&storage[0]
        self.ready = True

    def totals(self, i64 count):
        cdef State state
        cdef i64 item
        self.check_ready()
        if count < 0:
            raise ValueError("Negative policy count")
        out = np.zeros((1, 1358), dtype=np.float64)
        cdef double[:, ::1] view = out
        for item in range(count):
            run_projection(&self.book, &state, item % self.book.nrows, 1358, &view[0, 0], NULL)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        return out

    def shipped(self, bint include_decisions=False):
        cdef State state
        cdef i64 item
        cdef i64 *trace = NULL
        cdef i64[:, :, ::1] discrete
        self.check_ready()
        out = np.zeros((self.book.nrows, 1, 1358), dtype=np.float64)
        cdef double[:, :, ::1] view = out
        if include_decisions:
            decisions = np.zeros((self.book.nrows, 5, 1358), dtype=np.int64)
            discrete = decisions
        for item in range(self.book.nrows):
            if include_decisions and 5:
                trace = &discrete[item, 0, 0]
            run_projection(&self.book, &state, item, 1358, &view[item, 0, 0], trace)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        if include_decisions:
            return out, decisions
        return out

    def first_at_or_below(self, const i64[::1] starts, double threshold):
        cdef State state
        cdef i64 nd, tick, start
        self.check_ready()
        if starts.shape[0] != self.book.nrows:
            raise ValueError("Invalid search start array")
        out = np.full(self.book.nrows, -1, dtype=np.int64)
        cdef i64[::1] view = out
        for nd in range(self.book.nrows):
            initialize(&self.book, nd, &state, 1358)
            start = starts[nd]
            for tick in range(state.length):
                if state.err or start >= state.length:
                    break
                interior(&self.book, nd, &state, tick)
                if tick >= start and state.v_units <= threshold:
                    view[nd] = tick
                    break
            if state.err:
                raise ValueError((nd, state.err, state.cell_error))
        return out
