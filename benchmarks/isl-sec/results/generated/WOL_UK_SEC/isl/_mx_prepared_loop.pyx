# cython: language_level=3, cdivision=True, boundscheck=False, wraparound=False
# distutils: language = c++
import numpy as np
from WOL_UK_SEC_nomx_cy._mx_classes cimport _c_Projection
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
    const i64 * v_cell_code
    const i64 * v_cessation_months
    const double * v_cover_pp_init
    const i64 * v_duration_mth
    const i64 * v_entry_age
    const i64 * v_escalation_code
    const i64 * v_lapse_last_year
    const double * v_lapse_table_array
    const i64 * v_moratorium_months
    i64 v_mort_age_first
    i64 v_mort_age_last
    const i64 * v_mort_schedule
    const double * v_mort_table_array
    const i64 * v_point_id
    const double * v_policy_count
    const double * v_pols_pu_init
    const double * v_prem_cum_pp_init
    const double * v_premium_pp_init
    const double * v_pu_benefit_pp_init
    const i64 * v_variant_adb_2x
    const i64 * v_variant_paid_up

from libc.math cimport erf, exp, log, sqrt

cdef struct State:
    i64 length, err, cell_error
    double k_pols_pu_init
    i64 k_cessation_mths
    i64 k_payments_expected
    i64 k_age_at_entry
    double k_policy_count
    i64 k_duration_mth_init
    double k_pols_if_init
    i64 k_limit_mth
    i64 k_proj_len
    bint ready_proj_len
    i64 k_t_entry
    i64 k_duration_init
    bint k_pu_variant
    bint ready_pu_variant
    double k_cover_pp_init
    i64 k_cell_code
    double k_expense_acq_pp
    double k_expense_maint_pp
    double k_mort_loading
    i64 k_lapse_last_year
    double k_adb_multiplier
    double k_prem_cum_pp_init
    double k_premium_pp_init
    i64 k_escalation_code
    double k_esc_prem_step
    double k_esc_cover_step
    double k_pu_benefit_pp_init
    i64 k_mort_schedule
    i64 k_moratorium_mths
    i64 v_duration_mth
    bint v_is_active
    i64 v_duration
    i64 v_policy_year
    double v_pu_benefit_refusal
    bint done_pu_benefit_refusal
    double v_pu_benefit
    double r_pu_benefit[16]
    double v_claims_DEATH_PU
    double v_pols_if_at_BEF_NB
    double r_pols_if_at_BEF_NB[16]
    double v_pols_new_biz
    double r_pols_new_biz[2]
    double v_pols_if_at_BEF_DECR
    bint v_in_moratorium
    double v_pols_if
    double v_pols_death
    bint done_pols_death
    double v_prem_cum_pp_refusal
    bint done_prem_cum_pp_refusal
    double v_prem_cum_pp
    double r_prem_cum_pp[16]
    double v_benefit_pp_NON_ACC
    bint done_benefit_pp_NON_ACC
    double v_benefit_pp_DEATH
    bint done_benefit_pp_DEATH
    double v_pols_pu
    double r_pols_pu[16]
    double v_pols_all
    double v_expenses
    double v_claims_LAPSE
    double v_premiums
    double v_commissions
    double v_claims_DEATH
    double v_claims_ALL
    bint done_claims_ALL
    double v_net_cf
    double v_lapse_rate_base
    double v_lapse_rate
    double v_lapse_rate_mth
    double r_lapse_rate_mth[2]
    double v_pols_if_at_BEF_LAPSE
    bint done_pols_if_at_BEF_LAPSE
    double v_pols_exit
    double v_pols_convert
    double r_pols_convert[2]
    i64 time_benefit_pp_ACC
    double value_benefit_pp_ACC
    i64 time_premium_pp
    double value_premium_pp
    i64 time_mort_rate
    double value_mort_rate
    i64 time_cover_pp
    double value_cover_pp
    i64 time_benefit_pp_PAID_UP
    double value_benefit_pp_PAID_UP
    i64 time_pu_eligible
    bint value_pu_eligible
    i64 time_mort_rate_mth
    double value_mort_rate_mth
    i64 time_mort_improve_factor
    double value_mort_improve_factor
    i64 time_inflation_factor
    double value_inflation_factor

cdef inline double h_pu_benefit(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_pu_benefit[month & 15]

cdef inline double h_pols_if_at_BEF_NB(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_pols_if_at_BEF_NB[month & 15]

cdef inline double h_pols_new_biz(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_pols_new_biz[month & 1]

cdef inline double h_prem_cum_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_prem_cum_pp[month & 15]

cdef inline double h_pols_pu(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_pols_pu[month & 15]

cdef inline double h_lapse_rate_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_lapse_rate_mth[month & 1]

cdef inline double h_pols_convert(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_pols_convert[month & 1]
cdef inline double constant_pols_pu_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_pols_pu_init[nd]

cdef inline i64 constant_cessation_mths(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_cessation_months[nd]

cdef inline i64 constant_payments_expected(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.k_cessation_mths

cdef inline i64 constant_age_at_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_entry_age[nd]

cdef inline double constant_policy_count(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_count[nd]

cdef inline i64 constant_duration_mth_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_duration_mth[nd]

cdef inline double constant_pols_if_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.k_duration_mth_init) > (<i64>0)) else 0.0)

cdef inline i64 constant_limit_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(<i64>120) - <u64>(s.k_age_at_entry))))))

cdef inline i64 constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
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
    if (not (((<i64>121) == (floordiv_i_(&s.err, <i64>121, <i64>1))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if ((s.k_limit_mth) <= (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    l_d = s.k_duration_mth_init
    if ((l_d) >= (s.k_limit_mth)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if ((s.k_cessation_mths) > (s.k_limit_mth)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if (not (((<i64>12) == (floordiv_i_(&s.err, <i64>12, <i64>1))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    return (<i64>(<u64>(s.k_limit_mth) - <u64>(l_d)))

cdef inline i64 lazy_constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_proj_len:
        s.k_proj_len = constant_proj_len(b, nd, s, 0)
        s.ready_proj_len = True
    return s.k_proj_len

cdef inline i64 constant_t_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_i(<i64>0, (<i64>(0 - <u64>(s.k_duration_mth_init))))

cdef inline i64 constant_duration_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, (<i64>(<u64>(max_i(s.k_duration_mth_init, <i64>1)) - <u64>(<i64>1))), <i64>12)

cdef inline bint constant_pu_variant(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef bint l_v = 0
    l_v = ((b.v_variant_paid_up[nd]) != (<i64>0))
    if (l_v and ((s.k_cessation_mths) <= (<i64>0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 2
        return 0
    return l_v

cdef inline bint lazy_constant_pu_variant(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_pu_variant:
        s.k_pu_variant = constant_pu_variant(b, nd, s, 0)
        s.ready_pu_variant = True
    return s.k_pu_variant

cdef inline double constant_cover_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_cover_pp_init[nd]

cdef inline i64 constant_cell_code(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_cell_code[nd]

cdef inline double constant_expense_acq_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (150.0 if ((s.k_cell_code) == (<i64>0)) else 300.0)

cdef inline double constant_expense_maint_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (30.0 if ((s.k_cell_code) == (<i64>0)) else 50.0)

cdef inline double constant_mort_loading(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (1.2 if ((s.k_cell_code) == (<i64>0)) else 1.0)

cdef inline i64 constant_lapse_last_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_lapse_last_year[1 * ix_(&s.err, s.k_cell_code, 2)]

cdef inline double constant_adb_multiplier(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (2.0 if ((b.v_variant_adb_2x[nd]) != (<i64>0)) else 1.0)

cdef inline double constant_prem_cum_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_prem_cum_pp_init[nd]

cdef inline double constant_premium_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_premium_pp_init[nd]

cdef inline i64 constant_escalation_code(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_escalation_code[nd]

cdef inline double constant_esc_prem_step(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_e = 0
    l_e = s.k_escalation_code
    if ((l_e) == (<i64>0)):
        return 0.0
    if ((l_e) == (<i64>1)):
        return 0.1
    return ((min_d(max_d(0.045, 0.0), 0.15)) * (1.0))

cdef inline double constant_esc_cover_step(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_e = 0
    l_e = s.k_escalation_code
    if ((l_e) == (<i64>0)):
        return 0.0
    if ((l_e) == (<i64>1)):
        return 0.05
    return ((min_d(max_d(0.03, 0.0), 0.1)) * (1.0))

cdef inline double constant_pu_benefit_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_pu_benefit_pp_init[nd]

cdef inline i64 constant_mort_schedule(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_mort_schedule[nd]

cdef inline i64 constant_moratorium_mths(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_moratorium_months[nd]

cdef inline i64 phase_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline bint phase_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (s.v_duration_mth)) and ((s.v_duration_mth) < (s.k_limit_mth)))

cdef inline i64 phase_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, s.v_duration_mth, <i64>12)

cdef inline i64 phase_policy_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.v_duration) + <u64>(<i64>1)))

cdef inline double phase_pu_benefit_refusal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    if ((not (s.v_is_active)) or (not (lazy_constant_pu_variant(b, nd, s, 0)))):
        return 0.0
    if ((t) == (s.k_t_entry)):
        l_v = ((s.k_pols_pu_init) * (s.k_pu_benefit_pp_init))
    else:
        if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
            l_v = call_keyed_pu_benefit_py(b, nd, s, t, s.v_policy_year)
        else:
            l_v = ((((h_pu_benefit(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) * (((1.0) - (call_pure_mort_rate_mth(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))) + (((h_pols_convert(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) * (call_pure_benefit_pp_PAID_UP(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 3
        return 0
    return l_v

cdef inline double conditional_pu_benefit_refusal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_pu_benefit_refusal:
        s.v_pu_benefit_refusal = phase_pu_benefit_refusal(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_pu_benefit_refusal = True
    return s.v_pu_benefit_refusal

cdef inline double phase_pu_benefit(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    if ((not (s.v_is_active)) or (not (lazy_constant_pu_variant(b, nd, s, 0)))):
        return 0.0
    if ((t) == (s.k_t_entry)):
        l_v = ((s.k_pols_pu_init) * (s.k_pu_benefit_pp_init))
    else:
        if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
            l_v = call_keyed_pu_benefit_py(b, nd, s, t, s.v_policy_year)
        else:
            l_v = ((((h_pu_benefit(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) * (((1.0) - (call_pure_mort_rate_mth(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))) + (((h_pols_convert(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) * (call_pure_benefit_pp_PAID_UP(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        return conditional_pu_benefit_refusal(b, nd, s, t + (0))
    return l_v

cdef inline double phase_claims_DEATH_PU(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    if (not (s.v_is_active)):
        return 0.0
    l_v = ((s.v_pu_benefit) * (cached_mort_rate_mth(b, nd, s, t)))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 4
        return 0
    return l_v

cdef inline double phase_pols_if_at_BEF_NB(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return s.k_pols_if_init
    if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
        return call_keyed_pols_if_py(b, nd, s, t, s.v_policy_year)
    return ((((((h_pols_if_at_BEF_NB(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (h_pols_new_biz(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))) * (((1.0) - (call_pure_mort_rate_mth(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))) * (((1.0) - (h_lapse_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))

cdef inline double phase_pols_new_biz(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.v_duration_mth) == (<i64>0)) else 0.0)

cdef inline double phase_pols_if_at_BEF_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_pols_if_at_BEF_NB) + (s.v_pols_new_biz))

cdef inline bint phase_in_moratorium(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return False
    return ((s.v_duration_mth) < (s.k_moratorium_mths))

cdef inline double phase_pols_if(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_pols_if_at_BEF_DECR

cdef inline double phase_pols_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return ((s.v_pols_if) * (cached_mort_rate_mth(b, nd, s, t)))

cdef inline double conditional_pols_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_pols_death:
        s.v_pols_death = phase_pols_death(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_pols_death = True
    return s.v_pols_death

cdef inline double phase_prem_cum_pp_refusal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_paid = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        l_paid = ((s.k_prem_cum_pp_init) + (cached_premium_pp(b, nd, s, t)))
    else:
        if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
            l_paid = ((call_keyed_prem_cum_pp_py(b, nd, s, t, s.v_policy_year)) + (cached_premium_pp(b, nd, s, t)))
        else:
            l_paid = ((h_prem_cum_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (cached_premium_pp(b, nd, s, t)))
    if (not (((((l_paid) - (l_paid))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 5
        return 0
    return l_paid

cdef inline double conditional_prem_cum_pp_refusal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_prem_cum_pp_refusal:
        s.v_prem_cum_pp_refusal = phase_prem_cum_pp_refusal(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_prem_cum_pp_refusal = True
    return s.v_prem_cum_pp_refusal

cdef inline double phase_prem_cum_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_paid = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        l_paid = ((s.k_prem_cum_pp_init) + (cached_premium_pp(b, nd, s, t)))
    else:
        if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
            l_paid = ((call_keyed_prem_cum_pp_py(b, nd, s, t, s.v_policy_year)) + (cached_premium_pp(b, nd, s, t)))
        else:
            l_paid = ((h_prem_cum_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (cached_premium_pp(b, nd, s, t)))
    if (not (((((l_paid) - (l_paid))) == (0.0)))):
        return conditional_prem_cum_pp_refusal(b, nd, s, t + (0))
    return l_paid

cdef inline double phase_benefit_pp_NON_ACC(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    if (((s.k_cell_code) == (<i64>0)) and s.v_in_moratorium):
        return s.v_prem_cum_pp
    return cached_cover_pp(b, nd, s, t)

cdef inline double conditional_benefit_pp_NON_ACC(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_benefit_pp_NON_ACC:
        s.v_benefit_pp_NON_ACC = phase_benefit_pp_NON_ACC(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_benefit_pp_NON_ACC = True
    return s.v_benefit_pp_NON_ACC

cdef inline double phase_benefit_pp_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((s.k_cell_code) == (<i64>0)):
        l_v = ((((0.97) * (conditional_benefit_pp_NON_ACC(b, nd, s, t + (0))))) + (((0.03) * (cached_benefit_pp_ACC(b, nd, s, t)))))
    else:
        if ((s.v_duration_mth) < (<i64>12)):
            l_v = ((((0.99) * (cached_cover_pp(b, nd, s, t)))) + (((0.01) * (s.v_prem_cum_pp))))
        else:
            return cached_cover_pp(b, nd, s, t)
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 6
        return 0
    return l_v

cdef inline double conditional_benefit_pp_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_benefit_pp_DEATH:
        s.v_benefit_pp_DEATH = phase_benefit_pp_DEATH(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_benefit_pp_DEATH = True
    return s.v_benefit_pp_DEATH

cdef inline double phase_pols_pu(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or (not (lazy_constant_pu_variant(b, nd, s, 0)))):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return s.k_pols_pu_init
    if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
        return call_keyed_pols_pu_py(b, nd, s, t, s.v_policy_year)
    return ((((h_pols_pu(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) * (((1.0) - (call_pure_mort_rate_mth(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))) + (h_pols_convert(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))

cdef inline double phase_pols_all(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_pols_if) + (s.v_pols_pu))

cdef inline double phase_expenses(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_acq = 0
    cdef double l_v = 0
    l_acq = ((s.k_expense_acq_pp) * (s.v_pols_new_biz))
    l_v = ((l_acq) + (((((((s.k_expense_maint_pp) / (12.0))) * (cached_inflation_factor(b, nd, s, t)))) * (s.v_pols_all))))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 7
        return 0
    return l_v

cdef inline double phase_claims_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return 0.0

cdef inline double phase_premiums(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    l_v = ((cached_premium_pp(b, nd, s, t)) * (s.v_pols_if))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 8
        return 0
    return l_v

cdef inline double phase_commissions(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    if ((not (s.v_is_active)) or ((s.v_policy_year) > (<i64>1))):
        return 0.0
    l_v = ((0.25) * (s.v_premiums))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 9
        return 0
    return l_v

cdef inline double phase_claims_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    if (not (s.v_is_active)):
        return 0.0
    l_v = ((conditional_pols_death(b, nd, s, t + (0))) * (conditional_benefit_pp_DEATH(b, nd, s, t + (0))))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 10
        return 0
    return l_v

cdef inline double phase_claims_ALL(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    l_v = ((((((0.0) + (s.v_claims_DEATH))) + (s.v_claims_DEATH_PU))) + (s.v_claims_LAPSE))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 11
        return 0
    return l_v

cdef inline double conditional_claims_ALL(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_claims_ALL:
        s.v_claims_ALL = phase_claims_ALL(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_claims_ALL = True
    return s.v_claims_ALL

cdef inline double phase_net_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    l_v = ((((((s.v_premiums) - (conditional_claims_ALL(b, nd, s, t + (0))))) - (s.v_expenses))) - (s.v_commissions))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 12
        return 0
    return l_v

cdef inline double phase_lapse_rate_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_y = 0
    if (not (s.v_is_active)):
        return 0.0
    l_y = min_i(s.v_policy_year, s.k_lapse_last_year)
    return b.v_lapse_table_array[1 * ix_(&s.err, s.k_cell_code, 2) + 1 * 2 * ix_(&s.err, l_y, 7)]

cdef inline double phase_lapse_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_w = 0
    if (not (s.v_is_active)):
        return 0.0
    if (((s.k_cessation_mths) > (<i64>0)) and ((s.v_duration_mth) >= (s.k_cessation_mths))):
        return 0.0
    l_w = s.v_lapse_rate_base
    return min_d(1.0, l_w)

cdef inline double phase_lapse_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (s.v_lapse_rate)), 0.08333333333333333)))

cdef inline double phase_pols_if_at_BEF_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return ((s.v_pols_if) * (((1.0) - (cached_mort_rate_mth(b, nd, s, t)))))

cdef inline double conditional_pols_if_at_BEF_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_pols_if_at_BEF_LAPSE:
        s.v_pols_if_at_BEF_LAPSE = phase_pols_if_at_BEF_LAPSE(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_pols_if_at_BEF_LAPSE = True
    return s.v_pols_if_at_BEF_LAPSE

cdef inline double phase_pols_exit(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return ((conditional_pols_if_at_BEF_LAPSE(b, nd, s, t + (0))) * (s.v_lapse_rate_mth))

cdef inline double phase_pols_convert(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return (s.v_pols_exit if cached_pu_eligible(b, nd, s, t) else 0.0)

cdef inline i64 call_pure_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline bint call_pure_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (call_pure_duration_mth(b, nd, s, t))) and ((call_pure_duration_mth(b, nd, s, t)) < (s.k_limit_mth)))

cdef inline i64 call_pure_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, call_pure_duration_mth(b, nd, s, t), <i64>12)

cdef inline bint call_pure_in_moratorium(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (call_pure_is_active(b, nd, s, t))):
        return False
    return ((call_pure_duration_mth(b, nd, s, t)) < (s.k_moratorium_mths))

cdef inline double call_pure_benefit_pp_ACC(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    if (((s.k_cell_code) != (<i64>0)) or call_pure_in_moratorium(b, nd, s, t)):
        return cached_cover_pp(b, nd, s, t)
    l_v = ((s.k_adb_multiplier) * (cached_cover_pp(b, nd, s, t)))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 13
        return 0
    return l_v

cdef inline double cached_benefit_pp_ACC(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_benefit_pp_ACC != t:
        s.value_benefit_pp_ACC = call_pure_benefit_pp_ACC(b, nd, s, t)
        s.time_benefit_pp_ACC = t
    return s.value_benefit_pp_ACC

cdef inline double call_pure_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef i64 l_n = 0
    cdef double l_p = 0
    cdef double l_step = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    if (((s.k_cessation_mths) > (<i64>0)) and ((call_pure_duration_mth(b, nd, s, t)) >= (s.k_cessation_mths))):
        return 0.0
    l_base = ((1.0) + (s.k_esc_prem_step))
    l_n = (<i64>(<u64>(call_pure_duration(b, nd, s, t)) - <u64>(s.k_duration_init)))
    l_step = pow_d_(&s.err, l_base, (<double>(l_n)))
    if (((((l_step) - (l_step))) != (0.0)) and ((((l_base) - (l_base))) == (0.0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 14
        return 0
    l_p = ((s.k_premium_pp_init) * (l_step))
    if (not (((((l_p) - (l_p))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 14
        return 0
    return l_p

cdef inline double cached_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_premium_pp != t:
        s.value_premium_pp = call_pure_premium_pp(b, nd, s, t)
        s.time_premium_pp = t
    return s.value_premium_pp

cdef inline i64 call_pure_age(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_age_at_entry) + <u64>(call_pure_duration(b, nd, s, t))))

cdef inline double call_pure_mort_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_q = 0
    cdef i64 l_x = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    l_x = call_pure_age(b, nd, s, t)
    if (((l_x) < (b.v_mort_age_first)) or ((l_x) > (b.v_mort_age_last))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 15
        return 0
    l_q = b.v_mort_table_array[1 * ix_(&s.err, s.k_mort_schedule, 8) + 1 * 8 * ix_(&s.err, l_x, 121)]
    return min_d(((((l_q) * (s.k_mort_loading))) * (cached_mort_improve_factor(b, nd, s, t))), 1.0)

cdef inline double cached_mort_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate != t:
        s.value_mort_rate = call_pure_mort_rate(b, nd, s, t)
        s.time_mort_rate = t
    return s.value_mort_rate

cdef inline double call_pure_cover_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_cover = 0
    cdef i64 l_n = 0
    cdef double l_step = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    l_base = ((1.0) + (s.k_esc_cover_step))
    l_n = (<i64>(<u64>(call_pure_duration(b, nd, s, t)) - <u64>(s.k_duration_init)))
    l_step = pow_d_(&s.err, l_base, (<double>(l_n)))
    if (((((l_step) - (l_step))) != (0.0)) and ((((l_base) - (l_base))) == (0.0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 16
        return 0
    l_cover = ((s.k_cover_pp_init) * (l_step))
    if (not (((((l_cover) - (l_cover))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 16
        return 0
    return l_cover

cdef inline double cached_cover_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_cover_pp != t:
        s.value_cover_pp = call_pure_cover_pp(b, nd, s, t)
        s.time_cover_pp = t
    return s.value_cover_pp

cdef inline i64 call_pure_payments_made(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (call_pure_is_active(b, nd, s, t))):
        return <i64>0
    if ((s.k_cessation_mths) <= (<i64>0)):
        return (<i64>(<u64>(call_pure_duration_mth(b, nd, s, t)) + <u64>(<i64>1)))
    return min_i((<i64>(<u64>(call_pure_duration_mth(b, nd, s, t)) + <u64>(<i64>1))), s.k_cessation_mths)

cdef inline double call_pure_benefit_pp_PAID_UP(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    if ((not (call_pure_is_active(b, nd, s, t))) or (not (lazy_constant_pu_variant(b, nd, s, 0)))):
        return 0.0
    l_v = divc_d_(&s.err, ((cached_cover_pp(b, nd, s, t)) * ((<double>(call_pure_payments_made(b, nd, s, t))))), (<double>(s.k_payments_expected)))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 17
        return 0
    return l_v

cdef inline double cached_benefit_pp_PAID_UP(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_benefit_pp_PAID_UP != t:
        s.value_benefit_pp_PAID_UP = call_pure_benefit_pp_PAID_UP(b, nd, s, t)
        s.time_benefit_pp_PAID_UP = t
    return s.value_benefit_pp_PAID_UP

cdef inline bint call_pure_pu_eligible(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (call_pure_is_active(b, nd, s, t))) or (not (lazy_constant_pu_variant(b, nd, s, 0)))):
        return False
    return (((<double>(call_pure_payments_made(b, nd, s, t)))) >= ((((<double>(s.k_payments_expected))) / (2.0))))

cdef inline bint cached_pu_eligible(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_pu_eligible != t:
        s.value_pu_eligible = call_pure_pu_eligible(b, nd, s, t)
        s.time_pu_eligible = t
    return s.value_pu_eligible

cdef inline double call_pure_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (cached_mort_rate(b, nd, s, t))), 0.08333333333333333)))

cdef inline double cached_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_mth != t:
        s.value_mort_rate_mth = call_pure_mort_rate_mth(b, nd, s, t)
        s.time_mort_rate_mth = t
    return s.value_mort_rate_mth

cdef inline double call_pure_mort_improve_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_factor = 0
    cdef i64 l_n = 0
    l_base = 1.0
    l_n = floordiv_i_(&s.err, t, <i64>12)
    l_factor = pow_d_(&s.err, l_base, (<double>(l_n)))
    if (((((l_factor) - (l_factor))) != (0.0)) and ((((l_base) - (l_base))) == (0.0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 18
        return 0
    return l_factor

cdef inline double cached_mort_improve_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_improve_factor != t:
        s.value_mort_improve_factor = call_pure_mort_improve_factor(b, nd, s, t)
        s.time_mort_improve_factor = t
    return s.value_mort_improve_factor

cdef inline double call_pure_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_factor = 0
    cdef i64 l_n = 0
    l_base = 1.03
    l_n = floordiv_i_(&s.err, t, <i64>12)
    l_factor = pow_d_(&s.err, l_base, (<double>(l_n)))
    if (((((l_factor) - (l_factor))) != (0.0)) and ((((l_base) - (l_base))) == (0.0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 19
        return 0
    return l_factor

cdef inline double cached_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_inflation_factor != t:
        s.value_inflation_factor = call_pure_inflation_factor(b, nd, s, t)
        s.time_inflation_factor = t
    return s.value_inflation_factor

cdef inline double call_keyed_pu_benefit_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_first = 0
    cdef i64 l_last = 0
    cdef i64 l_s = 0
    l_d = s.k_duration_mth_init
    l_first = max_i(s.k_t_entry, (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>2))))))) - <u64>(l_d))))
    l_last = (<i64>(<u64>((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>1))))))) - <u64>(<i64>1)))) - <u64>(l_d)))
    for l_s in range(l_first, l_last, 1):
        h_pu_benefit(s, l_s, t + (0))
    return ((((h_pu_benefit(s, l_last, t + (0))) * (((1.0) - (call_pure_mort_rate_mth(b, nd, s, l_last)))))) + (((h_pols_convert(s, l_last, t + (0))) * (call_pure_benefit_pp_PAID_UP(b, nd, s, l_last)))))

cdef inline double call_keyed_prem_cum_pp_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_first = 0
    cdef i64 l_last = 0
    cdef i64 l_s = 0
    l_d = s.k_duration_mth_init
    l_first = max_i(s.k_t_entry, (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>2))))))) - <u64>(l_d))))
    l_last = (<i64>(<u64>((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>1))))))) - <u64>(<i64>1)))) - <u64>(l_d)))
    for l_s in range(l_first, l_last, 1):
        h_prem_cum_pp(s, l_s, t + (0))
    return h_prem_cum_pp(s, l_last, t + (0))

cdef inline double call_keyed_pols_pu_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_first = 0
    cdef i64 l_last = 0
    cdef i64 l_s = 0
    l_d = s.k_duration_mth_init
    l_first = max_i(s.k_t_entry, (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>2))))))) - <u64>(l_d))))
    l_last = (<i64>(<u64>((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>1))))))) - <u64>(<i64>1)))) - <u64>(l_d)))
    for l_s in range(l_first, l_last, 1):
        h_pols_pu(s, l_s, t + (0))
    return ((((h_pols_pu(s, l_last, t + (0))) * (((1.0) - (call_pure_mort_rate_mth(b, nd, s, l_last)))))) + (h_pols_convert(s, l_last, t + (0))))

cdef inline double call_keyed_pols_if_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_first = 0
    cdef i64 l_last = 0
    cdef i64 l_s = 0
    l_d = s.k_duration_mth_init
    l_first = max_i(s.k_t_entry, (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>2))))))) - <u64>(l_d))))
    l_last = (<i64>(<u64>((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>1))))))) - <u64>(<i64>1)))) - <u64>(l_d)))
    for l_s in range(l_first, l_last, 1):
        h_pols_if_at_BEF_NB(s, l_s, t + (0))
    return ((((((h_pols_if_at_BEF_NB(s, l_last, t + (0))) + (h_pols_new_biz(s, l_last, t + (0))))) * (((1.0) - (call_pure_mort_rate_mth(b, nd, s, l_last)))))) * (((1.0) - (h_lapse_rate_mth(s, l_last, t + (0))))))

cdef inline void initialize(Book *b, i64 nd, State *s, i64 horizon) noexcept nogil:
    s.err = 0
    s.cell_error = 0
    s.time_benefit_pp_ACC = -1
    s.time_premium_pp = -1
    s.time_mort_rate = -1
    s.time_cover_pp = -1
    s.time_benefit_pp_PAID_UP = -1
    s.time_pu_eligible = -1
    s.time_mort_rate_mth = -1
    s.time_mort_improve_factor = -1
    s.time_inflation_factor = -1
    s.ready_proj_len = False
    s.ready_pu_variant = False
    s.k_pols_pu_init = constant_pols_pu_init(b, nd, s, 0)
    s.k_cessation_mths = constant_cessation_mths(b, nd, s, 0)
    s.k_payments_expected = constant_payments_expected(b, nd, s, 0)
    s.k_age_at_entry = constant_age_at_entry(b, nd, s, 0)
    s.k_policy_count = constant_policy_count(b, nd, s, 0)
    s.k_duration_mth_init = constant_duration_mth_init(b, nd, s, 0)
    s.k_pols_if_init = constant_pols_if_init(b, nd, s, 0)
    s.k_limit_mth = constant_limit_mth(b, nd, s, 0)
    s.k_t_entry = constant_t_entry(b, nd, s, 0)
    s.k_duration_init = constant_duration_init(b, nd, s, 0)
    s.k_cover_pp_init = constant_cover_pp_init(b, nd, s, 0)
    s.k_cell_code = constant_cell_code(b, nd, s, 0)
    s.k_expense_acq_pp = constant_expense_acq_pp(b, nd, s, 0)
    s.k_expense_maint_pp = constant_expense_maint_pp(b, nd, s, 0)
    s.k_mort_loading = constant_mort_loading(b, nd, s, 0)
    s.k_lapse_last_year = constant_lapse_last_year(b, nd, s, 0)
    s.k_adb_multiplier = constant_adb_multiplier(b, nd, s, 0)
    s.k_prem_cum_pp_init = constant_prem_cum_pp_init(b, nd, s, 0)
    s.k_premium_pp_init = constant_premium_pp_init(b, nd, s, 0)
    s.k_escalation_code = constant_escalation_code(b, nd, s, 0)
    s.k_esc_prem_step = constant_esc_prem_step(b, nd, s, 0)
    s.k_esc_cover_step = constant_esc_cover_step(b, nd, s, 0)
    s.k_pu_benefit_pp_init = constant_pu_benefit_pp_init(b, nd, s, 0)
    s.k_mort_schedule = constant_mort_schedule(b, nd, s, 0)
    s.k_moratorium_mths = constant_moratorium_mths(b, nd, s, 0)
    s.length = lazy_constant_proj_len(b, nd, s, 0)
    if not 0 <= s.length <= horizon:
        s.err |= 32


cdef inline void report_boundary(State *s, i64 tick, i64 horizon, double *out) noexcept nogil:
    if 0 <= tick - 0 < s.length:
        out[0 * horizon + tick - 0] += s.v_pols_if
    if 0 <= tick - 0 < s.length:
        out[1 * horizon + tick - 0] += s.v_pols_pu
    if 0 <= tick - 0 < s.length:
        out[2 * horizon + tick - 0] += s.v_premiums
    if 0 <= tick - 0 < s.length:
        out[3 * horizon + tick - 0] += s.v_claims_DEATH
    if 0 <= tick - 0 < s.length:
        out[4 * horizon + tick - 0] += s.v_claims_DEATH_PU
    if 0 <= tick - 0 < s.length:
        out[5 * horizon + tick - 0] += s.v_claims_LAPSE
    if 0 <= tick - 0 < s.length:
        out[6 * horizon + tick - 0] += s.v_expenses
    if 0 <= tick - 0 < s.length:
        out[7 * horizon + tick - 0] += s.v_commissions
    if 0 <= tick - 0 < s.length:
        out[8 * horizon + tick - 0] += s.v_net_cf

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
        out[4 * horizon + tick - 0] = s.v_in_moratorium

cdef void project(Book *b, State *s, i64 nd, i64 horizon, double *out,
                  i64 *decisions) noexcept nogil:
    cdef i64 t, _mx_loop_N, _mx_loop_c0
    initialize(b, nd, s, horizon)
    if s.err:
        return
    _mx_loop_N = s.length
    for _mx_loop_c0 in range(0, _mx_loop_N, 1):
        s.done_benefit_pp_DEATH = False
        s.done_benefit_pp_NON_ACC = False
        s.done_claims_ALL = False
        s.done_pols_death = False
        s.done_pols_if_at_BEF_LAPSE = False
        s.done_prem_cum_pp_refusal = False
        s.done_pu_benefit_refusal = False
        t = _mx_loop_c0
        s.v_duration_mth = phase_duration_mth(b, nd, s, t)
        t = _mx_loop_c0
        s.v_is_active = phase_is_active(b, nd, s, t)
        t = _mx_loop_c0
        s.v_duration = phase_duration(b, nd, s, t)
        t = _mx_loop_c0
        s.v_policy_year = phase_policy_year(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pu_benefit = phase_pu_benefit(b, nd, s, t)
        s.r_pu_benefit[t & 15] = s.v_pu_benefit
        t = _mx_loop_c0
        s.v_claims_DEATH_PU = phase_claims_DEATH_PU(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_if_at_BEF_NB = phase_pols_if_at_BEF_NB(b, nd, s, t)
        s.r_pols_if_at_BEF_NB[t & 15] = s.v_pols_if_at_BEF_NB
        t = _mx_loop_c0
        s.v_pols_new_biz = phase_pols_new_biz(b, nd, s, t)
        s.r_pols_new_biz[t & 1] = s.v_pols_new_biz
        t = _mx_loop_c0
        s.v_pols_if_at_BEF_DECR = phase_pols_if_at_BEF_DECR(b, nd, s, t)
        t = _mx_loop_c0
        s.v_in_moratorium = phase_in_moratorium(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_if = phase_pols_if(b, nd, s, t)
        t = _mx_loop_c0
        s.v_prem_cum_pp = phase_prem_cum_pp(b, nd, s, t)
        s.r_prem_cum_pp[t & 15] = s.v_prem_cum_pp
        t = _mx_loop_c0
        s.v_pols_pu = phase_pols_pu(b, nd, s, t)
        s.r_pols_pu[t & 15] = s.v_pols_pu
        t = _mx_loop_c0
        s.v_pols_all = phase_pols_all(b, nd, s, t)
        t = _mx_loop_c0
        s.v_expenses = phase_expenses(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_LAPSE = phase_claims_LAPSE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_premiums = phase_premiums(b, nd, s, t)
        t = _mx_loop_c0
        s.v_commissions = phase_commissions(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_DEATH = phase_claims_DEATH(b, nd, s, t)
        t = _mx_loop_c0
        s.v_net_cf = phase_net_cf(b, nd, s, t)
        t = _mx_loop_c0
        s.v_lapse_rate_base = phase_lapse_rate_base(b, nd, s, t)
        t = _mx_loop_c0
        s.v_lapse_rate = phase_lapse_rate(b, nd, s, t)
        t = _mx_loop_c0
        s.v_lapse_rate_mth = phase_lapse_rate_mth(b, nd, s, t)
        s.r_lapse_rate_mth[t & 1] = s.v_lapse_rate_mth
        t = _mx_loop_c0
        s.v_pols_exit = phase_pols_exit(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_convert = phase_pols_convert(b, nd, s, t)
        s.r_pols_convert[t & 1] = s.v_pols_convert
        report_boundary(s, _mx_loop_c0, horizon, out)
        if decisions != NULL:
            decisions_boundary(s, _mx_loop_c0, horizon, decisions)

ctypedef void (*ProjectionFn)(Book *, State *, i64, i64, double *, i64 *) noexcept nogil
cdef volatile ProjectionFn run_projection = project

QUANTITIES = ('pols_if', 'pols_pu', 'premiums', 'claims_death', 'claims_death_pu', 'claims_lapse', 'expenses', 'commissions', 'net_cf')
DECISIONS = ('duration_mth', 'is_active', 'duration', 'policy_year', 'in_moratorium')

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
        if self.space.BEF_LAPSE != 2:
            raise ValueError("Scheduled reference BEF_LAPSE has changed")
        if self.space.AFT_DECR != 3:
            raise ValueError("Scheduled reference AFT_DECR has changed")
        if self.space.DEATH != 0:
            raise ValueError("Scheduled reference DEATH has changed")
        if self.space.NON_ACC != 1:
            raise ValueError("Scheduled reference NON_ACC has changed")
        if self.space.ACC != 2:
            raise ValueError("Scheduled reference ACC has changed")
        if self.space.PAID_UP != 3:
            raise ValueError("Scheduled reference PAID_UP has changed")
        if self.space.DEATH_PU != 1:
            raise ValueError("Scheduled reference DEATH_PU has changed")
        if self.space.LAPSE != 2:
            raise ValueError("Scheduled reference LAPSE has changed")
        if self.space.ALL != 3:
            raise ValueError("Scheduled reference ALL has changed")
        if self.space.O50 != 0:
            raise ValueError("Scheduled reference O50 has changed")
        if self.space.UW != 1:
            raise ValueError("Scheduled reference UW has changed")
        if self.space.LEVEL != 0:
            raise ValueError("Scheduled reference LEVEL has changed")
        if self.space.FIXED_5PCT != 1:
            raise ValueError("Scheduled reference FIXED_5PCT has changed")
        if self.space.RPI != 2:
            raise ValueError("Scheduled reference RPI has changed")
        if self.space.issue_age_min != 18:
            raise ValueError("Scheduled reference issue_age_min has changed")
        if self.space.omega_age != 120:
            raise ValueError("Scheduled reference omega_age has changed")
        if self.space.omega_age_max != 121:
            raise ValueError("Scheduled reference omega_age_max has changed")
        if float(self.space.mort_loading_o50).hex() != '0x1.3333333333333p+0':
            raise ValueError("Scheduled reference mort_loading_o50 has changed")
        if float(self.space.mort_loading_uw).hex() != '0x1.0000000000000p+0':
            raise ValueError("Scheduled reference mort_loading_uw has changed")
        if float(self.space.mort_improvement).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference mort_improvement has changed")
        if float(self.space.acc_share).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference acc_share has changed")
        if float(self.space.suicide_share).hex() != '0x1.47ae147ae147bp-7':
            raise ValueError("Scheduled reference suicide_share has changed")
        if self.space.suicide_mths != 12:
            raise ValueError("Scheduled reference suicide_mths has changed")
        if float(self.space.rpi_rate).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference rpi_rate has changed")
        if float(self.space.esc_fixed_cover).hex() != '0x1.999999999999ap-5':
            raise ValueError("Scheduled reference esc_fixed_cover has changed")
        if float(self.space.esc_fixed_prem).hex() != '0x1.999999999999ap-4':
            raise ValueError("Scheduled reference esc_fixed_prem has changed")
        if float(self.space.esc_rpi_cover_cap).hex() != '0x1.999999999999ap-4':
            raise ValueError("Scheduled reference esc_rpi_cover_cap has changed")
        if float(self.space.esc_rpi_prem_mult).hex() != '0x1.8000000000000p+0':
            raise ValueError("Scheduled reference esc_rpi_prem_mult has changed")
        if float(self.space.esc_rpi_prem_cap).hex() != '0x1.3333333333333p-3':
            raise ValueError("Scheduled reference esc_rpi_prem_cap has changed")
        if float(self.space.esc_take_up).hex() != '0x1.0000000000000p+0':
            raise ValueError("Scheduled reference esc_take_up has changed")
        if float(self.space.lapse_crossover_beta).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference lapse_crossover_beta has changed")
        if float(self.space.expense_acq_o50).hex() != '0x1.2c00000000000p+7':
            raise ValueError("Scheduled reference expense_acq_o50 has changed")
        if float(self.space.expense_acq_uw).hex() != '0x1.2c00000000000p+8':
            raise ValueError("Scheduled reference expense_acq_uw has changed")
        if float(self.space.expense_maint_o50).hex() != '0x1.e000000000000p+4':
            raise ValueError("Scheduled reference expense_maint_o50 has changed")
        if float(self.space.expense_maint_uw).hex() != '0x1.9000000000000p+5':
            raise ValueError("Scheduled reference expense_maint_uw has changed")
        if float(self.space.inflation_rate).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference inflation_rate has changed")
        if float(self.space.comm_init_rate).hex() != '0x1.0000000000000p-2':
            raise ValueError("Scheduled reference comm_init_rate has changed")

    cdef void check_ready(self) except *:
        if not self.ready:
            raise ValueError("Incomplete report binding")
        self.check_binding()

    def __init__(self, _c_Projection space not None):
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
        array = np.require(self.data.cell_code(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for cell_code")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cell_code = <const i64 *>&storage[0]
        array = np.require(self.data.cessation_months(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for cessation_months")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cessation_months = <const i64 *>&storage[0]
        array = np.require(self.data.cover_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for cover_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cover_pp_init = <const double *>&storage[0]
        array = np.require(self.data.duration_mth(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for duration_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_duration_mth = <const i64 *>&storage[0]
        array = np.require(self.data.entry_age(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for entry_age")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_entry_age = <const i64 *>&storage[0]
        array = np.require(self.data.escalation_code(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for escalation_code")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_escalation_code = <const i64 *>&storage[0]
        array = np.require(self.data.lapse_last_year(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2,):
            raise ValueError("Invalid table shape for lapse_last_year")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_lapse_last_year = <const i64 *>&storage[0]
        array = np.require(self.data.lapse_table_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2, 7):
            raise ValueError("Invalid table shape for lapse_table_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_lapse_table_array = <const double *>&storage[0]
        array = np.require(self.data.moratorium_months(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for moratorium_months")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_moratorium_months = <const i64 *>&storage[0]
        self.book.v_mort_age_first = self.data.mort_age_first()
        self.book.v_mort_age_last = self.data.mort_age_last()
        array = np.require(self.data.mort_schedule(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for mort_schedule")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_schedule = <const i64 *>&storage[0]
        array = np.require(self.data.mort_table_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (8, 121):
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
        array = np.require(self.data.pols_pu_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for pols_pu_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_pols_pu_init = <const double *>&storage[0]
        array = np.require(self.data.prem_cum_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for prem_cum_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_prem_cum_pp_init = <const double *>&storage[0]
        array = np.require(self.data.premium_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for premium_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium_pp_init = <const double *>&storage[0]
        array = np.require(self.data.pu_benefit_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for pu_benefit_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_pu_benefit_pp_init = <const double *>&storage[0]
        array = np.require(self.data.variant_adb_2x(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for variant_adb_2x")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_variant_adb_2x = <const i64 *>&storage[0]
        array = np.require(self.data.variant_paid_up(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for variant_paid_up")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_variant_paid_up = <const i64 *>&storage[0]
        self.ready = True

    def totals(self, i64 count):
        cdef State state
        cdef i64 item
        self.check_ready()
        if count < 0:
            raise ValueError("Negative policy count")
        out = np.zeros((9, 960), dtype=np.float64)
        cdef double[:, ::1] view = out
        for item in range(count):
            run_projection(&self.book, &state, item % self.book.nrows, 960, &view[0, 0], NULL)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        return out

    def shipped(self, bint include_decisions=False):
        cdef State state
        cdef i64 item
        cdef i64 *trace = NULL
        cdef i64[:, :, ::1] discrete
        self.check_ready()
        out = np.zeros((self.book.nrows, 9, 960), dtype=np.float64)
        cdef double[:, :, ::1] view = out
        if include_decisions:
            decisions = np.zeros((self.book.nrows, 5, 960), dtype=np.int64)
            discrete = decisions
        for item in range(self.book.nrows):
            if include_decisions and 5:
                trace = &discrete[item, 0, 0]
            run_projection(&self.book, &state, item, 960, &view[item, 0, 0], trace)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        if include_decisions:
            return out, decisions
        return out
