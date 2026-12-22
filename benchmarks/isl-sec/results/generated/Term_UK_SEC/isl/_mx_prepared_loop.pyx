# cython: language_level=3, cdivision=True, boundscheck=False, wraparound=False
# distutils: language = c++
import numpy as np
from Term_UK_SEC_nomx_cy._mx_classes cimport _c_Projection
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
    const double * v_comm_init_pp_init
    const i64 * v_duration_mth
    const double * v_fib_commute_rate
    const double * v_fib_cum_init
    const double * v_fib_income
    const double * v_fib_streams_init
    const double * v_idx_factor_init
    const double * v_idx_prem_factor_init
    const i64 * v_indexation
    const i64 * v_is_decreasing
    const i64 * v_is_fib
    const i64 * v_is_level
    const i64 * v_is_select_basis
    const i64 * v_joint_age
    const i64 * v_joint_first_death
    const i64 * v_joint_mort_group
    const double * v_lapse_cum_init
    i64 v_lapse_last_year
    const double * v_lapse_table_array
    i64 v_mort_age_first
    i64 v_mort_age_last
    const i64 * v_mort_group
    const double * v_mort_table_array
    const i64 * v_point_id
    const double * v_policy_count
    const i64 * v_policy_term
    const i64 * v_prem_cycle
    const double * v_premium_mth
    const double * v_sched_rate
    const double * v_select_factor_array
    i64 v_select_last_duration
    const double * v_sum_assured
    const i64 * v_wop
    const double * v_wop_deferred_init
    const i64 * v_wop_pipeline_count
    const i64 * v_wop_pipeline_last
    const double * v_wop_waived_frac_init

from libc.math cimport erf, exp, log, sqrt

cdef struct State:
    i64 length, err, cell_error
    i64 k_duration_mth_init
    i64 k_t_entry
    double k_comm_init_pp_init
    double k_premium_mth_pp
    bint k_wop
    double k_comm_init_pp
    bint k_is_fib
    i64 k_policy_term
    i64 k_term_mths
    double k_wop_waived_frac_init
    bint k_is_joint
    i64 k_proj_len
    bint ready_proj_len
    double k_policy_count
    double k_pols_if_init
    double k_fib_streams_init
    i64 k_prem_cycle
    double k_fib_cum_init
    double k_sched_rate
    double k_sched_rate_mth
    double k_idx_increase
    double k_wop_rec_rate_mth
    bint k_is_decreasing
    bint k_is_level
    bint k_indexation
    bint ready_indexation
    double k_wop_inc_rate_mth
    double k_fib_commute_rate
    bint k_is_select_basis
    double k_idx_prem_factor_init
    double k_lapse_cum_init
    double k_sum_assured
    double k_fib_income
    double k_idx_factor_init
    double v_claims_LAPSE
    i64 v_duration_mth
    bint v_is_active
    double v_wop_active_frac
    double r_wop_active_frac[8]
    double v_pols_new_biz
    double r_pols_new_biz[2]
    double v_pols_if_at_BEF_NB
    double r_pols_if_at_BEF_NB[2]
    double v_pols_if_at_BEF_DECR
    double v_pols_if
    double v_wop_waived_frac
    double r_wop_waived_frac[2]
    double v_pols_payer
    double v_premiums
    double v_fib_streams
    double r_fib_streams[2]
    double v_lapse_cum
    double r_lapse_cum[2]
    double v_sel_lapse_factor
    double v_mort_rate_life_1
    bint done_mort_rate_life_1
    double v_mort_rate_life_2
    bint done_mort_rate_life_2
    double v_mort_rate
    double v_mort_rate_mth
    double r_mort_rate_mth[2]
    double v_pols_death
    double r_pols_death[2]
    double v_claim_expenses
    double v_comm_clawback
    double v_commissions
    double v_expenses
    double v_claims_DEATH
    double v_claims_FIB
    double v_claims_ALL
    double v_net_cf
    i64 v_duration
    i64 v_policy_year
    double v_lapse_rate_base
    double v_rebroke_factor
    double v_lapse_rate
    double v_lapse_rate_mth
    double r_lapse_rate_mth[2]
    double v_cohort_frac
    double r_cohort_frac[2]
    i64 time_inflation_factor
    double value_inflation_factor
    i64 time_fib_commute_pp
    double value_fib_commute_pp
    i64 time_age_1
    i64 value_age_1
    i64 time_idx_prem_factor
    double value_idx_prem_factor
    i64 time_idx_factor
    double value_idx_factor
    i64 time_age_2
    i64 value_age_2
    i64 time_select_factor
    double value_select_factor
    i64 time_mort_rate_base_2
    double value_mort_rate_base_2
    i64 time_mort_rate_base_1
    double value_mort_rate_base_1
    i64 time_benefit_pp
    double value_benefit_pp
    i64 time_premium_pp
    double value_premium_pp

cdef inline double h_wop_active_frac(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 7:
        s.err |= 16
        return 0
    return s.r_wop_active_frac[month & 7]

cdef inline double h_pols_new_biz(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_pols_new_biz[month & 1]

cdef inline double h_pols_if_at_BEF_NB(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_pols_if_at_BEF_NB[month & 1]

cdef inline double h_wop_waived_frac(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_wop_waived_frac[month & 1]

cdef inline double h_fib_streams(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_fib_streams[month & 1]

cdef inline double h_lapse_cum(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_lapse_cum[month & 1]

cdef inline double h_mort_rate_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_mort_rate_mth[month & 1]

cdef inline double h_pols_death(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_pols_death[month & 1]

cdef inline double h_lapse_rate_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_lapse_rate_mth[month & 1]

cdef inline double h_cohort_frac(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_cohort_frac[month & 1]
cdef inline i64 constant_duration_mth_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_duration_mth[nd]

cdef inline i64 constant_t_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_i(<i64>0, (<i64>(0 - <u64>(s.k_duration_mth_init))))

cdef inline double constant_comm_init_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_comm_init_pp_init[nd]

cdef inline double constant_premium_mth_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_premium_mth[nd]

cdef inline bint constant_wop(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_wop[nd]) != (<i64>0))

cdef inline double constant_comm_init_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_p = 0
    if ((s.k_duration_mth_init) > (<i64>0)):
        return s.k_comm_init_pp_init
    l_p = ((12.0) * (s.k_premium_mth_pp))
    if s.k_wop:
        l_p = ((l_p) * (1.05))
    return ((1.5) * (l_p))

cdef inline bint constant_is_fib(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_fib[nd]) != (<i64>0))

cdef inline i64 constant_policy_term(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_term[nd]

cdef inline i64 constant_term_mths(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(<i64>12) * <u64>(s.k_policy_term)))

cdef inline double constant_wop_waived_frac_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_wop_waived_frac_init[nd]

cdef inline bint constant_is_joint(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_joint_first_death[nd]) != (<i64>0))

cdef inline i64 constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef bint l_fib = 0
    cdef i64 l_held = 0
    cdef i64 l_lags = 0
    cdef i64 l_last = 0
    cdef i64 l_life = 0
    cdef i64 l_longest = 0
    cdef i64 l_n = 0
    cdef i64 l_oldest = 0
    l_n = (<i64>(<u64>(s.k_term_mths) - <u64>(s.k_duration_mth_init)))
    if ((l_n) <= (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    l_fib = s.k_is_fib
    l_longest = (<i64>40 if l_fib else <i64>50)
    if ((s.k_policy_term) > (l_longest)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    l_oldest = (<i64>70 if l_fib else <i64>90)
    for l_life in range(<i64>1, (<i64>3 if s.k_is_joint else <i64>2), 1):
        if ((call_keyed_age_at_entry(b, nd, s, t, l_life)) < (<i64>18)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 1
            return 0
        if (((<i64>(<u64>(call_keyed_age_at_entry(b, nd, s, t, l_life)) + <u64>(s.k_policy_term)))) > (l_oldest)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 1
            return 0
    if (l_fib and False):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if s.k_wop:
        if (((s.k_duration_mth_init) > (<i64>0)) and ((s.k_duration_mth_init) <= (<i64>6)) and ((s.k_wop_waived_frac_init) != (0.0))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 1
            return 0
        l_lags = min_i(<i64>6, max_i(s.k_duration_mth_init, <i64>0))
        l_held = b.v_wop_pipeline_count[nd]
        l_last = b.v_wop_pipeline_last[nd]
        if (((l_held) != (l_lags)) or ((l_last) != (l_lags))):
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

cdef inline double constant_policy_count(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_count[nd]

cdef inline double constant_pols_if_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.k_duration_mth_init) > (<i64>0)) else 0.0)

cdef inline double constant_fib_streams_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_fib_streams_init[nd]

cdef inline i64 constant_prem_cycle(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_prem_cycle[nd]

cdef inline double constant_fib_cum_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_fib_cum_init[nd]

cdef inline double constant_sched_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_sched_rate[nd]

cdef inline double constant_sched_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((pow_d_(&s.err, ((1.0) + (s.k_sched_rate)), 0.08333333333333333)) - (1.0))

cdef inline double constant_idx_increase(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((min_d(max_d(0.03, 0.0), 0.1)) * (1.0))

cdef inline double constant_wop_rec_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, 0.65, 0.08333333333333333)))

cdef inline bint constant_is_decreasing(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_decreasing[nd]) != (<i64>0))

cdef inline bint constant_is_level(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_level[nd]) != (<i64>0))

cdef inline bint constant_indexation(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef bint l_v = 0
    l_v = ((b.v_indexation[nd]) != (<i64>0))
    if (l_v and (not (s.k_is_level))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 2
        return 0
    return l_v

cdef inline bint lazy_constant_indexation(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_indexation:
        s.k_indexation = constant_indexation(b, nd, s, 0)
        s.ready_indexation = True
    return s.k_indexation

cdef inline double constant_wop_inc_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, 0.996, 0.08333333333333333)))

cdef inline double constant_fib_commute_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_fib_commute_rate[nd]

cdef inline bint constant_is_select_basis(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_select_basis[nd]) != (<i64>0))

cdef inline double constant_idx_prem_factor_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_idx_prem_factor_init[nd]

cdef inline double constant_lapse_cum_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_lapse_cum_init[nd]

cdef inline double constant_sum_assured(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_sum_assured[nd]

cdef inline double constant_fib_income(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_fib_income[nd]

cdef inline double constant_idx_factor_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_idx_factor_init[nd]

cdef inline double phase_claims_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return 0.0

cdef inline i64 phase_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline bint phase_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (s.v_duration_mth)) and ((s.v_duration_mth) < (s.k_term_mths)))

cdef inline double phase_wop_active_frac(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_a = 0
    cdef double l_held = 0
    cdef i64 l_k = 0
    cdef i64 l_lags = 0
    if (not (s.v_is_active)):
        return 0.0
    if (not (s.k_wop)):
        return 1.0
    if ((t) == (s.k_t_entry)):
        l_held = s.k_wop_waived_frac_init
        l_lags = min_i(<i64>6, max_i(s.k_duration_mth_init, <i64>0))
        for l_k in range(l_lags, <i64>0, -1):
            l_held = ((l_held) + (call_keyed_wop_deferred_init(b, nd, s, t, l_k)))
        return ((1.0) - (l_held))
    l_a = h_wop_active_frac(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    return ((((l_a) * (((1.0) - (s.k_wop_inc_rate_mth))))) + (((((1.0) - (l_a))) * (s.k_wop_rec_rate_mth))))

cdef inline double phase_pols_new_biz(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.v_duration_mth) == (<i64>0)) else 0.0)

cdef inline double phase_pols_if_at_BEF_NB(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return s.k_pols_if_init
    return ((((((h_pols_if_at_BEF_NB(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (h_pols_new_biz(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))) * (((1.0) - (h_mort_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))) * (((1.0) - (h_lapse_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))

cdef inline double phase_pols_if_at_BEF_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_pols_if_at_BEF_NB) + (s.v_pols_new_biz))

cdef inline double phase_pols_if(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_pols_if_at_BEF_DECR

cdef inline double phase_wop_waived_frac(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_entrants = 0
    cdef double l_prev = 0
    cdef i64 l_src = 0
    if ((not (s.k_wop)) or (not (s.v_is_active))):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return s.k_wop_waived_frac_init
    l_prev = h_wop_waived_frac(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    l_src = (<i64>(<u64>((<i64>(<u64>(t) - <u64>(<i64>1)))) - <u64>(<i64>6)))
    if ((l_src) >= (s.k_t_entry)):
        l_entrants = ((((s.k_wop_inc_rate_mth) * (h_wop_active_frac(s, l_src, t + (0))))) * (pow_d_(&s.err, ((1.0) - (s.k_wop_rec_rate_mth)), (<double>(<i64>6)))))
    else:
        if (((<i64>(<u64>(s.k_duration_mth_init) + <u64>(l_src)))) >= (<i64>0)):
            l_entrants = ((call_keyed_wop_deferred_init(b, nd, s, t, (<i64>(0 - <u64>(l_src))))) * (pow_d_(&s.err, ((1.0) - (s.k_wop_rec_rate_mth)), (<double>(t)))))
        else:
            l_entrants = 0.0
    return ((((l_prev) * (((1.0) - (s.k_wop_rec_rate_mth))))) + (l_entrants))

cdef inline double phase_pols_payer(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return ((s.v_pols_if) * (((1.0) - (s.v_wop_waived_frac))))

cdef inline double phase_premiums(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((cached_premium_pp(b, nd, s, t)) * (s.v_pols_payer))

cdef inline double phase_fib_streams(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or (not (s.k_is_fib))):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return ((s.k_fib_streams_init) * (s.k_pols_if_init))
    return ((h_fib_streams(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (((((1.0) - (s.k_fib_commute_rate))) * (h_pols_death(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))

cdef inline double phase_lapse_cum(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return s.k_lapse_cum_init
    return ((h_lapse_cum(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (((((h_cohort_frac(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) * (((1.0) - (h_mort_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))) * (h_lapse_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))

cdef inline double phase_sel_lapse_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) + (((0.0) * (max_d(0.0, ((s.v_lapse_cum) - (0.2)))))))

cdef inline double phase_mort_rate_life_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_q = 0
    l_q = cached_mort_rate_base_1(b, nd, s, t)
    if s.k_is_select_basis:
        l_q = ((((l_q) * (cached_select_factor(b, nd, s, t)))) * (0.75))
    return min_d(((l_q) * (s.v_sel_lapse_factor)), 1.0)

cdef inline double conditional_mort_rate_life_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_mort_rate_life_1:
        s.v_mort_rate_life_1 = phase_mort_rate_life_1(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_mort_rate_life_1 = True
    return s.v_mort_rate_life_1

cdef inline double phase_mort_rate_life_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_q = 0
    l_q = cached_mort_rate_base_2(b, nd, s, t)
    if s.k_is_select_basis:
        l_q = ((((l_q) * (cached_select_factor(b, nd, s, t)))) * (0.75))
    return min_d(((l_q) * (s.v_sel_lapse_factor)), 1.0)

cdef inline double conditional_mort_rate_life_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_mort_rate_life_2:
        s.v_mort_rate_life_2 = phase_mort_rate_life_2(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_mort_rate_life_2 = True
    return s.v_mort_rate_life_2

cdef inline double phase_mort_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_q1 = 0
    cdef double l_q2 = 0
    l_q1 = conditional_mort_rate_life_1(b, nd, s, t + (0))
    if (not (s.k_is_joint)):
        return l_q1
    l_q2 = conditional_mort_rate_life_2(b, nd, s, t + (0))
    return ((1.0) - (((((1.0) - (l_q1))) * (((1.0) - (l_q2))))))

cdef inline double phase_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (s.v_mort_rate)), 0.08333333333333333)))

cdef inline double phase_pols_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((s.v_pols_if) * (s.v_mort_rate_mth)) if s.v_is_active else 0.0)

cdef inline double phase_claim_expenses(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((250.0) * (s.v_pols_death))

cdef inline double phase_comm_clawback(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return 0.0

cdef inline double phase_commissions(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_init = 0
    cdef double l_renew = 0
    l_init = ((s.k_comm_init_pp) * (s.v_pols_new_biz))
    l_renew = (((0.025) * (s.v_premiums)) if ((s.v_duration_mth) >= (<i64>12)) else 0.0)
    return ((((l_init) + (l_renew))) - (s.v_comm_clawback))

cdef inline double phase_expenses(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((150.0) * (s.v_pols_new_biz))) + (((((2.5) * (cached_inflation_factor(b, nd, s, t)))) * (s.v_pols_if))))

cdef inline double phase_claims_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.k_is_fib:
        return ((((s.k_fib_commute_rate) * (cached_benefit_pp(b, nd, s, t)))) * (s.v_pols_death))
    return ((cached_benefit_pp(b, nd, s, t)) * (s.v_pols_death))

cdef inline double phase_claims_FIB(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.k_is_fib)):
        return 0.0
    return ((s.k_fib_income) * (((((((1.0) - (s.k_fib_commute_rate))) * (s.v_pols_death))) + (s.v_fib_streams))))

cdef inline double phase_claims_ALL(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((((0.0) + (s.v_claims_DEATH))) + (s.v_claims_FIB))) + (s.v_claims_LAPSE))

cdef inline double phase_net_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((((((s.v_premiums) - (s.v_claims_ALL))) - (s.v_claim_expenses))) - (s.v_expenses))) - (s.v_commissions))

cdef inline i64 phase_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, s.v_duration_mth, <i64>12)

cdef inline i64 phase_policy_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.v_duration) + <u64>(<i64>1)))

cdef inline double phase_lapse_rate_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_y = 0
    if (not (s.v_is_active)):
        return 0.0
    l_y = min_i(s.v_policy_year, b.v_lapse_last_year)
    return b.v_lapse_table_array[1 * ix_(&s.err, l_y, 7)]

cdef inline double phase_rebroke_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return min_d(2.0, max_d(1.0, 1.0))

cdef inline double phase_lapse_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return min_d(1.0, ((s.v_lapse_rate_base) * (s.v_rebroke_factor)))

cdef inline double phase_lapse_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (s.v_lapse_rate)), 0.08333333333333333)))

cdef inline double phase_cohort_frac(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return divc_d_(&s.err, ((1.0) - (s.k_lapse_cum_init)), ((1.0) + (s.k_fib_cum_init)))
    return ((((h_cohort_frac(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) * (((1.0) - (h_mort_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))) * (((1.0) - (h_lapse_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))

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
            s.cell_error = 3
        return 0
    return l_factor

cdef inline double cached_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_inflation_factor != t:
        s.value_inflation_factor = call_pure_inflation_factor(b, nd, s, t)
        s.time_inflation_factor = t
    return s.value_inflation_factor

cdef inline i64 call_pure_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline bint call_pure_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (call_pure_duration_mth(b, nd, s, t))) and ((call_pure_duration_mth(b, nd, s, t)) < (s.k_term_mths)))

cdef inline double call_pure_fib_commute_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (call_pure_is_active(b, nd, s, t))) or (not (s.k_is_fib))):
        return 0.0
    return ((s.k_fib_income) * (call_keyed_annuity_certain_factor(b, nd, s, t, (<i64>(<u64>(s.k_term_mths) - <u64>(call_pure_duration_mth(b, nd, s, t)))))))

cdef inline double cached_fib_commute_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_fib_commute_pp != t:
        s.value_fib_commute_pp = call_pure_fib_commute_pp(b, nd, s, t)
        s.time_fib_commute_pp = t
    return s.value_fib_commute_pp

cdef inline i64 call_pure_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, call_pure_duration_mth(b, nd, s, t), <i64>12)

cdef inline i64 call_pure_age_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(call_keyed_age_at_entry(b, nd, s, t, <i64>1)) + <u64>(call_pure_duration(b, nd, s, t))))

cdef inline i64 cached_age_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_age_1 != t:
        s.value_age_1 = call_pure_age_1(b, nd, s, t)
        s.time_age_1 = t
    return s.value_age_1

cdef inline double call_pure_idx_prem_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_factor = 0
    cdef i64 l_n = 0
    cdef double l_step = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    if (not (lazy_constant_indexation(b, nd, s, 0))):
        return 1.0
    l_step = ((1.0) + (min_d(((1.5) * (s.k_idx_increase)), 0.15)))
    l_n = (<i64>(<u64>(call_pure_duration(b, nd, s, t)) - <u64>(floordiv_i_(&s.err, max_i((<i64>(<u64>(s.k_duration_mth_init) - <u64>(<i64>1))), <i64>0), <i64>12))))
    l_factor = pow_d_(&s.err, l_step, (<double>(l_n)))
    if (((((l_factor) - (l_factor))) != (0.0)) and ((((l_step) - (l_step))) == (0.0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 4
        return 0
    return ((s.k_idx_prem_factor_init) * (l_factor))

cdef inline double cached_idx_prem_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_idx_prem_factor != t:
        s.value_idx_prem_factor = call_pure_idx_prem_factor(b, nd, s, t)
        s.time_idx_prem_factor = t
    return s.value_idx_prem_factor

cdef inline double call_pure_idx_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_factor = 0
    cdef i64 l_n = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    if (not (lazy_constant_indexation(b, nd, s, 0))):
        return 1.0
    l_base = ((1.0) + (s.k_idx_increase))
    l_n = (<i64>(<u64>(call_pure_duration(b, nd, s, t)) - <u64>(floordiv_i_(&s.err, max_i((<i64>(<u64>(s.k_duration_mth_init) - <u64>(<i64>1))), <i64>0), <i64>12))))
    l_factor = pow_d_(&s.err, l_base, (<double>(l_n)))
    if (((((l_factor) - (l_factor))) != (0.0)) and ((((l_base) - (l_base))) == (0.0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 5
        return 0
    return ((s.k_idx_factor_init) * (l_factor))

cdef inline double cached_idx_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_idx_factor != t:
        s.value_idx_factor = call_pure_idx_factor(b, nd, s, t)
        s.time_idx_factor = t
    return s.value_idx_factor

cdef inline i64 call_pure_age_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(call_keyed_age_at_entry(b, nd, s, t, <i64>2)) + <u64>(call_pure_duration(b, nd, s, t))))

cdef inline i64 cached_age_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_age_2 != t:
        s.value_age_2 = call_pure_age_2(b, nd, s, t)
        s.time_age_2 = t
    return s.value_age_2

cdef inline double call_pure_select_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    l_d = min_i(call_pure_duration(b, nd, s, t), <i64>5)
    if (((l_d) < (<i64>0)) or ((l_d) > (b.v_select_last_duration))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 6
        return 0
    return b.v_select_factor_array[1 * ix_(&s.err, l_d, 6)]

cdef inline double cached_select_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_select_factor != t:
        s.value_select_factor = call_pure_select_factor(b, nd, s, t)
        s.time_select_factor = t
    return s.value_select_factor

cdef inline double call_pure_mort_rate_base_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_a = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    l_a = cached_age_2(b, nd, s, t)
    if (((l_a) < (b.v_mort_age_first)) or ((l_a) > (b.v_mort_age_last))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 7
        return 0
    return b.v_mort_table_array[1 * ix_(&s.err, call_keyed_mort_group(b, nd, s, t, <i64>2), 4) + 1 * 4 * ix_(&s.err, l_a, 101)]

cdef inline double cached_mort_rate_base_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_base_2 != t:
        s.value_mort_rate_base_2 = call_pure_mort_rate_base_2(b, nd, s, t)
        s.time_mort_rate_base_2 = t
    return s.value_mort_rate_base_2

cdef inline double call_pure_mort_rate_base_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_a = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    l_a = cached_age_1(b, nd, s, t)
    if (((l_a) < (b.v_mort_age_first)) or ((l_a) > (b.v_mort_age_last))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 8
        return 0
    return b.v_mort_table_array[1 * ix_(&s.err, call_keyed_mort_group(b, nd, s, t, <i64>1), 4) + 1 * 4 * ix_(&s.err, l_a, 101)]

cdef inline double cached_mort_rate_base_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_base_1 != t:
        s.value_mort_rate_base_1 = call_pure_mort_rate_base_1(b, nd, s, t)
        s.time_mort_rate_base_1 = t
    return s.value_mort_rate_base_1

cdef inline double call_pure_benefit_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    if s.k_is_level:
        return ((s.k_sum_assured) * (cached_idx_factor(b, nd, s, t)))
    if s.k_is_decreasing:
        return call_keyed_benefit_sched(b, nd, s, t, call_pure_duration_mth(b, nd, s, t))
    return cached_fib_commute_pp(b, nd, s, t)

cdef inline double cached_benefit_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_benefit_pp != t:
        s.value_benefit_pp = call_pure_benefit_pp(b, nd, s, t)
        s.time_benefit_pp = t
    return s.value_benefit_pp

cdef inline double call_pure_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_p = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    if ((s.k_prem_cycle) == (<i64>12)):
        l_p = (((12.0) * (s.k_premium_mth_pp)) if ((mod_i_(&s.err, call_pure_duration_mth(b, nd, s, t), <i64>12)) == (<i64>0)) else 0.0)
    else:
        l_p = s.k_premium_mth_pp
    l_p = ((l_p) * (cached_idx_prem_factor(b, nd, s, t)))
    return (((l_p) * (1.05)) if s.k_wop else l_p)

cdef inline double cached_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_premium_pp != t:
        s.value_premium_pp = call_pure_premium_pp(b, nd, s, t)
        s.time_premium_pp = t
    return s.value_premium_pp

cdef inline i64 call_keyed_age_at_entry(Book *b, i64 nd, State *s, i64 t, i64 p_life) noexcept nogil:
    if ((p_life) == (<i64>1)):
        return b.v_age_at_entry[nd]
    if (((p_life) == (<i64>2)) and s.k_is_joint):
        return b.v_joint_age[nd]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 9
    return 0

cdef inline i64 call_keyed_mort_group(Book *b, i64 nd, State *s, i64 t, i64 p_life) noexcept nogil:
    if ((p_life) == (<i64>1)):
        return b.v_mort_group[nd]
    if (((p_life) == (<i64>2)) and s.k_is_joint):
        return b.v_joint_mort_group[nd]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 10
    return 0

cdef inline double call_keyed_benefit_sched(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef double l_grown = 0
    cdef double l_jm = 0
    cdef i64 l_n_m = 0
    l_n_m = s.k_term_mths
    l_jm = s.k_sched_rate_mth
    if ((l_jm) == (0.0)):
        return divc_d_(&s.err, ((s.k_sum_assured) * ((<double>((<i64>(<u64>(l_n_m) - <u64>(p_k))))))), (<double>(l_n_m)))
    l_grown = pow_d_(&s.err, ((1.0) + (l_jm)), (<double>(l_n_m)))
    if (((((l_grown) - (l_grown))) != (0.0)) and ((((l_jm) - (l_jm))) == (0.0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 11
        return 0
    return divc_d_(&s.err, ((s.k_sum_assured) * (((l_grown) - (pow_d_(&s.err, ((1.0) + (l_jm)), (<double>(p_k))))))), ((l_grown) - (1.0)))

cdef inline double call_keyed_annuity_certain_factor(Book *b, i64 nd, State *s, i64 t, i64 p_m) noexcept nogil:
    cdef double l_base = 0
    cdef double l_j_m = 0
    cdef double l_v = 0
    if ((p_m) <= (<i64>0)):
        return 0.0
    l_base = 1.03
    l_j_m = ((pow_d_(&s.err, l_base, 0.08333333333333333)) - (1.0))
    if ((l_j_m) == (0.0)):
        return (<double>(p_m))
    l_v = pow_d_(&s.err, l_base, (((<double>((<i64>(0 - <u64>(p_m)))))) / (12.0)))
    if (((((l_v) - (l_v))) != (0.0)) and ((((l_base) - (l_base))) == (0.0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 12
        return 0
    return divc_d_(&s.err, ((1.0) - (l_v)), l_j_m)

cdef inline double call_keyed_wop_deferred_init(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    lazy_constant_proj_len(b, nd, s, 0)
    if (((p_k) < (<i64>1)) or ((p_k) > (b.v_wop_pipeline_last[nd]))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 13
        return 0
    return b.v_wop_deferred_init[nd + b.nrows * ix_(&s.err, p_k, 7)]

cdef inline void initialize(Book *b, i64 nd, State *s, i64 horizon) noexcept nogil:
    s.err = 0
    s.cell_error = 0
    s.time_inflation_factor = -1
    s.time_fib_commute_pp = -1
    s.time_age_1 = -1
    s.time_idx_prem_factor = -1
    s.time_idx_factor = -1
    s.time_age_2 = -1
    s.time_select_factor = -1
    s.time_mort_rate_base_2 = -1
    s.time_mort_rate_base_1 = -1
    s.time_benefit_pp = -1
    s.time_premium_pp = -1
    s.ready_proj_len = False
    s.ready_indexation = False
    s.k_duration_mth_init = constant_duration_mth_init(b, nd, s, 0)
    s.k_t_entry = constant_t_entry(b, nd, s, 0)
    s.k_comm_init_pp_init = constant_comm_init_pp_init(b, nd, s, 0)
    s.k_premium_mth_pp = constant_premium_mth_pp(b, nd, s, 0)
    s.k_wop = constant_wop(b, nd, s, 0)
    s.k_comm_init_pp = constant_comm_init_pp(b, nd, s, 0)
    s.k_is_fib = constant_is_fib(b, nd, s, 0)
    s.k_policy_term = constant_policy_term(b, nd, s, 0)
    s.k_term_mths = constant_term_mths(b, nd, s, 0)
    s.k_wop_waived_frac_init = constant_wop_waived_frac_init(b, nd, s, 0)
    s.k_is_joint = constant_is_joint(b, nd, s, 0)
    s.k_policy_count = constant_policy_count(b, nd, s, 0)
    s.k_pols_if_init = constant_pols_if_init(b, nd, s, 0)
    s.k_fib_streams_init = constant_fib_streams_init(b, nd, s, 0)
    s.k_prem_cycle = constant_prem_cycle(b, nd, s, 0)
    s.k_fib_cum_init = constant_fib_cum_init(b, nd, s, 0)
    s.k_sched_rate = constant_sched_rate(b, nd, s, 0)
    s.k_sched_rate_mth = constant_sched_rate_mth(b, nd, s, 0)
    s.k_idx_increase = constant_idx_increase(b, nd, s, 0)
    s.k_wop_rec_rate_mth = constant_wop_rec_rate_mth(b, nd, s, 0)
    s.k_is_decreasing = constant_is_decreasing(b, nd, s, 0)
    s.k_is_level = constant_is_level(b, nd, s, 0)
    s.k_wop_inc_rate_mth = constant_wop_inc_rate_mth(b, nd, s, 0)
    s.k_fib_commute_rate = constant_fib_commute_rate(b, nd, s, 0)
    s.k_is_select_basis = constant_is_select_basis(b, nd, s, 0)
    s.k_idx_prem_factor_init = constant_idx_prem_factor_init(b, nd, s, 0)
    s.k_lapse_cum_init = constant_lapse_cum_init(b, nd, s, 0)
    s.k_sum_assured = constant_sum_assured(b, nd, s, 0)
    s.k_fib_income = constant_fib_income(b, nd, s, 0)
    s.k_idx_factor_init = constant_idx_factor_init(b, nd, s, 0)
    s.length = lazy_constant_proj_len(b, nd, s, 0)
    if not 0 <= s.length <= horizon:
        s.err |= 32


cdef inline void report_boundary(State *s, i64 tick, i64 horizon, double *out) noexcept nogil:
    if 0 <= tick - 0 < s.length:
        out[0 * horizon + tick - 0] += s.v_pols_if
    if 0 <= tick - 0 < s.length:
        out[1 * horizon + tick - 0] += s.v_premiums
    if 0 <= tick - 0 < s.length:
        out[2 * horizon + tick - 0] += s.v_claims_DEATH
    if 0 <= tick - 0 < s.length:
        out[3 * horizon + tick - 0] += s.v_claims_FIB
    if 0 <= tick - 0 < s.length:
        out[4 * horizon + tick - 0] += s.v_claims_LAPSE
    if 0 <= tick - 0 < s.length:
        out[5 * horizon + tick - 0] += s.v_claim_expenses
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

cdef void project(Book *b, State *s, i64 nd, i64 horizon, double *out,
                  i64 *decisions) noexcept nogil:
    cdef i64 t, _mx_loop_N, _mx_loop_c0
    initialize(b, nd, s, horizon)
    if s.err:
        return
    _mx_loop_N = s.length
    for _mx_loop_c0 in range(0, _mx_loop_N, 1):
        s.done_mort_rate_life_1 = False
        s.done_mort_rate_life_2 = False
        t = _mx_loop_c0
        s.v_claims_LAPSE = phase_claims_LAPSE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_duration_mth = phase_duration_mth(b, nd, s, t)
        t = _mx_loop_c0
        s.v_is_active = phase_is_active(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wop_active_frac = phase_wop_active_frac(b, nd, s, t)
        s.r_wop_active_frac[t & 7] = s.v_wop_active_frac
        t = _mx_loop_c0
        s.v_pols_new_biz = phase_pols_new_biz(b, nd, s, t)
        s.r_pols_new_biz[t & 1] = s.v_pols_new_biz
        t = _mx_loop_c0
        s.v_pols_if_at_BEF_NB = phase_pols_if_at_BEF_NB(b, nd, s, t)
        s.r_pols_if_at_BEF_NB[t & 1] = s.v_pols_if_at_BEF_NB
        t = _mx_loop_c0
        s.v_pols_if_at_BEF_DECR = phase_pols_if_at_BEF_DECR(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_if = phase_pols_if(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wop_waived_frac = phase_wop_waived_frac(b, nd, s, t)
        s.r_wop_waived_frac[t & 1] = s.v_wop_waived_frac
        t = _mx_loop_c0
        s.v_pols_payer = phase_pols_payer(b, nd, s, t)
        t = _mx_loop_c0
        s.v_premiums = phase_premiums(b, nd, s, t)
        t = _mx_loop_c0
        s.v_fib_streams = phase_fib_streams(b, nd, s, t)
        s.r_fib_streams[t & 1] = s.v_fib_streams
        t = _mx_loop_c0
        s.v_lapse_cum = phase_lapse_cum(b, nd, s, t)
        s.r_lapse_cum[t & 1] = s.v_lapse_cum
        t = _mx_loop_c0
        s.v_sel_lapse_factor = phase_sel_lapse_factor(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mort_rate = phase_mort_rate(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mort_rate_mth = phase_mort_rate_mth(b, nd, s, t)
        s.r_mort_rate_mth[t & 1] = s.v_mort_rate_mth
        t = _mx_loop_c0
        s.v_pols_death = phase_pols_death(b, nd, s, t)
        s.r_pols_death[t & 1] = s.v_pols_death
        t = _mx_loop_c0
        s.v_claim_expenses = phase_claim_expenses(b, nd, s, t)
        t = _mx_loop_c0
        s.v_comm_clawback = phase_comm_clawback(b, nd, s, t)
        t = _mx_loop_c0
        s.v_commissions = phase_commissions(b, nd, s, t)
        t = _mx_loop_c0
        s.v_expenses = phase_expenses(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_DEATH = phase_claims_DEATH(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_FIB = phase_claims_FIB(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_ALL = phase_claims_ALL(b, nd, s, t)
        t = _mx_loop_c0
        s.v_net_cf = phase_net_cf(b, nd, s, t)
        t = _mx_loop_c0
        s.v_duration = phase_duration(b, nd, s, t)
        t = _mx_loop_c0
        s.v_policy_year = phase_policy_year(b, nd, s, t)
        t = _mx_loop_c0
        s.v_lapse_rate_base = phase_lapse_rate_base(b, nd, s, t)
        t = _mx_loop_c0
        s.v_rebroke_factor = phase_rebroke_factor(b, nd, s, t)
        t = _mx_loop_c0
        s.v_lapse_rate = phase_lapse_rate(b, nd, s, t)
        t = _mx_loop_c0
        s.v_lapse_rate_mth = phase_lapse_rate_mth(b, nd, s, t)
        s.r_lapse_rate_mth[t & 1] = s.v_lapse_rate_mth
        t = _mx_loop_c0
        s.v_cohort_frac = phase_cohort_frac(b, nd, s, t)
        s.r_cohort_frac[t & 1] = s.v_cohort_frac
        report_boundary(s, _mx_loop_c0, horizon, out)
        if decisions != NULL:
            decisions_boundary(s, _mx_loop_c0, horizon, decisions)

ctypedef void (*ProjectionFn)(Book *, State *, i64, i64, double *, i64 *) noexcept nogil
cdef volatile ProjectionFn run_projection = project

QUANTITIES = ('pols_if', 'premiums', 'claims_death', 'claims_fib', 'claims_lapse', 'claim_expenses', 'expenses', 'commissions', 'net_cf')
DECISIONS = ('duration_mth', 'is_active', 'duration', 'policy_year')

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
        if self.space.FIB != 1:
            raise ValueError("Scheduled reference FIB has changed")
        if self.space.LAPSE != 2:
            raise ValueError("Scheduled reference LAPSE has changed")
        if self.space.ALL != 3:
            raise ValueError("Scheduled reference ALL has changed")
        if self.space.issue_age_min != 18:
            raise ValueError("Scheduled reference issue_age_min has changed")
        if self.space.policy_term_max != 50:
            raise ValueError("Scheduled reference policy_term_max has changed")
        if self.space.policy_term_max_fib != 40:
            raise ValueError("Scheduled reference policy_term_max_fib has changed")
        if self.space.expiry_age_max != 90:
            raise ValueError("Scheduled reference expiry_age_max has changed")
        if self.space.expiry_age_max_fib != 70:
            raise ValueError("Scheduled reference expiry_age_max_fib has changed")
        if self.space.select_period != 5:
            raise ValueError("Scheduled reference select_period has changed")
        if float(self.space.mort_scale).hex() != '0x1.8000000000000p-1':
            raise ValueError("Scheduled reference mort_scale has changed")
        if float(self.space.sel_lapse_lambda).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference sel_lapse_lambda has changed")
        if float(self.space.sel_lapse_ref).hex() != '0x1.999999999999ap-3':
            raise ValueError("Scheduled reference sel_lapse_ref has changed")
        if float(self.space.premium_market_ratio).hex() != '0x1.0000000000000p+0':
            raise ValueError("Scheduled reference premium_market_ratio has changed")
        if float(self.space.rebroke_cap).hex() != '0x1.0000000000000p+1':
            raise ValueError("Scheduled reference rebroke_cap has changed")
        if float(self.space.rpi_rate).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference rpi_rate has changed")
        if float(self.space.idx_cover_cap).hex() != '0x1.999999999999ap-4':
            raise ValueError("Scheduled reference idx_cover_cap has changed")
        if float(self.space.idx_prem_mult).hex() != '0x1.8000000000000p+0':
            raise ValueError("Scheduled reference idx_prem_mult has changed")
        if float(self.space.idx_prem_cap).hex() != '0x1.3333333333333p-3':
            raise ValueError("Scheduled reference idx_prem_cap has changed")
        if float(self.space.idx_accept_rate).hex() != '0x1.0000000000000p+0':
            raise ValueError("Scheduled reference idx_accept_rate has changed")
        if float(self.space.expense_acq).hex() != '0x1.2c00000000000p+7':
            raise ValueError("Scheduled reference expense_acq has changed")
        if float(self.space.expense_maint).hex() != '0x1.e000000000000p+4':
            raise ValueError("Scheduled reference expense_maint has changed")
        if float(self.space.expense_claim).hex() != '0x1.f400000000000p+7':
            raise ValueError("Scheduled reference expense_claim has changed")
        if float(self.space.inflation_rate).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference inflation_rate has changed")
        if float(self.space.comm_init_rate).hex() != '0x1.8000000000000p+0':
            raise ValueError("Scheduled reference comm_init_rate has changed")
        if float(self.space.comm_renewal_rate).hex() != '0x1.999999999999ap-6':
            raise ValueError("Scheduled reference comm_renewal_rate has changed")
        if self.space.clawback_mths != 0:
            raise ValueError("Scheduled reference clawback_mths has changed")
        if float(self.space.fib_commute_disc_rate).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference fib_commute_disc_rate has changed")
        if float(self.space.wop_inc_rate).hex() != '0x1.0624dd2f1a9fcp-8':
            raise ValueError("Scheduled reference wop_inc_rate has changed")
        if float(self.space.wop_rec_rate).hex() != '0x1.6666666666666p-2':
            raise ValueError("Scheduled reference wop_rec_rate has changed")
        if self.space.wop_defer_mths != 6:
            raise ValueError("Scheduled reference wop_defer_mths has changed")
        if float(self.space.wop_prem_loading).hex() != '0x1.999999999999ap-5':
            raise ValueError("Scheduled reference wop_prem_loading has changed")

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
        array = np.require(self.data.age_at_entry(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for age_at_entry")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_age_at_entry = <const i64 *>&storage[0]
        array = np.require(self.data.comm_init_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for comm_init_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_comm_init_pp_init = <const double *>&storage[0]
        array = np.require(self.data.duration_mth(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for duration_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_duration_mth = <const i64 *>&storage[0]
        array = np.require(self.data.fib_commute_rate(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for fib_commute_rate")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_fib_commute_rate = <const double *>&storage[0]
        array = np.require(self.data.fib_cum_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for fib_cum_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_fib_cum_init = <const double *>&storage[0]
        array = np.require(self.data.fib_income(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for fib_income")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_fib_income = <const double *>&storage[0]
        array = np.require(self.data.fib_streams_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for fib_streams_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_fib_streams_init = <const double *>&storage[0]
        array = np.require(self.data.idx_factor_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for idx_factor_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_idx_factor_init = <const double *>&storage[0]
        array = np.require(self.data.idx_prem_factor_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for idx_prem_factor_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_idx_prem_factor_init = <const double *>&storage[0]
        array = np.require(self.data.indexation(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for indexation")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_indexation = <const i64 *>&storage[0]
        array = np.require(self.data.is_decreasing(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_decreasing")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_decreasing = <const i64 *>&storage[0]
        array = np.require(self.data.is_fib(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_fib")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_fib = <const i64 *>&storage[0]
        array = np.require(self.data.is_level(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_level")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_level = <const i64 *>&storage[0]
        array = np.require(self.data.is_select_basis(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_select_basis")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_select_basis = <const i64 *>&storage[0]
        array = np.require(self.data.joint_age(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for joint_age")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_joint_age = <const i64 *>&storage[0]
        array = np.require(self.data.joint_first_death(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for joint_first_death")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_joint_first_death = <const i64 *>&storage[0]
        array = np.require(self.data.joint_mort_group(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for joint_mort_group")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_joint_mort_group = <const i64 *>&storage[0]
        array = np.require(self.data.lapse_cum_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for lapse_cum_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_lapse_cum_init = <const double *>&storage[0]
        self.book.v_lapse_last_year = self.data.lapse_last_year()
        array = np.require(self.data.lapse_table_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (7,):
            raise ValueError("Invalid table shape for lapse_table_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_lapse_table_array = <const double *>&storage[0]
        self.book.v_mort_age_first = self.data.mort_age_first()
        self.book.v_mort_age_last = self.data.mort_age_last()
        array = np.require(self.data.mort_group(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for mort_group")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_group = <const i64 *>&storage[0]
        array = np.require(self.data.mort_table_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (4, 101):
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
        array = np.require(self.data.prem_cycle(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for prem_cycle")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_prem_cycle = <const i64 *>&storage[0]
        array = np.require(self.data.premium_mth(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for premium_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium_mth = <const double *>&storage[0]
        array = np.require(self.data.sched_rate(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for sched_rate")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_sched_rate = <const double *>&storage[0]
        array = np.require(self.data.select_factor_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (6,):
            raise ValueError("Invalid table shape for select_factor_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_select_factor_array = <const double *>&storage[0]
        self.book.v_select_last_duration = self.data.select_last_duration()
        array = np.require(self.data.sum_assured(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for sum_assured")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_sum_assured = <const double *>&storage[0]
        array = np.require(self.data.wop(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for wop")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wop = <const i64 *>&storage[0]
        array = np.require(self.data.wop_deferred_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, 7, ):
            raise ValueError("Invalid table shape for wop_deferred_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wop_deferred_init = <const double *>&storage[0]
        array = np.require(self.data.wop_pipeline_count(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for wop_pipeline_count")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wop_pipeline_count = <const i64 *>&storage[0]
        array = np.require(self.data.wop_pipeline_last(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for wop_pipeline_last")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wop_pipeline_last = <const i64 *>&storage[0]
        array = np.require(self.data.wop_waived_frac_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for wop_waived_frac_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wop_waived_frac_init = <const double *>&storage[0]
        self.ready = True

    def totals(self, i64 count):
        cdef State state
        cdef i64 item
        self.check_ready()
        if count < 0:
            raise ValueError("Negative policy count")
        out = np.zeros((9, 300), dtype=np.float64)
        cdef double[:, ::1] view = out
        for item in range(count):
            run_projection(&self.book, &state, item % self.book.nrows, 300, &view[0, 0], NULL)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        return out

    def shipped(self, bint include_decisions=False):
        cdef State state
        cdef i64 item
        cdef i64 *trace = NULL
        cdef i64[:, :, ::1] discrete
        self.check_ready()
        out = np.zeros((self.book.nrows, 9, 300), dtype=np.float64)
        cdef double[:, :, ::1] view = out
        if include_decisions:
            decisions = np.zeros((self.book.nrows, 4, 300), dtype=np.int64)
            discrete = decisions
        for item in range(self.book.nrows):
            if include_decisions and 4:
                trace = &discrete[item, 0, 0]
            run_projection(&self.book, &state, item, 300, &view[item, 0, 0], trace)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        if include_decisions:
            return out, decisions
        return out
