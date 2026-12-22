# cython: language_level=3, cdivision=True, boundscheck=False, wraparound=False
# distutils: language = c++
import numpy as np
from SPIA_US_SEC_nomx_cy._mx_classes cimport _c_Projection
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
    const double * v_annual_income
    const i64 * v_annual_income_ok
    const i64 * v_annuity_year
    const i64 * v_annuity_year_ok
    const i64 * v_certain_months
    const i64 * v_certain_months_ok
    const double * v_cmt10_shift_init
    const double * v_cola_rate
    const i64 * v_cola_rate_ok
    const i64 * v_commutation_enabled
    const double * v_commute_frac_cum_init
    const i64 * v_death_mth_1
    const i64 * v_death_mth_1_ok
    const i64 * v_death_mth_2
    const i64 * v_death_mth_2_ok
    const i64 * v_duration_mth
    const i64 * v_duration_mth_ok
    const i64 * v_frequency
    const i64 * v_frequency_ok
    const i64 * v_has_form
    const i64 * v_has_mort_basis
    const i64 * v_has_reduction_trigger
    const i64 * v_has_timing
    const i64 * v_improvement_age_first
    const i64 * v_improvement_age_last
    const double * v_improvement_array
    const i64 * v_improvement_schedule_1
    const i64 * v_improvement_schedule_2
    const i64 * v_is_arrears
    const i64 * v_is_cash_refund
    const i64 * v_is_certain_only
    const i64 * v_is_installment_refund
    const i64 * v_is_joint
    const i64 * v_is_period_certain
    const i64 * v_is_scenario
    const i64 * v_is_trigger_either
    const i64 * v_issue_state_excludes_withdrawal
    const i64 * v_joint_age
    const i64 * v_joint_age_ok
    const double * v_lives_if_init_1
    const double * v_lives_if_init_2
    const i64 * v_mort_age_first
    const i64 * v_mort_age_last
    const i64 * v_mort_schedule_1
    const i64 * v_mort_schedule_2
    const double * v_mort_table_array
    const i64 * v_point_id
    const double * v_policy_count
    const double * v_premium
    const i64 * v_premium_ok
    const i64 * v_primary_age
    const i64 * v_primary_age_ok
    const double * v_rating_factor
    const i64 * v_rating_factor_ok
    const double * v_surr_charge_rate_array
    i64 v_surr_charge_year_first
    i64 v_surr_charge_year_last
    const double * v_survivor_pct
    const i64 * v_survivor_pct_ok

from libc.math cimport erf, exp, log, sqrt
from libc.string cimport memset

cdef struct State:
    i64 length, err, cell_error
    double k_premium_pp
    bint ready_premium_pp
    double k_policy_count
    i64 k_duration_mth_init
    bint ready_duration_mth_init
    double k_pols_if_init
    bint ready_pols_if_init
    bint k_is_period_certain
    bint ready_is_period_certain
    bint k_is_certain_only
    bint ready_is_certain_only
    bint k_is_cash_refund
    bint ready_is_cash_refund
    bint k_is_installment_refund
    bint ready_is_installment_refund
    bint k_is_joint
    double k_survivor_pct
    bint ready_survivor_pct
    bint k_is_trigger_either
    bint ready_is_trigger_either
    i64 k_certain_mths
    bint ready_certain_mths
    i64 k_payment_freq
    bint ready_payment_freq
    bint k_is_arrears
    bint ready_is_arrears
    double k_cola_rate
    bint ready_cola_rate
    double k_annual_income_first
    bint ready_annual_income_first
    bint k_commutation_enabled
    bint k_issue_state_excludes_withdrawal
    double k_rating_factor
    bint ready_rating_factor
    i64 k_annuity_year
    bint ready_annuity_year
    bint k_is_scenario
    bint ready_is_scenario
    double k_commute_frac_cum_init
    double k_cmt10_shift_init
    i64 k_t_entry
    bint ready_t_entry
    i64 k_horizon_mths
    i64 k_certain_mths_refund
    bint ready_certain_mths_refund
    i64 k_certain_mths_eff
    bint ready_certain_mths_eff
    i64 k_stop_mth
    bint ready_stop_mth
    i64 k_proj_len
    bint ready_proj_len
    bint k_is_disc_compound
    double v_lives_if_1
    double r_lives_if_1[2]
    double v_lives_if_2
    double r_lives_if_2[2]
    double v_lives_if_last
    double r_lives_if_last[2]
    double v_lives_death_last
    bint done_lives_death_last
    double v_payment_factor_life
    bint done_payment_factor_life
    double v_payment_factor
    bint done_payment_factor
    double v_pols_if
    double v_commute_frac_cum
    double r_commute_frac_cum[2]
    double v_commuted_value
    bint done_commuted_value
    double v_commuted_value_for_withdrawal
    double r_commuted_value_for_withdrawal[2]
    double v_commute_amount
    double r_commute_amount[2]
    double v_inflation_factor
    double r_inflation_factor[2]
    double v_annuity_pp_paid
    double r_annuity_pp_paid[2]
    double v_annuity_payments
    double v_claims
    double v_commutations
    double r_commutations[2]
    double v_expenses
    double v_liability_cf
    double v_net_cf
    i64 time_duration_mth
    i64 value_duration_mth
    i64 time_is_active
    bint value_is_active
    i64 time_duration
    i64 value_duration
    i64 time_policy_year
    i64 value_policy_year
    i64 time_calendar_year
    i64 value_calendar_year
    i64 time_age_1
    i64 value_age_1
    i64 time_age_2
    i64 value_age_2
    i64 time_is_payment_mth
    bint value_is_payment_mth
    i64 time_payment_surv_mth
    i64 value_payment_surv_mth
    i64 time_annuity_pp_sched
    double value_annuity_pp_sched
    i64 time_annuity_pp
    double value_annuity_pp
    i64 time_mort_rate_base_1
    double value_mort_rate_base_1
    i64 time_mort_rate_base_2
    double value_mort_rate_base_2
    i64 time_improvement_rate_1
    double value_improvement_rate_1
    i64 time_improvement_rate_2
    double value_improvement_rate_2
    i64 time_mort_rate_1
    double value_mort_rate_1
    i64 time_mort_rate_2
    double value_mort_rate_2
    i64 time_mort_rate_mth_1
    double value_mort_rate_mth_1
    i64 time_mort_rate_mth_2
    double value_mort_rate_mth_2
    i64 time_certain_floor
    double value_certain_floor
    i64 time_pols_if_at_BEF_DECR
    double value_pols_if_at_BEF_DECR
    i64 time_pols_if_at_BEF_NB
    double value_pols_if_at_BEF_NB
    i64 time_pols_new_biz
    double value_pols_new_biz
    i64 time_commute_elig
    bint value_commute_elig
    i64 time_commute_disc_rate
    double value_commute_disc_rate
    i64 time_claim_pp_REFUND
    double value_claim_pp_REFUND
    bint memo_valid_cum_annuity_pp[1442]
    double memo_value_cum_annuity_pp[1442]
    bint memo_valid_annuity_pp_sched_pm[1442]
    double memo_value_annuity_pp_sched_pm[1442]
    bint memo_valid_annual_income[122]
    double memo_value_annual_income[122]

cdef inline double h_lives_if_1(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_lives_if_1[month & 1]

cdef inline double h_lives_if_2(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_lives_if_2[month & 1]

cdef inline double h_lives_if_last(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_lives_if_last[month & 1]

cdef inline double h_commute_frac_cum(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_commute_frac_cum[month & 1]

cdef inline double h_commuted_value_for_withdrawal(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_commuted_value_for_withdrawal[month & 1]

cdef inline double h_commute_amount(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_commute_amount[month & 1]

cdef inline double h_inflation_factor(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_inflation_factor[month & 1]

cdef inline double h_annuity_pp_paid(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_annuity_pp_paid[month & 1]

cdef inline double h_commutations(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_commutations[month & 1]
cdef inline double constant_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_premium_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    return b.v_premium[nd]

cdef inline double lazy_constant_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_premium_pp:
        s.k_premium_pp = constant_premium_pp(b, nd, s, 0)
        s.ready_premium_pp = True
    return s.k_premium_pp

cdef inline double constant_policy_count(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_count[nd]

cdef inline i64 constant_duration_mth_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_duration_mth_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 2
        return 0
    return b.v_duration_mth[nd]

cdef inline i64 lazy_constant_duration_mth_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_duration_mth_init:
        s.k_duration_mth_init = constant_duration_mth_init(b, nd, s, 0)
        s.ready_duration_mth_init = True
    return s.k_duration_mth_init

cdef inline double constant_pols_if_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((lazy_constant_duration_mth_init(b, nd, s, 0)) > (<i64>0)) else 0.0)

cdef inline double lazy_constant_pols_if_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_pols_if_init:
        s.k_pols_if_init = constant_pols_if_init(b, nd, s, 0)
        s.ready_pols_if_init = True
    return s.k_pols_if_init

cdef inline bint constant_is_period_certain(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_form[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 3
        return 0
    return ((b.v_is_period_certain[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_period_certain(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_period_certain:
        s.k_is_period_certain = constant_is_period_certain(b, nd, s, 0)
        s.ready_is_period_certain = True
    return s.k_is_period_certain

cdef inline bint constant_is_certain_only(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_form[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 4
        return 0
    return ((b.v_is_certain_only[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_certain_only(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_certain_only:
        s.k_is_certain_only = constant_is_certain_only(b, nd, s, 0)
        s.ready_is_certain_only = True
    return s.k_is_certain_only

cdef inline bint constant_is_cash_refund(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_form[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 5
        return 0
    return ((b.v_is_cash_refund[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_cash_refund(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_cash_refund:
        s.k_is_cash_refund = constant_is_cash_refund(b, nd, s, 0)
        s.ready_is_cash_refund = True
    return s.k_is_cash_refund

cdef inline bint constant_is_installment_refund(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_form[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 6
        return 0
    return ((b.v_is_installment_refund[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_installment_refund(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_installment_refund:
        s.k_is_installment_refund = constant_is_installment_refund(b, nd, s, 0)
        s.ready_is_installment_refund = True
    return s.k_is_installment_refund

cdef inline bint constant_is_joint(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_joint[nd]) != (<i64>0))

cdef inline double constant_survivor_pct(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_survivor_pct_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 7
        return 0
    return b.v_survivor_pct[nd]

cdef inline double lazy_constant_survivor_pct(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_survivor_pct:
        s.k_survivor_pct = constant_survivor_pct(b, nd, s, 0)
        s.ready_survivor_pct = True
    return s.k_survivor_pct

cdef inline bint constant_is_trigger_either(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_reduction_trigger[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 8
        return 0
    return ((b.v_is_trigger_either[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_trigger_either(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_trigger_either:
        s.k_is_trigger_either = constant_is_trigger_either(b, nd, s, 0)
        s.ready_is_trigger_either = True
    return s.k_is_trigger_either

cdef inline i64 constant_certain_mths(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_certain_months_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 9
        return 0
    return b.v_certain_months[nd]

cdef inline i64 lazy_constant_certain_mths(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_certain_mths:
        s.k_certain_mths = constant_certain_mths(b, nd, s, 0)
        s.ready_certain_mths = True
    return s.k_certain_mths

cdef inline i64 constant_payment_freq(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_frequency_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 10
        return 0
    if (((b.v_frequency[nd]) == (<i64>12)) or ((b.v_frequency[nd]) == (<i64>4)) or ((b.v_frequency[nd]) == (<i64>2)) or ((b.v_frequency[nd]) == (<i64>1))):
        return b.v_frequency[nd]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 10
    return 0

cdef inline i64 lazy_constant_payment_freq(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_payment_freq:
        s.k_payment_freq = constant_payment_freq(b, nd, s, 0)
        s.ready_payment_freq = True
    return s.k_payment_freq

cdef inline bint constant_is_arrears(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_timing[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 11
        return 0
    return ((b.v_is_arrears[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_arrears(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_arrears:
        s.k_is_arrears = constant_is_arrears(b, nd, s, 0)
        s.ready_is_arrears = True
    return s.k_is_arrears

cdef inline double constant_cola_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_cola_rate_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 12
        return 0
    return b.v_cola_rate[nd]

cdef inline double lazy_constant_cola_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_cola_rate:
        s.k_cola_rate = constant_cola_rate(b, nd, s, 0)
        s.ready_cola_rate = True
    return s.k_cola_rate

cdef inline double constant_annual_income_first(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_annual_income_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 13
        return 0
    return b.v_annual_income[nd]

cdef inline double lazy_constant_annual_income_first(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_annual_income_first:
        s.k_annual_income_first = constant_annual_income_first(b, nd, s, 0)
        s.ready_annual_income_first = True
    return s.k_annual_income_first

cdef inline bint constant_commutation_enabled(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_commutation_enabled[nd]) != (<i64>0))

cdef inline bint constant_issue_state_excludes_withdrawal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_issue_state_excludes_withdrawal[nd]) != (<i64>0))

cdef inline double constant_rating_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_rating_factor_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 14
        return 0
    return b.v_rating_factor[nd]

cdef inline double lazy_constant_rating_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_rating_factor:
        s.k_rating_factor = constant_rating_factor(b, nd, s, 0)
        s.ready_rating_factor = True
    return s.k_rating_factor

cdef inline i64 constant_annuity_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_annuity_year_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 15
        return 0
    return b.v_annuity_year[nd]

cdef inline i64 lazy_constant_annuity_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_annuity_year:
        s.k_annuity_year = constant_annuity_year(b, nd, s, 0)
        s.ready_annuity_year = True
    return s.k_annuity_year

cdef inline bint constant_is_scenario(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_mort_basis[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 16
        return 0
    return ((b.v_is_scenario[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_scenario(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_scenario:
        s.k_is_scenario = constant_is_scenario(b, nd, s, 0)
        s.ready_is_scenario = True
    return s.k_is_scenario

cdef inline double constant_commute_frac_cum_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_commute_frac_cum_init[nd]

cdef inline double constant_cmt10_shift_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_cmt10_shift_init[nd]

cdef inline i64 constant_t_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_i(<i64>0, (<i64>(0 - <u64>(lazy_constant_duration_mth_init(b, nd, s, 0)))))

cdef inline i64 lazy_constant_t_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_t_entry:
        s.k_t_entry = constant_t_entry(b, nd, s, 0)
        s.ready_t_entry = True
    return s.k_t_entry

cdef inline i64 constant_horizon_mths(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_youngest = 0
    l_youngest = call_keyed_age_at_entry(b, nd, s, t, <i64>1)
    if (s.k_is_joint and ((call_keyed_age_at_entry(b, nd, s, t, <i64>2)) < (l_youngest))):
        l_youngest = call_keyed_age_at_entry(b, nd, s, t, <i64>2)
    return (<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(<i64>120) - <u64>(l_youngest))))))

cdef inline i64 constant_certain_mths_refund(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_k = 0
    cdef i64 l_last = 0
    cdef i64 l_step = 0
    l_step = floordiv_i_(&s.err, <i64>12, lazy_constant_payment_freq(b, nd, s, 0))
    l_last = s.k_horizon_mths
    l_k = (l_step if lazy_constant_is_arrears(b, nd, s, 0) else <i64>1)
    while ((l_k) <= (l_last)):
        if ((memo_call_keyed_cum_annuity_pp(b, nd, s, t, l_k)) >= (lazy_constant_premium_pp(b, nd, s, 0))):
            return l_k
        l_k = (<i64>(<u64>(l_k) + <u64>(l_step)))
    return l_last

cdef inline i64 lazy_constant_certain_mths_refund(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_certain_mths_refund:
        s.k_certain_mths_refund = constant_certain_mths_refund(b, nd, s, 0)
        s.ready_certain_mths_refund = True
    return s.k_certain_mths_refund

cdef inline i64 constant_certain_mths_eff(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if lazy_constant_is_period_certain(b, nd, s, 0):
        return lazy_constant_certain_mths(b, nd, s, 0)
    if lazy_constant_is_installment_refund(b, nd, s, 0):
        return lazy_constant_certain_mths_refund(b, nd, s, 0)
    return <i64>0

cdef inline i64 lazy_constant_certain_mths_eff(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_certain_mths_eff:
        s.k_certain_mths_eff = constant_certain_mths_eff(b, nd, s, 0)
        s.ready_certain_mths_eff = True
    return s.k_certain_mths_eff

cdef inline i64 constant_stop_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_i(s.k_horizon_mths, lazy_constant_certain_mths_eff(b, nd, s, 0))

cdef inline i64 lazy_constant_stop_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_stop_mth:
        s.k_stop_mth = constant_stop_mth(b, nd, s, 0)
        s.ready_stop_mth = True
    return s.k_stop_mth

cdef inline i64 constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef bint l_dead = 0
    cdef i64 l_n = 0
    cdef i64 l_n_eff = 0
    if ((call_keyed_age_at_entry(b, nd, s, t, <i64>1)) < (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 17
        return 0
    if (s.k_is_joint and ((call_keyed_age_at_entry(b, nd, s, t, <i64>2)) < (<i64>0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 17
        return 0
    if (lazy_constant_is_period_certain(b, nd, s, 0) and ((lazy_constant_certain_mths(b, nd, s, 0)) > (<i64>1440))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 17
        return 0
    l_n = (<i64>(<u64>(lazy_constant_stop_mth(b, nd, s, 0)) - <u64>(lazy_constant_duration_mth_init(b, nd, s, 0))))
    if ((l_n) <= (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 17
        return 0
    l_d = lazy_constant_duration_mth_init(b, nd, s, 0)
    l_n_eff = lazy_constant_certain_mths_eff(b, nd, s, 0)
    if (((l_d) > (<i64>0)) and ((l_d) >= (l_n_eff))):
        if lazy_constant_is_certain_only(b, nd, s, 0):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 17
            return 0
        l_dead = (not ((((call_keyed_lives_if_init(b, nd, s, t, <i64>1)) > (0.0)) or (s.k_is_joint and ((call_keyed_lives_if_init(b, nd, s, t, <i64>2)) > (0.0))))))
        if (l_dead and ((l_n_eff) > (<i64>0))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 17
            return 0
        if l_dead:
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 17
            return 0
    return l_n

cdef inline i64 lazy_constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_proj_len:
        s.k_proj_len = constant_proj_len(b, nd, s, 0)
        s.ready_proj_len = True
    return s.k_proj_len

cdef inline bint constant_is_disc_compound(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return True

cdef inline double phase_lives_if_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    if ((t) < (lazy_constant_t_entry(b, nd, s, 0))):
        return 0.0
    if ((t) == (lazy_constant_t_entry(b, nd, s, 0))):
        return call_keyed_lives_if_init(b, nd, s, t, <i64>1)
    if lazy_constant_is_scenario(b, nd, s, 0):
        l_d = call_keyed_death_mth(b, nd, s, t, <i64>1)
        return (0.0 if (((l_d) >= (<i64>0)) and ((cached_duration_mth(b, nd, s, t)) > (l_d))) else 1.0)
    return ((h_lives_if_1(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) * (((1.0) - (call_pure_mort_rate_mth_1(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))

cdef inline double phase_lives_if_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    if (not (s.k_is_joint)):
        return 0.0
    if ((t) < (lazy_constant_t_entry(b, nd, s, 0))):
        return 0.0
    if ((t) == (lazy_constant_t_entry(b, nd, s, 0))):
        return call_keyed_lives_if_init(b, nd, s, t, <i64>2)
    if lazy_constant_is_scenario(b, nd, s, 0):
        l_d = call_keyed_death_mth(b, nd, s, t, <i64>2)
        return (0.0 if (((l_d) >= (<i64>0)) and ((cached_duration_mth(b, nd, s, t)) > (l_d))) else 1.0)
    return ((h_lives_if_2(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) * (((1.0) - (call_pure_mort_rate_mth_2(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))

cdef inline double phase_lives_if_last(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_l1 = 0
    cdef double l_l2 = 0
    l_l1 = s.v_lives_if_1
    if (not (s.k_is_joint)):
        return l_l1
    l_l2 = s.v_lives_if_2
    return ((((l_l1) + (l_l2))) - (((l_l1) * (l_l2))))

cdef inline double phase_lives_death_last(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return ((h_lives_if_last(s, t, t + (1))) - (s.v_lives_if_last))

cdef inline double conditional_lives_death_last(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_lives_death_last:
        s.v_lives_death_last = phase_lives_death_last(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_lives_death_last = True
    return s.v_lives_death_last

cdef inline double phase_payment_factor_life(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_d = 0
    cdef double l_l1 = 0
    cdef double l_l2 = 0
    cdef i64 l_s = 0
    if ((not (cached_is_active(b, nd, s, t))) or lazy_constant_is_certain_only(b, nd, s, 0)):
        return 0.0
    l_s = cached_payment_surv_mth(b, nd, s, t)
    l_l1 = h_lives_if_1(s, l_s, t + (1))
    if (not (s.k_is_joint)):
        return l_l1
    l_l2 = h_lives_if_2(s, l_s, t + (1))
    l_d = lazy_constant_survivor_pct(b, nd, s, 0)
    if lazy_constant_is_trigger_either(b, nd, s, 0):
        return ((((l_l1) * (l_l2))) + (((l_d) * (((((l_l1) + (l_l2))) - (((((2.0) * (l_l1))) * (l_l2))))))))
    return ((l_l1) + (((((l_d) * (((1.0) - (l_l1))))) * (l_l2))))

cdef inline double conditional_payment_factor_life(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_payment_factor_life:
        s.v_payment_factor_life = phase_payment_factor_life(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_payment_factor_life = True
    return s.v_payment_factor_life

cdef inline double phase_payment_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(cached_certain_floor(b, nd, s, t), conditional_payment_factor_life(b, nd, s, t + (0)))

cdef inline double conditional_payment_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_payment_factor:
        s.v_payment_factor = phase_payment_factor(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_payment_factor = True
    return s.v_payment_factor

cdef inline double phase_pols_if(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_alive = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_alive = (0.0 if lazy_constant_is_certain_only(b, nd, s, 0) else s.v_lives_if_last)
    return ((cached_pols_if_at_BEF_DECR(b, nd, s, t)) * (max_d(cached_certain_floor(b, nd, s, t), l_alive)))

cdef inline double phase_commute_frac_cum(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_cv = 0
    cdef double l_prev = 0
    cdef double l_w = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    if ((t) == (lazy_constant_t_entry(b, nd, s, 0))):
        return s.k_commute_frac_cum_init
    l_prev = h_commute_frac_cum(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    l_cv = h_commuted_value_for_withdrawal(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    l_w = h_commute_amount(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    if (((l_cv) <= (0.0)) or ((l_w) <= (0.0))):
        return l_prev
    return ((l_prev) + (divc_d_(&s.err, ((((1.0) - (l_prev))) * (l_w)), l_cv)))

cdef inline double phase_commuted_value(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef bint l_compound = 0
    cdef double l_inst = 0
    cdef double l_j = 0
    cdef i64 l_k = 0
    cdef i64 l_m = 0
    cdef i64 l_n_eff = 0
    cdef double l_total = 0
    cdef double l_v = 0
    cdef double l_yrs = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_n_eff = lazy_constant_certain_mths_eff(b, nd, s, 0)
    l_m = cached_duration_mth(b, nd, s, t)
    if (((<i64>(<u64>(l_m) + <u64>(<i64>1)))) >= (l_n_eff)):
        return 0.0
    l_j = cached_commute_disc_rate(b, nd, s, t)
    l_compound = s.k_is_disc_compound
    l_total = 0.0
    for l_k in range((<i64>(<u64>(l_m) + <u64>(<i64>1))), l_n_eff, 1):
        l_inst = memo_call_keyed_annuity_pp_sched_pm(b, nd, s, t, l_k)
        if ((l_inst) == (0.0)):
            continue
        l_yrs = (((<double>((<i64>(<u64>(l_k) - <u64>(l_m)))))) / (12.0))
        if l_compound:
            l_v = pow_d_(&s.err, ((1.0) + (l_j)), (-(l_yrs)))
        else:
            l_v = max_d(0.0, ((1.0) - (((l_j) * (l_yrs)))))
        l_total = ((l_total) + (((l_inst) * (l_v))))
    return ((l_total) * (((1.0) - (s.v_commute_frac_cum))))

cdef inline double conditional_commuted_value(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_commuted_value:
        s.v_commuted_value = phase_commuted_value(b, nd, s, t) if 0 <= t < s.length + 1 else 0
        s.done_commuted_value = True
    return s.v_commuted_value

cdef inline double phase_commuted_value_for_withdrawal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (conditional_commuted_value(b, nd, s, t + (0)) if cached_commute_elig(b, nd, s, t) else 0.0)

cdef inline double phase_commute_amount(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_cv = 0
    cdef double l_inst = 0
    cdef i64 l_k = 0
    cdef i64 l_n_eff = 0
    cdef double l_smallest = 0
    cdef double l_th = 0
    cdef double l_th_max = 0
    cdef double l_w = 0
    cdef double l_w_max = 0
    if (not (cached_commute_elig(b, nd, s, t))):
        return 0.0
    l_cv = s.v_commuted_value_for_withdrawal
    if ((l_cv) <= (0.0)):
        return 0.0
    l_th = s.v_commute_frac_cum
    l_n_eff = lazy_constant_certain_mths_eff(b, nd, s, 0)
    l_smallest = 0.0
    for l_k in range((<i64>(<u64>(cached_duration_mth(b, nd, s, t)) + <u64>(<i64>1))), l_n_eff, 1):
        l_inst = memo_call_keyed_annuity_pp_sched_pm(b, nd, s, t, l_k)
        if (((l_inst) > (0.0)) and (((l_smallest) == (0.0)) or ((l_inst) < (l_smallest)))):
            l_smallest = l_inst
    if ((l_smallest) == (0.0)):
        return 0.0
    l_th_max = ((1.0) - (divc_d_(&s.err, 100.0, l_smallest)))
    if ((l_th_max) <= (l_th)):
        return 0.0
    l_w_max = divc_d_(&s.err, ((l_cv) * (((l_th_max) - (l_th)))), ((1.0) - (l_th)))
    l_w = min_d(min_d(((call_keyed_commute_util_rate(b, nd, s, t, cached_policy_year(b, nd, s, t))) * (l_cv)), l_cv), l_w_max)
    return (l_w if ((l_w) >= (5000.0)) else 0.0)

cdef inline double phase_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return pow_d_(&s.err, 1.025, (<double>(floordiv_i_(&s.err, t, <i64>12))))

cdef inline double phase_annuity_pp_paid(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((cached_annuity_pp(b, nd, s, t)) * (((1.0) - (((s.v_commute_frac_cum) * (cached_certain_floor(b, nd, s, t)))))))

cdef inline double phase_annuity_payments(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((cached_pols_if_at_BEF_DECR(b, nd, s, t)) * (h_annuity_pp_paid(s, t, t + (1))))) * (conditional_payment_factor(b, nd, s, t + (0))))

cdef inline double phase_claims(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((cached_pols_if_at_BEF_DECR(b, nd, s, t)) * (conditional_lives_death_last(b, nd, s, t + (0))))) * (cached_claim_pp_REFUND(b, nd, s, t)))

cdef inline double phase_commutations(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return ((((cached_pols_if_at_BEF_DECR(b, nd, s, t)) * (s.v_commute_amount))) * (((1.0) - (call_keyed_surr_charge_rate(b, nd, s, t, cached_policy_year(b, nd, s, t))))))

cdef inline double phase_expenses(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((5.0) * (h_inflation_factor(s, t, t + (1))))) * (s.v_pols_if))

cdef inline double phase_liability_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((((s.v_annuity_payments) + (s.v_claims))) + (h_commutations(s, t, t + (1))))) + (s.v_expenses))

cdef inline double phase_net_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (-(s.v_liability_cf))

cdef inline i64 call_pure_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(lazy_constant_duration_mth_init(b, nd, s, 0)) + <u64>(t)))

cdef inline i64 cached_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_duration_mth != t:
        s.value_duration_mth = call_pure_duration_mth(b, nd, s, t)
        s.time_duration_mth = t
    return s.value_duration_mth

cdef inline bint call_pure_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (cached_duration_mth(b, nd, s, t))) and ((cached_duration_mth(b, nd, s, t)) < (lazy_constant_stop_mth(b, nd, s, 0))))

cdef inline bint cached_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_is_active != t:
        s.value_is_active = call_pure_is_active(b, nd, s, t)
        s.time_is_active = t
    return s.value_is_active

cdef inline i64 call_pure_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, cached_duration_mth(b, nd, s, t), <i64>12)

cdef inline i64 cached_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_duration != t:
        s.value_duration = call_pure_duration(b, nd, s, t)
        s.time_duration = t
    return s.value_duration

cdef inline i64 call_pure_policy_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(cached_duration(b, nd, s, t)) + <u64>(<i64>1)))

cdef inline i64 cached_policy_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_policy_year != t:
        s.value_policy_year = call_pure_policy_year(b, nd, s, t)
        s.time_policy_year = t
    return s.value_policy_year

cdef inline i64 call_pure_calendar_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(lazy_constant_annuity_year(b, nd, s, 0)) + <u64>(cached_duration(b, nd, s, t))))

cdef inline i64 cached_calendar_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_calendar_year != t:
        s.value_calendar_year = call_pure_calendar_year(b, nd, s, t)
        s.time_calendar_year = t
    return s.value_calendar_year

cdef inline i64 call_pure_age_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(call_keyed_age_at_entry(b, nd, s, t, <i64>1)) + <u64>(cached_duration(b, nd, s, t))))

cdef inline i64 cached_age_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_age_1 != t:
        s.value_age_1 = call_pure_age_1(b, nd, s, t)
        s.time_age_1 = t
    return s.value_age_1

cdef inline i64 call_pure_age_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(call_keyed_age_at_entry(b, nd, s, t, <i64>2)) + <u64>(cached_duration(b, nd, s, t))))

cdef inline i64 cached_age_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_age_2 != t:
        s.value_age_2 = call_pure_age_2(b, nd, s, t)
        s.time_age_2 = t
    return s.value_age_2

cdef inline bint call_pure_is_payment_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (cached_is_active(b, nd, s, t) and call_keyed_is_payment_pm(b, nd, s, t, cached_duration_mth(b, nd, s, t)))

cdef inline bint cached_is_payment_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_is_payment_mth != t:
        s.value_is_payment_mth = call_pure_is_payment_mth(b, nd, s, t)
        s.time_is_payment_mth = t
    return s.value_is_payment_mth

cdef inline i64 call_pure_payment_surv_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if lazy_constant_is_arrears(b, nd, s, 0):
        return (<i64>(<u64>(t) + <u64>(<i64>1)))
    return t

cdef inline i64 cached_payment_surv_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_payment_surv_mth != t:
        s.value_payment_surv_mth = call_pure_payment_surv_mth(b, nd, s, t)
        s.time_payment_surv_mth = t
    return s.value_payment_surv_mth

cdef inline double call_pure_annuity_pp_sched(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (memo_call_keyed_annuity_pp_sched_pm(b, nd, s, t, cached_duration_mth(b, nd, s, t)) if cached_is_active(b, nd, s, t) else 0.0)

cdef inline double cached_annuity_pp_sched(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_annuity_pp_sched != t:
        s.value_annuity_pp_sched = call_pure_annuity_pp_sched(b, nd, s, t)
        s.time_annuity_pp_sched = t
    return s.value_annuity_pp_sched

cdef inline double call_pure_annuity_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_n_r = 0
    cdef i64 l_step = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    if (not (lazy_constant_is_installment_refund(b, nd, s, 0))):
        return cached_annuity_pp_sched(b, nd, s, t)
    l_n_r = lazy_constant_certain_mths_refund(b, nd, s, 0)
    if ((cached_duration_mth(b, nd, s, t)) != ((<i64>(<u64>(l_n_r) - <u64>(<i64>1))))):
        return cached_annuity_pp_sched(b, nd, s, t)
    l_step = floordiv_i_(&s.err, <i64>12, lazy_constant_payment_freq(b, nd, s, 0))
    return max_d(0.0, ((lazy_constant_premium_pp(b, nd, s, 0)) - (memo_call_keyed_cum_annuity_pp(b, nd, s, t, max_i(<i64>0, (<i64>(<u64>(l_n_r) - <u64>(l_step))))))))

cdef inline double cached_annuity_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_annuity_pp != t:
        s.value_annuity_pp = call_pure_annuity_pp(b, nd, s, t)
        s.time_annuity_pp = t
    return s.value_annuity_pp

cdef inline double call_pure_mort_rate_base_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_x = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_x = cached_age_1(b, nd, s, t)
    if ((l_x) >= (<i64>120)):
        return 1.0
    return call_keyed_mort_rate_base_at(b, nd, s, t, l_x, <i64>1)

cdef inline double cached_mort_rate_base_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_base_1 != t:
        s.value_mort_rate_base_1 = call_pure_mort_rate_base_1(b, nd, s, t)
        s.time_mort_rate_base_1 = t
    return s.value_mort_rate_base_1

cdef inline double call_pure_mort_rate_base_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_x = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_x = cached_age_2(b, nd, s, t)
    if ((l_x) >= (<i64>120)):
        return 1.0
    return call_keyed_mort_rate_base_at(b, nd, s, t, l_x, <i64>2)

cdef inline double cached_mort_rate_base_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_base_2 != t:
        s.value_mort_rate_base_2 = call_pure_mort_rate_base_2(b, nd, s, t)
        s.time_mort_rate_base_2 = t
    return s.value_mort_rate_base_2

cdef inline double call_pure_improvement_rate_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_x = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_x = cached_age_1(b, nd, s, t)
    if ((l_x) >= (<i64>120)):
        return 0.0
    return call_keyed_improvement_rate_at(b, nd, s, t, l_x, <i64>1)

cdef inline double cached_improvement_rate_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_improvement_rate_1 != t:
        s.value_improvement_rate_1 = call_pure_improvement_rate_1(b, nd, s, t)
        s.time_improvement_rate_1 = t
    return s.value_improvement_rate_1

cdef inline double call_pure_improvement_rate_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_x = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_x = cached_age_2(b, nd, s, t)
    if ((l_x) >= (<i64>120)):
        return 0.0
    return call_keyed_improvement_rate_at(b, nd, s, t, l_x, <i64>2)

cdef inline double cached_improvement_rate_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_improvement_rate_2 != t:
        s.value_improvement_rate_2 = call_pure_improvement_rate_2(b, nd, s, t)
        s.time_improvement_rate_2 = t
    return s.value_improvement_rate_2

cdef inline double call_pure_mort_rate_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_k = 0
    cdef double l_q_base = 0
    cdef double l_q_be = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_k = (<i64>(<u64>(cached_calendar_year(b, nd, s, t)) - <u64>(<i64>2012)))
    l_q_base = ((cached_mort_rate_base_1(b, nd, s, t)) * (pow_d_(&s.err, ((1.0) - (cached_improvement_rate_1(b, nd, s, t))), (<double>(l_k)))))
    l_q_be = min_d(((1.084) * (l_q_base)), 1.0)
    return min_d(((lazy_constant_rating_factor(b, nd, s, 0)) * (l_q_be)), 1.0)

cdef inline double cached_mort_rate_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_1 != t:
        s.value_mort_rate_1 = call_pure_mort_rate_1(b, nd, s, t)
        s.time_mort_rate_1 = t
    return s.value_mort_rate_1

cdef inline double call_pure_mort_rate_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_k = 0
    cdef double l_q_base = 0
    cdef double l_q_be = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_k = (<i64>(<u64>(cached_calendar_year(b, nd, s, t)) - <u64>(<i64>2012)))
    l_q_base = ((cached_mort_rate_base_2(b, nd, s, t)) * (pow_d_(&s.err, ((1.0) - (cached_improvement_rate_2(b, nd, s, t))), (<double>(l_k)))))
    l_q_be = min_d(((1.084) * (l_q_base)), 1.0)
    return min_d(((lazy_constant_rating_factor(b, nd, s, 0)) * (l_q_be)), 1.0)

cdef inline double cached_mort_rate_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_2 != t:
        s.value_mort_rate_2 = call_pure_mort_rate_2(b, nd, s, t)
        s.time_mort_rate_2 = t
    return s.value_mort_rate_2

cdef inline double call_pure_mort_rate_mth_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (cached_mort_rate_1(b, nd, s, t))), 0.08333333333333333)))

cdef inline double cached_mort_rate_mth_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_mth_1 != t:
        s.value_mort_rate_mth_1 = call_pure_mort_rate_mth_1(b, nd, s, t)
        s.time_mort_rate_mth_1 = t
    return s.value_mort_rate_mth_1

cdef inline double call_pure_mort_rate_mth_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (cached_mort_rate_2(b, nd, s, t))), 0.08333333333333333)))

cdef inline double cached_mort_rate_mth_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_mth_2 != t:
        s.value_mort_rate_mth_2 = call_pure_mort_rate_mth_2(b, nd, s, t)
        s.time_mort_rate_mth_2 = t
    return s.value_mort_rate_mth_2

cdef inline double call_pure_certain_floor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return (1.0 if ((cached_duration_mth(b, nd, s, t)) < (lazy_constant_certain_mths_eff(b, nd, s, 0))) else 0.0)

cdef inline double cached_certain_floor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_certain_floor != t:
        s.value_certain_floor = call_pure_certain_floor(b, nd, s, t)
        s.time_certain_floor = t
    return s.value_certain_floor

cdef inline double call_pure_pols_if_at_BEF_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((cached_pols_if_at_BEF_NB(b, nd, s, t)) + (cached_pols_new_biz(b, nd, s, t)))

cdef inline double cached_pols_if_at_BEF_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_pols_if_at_BEF_DECR != t:
        s.value_pols_if_at_BEF_DECR = call_pure_pols_if_at_BEF_DECR(b, nd, s, t)
        s.time_pols_if_at_BEF_DECR = t
    return s.value_pols_if_at_BEF_DECR

cdef inline double call_pure_pols_if_at_BEF_NB(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    if ((t) == (lazy_constant_t_entry(b, nd, s, 0))):
        return lazy_constant_pols_if_init(b, nd, s, 0)
    return s.k_policy_count

cdef inline double cached_pols_if_at_BEF_NB(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_pols_if_at_BEF_NB != t:
        s.value_pols_if_at_BEF_NB = call_pure_pols_if_at_BEF_NB(b, nd, s, t)
        s.time_pols_if_at_BEF_NB = t
    return s.value_pols_if_at_BEF_NB

cdef inline double call_pure_pols_new_biz(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((cached_duration_mth(b, nd, s, t)) == (<i64>0)) else 0.0)

cdef inline double cached_pols_new_biz(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_pols_new_biz != t:
        s.value_pols_new_biz = call_pure_pols_new_biz(b, nd, s, t)
        s.time_pols_new_biz = t
    return s.value_pols_new_biz

cdef inline bint call_pure_commute_elig(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_n_eff = 0
    if (not (cached_is_active(b, nd, s, t))):
        return False
    if (not (s.k_commutation_enabled)):
        return False
    if s.k_issue_state_excludes_withdrawal:
        return False
    l_n_eff = lazy_constant_certain_mths_eff(b, nd, s, 0)
    if (((l_n_eff) <= (<i64>0)) or ((cached_duration_mth(b, nd, s, t)) >= (l_n_eff))):
        return False
    if ((cached_policy_year(b, nd, s, t)) < (<i64>2)):
        return False
    return ((mod_i_(&s.err, cached_duration_mth(b, nd, s, t), <i64>12)) == (<i64>0))

cdef inline bint cached_commute_elig(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_commute_elig != t:
        s.value_commute_elig = call_pure_commute_elig(b, nd, s, t)
        s.time_commute_elig = t
    return s.value_commute_elig

cdef inline double call_pure_commute_disc_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_shift = 0
    l_shift = (0.0 if ((lazy_constant_t_entry(b, nd, s, 0)) == (<i64>0)) else 0.0)
    return ((((0.04) + (s.k_cmt10_shift_init))) + (l_shift))

cdef inline double cached_commute_disc_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_commute_disc_rate != t:
        s.value_commute_disc_rate = call_pure_commute_disc_rate(b, nd, s, t)
        s.time_commute_disc_rate = t
    return s.value_commute_disc_rate

cdef inline double call_pure_claim_pp_REFUND(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_k = 0
    if ((not (cached_is_active(b, nd, s, t))) or (not (lazy_constant_is_cash_refund(b, nd, s, 0)))):
        return 0.0
    l_k = cached_duration_mth(b, nd, s, t)
    if ((not (lazy_constant_is_arrears(b, nd, s, 0))) and cached_is_payment_mth(b, nd, s, t)):
        l_k = (<i64>(<u64>(l_k) + <u64>(<i64>1)))
    return max_d(0.0, ((lazy_constant_premium_pp(b, nd, s, 0)) - (memo_call_keyed_cum_annuity_pp(b, nd, s, t, l_k))))

cdef inline double cached_claim_pp_REFUND(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_claim_pp_REFUND != t:
        s.value_claim_pp_REFUND = call_pure_claim_pp_REFUND(b, nd, s, t)
        s.time_claim_pp_REFUND = t
    return s.value_claim_pp_REFUND

cdef inline i64 call_keyed_age_at_entry(Book *b, i64 nd, State *s, i64 t, i64 p_life) noexcept nogil:
    if ((p_life) == (<i64>1)):
        if ((b.v_primary_age_ok[nd]) == (<i64>0)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 18
            return 0
        return b.v_primary_age[nd]
    if ((p_life) == (<i64>2)):
        if ((b.v_joint_age_ok[nd]) == (<i64>0)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 18
            return 0
        return b.v_joint_age[nd]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 18
    return 0

cdef inline double call_keyed_lives_if_init(Book *b, i64 nd, State *s, i64 t, i64 p_life) noexcept nogil:
    if ((p_life) == (<i64>1)):
        return b.v_lives_if_init_1[nd]
    if ((p_life) == (<i64>2)):
        return b.v_lives_if_init_2[nd]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 19
    return 0

cdef inline double call_keyed_cum_annuity_pp(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef i64 l_j = 0
    cdef double l_total = 0
    if ((p_k) <= (<i64>0)):
        return 0.0
    if ((p_k) == (max_i(lazy_constant_duration_mth_init(b, nd, s, 0), <i64>0))):
        l_total = 0.0
        for l_j in range(<i64>0, p_k, 1):
            l_total = ((l_total) + (memo_call_keyed_annuity_pp_sched_pm(b, nd, s, t, l_j)))
        return l_total
    return ((memo_call_keyed_cum_annuity_pp(b, nd, s, t, (<i64>(<u64>(p_k) - <u64>(<i64>1))))) + (memo_call_keyed_annuity_pp_sched_pm(b, nd, s, t, (<i64>(<u64>(p_k) - <u64>(<i64>1))))))

cdef inline double memo_call_keyed_cum_annuity_pp(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef i64 offset
    if not (0 <= p_k < 1442):
        return call_keyed_cum_annuity_pp(b, nd, s, t, p_k)
    offset = p_k * 1
    if not s.memo_valid_cum_annuity_pp[offset]:
        s.memo_value_cum_annuity_pp[offset] = call_keyed_cum_annuity_pp(b, nd, s, t, p_k)
        s.memo_valid_cum_annuity_pp[offset] = True
    return s.memo_value_cum_annuity_pp[offset]

cdef inline double call_keyed_annuity_pp_sched_pm(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    if (not (call_keyed_is_payment_pm(b, nd, s, t, p_k))):
        return 0.0
    return divc_d_(&s.err, memo_call_keyed_annual_income(b, nd, s, t, (<i64>(<u64>(floordiv_i_(&s.err, p_k, <i64>12)) + <u64>(<i64>1)))), (<double>(lazy_constant_payment_freq(b, nd, s, 0))))

cdef inline double memo_call_keyed_annuity_pp_sched_pm(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef i64 offset
    if not (0 <= p_k < 1442):
        return call_keyed_annuity_pp_sched_pm(b, nd, s, t, p_k)
    offset = p_k * 1
    if not s.memo_valid_annuity_pp_sched_pm[offset]:
        s.memo_value_annuity_pp_sched_pm[offset] = call_keyed_annuity_pp_sched_pm(b, nd, s, t, p_k)
        s.memo_valid_annuity_pp_sched_pm[offset] = True
    return s.memo_value_annuity_pp_sched_pm[offset]

cdef inline bint call_keyed_is_payment_pm(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef i64 l_step = 0
    l_step = floordiv_i_(&s.err, <i64>12, lazy_constant_payment_freq(b, nd, s, 0))
    if lazy_constant_is_arrears(b, nd, s, 0):
        return ((mod_i_(&s.err, (<i64>(<u64>(p_k) + <u64>(<i64>1))), l_step)) == (<i64>0))
    return ((mod_i_(&s.err, p_k, l_step)) == (<i64>0))

cdef inline double call_keyed_annual_income(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l__ = 0
    cdef double l_b = 0
    if ((p_y) <= (<i64>1)):
        return lazy_constant_annual_income_first(b, nd, s, 0)
    if ((p_y) == ((<i64>(<u64>(floordiv_i_(&s.err, max_i(lazy_constant_duration_mth_init(b, nd, s, 0), <i64>0), <i64>12)) + <u64>(<i64>1))))):
        l_b = lazy_constant_annual_income_first(b, nd, s, 0)
        for l__ in range(<i64>0, (<i64>(<u64>(p_y) - <u64>(<i64>1))), 1):
            l_b = ((l_b) * (((1.0) + (lazy_constant_cola_rate(b, nd, s, 0)))))
        return l_b
    return ((memo_call_keyed_annual_income(b, nd, s, t, (<i64>(<u64>(p_y) - <u64>(<i64>1))))) * (((1.0) + (lazy_constant_cola_rate(b, nd, s, 0)))))

cdef inline double memo_call_keyed_annual_income(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 offset
    if not (0 <= p_y < 122):
        return call_keyed_annual_income(b, nd, s, t, p_y)
    offset = p_y * 1
    if not s.memo_valid_annual_income[offset]:
        s.memo_value_annual_income[offset] = call_keyed_annual_income(b, nd, s, t, p_y)
        s.memo_valid_annual_income[offset] = True
    return s.memo_value_annual_income[offset]

cdef inline double call_keyed_surr_charge_rate(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_hi = 0
    cdef i64 l_lo = 0
    l_lo = b.v_surr_charge_year_first
    l_hi = b.v_surr_charge_year_last
    return b.v_surr_charge_rate_array[1 * ix_(&s.err, min_i(max_i(p_y, l_lo), l_hi), 11)]

cdef inline double call_keyed_commute_util_rate(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    return (0.0 if ((p_y) < (<i64>2)) else 0.0)

cdef inline i64 call_keyed_death_mth(Book *b, i64 nd, State *s, i64 t, i64 p_life) noexcept nogil:
    if ((p_life) == (<i64>1)):
        if ((b.v_death_mth_1_ok[nd]) == (<i64>0)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 20
            return 0
        return b.v_death_mth_1[nd]
    if ((p_life) == (<i64>2)):
        if ((b.v_death_mth_2_ok[nd]) == (<i64>0)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 20
            return 0
        return b.v_death_mth_2[nd]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 20
    return 0

cdef inline double call_keyed_improvement_rate_at(Book *b, i64 nd, State *s, i64 t, i64 p_x, i64 p_life) noexcept nogil:
    cdef i64 l_s = 0
    l_s = call_keyed_improvement_schedule(b, nd, s, t, p_life)
    if (((p_x) < (b.v_improvement_age_first[1 * ix_(&s.err, l_s, 3)])) or ((p_x) > (b.v_improvement_age_last[1 * ix_(&s.err, l_s, 3)]))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 21
        return 0
    return b.v_improvement_array[1 * ix_(&s.err, l_s, 3) + 1 * 3 * ix_(&s.err, p_x, 121)]

cdef inline i64 call_keyed_improvement_schedule(Book *b, i64 nd, State *s, i64 t, i64 p_life) noexcept nogil:
    if ((p_life) == (<i64>1)):
        return b.v_improvement_schedule_1[nd]
    if ((p_life) == (<i64>2)):
        return b.v_improvement_schedule_2[nd]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 22
    return 0

cdef inline double call_keyed_mort_rate_base_at(Book *b, i64 nd, State *s, i64 t, i64 p_x, i64 p_life) noexcept nogil:
    cdef i64 l_s = 0
    l_s = call_keyed_mort_schedule(b, nd, s, t, p_life)
    if (((p_x) < (b.v_mort_age_first[1 * ix_(&s.err, l_s, 3)])) or ((p_x) > (b.v_mort_age_last[1 * ix_(&s.err, l_s, 3)]))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 23
        return 0
    return b.v_mort_table_array[1 * ix_(&s.err, l_s, 3) + 1 * 3 * ix_(&s.err, p_x, 121)]

cdef inline i64 call_keyed_mort_schedule(Book *b, i64 nd, State *s, i64 t, i64 p_life) noexcept nogil:
    if ((p_life) == (<i64>1)):
        return b.v_mort_schedule_1[nd]
    if ((p_life) == (<i64>2)):
        return b.v_mort_schedule_2[nd]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 24
    return 0

cdef inline void initialize(Book *b, i64 nd, State *s, i64 horizon) noexcept nogil:
    s.err = 0
    s.cell_error = 0
    s.time_duration_mth = -1
    s.time_is_active = -1
    s.time_duration = -1
    s.time_policy_year = -1
    s.time_calendar_year = -1
    s.time_age_1 = -1
    s.time_age_2 = -1
    s.time_is_payment_mth = -1
    s.time_payment_surv_mth = -1
    s.time_annuity_pp_sched = -1
    s.time_annuity_pp = -1
    s.time_mort_rate_base_1 = -1
    s.time_mort_rate_base_2 = -1
    s.time_improvement_rate_1 = -1
    s.time_improvement_rate_2 = -1
    s.time_mort_rate_1 = -1
    s.time_mort_rate_2 = -1
    s.time_mort_rate_mth_1 = -1
    s.time_mort_rate_mth_2 = -1
    s.time_certain_floor = -1
    s.time_pols_if_at_BEF_DECR = -1
    s.time_pols_if_at_BEF_NB = -1
    s.time_pols_new_biz = -1
    s.time_commute_elig = -1
    s.time_commute_disc_rate = -1
    s.time_claim_pp_REFUND = -1
    memset(&s.memo_valid_cum_annuity_pp[0], 0, sizeof(s.memo_valid_cum_annuity_pp))
    memset(&s.memo_valid_annuity_pp_sched_pm[0], 0, sizeof(s.memo_valid_annuity_pp_sched_pm))
    memset(&s.memo_valid_annual_income[0], 0, sizeof(s.memo_valid_annual_income))
    s.ready_premium_pp = False
    s.ready_duration_mth_init = False
    s.ready_pols_if_init = False
    s.ready_is_period_certain = False
    s.ready_is_certain_only = False
    s.ready_is_cash_refund = False
    s.ready_is_installment_refund = False
    s.ready_survivor_pct = False
    s.ready_is_trigger_either = False
    s.ready_certain_mths = False
    s.ready_payment_freq = False
    s.ready_is_arrears = False
    s.ready_cola_rate = False
    s.ready_annual_income_first = False
    s.ready_rating_factor = False
    s.ready_annuity_year = False
    s.ready_is_scenario = False
    s.ready_t_entry = False
    s.ready_certain_mths_refund = False
    s.ready_certain_mths_eff = False
    s.ready_stop_mth = False
    s.ready_proj_len = False
    s.k_policy_count = constant_policy_count(b, nd, s, 0)
    s.k_is_joint = constant_is_joint(b, nd, s, 0)
    s.k_commutation_enabled = constant_commutation_enabled(b, nd, s, 0)
    s.k_issue_state_excludes_withdrawal = constant_issue_state_excludes_withdrawal(b, nd, s, 0)
    s.k_commute_frac_cum_init = constant_commute_frac_cum_init(b, nd, s, 0)
    s.k_cmt10_shift_init = constant_cmt10_shift_init(b, nd, s, 0)
    s.k_horizon_mths = constant_horizon_mths(b, nd, s, 0)
    s.k_is_disc_compound = constant_is_disc_compound(b, nd, s, 0)
    s.length = lazy_constant_proj_len(b, nd, s, 0)
    if not 0 <= s.length <= horizon:
        s.err |= 32

cdef inline void boundary(Book *b, i64 nd, State *s, i64 tick) noexcept nogil:
    cdef i64 t
    s.done_lives_death_last = False
    s.done_payment_factor_life = False
    s.done_payment_factor = False
    s.done_commuted_value = False
    t = tick - 0
    if 0 <= t < s.length + 1:
        s.v_lives_if_1 = phase_lives_if_1(b, nd, s, t)
        s.r_lives_if_1[t & 1] = s.v_lives_if_1
    else:
        s.v_lives_if_1 = 0
    t = tick - 0
    if 0 <= t < s.length + 1:
        s.v_lives_if_2 = phase_lives_if_2(b, nd, s, t)
        s.r_lives_if_2[t & 1] = s.v_lives_if_2
    else:
        s.v_lives_if_2 = 0
    t = tick - 0
    if 0 <= t < s.length + 1:
        s.v_lives_if_last = phase_lives_if_last(b, nd, s, t)
        s.r_lives_if_last[t & 1] = s.v_lives_if_last
    else:
        s.v_lives_if_last = 0
    t = tick - 1
    if 0 <= t < s.length:
        s.v_pols_if = phase_pols_if(b, nd, s, t)
    else:
        s.v_pols_if = 0
    t = tick - 0
    if 0 <= t < s.length + 1:
        s.v_commute_frac_cum = phase_commute_frac_cum(b, nd, s, t)
        s.r_commute_frac_cum[t & 1] = s.v_commute_frac_cum
    else:
        s.v_commute_frac_cum = 0
    t = tick - 0
    if 0 <= t < s.length + 1:
        s.v_commuted_value_for_withdrawal = phase_commuted_value_for_withdrawal(b, nd, s, t)
        s.r_commuted_value_for_withdrawal[t & 1] = s.v_commuted_value_for_withdrawal
    else:
        s.v_commuted_value_for_withdrawal = 0
    t = tick - 0
    if 0 <= t < s.length + 1:
        s.v_commute_amount = phase_commute_amount(b, nd, s, t)
        s.r_commute_amount[t & 1] = s.v_commute_amount
    else:
        s.v_commute_amount = 0
    t = tick - 0
    if 0 <= t < s.length + 1:
        s.v_inflation_factor = phase_inflation_factor(b, nd, s, t)
        s.r_inflation_factor[t & 1] = s.v_inflation_factor
    else:
        s.v_inflation_factor = 0
    t = tick - 0
    if 0 <= t < s.length + 1:
        s.v_annuity_pp_paid = phase_annuity_pp_paid(b, nd, s, t)
        s.r_annuity_pp_paid[t & 1] = s.v_annuity_pp_paid
    else:
        s.v_annuity_pp_paid = 0
    t = tick - 1
    if 0 <= t < s.length:
        s.v_annuity_payments = phase_annuity_payments(b, nd, s, t)
    else:
        s.v_annuity_payments = 0
    t = tick - 1
    if 0 <= t < s.length:
        s.v_claims = phase_claims(b, nd, s, t)
    else:
        s.v_claims = 0
    t = tick - 0
    if 0 <= t < s.length + 1:
        s.v_commutations = phase_commutations(b, nd, s, t)
        s.r_commutations[t & 1] = s.v_commutations
    else:
        s.v_commutations = 0
    t = tick - 1
    if 0 <= t < s.length:
        s.v_expenses = phase_expenses(b, nd, s, t)
    else:
        s.v_expenses = 0
    t = tick - 1
    if 0 <= t < s.length:
        s.v_liability_cf = phase_liability_cf(b, nd, s, t)
    else:
        s.v_liability_cf = 0
    t = tick - 1
    if 0 <= t < s.length:
        s.v_net_cf = phase_net_cf(b, nd, s, t)
    else:
        s.v_net_cf = 0

cdef inline void interior(Book *b, i64 nd, State *s, i64 tick) noexcept nogil:
    cdef i64 t
    s.done_lives_death_last = False
    s.done_payment_factor_life = False
    s.done_payment_factor = False
    s.done_commuted_value = False
    t = tick - 0
    s.v_lives_if_1 = phase_lives_if_1(b, nd, s, t)
    s.r_lives_if_1[t & 1] = s.v_lives_if_1
    t = tick - 0
    s.v_lives_if_2 = phase_lives_if_2(b, nd, s, t)
    s.r_lives_if_2[t & 1] = s.v_lives_if_2
    t = tick - 0
    s.v_lives_if_last = phase_lives_if_last(b, nd, s, t)
    s.r_lives_if_last[t & 1] = s.v_lives_if_last
    t = tick - 1
    s.v_pols_if = phase_pols_if(b, nd, s, t)
    t = tick - 0
    s.v_commute_frac_cum = phase_commute_frac_cum(b, nd, s, t)
    s.r_commute_frac_cum[t & 1] = s.v_commute_frac_cum
    t = tick - 0
    s.v_commuted_value_for_withdrawal = phase_commuted_value_for_withdrawal(b, nd, s, t)
    s.r_commuted_value_for_withdrawal[t & 1] = s.v_commuted_value_for_withdrawal
    t = tick - 0
    s.v_commute_amount = phase_commute_amount(b, nd, s, t)
    s.r_commute_amount[t & 1] = s.v_commute_amount
    t = tick - 0
    s.v_inflation_factor = phase_inflation_factor(b, nd, s, t)
    s.r_inflation_factor[t & 1] = s.v_inflation_factor
    t = tick - 0
    s.v_annuity_pp_paid = phase_annuity_pp_paid(b, nd, s, t)
    s.r_annuity_pp_paid[t & 1] = s.v_annuity_pp_paid
    t = tick - 1
    s.v_annuity_payments = phase_annuity_payments(b, nd, s, t)
    t = tick - 1
    s.v_claims = phase_claims(b, nd, s, t)
    t = tick - 0
    s.v_commutations = phase_commutations(b, nd, s, t)
    s.r_commutations[t & 1] = s.v_commutations
    t = tick - 1
    s.v_expenses = phase_expenses(b, nd, s, t)
    t = tick - 1
    s.v_liability_cf = phase_liability_cf(b, nd, s, t)
    t = tick - 1
    s.v_net_cf = phase_net_cf(b, nd, s, t)

cdef inline void report_interior(State *s, i64 tick, i64 horizon, double *out) noexcept nogil:
    out[0 * horizon + tick - 1] += s.v_pols_if
    out[1 * horizon + tick - 1] += s.v_annuity_payments
    out[2 * horizon + tick - 1] += s.v_claims
    out[3 * horizon + tick - 0] += s.v_commutations
    out[4 * horizon + tick - 1] += s.v_expenses
    out[5 * horizon + tick - 1] += s.v_liability_cf
    out[6 * horizon + tick - 1] += s.v_net_cf

cdef inline void decisions_interior(State *s, i64 tick, i64 horizon, i64 *out) noexcept nogil:
    pass

cdef inline void report_boundary(State *s, i64 tick, i64 horizon, double *out) noexcept nogil:
    if 0 <= tick - 1 < s.length:
        out[0 * horizon + tick - 1] += s.v_pols_if
    if 0 <= tick - 1 < s.length:
        out[1 * horizon + tick - 1] += s.v_annuity_payments
    if 0 <= tick - 1 < s.length:
        out[2 * horizon + tick - 1] += s.v_claims
    if 0 <= tick - 0 < s.length:
        out[3 * horizon + tick - 0] += s.v_commutations
    if 0 <= tick - 1 < s.length:
        out[4 * horizon + tick - 1] += s.v_expenses
    if 0 <= tick - 1 < s.length:
        out[5 * horizon + tick - 1] += s.v_liability_cf
    if 0 <= tick - 1 < s.length:
        out[6 * horizon + tick - 1] += s.v_net_cf

cdef inline void decisions_boundary(State *s, i64 tick, i64 horizon, i64 *out) noexcept nogil:
    pass

cdef void project(Book *b, State *s, i64 nd, i64 horizon, double *out,
                  i64 *decisions) noexcept nogil:
    cdef i64 tick, first, last
    initialize(b, nd, s, horizon)
    if s.err:
        return
    first = 1
    last = max(first, s.length)
    for tick in range(first):
        boundary(b, nd, s, tick)
        report_boundary(s, tick, horizon, out)
        if decisions != NULL:
            decisions_boundary(s, tick, horizon, decisions)
    for tick in range(first, last):
        interior(b, nd, s, tick)
        report_interior(s, tick, horizon, out)
        if decisions != NULL:
            decisions_interior(s, tick, horizon, decisions)
    for tick in range(last, s.length + 1):
        boundary(b, nd, s, tick)
        report_boundary(s, tick, horizon, out)
        if decisions != NULL:
            decisions_boundary(s, tick, horizon, decisions)

ctypedef void (*ProjectionFn)(Book *, State *, i64, i64, double *, i64 *) noexcept nogil
cdef volatile ProjectionFn run_projection = project

QUANTITIES = ('pols_if', 'annuity_payments', 'claims', 'commutations', 'expenses', 'liability_cf', 'net_cf')
DECISIONS = ()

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
        if self.space.REFUND != 0:
            raise ValueError("Scheduled reference REFUND has changed")
        if self.space.COMPOUND != 0:
            raise ValueError("Scheduled reference COMPOUND has changed")
        if self.space.SIMPLE != 1:
            raise ValueError("Scheduled reference SIMPLE has changed")
        if self.space.issue_age_min != 0:
            raise ValueError("Scheduled reference issue_age_min has changed")
        if self.space.omega_age != 120:
            raise ValueError("Scheduled reference omega_age has changed")
        if self.space.mort_table_year != 2012:
            raise ValueError("Scheduled reference mort_table_year has changed")
        if float(self.space.mort_ae_factor).hex() != '0x1.15810624dd2f2p+0':
            raise ValueError("Scheduled reference mort_ae_factor has changed")
        if float(self.space.expense_maint).hex() != '0x1.e000000000000p+5':
            raise ValueError("Scheduled reference expense_maint has changed")
        if float(self.space.inflation_rate).hex() != '0x1.999999999999ap-6':
            raise ValueError("Scheduled reference inflation_rate has changed")
        if float(self.space.commute_util_base).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference commute_util_base has changed")
        if float(self.space.commute_disc_rate_base).hex() != '0x1.47ae147ae147bp-5':
            raise ValueError("Scheduled reference commute_disc_rate_base has changed")
        if float(self.space.cmt10_shift).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference cmt10_shift has changed")
        if self.space.commute_disc_convention != 0:
            raise ValueError("Scheduled reference commute_disc_convention has changed")
        if float(self.space.commute_min_amount).hex() != '0x1.3880000000000p+12':
            raise ValueError("Scheduled reference commute_min_amount has changed")
        if float(self.space.commute_min_payment).hex() != '0x1.9000000000000p+6':
            raise ValueError("Scheduled reference commute_min_payment has changed")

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
        array = np.require(self.data.annual_income(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for annual_income")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_annual_income = <const double *>&storage[0]
        array = np.require(self.data.annual_income_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for annual_income_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_annual_income_ok = <const i64 *>&storage[0]
        array = np.require(self.data.annuity_year(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for annuity_year")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_annuity_year = <const i64 *>&storage[0]
        array = np.require(self.data.annuity_year_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for annuity_year_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_annuity_year_ok = <const i64 *>&storage[0]
        array = np.require(self.data.certain_months(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for certain_months")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_certain_months = <const i64 *>&storage[0]
        array = np.require(self.data.certain_months_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for certain_months_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_certain_months_ok = <const i64 *>&storage[0]
        array = np.require(self.data.cmt10_shift_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for cmt10_shift_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cmt10_shift_init = <const double *>&storage[0]
        array = np.require(self.data.cola_rate(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for cola_rate")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cola_rate = <const double *>&storage[0]
        array = np.require(self.data.cola_rate_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for cola_rate_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cola_rate_ok = <const i64 *>&storage[0]
        array = np.require(self.data.commutation_enabled(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for commutation_enabled")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_commutation_enabled = <const i64 *>&storage[0]
        array = np.require(self.data.commute_frac_cum_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for commute_frac_cum_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_commute_frac_cum_init = <const double *>&storage[0]
        array = np.require(self.data.death_mth_1(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for death_mth_1")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_death_mth_1 = <const i64 *>&storage[0]
        array = np.require(self.data.death_mth_1_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for death_mth_1_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_death_mth_1_ok = <const i64 *>&storage[0]
        array = np.require(self.data.death_mth_2(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for death_mth_2")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_death_mth_2 = <const i64 *>&storage[0]
        array = np.require(self.data.death_mth_2_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for death_mth_2_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_death_mth_2_ok = <const i64 *>&storage[0]
        array = np.require(self.data.duration_mth(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for duration_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_duration_mth = <const i64 *>&storage[0]
        array = np.require(self.data.duration_mth_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for duration_mth_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_duration_mth_ok = <const i64 *>&storage[0]
        array = np.require(self.data.frequency(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for frequency")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_frequency = <const i64 *>&storage[0]
        array = np.require(self.data.frequency_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for frequency_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_frequency_ok = <const i64 *>&storage[0]
        array = np.require(self.data.has_form(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for has_form")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_has_form = <const i64 *>&storage[0]
        array = np.require(self.data.has_mort_basis(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for has_mort_basis")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_has_mort_basis = <const i64 *>&storage[0]
        array = np.require(self.data.has_reduction_trigger(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for has_reduction_trigger")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_has_reduction_trigger = <const i64 *>&storage[0]
        array = np.require(self.data.has_timing(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for has_timing")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_has_timing = <const i64 *>&storage[0]
        array = np.require(self.data.improvement_age_first(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3,):
            raise ValueError("Invalid table shape for improvement_age_first")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_improvement_age_first = <const i64 *>&storage[0]
        array = np.require(self.data.improvement_age_last(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3,):
            raise ValueError("Invalid table shape for improvement_age_last")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_improvement_age_last = <const i64 *>&storage[0]
        array = np.require(self.data.improvement_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3, 121):
            raise ValueError("Invalid table shape for improvement_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_improvement_array = <const double *>&storage[0]
        array = np.require(self.data.improvement_schedule_1(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for improvement_schedule_1")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_improvement_schedule_1 = <const i64 *>&storage[0]
        array = np.require(self.data.improvement_schedule_2(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for improvement_schedule_2")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_improvement_schedule_2 = <const i64 *>&storage[0]
        array = np.require(self.data.is_arrears(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_arrears")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_arrears = <const i64 *>&storage[0]
        array = np.require(self.data.is_cash_refund(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_cash_refund")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_cash_refund = <const i64 *>&storage[0]
        array = np.require(self.data.is_certain_only(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_certain_only")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_certain_only = <const i64 *>&storage[0]
        array = np.require(self.data.is_installment_refund(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_installment_refund")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_installment_refund = <const i64 *>&storage[0]
        array = np.require(self.data.is_joint(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_joint")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_joint = <const i64 *>&storage[0]
        array = np.require(self.data.is_period_certain(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_period_certain")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_period_certain = <const i64 *>&storage[0]
        array = np.require(self.data.is_scenario(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_scenario")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_scenario = <const i64 *>&storage[0]
        array = np.require(self.data.is_trigger_either(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_trigger_either")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_trigger_either = <const i64 *>&storage[0]
        array = np.require(self.data.issue_state_excludes_withdrawal(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for issue_state_excludes_withdrawal")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_issue_state_excludes_withdrawal = <const i64 *>&storage[0]
        array = np.require(self.data.joint_age(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for joint_age")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_joint_age = <const i64 *>&storage[0]
        array = np.require(self.data.joint_age_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for joint_age_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_joint_age_ok = <const i64 *>&storage[0]
        array = np.require(self.data.lives_if_init_1(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for lives_if_init_1")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_lives_if_init_1 = <const double *>&storage[0]
        array = np.require(self.data.lives_if_init_2(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for lives_if_init_2")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_lives_if_init_2 = <const double *>&storage[0]
        array = np.require(self.data.mort_age_first(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3,):
            raise ValueError("Invalid table shape for mort_age_first")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_age_first = <const i64 *>&storage[0]
        array = np.require(self.data.mort_age_last(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3,):
            raise ValueError("Invalid table shape for mort_age_last")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_age_last = <const i64 *>&storage[0]
        array = np.require(self.data.mort_schedule_1(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for mort_schedule_1")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_schedule_1 = <const i64 *>&storage[0]
        array = np.require(self.data.mort_schedule_2(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for mort_schedule_2")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_schedule_2 = <const i64 *>&storage[0]
        array = np.require(self.data.mort_table_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3, 121):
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
        array = np.require(self.data.premium(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for premium")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium = <const double *>&storage[0]
        array = np.require(self.data.premium_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for premium_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium_ok = <const i64 *>&storage[0]
        array = np.require(self.data.primary_age(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for primary_age")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_primary_age = <const i64 *>&storage[0]
        array = np.require(self.data.primary_age_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for primary_age_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_primary_age_ok = <const i64 *>&storage[0]
        array = np.require(self.data.rating_factor(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for rating_factor")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_rating_factor = <const double *>&storage[0]
        array = np.require(self.data.rating_factor_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for rating_factor_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_rating_factor_ok = <const i64 *>&storage[0]
        array = np.require(self.data.surr_charge_rate_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (11,):
            raise ValueError("Invalid table shape for surr_charge_rate_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_surr_charge_rate_array = <const double *>&storage[0]
        self.book.v_surr_charge_year_first = self.data.surr_charge_year_first()
        self.book.v_surr_charge_year_last = self.data.surr_charge_year_last()
        array = np.require(self.data.survivor_pct(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for survivor_pct")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_survivor_pct = <const double *>&storage[0]
        array = np.require(self.data.survivor_pct_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for survivor_pct_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_survivor_pct_ok = <const i64 *>&storage[0]
        self.ready = True

    def totals(self, i64 count):
        cdef State state
        cdef i64 item
        self.check_ready()
        if count < 0:
            raise ValueError("Negative policy count")
        out = np.zeros((7, 709), dtype=np.float64)
        cdef double[:, ::1] view = out
        for item in range(count):
            run_projection(&self.book, &state, item % self.book.nrows, 709, &view[0, 0], NULL)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        return out

    def shipped(self, bint include_decisions=False):
        cdef State state
        cdef i64 item
        cdef i64 *trace = NULL
        cdef i64[:, :, ::1] discrete
        self.check_ready()
        out = np.zeros((self.book.nrows, 7, 709), dtype=np.float64)
        cdef double[:, :, ::1] view = out
        if include_decisions:
            decisions = np.zeros((self.book.nrows, 0, 709), dtype=np.int64)
            discrete = decisions
        for item in range(self.book.nrows):
            if include_decisions and 0:
                trace = &discrete[item, 0, 0]
            run_projection(&self.book, &state, item, 709, &view[item, 0, 0], trace)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        if include_decisions:
            return out, decisions
        return out
