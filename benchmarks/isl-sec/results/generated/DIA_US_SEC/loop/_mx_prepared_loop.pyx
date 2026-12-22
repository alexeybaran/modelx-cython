# cython: language_level=3, cdivision=True, boundscheck=False, wraparound=False
# distutils: language = c++
import numpy as np
from DIA_US_SEC_nomx_cy._mx_classes cimport _c_Projection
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
    const i64 * v_accel_mth
    const i64 * v_accel_mth_ok
    const i64 * v_adjust_mth
    const i64 * v_adjust_mth_ok
    const i64 * v_adjust_start_mth
    const i64 * v_adjust_start_mth_ok
    const double * v_annual_income_init
    const i64 * v_certain_period
    const i64 * v_certain_period_ok
    const double * v_cola_rate
    const double * v_commute_frac
    const i64 * v_commute_mth
    const i64 * v_commute_mth_ok
    const double * v_commute_weight_init
    const double * v_cum_premium_pp_init
    const i64 * v_duration_mth
    const i64 * v_duration_mth_ok
    const i64 * v_frequency
    const i64 * v_frequency_ok
    const double * v_guarantee_mths_pricing_init
    const i64 * v_has_db_form
    const i64 * v_has_factor_basis
    const i64 * v_has_income_form
    const i64 * v_has_mort_basis
    const i64 * v_has_reduction_trigger
    const i64 * v_has_timing
    const i64 * v_improvement_age_first
    const i64 * v_improvement_age_last
    const double * v_improvement_array
    const i64 * v_improvement_schedule_1
    const i64 * v_improvement_schedule_2
    const i64 * v_income_start_mth
    const i64 * v_income_start_mth_ok
    const i64 * v_is_arrears
    const i64 * v_is_cash_refund
    const i64 * v_is_formula_basis
    const i64 * v_is_generational
    const i64 * v_is_installment_refund
    const i64 * v_is_joint
    const i64 * v_is_life_only
    const i64 * v_is_period_certain
    const i64 * v_is_rop
    const i64 * v_is_trigger_either
    const i64 * v_issue_age
    const i64 * v_issue_age_ok
    const i64 * v_issue_year
    const i64 * v_issue_year_ok
    const i64 * v_joint_age
    const i64 * v_joint_age_ok
    const double * v_lives_if_init_1
    const double * v_lives_if_init_2
    const i64 * v_mort_age_first
    const i64 * v_mort_age_last
    const i64 * v_mort_schedule_1
    const i64 * v_mort_schedule_2
    const double * v_mort_table_array
    i64 v_payout_factor_count
    const double * v_payout_factor_value
    const i64 * v_payout_form_code
    const i64 * v_payout_income_start_age
    const i64 * v_payout_schedule
    const i64 * v_payout_sex
    const i64 * v_point_id
    const double * v_policy_count
    const double * v_premium_array
    const i64 * v_premium_last
    const i64 * v_premium_rows
    i64 v_premium_width
    const i64 * v_purchase_rate_dp
    const i64 * v_purchase_rate_dp_ok
    const double * v_ref_rate_shift_init
    const i64 * v_rop_deferral_years
    i64 v_rop_factor_count
    const double * v_rop_factor_value
    const i64 * v_rop_issue_age
    const i64 * v_rop_schedule
    const i64 * v_rop_sex
    const double * v_surv_to_payout_init
    const double * v_survivor_pct

from libc.math cimport erf, exp, log, sqrt
from libc.string cimport memset

cdef struct State:
    i64 length, err, cell_error
    bint k_is_joint
    double k_survivor_pct
    bint k_is_trigger_either
    bint ready_is_trigger_either
    bint k_is_life_only
    bint ready_is_life_only
    bint k_is_cash_refund
    bint ready_is_cash_refund
    bint k_is_installment_refund
    bint ready_is_installment_refund
    bint k_is_period_certain
    bint ready_is_period_certain
    bint k_is_rop
    bint ready_is_rop
    i64 k_certain_period
    bint ready_certain_period
    i64 k_payment_freq
    bint ready_payment_freq
    bint k_is_arrears
    bint ready_is_arrears
    double k_cola_rate
    i64 k_issue_year
    bint ready_issue_year
    double k_policy_count
    i64 k_duration_mth_init
    bint ready_duration_mth_init
    double k_pols_if_init
    bint ready_pols_if_init
    bint k_is_generational
    bint ready_is_generational
    bint k_is_formula_basis
    bint ready_is_formula_basis
    i64 k_purchase_rate_dp
    bint ready_purchase_rate_dp
    double k_cum_premium_pp_init
    i64 k_income_start_mth_init
    bint ready_income_start_mth_init
    i64 k_adjust_mth
    bint ready_adjust_mth
    i64 k_adjust_start_mth
    bint ready_adjust_start_mth
    i64 k_income_start_mth
    bint ready_income_start_mth
    double k_cum_premium_payout
    bint ready_cum_premium_payout
    i64 k_t_entry
    bint ready_t_entry
    i64 k_horizon_mths
    double k_repricing_rate
    double k_guarantee_mths_pricing_init
    double k_guarantee_mths_pricing
    bint ready_guarantee_mths_pricing
    double k_payout_factor_calc
    bint ready_payout_factor_calc
    double k_payout_factor
    bint ready_payout_factor
    double k_adjust_income_factor
    bint ready_adjust_income_factor
    double k_annual_income_init
    double k_annual_income_payout
    bint ready_annual_income_payout
    i64 k_certain_mths_refund
    bint ready_certain_mths_refund
    i64 k_certain_mths_eff
    bint ready_certain_mths_eff
    i64 k_stop_mth
    bint ready_stop_mth
    i64 k_accel_mth
    bint ready_accel_mth
    i64 k_commute_mth
    bint ready_commute_mth
    double k_commute_frac
    i64 k_proj_len
    bint ready_proj_len
    double k_surv_to_payout_init
    double k_commute_weight_init
    double k_ref_rate_shift_init
    double v_cum_premium_pp
    double r_cum_premium_pp[2]
    double v_lives_if_1
    double r_lives_if_1[2]
    double v_lives_if_2
    double r_lives_if_2[2]
    double v_lives_if_last
    double r_lives_if_last[2]
    double v_lives_death_last
    bint done_lives_death_last
    double v_pols_if
    double v_payment_factor_life
    bint done_payment_factor_life
    double v_payout_survival
    double r_payout_survival[2]
    double v_payment_factor
    bint done_payment_factor
    double v_commutation_survival
    double r_commutation_survival[2]
    double v_commute_weight
    double r_commute_weight[2]
    double v_commutations
    double r_commutations[2]
    double v_annuity_payments
    double v_claim_pp_DEATH
    double r_claim_pp_DEATH[2]
    double v_claims_DEATH
    bint done_claims_DEATH
    double v_claims_REFUND
    bint done_claims_REFUND
    double v_claims_ALL
    double v_premiums
    double r_premiums[2]
    double v_inflation_factor
    double v_expenses
    double r_expenses[2]
    double v_liability_outgo
    double v_liability_cf
    double v_net_cf
    i64 time_premium_pp
    double value_premium_pp
    i64 time_duration_mth
    i64 value_duration_mth
    i64 time_is_active
    bint value_is_active
    i64 time_duration
    i64 value_duration
    i64 time_policy_year
    i64 value_policy_year
    i64 time_mort_rate_1
    double value_mort_rate_1
    i64 time_mort_rate_2
    double value_mort_rate_2
    i64 time_mort_rate_mth_1
    double value_mort_rate_mth_1
    i64 time_mort_rate_mth_2
    double value_mort_rate_mth_2
    i64 time_pols_if_at_BEF_DECR
    double value_pols_if_at_BEF_DECR
    i64 time_pols_if_at_BEF_NB
    double value_pols_if_at_BEF_NB
    i64 time_pols_new_biz
    double value_pols_new_biz
    i64 time_is_payout
    bint value_is_payout
    i64 time_is_payment_mth
    bint value_is_payment_mth
    i64 time_payment_surv_mth
    i64 value_payment_surv_mth
    i64 time_annuity_pp_sched
    double value_annuity_pp_sched
    i64 time_certain_floor
    double value_certain_floor
    i64 time_refund_balance
    double value_refund_balance
    i64 time_accel_blackout
    bint value_accel_blackout
    i64 time_commute_frac_cum
    double value_commute_frac_cum
    i64 time_commute_disc_rate
    double value_commute_disc_rate
    i64 time_commuted_value
    double value_commuted_value
    i64 time_annuity_pp
    double value_annuity_pp
    i64 time_annuity_pp_paid
    double value_annuity_pp_paid
    i64 time_claim_pp_REFUND
    double value_claim_pp_REFUND
    bint memo_valid_cum_annuity_pp[1447]
    double memo_value_cum_annuity_pp[1447]
    bint memo_valid_annuity_pp_sched_pm[1447]
    double memo_value_annuity_pp_sched_pm[1447]
    bint memo_valid_purchase_rate[1447]
    double memo_value_purchase_rate[1447]
    bint memo_valid_rop_factor[1447]
    double memo_value_rop_factor[1447]
    bint memo_valid_lives_if_last_pm[1447]
    double memo_value_lives_if_last_pm[1447]
    bint memo_valid_lives_if_pm[4341]
    double memo_value_lives_if_pm[4341]
    bint memo_valid_mort_rate_mth_py[369]
    double memo_value_mort_rate_mth_py[369]
    bint memo_valid_annuity_factor_at[4341]
    double memo_value_annuity_factor_at[4341]

cdef inline double h_cum_premium_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_cum_premium_pp[month & 1]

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

cdef inline double h_payout_survival(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_payout_survival[month & 1]

cdef inline double h_commutation_survival(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_commutation_survival[month & 1]

cdef inline double h_commute_weight(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_commute_weight[month & 1]

cdef inline double h_commutations(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_commutations[month & 1]

cdef inline double h_claim_pp_DEATH(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_claim_pp_DEATH[month & 1]

cdef inline double h_premiums(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_premiums[month & 1]

cdef inline double h_expenses(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_expenses[month & 1]
cdef inline bint constant_is_joint(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_joint[nd]) != (<i64>0))

cdef inline double constant_survivor_pct(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_survivor_pct[nd]

cdef inline bint constant_is_trigger_either(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_reduction_trigger[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    return ((b.v_is_trigger_either[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_trigger_either(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_trigger_either:
        s.k_is_trigger_either = constant_is_trigger_either(b, nd, s, 0)
        s.ready_is_trigger_either = True
    return s.k_is_trigger_either

cdef inline bint constant_is_life_only(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_income_form[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 2
        return 0
    return ((b.v_is_life_only[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_life_only(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_life_only:
        s.k_is_life_only = constant_is_life_only(b, nd, s, 0)
        s.ready_is_life_only = True
    return s.k_is_life_only

cdef inline bint constant_is_cash_refund(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_income_form[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 3
        return 0
    return ((b.v_is_cash_refund[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_cash_refund(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_cash_refund:
        s.k_is_cash_refund = constant_is_cash_refund(b, nd, s, 0)
        s.ready_is_cash_refund = True
    return s.k_is_cash_refund

cdef inline bint constant_is_installment_refund(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_income_form[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 4
        return 0
    return ((b.v_is_installment_refund[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_installment_refund(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_installment_refund:
        s.k_is_installment_refund = constant_is_installment_refund(b, nd, s, 0)
        s.ready_is_installment_refund = True
    return s.k_is_installment_refund

cdef inline bint constant_is_period_certain(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_income_form[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 5
        return 0
    return ((b.v_is_period_certain[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_period_certain(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_period_certain:
        s.k_is_period_certain = constant_is_period_certain(b, nd, s, 0)
        s.ready_is_period_certain = True
    return s.k_is_period_certain

cdef inline bint constant_is_rop(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_db_form[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 6
        return 0
    return ((b.v_is_rop[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_rop(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_rop:
        s.k_is_rop = constant_is_rop(b, nd, s, 0)
        s.ready_is_rop = True
    return s.k_is_rop

cdef inline i64 constant_certain_period(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_certain_period_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 7
        return 0
    return b.v_certain_period[nd]

cdef inline i64 lazy_constant_certain_period(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_certain_period:
        s.k_certain_period = constant_certain_period(b, nd, s, 0)
        s.ready_certain_period = True
    return s.k_certain_period

cdef inline i64 constant_payment_freq(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_frequency_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 8
        return 0
    if (((b.v_frequency[nd]) == (<i64>12)) or ((b.v_frequency[nd]) == (<i64>4)) or ((b.v_frequency[nd]) == (<i64>2)) or ((b.v_frequency[nd]) == (<i64>1))):
        return b.v_frequency[nd]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 8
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
            s.cell_error = 9
        return 0
    return ((b.v_is_arrears[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_arrears(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_arrears:
        s.k_is_arrears = constant_is_arrears(b, nd, s, 0)
        s.ready_is_arrears = True
    return s.k_is_arrears

cdef inline double constant_cola_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_cola_rate[nd]

cdef inline i64 constant_issue_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_issue_year_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 10
        return 0
    return b.v_issue_year[nd]

cdef inline i64 lazy_constant_issue_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_issue_year:
        s.k_issue_year = constant_issue_year(b, nd, s, 0)
        s.ready_issue_year = True
    return s.k_issue_year

cdef inline double constant_policy_count(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_count[nd]

cdef inline i64 constant_duration_mth_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_duration_mth_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 11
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

cdef inline bint constant_is_generational(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_mort_basis[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 12
        return 0
    return ((b.v_is_generational[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_generational(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_generational:
        s.k_is_generational = constant_is_generational(b, nd, s, 0)
        s.ready_is_generational = True
    return s.k_is_generational

cdef inline bint constant_is_formula_basis(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_factor_basis[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 13
        return 0
    return ((b.v_is_formula_basis[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_formula_basis(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_formula_basis:
        s.k_is_formula_basis = constant_is_formula_basis(b, nd, s, 0)
        s.ready_is_formula_basis = True
    return s.k_is_formula_basis

cdef inline i64 constant_purchase_rate_dp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_purchase_rate_dp_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 14
        return 0
    return b.v_purchase_rate_dp[nd]

cdef inline i64 lazy_constant_purchase_rate_dp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_purchase_rate_dp:
        s.k_purchase_rate_dp = constant_purchase_rate_dp(b, nd, s, 0)
        s.ready_purchase_rate_dp = True
    return s.k_purchase_rate_dp

cdef inline double constant_cum_premium_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_cum_premium_pp_init[nd]

cdef inline i64 constant_income_start_mth_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_income_start_mth_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 15
        return 0
    return b.v_income_start_mth[nd]

cdef inline i64 lazy_constant_income_start_mth_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_income_start_mth_init:
        s.k_income_start_mth_init = constant_income_start_mth_init(b, nd, s, 0)
        s.ready_income_start_mth_init = True
    return s.k_income_start_mth_init

cdef inline i64 constant_adjust_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_adjust_mth_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 16
        return 0
    return b.v_adjust_mth[nd]

cdef inline i64 lazy_constant_adjust_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_adjust_mth:
        s.k_adjust_mth = constant_adjust_mth(b, nd, s, 0)
        s.ready_adjust_mth = True
    return s.k_adjust_mth

cdef inline i64 constant_adjust_start_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_adjust_start_mth_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 17
        return 0
    return b.v_adjust_start_mth[nd]

cdef inline i64 lazy_constant_adjust_start_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_adjust_start_mth:
        s.k_adjust_start_mth = constant_adjust_start_mth(b, nd, s, 0)
        s.ready_adjust_start_mth = True
    return s.k_adjust_start_mth

cdef inline i64 constant_income_start_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (lazy_constant_income_start_mth_init(b, nd, s, 0) if ((lazy_constant_adjust_mth(b, nd, s, 0)) < (<i64>0)) else lazy_constant_adjust_start_mth(b, nd, s, 0))

cdef inline i64 lazy_constant_income_start_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_income_start_mth:
        s.k_income_start_mth = constant_income_start_mth(b, nd, s, 0)
        s.ready_income_start_mth = True
    return s.k_income_start_mth

cdef inline double constant_cum_premium_payout(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_k = 0
    cdef double l_total = 0
    l_total = s.k_cum_premium_pp_init
    for l_k in range(max_i(lazy_constant_duration_mth_init(b, nd, s, 0), <i64>0), (<i64>(<u64>(lazy_constant_income_start_mth(b, nd, s, 0)) + <u64>(<i64>1))), 1):
        l_total = ((l_total) + (call_keyed_premium_pm(b, nd, s, t, l_k)))
    return l_total

cdef inline double lazy_constant_cum_premium_payout(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_cum_premium_payout:
        s.k_cum_premium_payout = constant_cum_premium_payout(b, nd, s, 0)
        s.ready_cum_premium_payout = True
    return s.k_cum_premium_payout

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

cdef inline double constant_repricing_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return 0.0475

cdef inline double constant_guarantee_mths_pricing_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_guarantee_mths_pricing_init[nd]

cdef inline double constant_guarantee_mths_pricing(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l__ = 0
    cdef double l_a = 0
    cdef double l_added = 0
    cdef bint l_adv = 0
    cdef double l_cert = 0
    cdef double l_comp = 0
    cdef double l_cp = 0
    cdef double l_dlt = 0
    cdef bint l_either = 0
    cdef i64 l_horizon = 0
    cdef double l_inc = 0
    cdef i64 l_j = 0
    cdef bint l_jt = 0
    cdef double l_l1 = 0
    cdef double l_l1f = 0
    cdef double l_l2 = 0
    cdef double l_l2f = 0
    cdef double l_lf = 0
    cdef i64 l_m = 0
    cdef double l_n = 0
    cdef i64 l_off = 0
    cdef double l_p1 = 0
    cdef double l_p2 = 0
    cdef double l_p_start = 0
    cdef i64 l_pay = 0
    cdef double l_pk = 0
    cdef i64 l_prem_last = 0
    cdef double l_q1 = 0
    cdef double l_q2 = 0
    cdef i64 l_s = 0
    cdef i64 l_start = 0
    cdef i64 l_step = 0
    cdef i64 l_tk = 0
    cdef double l_v = 0
    cdef double l_x = 0
    cdef i64 l_y = 0
    if lazy_constant_is_period_certain(b, nd, s, 0):
        return (<double>((<i64>(<u64>(<i64>12) * <u64>(lazy_constant_certain_period(b, nd, s, 0))))))
    if lazy_constant_is_life_only(b, nd, s, 0):
        return 0.0
    if ((lazy_constant_duration_mth_init(b, nd, s, 0)) > (<i64>0)):
        return s.k_guarantee_mths_pricing_init
    l_prem_last = b.v_premium_last[nd]
    l_cp = 0.0
    l_comp = 0.0
    for l_tk in range(<i64>0, (<i64>(<u64>(l_prem_last) + <u64>(<i64>1))), 1):
        if ((b.v_premium_rows[nd + b.nrows * ix_(&s.err, l_tk, 61)]) > (<i64>0)):
            l_x = call_keyed_premium_pm(b, nd, s, t, l_tk)
            l_added = ((l_cp) + (l_x))
            if ((fabs(l_cp)) >= (fabs(l_x))):
                l_comp = ((l_comp) + (((((l_cp) - (l_added))) + (l_x))))
            else:
                l_comp = ((l_comp) + (((((l_x) - (l_added))) + (l_cp))))
            l_cp = l_added
    if (((l_comp) != (0.0)) and ((fabs(l_comp)) <= (1.7976931348623157e+308))):
        l_cp = ((l_cp) + (l_comp))
    l_n = 0.0
    for l__ in range(<i64>0, <i64>3, 1):
        l_inc = 0.0
        for l_tk in range(<i64>0, (<i64>(<u64>(l_prem_last) + <u64>(<i64>1))), 1):
            if ((b.v_premium_rows[nd + b.nrows * ix_(&s.err, l_tk, 61)]) == (<i64>0)):
                continue
            l_pk = call_keyed_premium_pm(b, nd, s, t, l_tk)
            l_start = call_keyed_income_start_mth_at(b, nd, s, t, l_tk)
            l_v = 0.954653937947494
            l_m = lazy_constant_payment_freq(b, nd, s, 0)
            l_step = floordiv_i_(&s.err, <i64>12, l_m)
            l_adv = (not (lazy_constant_is_arrears(b, nd, s, 0)))
            l_a = 0.0
            l_l1f = memo_call_keyed_lives_if_pm(b, nd, s, t, l_tk, <i64>1)
            if (not (((l_l1f) <= (0.0)))):
                l_jt = s.k_is_joint
                l_l2f = (memo_call_keyed_lives_if_pm(b, nd, s, t, l_tk, <i64>2) if l_jt else 1.0)
                l_dlt = s.k_survivor_pct
                l_either = lazy_constant_is_trigger_either(b, nd, s, 0)
                l_q1 = divc_d_(&s.err, memo_call_keyed_lives_if_pm(b, nd, s, t, l_start, <i64>1), l_l1f)
                if (l_jt and ((l_l2f) > (0.0))):
                    l_q2 = divc_d_(&s.err, memo_call_keyed_lives_if_pm(b, nd, s, t, l_start, <i64>2), l_l2f)
                    l_p_start = ((((l_q1) + (l_q2))) - (((l_q1) * (l_q2))))
                else:
                    l_p_start = l_q1
                l_horizon = s.k_horizon_mths
                l_l1 = memo_call_keyed_lives_if_pm(b, nd, s, t, l_start, <i64>1)
                l_l2 = (memo_call_keyed_lives_if_pm(b, nd, s, t, l_start, <i64>2) if l_jt else 0.0)
                l_j = l_start
                l_pay = <i64>1
                while True:
                    l_off = ((<i64>(<u64>((<i64>(<u64>(l_pay) - <u64>(<i64>1)))) * <u64>(l_step))) if l_adv else (<i64>(<u64>(l_pay) * <u64>(l_step))))
                    l_s = (<i64>(<u64>(l_start) + <u64>(l_off)))
                    if ((l_s) > (l_horizon)):
                        break
                    while ((l_j) < (l_s)):
                        l_y = (<i64>(<u64>(floordiv_i_(&s.err, l_j, <i64>12)) + <u64>(<i64>1)))
                        l_l1 = ((l_l1) * (((1.0) - (memo_call_keyed_mort_rate_mth_py(b, nd, s, t, l_y, <i64>1)))))
                        if l_jt:
                            l_l2 = ((l_l2) * (((1.0) - (memo_call_keyed_mort_rate_mth_py(b, nd, s, t, l_y, <i64>2)))))
                        l_j = (<i64>(<u64>(l_j) + <u64>(<i64>1)))
                    l_cert = (l_p_start if (((<double>((<i64>(<u64>(l_pay) * <u64>(l_step)))))) <= (l_n)) else 0.0)
                    l_p1 = divc_d_(&s.err, l_l1, l_l1f)
                    if (l_jt and ((l_l2f) > (0.0))):
                        l_p2 = divc_d_(&s.err, l_l2, l_l2f)
                        if l_either:
                            l_lf = ((((l_p1) * (l_p2))) + (((l_dlt) * (((((l_p1) + (l_p2))) - (((((2.0) * (l_p1))) * (l_p2))))))))
                        else:
                            l_lf = ((l_p1) + (((((l_dlt) * (((1.0) - (l_p1))))) * (l_p2))))
                    else:
                        l_lf = l_p1
                    l_a = ((l_a) + (((((divc_d_(&s.err, 1.0, (<double>(l_m)))) * (pow_d_(&s.err, l_v, (((<double>((<i64>(<u64>(l_s) - <u64>(l_tk)))))) / (12.0)))))) * (max_d(l_cert, l_lf)))))
                    l_pay = (<i64>(<u64>(l_pay) + <u64>(<i64>1)))
            if ((l_a) > (0.0)):
                l_inc = ((l_inc) + (divc_d_(&s.err, ((l_pk) * (((0.94) - (memo_call_keyed_rop_factor(b, nd, s, t, l_tk))))), l_a)))
        if ((l_inc) <= (0.0)):
            return 0.0
        l_n = divc_d_(&s.err, ((12.0) * (l_cp)), l_inc)
    return l_n

cdef inline double lazy_constant_guarantee_mths_pricing(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_guarantee_mths_pricing:
        s.k_guarantee_mths_pricing = constant_guarantee_mths_pricing(b, nd, s, 0)
        s.ready_guarantee_mths_pricing = True
    return s.k_guarantee_mths_pricing

cdef inline double constant_payout_factor_calc(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return memo_call_keyed_annuity_factor_at(b, nd, s, t, lazy_constant_income_start_mth(b, nd, s, 0), <i64>0)

cdef inline double lazy_constant_payout_factor_calc(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_payout_factor_calc:
        s.k_payout_factor_calc = constant_payout_factor_calc(b, nd, s, 0)
        s.ready_payout_factor_calc = True
    return s.k_payout_factor_calc

cdef inline double constant_payout_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_form = 0
    cdef i64 l_i = 0
    cdef i64 l_rows = 0
    cdef i64 l_x = 0
    if lazy_constant_is_formula_basis(b, nd, s, 0):
        return lazy_constant_payout_factor_calc(b, nd, s, 0)
    if lazy_constant_is_life_only(b, nd, s, 0):
        l_form = <i64>1
    else:
        if lazy_constant_is_cash_refund(b, nd, s, 0):
            l_form = <i64>2
        else:
            if lazy_constant_is_installment_refund(b, nd, s, 0):
                l_form = <i64>3
            else:
                l_form = <i64>4
    l_x = (<i64>(<u64>(call_keyed_age_at_entry(b, nd, s, t, <i64>1)) + <u64>(floordiv_i_(&s.err, lazy_constant_income_start_mth(b, nd, s, 0), <i64>12))))
    l_rows = b.v_payout_factor_count
    for l_i in range(<i64>0, l_rows, 1):
        if (((b.v_payout_income_start_age[1 * ix_(&s.err, l_i, 4)]) == (l_x)) and ((b.v_payout_sex[1 * ix_(&s.err, l_i, 4)]) == (b.v_payout_schedule[nd])) and ((b.v_payout_form_code[1 * ix_(&s.err, l_i, 4)]) == (l_form))):
            return b.v_payout_factor_value[1 * ix_(&s.err, l_i, 4)]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 18
    return 0

cdef inline double lazy_constant_payout_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_payout_factor:
        s.k_payout_factor = constant_payout_factor(b, nd, s, 0)
        s.ready_payout_factor = True
    return s.k_payout_factor

cdef inline double constant_adjust_income_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_a = 0
    cdef double l_new = 0
    cdef double l_old = 0
    l_a = lazy_constant_adjust_mth(b, nd, s, 0)
    if ((l_a) < (<i64>0)):
        return 1.0
    l_old = memo_call_keyed_annuity_factor_at(b, nd, s, t, l_a, <i64>1)
    l_new = memo_call_keyed_annuity_factor_at(b, nd, s, t, l_a, <i64>2)
    if ((l_new) <= (0.0)):
        return 1.0
    return divc_d_(&s.err, l_old, l_new)

cdef inline double lazy_constant_adjust_income_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_adjust_income_factor:
        s.k_adjust_income_factor = constant_adjust_income_factor(b, nd, s, 0)
        s.ready_adjust_income_factor = True
    return s.k_adjust_income_factor

cdef inline double constant_annual_income_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_annual_income_init[nd]

cdef inline double constant_annual_income_payout(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_a = 0
    cdef double l_b = 0
    cdef i64 l_k = 0
    cdef double l_p = 0
    l_b = s.k_annual_income_init
    l_a = lazy_constant_adjust_mth(b, nd, s, 0)
    for l_k in range(max_i(lazy_constant_duration_mth_init(b, nd, s, 0), <i64>0), (<i64>(<u64>(lazy_constant_income_start_mth(b, nd, s, 0)) + <u64>(<i64>1))), 1):
        if ((l_k) == (l_a)):
            l_b = ((l_b) * (lazy_constant_adjust_income_factor(b, nd, s, 0)))
        l_p = call_keyed_premium_pm(b, nd, s, t, l_k)
        if ((l_p) != (0.0)):
            l_b = ((l_b) + (((l_p) * (memo_call_keyed_purchase_rate(b, nd, s, t, l_k)))))
    return l_b

cdef inline double lazy_constant_annual_income_payout(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_annual_income_payout:
        s.k_annual_income_payout = constant_annual_income_payout(b, nd, s, 0)
        s.ready_annual_income_payout = True
    return s.k_annual_income_payout

cdef inline i64 constant_certain_mths_refund(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_cp = 0
    cdef i64 l_k = 0
    cdef i64 l_last = 0
    cdef i64 l_step = 0
    cdef i64 l_t0 = 0
    l_t0 = lazy_constant_income_start_mth(b, nd, s, 0)
    l_cp = lazy_constant_cum_premium_payout(b, nd, s, 0)
    l_step = floordiv_i_(&s.err, <i64>12, lazy_constant_payment_freq(b, nd, s, 0))
    l_k = ((<i64>(<u64>((<i64>(<u64>(l_t0) + <u64>(l_step)))) - <u64>(<i64>1))) if lazy_constant_is_arrears(b, nd, s, 0) else l_t0)
    l_last = s.k_horizon_mths
    while ((l_k) <= (l_last)):
        if ((memo_call_keyed_cum_annuity_pp(b, nd, s, t, l_k)) >= (l_cp)):
            return (<i64>(<u64>((<i64>(<u64>(l_k) - <u64>(l_t0)))) + <u64>(<i64>1)))
        l_k = (<i64>(<u64>(l_k) + <u64>(l_step)))
    return max_i(<i64>0, (<i64>(<u64>(l_last) - <u64>(l_t0))))

cdef inline i64 lazy_constant_certain_mths_refund(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_certain_mths_refund:
        s.k_certain_mths_refund = constant_certain_mths_refund(b, nd, s, 0)
        s.ready_certain_mths_refund = True
    return s.k_certain_mths_refund

cdef inline i64 constant_certain_mths_eff(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if lazy_constant_is_period_certain(b, nd, s, 0):
        return (<i64>(<u64>(<i64>12) * <u64>(lazy_constant_certain_period(b, nd, s, 0))))
    if lazy_constant_is_installment_refund(b, nd, s, 0):
        return lazy_constant_certain_mths_refund(b, nd, s, 0)
    return <i64>0

cdef inline i64 lazy_constant_certain_mths_eff(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_certain_mths_eff:
        s.k_certain_mths_eff = constant_certain_mths_eff(b, nd, s, 0)
        s.ready_certain_mths_eff = True
    return s.k_certain_mths_eff

cdef inline i64 constant_stop_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_cap = 0
    l_cap = <i64>1440
    if ((call_keyed_age_at_entry(b, nd, s, t, <i64>1)) < (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 19
        return 0
    if (s.k_is_joint and ((call_keyed_age_at_entry(b, nd, s, t, <i64>2)) < (<i64>0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 19
        return 0
    if ((lazy_constant_income_start_mth_init(b, nd, s, 0)) > (l_cap)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 19
        return 0
    if ((lazy_constant_income_start_mth(b, nd, s, 0)) > (l_cap)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 19
        return 0
    if (lazy_constant_is_period_certain(b, nd, s, 0) and (((<i64>(<u64>(lazy_constant_income_start_mth(b, nd, s, 0)) + <u64>((<i64>(<u64>(<i64>12) * <u64>(lazy_constant_certain_period(b, nd, s, 0)))))))) > (l_cap))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 19
        return 0
    return max_i(s.k_horizon_mths, (<i64>(<u64>(lazy_constant_income_start_mth(b, nd, s, 0)) + <u64>(lazy_constant_certain_mths_eff(b, nd, s, 0)))))

cdef inline i64 lazy_constant_stop_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_stop_mth:
        s.k_stop_mth = constant_stop_mth(b, nd, s, 0)
        s.ready_stop_mth = True
    return s.k_stop_mth

cdef inline i64 constant_accel_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_accel_mth_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 20
        return 0
    return b.v_accel_mth[nd]

cdef inline i64 lazy_constant_accel_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_accel_mth:
        s.k_accel_mth = constant_accel_mth(b, nd, s, 0)
        s.ready_accel_mth = True
    return s.k_accel_mth

cdef inline i64 constant_commute_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_commute_mth_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 21
        return 0
    return b.v_commute_mth[nd]

cdef inline i64 lazy_constant_commute_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_commute_mth:
        s.k_commute_mth = constant_commute_mth(b, nd, s, 0)
        s.ready_commute_mth = True
    return s.k_commute_mth

cdef inline double constant_commute_frac(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_commute_frac[nd]

cdef inline i64 constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_a = 0
    cdef i64 l_c = 0
    cdef i64 l_d = 0
    cdef bint l_dead = 0
    cdef i64 l_end = 0
    cdef i64 l_n = 0
    cdef i64 l_start = 0
    l_d = lazy_constant_duration_mth_init(b, nd, s, 0)
    l_n = (<i64>(<u64>(lazy_constant_stop_mth(b, nd, s, 0)) - <u64>(l_d)))
    if ((l_n) <= (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 22
        return 0
    if ((l_d) > (<i64>0)):
        l_dead = (not ((((call_keyed_lives_if_init(b, nd, s, t, <i64>1)) > (0.0)) or (s.k_is_joint and ((call_keyed_lives_if_init(b, nd, s, t, <i64>2)) > (0.0))))))
        l_start = lazy_constant_income_start_mth(b, nd, s, 0)
        l_end = (<i64>(<u64>(l_start) + <u64>(lazy_constant_certain_mths_eff(b, nd, s, 0))))
        if (l_dead and ((l_d) <= (l_start))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 22
            return 0
        if (l_dead and ((l_d) >= (l_end)) and ((l_end) > (l_start))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 22
            return 0
        if (l_dead and ((l_d) >= (l_end))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 22
            return 0
    l_a = lazy_constant_accel_mth(b, nd, s, 0)
    l_c = lazy_constant_commute_mth(b, nd, s, 0)
    if ((((<i64>0) <= (l_c)) and ((l_c) <= (l_a))) and ((l_d) <= (l_a)) and ((s.k_commute_frac) > (0.0))):
        l_end = (<i64>(<u64>(lazy_constant_income_start_mth(b, nd, s, 0)) + <u64>(lazy_constant_certain_mths_eff(b, nd, s, 0))))
        if (((<i64>(<u64>(l_a) + <u64>(<i64>1)))) < (l_end)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 22
            return 0
    return l_n

cdef inline i64 lazy_constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_proj_len:
        s.k_proj_len = constant_proj_len(b, nd, s, 0)
        s.ready_proj_len = True
    return s.k_proj_len

cdef inline double constant_surv_to_payout_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_surv_to_payout_init[nd]

cdef inline double constant_commute_weight_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_commute_weight_init[nd]

cdef inline double constant_ref_rate_shift_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_ref_rate_shift_init[nd]

cdef inline double phase_cum_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_prev = (h_cum_premium_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (lazy_constant_t_entry(b, nd, s, 0))) else s.k_cum_premium_pp_init)
    return ((l_prev) + (cached_premium_pp(b, nd, s, t)))

cdef inline double phase_lives_if_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((t) < (lazy_constant_t_entry(b, nd, s, 0))):
        return 0.0
    if ((t) == (lazy_constant_t_entry(b, nd, s, 0))):
        return call_keyed_lives_if_init(b, nd, s, t, <i64>1)
    return ((h_lives_if_1(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) * (((1.0) - (call_pure_mort_rate_mth_1(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))

cdef inline double phase_lives_if_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.k_is_joint)):
        return 0.0
    if ((t) < (lazy_constant_t_entry(b, nd, s, 0))):
        return 0.0
    if ((t) == (lazy_constant_t_entry(b, nd, s, 0))):
        return call_keyed_lives_if_init(b, nd, s, t, <i64>2)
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

cdef inline double phase_pols_if(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return ((cached_pols_if_at_BEF_DECR(b, nd, s, t)) * (s.v_lives_if_last))

cdef inline double phase_payment_factor_life(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_d = 0
    cdef double l_l1 = 0
    cdef double l_l2 = 0
    cdef i64 l_s = 0
    if (not (cached_is_payout(b, nd, s, t))):
        return 0.0
    l_s = cached_payment_surv_mth(b, nd, s, t)
    l_l1 = h_lives_if_1(s, l_s, t + (1))
    if (not (s.k_is_joint)):
        return l_l1
    l_l2 = h_lives_if_2(s, l_s, t + (1))
    l_d = s.k_survivor_pct
    if lazy_constant_is_trigger_either(b, nd, s, 0):
        return ((((l_l1) * (l_l2))) + (((l_d) * (((((l_l1) + (l_l2))) - (((((2.0) * (l_l1))) * (l_l2))))))))
    return ((l_l1) + (((((l_d) * (((1.0) - (l_l1))))) * (l_l2))))

cdef inline double conditional_payment_factor_life(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_payment_factor_life:
        s.v_payment_factor_life = phase_payment_factor_life(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_payment_factor_life = True
    return s.v_payment_factor_life

cdef inline double phase_payout_survival(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((lazy_constant_duration_mth_init(b, nd, s, 0)) > (lazy_constant_income_start_mth(b, nd, s, 0))):
        return s.k_surv_to_payout_init
    if ((cached_duration_mth(b, nd, s, t)) <= (lazy_constant_income_start_mth(b, nd, s, 0))):
        return s.v_lives_if_last
    return h_payout_survival(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))

cdef inline double phase_payment_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_c = 0
    cdef double l_floor = 0
    l_c = cached_certain_floor(b, nd, s, t)
    l_floor = (((l_c) * (h_payout_survival(s, t, t + (1)))) if ((l_c) > (0.0)) else 0.0)
    return max_d(l_floor, conditional_payment_factor_life(b, nd, s, t + (0)))

cdef inline double conditional_payment_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_payment_factor:
        s.v_payment_factor = phase_payment_factor(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_payment_factor = True
    return s.v_payment_factor

cdef inline double phase_commutation_survival(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_month = 0
    l_month = lazy_constant_commute_mth(b, nd, s, 0)
    if ((l_month) < (<i64>0)):
        return 0.0
    if ((l_month) < (lazy_constant_duration_mth_init(b, nd, s, 0))):
        return s.k_commute_weight_init
    if ((cached_duration_mth(b, nd, s, t)) <= (l_month)):
        return s.v_lives_if_last
    return h_commutation_survival(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))

cdef inline double phase_commute_weight(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_c = 0
    l_c = lazy_constant_commute_mth(b, nd, s, 0)
    if (((l_c) < (<i64>0)) or ((cached_duration_mth(b, nd, s, t)) < (l_c)) or ((cached_certain_floor(b, nd, s, t)) == (0.0))):
        return 0.0
    if ((l_c) < (lazy_constant_duration_mth_init(b, nd, s, 0))):
        return s.k_commute_weight_init
    return s.v_commutation_survival

cdef inline double phase_commutations(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return ((((cached_pols_if_at_BEF_DECR(b, nd, s, t)) * (s.v_lives_if_last))) * (cached_commuted_value(b, nd, s, t)))

cdef inline double phase_annuity_payments(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_a = 0
    cdef double l_c = 0
    cdef double l_floor = 0
    cdef double l_life = 0
    cdef double l_pols = 0
    cdef double l_total = 0
    cdef double l_w = 0
    l_w = h_commute_weight(s, t, t + (1))
    l_pols = cached_pols_if_at_BEF_DECR(b, nd, s, t)
    l_total = ((l_pols) * (((((cached_annuity_pp(b, nd, s, t)) * (((conditional_payment_factor(b, nd, s, t + (0))) - (l_w))))) + (((cached_annuity_pp_paid(b, nd, s, t)) * (l_w))))))
    l_a = lazy_constant_accel_mth(b, nd, s, 0)
    if (((l_a) >= (<i64>0)) and cached_is_active(b, nd, s, t) and ((cached_duration_mth(b, nd, s, t)) == (l_a))):
        l_life = conditional_payment_factor_life(b, nd, s, t + (0))
        l_c = call_keyed_certain_floor_pm(b, nd, s, t, (<i64>(<u64>(l_a) + <u64>(<i64>1))))
        l_floor = (((l_c) * (h_payout_survival(s, t, t + (1)))) if ((l_c) > (0.0)) else 0.0)
        l_total = ((l_total) + (((((l_pols) * (memo_call_keyed_annuity_pp_sched_pm(b, nd, s, t, (<i64>(<u64>(l_a) + <u64>(<i64>1))))))) * (max_d(l_floor, l_life)))))
        l_c = call_keyed_certain_floor_pm(b, nd, s, t, (<i64>(<u64>(l_a) + <u64>(<i64>2))))
        l_floor = (((l_c) * (h_payout_survival(s, t, t + (1)))) if ((l_c) > (0.0)) else 0.0)
        l_total = ((l_total) + (((((l_pols) * (memo_call_keyed_annuity_pp_sched_pm(b, nd, s, t, (<i64>(<u64>(l_a) + <u64>(<i64>2))))))) * (max_d(l_floor, l_life)))))
        l_c = call_keyed_certain_floor_pm(b, nd, s, t, (<i64>(<u64>(l_a) + <u64>(<i64>3))))
        l_floor = (((l_c) * (h_payout_survival(s, t, t + (1)))) if ((l_c) > (0.0)) else 0.0)
        l_total = ((l_total) + (((((l_pols) * (memo_call_keyed_annuity_pp_sched_pm(b, nd, s, t, (<i64>(<u64>(l_a) + <u64>(<i64>3))))))) * (max_d(l_floor, l_life)))))
        l_c = call_keyed_certain_floor_pm(b, nd, s, t, (<i64>(<u64>(l_a) + <u64>(<i64>4))))
        l_floor = (((l_c) * (h_payout_survival(s, t, t + (1)))) if ((l_c) > (0.0)) else 0.0)
        l_total = ((l_total) + (((((l_pols) * (memo_call_keyed_annuity_pp_sched_pm(b, nd, s, t, (<i64>(<u64>(l_a) + <u64>(<i64>4))))))) * (max_d(l_floor, l_life)))))
        l_c = call_keyed_certain_floor_pm(b, nd, s, t, (<i64>(<u64>(l_a) + <u64>(<i64>5))))
        l_floor = (((l_c) * (h_payout_survival(s, t, t + (1)))) if ((l_c) > (0.0)) else 0.0)
        l_total = ((l_total) + (((((l_pols) * (memo_call_keyed_annuity_pp_sched_pm(b, nd, s, t, (<i64>(<u64>(l_a) + <u64>(<i64>5))))))) * (max_d(l_floor, l_life)))))
    return l_total

cdef inline double phase_claim_pp_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (cached_is_active(b, nd, s, t))) or cached_is_payout(b, nd, s, t) or (not (lazy_constant_is_rop(b, nd, s, 0)))):
        return 0.0
    return s.v_cum_premium_pp

cdef inline double phase_claims_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((cached_pols_if_at_BEF_DECR(b, nd, s, t)) * (conditional_lives_death_last(b, nd, s, t + (0))))) * (h_claim_pp_DEATH(s, t, t + (1))))

cdef inline double conditional_claims_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_claims_DEATH:
        s.v_claims_DEATH = phase_claims_DEATH(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_claims_DEATH = True
    return s.v_claims_DEATH

cdef inline double phase_claims_REFUND(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((cached_pols_if_at_BEF_DECR(b, nd, s, t)) * (conditional_lives_death_last(b, nd, s, t + (0))))) * (cached_claim_pp_REFUND(b, nd, s, t)))

cdef inline double conditional_claims_REFUND(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_claims_REFUND:
        s.v_claims_REFUND = phase_claims_REFUND(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_claims_REFUND = True
    return s.v_claims_REFUND

cdef inline double phase_claims_ALL(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((conditional_claims_DEATH(b, nd, s, t + (0))) + (conditional_claims_REFUND(b, nd, s, t + (0))))

cdef inline double phase_premiums(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((cached_pols_if_at_BEF_DECR(b, nd, s, t)) * (cached_premium_pp(b, nd, s, t)))) * (s.v_lives_if_last))

cdef inline double phase_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return pow_d_(&s.err, 1.025, (<double>(floordiv_i_(&s.err, t, <i64>12))))

cdef inline double phase_expenses(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((4.166666666666667) * (s.v_inflation_factor))) * (s.v_pols_if))

cdef inline double phase_liability_outgo(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((((s.v_annuity_payments) + (s.v_claims_ALL))) + (h_commutations(s, t, t + (1))))) + (h_expenses(s, t, t + (1))))

cdef inline double phase_liability_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_liability_outgo) - (h_premiums(s, t, t + (1))))

cdef inline double phase_net_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((h_premiums(s, t, t + (1))) - (s.v_liability_outgo))

cdef inline double call_pure_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return call_keyed_premium_pm(b, nd, s, t, cached_duration_mth(b, nd, s, t))

cdef inline double cached_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_premium_pp != t:
        s.value_premium_pp = call_pure_premium_pp(b, nd, s, t)
        s.time_premium_pp = t
    return s.value_premium_pp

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

cdef inline double call_pure_mort_rate_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return call_keyed_mort_rate_py(b, nd, s, t, cached_policy_year(b, nd, s, t), <i64>1)

cdef inline double cached_mort_rate_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_1 != t:
        s.value_mort_rate_1 = call_pure_mort_rate_1(b, nd, s, t)
        s.time_mort_rate_1 = t
    return s.value_mort_rate_1

cdef inline double call_pure_mort_rate_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return call_keyed_mort_rate_py(b, nd, s, t, cached_policy_year(b, nd, s, t), <i64>2)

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

cdef inline bint call_pure_is_payout(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (cached_is_active(b, nd, s, t) and ((cached_duration_mth(b, nd, s, t)) >= (lazy_constant_income_start_mth(b, nd, s, 0))))

cdef inline bint cached_is_payout(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_is_payout != t:
        s.value_is_payout = call_pure_is_payout(b, nd, s, t)
        s.time_is_payout = t
    return s.value_is_payout

cdef inline bint call_pure_is_payment_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (cached_is_active(b, nd, s, t) and call_keyed_is_payment_pm(b, nd, s, t, cached_duration_mth(b, nd, s, t)))

cdef inline bint cached_is_payment_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_is_payment_mth != t:
        s.value_is_payment_mth = call_pure_is_payment_mth(b, nd, s, t)
        s.time_is_payment_mth = t
    return s.value_is_payment_mth

cdef inline i64 call_pure_payment_surv_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((<i64>(<u64>(t) + <u64>(<i64>1))) if lazy_constant_is_arrears(b, nd, s, 0) else t)

cdef inline i64 cached_payment_surv_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_payment_surv_mth != t:
        s.value_payment_surv_mth = call_pure_payment_surv_mth(b, nd, s, t)
        s.time_payment_surv_mth = t
    return s.value_payment_surv_mth

cdef inline double call_pure_annuity_pp_sched(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return memo_call_keyed_annuity_pp_sched_pm(b, nd, s, t, cached_duration_mth(b, nd, s, t))

cdef inline double cached_annuity_pp_sched(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_annuity_pp_sched != t:
        s.value_annuity_pp_sched = call_pure_annuity_pp_sched(b, nd, s, t)
        s.time_annuity_pp_sched = t
    return s.value_annuity_pp_sched

cdef inline double call_pure_certain_floor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return call_keyed_certain_floor_pm(b, nd, s, t, cached_duration_mth(b, nd, s, t))

cdef inline double cached_certain_floor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_certain_floor != t:
        s.value_certain_floor = call_pure_certain_floor(b, nd, s, t)
        s.time_certain_floor = t
    return s.value_certain_floor

cdef inline double call_pure_refund_balance(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef bint l_adv = 0
    cdef i64 l_m = 0
    l_m = cached_duration_mth(b, nd, s, t)
    if ((not (cached_is_active(b, nd, s, t))) or ((l_m) < (lazy_constant_income_start_mth(b, nd, s, 0)))):
        return 0.0
    l_adv = ((not (lazy_constant_is_arrears(b, nd, s, 0))) and cached_is_payment_mth(b, nd, s, t))
    return max_d(0.0, ((lazy_constant_cum_premium_payout(b, nd, s, 0)) - (memo_call_keyed_cum_annuity_pp(b, nd, s, t, (l_m if l_adv else (<i64>(<u64>(l_m) - <u64>(<i64>1))))))))

cdef inline double cached_refund_balance(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_refund_balance != t:
        s.value_refund_balance = call_pure_refund_balance(b, nd, s, t)
        s.time_refund_balance = t
    return s.value_refund_balance

cdef inline bint call_pure_accel_blackout(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_a = 0
    l_a = lazy_constant_accel_mth(b, nd, s, 0)
    if (((l_a) < (<i64>0)) or (not (cached_is_active(b, nd, s, t)))):
        return False
    return (((l_a) < (cached_duration_mth(b, nd, s, t))) and ((cached_duration_mth(b, nd, s, t)) <= ((<i64>(<u64>((<i64>(<u64>(l_a) + <u64>(<i64>6)))) - <u64>(<i64>1))))))

cdef inline bint cached_accel_blackout(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_accel_blackout != t:
        s.value_accel_blackout = call_pure_accel_blackout(b, nd, s, t)
        s.time_accel_blackout = t
    return s.value_accel_blackout

cdef inline double call_pure_commute_frac_cum(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_c = 0
    l_c = lazy_constant_commute_mth(b, nd, s, 0)
    if (((l_c) < (<i64>0)) or (not (cached_is_active(b, nd, s, t))) or ((cached_duration_mth(b, nd, s, t)) < (l_c))):
        return 0.0
    return s.k_commute_frac

cdef inline double cached_commute_frac_cum(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_commute_frac_cum != t:
        s.value_commute_frac_cum = call_pure_commute_frac_cum(b, nd, s, t)
        s.time_commute_frac_cum = t
    return s.value_commute_frac_cum

cdef inline double call_pure_commute_disc_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_shift = 0
    l_shift = (0.0 if ((lazy_constant_t_entry(b, nd, s, 0)) == (<i64>0)) else 0.0)
    return ((((0.0475) + (max_d(0.0, ((s.k_ref_rate_shift_init) + (l_shift)))))) + (0.005))

cdef inline double cached_commute_disc_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_commute_disc_rate != t:
        s.value_commute_disc_rate = call_pure_commute_disc_rate(b, nd, s, t)
        s.time_commute_disc_rate = t
    return s.value_commute_disc_rate

cdef inline double call_pure_commuted_value(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_c = 0
    cdef double l_i = 0
    cdef double l_inst = 0
    cdef i64 l_k = 0
    cdef i64 l_m = 0
    cdef i64 l_n_eff = 0
    cdef i64 l_start = 0
    cdef double l_total = 0
    l_c = lazy_constant_commute_mth(b, nd, s, 0)
    if (((l_c) < (<i64>0)) or (not (cached_is_active(b, nd, s, t))) or ((cached_duration_mth(b, nd, s, t)) != (l_c))):
        return 0.0
    l_n_eff = lazy_constant_certain_mths_eff(b, nd, s, 0)
    if ((l_n_eff) <= (<i64>0)):
        return 0.0
    l_m = cached_duration_mth(b, nd, s, t)
    l_start = lazy_constant_income_start_mth(b, nd, s, 0)
    l_i = cached_commute_disc_rate(b, nd, s, t)
    l_total = 0.0
    for l_k in range(max_i(l_m, l_start), (<i64>(<u64>(l_start) + <u64>(l_n_eff))), 1):
        l_inst = memo_call_keyed_annuity_pp_sched_pm(b, nd, s, t, l_k)
        if ((l_inst) != (0.0)):
            l_total = ((l_total) + (((l_inst) * (pow_d_(&s.err, ((1.0) + (l_i)), (((<double>((<i64>(0 - <u64>((<i64>(<u64>(l_k) - <u64>(l_m))))))))) / (12.0)))))))
    return ((l_total) * (s.k_commute_frac))

cdef inline double cached_commuted_value(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_commuted_value != t:
        s.value_commuted_value = call_pure_commuted_value(b, nd, s, t)
        s.time_commuted_value = t
    return s.value_commuted_value

cdef inline double call_pure_annuity_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if cached_accel_blackout(b, nd, s, t):
        return 0.0
    return cached_annuity_pp_sched(b, nd, s, t)

cdef inline double cached_annuity_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_annuity_pp != t:
        s.value_annuity_pp = call_pure_annuity_pp(b, nd, s, t)
        s.time_annuity_pp = t
    return s.value_annuity_pp

cdef inline double call_pure_annuity_pp_paid(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((cached_annuity_pp(b, nd, s, t)) * (((1.0) - (((cached_commute_frac_cum(b, nd, s, t)) * (cached_certain_floor(b, nd, s, t)))))))

cdef inline double cached_annuity_pp_paid(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_annuity_pp_paid != t:
        s.value_annuity_pp_paid = call_pure_annuity_pp_paid(b, nd, s, t)
        s.time_annuity_pp_paid = t
    return s.value_annuity_pp_paid

cdef inline double call_pure_claim_pp_REFUND(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (cached_is_payout(b, nd, s, t))) or (not (lazy_constant_is_cash_refund(b, nd, s, 0)))):
        return 0.0
    return cached_refund_balance(b, nd, s, t)

cdef inline double cached_claim_pp_REFUND(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_claim_pp_REFUND != t:
        s.value_claim_pp_REFUND = call_pure_claim_pp_REFUND(b, nd, s, t)
        s.time_claim_pp_REFUND = t
    return s.value_claim_pp_REFUND

cdef inline double call_keyed_lives_if_init(Book *b, i64 nd, State *s, i64 t, i64 p_life) noexcept nogil:
    if ((p_life) == (<i64>1)):
        return b.v_lives_if_init_1[nd]
    if ((p_life) == (<i64>2)):
        return b.v_lives_if_init_2[nd]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 23
    return 0

cdef inline double call_keyed_cum_annuity_pp(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef i64 l_j = 0
    cdef double l_prev = 0
    cdef i64 l_start = 0
    cdef double l_total = 0
    l_start = lazy_constant_income_start_mth(b, nd, s, 0)
    if ((p_k) < (l_start)):
        return 0.0
    if ((p_k) == ((<i64>(<u64>(max_i(lazy_constant_duration_mth_init(b, nd, s, 0), <i64>0)) - <u64>(<i64>1))))):
        l_total = 0.0
        for l_j in range(l_start, (<i64>(<u64>(p_k) + <u64>(<i64>1))), 1):
            l_total = ((l_total) + (memo_call_keyed_annuity_pp_sched_pm(b, nd, s, t, l_j)))
        return l_total
    l_prev = (memo_call_keyed_cum_annuity_pp(b, nd, s, t, (<i64>(<u64>(p_k) - <u64>(<i64>1)))) if ((p_k) > (l_start)) else 0.0)
    return ((l_prev) + (memo_call_keyed_annuity_pp_sched_pm(b, nd, s, t, p_k)))

cdef inline double memo_call_keyed_cum_annuity_pp(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef i64 offset
    if not (0 <= p_k < 1447):
        return call_keyed_cum_annuity_pp(b, nd, s, t, p_k)
    offset = p_k * 1
    if not s.memo_valid_cum_annuity_pp[offset]:
        s.memo_value_cum_annuity_pp[offset] = call_keyed_cum_annuity_pp(b, nd, s, t, p_k)
        s.memo_valid_cum_annuity_pp[offset] = True
    return s.memo_value_cum_annuity_pp[offset]

cdef inline double call_keyed_annuity_pp_sched_pm(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    if (not (call_keyed_is_payment_pm(b, nd, s, t, p_k))):
        return 0.0
    return ((divc_d_(&s.err, lazy_constant_annual_income_payout(b, nd, s, 0), (<double>(lazy_constant_payment_freq(b, nd, s, 0))))) * (call_keyed_cola_factor_pm(b, nd, s, t, p_k)))

cdef inline double memo_call_keyed_annuity_pp_sched_pm(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef i64 offset
    if not (0 <= p_k < 1447):
        return call_keyed_annuity_pp_sched_pm(b, nd, s, t, p_k)
    offset = p_k * 1
    if not s.memo_valid_annuity_pp_sched_pm[offset]:
        s.memo_value_annuity_pp_sched_pm[offset] = call_keyed_annuity_pp_sched_pm(b, nd, s, t, p_k)
        s.memo_valid_annuity_pp_sched_pm[offset] = True
    return s.memo_value_annuity_pp_sched_pm[offset]

cdef inline bint call_keyed_is_payment_pm(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef i64 l_off = 0
    cdef i64 l_step = 0
    l_off = (<i64>(<u64>(p_k) - <u64>(lazy_constant_income_start_mth(b, nd, s, 0))))
    if ((l_off) < (<i64>0)):
        return False
    l_step = floordiv_i_(&s.err, <i64>12, lazy_constant_payment_freq(b, nd, s, 0))
    if lazy_constant_is_arrears(b, nd, s, 0):
        return ((mod_i_(&s.err, (<i64>(<u64>(l_off) + <u64>(<i64>1))), l_step)) == (<i64>0))
    return ((mod_i_(&s.err, l_off, l_step)) == (<i64>0))

cdef inline double call_keyed_cola_factor_pm(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef i64 l_d = 0
    l_d = (<i64>(<u64>(p_k) - <u64>(lazy_constant_income_start_mth(b, nd, s, 0))))
    if ((l_d) < (<i64>0)):
        return 1.0
    return pow_d_(&s.err, ((1.0) + (s.k_cola_rate)), (<double>(floordiv_i_(&s.err, l_d, <i64>12))))

cdef inline double call_keyed_premium_pm(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    if ((p_k) >= (b.v_premium_width)):
        return 0.0
    return b.v_premium_array[nd + b.nrows * ix_(&s.err, p_k, 61)]

cdef inline double call_keyed_purchase_rate(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef double l_a = 0
    cdef i64 l_dp = 0
    cdef double l_pr = 0
    l_a = call_keyed_annuity_factor_def(b, nd, s, t, p_k)
    if ((l_a) <= (0.0)):
        return 0.0
    l_pr = divc_d_(&s.err, ((0.94) - (memo_call_keyed_rop_factor(b, nd, s, t, p_k))), l_a)
    l_dp = lazy_constant_purchase_rate_dp(b, nd, s, 0)
    return (l_pr if ((l_dp) < (<i64>0)) else round_n_(&s.err, l_pr, l_dp))

cdef inline double memo_call_keyed_purchase_rate(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef i64 offset
    if not (0 <= p_k < 1447):
        return call_keyed_purchase_rate(b, nd, s, t, p_k)
    offset = p_k * 1
    if not s.memo_valid_purchase_rate[offset]:
        s.memo_value_purchase_rate[offset] = call_keyed_purchase_rate(b, nd, s, t, p_k)
        s.memo_valid_purchase_rate[offset] = True
    return s.memo_value_purchase_rate[offset]

cdef inline double call_keyed_annuity_factor_def(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef double l_disc = 0
    cdef double l_surv = 0
    if (not (lazy_constant_is_formula_basis(b, nd, s, 0))):
        if s.k_is_joint:
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 24
            return 0
        l_disc = pow_d_(&s.err, 1.0475, (-(call_keyed_deferral_yrs(b, nd, s, t, p_k))))
        l_surv = call_keyed_surv_to_income_start(b, nd, s, t, p_k)
        return ((((l_disc) * (l_surv))) * (lazy_constant_payout_factor(b, nd, s, 0)))
    return memo_call_keyed_annuity_factor_at(b, nd, s, t, p_k, <i64>0)

cdef inline double call_keyed_rop_factor(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef i64 l_i = 0
    cdef i64 l_n = 0
    cdef i64 l_rows = 0
    cdef i64 l_x = 0
    if (not (lazy_constant_is_rop(b, nd, s, 0))):
        return 0.0
    if lazy_constant_is_formula_basis(b, nd, s, 0):
        return call_keyed_rop_factor_calc(b, nd, s, t, p_k)
    l_x = (<i64>(<u64>(call_keyed_age_at_entry(b, nd, s, t, <i64>1)) + <u64>(floordiv_i_(&s.err, p_k, <i64>12))))
    l_n = call_keyed_rop_deferral_yrs(b, nd, s, t, p_k)
    l_rows = b.v_rop_factor_count
    for l_i in range(<i64>0, l_rows, 1):
        if (((b.v_rop_issue_age[1 * ix_(&s.err, l_i, 4)]) == (l_x)) and ((b.v_rop_sex[1 * ix_(&s.err, l_i, 4)]) == (b.v_rop_schedule[nd])) and ((b.v_rop_deferral_years[1 * ix_(&s.err, l_i, 4)]) == (l_n))):
            return b.v_rop_factor_value[1 * ix_(&s.err, l_i, 4)]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 25
    return 0

cdef inline double memo_call_keyed_rop_factor(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef i64 offset
    if not (0 <= p_k < 1447):
        return call_keyed_rop_factor(b, nd, s, t, p_k)
    offset = p_k * 1
    if not s.memo_valid_rop_factor[offset]:
        s.memo_value_rop_factor[offset] = call_keyed_rop_factor(b, nd, s, t, p_k)
        s.memo_valid_rop_factor[offset] = True
    return s.memo_value_rop_factor[offset]

cdef inline i64 call_keyed_rop_deferral_yrs(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef i64 l_n = 0
    cdef i64 l_q = 0
    cdef i64 l_r = 0
    l_n = (<i64>(<u64>(call_keyed_income_start_mth_at(b, nd, s, t, p_k)) - <u64>(p_k)))
    l_q = floordiv_i_(&s.err, l_n, <i64>12)
    l_r = (<i64>(<u64>(l_n) - <u64>((<i64>(<u64>(<i64>12) * <u64>(l_q))))))
    if (((l_r) < (<i64>6)) or (((l_r) == (<i64>6)) and ((mod_i_(&s.err, l_q, <i64>2)) == (<i64>0)))):
        return l_q
    return (<i64>(<u64>(l_q) + <u64>(<i64>1)))

cdef inline double call_keyed_rop_factor_calc(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef double l_base = 0
    cdef i64 l_end = 0
    cdef i64 l_hi = 0
    cdef i64 l_lo = 0
    cdef double l_mid = 0
    cdef double l_s0 = 0
    cdef double l_s1 = 0
    cdef double l_total = 0
    if (not (lazy_constant_is_rop(b, nd, s, 0))):
        return 0.0
    l_end = call_keyed_income_start_mth_at(b, nd, s, t, p_k)
    l_base = memo_call_keyed_lives_if_last_pm(b, nd, s, t, p_k)
    if ((l_base) <= (0.0)):
        return 0.0
    l_total = 0.0
    l_lo = p_k
    while ((l_lo) < (l_end)):
        l_hi = min_i((<i64>(<u64>(l_lo) + <u64>(<i64>60))), l_end)
        l_s0 = divc_d_(&s.err, memo_call_keyed_lives_if_last_pm(b, nd, s, t, l_lo), l_base)
        l_s1 = divc_d_(&s.err, memo_call_keyed_lives_if_last_pm(b, nd, s, t, l_hi), l_base)
        l_mid = (((<double>((<i64>(<u64>((<i64>(<u64>(l_lo) - <u64>(p_k)))) + <u64>((<i64>(<u64>(l_hi) - <u64>(p_k))))))))) / (24.0))
        l_total = ((l_total) + (((((l_s0) - (l_s1))) * (pow_d_(&s.err, 1.0475, (-(l_mid)))))))
        l_lo = l_hi
    return l_total

cdef inline i64 call_keyed_age_at_entry(Book *b, i64 nd, State *s, i64 t, i64 p_life) noexcept nogil:
    if ((p_life) == (<i64>1)):
        if ((b.v_issue_age_ok[nd]) == (<i64>0)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 26
            return 0
        return b.v_issue_age[nd]
    if ((p_life) == (<i64>2)):
        if ((b.v_joint_age_ok[nd]) == (<i64>0)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 26
            return 0
        return b.v_joint_age[nd]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 26
    return 0

cdef inline i64 call_keyed_income_start_mth_at(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef i64 l_a = 0
    l_a = lazy_constant_adjust_mth(b, nd, s, 0)
    if (((l_a) < (<i64>0)) or ((p_k) < (l_a))):
        return lazy_constant_income_start_mth_init(b, nd, s, 0)
    return lazy_constant_adjust_start_mth(b, nd, s, 0)

cdef inline double call_keyed_lives_if_last_pm(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef double l_l1 = 0
    cdef double l_l2 = 0
    l_l1 = memo_call_keyed_lives_if_pm(b, nd, s, t, p_k, <i64>1)
    if (not (s.k_is_joint)):
        return l_l1
    l_l2 = memo_call_keyed_lives_if_pm(b, nd, s, t, p_k, <i64>2)
    return ((((l_l1) + (l_l2))) - (((l_l1) * (l_l2))))

cdef inline double memo_call_keyed_lives_if_last_pm(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef i64 offset
    if not (0 <= p_k < 1447):
        return call_keyed_lives_if_last_pm(b, nd, s, t, p_k)
    offset = p_k * 1
    if not s.memo_valid_lives_if_last_pm[offset]:
        s.memo_value_lives_if_last_pm[offset] = call_keyed_lives_if_last_pm(b, nd, s, t, p_k)
        s.memo_valid_lives_if_last_pm[offset] = True
    return s.memo_value_lives_if_last_pm[offset]

cdef inline double call_keyed_lives_if_pm(Book *b, i64 nd, State *s, i64 t, i64 p_k, i64 p_life) noexcept nogil:
    cdef i64 l_j = 0
    cdef double l_surv = 0
    if (((p_life) == (<i64>2)) and (not (s.k_is_joint))):
        return 0.0
    l_surv = 1.0
    for l_j in range(<i64>0, p_k, 1):
        l_surv = ((l_surv) * (((1.0) - (memo_call_keyed_mort_rate_mth_py(b, nd, s, t, (<i64>(<u64>(floordiv_i_(&s.err, l_j, <i64>12)) + <u64>(<i64>1))), p_life)))))
    return l_surv

cdef inline double memo_call_keyed_lives_if_pm(Book *b, i64 nd, State *s, i64 t, i64 p_k, i64 p_life) noexcept nogil:
    cdef i64 offset
    if not (0 <= p_k < 1447 and 0 <= p_life < 3):
        return call_keyed_lives_if_pm(b, nd, s, t, p_k, p_life)
    offset = p_k * 3 + p_life * 1
    if not s.memo_valid_lives_if_pm[offset]:
        s.memo_value_lives_if_pm[offset] = call_keyed_lives_if_pm(b, nd, s, t, p_k, p_life)
        s.memo_valid_lives_if_pm[offset] = True
    return s.memo_value_lives_if_pm[offset]

cdef inline double call_keyed_mort_rate_mth_py(Book *b, i64 nd, State *s, i64 t, i64 p_y, i64 p_life) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (call_keyed_mort_rate_py(b, nd, s, t, p_y, p_life))), 0.08333333333333333)))

cdef inline double memo_call_keyed_mort_rate_mth_py(Book *b, i64 nd, State *s, i64 t, i64 p_y, i64 p_life) noexcept nogil:
    cdef i64 offset
    if not (0 <= p_y < 123 and 0 <= p_life < 3):
        return call_keyed_mort_rate_mth_py(b, nd, s, t, p_y, p_life)
    offset = p_y * 3 + p_life * 1
    if not s.memo_valid_mort_rate_mth_py[offset]:
        s.memo_value_mort_rate_mth_py[offset] = call_keyed_mort_rate_mth_py(b, nd, s, t, p_y, p_life)
        s.memo_valid_mort_rate_mth_py[offset] = True
    return s.memo_value_mort_rate_mth_py[offset]

cdef inline double call_keyed_mort_rate_py(Book *b, i64 nd, State *s, i64 t, i64 p_y, i64 p_life) noexcept nogil:
    cdef double l_imp = 0
    cdef i64 l_k = 0
    cdef double l_q = 0
    cdef i64 l_x = 0
    l_x = (<i64>(<u64>((<i64>(<u64>(call_keyed_age_at_entry(b, nd, s, t, p_life)) + <u64>(p_y)))) - <u64>(<i64>1)))
    l_q = (1.0 if ((l_x) >= (<i64>120)) else call_keyed_mort_rate_base_at(b, nd, s, t, l_x, p_life))
    if lazy_constant_is_generational(b, nd, s, 0):
        l_k = (<i64>(<u64>((<i64>(<u64>((<i64>(<u64>(lazy_constant_issue_year(b, nd, s, 0)) + <u64>(p_y)))) - <u64>(<i64>1)))) - <u64>(<i64>2012)))
        l_imp = (0.0 if ((l_x) >= (<i64>120)) else call_keyed_improvement_rate_at(b, nd, s, t, l_x, p_life))
        l_q = ((l_q) * (pow_d_(&s.err, ((1.0) - (l_imp)), (<double>(l_k)))))
    return min_d(((1.0) * (l_q)), 1.0)

cdef inline double call_keyed_mort_rate_base_at(Book *b, i64 nd, State *s, i64 t, i64 p_x, i64 p_life) noexcept nogil:
    cdef i64 l_s = 0
    l_s = call_keyed_mort_schedule(b, nd, s, t, p_life)
    if (((p_x) < (b.v_mort_age_first[1 * ix_(&s.err, l_s, 3)])) or ((p_x) > (b.v_mort_age_last[1 * ix_(&s.err, l_s, 3)]))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 27
        return 0
    return b.v_mort_table_array[1 * ix_(&s.err, l_s, 3) + 1 * 3 * ix_(&s.err, p_x, 121)]

cdef inline double call_keyed_improvement_rate_at(Book *b, i64 nd, State *s, i64 t, i64 p_x, i64 p_life) noexcept nogil:
    cdef i64 l_s = 0
    l_s = call_keyed_improvement_schedule(b, nd, s, t, p_life)
    if (((p_x) < (b.v_improvement_age_first[1 * ix_(&s.err, l_s, 3)])) or ((p_x) > (b.v_improvement_age_last[1 * ix_(&s.err, l_s, 3)]))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 28
        return 0
    return b.v_improvement_array[1 * ix_(&s.err, l_s, 3) + 1 * 3 * ix_(&s.err, p_x, 121)]

cdef inline i64 call_keyed_improvement_schedule(Book *b, i64 nd, State *s, i64 t, i64 p_life) noexcept nogil:
    if ((p_life) == (<i64>1)):
        return b.v_improvement_schedule_1[nd]
    if ((p_life) == (<i64>2)):
        return b.v_improvement_schedule_2[nd]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 29
    return 0

cdef inline i64 call_keyed_mort_schedule(Book *b, i64 nd, State *s, i64 t, i64 p_life) noexcept nogil:
    if ((p_life) == (<i64>1)):
        return b.v_mort_schedule_1[nd]
    if ((p_life) == (<i64>2)):
        return b.v_mort_schedule_2[nd]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 30
    return 0

cdef inline double call_keyed_annuity_factor_at(Book *b, i64 nd, State *s, i64 t, i64 p_k, i64 p_basis) noexcept nogil:
    cdef bint l_adv = 0
    cdef double l_cert = 0
    cdef double l_dlt = 0
    cdef bint l_either = 0
    cdef double l_guar = 0
    cdef i64 l_horizon = 0
    cdef i64 l_j = 0
    cdef bint l_jt = 0
    cdef double l_l1 = 0
    cdef double l_l1f = 0
    cdef double l_l2 = 0
    cdef double l_l2f = 0
    cdef double l_lf = 0
    cdef i64 l_m = 0
    cdef i64 l_off = 0
    cdef double l_p1 = 0
    cdef double l_p2 = 0
    cdef double l_p_start = 0
    cdef i64 l_pay = 0
    cdef double l_q1 = 0
    cdef double l_q2 = 0
    cdef double l_rate = 0
    cdef i64 l_s = 0
    cdef i64 l_start = 0
    cdef i64 l_step = 0
    cdef double l_total = 0
    cdef double l_v = 0
    cdef i64 l_y = 0
    if ((p_basis) == (<i64>0)):
        l_start = call_keyed_income_start_mth_at(b, nd, s, t, p_k)
        l_guar = lazy_constant_guarantee_mths_pricing(b, nd, s, 0)
        l_rate = 0.0475
    else:
        if ((p_basis) == (<i64>1)):
            l_rate = s.k_repricing_rate
            l_guar = lazy_constant_guarantee_mths_pricing(b, nd, s, 0)
            l_start = lazy_constant_income_start_mth_init(b, nd, s, 0)
        else:
            if ((p_basis) == (<i64>2)):
                l_rate = s.k_repricing_rate
                l_guar = lazy_constant_guarantee_mths_pricing(b, nd, s, 0)
                l_start = lazy_constant_adjust_start_mth(b, nd, s, 0)
            else:
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 31
                return 0
    l_v = divc_d_(&s.err, 1.0, ((1.0) + (l_rate)))
    l_m = lazy_constant_payment_freq(b, nd, s, 0)
    l_step = floordiv_i_(&s.err, <i64>12, l_m)
    l_adv = (not (lazy_constant_is_arrears(b, nd, s, 0)))
    l_l1f = memo_call_keyed_lives_if_pm(b, nd, s, t, p_k, <i64>1)
    if ((l_l1f) <= (0.0)):
        return 0.0
    l_jt = s.k_is_joint
    l_l2f = (memo_call_keyed_lives_if_pm(b, nd, s, t, p_k, <i64>2) if l_jt else 1.0)
    l_dlt = s.k_survivor_pct
    l_either = lazy_constant_is_trigger_either(b, nd, s, 0)
    l_q1 = divc_d_(&s.err, memo_call_keyed_lives_if_pm(b, nd, s, t, l_start, <i64>1), l_l1f)
    if (l_jt and ((l_l2f) > (0.0))):
        l_q2 = divc_d_(&s.err, memo_call_keyed_lives_if_pm(b, nd, s, t, l_start, <i64>2), l_l2f)
        l_p_start = ((((l_q1) + (l_q2))) - (((l_q1) * (l_q2))))
    else:
        l_p_start = l_q1
    l_horizon = s.k_horizon_mths
    l_l1 = memo_call_keyed_lives_if_pm(b, nd, s, t, l_start, <i64>1)
    l_l2 = (memo_call_keyed_lives_if_pm(b, nd, s, t, l_start, <i64>2) if l_jt else 0.0)
    l_j = l_start
    l_total = 0.0
    l_pay = <i64>1
    while True:
        l_off = ((<i64>(<u64>((<i64>(<u64>(l_pay) - <u64>(<i64>1)))) * <u64>(l_step))) if l_adv else (<i64>(<u64>(l_pay) * <u64>(l_step))))
        l_s = (<i64>(<u64>(l_start) + <u64>(l_off)))
        if ((l_s) > (l_horizon)):
            break
        while ((l_j) < (l_s)):
            l_y = (<i64>(<u64>(floordiv_i_(&s.err, l_j, <i64>12)) + <u64>(<i64>1)))
            l_l1 = ((l_l1) * (((1.0) - (memo_call_keyed_mort_rate_mth_py(b, nd, s, t, l_y, <i64>1)))))
            if l_jt:
                l_l2 = ((l_l2) * (((1.0) - (memo_call_keyed_mort_rate_mth_py(b, nd, s, t, l_y, <i64>2)))))
            l_j = (<i64>(<u64>(l_j) + <u64>(<i64>1)))
        l_cert = (l_p_start if (((<double>((<i64>(<u64>(l_pay) * <u64>(l_step)))))) <= (l_guar)) else 0.0)
        l_p1 = divc_d_(&s.err, l_l1, l_l1f)
        if (l_jt and ((l_l2f) > (0.0))):
            l_p2 = divc_d_(&s.err, l_l2, l_l2f)
            if l_either:
                l_lf = ((((l_p1) * (l_p2))) + (((l_dlt) * (((((l_p1) + (l_p2))) - (((((2.0) * (l_p1))) * (l_p2))))))))
            else:
                l_lf = ((l_p1) + (((((l_dlt) * (((1.0) - (l_p1))))) * (l_p2))))
        else:
            l_lf = l_p1
        l_total = ((l_total) + (((((divc_d_(&s.err, 1.0, (<double>(l_m)))) * (pow_d_(&s.err, l_v, (((<double>((<i64>(<u64>(l_s) - <u64>(p_k)))))) / (12.0)))))) * (max_d(l_cert, l_lf)))))
        l_pay = (<i64>(<u64>(l_pay) + <u64>(<i64>1)))
    return l_total

cdef inline double memo_call_keyed_annuity_factor_at(Book *b, i64 nd, State *s, i64 t, i64 p_k, i64 p_basis) noexcept nogil:
    cdef i64 offset
    if not (0 <= p_k < 1447 and 0 <= p_basis < 3):
        return call_keyed_annuity_factor_at(b, nd, s, t, p_k, p_basis)
    offset = p_k * 3 + p_basis * 1
    if not s.memo_valid_annuity_factor_at[offset]:
        s.memo_value_annuity_factor_at[offset] = call_keyed_annuity_factor_at(b, nd, s, t, p_k, p_basis)
        s.memo_valid_annuity_factor_at[offset] = True
    return s.memo_value_annuity_factor_at[offset]

cdef inline double call_keyed_surv_to_income_start(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef double l_base = 0
    l_base = memo_call_keyed_lives_if_pm(b, nd, s, t, p_k, <i64>1)
    if ((l_base) <= (0.0)):
        return 0.0
    return divc_d_(&s.err, memo_call_keyed_lives_if_pm(b, nd, s, t, call_keyed_income_start_mth_at(b, nd, s, t, p_k), <i64>1), l_base)

cdef inline double call_keyed_deferral_yrs(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    return (((<double>((<i64>(<u64>(call_keyed_income_start_mth_at(b, nd, s, t, p_k)) - <u64>(p_k)))))) / (12.0))

cdef inline double call_keyed_certain_floor_pm(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef i64 l_d = 0
    l_d = (<i64>(<u64>(p_k) - <u64>(lazy_constant_income_start_mth(b, nd, s, 0))))
    return (1.0 if (((<i64>0) <= (l_d)) and ((l_d) < (lazy_constant_certain_mths_eff(b, nd, s, 0)))) else 0.0)

cdef inline void initialize(Book *b, i64 nd, State *s, i64 horizon) noexcept nogil:
    s.err = 0
    s.cell_error = 0
    s.time_premium_pp = -1
    s.time_duration_mth = -1
    s.time_is_active = -1
    s.time_duration = -1
    s.time_policy_year = -1
    s.time_mort_rate_1 = -1
    s.time_mort_rate_2 = -1
    s.time_mort_rate_mth_1 = -1
    s.time_mort_rate_mth_2 = -1
    s.time_pols_if_at_BEF_DECR = -1
    s.time_pols_if_at_BEF_NB = -1
    s.time_pols_new_biz = -1
    s.time_is_payout = -1
    s.time_is_payment_mth = -1
    s.time_payment_surv_mth = -1
    s.time_annuity_pp_sched = -1
    s.time_certain_floor = -1
    s.time_refund_balance = -1
    s.time_accel_blackout = -1
    s.time_commute_frac_cum = -1
    s.time_commute_disc_rate = -1
    s.time_commuted_value = -1
    s.time_annuity_pp = -1
    s.time_annuity_pp_paid = -1
    s.time_claim_pp_REFUND = -1
    memset(&s.memo_valid_cum_annuity_pp[0], 0, sizeof(s.memo_valid_cum_annuity_pp))
    memset(&s.memo_valid_annuity_pp_sched_pm[0], 0, sizeof(s.memo_valid_annuity_pp_sched_pm))
    memset(&s.memo_valid_purchase_rate[0], 0, sizeof(s.memo_valid_purchase_rate))
    memset(&s.memo_valid_rop_factor[0], 0, sizeof(s.memo_valid_rop_factor))
    memset(&s.memo_valid_lives_if_last_pm[0], 0, sizeof(s.memo_valid_lives_if_last_pm))
    memset(&s.memo_valid_lives_if_pm[0], 0, sizeof(s.memo_valid_lives_if_pm))
    memset(&s.memo_valid_mort_rate_mth_py[0], 0, sizeof(s.memo_valid_mort_rate_mth_py))
    memset(&s.memo_valid_annuity_factor_at[0], 0, sizeof(s.memo_valid_annuity_factor_at))
    s.ready_is_trigger_either = False
    s.ready_is_life_only = False
    s.ready_is_cash_refund = False
    s.ready_is_installment_refund = False
    s.ready_is_period_certain = False
    s.ready_is_rop = False
    s.ready_certain_period = False
    s.ready_payment_freq = False
    s.ready_is_arrears = False
    s.ready_issue_year = False
    s.ready_duration_mth_init = False
    s.ready_pols_if_init = False
    s.ready_is_generational = False
    s.ready_is_formula_basis = False
    s.ready_purchase_rate_dp = False
    s.ready_income_start_mth_init = False
    s.ready_adjust_mth = False
    s.ready_adjust_start_mth = False
    s.ready_income_start_mth = False
    s.ready_cum_premium_payout = False
    s.ready_t_entry = False
    s.ready_guarantee_mths_pricing = False
    s.ready_payout_factor_calc = False
    s.ready_payout_factor = False
    s.ready_adjust_income_factor = False
    s.ready_annual_income_payout = False
    s.ready_certain_mths_refund = False
    s.ready_certain_mths_eff = False
    s.ready_stop_mth = False
    s.ready_accel_mth = False
    s.ready_commute_mth = False
    s.ready_proj_len = False
    s.k_is_joint = constant_is_joint(b, nd, s, 0)
    s.k_survivor_pct = constant_survivor_pct(b, nd, s, 0)
    s.k_cola_rate = constant_cola_rate(b, nd, s, 0)
    s.k_policy_count = constant_policy_count(b, nd, s, 0)
    s.k_cum_premium_pp_init = constant_cum_premium_pp_init(b, nd, s, 0)
    s.k_horizon_mths = constant_horizon_mths(b, nd, s, 0)
    s.k_repricing_rate = constant_repricing_rate(b, nd, s, 0)
    s.k_guarantee_mths_pricing_init = constant_guarantee_mths_pricing_init(b, nd, s, 0)
    s.k_annual_income_init = constant_annual_income_init(b, nd, s, 0)
    s.k_commute_frac = constant_commute_frac(b, nd, s, 0)
    s.k_surv_to_payout_init = constant_surv_to_payout_init(b, nd, s, 0)
    s.k_commute_weight_init = constant_commute_weight_init(b, nd, s, 0)
    s.k_ref_rate_shift_init = constant_ref_rate_shift_init(b, nd, s, 0)
    s.length = lazy_constant_proj_len(b, nd, s, 0)
    if not 0 <= s.length <= horizon:
        s.err |= 32

cdef inline void boundary(Book *b, i64 nd, State *s, i64 tick) noexcept nogil:
    cdef i64 t
    s.done_lives_death_last = False
    s.done_payment_factor_life = False
    s.done_payment_factor = False
    s.done_claims_DEATH = False
    s.done_claims_REFUND = False
    t = tick - 0
    if 0 <= t < s.length + 1:
        s.v_cum_premium_pp = phase_cum_premium_pp(b, nd, s, t)
        s.r_cum_premium_pp[t & 1] = s.v_cum_premium_pp
    else:
        s.v_cum_premium_pp = 0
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
    t = tick - 0
    if 0 <= t < s.length + 1:
        s.v_pols_if = phase_pols_if(b, nd, s, t)
    else:
        s.v_pols_if = 0
    t = tick - 0
    if 0 <= t < s.length + 1:
        s.v_payout_survival = phase_payout_survival(b, nd, s, t)
        s.r_payout_survival[t & 1] = s.v_payout_survival
    else:
        s.v_payout_survival = 0
    t = tick - 0
    if 0 <= t < s.length + 1:
        s.v_commutation_survival = phase_commutation_survival(b, nd, s, t)
        s.r_commutation_survival[t & 1] = s.v_commutation_survival
    else:
        s.v_commutation_survival = 0
    t = tick - 0
    if 0 <= t < s.length + 1:
        s.v_commute_weight = phase_commute_weight(b, nd, s, t)
        s.r_commute_weight[t & 1] = s.v_commute_weight
    else:
        s.v_commute_weight = 0
    t = tick - 0
    if 0 <= t < s.length + 1:
        s.v_commutations = phase_commutations(b, nd, s, t)
        s.r_commutations[t & 1] = s.v_commutations
    else:
        s.v_commutations = 0
    t = tick - 1
    if 0 <= t < s.length:
        s.v_annuity_payments = phase_annuity_payments(b, nd, s, t)
    else:
        s.v_annuity_payments = 0
    t = tick - 0
    if 0 <= t < s.length + 1:
        s.v_claim_pp_DEATH = phase_claim_pp_DEATH(b, nd, s, t)
        s.r_claim_pp_DEATH[t & 1] = s.v_claim_pp_DEATH
    else:
        s.v_claim_pp_DEATH = 0
    t = tick - 1
    if 0 <= t < s.length:
        s.v_claims_ALL = phase_claims_ALL(b, nd, s, t)
    else:
        s.v_claims_ALL = 0
    t = tick - 0
    if 0 <= t < s.length + 1:
        s.v_premiums = phase_premiums(b, nd, s, t)
        s.r_premiums[t & 1] = s.v_premiums
    else:
        s.v_premiums = 0
    t = tick - 0
    if 0 <= t < s.length + 1:
        s.v_inflation_factor = phase_inflation_factor(b, nd, s, t)
    else:
        s.v_inflation_factor = 0
    t = tick - 0
    if 0 <= t < s.length + 1:
        s.v_expenses = phase_expenses(b, nd, s, t)
        s.r_expenses[t & 1] = s.v_expenses
    else:
        s.v_expenses = 0
    t = tick - 1
    if 0 <= t < s.length:
        s.v_liability_outgo = phase_liability_outgo(b, nd, s, t)
    else:
        s.v_liability_outgo = 0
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
    s.done_claims_DEATH = False
    s.done_claims_REFUND = False
    t = tick - 0
    s.v_cum_premium_pp = phase_cum_premium_pp(b, nd, s, t)
    s.r_cum_premium_pp[t & 1] = s.v_cum_premium_pp
    t = tick - 0
    s.v_lives_if_1 = phase_lives_if_1(b, nd, s, t)
    s.r_lives_if_1[t & 1] = s.v_lives_if_1
    t = tick - 0
    s.v_lives_if_2 = phase_lives_if_2(b, nd, s, t)
    s.r_lives_if_2[t & 1] = s.v_lives_if_2
    t = tick - 0
    s.v_lives_if_last = phase_lives_if_last(b, nd, s, t)
    s.r_lives_if_last[t & 1] = s.v_lives_if_last
    t = tick - 0
    s.v_pols_if = phase_pols_if(b, nd, s, t)
    t = tick - 0
    s.v_payout_survival = phase_payout_survival(b, nd, s, t)
    s.r_payout_survival[t & 1] = s.v_payout_survival
    t = tick - 0
    s.v_commutation_survival = phase_commutation_survival(b, nd, s, t)
    s.r_commutation_survival[t & 1] = s.v_commutation_survival
    t = tick - 0
    s.v_commute_weight = phase_commute_weight(b, nd, s, t)
    s.r_commute_weight[t & 1] = s.v_commute_weight
    t = tick - 0
    s.v_commutations = phase_commutations(b, nd, s, t)
    s.r_commutations[t & 1] = s.v_commutations
    t = tick - 1
    s.v_annuity_payments = phase_annuity_payments(b, nd, s, t)
    t = tick - 0
    s.v_claim_pp_DEATH = phase_claim_pp_DEATH(b, nd, s, t)
    s.r_claim_pp_DEATH[t & 1] = s.v_claim_pp_DEATH
    t = tick - 1
    s.v_claims_ALL = phase_claims_ALL(b, nd, s, t)
    t = tick - 0
    s.v_premiums = phase_premiums(b, nd, s, t)
    s.r_premiums[t & 1] = s.v_premiums
    t = tick - 0
    s.v_inflation_factor = phase_inflation_factor(b, nd, s, t)
    t = tick - 0
    s.v_expenses = phase_expenses(b, nd, s, t)
    s.r_expenses[t & 1] = s.v_expenses
    t = tick - 1
    s.v_liability_outgo = phase_liability_outgo(b, nd, s, t)
    t = tick - 1
    s.v_liability_cf = phase_liability_cf(b, nd, s, t)
    t = tick - 1
    s.v_net_cf = phase_net_cf(b, nd, s, t)

cdef inline void report_interior(State *s, i64 tick, i64 horizon, double *out) noexcept nogil:
    out[0 * horizon + tick - 0] += s.v_pols_if
    out[1 * horizon + tick - 0] += s.v_premiums
    out[2 * horizon + tick - 1] += s.v_annuity_payments
    out[3 * horizon + tick - 1] += s.v_claims_ALL
    out[4 * horizon + tick - 0] += s.v_commutations
    out[5 * horizon + tick - 0] += s.v_expenses
    out[6 * horizon + tick - 1] += s.v_liability_cf
    out[7 * horizon + tick - 1] += s.v_net_cf

cdef inline void decisions_interior(State *s, i64 tick, i64 horizon, i64 *out) noexcept nogil:
    pass

cdef inline void report_boundary(State *s, i64 tick, i64 horizon, double *out) noexcept nogil:
    if 0 <= tick - 0 < s.length:
        out[0 * horizon + tick - 0] += s.v_pols_if
    if 0 <= tick - 0 < s.length:
        out[1 * horizon + tick - 0] += s.v_premiums
    if 0 <= tick - 1 < s.length:
        out[2 * horizon + tick - 1] += s.v_annuity_payments
    if 0 <= tick - 1 < s.length:
        out[3 * horizon + tick - 1] += s.v_claims_ALL
    if 0 <= tick - 0 < s.length:
        out[4 * horizon + tick - 0] += s.v_commutations
    if 0 <= tick - 0 < s.length:
        out[5 * horizon + tick - 0] += s.v_expenses
    if 0 <= tick - 1 < s.length:
        out[6 * horizon + tick - 1] += s.v_liability_cf
    if 0 <= tick - 1 < s.length:
        out[7 * horizon + tick - 1] += s.v_net_cf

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

QUANTITIES = ('pols_if', 'premiums', 'annuity_payments', 'claims', 'commutations', 'expenses', 'liability_cf', 'net_cf')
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
        if self.space.DEATH != 0:
            raise ValueError("Scheduled reference DEATH has changed")
        if self.space.REFUND != 1:
            raise ValueError("Scheduled reference REFUND has changed")
        if self.space.ALL != 2:
            raise ValueError("Scheduled reference ALL has changed")
        if self.space.PRE_ISSUE != 0:
            raise ValueError("Scheduled reference PRE_ISSUE has changed")
        if self.space.DEFERRAL != 1:
            raise ValueError("Scheduled reference DEFERRAL has changed")
        if self.space.PAYOUT != 2:
            raise ValueError("Scheduled reference PAYOUT has changed")
        if self.space.TERMINATED != 3:
            raise ValueError("Scheduled reference TERMINATED has changed")
        if self.space.PURCHASE != 0:
            raise ValueError("Scheduled reference PURCHASE has changed")
        if self.space.ADJUST_OLD != 1:
            raise ValueError("Scheduled reference ADJUST_OLD has changed")
        if self.space.ADJUST_NEW != 2:
            raise ValueError("Scheduled reference ADJUST_NEW has changed")
        if self.space.issue_age_min != 0:
            raise ValueError("Scheduled reference issue_age_min has changed")
        if self.space.omega_age != 120:
            raise ValueError("Scheduled reference omega_age has changed")
        if self.space.mort_table_year != 2012:
            raise ValueError("Scheduled reference mort_table_year has changed")
        if float(self.space.mort_ae_factor).hex() != '0x1.0000000000000p+0':
            raise ValueError("Scheduled reference mort_ae_factor has changed")
        if float(self.space.pricing_rate).hex() != '0x1.851eb851eb852p-5':
            raise ValueError("Scheduled reference pricing_rate has changed")
        if float(self.space.expense_load).hex() != '0x1.eb851eb851eb8p-5':
            raise ValueError("Scheduled reference expense_load has changed")
        if self.space.pricing_iters != 3:
            raise ValueError("Scheduled reference pricing_iters has changed")
        if float(self.space.expense_maint).hex() != '0x1.9000000000000p+5':
            raise ValueError("Scheduled reference expense_maint has changed")
        if float(self.space.inflation_rate).hex() != '0x1.999999999999ap-6':
            raise ValueError("Scheduled reference inflation_rate has changed")
        if float(self.space.baa_yield).hex() != '0x1.d70a3d70a3d71p-5':
            raise ValueError("Scheduled reference baa_yield has changed")
        if float(self.space.adjust_spread).hex() != '0x1.47ae147ae147bp-7':
            raise ValueError("Scheduled reference adjust_spread has changed")
        if self.space.accel_months != 6:
            raise ValueError("Scheduled reference accel_months has changed")
        if float(self.space.commute_margin).hex() != '0x1.47ae147ae147bp-8':
            raise ValueError("Scheduled reference commute_margin has changed")
        if float(self.space.ref_rate_shift).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference ref_rate_shift has changed")
        if float(self.space.qlac_premium_limit).hex() != '0x1.9a28000000000p+17':
            raise ValueError("Scheduled reference qlac_premium_limit has changed")
        if self.space.qlac_max_start_age != 85:
            raise ValueError("Scheduled reference qlac_max_start_age has changed")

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
        array = np.require(self.data.accel_mth(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for accel_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_accel_mth = <const i64 *>&storage[0]
        array = np.require(self.data.accel_mth_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for accel_mth_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_accel_mth_ok = <const i64 *>&storage[0]
        array = np.require(self.data.adjust_mth(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for adjust_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_adjust_mth = <const i64 *>&storage[0]
        array = np.require(self.data.adjust_mth_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for adjust_mth_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_adjust_mth_ok = <const i64 *>&storage[0]
        array = np.require(self.data.adjust_start_mth(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for adjust_start_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_adjust_start_mth = <const i64 *>&storage[0]
        array = np.require(self.data.adjust_start_mth_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for adjust_start_mth_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_adjust_start_mth_ok = <const i64 *>&storage[0]
        array = np.require(self.data.annual_income_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for annual_income_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_annual_income_init = <const double *>&storage[0]
        array = np.require(self.data.certain_period(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for certain_period")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_certain_period = <const i64 *>&storage[0]
        array = np.require(self.data.certain_period_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for certain_period_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_certain_period_ok = <const i64 *>&storage[0]
        array = np.require(self.data.cola_rate(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for cola_rate")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cola_rate = <const double *>&storage[0]
        array = np.require(self.data.commute_frac(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for commute_frac")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_commute_frac = <const double *>&storage[0]
        array = np.require(self.data.commute_mth(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for commute_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_commute_mth = <const i64 *>&storage[0]
        array = np.require(self.data.commute_mth_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for commute_mth_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_commute_mth_ok = <const i64 *>&storage[0]
        array = np.require(self.data.commute_weight_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for commute_weight_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_commute_weight_init = <const double *>&storage[0]
        array = np.require(self.data.cum_premium_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for cum_premium_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cum_premium_pp_init = <const double *>&storage[0]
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
        array = np.require(self.data.guarantee_mths_pricing_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for guarantee_mths_pricing_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_guarantee_mths_pricing_init = <const double *>&storage[0]
        array = np.require(self.data.has_db_form(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for has_db_form")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_has_db_form = <const i64 *>&storage[0]
        array = np.require(self.data.has_factor_basis(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for has_factor_basis")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_has_factor_basis = <const i64 *>&storage[0]
        array = np.require(self.data.has_income_form(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for has_income_form")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_has_income_form = <const i64 *>&storage[0]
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
        array = np.require(self.data.income_start_mth(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for income_start_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_income_start_mth = <const i64 *>&storage[0]
        array = np.require(self.data.income_start_mth_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for income_start_mth_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_income_start_mth_ok = <const i64 *>&storage[0]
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
        array = np.require(self.data.is_formula_basis(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_formula_basis")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_formula_basis = <const i64 *>&storage[0]
        array = np.require(self.data.is_generational(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_generational")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_generational = <const i64 *>&storage[0]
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
        array = np.require(self.data.is_life_only(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_life_only")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_life_only = <const i64 *>&storage[0]
        array = np.require(self.data.is_period_certain(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_period_certain")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_period_certain = <const i64 *>&storage[0]
        array = np.require(self.data.is_rop(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_rop")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_rop = <const i64 *>&storage[0]
        array = np.require(self.data.is_trigger_either(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_trigger_either")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_trigger_either = <const i64 *>&storage[0]
        array = np.require(self.data.issue_age(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for issue_age")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_issue_age = <const i64 *>&storage[0]
        array = np.require(self.data.issue_age_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for issue_age_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_issue_age_ok = <const i64 *>&storage[0]
        array = np.require(self.data.issue_year(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for issue_year")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_issue_year = <const i64 *>&storage[0]
        array = np.require(self.data.issue_year_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for issue_year_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_issue_year_ok = <const i64 *>&storage[0]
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
        self.book.v_payout_factor_count = self.data.payout_factor_count()
        array = np.require(self.data.payout_factor_value(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (4,):
            raise ValueError("Invalid table shape for payout_factor_value")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_payout_factor_value = <const double *>&storage[0]
        array = np.require(self.data.payout_form_code(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (4,):
            raise ValueError("Invalid table shape for payout_form_code")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_payout_form_code = <const i64 *>&storage[0]
        array = np.require(self.data.payout_income_start_age(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (4,):
            raise ValueError("Invalid table shape for payout_income_start_age")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_payout_income_start_age = <const i64 *>&storage[0]
        array = np.require(self.data.payout_schedule(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for payout_schedule")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_payout_schedule = <const i64 *>&storage[0]
        array = np.require(self.data.payout_sex(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (4,):
            raise ValueError("Invalid table shape for payout_sex")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_payout_sex = <const i64 *>&storage[0]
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
        array = np.require(self.data.premium_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, 61, ):
            raise ValueError("Invalid table shape for premium_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium_array = <const double *>&storage[0]
        array = np.require(self.data.premium_last(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for premium_last")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium_last = <const i64 *>&storage[0]
        array = np.require(self.data.premium_rows(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, 61, ):
            raise ValueError("Invalid table shape for premium_rows")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium_rows = <const i64 *>&storage[0]
        self.book.v_premium_width = self.data.premium_width()
        array = np.require(self.data.purchase_rate_dp(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for purchase_rate_dp")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_purchase_rate_dp = <const i64 *>&storage[0]
        array = np.require(self.data.purchase_rate_dp_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for purchase_rate_dp_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_purchase_rate_dp_ok = <const i64 *>&storage[0]
        array = np.require(self.data.ref_rate_shift_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for ref_rate_shift_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_ref_rate_shift_init = <const double *>&storage[0]
        array = np.require(self.data.rop_deferral_years(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (4,):
            raise ValueError("Invalid table shape for rop_deferral_years")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_rop_deferral_years = <const i64 *>&storage[0]
        self.book.v_rop_factor_count = self.data.rop_factor_count()
        array = np.require(self.data.rop_factor_value(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (4,):
            raise ValueError("Invalid table shape for rop_factor_value")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_rop_factor_value = <const double *>&storage[0]
        array = np.require(self.data.rop_issue_age(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (4,):
            raise ValueError("Invalid table shape for rop_issue_age")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_rop_issue_age = <const i64 *>&storage[0]
        array = np.require(self.data.rop_schedule(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for rop_schedule")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_rop_schedule = <const i64 *>&storage[0]
        array = np.require(self.data.rop_sex(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (4,):
            raise ValueError("Invalid table shape for rop_sex")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_rop_sex = <const i64 *>&storage[0]
        array = np.require(self.data.surv_to_payout_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for surv_to_payout_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_surv_to_payout_init = <const double *>&storage[0]
        array = np.require(self.data.survivor_pct(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for survivor_pct")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_survivor_pct = <const double *>&storage[0]
        self.ready = True

    def totals(self, i64 count):
        cdef State state
        cdef i64 item
        self.check_ready()
        if count < 0:
            raise ValueError("Negative policy count")
        out = np.zeros((8, 733), dtype=np.float64)
        cdef double[:, ::1] view = out
        for item in range(count):
            run_projection(&self.book, &state, item % self.book.nrows, 733, &view[0, 0], NULL)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        return out

    def shipped(self, bint include_decisions=False):
        cdef State state
        cdef i64 item
        cdef i64 *trace = NULL
        cdef i64[:, :, ::1] discrete
        self.check_ready()
        out = np.zeros((self.book.nrows, 8, 733), dtype=np.float64)
        cdef double[:, :, ::1] view = out
        if include_decisions:
            decisions = np.zeros((self.book.nrows, 0, 733), dtype=np.int64)
            discrete = decisions
        for item in range(self.book.nrows):
            if include_decisions and 0:
                trace = &discrete[item, 0, 0]
            run_projection(&self.book, &state, item, 733, &view[item, 0, 0], trace)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        if include_decisions:
            return out, decisions
        return out
