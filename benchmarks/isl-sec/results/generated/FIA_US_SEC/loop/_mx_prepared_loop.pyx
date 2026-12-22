# cython: language_level=3, cdivision=True, boundscheck=False, wraparound=False
# distutils: language = c++
import numpy as np
from FIA_US_SEC_nomx_cy._mx_classes cimport _c_Projection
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
    const double * v_alloc_indexed
    const double * v_av_fixed_pp_init
    const double * v_av_fixed_pp_prev_anniv_init
    const double * v_av_int_factor
    const double * v_av_pp_init
    const double * v_av_pp_prev_anniv_init
    const double * v_benefit_base_pp_init
    const double * v_bonus_rate
    const double * v_cap_rate
    const i64 * v_duration_mth
    const i64 * v_glwb_elected
    const i64 * v_income_start_age
    const double * v_index_level_array
    const double * v_index_level_prev_anniv_init
    const i64 * v_is_credit_cap
    const i64 * v_is_credit_par
    const i64 * v_is_credit_par_cap
    const i64 * v_is_credit_spread
    const i64 * v_is_credit_trigger
    const i64 * v_is_joint_basis
    const i64 * v_is_single_basis
    const i64 * v_joint_age
    const double * v_lw_pp_init
    const double * v_mgsv_pp_init
    i64 v_mort_age_base
    const i64 * v_mort_age_firsts
    i64 v_mort_age_held
    const i64 * v_mort_age_lasts
    const i64 * v_mort_schedule
    const double * v_mort_table_array
    const double * v_mva_ref_yield_array
    const double * v_mva_ref_yield_at_issue
    const double * v_payout_rate_array
    i64 v_payout_rate_first_age
    i64 v_payout_rate_held_age
    const double * v_payout_rate_locked_prev_anniv_init
    const i64 * v_phase_prev_anniv_init
    const i64 * v_point_id
    const double * v_policy_count
    const double * v_premium
    const double * v_rollup_base_pp_init
    i64 v_rollup_last_year
    const i64 * v_rollup_number
    const double * v_rollup_rate_array
    const i64 * v_scenario_first_mths
    i64 v_scenario_last_mth
    const i64 * v_scenario_number
    const double * v_stack_factor
    i64 v_surr_charge_last_year
    const double * v_surr_charge_rate_array
    const double * v_utilization_intensity
    const double * v_vest_rate_array
    const double * v_wd_amount_array
    i64 v_wd_last_year
    const i64 * v_wd_schedule_number
from libc.string cimport memset

cdef struct State:
    i64 length, err, cell_error
    i64 k_point_id
    i64 k_age_at_entry
    i64 k_mort_schedule
    double k_premium_pp
    double k_policy_count
    i64 k_duration_mth_init
    double k_pols_if_init
    double k_bonus_rate
    double k_alloc_indexed
    double k_alloc_fixed
    bint k_glwb_elected
    bint k_is_single_basis
    bint k_is_joint_basis
    i64 k_joint_age
    i64 k_income_start_age
    double k_utilization_intensity
    bint k_is_credit_cap
    bint k_is_credit_par
    bint k_is_credit_par_cap
    bint k_is_credit_spread
    bint k_is_credit_trigger
    double k_cap_rate
    double k_stack_factor
    double k_av_int_factor
    i64 k_rollup_number
    double k_mva_ref_yield_at_issue
    i64 k_scenario_number
    i64 k_wd_schedule_number
    double k_av_pp_init
    double k_av_fixed_pp_init
    double k_av_pp_prev_anniv_init
    double k_av_fixed_pp_prev_anniv_init
    double k_benefit_base_pp_init
    double k_rollup_base_pp_init
    double k_mgsv_pp_init
    double k_lw_pp_init
    double k_payout_rate_locked_prev_anniv_init
    i64 k_phase_prev_anniv_init
    double k_index_level_prev_anniv_init
    i64 k_policy_term
    i64 k_maturity_mth
    i64 k_proj_len
    bint ready_proj_len
    i64 k_t_entry
    double k_cap_rate_in_force
    double k_fixed_rate_in_force
    bint k_is_step_up_annual
    bint k_is_step_up_at_exercise
    bint k_is_rb_pro_rata
    bint k_is_rb_dollar
    bint k_is_collar_gross
    bint k_is_collar_surrender_value
    i64 v_duration_mth
    i64 r_duration_mth[16]
    i64 v_duration
    i64 v_policy_year
    bint v_is_active
    bint r_is_active[16]
    bint v_is_anniv
    bint r_is_anniv[16]
    i64 v_anniv_mth
    i64 r_anniv_mth[16]
    i64 v_year_open_mth
    i64 v_age
    i64 v_covered_age
    i64 v_exercise_age
    double v_index_return
    double v_credit_rate
    double v_av_pp_year_open
    double v_av_fixed_pp_year_open
    double v_av_indexed_pp_year_open
    i64 v_phase_year_open
    bint v_rider_in_force_open
    bint v_is_exercise
    i64 v_phase_open
    i64 r_phase_open[16]
    double v_index_credit_pp
    double v_prem_to_av_pp
    double v_av_fixed_pp_at_BEF_INV
    double v_fixed_interest_pp
    double v_fixed_interest_ann_pp
    double v_inv_income_pp
    double v_benefit_base_pp_at_BEF_ROLLUP
    double v_rider_charge_pp
    double v_av_pp_at_BEF_WD
    double v_payout_rate_locked
    double r_payout_rate_locked[16]
    bint v_step_up_applies
    double v_rollup_rate
    bint v_in_growth_period
    double v_rollup_base_pp_year_open
    double v_rollup_pp
    double v_stack_pp
    double v_benefit_base_pp_at_BEF_WD
    double v_lw_pp_at_BEF_WD
    double r_lw_pp_at_BEF_WD[16]
    double v_wd_scheduled_pp
    double v_wd_pp
    double v_av_pp
    double r_av_pp[16]
    double v_av_fixed_pp
    double r_av_fixed_pp[16]
    double v_surr_charge_rate
    double v_vest_rate
    double v_wd_excess_pp
    double v_free_wd_base
    double v_free_wd_allow
    double v_wd_free_pp
    double v_free_wd_remain
    double v_wd_charge_base_pp
    double v_wd_charge_pp
    double r_wd_charge_pp[16]
    double v_mva_term
    bint v_mva_in_force
    double v_mva_rate
    double v_mgsv_charge_pp
    double v_prem_to_mgsv_pp
    double v_mgsv_pp
    double r_mgsv_pp[2]
    double v_wd_mva_pp
    double r_wd_mva_pp[16]
    bint v_depletion_cause
    double v_wd_reduction_rate
    double v_benefit_base_pp_at_EOY
    double v_benefit_base_pp
    double r_benefit_base_pp[16]
    i64 v_phase
    i64 r_phase[16]
    bint v_rider_in_force
    bint r_rider_in_force[16]
    double v_rollup_base_pp
    double r_rollup_base_pp[16]
    double v_lw_pp_at_EOY
    double v_lw_pp
    double r_lw_pp[16]
    double v_wd_guar_pp
    double v_wd_unfunded_pp
    double v_wd_guar_paid_pp
    double r_wd_guar_paid_pp[16]
    double v_wd_excess_paid_pp
    double r_wd_excess_paid_pp[16]
    double v_surr_charge_base_pp
    double v_wd_clawback_pp
    double r_wd_clawback_pp[16]
    double v_wd_payment_pp
    double r_wd_payment_pp[16]
    double v_surr_charge_pp
    double v_surr_clawback_pp
    double v_mva_pp
    double v_surr_value_pp
    double v_surr_benefit_pp
    double v_mort_rate_mth
    double r_mort_rate_mth[16]
    double v_shock_lapse_rate
    double v_lapse_rate_base
    double r_lapse_rate_base[16]
    double v_lapse_moneyness_factor
    double v_lapse_rate
    double v_lapse_rate_mth
    double v_pols_if_at_BEF_NB
    double r_pols_if_at_BEF_NB[2]
    double v_pols_if_at_BEF_DECR
    double r_pols_if_at_BEF_DECR[2]
    double v_pols_if
    double v_pols_new_biz
    double r_pols_new_biz[16]
    double v_pols_if_at_AFT_DECR
    double v_pols_if_at_BEF_LAPSE
    double r_pols_if_at_BEF_LAPSE[2]
    double v_pols_if_at_BEF_MORT
    double v_pols_death
    double v_pols_lapse
    double v_pols_maturity
    double v_pols_decr_DEATH
    double v_pols_decr_LAPSE
    double v_pols_decr_MATURITY
    double v_claim_pp_DEATH
    double r_claim_pp_DEATH[16]
    double v_claim_pp_LAPSE
    double r_claim_pp_LAPSE[16]
    double v_claim_pp_MATURITY
    double r_claim_pp_MATURITY[16]
    double v_premiums
    double r_premiums[16]
    double v_wd_guar
    double v_wd_excess
    double v_income_payments
    double v_withdrawals
    double r_withdrawals[2]
    double v_claims_LAPSE
    double v_claims_MATURITY
    double v_claims_ALL
    double v_claims_DEATH
    double r_claims_DEATH[2]
    double v_commissions
    double r_commissions[16]
    double v_premium_taxes
    double r_premium_taxes[16]
    double v_inflation_factor
    double r_inflation_factor[16]
    double v_expenses
    double r_expenses[2]
    double v_net_cf
    bint memo_valid_mort_rate_mth_at[1]
    double memo_value_mort_rate_mth_at[1]
    i64 memo_month_mort_rate_mth_at

cdef inline i64 h_duration_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 11:
        s.err |= 16
        return 0
    return s.r_duration_mth[month & 15]

cdef inline bint h_is_active(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 11:
        s.err |= 16
        return 0
    return s.r_is_active[month & 15]

cdef inline bint h_is_anniv(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 11:
        s.err |= 16
        return 0
    return s.r_is_anniv[month & 15]

cdef inline i64 h_anniv_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 11:
        s.err |= 16
        return 0
    return s.r_anniv_mth[month & 15]

cdef inline i64 h_phase_open(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 11:
        s.err |= 16
        return 0
    return s.r_phase_open[month & 15]

cdef inline double h_payout_rate_locked(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_payout_rate_locked[month & 15]

cdef inline double h_lw_pp_at_BEF_WD(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 10:
        s.err |= 16
        return 0
    return s.r_lw_pp_at_BEF_WD[month & 15]

cdef inline double h_av_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_av_pp[month & 15]

cdef inline double h_av_fixed_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_av_fixed_pp[month & 15]

cdef inline double h_wd_charge_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 10:
        s.err |= 16
        return 0
    return s.r_wd_charge_pp[month & 15]

cdef inline double h_mgsv_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_mgsv_pp[month & 1]

cdef inline double h_wd_mva_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 10:
        s.err |= 16
        return 0
    return s.r_wd_mva_pp[month & 15]

cdef inline double h_benefit_base_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_benefit_base_pp[month & 15]

cdef inline i64 h_phase(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_phase[month & 15]

cdef inline bint h_rider_in_force(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_rider_in_force[month & 15]

cdef inline double h_rollup_base_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_rollup_base_pp[month & 15]

cdef inline double h_lw_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_lw_pp[month & 15]

cdef inline double h_wd_guar_paid_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 10:
        s.err |= 16
        return 0
    return s.r_wd_guar_paid_pp[month & 15]

cdef inline double h_wd_excess_paid_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 10:
        s.err |= 16
        return 0
    return s.r_wd_excess_paid_pp[month & 15]

cdef inline double h_wd_clawback_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 10:
        s.err |= 16
        return 0
    return s.r_wd_clawback_pp[month & 15]

cdef inline double h_wd_payment_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 10:
        s.err |= 16
        return 0
    return s.r_wd_payment_pp[month & 15]

cdef inline double h_mort_rate_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 11:
        s.err |= 16
        return 0
    return s.r_mort_rate_mth[month & 15]

cdef inline double h_lapse_rate_base(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 11:
        s.err |= 16
        return 0
    return s.r_lapse_rate_base[month & 15]

cdef inline double h_pols_if_at_BEF_NB(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_pols_if_at_BEF_NB[month & 1]

cdef inline double h_pols_if_at_BEF_DECR(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_pols_if_at_BEF_DECR[month & 1]

cdef inline double h_pols_new_biz(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 11:
        s.err |= 16
        return 0
    return s.r_pols_new_biz[month & 15]

cdef inline double h_pols_if_at_BEF_LAPSE(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_pols_if_at_BEF_LAPSE[month & 1]

cdef inline double h_claim_pp_DEATH(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 10:
        s.err |= 16
        return 0
    return s.r_claim_pp_DEATH[month & 15]

cdef inline double h_claim_pp_LAPSE(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 11:
        s.err |= 16
        return 0
    return s.r_claim_pp_LAPSE[month & 15]

cdef inline double h_claim_pp_MATURITY(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 11:
        s.err |= 16
        return 0
    return s.r_claim_pp_MATURITY[month & 15]

cdef inline double h_premiums(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 11:
        s.err |= 16
        return 0
    return s.r_premiums[month & 15]

cdef inline double h_withdrawals(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_withdrawals[month & 1]

cdef inline double h_claims_DEATH(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_claims_DEATH[month & 1]

cdef inline double h_commissions(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 11:
        s.err |= 16
        return 0
    return s.r_commissions[month & 15]

cdef inline double h_premium_taxes(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 11:
        s.err |= 16
        return 0
    return s.r_premium_taxes[month & 15]

cdef inline double h_inflation_factor(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 10:
        s.err |= 16
        return 0
    return s.r_inflation_factor[month & 15]

cdef inline double h_expenses(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_expenses[month & 1]
cdef inline i64 constant_point_id(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_point_id[nd]

cdef inline i64 constant_age_at_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_age_at_entry[nd]

cdef inline i64 constant_mort_schedule(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_mort_schedule[nd]

cdef inline double constant_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_premium[nd]

cdef inline double constant_policy_count(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_count[nd]

cdef inline i64 constant_duration_mth_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_duration_mth[nd]

cdef inline double constant_pols_if_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.k_duration_mth_init) > (<i64>0)) else 0.0)

cdef inline double constant_bonus_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_bonus_rate[nd]

cdef inline double constant_alloc_indexed(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_alloc_indexed[nd]

cdef inline double constant_alloc_fixed(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (s.k_alloc_indexed))

cdef inline bint constant_glwb_elected(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_glwb_elected[nd]) != (<i64>0))

cdef inline bint constant_is_single_basis(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_single_basis[nd]) != (<i64>0))

cdef inline bint constant_is_joint_basis(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_joint_basis[nd]) != (<i64>0))

cdef inline i64 constant_joint_age(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_joint_age[nd]

cdef inline i64 constant_income_start_age(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_income_start_age[nd]

cdef inline double constant_utilization_intensity(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_utilization_intensity[nd]

cdef inline bint constant_is_credit_cap(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_credit_cap[nd]) != (<i64>0))

cdef inline bint constant_is_credit_par(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_credit_par[nd]) != (<i64>0))

cdef inline bint constant_is_credit_par_cap(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_credit_par_cap[nd]) != (<i64>0))

cdef inline bint constant_is_credit_spread(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_credit_spread[nd]) != (<i64>0))

cdef inline bint constant_is_credit_trigger(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_credit_trigger[nd]) != (<i64>0))

cdef inline double constant_cap_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_cap_rate[nd]

cdef inline double constant_stack_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_stack_factor[nd]

cdef inline double constant_av_int_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_av_int_factor[nd]

cdef inline i64 constant_rollup_number(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_rollup_number[nd]

cdef inline double constant_mva_ref_yield_at_issue(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_mva_ref_yield_at_issue[nd]

cdef inline i64 constant_scenario_number(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_scenario_number[nd]

cdef inline i64 constant_wd_schedule_number(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_wd_schedule_number[nd]

cdef inline double constant_av_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_av_pp_init[nd]

cdef inline double constant_av_fixed_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_av_fixed_pp_init[nd]

cdef inline double constant_av_pp_prev_anniv_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_av_pp_prev_anniv_init[nd]

cdef inline double constant_av_fixed_pp_prev_anniv_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_av_fixed_pp_prev_anniv_init[nd]

cdef inline double constant_benefit_base_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_benefit_base_pp_init[nd]

cdef inline double constant_rollup_base_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_rollup_base_pp_init[nd]

cdef inline double constant_mgsv_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_mgsv_pp_init[nd]

cdef inline double constant_lw_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_lw_pp_init[nd]

cdef inline double constant_payout_rate_locked_prev_anniv_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_payout_rate_locked_prev_anniv_init[nd]

cdef inline i64 constant_phase_prev_anniv_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_phase_prev_anniv_init[nd]

cdef inline double constant_index_level_prev_anniv_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_index_level_prev_anniv_init[nd]

cdef inline i64 constant_policy_term(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>((<i64>(<u64>(<i64>120) - <u64>(s.k_age_at_entry)))) + <u64>(<i64>1)))

cdef inline i64 constant_maturity_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(<i64>12) * <u64>(s.k_policy_term)))

cdef inline i64 constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_n = 0
    if ((s.k_age_at_entry) < (<i64>40)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    else:
        if ((s.k_age_at_entry) > (<i64>80)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 1
            return 0
        else:
            if ((s.k_maturity_mth) <= (<i64>0)):
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 1
                return 0
            else:
                l_n = (<i64>(<u64>(s.k_maturity_mth) - <u64>(s.k_duration_mth_init)))
                if ((l_n) <= (<i64>0)):
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 1
                    return 0
                else:
                    if ((b.v_mort_age_lasts[1 * ix_(&s.err, s.k_mort_schedule, 3)]) < (<i64>120)):
                        s.err |= 8
                        if not s.cell_error:
                            s.cell_error = 1
                        return 0
                    else:
                        return l_n

cdef inline i64 lazy_constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_proj_len:
        s.k_proj_len = constant_proj_len(b, nd, s, 0)
        s.ready_proj_len = True
    return s.k_proj_len

cdef inline i64 constant_t_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_i(<i64>0, (<i64>(0 - <u64>(s.k_duration_mth_init))))

cdef inline double constant_cap_rate_in_force(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0025, s.k_cap_rate)

cdef inline double constant_fixed_rate_in_force(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.01, 0.023)

cdef inline bint constant_is_step_up_annual(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return True

cdef inline bint constant_is_step_up_at_exercise(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return False

cdef inline bint constant_is_rb_pro_rata(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return True

cdef inline bint constant_is_rb_dollar(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return False

cdef inline bint constant_is_collar_gross(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return True

cdef inline bint constant_is_collar_surrender_value(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return False

cdef inline i64 phase_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline i64 phase_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, s.v_duration_mth, <i64>12)

cdef inline i64 phase_policy_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.v_duration) + <u64>(<i64>1)))

cdef inline bint phase_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (s.v_duration_mth)) and ((s.v_duration_mth) < (s.k_maturity_mth)))

cdef inline bint phase_is_anniv(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>11))

cdef inline i64 phase_anniv_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>((<i64>(<u64>(t) + <u64>(<i64>11)))) - <u64>(mod_i_(&s.err, s.v_duration_mth, <i64>12))))

cdef inline i64 phase_year_open_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>((<i64>(<u64>(t) - <u64>(<i64>1)))) - <u64>(mod_i_(&s.err, s.v_duration_mth, <i64>12))))

cdef inline i64 phase_age(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_age_at_entry) + <u64>(s.v_duration)))

cdef inline i64 phase_covered_age(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.k_is_joint_basis:
        return (<i64>(<u64>(min_i(s.k_age_at_entry, s.k_joint_age)) + <u64>(s.v_duration)))
    else:
        return s.v_age

cdef inline i64 phase_exercise_age(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.v_covered_age) + <u64>(<i64>1)))

cdef inline double phase_index_return(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prior = 0
    cdef i64 l_y = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_y = s.v_duration
        l_prior = call_keyed_index_level(b, nd, s, t, l_y)
        if ((l_prior) <= (0.0)):
            return 0.0
        else:
            return ((divc_d_(&s.err, call_keyed_index_level(b, nd, s, t, (<i64>(<u64>(l_y) + <u64>(<i64>1)))), l_prior)) - (1.0))

cdef inline double phase_credit_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_net = 0
    cdef double l_raw = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_net = ((s.v_index_return) - (0.0))
        if s.k_is_credit_cap:
            l_raw = min_d(s.k_cap_rate_in_force, l_net)
            return max_d(0.0, l_raw)
        else:
            if s.k_is_credit_par:
                l_raw = ((0.8) * (l_net))
                return max_d(0.0, l_raw)
            else:
                if s.k_is_credit_par_cap:
                    l_raw = min_d(s.k_cap_rate_in_force, ((0.8) * (l_net)))
                    return max_d(0.0, l_raw)
                else:
                    if s.k_is_credit_spread:
                        l_raw = ((((0.8) * (l_net))) - (0.02))
                        return max_d(0.0, l_raw)
                    else:
                        if s.k_is_credit_trigger:
                            l_raw = (0.045 if ((l_net) >= (0.0)) else 0.0)
                            return max_d(0.0, l_raw)
                        else:
                            s.err |= 8
                            if not s.cell_error:
                                s.cell_error = 2
                            return 0

cdef inline double phase_av_pp_year_open(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_prev = s.v_year_open_mth
        if ((l_prev) >= (s.k_t_entry)):
            return h_av_pp(s, l_prev, t + (0))
        else:
            if ((s.k_duration_mth_init) > (<i64>0)):
                return s.k_av_pp_prev_anniv_init
            else:
                return call_pure_prem_to_av_pp(b, nd, s, s.k_t_entry)

cdef inline double phase_av_fixed_pp_year_open(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_prev = s.v_year_open_mth
        if ((l_prev) >= (s.k_t_entry)):
            return h_av_fixed_pp(s, l_prev, t + (0))
        else:
            if ((s.k_duration_mth_init) > (<i64>0)):
                return s.k_av_fixed_pp_prev_anniv_init
            else:
                return ((s.k_alloc_fixed) * (call_pure_prem_to_av_pp(b, nd, s, s.k_t_entry)))

cdef inline double phase_av_indexed_pp_year_open(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_av_pp_year_open) - (s.v_av_fixed_pp_year_open))

cdef inline i64 phase_phase_year_open(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_prev = 0
    if ((s.v_duration_mth) < (<i64>0)):
        return <i64>0
    else:
        if ((s.v_duration_mth) >= (s.k_maturity_mth)):
            return <i64>5
        else:
            l_prev = s.v_year_open_mth
            if ((l_prev) >= (s.k_t_entry)):
                return h_phase(s, l_prev, t + (0))
            else:
                if ((s.k_duration_mth_init) > (<i64>0)):
                    return s.k_phase_prev_anniv_init
                else:
                    return <i64>1

cdef inline bint phase_rider_in_force_open(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_prev = 0
    if (not (s.v_is_active)):
        return False
    else:
        l_prev = s.v_year_open_mth
        if ((l_prev) >= (s.k_t_entry)):
            return h_rider_in_force(s, l_prev, t + (0))
        else:
            return s.k_glwb_elected

cdef inline bint phase_is_exercise(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return False
    else:
        if (not (s.k_glwb_elected)):
            return False
        else:
            if ((s.v_phase_year_open) != (<i64>1)):
                return False
            else:
                if (not (s.v_rider_in_force_open)):
                    return False
                else:
                    return ((s.v_exercise_age) >= (max_i(<i64>50, s.k_income_start_age)))

cdef inline i64 phase_phase_open(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_opening = 0
    if ((s.v_duration_mth) < (<i64>0)):
        return <i64>0
    else:
        if ((s.v_duration_mth) >= (s.k_maturity_mth)):
            return <i64>5
        else:
            l_opening = s.v_phase_year_open
            if (((l_opening) == (<i64>1)) and s.v_is_exercise):
                return <i64>2
            else:
                return l_opening

cdef inline double phase_index_credit_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_opening = 0
    if ((not (s.v_is_active)) or (not (s.v_is_anniv))):
        return 0.0
    else:
        l_opening = s.v_phase_open
        if (((l_opening) == (<i64>3)) or ((l_opening) == (<i64>4))):
            return 0.0
        else:
            return ((s.v_av_indexed_pp_year_open) * (s.v_credit_rate))

cdef inline double phase_prem_to_av_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((s.v_duration_mth) == (<i64>0)):
        return ((s.k_premium_pp) * (((1.0) + (s.k_bonus_rate))))
    else:
        return 0.0

cdef inline double phase_av_fixed_pp_at_BEF_INV(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_val = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_val = (h_av_fixed_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_av_fixed_pp_init)
        l_val = ((l_val) + (((s.k_alloc_fixed) * (s.v_prem_to_av_pp))))
        return l_val

cdef inline double phase_fixed_interest_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_fixed = 0
    cdef i64 l_opening = 0
    cdef double l_rate = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_opening = s.v_phase_open
        if (((l_opening) == (<i64>3)) or ((l_opening) == (<i64>4))):
            return 0.0
        else:
            l_fixed = s.k_fixed_rate_in_force
            if ((((1.0) + (l_fixed))) < (0.0)):
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 3
                return 0
            else:
                l_rate = ((pow_d_(&s.err, ((1.0) + (l_fixed)), 0.08333333333333333)) - (1.0))
                return ((s.v_av_fixed_pp_at_BEF_INV) * (l_rate))

cdef inline double phase_fixed_interest_ann_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_opening = 0
    if ((not (s.v_is_active)) or (not (s.v_is_anniv))):
        return 0.0
    else:
        l_opening = s.v_phase_open
        if (((l_opening) == (<i64>3)) or ((l_opening) == (<i64>4))):
            return 0.0
        else:
            return ((s.v_av_fixed_pp_year_open) * (s.k_fixed_rate_in_force))

cdef inline double phase_inv_income_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((s.k_av_int_factor) * (s.v_index_credit_pp))) + (s.v_fixed_interest_pp))

cdef inline double phase_benefit_base_pp_at_BEF_ROLLUP(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_opening = 0
    cdef i64 l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        if ((not (s.k_glwb_elected)) or (not (s.v_rider_in_force_open))):
            return 0.0
        else:
            l_prev = s.v_year_open_mth
            if ((l_prev) >= (s.k_t_entry)):
                l_opening = h_benefit_base_pp(s, l_prev, t + (0))
            else:
                if ((s.k_duration_mth_init) > (<i64>0)):
                    l_opening = s.k_benefit_base_pp_init
                else:
                    l_opening = s.k_premium_pp
            return l_opening

cdef inline double phase_rider_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_opening = 0
    if ((not (s.v_is_active)) or (not (s.v_is_anniv))):
        return 0.0
    else:
        if (not (s.v_rider_in_force_open)):
            return 0.0
        else:
            l_opening = s.v_phase_open
            if (((l_opening) == (<i64>3)) or ((l_opening) == (<i64>4))):
                return 0.0
            else:
                return ((min_d(0.0095, 0.015)) * (s.v_benefit_base_pp_at_BEF_ROLLUP))

cdef inline double phase_av_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_val = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_val = (h_av_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_av_pp_init)
        l_val = ((l_val) + (s.v_prem_to_av_pp))
        l_val = ((l_val) + (s.v_inv_income_pp))
        l_val = ((l_val) - (s.v_rider_charge_pp))
        return l_val

cdef inline double phase_payout_rate_locked(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        if s.v_is_exercise:
            return call_keyed_payout_rate_at(b, nd, s, t, s.v_exercise_age)
        else:
            l_prev = s.v_year_open_mth
            if ((l_prev) >= (s.k_t_entry)):
                return h_payout_rate_locked(s, l_prev, t + (0))
            else:
                if ((s.k_duration_mth_init) > (<i64>0)):
                    return s.k_payout_rate_locked_prev_anniv_init
                else:
                    return 0.0

cdef inline bint phase_step_up_applies(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_opening = 0
    if ((not (s.v_is_active)) or (not (s.v_is_anniv))):
        return False
    else:
        if (not (s.k_glwb_elected)):
            return False
        else:
            l_opening = s.v_phase_open
            if (((l_opening) == (<i64>3)) or ((l_opening) == (<i64>4))):
                return False
            else:
                if s.k_is_step_up_annual:
                    return True
                else:
                    if s.k_is_step_up_at_exercise:
                        return s.v_is_exercise
                    else:
                        s.err |= 8
                        if not s.cell_error:
                            s.cell_error = 4
                        return 0

cdef inline double phase_rollup_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return call_keyed_rollup_rate_py(b, nd, s, t, s.v_policy_year)

cdef inline bint phase_in_growth_period(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return False
    else:
        if (not (s.k_glwb_elected)):
            return False
        else:
            if ((s.v_policy_year) > (<i64>20)):
                return False
            else:
                return ((s.v_phase_year_open) == (<i64>1))

cdef inline double phase_rollup_base_pp_year_open(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_prev = s.v_year_open_mth
        if ((l_prev) >= (s.k_t_entry)):
            return h_rollup_base_pp(s, l_prev, t + (0))
        else:
            if ((s.k_duration_mth_init) > (<i64>0)):
                return s.k_rollup_base_pp_init
            else:
                return (s.k_premium_pp if s.k_glwb_elected else 0.0)

cdef inline double phase_rollup_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_anniv)) or (not (s.v_in_growth_period))):
        return 0.0
    else:
        return ((s.v_rollup_rate) * (s.v_rollup_base_pp_year_open))

cdef inline double phase_stack_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_anniv)) or (not (s.v_in_growth_period))):
        return 0.0
    else:
        return ((s.k_stack_factor) * (max_d(0.0, ((s.v_index_credit_pp) + (s.v_fixed_interest_ann_pp)))))

cdef inline double phase_benefit_base_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_opening = 0
    cdef i64 l_prev = 0
    cdef double l_val = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        if ((not (s.k_glwb_elected)) or (not (s.v_rider_in_force_open))):
            return 0.0
        else:
            l_prev = s.v_year_open_mth
            if ((l_prev) >= (s.k_t_entry)):
                l_opening = h_benefit_base_pp(s, l_prev, t + (0))
            else:
                if ((s.k_duration_mth_init) > (<i64>0)):
                    l_opening = s.k_benefit_base_pp_init
                else:
                    l_opening = s.k_premium_pp
            l_val = ((((l_opening) + (s.v_rollup_pp))) + (s.v_stack_pp))
            if s.v_step_up_applies:
                l_val = max_d(l_val, s.v_av_pp_at_BEF_WD)
            return l_val

cdef inline double phase_lw_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_candidate = 0
    cdef i64 l_opening = 0
    cdef i64 l_prev = 0
    cdef double l_prior = 0
    cdef double l_val = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_prev = s.v_year_open_mth
        if ((l_prev) >= (s.k_t_entry)):
            l_prior = h_lw_pp(s, l_prev, t + (0))
        else:
            if ((s.k_duration_mth_init) > (<i64>0)):
                l_prior = s.k_lw_pp_init
            else:
                l_prior = 0.0
        l_opening = s.v_phase_open
        if (not (s.v_is_anniv)):
            return (0.0 if ((l_opening) == (<i64>4)) else l_prior)
        else:
            if ((l_opening) == (<i64>4)):
                l_val = 0.0
            else:
                if ((l_opening) == (<i64>3)):
                    l_val = l_prior
                else:
                    if ((l_opening) == (<i64>2)):
                        l_candidate = ((s.v_payout_rate_locked) * (s.v_benefit_base_pp_at_BEF_WD))
                        l_val = (l_candidate if s.v_is_exercise else max_d(l_prior, l_candidate))
                    else:
                        l_val = 0.0
            return l_val

cdef inline double phase_wd_scheduled_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or (not (s.v_is_anniv))):
        return 0.0
    else:
        return call_keyed_wd_scheduled_at(b, nd, s, t, s.v_duration)

cdef inline double phase_wd_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_opening = 0
    if ((not (s.v_is_active)) or (not (s.v_is_anniv))):
        return 0.0
    else:
        l_opening = s.v_phase_open
        if ((l_opening) == (<i64>4)):
            return 0.0
        else:
            if ((l_opening) == (<i64>3)):
                return s.v_lw_pp_at_BEF_WD
            else:
                if ((l_opening) == (<i64>2)):
                    return ((((s.k_utilization_intensity) * (s.v_lw_pp_at_BEF_WD))) + (s.v_wd_scheduled_pp))
                else:
                    return s.v_wd_scheduled_pp

cdef inline double phase_av_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_opening = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_opening = (((h_av_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_av_pp_init)) + (s.v_prem_to_av_pp))
        return max_d(0.0, ((((((l_opening) + (s.v_inv_income_pp))) - (s.v_rider_charge_pp))) - (s.v_wd_pp)))

cdef inline double phase_av_fixed_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_opening = 0
    cdef double l_share = 0
    cdef double l_total = 0
    cdef double l_val = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_opening = (((h_av_fixed_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_av_fixed_pp_init)) + (((s.k_alloc_fixed) * (s.v_prem_to_av_pp))))
        l_val = max_d(0.0, ((((l_opening) + (s.v_fixed_interest_pp))) - (s.v_rider_charge_pp)))
        l_total = s.v_av_pp_at_BEF_WD
        if ((l_total) <= (0.0)):
            return 0.0
        else:
            l_share = min_d(1.0, max_d(0.0, divc_d_(&s.err, s.v_wd_pp, l_total)))
            return max_d(0.0, ((l_val) * (((1.0) - (l_share)))))

cdef inline double phase_surr_charge_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return call_keyed_surr_charge_rate_py(b, nd, s, t, s.v_policy_year)

cdef inline double phase_vest_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return call_keyed_vest_rate_py(b, nd, s, t, s.v_policy_year)

cdef inline double phase_wd_excess_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0, ((s.v_wd_pp) - (s.v_lw_pp_at_BEF_WD)))

cdef inline double phase_free_wd_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_av_pp_year_open

cdef inline double phase_free_wd_allow(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((0.1) * (s.v_free_wd_base))

cdef inline double phase_wd_free_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_allow = 0
    cdef double l_lw = 0
    cdef double l_wd = 0
    if ((not (s.v_is_active)) or (not (s.v_is_anniv))):
        return 0.0
    else:
        if ((s.v_phase_open) == (<i64>2)):
            l_allow = s.v_free_wd_allow
            l_lw = s.v_lw_pp_at_BEF_WD
            return min_d(l_allow, l_lw)
        else:
            l_allow = s.v_free_wd_allow
            l_wd = s.v_wd_pp
            return min_d(l_allow, l_wd)

cdef inline double phase_free_wd_remain(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_free_wd_allow) - (s.v_wd_free_pp))

cdef inline double phase_wd_charge_base_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_opening = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_opening = s.v_phase_open
        if (((l_opening) == (<i64>3)) or ((l_opening) == (<i64>4))):
            return 0.0
        else:
            if ((l_opening) == (<i64>2)):
                return max_d(0.0, ((s.v_wd_excess_pp) - (s.v_free_wd_remain)))
            else:
                return max_d(0.0, ((s.v_wd_pp) - (s.v_free_wd_allow)))

cdef inline double phase_wd_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_surr_charge_rate) * (s.v_wd_charge_base_pp))

cdef inline double phase_mva_term(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return max_d(0.0, (((<double>(<i64>10))) - ((((<double>((<i64>(<u64>(s.v_duration_mth) + <u64>(<i64>1)))))) / (12.0)))))

cdef inline bint phase_mva_in_force(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_mva_term) > (0.0))

cdef inline double phase_mva_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_mva_in_force)):
        return 0.0
    else:
        return ((pow_d_(&s.err, divc_d_(&s.err, ((1.0) + (s.k_mva_ref_yield_at_issue)), ((1.0) + (call_keyed_mva_ref_yield(b, nd, s, t, (<i64>(<u64>(s.v_duration) + <u64>(<i64>1))))))), s.v_mva_term)) - (1.0))

cdef inline double phase_mgsv_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or (not (s.v_is_anniv))):
        return 0.0
    else:
        return 0.0

cdef inline double phase_prem_to_mgsv_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((s.v_duration_mth) == (<i64>0)):
        return ((0.875) * (s.k_premium_pp))
    else:
        return 0.0

cdef inline double phase_mgsv_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_accrued = 0
    cdef double l_charge = 0
    cdef double l_opening = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_opening = (((h_mgsv_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_mgsv_pp_init)) + (s.v_prem_to_mgsv_pp))
        l_accrued = ((l_opening) * (pow_d_(&s.err, 1.01, 0.08333333333333333)))
        if (not (s.v_is_anniv)):
            return max_d(0.0, l_accrued)
        else:
            l_charge = 0.0
            return max_d(0.0, ((((((l_accrued) - (s.v_wd_pp))) - (s.v_mgsv_charge_pp))) - (l_charge)))

cdef inline double phase_wd_mva_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_bonus = 0
    cdef double l_charge = 0
    cdef double l_floor = 0
    cdef double l_gross = 0
    cdef double l_limit = 0
    cdef double l_raw = 0
    cdef double l_reference = 0
    cdef double l_vested = 0
    l_base = s.v_wd_charge_base_pp
    l_gross = s.v_wd_pp
    l_raw = ((s.v_mva_rate) * (l_base))
    if s.k_is_collar_gross:
        l_reference = l_gross
        l_charge = ((s.v_surr_charge_rate) * (l_base))
        l_vested = s.v_vest_rate
        l_bonus = s.k_bonus_rate
        l_floor = s.v_mgsv_pp
        l_limit = max_d(0.0, ((((((l_reference) - (l_charge))) - (((((((1.0) - (l_vested))) * (divc_d_(&s.err, l_bonus, ((1.0) + (l_bonus)))))) * (l_base))))) - (l_floor)))
        return max_d((-(l_limit)), min_d(l_limit, l_raw))
    else:
        if s.k_is_collar_surrender_value:
            l_reference = s.v_av_pp
            l_charge = ((s.v_surr_charge_rate) * (l_base))
            l_vested = s.v_vest_rate
            l_bonus = s.k_bonus_rate
            l_floor = s.v_mgsv_pp
            l_limit = max_d(0.0, ((((((l_reference) - (l_charge))) - (((((((1.0) - (l_vested))) * (divc_d_(&s.err, l_bonus, ((1.0) + (l_bonus)))))) * (l_base))))) - (l_floor)))
            return max_d((-(l_limit)), min_d(l_limit, l_raw))
        else:
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 5
            return 0

cdef inline bint phase_depletion_cause(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return False
    else:
        return (((s.v_wd_excess_pp) > (0.0)) or ((s.v_wd_charge_pp) > (0.0)) or ((s.v_wd_mva_pp) < (0.0)))

cdef inline double phase_wd_reduction_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_av = 0
    cdef double l_denom = 0
    cdef double l_excess = 0
    cdef double l_gross = 0
    cdef double l_lw = 0
    cdef i64 l_opening = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_opening = s.v_phase_open
        if (((l_opening) == (<i64>3)) or ((l_opening) == (<i64>4))):
            return 0.0
        else:
            l_av = s.v_av_pp_at_BEF_WD
            if ((l_opening) == (<i64>2)):
                l_lw = s.v_lw_pp_at_BEF_WD
            else:
                l_lw = 0.0
            l_gross = s.v_wd_pp
            l_excess = max_d(0.0, ((l_gross) - (l_lw)))
            if ((l_excess) <= (0.0)):
                return 0.0
            else:
                l_denom = ((l_av) - (l_lw))
                if ((l_denom) <= (0.0)):
                    return 1.0
                else:
                    return min_d(1.0, divc_d_(&s.err, l_excess, l_denom))

cdef inline double phase_benefit_base_pp_at_EOY(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_opening = 0
    cdef i64 l_prev = 0
    cdef double l_val = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        if ((not (s.k_glwb_elected)) or (not (s.v_rider_in_force_open))):
            return 0.0
        else:
            l_prev = s.v_year_open_mth
            if ((l_prev) >= (s.k_t_entry)):
                l_opening = h_benefit_base_pp(s, l_prev, t + (0))
            else:
                if ((s.k_duration_mth_init) > (<i64>0)):
                    l_opening = s.k_benefit_base_pp_init
                else:
                    l_opening = s.k_premium_pp
            l_val = ((((l_opening) + (s.v_rollup_pp))) + (s.v_stack_pp))
            if s.v_step_up_applies:
                l_val = max_d(l_val, s.v_av_pp_at_BEF_WD)
            return ((l_val) * (((1.0) - (s.v_wd_reduction_rate))))

cdef inline double phase_benefit_base_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_benefit_base_pp_at_EOY

cdef inline i64 phase_phase(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_opening = 0
    if ((s.v_duration_mth) < (<i64>0)):
        return <i64>0
    else:
        if ((s.v_duration_mth) >= (s.k_maturity_mth)):
            return <i64>5
        else:
            l_opening = s.v_phase_open
            if ((l_opening) == (<i64>4)):
                return <i64>4
            else:
                if ((l_opening) == (<i64>3)):
                    return <i64>3
                else:
                    if (not (s.v_is_anniv)):
                        return l_opening
                    else:
                        if (s.k_glwb_elected and ((s.v_benefit_base_pp) <= (0.0))):
                            return <i64>4
                        else:
                            if ((s.v_av_pp) <= (0.0)):
                                if (((l_opening) == (<i64>2)) and (not (s.v_depletion_cause))):
                                    return <i64>3
                                else:
                                    return <i64>4
                            else:
                                return l_opening

cdef inline bint phase_rider_in_force(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return False
    else:
        if (not (s.k_glwb_elected)):
            return False
        else:
            if (not (s.v_rider_in_force_open)):
                return False
            else:
                if ((s.v_phase) == (<i64>4)):
                    return False
                else:
                    return ((s.v_benefit_base_pp) > (0.0))

cdef inline double phase_rollup_base_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_opening = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_opening = s.v_rollup_base_pp_year_open
        if s.k_is_rb_pro_rata:
            return ((l_opening) * (((1.0) - (s.v_wd_reduction_rate))))
        else:
            if s.k_is_rb_dollar:
                return max_d(0.0, ((l_opening) - (s.v_wd_pp)))
            else:
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 6
                return 0

cdef inline double phase_lw_pp_at_EOY(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_candidate = 0
    cdef i64 l_opening = 0
    cdef i64 l_prev = 0
    cdef double l_prior = 0
    cdef double l_val = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_prev = s.v_year_open_mth
        if ((l_prev) >= (s.k_t_entry)):
            l_prior = h_lw_pp(s, l_prev, t + (0))
        else:
            if ((s.k_duration_mth_init) > (<i64>0)):
                l_prior = s.k_lw_pp_init
            else:
                l_prior = 0.0
        l_opening = s.v_phase_open
        if (not (s.v_is_anniv)):
            return (0.0 if ((l_opening) == (<i64>4)) else l_prior)
        else:
            if ((l_opening) == (<i64>4)):
                l_val = 0.0
            else:
                if ((l_opening) == (<i64>3)):
                    l_val = l_prior
                else:
                    if ((l_opening) == (<i64>2)):
                        l_candidate = ((s.v_payout_rate_locked) * (s.v_benefit_base_pp_at_BEF_WD))
                        l_val = (l_candidate if s.v_is_exercise else max_d(l_prior, l_candidate))
                    else:
                        l_val = 0.0
            return ((l_val) * (((1.0) - (s.v_wd_reduction_rate))))

cdef inline double phase_lw_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_lw_pp_at_EOY

cdef inline double phase_wd_guar_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_lw = 0
    cdef double l_wd = 0
    l_wd = s.v_wd_pp
    l_lw = s.v_lw_pp_at_BEF_WD
    return min_d(l_wd, l_lw)

cdef inline double phase_wd_unfunded_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_av = 0
    cdef double l_wd = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        if ((s.v_phase) != (<i64>4)):
            return 0.0
        else:
            l_wd = s.v_wd_pp
            l_av = s.v_av_pp_at_BEF_WD
            return ((l_wd) - (min_d(l_wd, max_d(0.0, l_av))))

cdef inline double phase_wd_guar_paid_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0, ((s.v_wd_guar_pp) - (max_d(0.0, ((s.v_wd_unfunded_pp) - (s.v_wd_excess_pp))))))

cdef inline double phase_wd_excess_paid_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0, ((s.v_wd_excess_pp) - (s.v_wd_unfunded_pp)))

cdef inline double phase_surr_charge_base_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        if ((s.v_phase) == (<i64>3)):
            return 0.0
        else:
            return max_d(0.0, ((s.v_av_pp) - (s.v_free_wd_remain)))

cdef inline double phase_wd_clawback_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_bonus = 0
    cdef double l_vested = 0
    l_base = s.v_wd_charge_base_pp
    l_vested = s.v_vest_rate
    l_bonus = s.k_bonus_rate
    return ((((((1.0) - (l_vested))) * (divc_d_(&s.err, l_bonus, ((1.0) + (l_bonus)))))) * (l_base))

cdef inline double phase_wd_payment_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((((((s.v_wd_pp) - (s.v_wd_unfunded_pp))) - (s.v_wd_charge_pp))) - (s.v_wd_clawback_pp))) + (s.v_wd_mva_pp))

cdef inline double phase_surr_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_surr_charge_rate) * (s.v_surr_charge_base_pp))

cdef inline double phase_surr_clawback_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_bonus = 0
    cdef double l_vested = 0
    l_base = s.v_surr_charge_base_pp
    l_vested = s.v_vest_rate
    l_bonus = s.k_bonus_rate
    return ((((((1.0) - (l_vested))) * (divc_d_(&s.err, l_bonus, ((1.0) + (l_bonus)))))) * (l_base))

cdef inline double phase_mva_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_bonus = 0
    cdef double l_charge = 0
    cdef double l_floor = 0
    cdef double l_gross = 0
    cdef double l_limit = 0
    cdef double l_raw = 0
    cdef double l_reference = 0
    cdef double l_vested = 0
    l_base = s.v_surr_charge_base_pp
    l_gross = s.v_av_pp
    l_raw = ((s.v_mva_rate) * (l_base))
    if s.k_is_collar_gross:
        l_reference = l_gross
        l_charge = ((s.v_surr_charge_rate) * (l_base))
        l_vested = s.v_vest_rate
        l_bonus = s.k_bonus_rate
        l_floor = s.v_mgsv_pp
        l_limit = max_d(0.0, ((((((l_reference) - (l_charge))) - (((((((1.0) - (l_vested))) * (divc_d_(&s.err, l_bonus, ((1.0) + (l_bonus)))))) * (l_base))))) - (l_floor)))
        return max_d((-(l_limit)), min_d(l_limit, l_raw))
    else:
        if s.k_is_collar_surrender_value:
            l_reference = s.v_av_pp
            l_charge = ((s.v_surr_charge_rate) * (l_base))
            l_vested = s.v_vest_rate
            l_bonus = s.k_bonus_rate
            l_floor = s.v_mgsv_pp
            l_limit = max_d(0.0, ((((((l_reference) - (l_charge))) - (((((((1.0) - (l_vested))) * (divc_d_(&s.err, l_bonus, ((1.0) + (l_bonus)))))) * (l_base))))) - (l_floor)))
            return max_d((-(l_limit)), min_d(l_limit, l_raw))
        else:
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 7
            return 0

cdef inline double phase_surr_value_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((s.v_phase) == (<i64>3)):
        return 0.0
    else:
        return ((((((s.v_av_pp) - (s.v_surr_charge_pp))) - (s.v_surr_clawback_pp))) + (s.v_mva_pp))

cdef inline double phase_surr_benefit_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_floor = 0
    cdef double l_value = 0
    if ((s.v_phase) == (<i64>3)):
        return 0.0
    else:
        l_value = s.v_surr_value_pp
        l_floor = s.v_mgsv_pp
        return max_d(l_value, l_floor)

cdef inline double phase_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_start = 0
    l_start = (max_i(s.k_t_entry, (<i64>(<u64>(t) - <u64>(mod_i_(&s.err, s.v_duration_mth, <i64>12))))) if s.v_is_active else t)
    return memo_call_pure_mort_rate_mth_at(b, nd, s, l_start)

cdef inline double phase_shock_lapse_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        if ((not (s.k_glwb_elected)) or (not (s.v_rider_in_force_open))):
            return 0.33
        else:
            if ((s.v_phase_open) == (<i64>1)):
                return 0.1
            else:
                return 0.05

cdef inline double phase_lapse_rate_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_year = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_year = s.v_policy_year
        if ((l_year) == (<i64>11)):
            return s.v_shock_lapse_rate
        else:
            if ((l_year) <= (<i64>3)):
                return 0.02
            else:
                if ((l_year) <= (<i64>6)):
                    return 0.03
                else:
                    if ((l_year) <= (<i64>9)):
                        return 0.04
                    else:
                        if ((l_year) <= (<i64>10)):
                            return 0.05
                        else:
                            return 0.06

cdef inline double phase_lapse_moneyness_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_a = 0
    cdef double l_av = 0
    cdef double l_ratio = 0
    if (not (h_is_active(s, t, t + (11)))):
        return 1.0
    else:
        l_a = h_anniv_mth(s, t, t + (11))
        l_av = h_av_pp(s, l_a, t + (11))
        if ((l_av) <= (0.0)):
            return 0.2
        else:
            l_ratio = divc_d_(&s.err, h_benefit_base_pp(s, l_a, t + (11)), l_av)
            return min_d(1.0, max_d(0.2, ((1.0) - (((0.6) * (max_d(0.0, ((l_ratio) - (1.0)))))))))

cdef inline double phase_lapse_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_a = 0
    cdef i64 l_closing = 0
    if (not (h_is_active(s, t, t + (11)))):
        return 0.0
    else:
        l_a = h_anniv_mth(s, t, t + (11))
        if ((h_phase_open(s, l_a, t + (11))) == (<i64>4)):
            return 0.0
        else:
            l_closing = h_phase(s, l_a, t + (11))
            if ((l_closing) == (<i64>4)):
                return 1.0
            else:
                if ((l_closing) == (<i64>3)):
                    return 0.0
                else:
                    return min_d(0.35, ((h_lapse_rate_base(s, t, t + (11))) * (s.v_lapse_moneyness_factor)))

cdef inline double phase_lapse_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_w = 0
    l_w = s.v_lapse_rate
    if ((l_w) >= (1.0)):
        return (1.0 if h_is_anniv(s, t, t + (11)) else 0.0)
    else:
        return ((1.0) - (pow_d_(&s.err, ((1.0) - (l_w)), 0.08333333333333333)))

cdef inline double phase_pols_if_at_BEF_NB(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (h_is_active(s, t, t + (10)))):
        return 0.0
    else:
        if ((t) == (s.k_t_entry)):
            return s.k_pols_if_init
        else:
            return ((((((h_pols_if_at_BEF_NB(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (h_pols_new_biz(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (10))))) * (((1.0) - (h_mort_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (10))))))) * (((1.0) - (s.v_lapse_rate_mth))))

cdef inline double phase_pols_if_at_BEF_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_pols_if_at_BEF_NB) + (h_pols_new_biz(s, t, t + (10))))

cdef inline double phase_pols_if(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_pols_if_at_BEF_DECR

cdef inline double phase_pols_new_biz(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.v_duration_mth) == (<i64>0)) else 0.0)

cdef inline double phase_pols_if_at_AFT_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_pols = 0
    if (not (h_is_active(s, t, t + (11)))):
        return 0.0
    else:
        l_pols = ((h_pols_if_at_BEF_DECR(s, t, t + (1))) * (((1.0) - (h_mort_rate_mth(s, t, t + (11))))))
        return ((l_pols) * (((1.0) - (s.v_lapse_rate_mth))))

cdef inline double phase_pols_if_at_BEF_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_pols = 0
    if (not (h_is_active(s, t, t + (10)))):
        return 0.0
    else:
        l_pols = ((s.v_pols_if_at_BEF_DECR) * (((1.0) - (h_mort_rate_mth(s, t, t + (10))))))
        return l_pols

cdef inline double phase_pols_if_at_BEF_MORT(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_pols_if_at_BEF_NB) + (h_pols_new_biz(s, t, t + (10))))

cdef inline double phase_pols_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (h_is_active(s, t, t + (10)))):
        return 0.0
    else:
        return ((s.v_pols_if_at_BEF_MORT) * (h_mort_rate_mth(s, t, t + (10))))

cdef inline double phase_pols_lapse(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (h_is_active(s, t, t + (11)))):
        return 0.0
    else:
        return ((h_pols_if_at_BEF_LAPSE(s, t, t + (1))) * (s.v_lapse_rate_mth))

cdef inline double phase_pols_maturity(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((h_duration_mth(s, t, t + (11))) != ((<i64>(<u64>(s.k_maturity_mth) - <u64>(<i64>1))))):
        return 0.0
    else:
        return s.v_pols_if_at_AFT_DECR

cdef inline double phase_pols_decr_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_pols_death

cdef inline double phase_pols_decr_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_pols_lapse

cdef inline double phase_pols_decr_MATURITY(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_pols_maturity

cdef inline double phase_claim_pp_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_av = 0
    cdef double l_floor = 0
    if ((s.v_phase) == (<i64>3)):
        return 0.0
    else:
        l_av = s.v_av_pp
        l_floor = s.v_mgsv_pp
        return max_d(l_av, l_floor)

cdef inline double phase_claim_pp_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((s.v_phase) == (<i64>3)):
        return 0.0
    else:
        return s.v_surr_benefit_pp

cdef inline double phase_claim_pp_MATURITY(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_av = 0
    cdef double l_floor = 0
    if ((s.v_phase) == (<i64>3)):
        return 0.0
    else:
        l_av = s.v_av_pp
        l_floor = s.v_mgsv_pp
        return max_d(l_av, l_floor)

cdef inline double phase_premiums(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.k_premium_pp) * (s.v_pols_new_biz))

cdef inline double phase_wd_guar(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (h_is_active(s, t, t + (10)))) or ((h_phase_open(s, t, t + (10))) == (<i64>3))):
        return 0.0
    else:
        return ((h_wd_guar_paid_pp(s, t, t + (10))) * (s.v_pols_if))

cdef inline double phase_wd_excess(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_net = 0
    if (not (h_is_active(s, t, t + (10)))):
        return 0.0
    else:
        l_net = ((((((h_wd_excess_paid_pp(s, t, t + (10))) - (h_wd_charge_pp(s, t, t + (10))))) - (h_wd_clawback_pp(s, t, t + (10))))) + (h_wd_mva_pp(s, t, t + (10))))
        return ((l_net) * (s.v_pols_if))

cdef inline double phase_income_payments(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (h_is_active(s, t, t + (10)))) or (not (h_is_anniv(s, t, t + (10))))):
        return 0.0
    else:
        if ((h_phase_open(s, t, t + (10))) != (<i64>3)):
            return 0.0
        else:
            return ((h_lw_pp_at_BEF_WD(s, t, t + (10))) * (s.v_pols_if))

cdef inline double phase_withdrawals(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (h_is_active(s, t, t + (10)))):
        return 0.0
    else:
        return ((h_wd_payment_pp(s, t, t + (10))) * (s.v_pols_if))

cdef inline double phase_claims_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((h_claim_pp_LAPSE(s, t, t + (11))) * (s.v_pols_decr_LAPSE))

cdef inline double phase_claims_MATURITY(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((h_claim_pp_MATURITY(s, t, t + (11))) * (s.v_pols_decr_MATURITY))

cdef inline double phase_claims_ALL(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((h_claims_DEATH(s, t, t + (1))) + (s.v_claims_LAPSE))) + (s.v_claims_MATURITY))

cdef inline double phase_claims_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((h_claim_pp_DEATH(s, t, t + (10))) * (s.v_pols_decr_DEATH))

cdef inline double phase_commissions(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((0.0) * (s.v_premiums))

cdef inline double phase_premium_taxes(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((0.0) * (s.v_premiums))

cdef inline double phase_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return pow_d_(&s.err, 1.025, (((<double>(t))) / (12.0)))

cdef inline double phase_expenses(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (h_is_active(s, t, t + (10)))):
        return 0.0
    else:
        return ((((0.06) * (h_premiums(s, t, t + (10))))) + (((((6.666666666666667) * (h_inflation_factor(s, t, t + (10))))) * (s.v_pols_if))))

cdef inline double phase_net_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((((((((h_premiums(s, t, t + (11))) - (h_withdrawals(s, t, t + (1))))) - (s.v_claims_ALL))) - (h_commissions(s, t, t + (11))))) - (h_expenses(s, t, t + (1))))) - (h_premium_taxes(s, t, t + (11))))

cdef inline i64 call_pure_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline i64 call_pure_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, call_pure_duration_mth(b, nd, s, t), <i64>12)

cdef inline bint call_pure_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (call_pure_duration_mth(b, nd, s, t))) and ((call_pure_duration_mth(b, nd, s, t)) < (s.k_maturity_mth)))

cdef inline i64 call_pure_age(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_age_at_entry) + <u64>(call_pure_duration(b, nd, s, t))))

cdef inline double call_pure_prem_to_av_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((call_pure_duration_mth(b, nd, s, t)) == (<i64>0)):
        return ((s.k_premium_pp) * (((1.0) + (s.k_bonus_rate))))
    else:
        return 0.0

cdef inline double call_pure_mort_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    else:
        return min_d(((1.0) * (call_keyed_mort_rate_base_at(b, nd, s, t, call_pure_age(b, nd, s, t)))), 1.0)

cdef inline double call_pure_mort_rate_mth_at(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (call_pure_mort_rate(b, nd, s, t))), 0.08333333333333333)))

cdef inline double memo_call_pure_mort_rate_mth_at(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 offset
    if s.memo_month_mort_rate_mth_at != t:
        memset(&s.memo_valid_mort_rate_mth_at[0], 0, sizeof(s.memo_valid_mort_rate_mth_at))
        s.memo_month_mort_rate_mth_at = t
    offset = 0
    if not s.memo_valid_mort_rate_mth_at[offset]:
        s.memo_value_mort_rate_mth_at[offset] = call_pure_mort_rate_mth_at(b, nd, s, t)
        s.memo_valid_mort_rate_mth_at[offset] = True
    return s.memo_value_mort_rate_mth_at[offset]

cdef inline double call_keyed_payout_rate_at(Book *b, i64 nd, State *s, i64 t, i64 p_a) noexcept nogil:
    cdef i64 l_column = 0
    cdef i64 l_first = 0
    if s.k_is_single_basis:
        l_column = <i64>0
        l_first = b.v_payout_rate_first_age
        if ((p_a) < (l_first)):
            return 0.0
        else:
            if ((p_a) > (b.v_payout_rate_held_age)):
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 8
                return 0
            else:
                return b.v_payout_rate_array[1 * ix_(&s.err, (<i64>(<u64>(p_a) - <u64>(l_first))), 73) + 1 * 73 * ix_(&s.err, l_column, 2)]
    else:
        if s.k_is_joint_basis:
            l_column = <i64>1
            l_first = b.v_payout_rate_first_age
            if ((p_a) < (l_first)):
                return 0.0
            else:
                if ((p_a) > (b.v_payout_rate_held_age)):
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 8
                    return 0
                else:
                    return b.v_payout_rate_array[1 * ix_(&s.err, (<i64>(<u64>(p_a) - <u64>(l_first))), 73) + 1 * 73 * ix_(&s.err, l_column, 2)]
        else:
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 8
            return 0

cdef inline double call_keyed_wd_scheduled_at(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    if ((p_k) < (<i64>0)):
        return 0.0
    else:
        if ((p_k) > (b.v_wd_last_year)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 9
            return 0
        else:
            return b.v_wd_amount_array[1 * ix_(&s.err, s.k_wd_schedule_number, 3) + 1 * 3 * ix_(&s.err, p_k, 92)]

cdef inline double call_keyed_index_level(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    if (((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>(p_y)))) - <u64>(s.k_duration_mth_init)))) < (s.k_t_entry)):
        return s.k_index_level_prev_anniv_init
    else:
        return call_keyed_scenario_value(b, nd, s, t, p_y, <i64>0)

cdef inline double call_keyed_scenario_value(Book *b, i64 nd, State *s, i64 t, i64 p_y, i64 p_name) noexcept nogil:
    cdef i64 l_m = 0
    cdef i64 l_s = 0
    l_m = (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>(p_y)))) - <u64>(s.k_duration_mth_init)))
    l_s = s.k_scenario_number
    if ((l_m) < (b.v_scenario_first_mths[1 * ix_(&s.err, l_s, 13)])):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 10
        return 0
    else:
        if ((l_m) > (b.v_scenario_last_mth)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 10
            return 0
        else:
            if ((p_name) == (<i64>0)):
                return b.v_index_level_array[1 * ix_(&s.err, l_s, 13) + 1 * 13 * ix_(&s.err, l_m, 1094)]
            else:
                if ((p_name) == (<i64>1)):
                    return b.v_mva_ref_yield_array[1 * ix_(&s.err, l_s, 13) + 1 * 13 * ix_(&s.err, l_m, 1094)]
                else:
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 10
                    return 0

cdef inline double call_keyed_rollup_rate_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    if ((p_y) < (<i64>1)):
        return 0.0
    else:
        if ((p_y) > (b.v_rollup_last_year)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 11
            return 0
        else:
            return b.v_rollup_rate_array[1 * ix_(&s.err, s.k_rollup_number, 4) + 1 * 4 * ix_(&s.err, p_y, 93)]

cdef inline double call_keyed_surr_charge_rate_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_last = 0
    if ((p_y) < (<i64>1)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 12
        return 0
    else:
        l_last = b.v_surr_charge_last_year
        return b.v_surr_charge_rate_array[1 * ix_(&s.err, min_i(p_y, l_last), 12)]

cdef inline double call_keyed_mva_ref_yield(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    return call_keyed_scenario_value(b, nd, s, t, p_y, <i64>1)

cdef inline double call_keyed_vest_rate_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_last = 0
    if ((p_y) < (<i64>1)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 13
        return 0
    else:
        l_last = b.v_surr_charge_last_year
        return b.v_vest_rate_array[1 * ix_(&s.err, min_i(p_y, l_last), 12)]

cdef inline double call_keyed_mort_rate_base_at(Book *b, i64 nd, State *s, i64 t, i64 p_a) noexcept nogil:
    cdef i64 l_base = 0
    cdef i64 l_s = 0
    l_s = s.k_mort_schedule
    if (((p_a) < (b.v_mort_age_firsts[1 * ix_(&s.err, l_s, 3)])) or ((p_a) > (b.v_mort_age_lasts[1 * ix_(&s.err, l_s, 3)]))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 14
        return 0
    else:
        l_base = b.v_mort_age_base
        if (((p_a) < (l_base)) or ((p_a) > (b.v_mort_age_held))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 14
            return 0
        else:
            return b.v_mort_table_array[1 * ix_(&s.err, l_s, 3) + 1 * 3 * ix_(&s.err, (<i64>(<u64>(p_a) - <u64>(l_base))), 83)]

cdef inline void initialize(Book *b, i64 nd, State *s, i64 horizon) noexcept nogil:
    s.err = 0
    s.cell_error = 0
    memset(&s.memo_valid_mort_rate_mth_at[0], 0, sizeof(s.memo_valid_mort_rate_mth_at))
    s.memo_month_mort_rate_mth_at = 0
    s.ready_proj_len = False
    s.k_point_id = constant_point_id(b, nd, s, 0)
    s.k_age_at_entry = constant_age_at_entry(b, nd, s, 0)
    s.k_mort_schedule = constant_mort_schedule(b, nd, s, 0)
    s.k_premium_pp = constant_premium_pp(b, nd, s, 0)
    s.k_policy_count = constant_policy_count(b, nd, s, 0)
    s.k_duration_mth_init = constant_duration_mth_init(b, nd, s, 0)
    s.k_pols_if_init = constant_pols_if_init(b, nd, s, 0)
    s.k_bonus_rate = constant_bonus_rate(b, nd, s, 0)
    s.k_alloc_indexed = constant_alloc_indexed(b, nd, s, 0)
    s.k_alloc_fixed = constant_alloc_fixed(b, nd, s, 0)
    s.k_glwb_elected = constant_glwb_elected(b, nd, s, 0)
    s.k_is_single_basis = constant_is_single_basis(b, nd, s, 0)
    s.k_is_joint_basis = constant_is_joint_basis(b, nd, s, 0)
    s.k_joint_age = constant_joint_age(b, nd, s, 0)
    s.k_income_start_age = constant_income_start_age(b, nd, s, 0)
    s.k_utilization_intensity = constant_utilization_intensity(b, nd, s, 0)
    s.k_is_credit_cap = constant_is_credit_cap(b, nd, s, 0)
    s.k_is_credit_par = constant_is_credit_par(b, nd, s, 0)
    s.k_is_credit_par_cap = constant_is_credit_par_cap(b, nd, s, 0)
    s.k_is_credit_spread = constant_is_credit_spread(b, nd, s, 0)
    s.k_is_credit_trigger = constant_is_credit_trigger(b, nd, s, 0)
    s.k_cap_rate = constant_cap_rate(b, nd, s, 0)
    s.k_stack_factor = constant_stack_factor(b, nd, s, 0)
    s.k_av_int_factor = constant_av_int_factor(b, nd, s, 0)
    s.k_rollup_number = constant_rollup_number(b, nd, s, 0)
    s.k_mva_ref_yield_at_issue = constant_mva_ref_yield_at_issue(b, nd, s, 0)
    s.k_scenario_number = constant_scenario_number(b, nd, s, 0)
    s.k_wd_schedule_number = constant_wd_schedule_number(b, nd, s, 0)
    s.k_av_pp_init = constant_av_pp_init(b, nd, s, 0)
    s.k_av_fixed_pp_init = constant_av_fixed_pp_init(b, nd, s, 0)
    s.k_av_pp_prev_anniv_init = constant_av_pp_prev_anniv_init(b, nd, s, 0)
    s.k_av_fixed_pp_prev_anniv_init = constant_av_fixed_pp_prev_anniv_init(b, nd, s, 0)
    s.k_benefit_base_pp_init = constant_benefit_base_pp_init(b, nd, s, 0)
    s.k_rollup_base_pp_init = constant_rollup_base_pp_init(b, nd, s, 0)
    s.k_mgsv_pp_init = constant_mgsv_pp_init(b, nd, s, 0)
    s.k_lw_pp_init = constant_lw_pp_init(b, nd, s, 0)
    s.k_payout_rate_locked_prev_anniv_init = constant_payout_rate_locked_prev_anniv_init(b, nd, s, 0)
    s.k_phase_prev_anniv_init = constant_phase_prev_anniv_init(b, nd, s, 0)
    s.k_index_level_prev_anniv_init = constant_index_level_prev_anniv_init(b, nd, s, 0)
    s.k_policy_term = constant_policy_term(b, nd, s, 0)
    s.k_maturity_mth = constant_maturity_mth(b, nd, s, 0)
    s.k_t_entry = constant_t_entry(b, nd, s, 0)
    s.k_cap_rate_in_force = constant_cap_rate_in_force(b, nd, s, 0)
    s.k_fixed_rate_in_force = constant_fixed_rate_in_force(b, nd, s, 0)
    s.k_is_step_up_annual = constant_is_step_up_annual(b, nd, s, 0)
    s.k_is_step_up_at_exercise = constant_is_step_up_at_exercise(b, nd, s, 0)
    s.k_is_rb_pro_rata = constant_is_rb_pro_rata(b, nd, s, 0)
    s.k_is_rb_dollar = constant_is_rb_dollar(b, nd, s, 0)
    s.k_is_collar_gross = constant_is_collar_gross(b, nd, s, 0)
    s.k_is_collar_surrender_value = constant_is_collar_surrender_value(b, nd, s, 0)
    s.length = lazy_constant_proj_len(b, nd, s, 0)
    if not 0 <= s.length <= horizon:
        s.err |= 32

cdef inline void boundary(Book *b, i64 nd, State *s, i64 tick) noexcept nogil:
    cdef i64 t
    t = tick - 0
    if 0 <= t < s.length:
        s.v_duration_mth = phase_duration_mth(b, nd, s, t)
        s.r_duration_mth[t & 15] = s.v_duration_mth
    else:
        s.v_duration_mth = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_duration = phase_duration(b, nd, s, t)
    else:
        s.v_duration = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_policy_year = phase_policy_year(b, nd, s, t)
    else:
        s.v_policy_year = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_is_active = phase_is_active(b, nd, s, t)
        s.r_is_active[t & 15] = s.v_is_active
    else:
        s.v_is_active = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_is_anniv = phase_is_anniv(b, nd, s, t)
        s.r_is_anniv[t & 15] = s.v_is_anniv
    else:
        s.v_is_anniv = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_anniv_mth = phase_anniv_mth(b, nd, s, t)
        s.r_anniv_mth[t & 15] = s.v_anniv_mth
    else:
        s.v_anniv_mth = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_year_open_mth = phase_year_open_mth(b, nd, s, t)
    else:
        s.v_year_open_mth = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_age = phase_age(b, nd, s, t)
    else:
        s.v_age = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_covered_age = phase_covered_age(b, nd, s, t)
    else:
        s.v_covered_age = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_exercise_age = phase_exercise_age(b, nd, s, t)
    else:
        s.v_exercise_age = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_index_return = phase_index_return(b, nd, s, t)
    else:
        s.v_index_return = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_credit_rate = phase_credit_rate(b, nd, s, t)
    else:
        s.v_credit_rate = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_av_pp_year_open = phase_av_pp_year_open(b, nd, s, t)
    else:
        s.v_av_pp_year_open = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_av_fixed_pp_year_open = phase_av_fixed_pp_year_open(b, nd, s, t)
    else:
        s.v_av_fixed_pp_year_open = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_av_indexed_pp_year_open = phase_av_indexed_pp_year_open(b, nd, s, t)
    else:
        s.v_av_indexed_pp_year_open = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_phase_year_open = phase_phase_year_open(b, nd, s, t)
    else:
        s.v_phase_year_open = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_rider_in_force_open = phase_rider_in_force_open(b, nd, s, t)
    else:
        s.v_rider_in_force_open = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_is_exercise = phase_is_exercise(b, nd, s, t)
    else:
        s.v_is_exercise = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_phase_open = phase_phase_open(b, nd, s, t)
        s.r_phase_open[t & 15] = s.v_phase_open
    else:
        s.v_phase_open = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_index_credit_pp = phase_index_credit_pp(b, nd, s, t)
    else:
        s.v_index_credit_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_prem_to_av_pp = phase_prem_to_av_pp(b, nd, s, t)
    else:
        s.v_prem_to_av_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_av_fixed_pp_at_BEF_INV = phase_av_fixed_pp_at_BEF_INV(b, nd, s, t)
    else:
        s.v_av_fixed_pp_at_BEF_INV = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_fixed_interest_pp = phase_fixed_interest_pp(b, nd, s, t)
    else:
        s.v_fixed_interest_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_fixed_interest_ann_pp = phase_fixed_interest_ann_pp(b, nd, s, t)
    else:
        s.v_fixed_interest_ann_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_inv_income_pp = phase_inv_income_pp(b, nd, s, t)
    else:
        s.v_inv_income_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_benefit_base_pp_at_BEF_ROLLUP = phase_benefit_base_pp_at_BEF_ROLLUP(b, nd, s, t)
    else:
        s.v_benefit_base_pp_at_BEF_ROLLUP = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_rider_charge_pp = phase_rider_charge_pp(b, nd, s, t)
    else:
        s.v_rider_charge_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_av_pp_at_BEF_WD = phase_av_pp_at_BEF_WD(b, nd, s, t)
    else:
        s.v_av_pp_at_BEF_WD = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_payout_rate_locked = phase_payout_rate_locked(b, nd, s, t)
        s.r_payout_rate_locked[t & 15] = s.v_payout_rate_locked
    else:
        s.v_payout_rate_locked = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_step_up_applies = phase_step_up_applies(b, nd, s, t)
    else:
        s.v_step_up_applies = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_rollup_rate = phase_rollup_rate(b, nd, s, t)
    else:
        s.v_rollup_rate = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_in_growth_period = phase_in_growth_period(b, nd, s, t)
    else:
        s.v_in_growth_period = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_rollup_base_pp_year_open = phase_rollup_base_pp_year_open(b, nd, s, t)
    else:
        s.v_rollup_base_pp_year_open = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_rollup_pp = phase_rollup_pp(b, nd, s, t)
    else:
        s.v_rollup_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_stack_pp = phase_stack_pp(b, nd, s, t)
    else:
        s.v_stack_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_benefit_base_pp_at_BEF_WD = phase_benefit_base_pp_at_BEF_WD(b, nd, s, t)
    else:
        s.v_benefit_base_pp_at_BEF_WD = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_lw_pp_at_BEF_WD = phase_lw_pp_at_BEF_WD(b, nd, s, t)
        s.r_lw_pp_at_BEF_WD[t & 15] = s.v_lw_pp_at_BEF_WD
    else:
        s.v_lw_pp_at_BEF_WD = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_wd_scheduled_pp = phase_wd_scheduled_pp(b, nd, s, t)
    else:
        s.v_wd_scheduled_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_wd_pp = phase_wd_pp(b, nd, s, t)
    else:
        s.v_wd_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_av_pp = phase_av_pp(b, nd, s, t)
        s.r_av_pp[t & 15] = s.v_av_pp
    else:
        s.v_av_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_av_fixed_pp = phase_av_fixed_pp(b, nd, s, t)
        s.r_av_fixed_pp[t & 15] = s.v_av_fixed_pp
    else:
        s.v_av_fixed_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_surr_charge_rate = phase_surr_charge_rate(b, nd, s, t)
    else:
        s.v_surr_charge_rate = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_vest_rate = phase_vest_rate(b, nd, s, t)
    else:
        s.v_vest_rate = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_wd_excess_pp = phase_wd_excess_pp(b, nd, s, t)
    else:
        s.v_wd_excess_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_free_wd_base = phase_free_wd_base(b, nd, s, t)
    else:
        s.v_free_wd_base = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_free_wd_allow = phase_free_wd_allow(b, nd, s, t)
    else:
        s.v_free_wd_allow = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_wd_free_pp = phase_wd_free_pp(b, nd, s, t)
    else:
        s.v_wd_free_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_free_wd_remain = phase_free_wd_remain(b, nd, s, t)
    else:
        s.v_free_wd_remain = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_wd_charge_base_pp = phase_wd_charge_base_pp(b, nd, s, t)
    else:
        s.v_wd_charge_base_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_wd_charge_pp = phase_wd_charge_pp(b, nd, s, t)
        s.r_wd_charge_pp[t & 15] = s.v_wd_charge_pp
    else:
        s.v_wd_charge_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_mva_term = phase_mva_term(b, nd, s, t)
    else:
        s.v_mva_term = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_mva_in_force = phase_mva_in_force(b, nd, s, t)
    else:
        s.v_mva_in_force = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_mva_rate = phase_mva_rate(b, nd, s, t)
    else:
        s.v_mva_rate = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_mgsv_charge_pp = phase_mgsv_charge_pp(b, nd, s, t)
    else:
        s.v_mgsv_charge_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_prem_to_mgsv_pp = phase_prem_to_mgsv_pp(b, nd, s, t)
    else:
        s.v_prem_to_mgsv_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_mgsv_pp = phase_mgsv_pp(b, nd, s, t)
        s.r_mgsv_pp[t & 1] = s.v_mgsv_pp
    else:
        s.v_mgsv_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_wd_mva_pp = phase_wd_mva_pp(b, nd, s, t)
        s.r_wd_mva_pp[t & 15] = s.v_wd_mva_pp
    else:
        s.v_wd_mva_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_depletion_cause = phase_depletion_cause(b, nd, s, t)
    else:
        s.v_depletion_cause = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_wd_reduction_rate = phase_wd_reduction_rate(b, nd, s, t)
    else:
        s.v_wd_reduction_rate = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_benefit_base_pp_at_EOY = phase_benefit_base_pp_at_EOY(b, nd, s, t)
    else:
        s.v_benefit_base_pp_at_EOY = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_benefit_base_pp = phase_benefit_base_pp(b, nd, s, t)
        s.r_benefit_base_pp[t & 15] = s.v_benefit_base_pp
    else:
        s.v_benefit_base_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_phase = phase_phase(b, nd, s, t)
        s.r_phase[t & 15] = s.v_phase
    else:
        s.v_phase = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_rider_in_force = phase_rider_in_force(b, nd, s, t)
        s.r_rider_in_force[t & 15] = s.v_rider_in_force
    else:
        s.v_rider_in_force = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_rollup_base_pp = phase_rollup_base_pp(b, nd, s, t)
        s.r_rollup_base_pp[t & 15] = s.v_rollup_base_pp
    else:
        s.v_rollup_base_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_lw_pp_at_EOY = phase_lw_pp_at_EOY(b, nd, s, t)
    else:
        s.v_lw_pp_at_EOY = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_lw_pp = phase_lw_pp(b, nd, s, t)
        s.r_lw_pp[t & 15] = s.v_lw_pp
    else:
        s.v_lw_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_wd_guar_pp = phase_wd_guar_pp(b, nd, s, t)
    else:
        s.v_wd_guar_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_wd_unfunded_pp = phase_wd_unfunded_pp(b, nd, s, t)
    else:
        s.v_wd_unfunded_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_wd_guar_paid_pp = phase_wd_guar_paid_pp(b, nd, s, t)
        s.r_wd_guar_paid_pp[t & 15] = s.v_wd_guar_paid_pp
    else:
        s.v_wd_guar_paid_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_wd_excess_paid_pp = phase_wd_excess_paid_pp(b, nd, s, t)
        s.r_wd_excess_paid_pp[t & 15] = s.v_wd_excess_paid_pp
    else:
        s.v_wd_excess_paid_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_surr_charge_base_pp = phase_surr_charge_base_pp(b, nd, s, t)
    else:
        s.v_surr_charge_base_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_wd_clawback_pp = phase_wd_clawback_pp(b, nd, s, t)
        s.r_wd_clawback_pp[t & 15] = s.v_wd_clawback_pp
    else:
        s.v_wd_clawback_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_wd_payment_pp = phase_wd_payment_pp(b, nd, s, t)
        s.r_wd_payment_pp[t & 15] = s.v_wd_payment_pp
    else:
        s.v_wd_payment_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_surr_charge_pp = phase_surr_charge_pp(b, nd, s, t)
    else:
        s.v_surr_charge_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_surr_clawback_pp = phase_surr_clawback_pp(b, nd, s, t)
    else:
        s.v_surr_clawback_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_mva_pp = phase_mva_pp(b, nd, s, t)
    else:
        s.v_mva_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_surr_value_pp = phase_surr_value_pp(b, nd, s, t)
    else:
        s.v_surr_value_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_surr_benefit_pp = phase_surr_benefit_pp(b, nd, s, t)
    else:
        s.v_surr_benefit_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_mort_rate_mth = phase_mort_rate_mth(b, nd, s, t)
        s.r_mort_rate_mth[t & 15] = s.v_mort_rate_mth
    else:
        s.v_mort_rate_mth = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_shock_lapse_rate = phase_shock_lapse_rate(b, nd, s, t)
    else:
        s.v_shock_lapse_rate = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_lapse_rate_base = phase_lapse_rate_base(b, nd, s, t)
        s.r_lapse_rate_base[t & 15] = s.v_lapse_rate_base
    else:
        s.v_lapse_rate_base = 0
    t = tick - 11
    if 0 <= t < s.length:
        s.v_lapse_moneyness_factor = phase_lapse_moneyness_factor(b, nd, s, t)
    else:
        s.v_lapse_moneyness_factor = 0
    t = tick - 11
    if 0 <= t < s.length:
        s.v_lapse_rate = phase_lapse_rate(b, nd, s, t)
    else:
        s.v_lapse_rate = 0
    t = tick - 11
    if 0 <= t < s.length:
        s.v_lapse_rate_mth = phase_lapse_rate_mth(b, nd, s, t)
    else:
        s.v_lapse_rate_mth = 0
    t = tick - 10
    if 0 <= t < s.length:
        s.v_pols_if_at_BEF_NB = phase_pols_if_at_BEF_NB(b, nd, s, t)
        s.r_pols_if_at_BEF_NB[t & 1] = s.v_pols_if_at_BEF_NB
    else:
        s.v_pols_if_at_BEF_NB = 0
    t = tick - 10
    if 0 <= t < s.length:
        s.v_pols_if_at_BEF_DECR = phase_pols_if_at_BEF_DECR(b, nd, s, t)
        s.r_pols_if_at_BEF_DECR[t & 1] = s.v_pols_if_at_BEF_DECR
    else:
        s.v_pols_if_at_BEF_DECR = 0
    t = tick - 10
    if 0 <= t < s.length:
        s.v_pols_if = phase_pols_if(b, nd, s, t)
    else:
        s.v_pols_if = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_pols_new_biz = phase_pols_new_biz(b, nd, s, t)
        s.r_pols_new_biz[t & 15] = s.v_pols_new_biz
    else:
        s.v_pols_new_biz = 0
    t = tick - 11
    if 0 <= t < s.length:
        s.v_pols_if_at_AFT_DECR = phase_pols_if_at_AFT_DECR(b, nd, s, t)
    else:
        s.v_pols_if_at_AFT_DECR = 0
    t = tick - 10
    if 0 <= t < s.length:
        s.v_pols_if_at_BEF_LAPSE = phase_pols_if_at_BEF_LAPSE(b, nd, s, t)
        s.r_pols_if_at_BEF_LAPSE[t & 1] = s.v_pols_if_at_BEF_LAPSE
    else:
        s.v_pols_if_at_BEF_LAPSE = 0
    t = tick - 10
    if 0 <= t < s.length:
        s.v_pols_if_at_BEF_MORT = phase_pols_if_at_BEF_MORT(b, nd, s, t)
    else:
        s.v_pols_if_at_BEF_MORT = 0
    t = tick - 10
    if 0 <= t < s.length:
        s.v_pols_death = phase_pols_death(b, nd, s, t)
    else:
        s.v_pols_death = 0
    t = tick - 11
    if 0 <= t < s.length:
        s.v_pols_lapse = phase_pols_lapse(b, nd, s, t)
    else:
        s.v_pols_lapse = 0
    t = tick - 11
    if 0 <= t < s.length:
        s.v_pols_maturity = phase_pols_maturity(b, nd, s, t)
    else:
        s.v_pols_maturity = 0
    t = tick - 10
    if 0 <= t < s.length:
        s.v_pols_decr_DEATH = phase_pols_decr_DEATH(b, nd, s, t)
    else:
        s.v_pols_decr_DEATH = 0
    t = tick - 11
    if 0 <= t < s.length:
        s.v_pols_decr_LAPSE = phase_pols_decr_LAPSE(b, nd, s, t)
    else:
        s.v_pols_decr_LAPSE = 0
    t = tick - 11
    if 0 <= t < s.length:
        s.v_pols_decr_MATURITY = phase_pols_decr_MATURITY(b, nd, s, t)
    else:
        s.v_pols_decr_MATURITY = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_claim_pp_DEATH = phase_claim_pp_DEATH(b, nd, s, t)
        s.r_claim_pp_DEATH[t & 15] = s.v_claim_pp_DEATH
    else:
        s.v_claim_pp_DEATH = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_claim_pp_LAPSE = phase_claim_pp_LAPSE(b, nd, s, t)
        s.r_claim_pp_LAPSE[t & 15] = s.v_claim_pp_LAPSE
    else:
        s.v_claim_pp_LAPSE = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_claim_pp_MATURITY = phase_claim_pp_MATURITY(b, nd, s, t)
        s.r_claim_pp_MATURITY[t & 15] = s.v_claim_pp_MATURITY
    else:
        s.v_claim_pp_MATURITY = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_premiums = phase_premiums(b, nd, s, t)
        s.r_premiums[t & 15] = s.v_premiums
    else:
        s.v_premiums = 0
    t = tick - 10
    if 0 <= t < s.length:
        s.v_wd_guar = phase_wd_guar(b, nd, s, t)
    else:
        s.v_wd_guar = 0
    t = tick - 10
    if 0 <= t < s.length:
        s.v_wd_excess = phase_wd_excess(b, nd, s, t)
    else:
        s.v_wd_excess = 0
    t = tick - 10
    if 0 <= t < s.length:
        s.v_income_payments = phase_income_payments(b, nd, s, t)
    else:
        s.v_income_payments = 0
    t = tick - 10
    if 0 <= t < s.length:
        s.v_withdrawals = phase_withdrawals(b, nd, s, t)
        s.r_withdrawals[t & 1] = s.v_withdrawals
    else:
        s.v_withdrawals = 0
    t = tick - 11
    if 0 <= t < s.length:
        s.v_claims_LAPSE = phase_claims_LAPSE(b, nd, s, t)
    else:
        s.v_claims_LAPSE = 0
    t = tick - 11
    if 0 <= t < s.length:
        s.v_claims_MATURITY = phase_claims_MATURITY(b, nd, s, t)
    else:
        s.v_claims_MATURITY = 0
    t = tick - 11
    if 0 <= t < s.length:
        s.v_claims_ALL = phase_claims_ALL(b, nd, s, t)
    else:
        s.v_claims_ALL = 0
    t = tick - 10
    if 0 <= t < s.length:
        s.v_claims_DEATH = phase_claims_DEATH(b, nd, s, t)
        s.r_claims_DEATH[t & 1] = s.v_claims_DEATH
    else:
        s.v_claims_DEATH = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_commissions = phase_commissions(b, nd, s, t)
        s.r_commissions[t & 15] = s.v_commissions
    else:
        s.v_commissions = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_premium_taxes = phase_premium_taxes(b, nd, s, t)
        s.r_premium_taxes[t & 15] = s.v_premium_taxes
    else:
        s.v_premium_taxes = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_inflation_factor = phase_inflation_factor(b, nd, s, t)
        s.r_inflation_factor[t & 15] = s.v_inflation_factor
    else:
        s.v_inflation_factor = 0
    t = tick - 10
    if 0 <= t < s.length:
        s.v_expenses = phase_expenses(b, nd, s, t)
        s.r_expenses[t & 1] = s.v_expenses
    else:
        s.v_expenses = 0
    t = tick - 11
    if 0 <= t < s.length:
        s.v_net_cf = phase_net_cf(b, nd, s, t)
    else:
        s.v_net_cf = 0

cdef inline void interior(Book *b, i64 nd, State *s, i64 tick) noexcept nogil:
    cdef i64 t
    t = tick - 0
    s.v_duration_mth = phase_duration_mth(b, nd, s, t)
    s.r_duration_mth[t & 15] = s.v_duration_mth
    t = tick - 0
    s.v_duration = phase_duration(b, nd, s, t)
    t = tick - 0
    s.v_policy_year = phase_policy_year(b, nd, s, t)
    t = tick - 0
    s.v_is_active = phase_is_active(b, nd, s, t)
    s.r_is_active[t & 15] = s.v_is_active
    t = tick - 0
    s.v_is_anniv = phase_is_anniv(b, nd, s, t)
    s.r_is_anniv[t & 15] = s.v_is_anniv
    t = tick - 0
    s.v_anniv_mth = phase_anniv_mth(b, nd, s, t)
    s.r_anniv_mth[t & 15] = s.v_anniv_mth
    t = tick - 0
    s.v_year_open_mth = phase_year_open_mth(b, nd, s, t)
    t = tick - 0
    s.v_age = phase_age(b, nd, s, t)
    t = tick - 0
    s.v_covered_age = phase_covered_age(b, nd, s, t)
    t = tick - 0
    s.v_exercise_age = phase_exercise_age(b, nd, s, t)
    t = tick - 0
    s.v_index_return = phase_index_return(b, nd, s, t)
    t = tick - 0
    s.v_credit_rate = phase_credit_rate(b, nd, s, t)
    t = tick - 0
    s.v_av_pp_year_open = phase_av_pp_year_open(b, nd, s, t)
    t = tick - 0
    s.v_av_fixed_pp_year_open = phase_av_fixed_pp_year_open(b, nd, s, t)
    t = tick - 0
    s.v_av_indexed_pp_year_open = phase_av_indexed_pp_year_open(b, nd, s, t)
    t = tick - 0
    s.v_phase_year_open = phase_phase_year_open(b, nd, s, t)
    t = tick - 0
    s.v_rider_in_force_open = phase_rider_in_force_open(b, nd, s, t)
    t = tick - 0
    s.v_is_exercise = phase_is_exercise(b, nd, s, t)
    t = tick - 0
    s.v_phase_open = phase_phase_open(b, nd, s, t)
    s.r_phase_open[t & 15] = s.v_phase_open
    t = tick - 0
    s.v_index_credit_pp = phase_index_credit_pp(b, nd, s, t)
    t = tick - 0
    s.v_prem_to_av_pp = phase_prem_to_av_pp(b, nd, s, t)
    t = tick - 0
    s.v_av_fixed_pp_at_BEF_INV = phase_av_fixed_pp_at_BEF_INV(b, nd, s, t)
    t = tick - 0
    s.v_fixed_interest_pp = phase_fixed_interest_pp(b, nd, s, t)
    t = tick - 0
    s.v_fixed_interest_ann_pp = phase_fixed_interest_ann_pp(b, nd, s, t)
    t = tick - 0
    s.v_inv_income_pp = phase_inv_income_pp(b, nd, s, t)
    t = tick - 0
    s.v_benefit_base_pp_at_BEF_ROLLUP = phase_benefit_base_pp_at_BEF_ROLLUP(b, nd, s, t)
    t = tick - 0
    s.v_rider_charge_pp = phase_rider_charge_pp(b, nd, s, t)
    t = tick - 0
    s.v_av_pp_at_BEF_WD = phase_av_pp_at_BEF_WD(b, nd, s, t)
    t = tick - 0
    s.v_payout_rate_locked = phase_payout_rate_locked(b, nd, s, t)
    s.r_payout_rate_locked[t & 15] = s.v_payout_rate_locked
    t = tick - 0
    s.v_step_up_applies = phase_step_up_applies(b, nd, s, t)
    t = tick - 0
    s.v_rollup_rate = phase_rollup_rate(b, nd, s, t)
    t = tick - 0
    s.v_in_growth_period = phase_in_growth_period(b, nd, s, t)
    t = tick - 0
    s.v_rollup_base_pp_year_open = phase_rollup_base_pp_year_open(b, nd, s, t)
    t = tick - 0
    s.v_rollup_pp = phase_rollup_pp(b, nd, s, t)
    t = tick - 0
    s.v_stack_pp = phase_stack_pp(b, nd, s, t)
    t = tick - 0
    s.v_benefit_base_pp_at_BEF_WD = phase_benefit_base_pp_at_BEF_WD(b, nd, s, t)
    t = tick - 0
    s.v_lw_pp_at_BEF_WD = phase_lw_pp_at_BEF_WD(b, nd, s, t)
    s.r_lw_pp_at_BEF_WD[t & 15] = s.v_lw_pp_at_BEF_WD
    t = tick - 0
    s.v_wd_scheduled_pp = phase_wd_scheduled_pp(b, nd, s, t)
    t = tick - 0
    s.v_wd_pp = phase_wd_pp(b, nd, s, t)
    t = tick - 0
    s.v_av_pp = phase_av_pp(b, nd, s, t)
    s.r_av_pp[t & 15] = s.v_av_pp
    t = tick - 0
    s.v_av_fixed_pp = phase_av_fixed_pp(b, nd, s, t)
    s.r_av_fixed_pp[t & 15] = s.v_av_fixed_pp
    t = tick - 0
    s.v_surr_charge_rate = phase_surr_charge_rate(b, nd, s, t)
    t = tick - 0
    s.v_vest_rate = phase_vest_rate(b, nd, s, t)
    t = tick - 0
    s.v_wd_excess_pp = phase_wd_excess_pp(b, nd, s, t)
    t = tick - 0
    s.v_free_wd_base = phase_free_wd_base(b, nd, s, t)
    t = tick - 0
    s.v_free_wd_allow = phase_free_wd_allow(b, nd, s, t)
    t = tick - 0
    s.v_wd_free_pp = phase_wd_free_pp(b, nd, s, t)
    t = tick - 0
    s.v_free_wd_remain = phase_free_wd_remain(b, nd, s, t)
    t = tick - 0
    s.v_wd_charge_base_pp = phase_wd_charge_base_pp(b, nd, s, t)
    t = tick - 0
    s.v_wd_charge_pp = phase_wd_charge_pp(b, nd, s, t)
    s.r_wd_charge_pp[t & 15] = s.v_wd_charge_pp
    t = tick - 0
    s.v_mva_term = phase_mva_term(b, nd, s, t)
    t = tick - 0
    s.v_mva_in_force = phase_mva_in_force(b, nd, s, t)
    t = tick - 0
    s.v_mva_rate = phase_mva_rate(b, nd, s, t)
    t = tick - 0
    s.v_mgsv_charge_pp = phase_mgsv_charge_pp(b, nd, s, t)
    t = tick - 0
    s.v_prem_to_mgsv_pp = phase_prem_to_mgsv_pp(b, nd, s, t)
    t = tick - 0
    s.v_mgsv_pp = phase_mgsv_pp(b, nd, s, t)
    s.r_mgsv_pp[t & 1] = s.v_mgsv_pp
    t = tick - 0
    s.v_wd_mva_pp = phase_wd_mva_pp(b, nd, s, t)
    s.r_wd_mva_pp[t & 15] = s.v_wd_mva_pp
    t = tick - 0
    s.v_depletion_cause = phase_depletion_cause(b, nd, s, t)
    t = tick - 0
    s.v_wd_reduction_rate = phase_wd_reduction_rate(b, nd, s, t)
    t = tick - 0
    s.v_benefit_base_pp_at_EOY = phase_benefit_base_pp_at_EOY(b, nd, s, t)
    t = tick - 0
    s.v_benefit_base_pp = phase_benefit_base_pp(b, nd, s, t)
    s.r_benefit_base_pp[t & 15] = s.v_benefit_base_pp
    t = tick - 0
    s.v_phase = phase_phase(b, nd, s, t)
    s.r_phase[t & 15] = s.v_phase
    t = tick - 0
    s.v_rider_in_force = phase_rider_in_force(b, nd, s, t)
    s.r_rider_in_force[t & 15] = s.v_rider_in_force
    t = tick - 0
    s.v_rollup_base_pp = phase_rollup_base_pp(b, nd, s, t)
    s.r_rollup_base_pp[t & 15] = s.v_rollup_base_pp
    t = tick - 0
    s.v_lw_pp_at_EOY = phase_lw_pp_at_EOY(b, nd, s, t)
    t = tick - 0
    s.v_lw_pp = phase_lw_pp(b, nd, s, t)
    s.r_lw_pp[t & 15] = s.v_lw_pp
    t = tick - 0
    s.v_wd_guar_pp = phase_wd_guar_pp(b, nd, s, t)
    t = tick - 0
    s.v_wd_unfunded_pp = phase_wd_unfunded_pp(b, nd, s, t)
    t = tick - 0
    s.v_wd_guar_paid_pp = phase_wd_guar_paid_pp(b, nd, s, t)
    s.r_wd_guar_paid_pp[t & 15] = s.v_wd_guar_paid_pp
    t = tick - 0
    s.v_wd_excess_paid_pp = phase_wd_excess_paid_pp(b, nd, s, t)
    s.r_wd_excess_paid_pp[t & 15] = s.v_wd_excess_paid_pp
    t = tick - 0
    s.v_surr_charge_base_pp = phase_surr_charge_base_pp(b, nd, s, t)
    t = tick - 0
    s.v_wd_clawback_pp = phase_wd_clawback_pp(b, nd, s, t)
    s.r_wd_clawback_pp[t & 15] = s.v_wd_clawback_pp
    t = tick - 0
    s.v_wd_payment_pp = phase_wd_payment_pp(b, nd, s, t)
    s.r_wd_payment_pp[t & 15] = s.v_wd_payment_pp
    t = tick - 0
    s.v_surr_charge_pp = phase_surr_charge_pp(b, nd, s, t)
    t = tick - 0
    s.v_surr_clawback_pp = phase_surr_clawback_pp(b, nd, s, t)
    t = tick - 0
    s.v_mva_pp = phase_mva_pp(b, nd, s, t)
    t = tick - 0
    s.v_surr_value_pp = phase_surr_value_pp(b, nd, s, t)
    t = tick - 0
    s.v_surr_benefit_pp = phase_surr_benefit_pp(b, nd, s, t)
    t = tick - 0
    s.v_mort_rate_mth = phase_mort_rate_mth(b, nd, s, t)
    s.r_mort_rate_mth[t & 15] = s.v_mort_rate_mth
    t = tick - 0
    s.v_shock_lapse_rate = phase_shock_lapse_rate(b, nd, s, t)
    t = tick - 0
    s.v_lapse_rate_base = phase_lapse_rate_base(b, nd, s, t)
    s.r_lapse_rate_base[t & 15] = s.v_lapse_rate_base
    t = tick - 11
    s.v_lapse_moneyness_factor = phase_lapse_moneyness_factor(b, nd, s, t)
    t = tick - 11
    s.v_lapse_rate = phase_lapse_rate(b, nd, s, t)
    t = tick - 11
    s.v_lapse_rate_mth = phase_lapse_rate_mth(b, nd, s, t)
    t = tick - 10
    s.v_pols_if_at_BEF_NB = phase_pols_if_at_BEF_NB(b, nd, s, t)
    s.r_pols_if_at_BEF_NB[t & 1] = s.v_pols_if_at_BEF_NB
    t = tick - 10
    s.v_pols_if_at_BEF_DECR = phase_pols_if_at_BEF_DECR(b, nd, s, t)
    s.r_pols_if_at_BEF_DECR[t & 1] = s.v_pols_if_at_BEF_DECR
    t = tick - 10
    s.v_pols_if = phase_pols_if(b, nd, s, t)
    t = tick - 0
    s.v_pols_new_biz = phase_pols_new_biz(b, nd, s, t)
    s.r_pols_new_biz[t & 15] = s.v_pols_new_biz
    t = tick - 11
    s.v_pols_if_at_AFT_DECR = phase_pols_if_at_AFT_DECR(b, nd, s, t)
    t = tick - 10
    s.v_pols_if_at_BEF_LAPSE = phase_pols_if_at_BEF_LAPSE(b, nd, s, t)
    s.r_pols_if_at_BEF_LAPSE[t & 1] = s.v_pols_if_at_BEF_LAPSE
    t = tick - 10
    s.v_pols_if_at_BEF_MORT = phase_pols_if_at_BEF_MORT(b, nd, s, t)
    t = tick - 10
    s.v_pols_death = phase_pols_death(b, nd, s, t)
    t = tick - 11
    s.v_pols_lapse = phase_pols_lapse(b, nd, s, t)
    t = tick - 11
    s.v_pols_maturity = phase_pols_maturity(b, nd, s, t)
    t = tick - 10
    s.v_pols_decr_DEATH = phase_pols_decr_DEATH(b, nd, s, t)
    t = tick - 11
    s.v_pols_decr_LAPSE = phase_pols_decr_LAPSE(b, nd, s, t)
    t = tick - 11
    s.v_pols_decr_MATURITY = phase_pols_decr_MATURITY(b, nd, s, t)
    t = tick - 0
    s.v_claim_pp_DEATH = phase_claim_pp_DEATH(b, nd, s, t)
    s.r_claim_pp_DEATH[t & 15] = s.v_claim_pp_DEATH
    t = tick - 0
    s.v_claim_pp_LAPSE = phase_claim_pp_LAPSE(b, nd, s, t)
    s.r_claim_pp_LAPSE[t & 15] = s.v_claim_pp_LAPSE
    t = tick - 0
    s.v_claim_pp_MATURITY = phase_claim_pp_MATURITY(b, nd, s, t)
    s.r_claim_pp_MATURITY[t & 15] = s.v_claim_pp_MATURITY
    t = tick - 0
    s.v_premiums = phase_premiums(b, nd, s, t)
    s.r_premiums[t & 15] = s.v_premiums
    t = tick - 10
    s.v_wd_guar = phase_wd_guar(b, nd, s, t)
    t = tick - 10
    s.v_wd_excess = phase_wd_excess(b, nd, s, t)
    t = tick - 10
    s.v_income_payments = phase_income_payments(b, nd, s, t)
    t = tick - 10
    s.v_withdrawals = phase_withdrawals(b, nd, s, t)
    s.r_withdrawals[t & 1] = s.v_withdrawals
    t = tick - 11
    s.v_claims_LAPSE = phase_claims_LAPSE(b, nd, s, t)
    t = tick - 11
    s.v_claims_MATURITY = phase_claims_MATURITY(b, nd, s, t)
    t = tick - 11
    s.v_claims_ALL = phase_claims_ALL(b, nd, s, t)
    t = tick - 10
    s.v_claims_DEATH = phase_claims_DEATH(b, nd, s, t)
    s.r_claims_DEATH[t & 1] = s.v_claims_DEATH
    t = tick - 0
    s.v_commissions = phase_commissions(b, nd, s, t)
    s.r_commissions[t & 15] = s.v_commissions
    t = tick - 0
    s.v_premium_taxes = phase_premium_taxes(b, nd, s, t)
    s.r_premium_taxes[t & 15] = s.v_premium_taxes
    t = tick - 0
    s.v_inflation_factor = phase_inflation_factor(b, nd, s, t)
    s.r_inflation_factor[t & 15] = s.v_inflation_factor
    t = tick - 10
    s.v_expenses = phase_expenses(b, nd, s, t)
    s.r_expenses[t & 1] = s.v_expenses
    t = tick - 11
    s.v_net_cf = phase_net_cf(b, nd, s, t)

cdef inline void report_interior(State *s, i64 tick, i64 horizon, double *out) noexcept nogil:
    out[0 * horizon + tick - 10] += s.v_pols_if
    out[1 * horizon + tick - 0] += s.v_premiums
    out[2 * horizon + tick - 10] += s.v_withdrawals
    out[3 * horizon + tick - 10] += s.v_wd_guar
    out[4 * horizon + tick - 10] += s.v_wd_excess
    out[5 * horizon + tick - 10] += s.v_income_payments
    out[6 * horizon + tick - 10] += s.v_claims_DEATH
    out[7 * horizon + tick - 11] += s.v_claims_LAPSE
    out[8 * horizon + tick - 11] += s.v_claims_MATURITY
    out[9 * horizon + tick - 0] += s.v_commissions
    out[10 * horizon + tick - 10] += s.v_expenses
    out[11 * horizon + tick - 0] += s.v_premium_taxes
    out[12 * horizon + tick - 11] += s.v_net_cf

cdef inline void decisions_interior(State *s, i64 tick, i64 horizon, i64 *out) noexcept nogil:
    out[0 * horizon + tick - 0] = s.v_duration_mth
    out[1 * horizon + tick - 0] = s.v_duration
    out[2 * horizon + tick - 0] = s.v_policy_year
    out[3 * horizon + tick - 0] = s.v_is_active
    out[4 * horizon + tick - 0] = s.v_is_anniv
    out[5 * horizon + tick - 0] = s.v_anniv_mth
    out[6 * horizon + tick - 0] = s.v_year_open_mth
    out[7 * horizon + tick - 0] = s.v_age
    out[8 * horizon + tick - 0] = s.v_covered_age
    out[9 * horizon + tick - 0] = s.v_exercise_age
    out[10 * horizon + tick - 0] = s.v_phase_year_open
    out[11 * horizon + tick - 0] = s.v_rider_in_force_open
    out[12 * horizon + tick - 0] = s.v_is_exercise
    out[13 * horizon + tick - 0] = s.v_phase_open
    out[14 * horizon + tick - 0] = s.v_step_up_applies
    out[15 * horizon + tick - 0] = s.v_in_growth_period
    out[16 * horizon + tick - 0] = s.v_mva_in_force
    out[17 * horizon + tick - 0] = s.v_depletion_cause
    out[18 * horizon + tick - 0] = s.v_phase
    out[19 * horizon + tick - 0] = s.v_rider_in_force

cdef inline void report_boundary(State *s, i64 tick, i64 horizon, double *out) noexcept nogil:
    if 0 <= tick - 10 < s.length:
        out[0 * horizon + tick - 10] += s.v_pols_if
    if 0 <= tick - 0 < s.length:
        out[1 * horizon + tick - 0] += s.v_premiums
    if 0 <= tick - 10 < s.length:
        out[2 * horizon + tick - 10] += s.v_withdrawals
    if 0 <= tick - 10 < s.length:
        out[3 * horizon + tick - 10] += s.v_wd_guar
    if 0 <= tick - 10 < s.length:
        out[4 * horizon + tick - 10] += s.v_wd_excess
    if 0 <= tick - 10 < s.length:
        out[5 * horizon + tick - 10] += s.v_income_payments
    if 0 <= tick - 10 < s.length:
        out[6 * horizon + tick - 10] += s.v_claims_DEATH
    if 0 <= tick - 11 < s.length:
        out[7 * horizon + tick - 11] += s.v_claims_LAPSE
    if 0 <= tick - 11 < s.length:
        out[8 * horizon + tick - 11] += s.v_claims_MATURITY
    if 0 <= tick - 0 < s.length:
        out[9 * horizon + tick - 0] += s.v_commissions
    if 0 <= tick - 10 < s.length:
        out[10 * horizon + tick - 10] += s.v_expenses
    if 0 <= tick - 0 < s.length:
        out[11 * horizon + tick - 0] += s.v_premium_taxes
    if 0 <= tick - 11 < s.length:
        out[12 * horizon + tick - 11] += s.v_net_cf

cdef inline void decisions_boundary(State *s, i64 tick, i64 horizon, i64 *out) noexcept nogil:
    if 0 <= tick - 0 < s.length:
        out[0 * horizon + tick - 0] = s.v_duration_mth
    if 0 <= tick - 0 < s.length:
        out[1 * horizon + tick - 0] = s.v_duration
    if 0 <= tick - 0 < s.length:
        out[2 * horizon + tick - 0] = s.v_policy_year
    if 0 <= tick - 0 < s.length:
        out[3 * horizon + tick - 0] = s.v_is_active
    if 0 <= tick - 0 < s.length:
        out[4 * horizon + tick - 0] = s.v_is_anniv
    if 0 <= tick - 0 < s.length:
        out[5 * horizon + tick - 0] = s.v_anniv_mth
    if 0 <= tick - 0 < s.length:
        out[6 * horizon + tick - 0] = s.v_year_open_mth
    if 0 <= tick - 0 < s.length:
        out[7 * horizon + tick - 0] = s.v_age
    if 0 <= tick - 0 < s.length:
        out[8 * horizon + tick - 0] = s.v_covered_age
    if 0 <= tick - 0 < s.length:
        out[9 * horizon + tick - 0] = s.v_exercise_age
    if 0 <= tick - 0 < s.length:
        out[10 * horizon + tick - 0] = s.v_phase_year_open
    if 0 <= tick - 0 < s.length:
        out[11 * horizon + tick - 0] = s.v_rider_in_force_open
    if 0 <= tick - 0 < s.length:
        out[12 * horizon + tick - 0] = s.v_is_exercise
    if 0 <= tick - 0 < s.length:
        out[13 * horizon + tick - 0] = s.v_phase_open
    if 0 <= tick - 0 < s.length:
        out[14 * horizon + tick - 0] = s.v_step_up_applies
    if 0 <= tick - 0 < s.length:
        out[15 * horizon + tick - 0] = s.v_in_growth_period
    if 0 <= tick - 0 < s.length:
        out[16 * horizon + tick - 0] = s.v_mva_in_force
    if 0 <= tick - 0 < s.length:
        out[17 * horizon + tick - 0] = s.v_depletion_cause
    if 0 <= tick - 0 < s.length:
        out[18 * horizon + tick - 0] = s.v_phase
    if 0 <= tick - 0 < s.length:
        out[19 * horizon + tick - 0] = s.v_rider_in_force

cdef void project(Book *b, State *s, i64 nd, i64 horizon, double *out,
                  i64 *decisions) noexcept nogil:
    cdef i64 tick, first, last
    initialize(b, nd, s, horizon)
    if s.err:
        return
    first = 11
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
    for tick in range(last, s.length + 11):
        boundary(b, nd, s, tick)
        report_boundary(s, tick, horizon, out)
        if decisions != NULL:
            decisions_boundary(s, tick, horizon, decisions)

ctypedef void (*ProjectionFn)(Book *, State *, i64, i64, double *, i64 *) noexcept nogil
cdef volatile ProjectionFn run_projection = project

QUANTITIES = ('pols_if', 'premiums', 'withdrawals', 'wd_guar', 'wd_excess', 'income_payments', 'claims_death', 'claims_lapse', 'claims_maturity', 'commissions', 'expenses', 'premium_taxes', 'net_cf')
DECISIONS = ('duration_mth', 'duration', 'policy_year', 'is_active', 'is_anniv', 'anniv_mth', 'year_open_mth', 'age', 'covered_age', 'exercise_age', 'phase_year_open', 'rider_in_force_open', 'is_exercise', 'phase_open', 'step_up_applies', 'in_growth_period', 'mva_in_force', 'depletion_cause', 'phase', 'rider_in_force')

cdef class PreparedLoop:
    cdef Book book
    cdef list owners
    cdef _c_Projection space
    cdef object data
    cdef bint ready

    cdef void check_binding(self) except *:
        if self.space is None or self.data is not self.space.data:
            raise ValueError("The scheduled input space changed. Bind the report again.")
        if self.space.issue_age_min != 40:
            raise ValueError("Scheduled reference issue_age_min has changed")
        if self.space.issue_age_max != 80:
            raise ValueError("Scheduled reference issue_age_max has changed")
        if self.space.maturity_age != 120:
            raise ValueError("Scheduled reference maturity_age has changed")
        if float(self.space.net_consideration_ratio).hex() != '0x1.c000000000000p-1':
            raise ValueError("Scheduled reference net_consideration_ratio has changed")
        if float(self.space.floor_rate).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference floor_rate has changed")
        if float(self.space.cap_rate_min).hex() != '0x1.47ae147ae147bp-9':
            raise ValueError("Scheduled reference cap_rate_min has changed")
        if float(self.space.fixed_rate).hex() != '0x1.78d4fdf3b645ap-6':
            raise ValueError("Scheduled reference fixed_rate has changed")
        if float(self.space.fixed_rate_min).hex() != '0x1.47ae147ae147bp-7':
            raise ValueError("Scheduled reference fixed_rate_min has changed")
        if float(self.space.par_rate).hex() != '0x1.999999999999ap-1':
            raise ValueError("Scheduled reference par_rate has changed")
        if float(self.space.spread_rate).hex() != '0x1.47ae147ae147bp-6':
            raise ValueError("Scheduled reference spread_rate has changed")
        if float(self.space.trigger_rate).hex() != '0x1.70a3d70a3d70ap-5':
            raise ValueError("Scheduled reference trigger_rate has changed")
        if float(self.space.index_cost_rate).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference index_cost_rate has changed")
        if self.space.use_guaranteed_scale != False:
            raise ValueError("Scheduled reference use_guaranteed_scale has changed")
        if float(self.space.rider_charge_rate).hex() != '0x1.374bc6a7ef9dbp-7':
            raise ValueError("Scheduled reference rider_charge_rate has changed")
        if float(self.space.rider_charge_rate_max).hex() != '0x1.eb851eb851eb8p-7':
            raise ValueError("Scheduled reference rider_charge_rate_max has changed")
        if self.space.rider_charge_from_mgsv != False:
            raise ValueError("Scheduled reference rider_charge_from_mgsv has changed")
        if self.space.growth_period_max != 20:
            raise ValueError("Scheduled reference growth_period_max has changed")
        if self.space.step_up_mode != 0:
            raise ValueError("Scheduled reference step_up_mode has changed")
        if self.space.rb_wd_convention != 0:
            raise ValueError("Scheduled reference rb_wd_convention has changed")
        if self.space.mva_collar_basis != 0:
            raise ValueError("Scheduled reference mva_collar_basis has changed")
        if self.space.min_income_age != 50:
            raise ValueError("Scheduled reference min_income_age has changed")
        if float(self.space.free_wd_rate).hex() != '0x1.999999999999ap-4':
            raise ValueError("Scheduled reference free_wd_rate has changed")
        if self.space.surr_charge_period != 10:
            raise ValueError("Scheduled reference surr_charge_period has changed")
        if float(self.space.mgsv_rate).hex() != '0x1.47ae147ae147bp-7':
            raise ValueError("Scheduled reference mgsv_rate has changed")
        if float(self.space.mgsv_annual_charge).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference mgsv_annual_charge has changed")
        if float(self.space.mgsv_stat_step).hex() != '0x1.0624dd2f1a9fcp-11':
            raise ValueError("Scheduled reference mgsv_stat_step has changed")
        if float(self.space.mgsv_stat_spread).hex() != '0x1.999999999999ap-7':
            raise ValueError("Scheduled reference mgsv_stat_spread has changed")
        if float(self.space.mgsv_stat_cap).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference mgsv_stat_cap has changed")
        if float(self.space.mgsv_stat_floor).hex() != '0x1.89374bc6a7efap-10':
            raise ValueError("Scheduled reference mgsv_stat_floor has changed")
        if float(self.space.mgsv_stat_delta_max).hex() != '0x1.47ae147ae147bp-7':
            raise ValueError("Scheduled reference mgsv_stat_delta_max has changed")
        if float(self.space.mgsv_stat_delta_gate).hex() != '0x1.47ae147ae147bp-9':
            raise ValueError("Scheduled reference mgsv_stat_delta_gate has changed")
        if float(self.space.mort_ae_factor).hex() != '0x1.0000000000000p+0':
            raise ValueError("Scheduled reference mort_ae_factor has changed")
        if float(self.space.lapse_base_early).hex() != '0x1.47ae147ae147bp-6':
            raise ValueError("Scheduled reference lapse_base_early has changed")
        if float(self.space.lapse_base_mid).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference lapse_base_mid has changed")
        if float(self.space.lapse_base_late).hex() != '0x1.47ae147ae147bp-5':
            raise ValueError("Scheduled reference lapse_base_late has changed")
        if float(self.space.lapse_base_final).hex() != '0x1.999999999999ap-5':
            raise ValueError("Scheduled reference lapse_base_final has changed")
        if float(self.space.lapse_base_ult).hex() != '0x1.eb851eb851eb8p-5':
            raise ValueError("Scheduled reference lapse_base_ult has changed")
        if float(self.space.shock_lapse_no_rider).hex() != '0x1.51eb851eb851fp-2':
            raise ValueError("Scheduled reference shock_lapse_no_rider has changed")
        if float(self.space.shock_lapse_rider_idle).hex() != '0x1.999999999999ap-4':
            raise ValueError("Scheduled reference shock_lapse_rider_idle has changed")
        if float(self.space.shock_lapse_rider_active).hex() != '0x1.999999999999ap-5':
            raise ValueError("Scheduled reference shock_lapse_rider_active has changed")
        if float(self.space.lapse_money_slope).hex() != '0x1.3333333333333p-1':
            raise ValueError("Scheduled reference lapse_money_slope has changed")
        if float(self.space.lapse_money_floor).hex() != '0x1.999999999999ap-3':
            raise ValueError("Scheduled reference lapse_money_floor has changed")
        if float(self.space.lapse_rate_max).hex() != '0x1.6666666666666p-2':
            raise ValueError("Scheduled reference lapse_rate_max has changed")
        if self.space.rmd_age != 73:
            raise ValueError("Scheduled reference rmd_age has changed")
        if self.space.activation_age_low != 60:
            raise ValueError("Scheduled reference activation_age_low has changed")
        if float(self.space.activation_rate_early).hex() != '0x1.999999999999ap-5':
            raise ValueError("Scheduled reference activation_rate_early has changed")
        if float(self.space.activation_rate_rmd).hex() != '0x1.999999999999ap-2':
            raise ValueError("Scheduled reference activation_rate_rmd has changed")
        if float(self.space.activation_rate_late).hex() != '0x1.3333333333333p-3':
            raise ValueError("Scheduled reference activation_rate_late has changed")
        if float(self.space.comm_rate_acq).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference comm_rate_acq has changed")
        if float(self.space.expense_acq_rate).hex() != '0x1.eb851eb851eb8p-5':
            raise ValueError("Scheduled reference expense_acq_rate has changed")
        if float(self.space.expense_maint).hex() != '0x1.4000000000000p+6':
            raise ValueError("Scheduled reference expense_maint has changed")
        if float(self.space.inflation_rate).hex() != '0x1.999999999999ap-6':
            raise ValueError("Scheduled reference inflation_rate has changed")
        if float(self.space.premium_tax_rate).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference premium_tax_rate has changed")
        if float(self.space.check_tol_av).hex() != '0x1.0c6f7a0b5ed8dp-20':
            raise ValueError("Scheduled reference check_tol_av has changed")
        if float(self.space.check_tol_pols).hex() != '0x1.19799812dea11p-40':
            raise ValueError("Scheduled reference check_tol_pols has changed")
        if self.space.PRE_ISSUE != 0:
            raise ValueError("Scheduled reference PRE_ISSUE has changed")
        if self.space.ACCUM != 1:
            raise ValueError("Scheduled reference ACCUM has changed")
        if self.space.INCOME != 2:
            raise ValueError("Scheduled reference INCOME has changed")
        if self.space.DEPLETED != 3:
            raise ValueError("Scheduled reference DEPLETED has changed")
        if self.space.TERMINATED != 4:
            raise ValueError("Scheduled reference TERMINATED has changed")
        if self.space.MATURED != 5:
            raise ValueError("Scheduled reference MATURED has changed")
        if self.space.BEF_NB != 0:
            raise ValueError("Scheduled reference BEF_NB has changed")
        if self.space.BEF_DECR != 1:
            raise ValueError("Scheduled reference BEF_DECR has changed")
        if self.space.BEF_MORT != 2:
            raise ValueError("Scheduled reference BEF_MORT has changed")
        if self.space.BEF_LAPSE != 3:
            raise ValueError("Scheduled reference BEF_LAPSE has changed")
        if self.space.AFT_DECR != 4:
            raise ValueError("Scheduled reference AFT_DECR has changed")
        if self.space.BEF_PREM != 5:
            raise ValueError("Scheduled reference BEF_PREM has changed")
        if self.space.BEF_INV != 6:
            raise ValueError("Scheduled reference BEF_INV has changed")
        if self.space.BEF_FEE != 7:
            raise ValueError("Scheduled reference BEF_FEE has changed")
        if self.space.BEF_WD != 8:
            raise ValueError("Scheduled reference BEF_WD has changed")
        if self.space.EOY != 9:
            raise ValueError("Scheduled reference EOY has changed")
        if self.space.BEF_ROLLUP != 10:
            raise ValueError("Scheduled reference BEF_ROLLUP has changed")
        if self.space.BEF_STEP_UP != 11:
            raise ValueError("Scheduled reference BEF_STEP_UP has changed")
        if self.space.DEATH != 0:
            raise ValueError("Scheduled reference DEATH has changed")
        if self.space.LAPSE != 1:
            raise ValueError("Scheduled reference LAPSE has changed")
        if self.space.MATURITY != 2:
            raise ValueError("Scheduled reference MATURITY has changed")
        if self.space.ALL != 3:
            raise ValueError("Scheduled reference ALL has changed")
        if self.space.INDEX_LEVEL != 0:
            raise ValueError("Scheduled reference INDEX_LEVEL has changed")
        if self.space.MVA_REF_YIELD != 1:
            raise ValueError("Scheduled reference MVA_REF_YIELD has changed")
        if self.space.ANNUAL != 0:
            raise ValueError("Scheduled reference ANNUAL has changed")
        if self.space.AT_EXERCISE != 1:
            raise ValueError("Scheduled reference AT_EXERCISE has changed")
        if self.space.PRO_RATA != 0:
            raise ValueError("Scheduled reference PRO_RATA has changed")
        if self.space.DOLLAR != 1:
            raise ValueError("Scheduled reference DOLLAR has changed")
        if self.space.GROSS != 0:
            raise ValueError("Scheduled reference GROSS has changed")
        if self.space.SURRENDER_VALUE != 1:
            raise ValueError("Scheduled reference SURRENDER_VALUE has changed")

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
        array = np.require(self.data.alloc_indexed(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for alloc_indexed")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_alloc_indexed = <const double *>&storage[0]
        array = np.require(self.data.av_fixed_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for av_fixed_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_av_fixed_pp_init = <const double *>&storage[0]
        array = np.require(self.data.av_fixed_pp_prev_anniv_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for av_fixed_pp_prev_anniv_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_av_fixed_pp_prev_anniv_init = <const double *>&storage[0]
        array = np.require(self.data.av_int_factor(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for av_int_factor")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_av_int_factor = <const double *>&storage[0]
        array = np.require(self.data.av_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for av_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_av_pp_init = <const double *>&storage[0]
        array = np.require(self.data.av_pp_prev_anniv_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for av_pp_prev_anniv_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_av_pp_prev_anniv_init = <const double *>&storage[0]
        array = np.require(self.data.benefit_base_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for benefit_base_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_benefit_base_pp_init = <const double *>&storage[0]
        array = np.require(self.data.bonus_rate(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for bonus_rate")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_bonus_rate = <const double *>&storage[0]
        array = np.require(self.data.cap_rate(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for cap_rate")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cap_rate = <const double *>&storage[0]
        array = np.require(self.data.duration_mth(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for duration_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_duration_mth = <const i64 *>&storage[0]
        array = np.require(self.data.glwb_elected(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for glwb_elected")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_glwb_elected = <const i64 *>&storage[0]
        array = np.require(self.data.income_start_age(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for income_start_age")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_income_start_age = <const i64 *>&storage[0]
        array = np.require(self.data.index_level_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (13, 1094):
            raise ValueError("Invalid table shape for index_level_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_index_level_array = <const double *>&storage[0]
        array = np.require(self.data.index_level_prev_anniv_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for index_level_prev_anniv_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_index_level_prev_anniv_init = <const double *>&storage[0]
        array = np.require(self.data.is_credit_cap(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_credit_cap")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_credit_cap = <const i64 *>&storage[0]
        array = np.require(self.data.is_credit_par(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_credit_par")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_credit_par = <const i64 *>&storage[0]
        array = np.require(self.data.is_credit_par_cap(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_credit_par_cap")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_credit_par_cap = <const i64 *>&storage[0]
        array = np.require(self.data.is_credit_spread(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_credit_spread")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_credit_spread = <const i64 *>&storage[0]
        array = np.require(self.data.is_credit_trigger(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_credit_trigger")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_credit_trigger = <const i64 *>&storage[0]
        array = np.require(self.data.is_joint_basis(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_joint_basis")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_joint_basis = <const i64 *>&storage[0]
        array = np.require(self.data.is_single_basis(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_single_basis")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_single_basis = <const i64 *>&storage[0]
        array = np.require(self.data.joint_age(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for joint_age")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_joint_age = <const i64 *>&storage[0]
        array = np.require(self.data.lw_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for lw_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_lw_pp_init = <const double *>&storage[0]
        array = np.require(self.data.mgsv_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for mgsv_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mgsv_pp_init = <const double *>&storage[0]
        self.book.v_mort_age_base = self.data.mort_age_base()
        array = np.require(self.data.mort_age_firsts(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3,):
            raise ValueError("Invalid table shape for mort_age_firsts")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_age_firsts = <const i64 *>&storage[0]
        self.book.v_mort_age_held = self.data.mort_age_held()
        array = np.require(self.data.mort_age_lasts(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3,):
            raise ValueError("Invalid table shape for mort_age_lasts")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_age_lasts = <const i64 *>&storage[0]
        array = np.require(self.data.mort_schedule(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for mort_schedule")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_schedule = <const i64 *>&storage[0]
        array = np.require(self.data.mort_table_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3, 83):
            raise ValueError("Invalid table shape for mort_table_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_table_array = <const double *>&storage[0]
        array = np.require(self.data.mva_ref_yield_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (13, 1094):
            raise ValueError("Invalid table shape for mva_ref_yield_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mva_ref_yield_array = <const double *>&storage[0]
        array = np.require(self.data.mva_ref_yield_at_issue(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for mva_ref_yield_at_issue")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mva_ref_yield_at_issue = <const double *>&storage[0]
        array = np.require(self.data.payout_rate_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (73, 2):
            raise ValueError("Invalid table shape for payout_rate_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_payout_rate_array = <const double *>&storage[0]
        self.book.v_payout_rate_first_age = self.data.payout_rate_first_age()
        self.book.v_payout_rate_held_age = self.data.payout_rate_held_age()
        array = np.require(self.data.payout_rate_locked_prev_anniv_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for payout_rate_locked_prev_anniv_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_payout_rate_locked_prev_anniv_init = <const double *>&storage[0]
        array = np.require(self.data.phase_prev_anniv_init(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for phase_prev_anniv_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_phase_prev_anniv_init = <const i64 *>&storage[0]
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
        array = np.require(self.data.rollup_base_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for rollup_base_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_rollup_base_pp_init = <const double *>&storage[0]
        self.book.v_rollup_last_year = self.data.rollup_last_year()
        array = np.require(self.data.rollup_number(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for rollup_number")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_rollup_number = <const i64 *>&storage[0]
        array = np.require(self.data.rollup_rate_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (4, 93):
            raise ValueError("Invalid table shape for rollup_rate_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_rollup_rate_array = <const double *>&storage[0]
        array = np.require(self.data.scenario_first_mths(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (13,):
            raise ValueError("Invalid table shape for scenario_first_mths")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_scenario_first_mths = <const i64 *>&storage[0]
        self.book.v_scenario_last_mth = self.data.scenario_last_mth()
        array = np.require(self.data.scenario_number(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for scenario_number")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_scenario_number = <const i64 *>&storage[0]
        array = np.require(self.data.stack_factor(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for stack_factor")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_stack_factor = <const double *>&storage[0]
        self.book.v_surr_charge_last_year = self.data.surr_charge_last_year()
        array = np.require(self.data.surr_charge_rate_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (12,):
            raise ValueError("Invalid table shape for surr_charge_rate_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_surr_charge_rate_array = <const double *>&storage[0]
        array = np.require(self.data.utilization_intensity(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for utilization_intensity")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_utilization_intensity = <const double *>&storage[0]
        array = np.require(self.data.vest_rate_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (12,):
            raise ValueError("Invalid table shape for vest_rate_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_vest_rate_array = <const double *>&storage[0]
        array = np.require(self.data.wd_amount_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3, 92):
            raise ValueError("Invalid table shape for wd_amount_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wd_amount_array = <const double *>&storage[0]
        self.book.v_wd_last_year = self.data.wd_last_year()
        array = np.require(self.data.wd_schedule_number(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for wd_schedule_number")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wd_schedule_number = <const i64 *>&storage[0]
        self.ready = True

    def totals(self, i64 count):
        cdef State state
        cdef i64 item
        self.check_ready()
        if count < 0:
            raise ValueError("Negative policy count")
        out = np.zeros((13, 723), dtype=np.float64)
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
        out = np.zeros((self.book.nrows, 13, 723), dtype=np.float64)
        cdef double[:, :, ::1] view = out
        if include_decisions:
            decisions = np.zeros((self.book.nrows, 20, 723), dtype=np.int64)
            discrete = decisions
        for item in range(self.book.nrows):
            if include_decisions and 20:
                trace = &discrete[item, 0, 0]
            run_projection(&self.book, &state, item, 723, &view[item, 0, 0], trace)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        if include_decisions:
            return out, decisions
        return out
