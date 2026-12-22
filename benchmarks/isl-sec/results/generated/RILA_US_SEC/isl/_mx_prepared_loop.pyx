# cython: language_level=3, cdivision=True, boundscheck=False, wraparound=False
# distutils: language = c++
import numpy as np
from RILA_US_SEC_nomx_cy._mx_classes cimport _c_Projection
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
    const i64 * v_age_at_entry_ok
    const double * v_av_pp_prev_anniv_init
    const double * v_buffer
    const double * v_cap_rate_init
    double v_cap_uncapped
    const double * v_declared_cap
    const double * v_declared_edge
    const double * v_declared_step
    const double * v_div_yield_array
    const double * v_div_yield_at_term_start_init
    const i64 * v_duration_mth
    const i64 * v_duration_mth_ok
    const double * v_fixed_acct_pp_init
    const double * v_floor_rate
    const double * v_free_wd_remain_init
    const double * v_guar_min_cap
    const double * v_guar_min_edge
    const double * v_guar_min_step
    const double * v_holding_acct_pp_init
    const double * v_impl_vol_array
    const double * v_impl_vol_at_term_start_init
    const double * v_index_at_term_start_init
    const double * v_index_level_array
    const double * v_inv_amt_pp_init
    const i64 * v_is_cap_crediting
    const i64 * v_is_edge_crediting
    const i64 * v_is_floor_crediting
    const i64 * v_is_iv_delta
    const i64 * v_is_iv_legacy
    const i64 * v_is_iv_notional
    const i64 * v_is_iv_portfolio
    const i64 * v_is_step_crediting
    const i64 * v_is_straight_line
    const i64 * v_is_uncapped
    const i64 * v_is_updated_expiry
    const double * v_lapse_rates
    i64 v_lapse_table_count
    const double * v_lapse_years
    const i64 * v_mort_age_firsts
    i64 v_mort_age_held
    const i64 * v_mort_age_lasts
    const double * v_mort_rate_array
    const i64 * v_mort_schedule
    const double * v_mvr_array
    const double * v_mvr_at_term_start_init
    const i64 * v_nge_reset
    const double * v_participation
    const i64 * v_point_id
    const double * v_policy_count
    const double * v_premium
    const double * v_risk_free_array
    const double * v_risk_free_at_term_start_init
    const double * v_rop_pp_init
    const i64 * v_scenario_first_mths
    i64 v_scenario_last_mth
    const i64 * v_scenario_number
    const double * v_surr_charge_array
    i64 v_surr_charge_count
    const i64 * v_term_years
    const i64 * v_term_years_ok
    const double * v_wd_amount_array
    i64 v_wd_last_mth
    const double * v_wd_rate_ann
    const i64 * v_wd_schedule_number

from libc.math cimport erf, exp, log, sqrt
import math

cdef struct State:
    i64 length, err, cell_error
    bint k_is_cap_crediting
    bint k_is_edge_crediting
    bint k_is_step_crediting
    bint k_is_floor_crediting
    i64 k_opt_leg_count
    bint ready_opt_leg_count
    i64 k_duration_mth_init
    bint ready_duration_mth_init
    double k_policy_count
    i64 k_mort_schedule
    i64 k_age_at_entry
    bint ready_age_at_entry
    i64 k_policy_term
    bint ready_policy_term
    i64 k_maturity_mth
    bint ready_maturity_mth
    double k_free_wd_remain_init
    double k_av_pp_prev_anniv_init
    i64 k_proj_len
    bint ready_proj_len
    double k_pols_if_init
    bint ready_pols_if_init
    i64 k_t_entry
    bint ready_t_entry
    double k_fixed_acct_pp_init
    bint k_is_straight_line
    bint k_is_iv_portfolio
    double k_wd_rate_ann
    bint k_is_iv_notional
    bint k_is_uncapped
    double k_risk_free_at_term_start_init
    double k_cap_rate_init
    double k_premium_pp
    double k_acct_rate
    double k_inv_amt_pp_init
    bint k_nge_reset
    double k_div_yield_at_term_start_init
    i64 k_lapse_shock_year
    double k_declared_edge
    double k_declared_cap
    double k_buffer
    double k_floor_rate
    double k_impl_vol_at_term_start_init
    bint k_is_iv_legacy
    double k_participation
    i64 k_scenario_number
    bint k_is_iv_delta
    bint k_is_updated_expiry
    double k_mvr_at_term_start_init
    i64 k_wd_schedule_number
    double k_index_at_term_start_init
    i64 k_term_years
    bint ready_term_years
    double k_opt_budget_target
    bint ready_opt_budget_target
    double k_declared_step
    double k_holding_acct_pp_init
    double k_rop_pp_init
    double v_pols_if_at_BEF_NB
    double r_pols_if_at_BEF_NB[2]
    double v_pols_if_at_BEF_DECR
    bint done_pols_if_at_BEF_DECR
    double v_pols_if
    double v_expenses
    double v_inv_amt_basis_pp
    bint done_inv_amt_basis_pp
    double v_inv_amt_pp_at_BEF_ROLL
    bint done_inv_amt_pp_at_BEF_ROLL
    double v_roll_to_acct_pp_HOLDING
    bint done_roll_to_acct_pp_HOLDING
    double v_holding_acct_pp_at_BEF_WD
    bint done_holding_acct_pp_at_BEF_WD
    double v_roll_to_acct_pp_FIXED
    bint done_roll_to_acct_pp_FIXED
    double v_fixed_acct_pp_at_BEF_WD
    bint done_fixed_acct_pp_at_BEF_WD
    double v_inv_amt_pp_at_BEF_WD
    bint done_inv_amt_pp_at_BEF_WD
    double v_interim_value_pp_at_BEF_WD
    bint done_interim_value_pp_at_BEF_WD
    double v_av_pp_at_BEF_WD
    double r_av_pp_at_BEF_WD[16]
    double v_free_wd_base
    bint done_free_wd_base
    double v_free_wd_allow
    bint done_free_wd_allow
    double v_wd_behavioral_pp
    bint done_wd_behavioral_pp
    double v_wd_pp
    bint done_wd_pp
    double v_free_wd_avail
    double r_free_wd_avail[2]
    double v_wd_excess_pp
    double v_wd_charge_pp
    bint done_wd_charge_pp
    double v_wd_payment_pp
    double v_wd_bucket_value_pp_2
    double v_wd_bucket_value_pp_0
    double v_wd_bucket_value_pp_1
    double v_wd_alloc_pp_FIXED
    double v_fixed_acct_pp
    double r_fixed_acct_pp[2]
    double v_wd_alloc_pp_OPTION
    double v_inv_amt_pp
    double r_inv_amt_pp[2]
    double v_interim_value_pp_at_AFT_WD
    bint done_interim_value_pp_at_AFT_WD
    double v_wd_alloc_pp_HOLDING
    double v_holding_acct_pp
    double r_holding_acct_pp[2]
    double v_av_pp
    double v_pols_death
    bint done_pols_death
    double v_pols_decr_DEATH
    double v_rop_pp
    double r_rop_pp[2]
    double v_death_ben_pp
    bint done_death_ben_pp
    double v_claim_pp_DEATH
    double v_claims_DEATH
    double v_wd_free_pp
    double r_wd_free_pp[2]
    double v_free_wd_remain
    double v_surr_excess_pp
    double v_surr_charge_pp
    bint done_surr_charge_pp
    double v_surr_value_pp
    double v_claim_pp_LAPSE
    double v_pols_if_at_BEF_LAPSE
    bint done_pols_if_at_BEF_LAPSE
    double v_pols_if_at_BEF_TERM_SURR
    bint done_pols_if_at_BEF_TERM_SURR
    double v_pols_lapse_term
    bint done_pols_lapse_term
    double v_pols_lapse
    bint done_pols_lapse
    double v_pols_decr_LAPSE
    double v_claims_LAPSE
    double v_pols_if_at_AFT_DECR
    bint done_pols_if_at_AFT_DECR
    double v_pols_maturity
    bint done_pols_maturity
    double v_pols_decr_MATURITY
    double v_claim_pp_MATURITY
    double v_claims_MATURITY
    double v_claims_ALL
    double v_withdrawals
    double v_net_cf
    double v_premiums
    double v_premium_taxes
    i64 time_surr_charge_rate
    double value_surr_charge_rate
    i64 time_declared_cap_solved
    double value_declared_cap_solved
    i64 time_edge_rate
    double value_edge_rate
    i64 time_deriv_proxy_factor
    double value_deriv_proxy_factor
    i64 time_cap_rate
    double value_cap_rate
    i64 time_policy_year
    i64 value_policy_year
    i64 time_inflation_factor
    double value_inflation_factor
    i64 time_is_anniv
    bint value_is_anniv
    i64 time_mort_rate
    double value_mort_rate
    i64 time_index_perf
    double value_index_perf
    i64 time_market_state_DIV_YIELD
    double value_market_state_DIV_YIELD
    i64 time_div_yield_at_term_start
    double value_div_yield_at_term_start
    i64 time_tau
    double value_tau
    i64 time_index_at_term_start
    double value_index_at_term_start
    i64 time_mvr
    double value_mvr
    i64 time_budget_amort_factor
    double value_budget_amort_factor
    i64 time_opt_portfolio_at_CURRENT
    double value_opt_portfolio_at_CURRENT
    i64 time_lapse_rate
    double value_lapse_rate
    i64 time_duration_mth
    i64 value_duration_mth
    i64 time_fixed_proxy_factor
    double value_fixed_proxy_factor
    i64 time_risk_free
    double value_risk_free
    i64 time_impl_vol_at_term_start
    double value_impl_vol_at_term_start
    i64 time_credit_rate_accrued
    double value_credit_rate_accrued
    i64 time_market_state_MVR
    double value_market_state_MVR
    i64 time_market_state_INDEX_LEVEL
    double value_market_state_INDEX_LEVEL
    i64 time_premiums
    double value_premiums
    i64 time_credit_rate_term
    double value_credit_rate_term
    i64 time_step_rate
    double value_step_rate
    i64 time_duration_eom
    i64 value_duration_eom
    i64 time_cap_calc_factor
    double value_cap_calc_factor
    i64 time_term_elapsed_mth
    i64 value_term_elapsed_mth
    i64 time_credit_rate_by_PRORATED
    double value_credit_rate_by_PRORATED
    i64 time_trading_cost_factor
    double value_trading_cost_factor
    i64 time_pols_new_biz
    double value_pols_new_biz
    i64 time_term_end_lapse_rate
    double value_term_end_lapse_rate
    i64 time_iv_ratio
    double value_iv_ratio
    i64 time_index_level
    double value_index_level
    i64 time_market_state_RISK_FREE
    double value_market_state_RISK_FREE
    i64 time_risk_free_at_term_start
    double value_risk_free_at_term_start
    i64 time_cap_solved_at_start
    double value_cap_solved_at_start
    i64 time_lapse_rate_base
    double value_lapse_rate_base
    i64 time_is_term_end
    bint value_is_term_end
    i64 time_market_state_IMPL_VOL
    double value_market_state_IMPL_VOL
    i64 time_lapse_iv_mult
    double value_lapse_iv_mult
    i64 time_age
    i64 value_age
    i64 time_opt_budget
    double value_opt_budget
    i64 time_premium_taxes
    double value_premium_taxes
    i64 time_lapse_rate_mth
    double value_lapse_rate_mth
    i64 time_iv_factor
    double value_iv_factor
    i64 time_mort_rate_mth
    double value_mort_rate_mth
    i64 time_opt_portfolio_abs_at_CURRENT
    double value_opt_portfolio_abs_at_CURRENT
    i64 time_duration
    i64 value_duration
    i64 time_term_start_month
    i64 value_term_start_month
    i64 time_is_active
    bint value_is_active
    i64 time_opt_portfolio_at_UPDATED_EXPIRY
    double value_opt_portfolio_at_UPDATED_EXPIRY
    i64 time_opt_portfolio_at_TERM_START
    double value_opt_portfolio_at_TERM_START
    i64 time_mva_factor
    double value_mva_factor
    i64 time_wd_scheduled_pp
    double value_wd_scheduled_pp
    i64 time_credit_rate_by_TERM_END
    double value_credit_rate_by_TERM_END
    i64 time_mvr_at_term_start
    double value_mvr_at_term_start
    i64 time_lapse_rate_sc_mult
    double value_lapse_rate_sc_mult

cdef inline double h_pols_if_at_BEF_NB(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_pols_if_at_BEF_NB[month & 1]

cdef inline double h_av_pp_at_BEF_WD(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 11:
        s.err |= 16
        return 0
    return s.r_av_pp_at_BEF_WD[month & 15]

cdef inline double h_free_wd_avail(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_free_wd_avail[month & 1]

cdef inline double h_fixed_acct_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_fixed_acct_pp[month & 1]

cdef inline double h_inv_amt_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_inv_amt_pp[month & 1]

cdef inline double h_holding_acct_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_holding_acct_pp[month & 1]

cdef inline double h_rop_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_rop_pp[month & 1]

cdef inline double h_wd_free_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_wd_free_pp[month & 1]
cdef inline bint constant_is_cap_crediting(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_cap_crediting[nd]) != (<i64>0))

cdef inline bint constant_is_edge_crediting(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_edge_crediting[nd]) != (<i64>0))

cdef inline bint constant_is_step_crediting(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_step_crediting[nd]) != (<i64>0))

cdef inline bint constant_is_floor_crediting(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_floor_crediting[nd]) != (<i64>0))

cdef inline i64 constant_opt_leg_count(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.k_is_cap_crediting:
        return <i64>3
    else:
        if s.k_is_step_crediting:
            return <i64>2
        else:
            if s.k_is_edge_crediting:
                return <i64>2
            else:
                if s.k_is_floor_crediting:
                    return <i64>4
                else:
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 1
                    return 0

cdef inline i64 lazy_constant_opt_leg_count(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_opt_leg_count:
        s.k_opt_leg_count = constant_opt_leg_count(b, nd, s, 0)
        s.ready_opt_leg_count = True
    return s.k_opt_leg_count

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

cdef inline double constant_policy_count(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_count[nd]

cdef inline i64 constant_mort_schedule(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_mort_schedule[nd]

cdef inline i64 constant_age_at_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_age_at_entry_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 3
        return 0
    return b.v_age_at_entry[nd]

cdef inline i64 lazy_constant_age_at_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_age_at_entry:
        s.k_age_at_entry = constant_age_at_entry(b, nd, s, 0)
        s.ready_age_at_entry = True
    return s.k_age_at_entry

cdef inline i64 constant_policy_term(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_i((<i64>(<u64>(<i64>90) - <u64>(lazy_constant_age_at_entry(b, nd, s, 0)))), <i64>10)

cdef inline i64 lazy_constant_policy_term(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_policy_term:
        s.k_policy_term = constant_policy_term(b, nd, s, 0)
        s.ready_policy_term = True
    return s.k_policy_term

cdef inline i64 constant_maturity_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(<i64>12) * <u64>(lazy_constant_policy_term(b, nd, s, 0))))

cdef inline i64 lazy_constant_maturity_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_maturity_mth:
        s.k_maturity_mth = constant_maturity_mth(b, nd, s, 0)
        s.ready_maturity_mth = True
    return s.k_maturity_mth

cdef inline double constant_free_wd_remain_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_free_wd_remain_init[nd]

cdef inline double constant_av_pp_prev_anniv_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_av_pp_prev_anniv_init[nd]

cdef inline i64 constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_allowance = 0
    cdef i64 l_last = 0
    cdef i64 l_n = 0
    cdef i64 l_s = 0
    if ((lazy_constant_age_at_entry(b, nd, s, 0)) < (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 4
        return 0
    if ((lazy_constant_age_at_entry(b, nd, s, 0)) > (<i64>111)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 4
        return 0
    l_n = (<i64>(<u64>(lazy_constant_maturity_mth(b, nd, s, 0)) - <u64>(lazy_constant_duration_mth_init(b, nd, s, 0))))
    if ((l_n) <= (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 4
        return 0
    l_s = s.k_mort_schedule
    l_last = (<i64>(<u64>((<i64>(<u64>(lazy_constant_age_at_entry(b, nd, s, 0)) + <u64>(lazy_constant_policy_term(b, nd, s, 0))))) - <u64>(<i64>1)))
    if ((l_last) > (b.v_mort_age_lasts[1 * ix_(&s.err, l_s, 3)])):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 4
        return 0
    if ((l_last) > (b.v_mort_age_held)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 4
        return 0
    if (((lazy_constant_duration_mth_init(b, nd, s, 0)) >= (<i64>12)) and ((s.k_av_pp_prev_anniv_init) >= (0.0))):
        l_allowance = ((0.1) * (s.k_av_pp_prev_anniv_init))
        if ((s.k_free_wd_remain_init) > (((l_allowance) + (0.01)))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 4
            return 0
    return l_n

cdef inline i64 lazy_constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_proj_len:
        s.k_proj_len = constant_proj_len(b, nd, s, 0)
        s.ready_proj_len = True
    return s.k_proj_len

cdef inline double constant_pols_if_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((lazy_constant_duration_mth_init(b, nd, s, 0)) > (<i64>0)) else 0.0)

cdef inline double lazy_constant_pols_if_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_pols_if_init:
        s.k_pols_if_init = constant_pols_if_init(b, nd, s, 0)
        s.ready_pols_if_init = True
    return s.k_pols_if_init

cdef inline i64 constant_t_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_i(<i64>0, (<i64>(0 - <u64>(lazy_constant_duration_mth_init(b, nd, s, 0)))))

cdef inline i64 lazy_constant_t_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_t_entry:
        s.k_t_entry = constant_t_entry(b, nd, s, 0)
        s.ready_t_entry = True
    return s.k_t_entry

cdef inline double constant_fixed_acct_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_fixed_acct_pp_init[nd]

cdef inline bint constant_is_straight_line(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_straight_line[nd]) != (<i64>0))

cdef inline bint constant_is_iv_portfolio(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_iv_portfolio[nd]) != (<i64>0))

cdef inline double constant_wd_rate_ann(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_wd_rate_ann[nd]

cdef inline bint constant_is_iv_notional(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_iv_notional[nd]) != (<i64>0))

cdef inline bint constant_is_uncapped(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_uncapped[nd]) != (<i64>0))

cdef inline double constant_risk_free_at_term_start_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_risk_free_at_term_start_init[nd]

cdef inline double constant_cap_rate_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_cap_rate_init[nd]

cdef inline double constant_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_premium[nd]

cdef inline double constant_acct_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.03, 0.01)

cdef inline double constant_inv_amt_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_inv_amt_pp_init[nd]

cdef inline bint constant_nge_reset(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_nge_reset[nd]) != (<i64>0))

cdef inline double constant_div_yield_at_term_start_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_div_yield_at_term_start_init[nd]

cdef inline i64 constant_lapse_shock_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_cy = 0
    cdef i64 l_n = 0
    l_n = b.v_surr_charge_count
    for l_cy in range(<i64>0, l_n, 1):
        if ((b.v_surr_charge_array[1 * ix_(&s.err, l_cy, 7)]) <= (0.0)):
            return (<i64>(<u64>(l_cy) + <u64>(<i64>1)))
    return (<i64>(<u64>(l_n) + <u64>(<i64>1)))

cdef inline double constant_declared_edge(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_declared_edge[nd]

cdef inline double constant_declared_cap(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_declared_cap[nd]

cdef inline double constant_buffer(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_buffer[nd]

cdef inline double constant_floor_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_floor_rate[nd]

cdef inline double constant_impl_vol_at_term_start_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_impl_vol_at_term_start_init[nd]

cdef inline bint constant_is_iv_legacy(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_iv_legacy[nd]) != (<i64>0))

cdef inline double constant_participation(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_participation[nd]

cdef inline i64 constant_scenario_number(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_scenario_number[nd]

cdef inline bint constant_is_iv_delta(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_iv_delta[nd]) != (<i64>0))

cdef inline bint constant_is_updated_expiry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_updated_expiry[nd]) != (<i64>0))

cdef inline double constant_mvr_at_term_start_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_mvr_at_term_start_init[nd]

cdef inline i64 constant_wd_schedule_number(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_wd_schedule_number[nd]

cdef inline double constant_index_at_term_start_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_index_at_term_start_init[nd]

cdef inline i64 constant_term_years(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_term_years_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 5
        return 0
    return b.v_term_years[nd]

cdef inline i64 lazy_constant_term_years(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_term_years:
        s.k_term_years = constant_term_years(b, nd, s, 0)
        s.ready_term_years = True
    return s.k_term_years

cdef inline double constant_opt_budget_target(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_b = 0
    cdef i64 l_e = 0
    cdef double l_p = 0
    l_b = 1.0178
    l_e = (<i64>(0 - <u64>(lazy_constant_term_years(b, nd, s, 0))))
    if ((l_b) == (0.0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 6
        return 0
    if ((((<double>(l_e))) != (0.0)) and ((l_b) != (0.0)) and ((fabs(l_b)) <= (1.7976931348623157e+308)) and (((<double>(abs_i(l_e)))) <= (1.7976931348623157e+308)) and (not (((((0.01) < (fabs(l_b))) and ((fabs(l_b)) < (100.0))) and (((<double>(abs_i(l_e)))) < (150.0))))) and (((((<double>(l_e))) * (log(fabs(l_b))))) > (709.7827128933845))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 6
        return 0
    l_p = pow_d_(&s.err, l_b, (<double>(l_e)))
    if (((fabs(l_p)) > (1.7976931348623157e+308)) and ((fabs(l_b)) <= (1.7976931348623157e+308)) and (((<double>(abs_i(l_e)))) <= (1.7976931348623157e+308))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 6
        return 0
    return ((1.0) - (l_p))

cdef inline double lazy_constant_opt_budget_target(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_opt_budget_target:
        s.k_opt_budget_target = constant_opt_budget_target(b, nd, s, 0)
        s.ready_opt_budget_target = True
    return s.k_opt_budget_target

cdef inline double constant_declared_step(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_declared_step[nd]

cdef inline double constant_holding_acct_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_holding_acct_pp_init[nd]

cdef inline double constant_rop_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_rop_pp_init[nd]

cdef inline double phase_pols_if_at_BEF_NB(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    if ((t) == (lazy_constant_t_entry(b, nd, s, 0))):
        return lazy_constant_pols_if_init(b, nd, s, 0)
    return ((((((((h_pols_if_at_BEF_NB(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (call_pure_pols_new_biz(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))) * (((1.0) - (call_pure_mort_rate_mth(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))) * (((1.0) - (call_pure_lapse_rate_mth(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))) * (((1.0) - (call_pure_term_end_lapse_rate(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))

cdef inline double phase_pols_if_at_BEF_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_pols_if_at_BEF_NB) + (cached_pols_new_biz(b, nd, s, t)))

cdef inline double conditional_pols_if_at_BEF_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_pols_if_at_BEF_DECR:
        s.v_pols_if_at_BEF_DECR = phase_pols_if_at_BEF_DECR(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_pols_if_at_BEF_DECR = True
    return s.v_pols_if_at_BEF_DECR

cdef inline double phase_pols_if(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return conditional_pols_if_at_BEF_DECR(b, nd, s, t + (0))

cdef inline double phase_expenses(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_acq = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_acq = (((((0.06) * (s.k_premium_pp))) + (200.0)) if ((cached_duration_mth(b, nd, s, t)) == (<i64>0)) else 0.0)
    return ((((l_acq) + (((5.0) * (cached_inflation_factor(b, nd, s, t)))))) * (s.v_pols_if))

cdef inline double phase_inv_amt_basis_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    if ((t) > (lazy_constant_t_entry(b, nd, s, 0))):
        return h_inv_amt_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    if ((cached_duration_mth(b, nd, s, t)) == (<i64>0)):
        return s.k_premium_pp
    return s.k_inv_amt_pp_init

cdef inline double conditional_inv_amt_basis_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_inv_amt_basis_pp:
        s.v_inv_amt_basis_pp = phase_inv_amt_basis_pp(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_inv_amt_basis_pp = True
    return s.v_inv_amt_basis_pp

cdef inline double phase_inv_amt_pp_at_BEF_ROLL(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((conditional_inv_amt_basis_pp(b, nd, s, t + (0))) * (((1.0) + (cached_credit_rate_term(b, nd, s, t)))))

cdef inline double conditional_inv_amt_pp_at_BEF_ROLL(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_inv_amt_pp_at_BEF_ROLL:
        s.v_inv_amt_pp_at_BEF_ROLL = phase_inv_amt_pp_at_BEF_ROLL(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_inv_amt_pp_at_BEF_ROLL = True
    return s.v_inv_amt_pp_at_BEF_ROLL

cdef inline double phase_roll_to_acct_pp_HOLDING(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_term_end(b, nd, s, t))):
        return 0.0
    return ((conditional_inv_amt_pp_at_BEF_ROLL(b, nd, s, t + (0))) * (call_keyed_roll_share(b, nd, s, t, <i64>2)))

cdef inline double conditional_roll_to_acct_pp_HOLDING(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_roll_to_acct_pp_HOLDING:
        s.v_roll_to_acct_pp_HOLDING = phase_roll_to_acct_pp_HOLDING(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_roll_to_acct_pp_HOLDING = True
    return s.v_roll_to_acct_pp_HOLDING

cdef inline double phase_holding_acct_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_growth = 0
    cdef double l_opening = 0
    cdef double l_prior = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_prior = (h_holding_acct_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (lazy_constant_t_entry(b, nd, s, 0))) else s.k_holding_acct_pp_init)
    l_opening = ((l_prior) + (conditional_roll_to_acct_pp_HOLDING(b, nd, s, t + (0))))
    l_growth = ((1.0) + (s.k_acct_rate))
    if ((l_growth) < (0.0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 7
        return 0
    return ((l_opening) * (pow_d_(&s.err, l_growth, 0.08333333333333333)))

cdef inline double conditional_holding_acct_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_holding_acct_pp_at_BEF_WD:
        s.v_holding_acct_pp_at_BEF_WD = phase_holding_acct_pp_at_BEF_WD(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_holding_acct_pp_at_BEF_WD = True
    return s.v_holding_acct_pp_at_BEF_WD

cdef inline double phase_roll_to_acct_pp_FIXED(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_term_end(b, nd, s, t))):
        return 0.0
    return ((conditional_inv_amt_pp_at_BEF_ROLL(b, nd, s, t + (0))) * (call_keyed_roll_share(b, nd, s, t, <i64>1)))

cdef inline double conditional_roll_to_acct_pp_FIXED(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_roll_to_acct_pp_FIXED:
        s.v_roll_to_acct_pp_FIXED = phase_roll_to_acct_pp_FIXED(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_roll_to_acct_pp_FIXED = True
    return s.v_roll_to_acct_pp_FIXED

cdef inline double phase_fixed_acct_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_growth = 0
    cdef double l_opening = 0
    cdef double l_prior = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_prior = (h_fixed_acct_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (lazy_constant_t_entry(b, nd, s, 0))) else s.k_fixed_acct_pp_init)
    l_opening = ((l_prior) + (conditional_roll_to_acct_pp_FIXED(b, nd, s, t + (0))))
    l_growth = ((1.0) + (s.k_acct_rate))
    if ((l_growth) < (0.0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 8
        return 0
    return ((l_opening) * (pow_d_(&s.err, l_growth, 0.08333333333333333)))

cdef inline double conditional_fixed_acct_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_fixed_acct_pp_at_BEF_WD:
        s.v_fixed_acct_pp_at_BEF_WD = phase_fixed_acct_pp_at_BEF_WD(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_fixed_acct_pp_at_BEF_WD = True
    return s.v_fixed_acct_pp_at_BEF_WD

cdef inline double phase_inv_amt_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_rolled = 0
    l_rolled = ((conditional_inv_amt_basis_pp(b, nd, s, t + (0))) * (((1.0) + (cached_credit_rate_term(b, nd, s, t)))))
    return (((l_rolled) * (call_keyed_roll_share(b, nd, s, t, <i64>0))) if cached_is_term_end(b, nd, s, t) else l_rolled)

cdef inline double conditional_inv_amt_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_inv_amt_pp_at_BEF_WD:
        s.v_inv_amt_pp_at_BEF_WD = phase_inv_amt_pp_at_BEF_WD(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_inv_amt_pp_at_BEF_WD = True
    return s.v_inv_amt_pp_at_BEF_WD

cdef inline double phase_interim_value_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((conditional_inv_amt_pp_at_BEF_WD(b, nd, s, t + (0))) * (cached_iv_ratio(b, nd, s, t)))

cdef inline double conditional_interim_value_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_interim_value_pp_at_BEF_WD:
        s.v_interim_value_pp_at_BEF_WD = phase_interim_value_pp_at_BEF_WD(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_interim_value_pp_at_BEF_WD = True
    return s.v_interim_value_pp_at_BEF_WD

cdef inline double phase_av_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((conditional_interim_value_pp_at_BEF_WD(b, nd, s, t + (0))) + (conditional_fixed_acct_pp_at_BEF_WD(b, nd, s, t + (0))))) + (conditional_holding_acct_pp_at_BEF_WD(b, nd, s, t + (0))))

cdef inline double phase_free_wd_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_cy = 0
    cdef i64 l_m = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_cy = cached_duration_eom(b, nd, s, t)
    if ((l_cy) < (<i64>1)):
        return s.k_premium_pp
    l_m = (<i64>(<u64>((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>(l_cy)))) - <u64>(<i64>1)))) - <u64>(lazy_constant_duration_mth_init(b, nd, s, 0))))
    if ((l_m) < (lazy_constant_t_entry(b, nd, s, 0))):
        return s.k_av_pp_prev_anniv_init
    return h_av_pp_at_BEF_WD(s, l_m, t + (0))

cdef inline double conditional_free_wd_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_free_wd_base:
        s.v_free_wd_base = phase_free_wd_base(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_free_wd_base = True
    return s.v_free_wd_base

cdef inline double phase_free_wd_allow(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    if ((cached_duration_eom(b, nd, s, t)) < (<i64>1)):
        return 0.0
    return ((0.1) * (conditional_free_wd_base(b, nd, s, t + (0))))

cdef inline double conditional_free_wd_allow(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_free_wd_allow:
        s.v_free_wd_allow = phase_free_wd_allow(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_free_wd_allow = True
    return s.v_free_wd_allow

cdef inline double phase_wd_behavioral_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_allowance = 0
    cdef double l_asked = 0
    if (not (cached_is_anniv(b, nd, s, t))):
        return 0.0
    l_asked = ((s.k_wd_rate_ann) * (s.v_av_pp_at_BEF_WD))
    l_allowance = conditional_free_wd_allow(b, nd, s, t + (0))
    return min_d(l_asked, l_allowance)

cdef inline double conditional_wd_behavioral_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_wd_behavioral_pp:
        s.v_wd_behavioral_pp = phase_wd_behavioral_pp(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_wd_behavioral_pp = True
    return s.v_wd_behavioral_pp

cdef inline double phase_wd_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_total = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_total = ((cached_wd_scheduled_pp(b, nd, s, t)) + (conditional_wd_behavioral_pp(b, nd, s, t + (0))))
    return min_d(l_total, max_d(0.0, s.v_av_pp_at_BEF_WD))

cdef inline double conditional_wd_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_wd_pp:
        s.v_wd_pp = phase_wd_pp(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_wd_pp = True
    return s.v_wd_pp

cdef inline double phase_free_wd_avail(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    if cached_is_anniv(b, nd, s, t):
        return conditional_free_wd_allow(b, nd, s, t + (0))
    if ((t) > (lazy_constant_t_entry(b, nd, s, 0))):
        return ((h_free_wd_avail(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) - (h_wd_free_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))
    return s.k_free_wd_remain_init

cdef inline double phase_wd_excess_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0, ((conditional_wd_pp(b, nd, s, t + (0))) - (s.v_free_wd_avail)))

cdef inline double phase_wd_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((cached_surr_charge_rate(b, nd, s, t)) * (s.v_wd_excess_pp))

cdef inline double conditional_wd_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_wd_charge_pp:
        s.v_wd_charge_pp = phase_wd_charge_pp(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_wd_charge_pp = True
    return s.v_wd_charge_pp

cdef inline double phase_wd_payment_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((conditional_wd_pp(b, nd, s, t + (0))) - (conditional_wd_charge_pp(b, nd, s, t + (0))))

cdef inline double phase_wd_bucket_value_pp_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0, conditional_holding_acct_pp_at_BEF_WD(b, nd, s, t + (0)))

cdef inline double phase_wd_bucket_value_pp_0(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0, conditional_interim_value_pp_at_BEF_WD(b, nd, s, t + (0)))

cdef inline double phase_wd_bucket_value_pp_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0, conditional_fixed_acct_pp_at_BEF_WD(b, nd, s, t + (0)))

cdef inline double phase_wd_alloc_pp_FIXED(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_added = 0
    cdef double l_comp = 0
    cdef double l_total = 0
    cdef double l_x = 0
    if ((conditional_wd_pp(b, nd, s, t + (0))) <= (0.0)):
        return 0.0
    l_total = 0.0
    l_comp = 0.0
    l_x = s.v_wd_bucket_value_pp_0
    l_added = ((l_total) + (l_x))
    if ((fabs(l_total)) >= (fabs(l_x))):
        l_comp = ((l_comp) + (((((l_total) - (l_added))) + (l_x))))
    else:
        l_comp = ((l_comp) + (((((l_x) - (l_added))) + (l_total))))
    l_total = l_added
    l_x = s.v_wd_bucket_value_pp_1
    l_added = ((l_total) + (l_x))
    if ((fabs(l_total)) >= (fabs(l_x))):
        l_comp = ((l_comp) + (((((l_total) - (l_added))) + (l_x))))
    else:
        l_comp = ((l_comp) + (((((l_x) - (l_added))) + (l_total))))
    l_total = l_added
    l_x = s.v_wd_bucket_value_pp_2
    l_added = ((l_total) + (l_x))
    if ((fabs(l_total)) >= (fabs(l_x))):
        l_comp = ((l_comp) + (((((l_total) - (l_added))) + (l_x))))
    else:
        l_comp = ((l_comp) + (((((l_x) - (l_added))) + (l_total))))
    l_total = l_added
    if (((l_comp) != (0.0)) and ((fabs(l_comp)) <= (1.7976931348623157e+308))):
        l_total = ((l_total) + (l_comp))
    if ((l_total) <= (0.0)):
        return 0.0
    return divc_d_(&s.err, ((conditional_wd_pp(b, nd, s, t + (0))) * (s.v_wd_bucket_value_pp_1)), l_total)

cdef inline double phase_fixed_acct_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_growth = 0
    cdef double l_opening = 0
    cdef double l_prior = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_prior = (h_fixed_acct_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (lazy_constant_t_entry(b, nd, s, 0))) else s.k_fixed_acct_pp_init)
    l_opening = ((l_prior) + (conditional_roll_to_acct_pp_FIXED(b, nd, s, t + (0))))
    l_growth = ((1.0) + (s.k_acct_rate))
    if ((l_growth) < (0.0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 9
        return 0
    return ((((l_opening) * (pow_d_(&s.err, l_growth, 0.08333333333333333)))) - (s.v_wd_alloc_pp_FIXED))

cdef inline double phase_wd_alloc_pp_OPTION(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_added = 0
    cdef double l_comp = 0
    cdef double l_total = 0
    cdef double l_x = 0
    if ((conditional_wd_pp(b, nd, s, t + (0))) <= (0.0)):
        return 0.0
    l_total = 0.0
    l_comp = 0.0
    l_x = s.v_wd_bucket_value_pp_0
    l_added = ((l_total) + (l_x))
    if ((fabs(l_total)) >= (fabs(l_x))):
        l_comp = ((l_comp) + (((((l_total) - (l_added))) + (l_x))))
    else:
        l_comp = ((l_comp) + (((((l_x) - (l_added))) + (l_total))))
    l_total = l_added
    l_x = s.v_wd_bucket_value_pp_1
    l_added = ((l_total) + (l_x))
    if ((fabs(l_total)) >= (fabs(l_x))):
        l_comp = ((l_comp) + (((((l_total) - (l_added))) + (l_x))))
    else:
        l_comp = ((l_comp) + (((((l_x) - (l_added))) + (l_total))))
    l_total = l_added
    l_x = s.v_wd_bucket_value_pp_2
    l_added = ((l_total) + (l_x))
    if ((fabs(l_total)) >= (fabs(l_x))):
        l_comp = ((l_comp) + (((((l_total) - (l_added))) + (l_x))))
    else:
        l_comp = ((l_comp) + (((((l_x) - (l_added))) + (l_total))))
    l_total = l_added
    if (((l_comp) != (0.0)) and ((fabs(l_comp)) <= (1.7976931348623157e+308))):
        l_total = ((l_total) + (l_comp))
    if ((l_total) <= (0.0)):
        return 0.0
    return divc_d_(&s.err, ((conditional_wd_pp(b, nd, s, t + (0))) * (s.v_wd_bucket_value_pp_0)), l_total)

cdef inline double phase_inv_amt_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_opening = 0
    cdef double l_rolled = 0
    cdef double l_value = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    if ((t) > (lazy_constant_t_entry(b, nd, s, 0))):
        l_opening = h_inv_amt_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        if ((cached_duration_mth(b, nd, s, t)) == (<i64>0)):
            l_opening = s.k_premium_pp
        else:
            l_opening = s.k_inv_amt_pp_init
    l_rolled = ((l_opening) * (((1.0) + (cached_credit_rate_term(b, nd, s, t)))))
    l_base = (((l_rolled) * (call_keyed_roll_share(b, nd, s, t, <i64>0))) if cached_is_term_end(b, nd, s, t) else l_rolled)
    l_value = conditional_interim_value_pp_at_BEF_WD(b, nd, s, t + (0))
    if ((l_value) <= (0.0)):
        return l_base
    return ((l_base) * (((1.0) - (divc_d_(&s.err, s.v_wd_alloc_pp_OPTION, l_value)))))

cdef inline double phase_interim_value_pp_at_AFT_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_inv_amt_pp) * (cached_iv_ratio(b, nd, s, t)))

cdef inline double conditional_interim_value_pp_at_AFT_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_interim_value_pp_at_AFT_WD:
        s.v_interim_value_pp_at_AFT_WD = phase_interim_value_pp_at_AFT_WD(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_interim_value_pp_at_AFT_WD = True
    return s.v_interim_value_pp_at_AFT_WD

cdef inline double phase_wd_alloc_pp_HOLDING(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_added = 0
    cdef double l_comp = 0
    cdef double l_total = 0
    cdef double l_x = 0
    if ((conditional_wd_pp(b, nd, s, t + (0))) <= (0.0)):
        return 0.0
    l_total = 0.0
    l_comp = 0.0
    l_x = s.v_wd_bucket_value_pp_0
    l_added = ((l_total) + (l_x))
    if ((fabs(l_total)) >= (fabs(l_x))):
        l_comp = ((l_comp) + (((((l_total) - (l_added))) + (l_x))))
    else:
        l_comp = ((l_comp) + (((((l_x) - (l_added))) + (l_total))))
    l_total = l_added
    l_x = s.v_wd_bucket_value_pp_1
    l_added = ((l_total) + (l_x))
    if ((fabs(l_total)) >= (fabs(l_x))):
        l_comp = ((l_comp) + (((((l_total) - (l_added))) + (l_x))))
    else:
        l_comp = ((l_comp) + (((((l_x) - (l_added))) + (l_total))))
    l_total = l_added
    l_x = s.v_wd_bucket_value_pp_2
    l_added = ((l_total) + (l_x))
    if ((fabs(l_total)) >= (fabs(l_x))):
        l_comp = ((l_comp) + (((((l_total) - (l_added))) + (l_x))))
    else:
        l_comp = ((l_comp) + (((((l_x) - (l_added))) + (l_total))))
    l_total = l_added
    if (((l_comp) != (0.0)) and ((fabs(l_comp)) <= (1.7976931348623157e+308))):
        l_total = ((l_total) + (l_comp))
    if ((l_total) <= (0.0)):
        return 0.0
    return divc_d_(&s.err, ((conditional_wd_pp(b, nd, s, t + (0))) * (s.v_wd_bucket_value_pp_2)), l_total)

cdef inline double phase_holding_acct_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_growth = 0
    cdef double l_opening = 0
    cdef double l_prior = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_prior = (h_holding_acct_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (lazy_constant_t_entry(b, nd, s, 0))) else s.k_holding_acct_pp_init)
    l_opening = ((l_prior) + (conditional_roll_to_acct_pp_HOLDING(b, nd, s, t + (0))))
    l_growth = ((1.0) + (s.k_acct_rate))
    if ((l_growth) < (0.0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 10
        return 0
    return ((((l_opening) * (pow_d_(&s.err, l_growth, 0.08333333333333333)))) - (s.v_wd_alloc_pp_HOLDING))

cdef inline double phase_av_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((conditional_interim_value_pp_at_AFT_WD(b, nd, s, t + (0))) + (s.v_fixed_acct_pp))) + (s.v_holding_acct_pp))

cdef inline double phase_pols_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return ((conditional_pols_if_at_BEF_DECR(b, nd, s, t + (0))) * (cached_mort_rate_mth(b, nd, s, t)))

cdef inline double conditional_pols_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_pols_death:
        s.v_pols_death = phase_pols_death(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_pols_death = True
    return s.v_pols_death

cdef inline double phase_pols_decr_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return conditional_pols_death(b, nd, s, t + (0))

cdef inline double phase_rop_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_prior = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    if ((t) > (lazy_constant_t_entry(b, nd, s, 0))):
        l_prior = h_rop_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        if ((cached_duration_mth(b, nd, s, t)) == (<i64>0)):
            l_prior = s.k_premium_pp
        else:
            l_prior = s.k_rop_pp_init
    l_base = s.v_av_pp_at_BEF_WD
    if (((l_base) <= (0.0)) or ((conditional_wd_pp(b, nd, s, t + (0))) <= (0.0))):
        return l_prior
    return ((l_prior) * (((1.0) - (divc_d_(&s.err, conditional_wd_pp(b, nd, s, t + (0)), l_base)))))

cdef inline double phase_death_ben_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_av = 0
    cdef double l_rop = 0
    if ((lazy_constant_age_at_entry(b, nd, s, 0)) <= (<i64>80)):
        l_av = s.v_av_pp
        l_rop = s.v_rop_pp
        return max_d(l_av, l_rop)
    return s.v_av_pp

cdef inline double conditional_death_ben_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_death_ben_pp:
        s.v_death_ben_pp = phase_death_ben_pp(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_death_ben_pp = True
    return s.v_death_ben_pp

cdef inline double phase_claim_pp_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return conditional_death_ben_pp(b, nd, s, t + (0))

cdef inline double phase_claims_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_claim_pp_DEATH) * (s.v_pols_decr_DEATH))

cdef inline double phase_wd_free_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_avail = 0
    cdef double l_wd = 0
    l_wd = conditional_wd_pp(b, nd, s, t + (0))
    l_avail = s.v_free_wd_avail
    return min_d(l_wd, l_avail)

cdef inline double phase_free_wd_remain(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_free_wd_avail) - (s.v_wd_free_pp))

cdef inline double phase_surr_excess_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0, ((s.v_av_pp) - (s.v_free_wd_remain)))

cdef inline double phase_surr_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((cached_surr_charge_rate(b, nd, s, t)) * (s.v_surr_excess_pp))

cdef inline double conditional_surr_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_surr_charge_pp:
        s.v_surr_charge_pp = phase_surr_charge_pp(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_surr_charge_pp = True
    return s.v_surr_charge_pp

cdef inline double phase_surr_value_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_av_pp) - (conditional_surr_charge_pp(b, nd, s, t + (0))))

cdef inline double phase_claim_pp_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_surr_value_pp

cdef inline double phase_pols_if_at_BEF_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_pols = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_pols = conditional_pols_if_at_BEF_DECR(b, nd, s, t + (0))
    l_pols = ((l_pols) * (((1.0) - (cached_mort_rate_mth(b, nd, s, t)))))
    return l_pols

cdef inline double conditional_pols_if_at_BEF_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_pols_if_at_BEF_LAPSE:
        s.v_pols_if_at_BEF_LAPSE = phase_pols_if_at_BEF_LAPSE(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_pols_if_at_BEF_LAPSE = True
    return s.v_pols_if_at_BEF_LAPSE

cdef inline double phase_pols_if_at_BEF_TERM_SURR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_pols = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_pols = conditional_pols_if_at_BEF_DECR(b, nd, s, t + (0))
    l_pols = ((l_pols) * (((1.0) - (cached_mort_rate_mth(b, nd, s, t)))))
    l_pols = ((l_pols) * (((1.0) - (cached_lapse_rate_mth(b, nd, s, t)))))
    return l_pols

cdef inline double conditional_pols_if_at_BEF_TERM_SURR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_pols_if_at_BEF_TERM_SURR:
        s.v_pols_if_at_BEF_TERM_SURR = phase_pols_if_at_BEF_TERM_SURR(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_pols_if_at_BEF_TERM_SURR = True
    return s.v_pols_if_at_BEF_TERM_SURR

cdef inline double phase_pols_lapse_term(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return ((conditional_pols_if_at_BEF_TERM_SURR(b, nd, s, t + (0))) * (cached_term_end_lapse_rate(b, nd, s, t)))

cdef inline double conditional_pols_lapse_term(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_pols_lapse_term:
        s.v_pols_lapse_term = phase_pols_lapse_term(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_pols_lapse_term = True
    return s.v_pols_lapse_term

cdef inline double phase_pols_lapse(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return ((((conditional_pols_if_at_BEF_LAPSE(b, nd, s, t + (0))) * (cached_lapse_rate_mth(b, nd, s, t)))) + (conditional_pols_lapse_term(b, nd, s, t + (0))))

cdef inline double conditional_pols_lapse(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_pols_lapse:
        s.v_pols_lapse = phase_pols_lapse(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_pols_lapse = True
    return s.v_pols_lapse

cdef inline double phase_pols_decr_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return conditional_pols_lapse(b, nd, s, t + (0))

cdef inline double phase_claims_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_claim_pp_LAPSE) * (s.v_pols_decr_LAPSE))

cdef inline double phase_pols_if_at_AFT_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_pols = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_pols = conditional_pols_if_at_BEF_DECR(b, nd, s, t + (0))
    l_pols = ((l_pols) * (((1.0) - (cached_mort_rate_mth(b, nd, s, t)))))
    l_pols = ((l_pols) * (((1.0) - (cached_lapse_rate_mth(b, nd, s, t)))))
    return ((l_pols) * (((1.0) - (cached_term_end_lapse_rate(b, nd, s, t)))))

cdef inline double conditional_pols_if_at_AFT_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_pols_if_at_AFT_DECR:
        s.v_pols_if_at_AFT_DECR = phase_pols_if_at_AFT_DECR(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_pols_if_at_AFT_DECR = True
    return s.v_pols_if_at_AFT_DECR

cdef inline double phase_pols_maturity(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((cached_duration_mth(b, nd, s, t)) != ((<i64>(<u64>(lazy_constant_maturity_mth(b, nd, s, 0)) - <u64>(<i64>1))))):
        return 0.0
    return conditional_pols_if_at_AFT_DECR(b, nd, s, t + (0))

cdef inline double conditional_pols_maturity(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_pols_maturity:
        s.v_pols_maturity = phase_pols_maturity(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_pols_maturity = True
    return s.v_pols_maturity

cdef inline double phase_pols_decr_MATURITY(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return conditional_pols_maturity(b, nd, s, t + (0))

cdef inline double phase_claim_pp_MATURITY(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_av_pp

cdef inline double phase_claims_MATURITY(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_claim_pp_MATURITY) * (s.v_pols_decr_MATURITY))

cdef inline double phase_claims_ALL(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((s.v_claims_DEATH) + (s.v_claims_LAPSE))) + (s.v_claims_MATURITY))

cdef inline double phase_withdrawals(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_wd_payment_pp) * (s.v_pols_if))

cdef inline double phase_net_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((((((cached_premiums(b, nd, s, t)) - (s.v_withdrawals))) - (s.v_claims_ALL))) - (s.v_expenses))) - (cached_premium_taxes(b, nd, s, t)))

cdef inline double phase_premiums(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.k_premium_pp) * (cached_pols_new_biz(b, nd, s, t)))

cdef inline double phase_premium_taxes(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((0.0) * (cached_premiums(b, nd, s, t)))

cdef inline double call_pure_surr_charge_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return call_keyed_surr_charge_rate_at(b, nd, s, t, cached_duration_eom(b, nd, s, t))

cdef inline double cached_surr_charge_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_surr_charge_rate != t:
        s.value_surr_charge_rate = call_pure_surr_charge_rate(b, nd, s, t)
        s.time_surr_charge_rate = t
    return s.value_surr_charge_rate

cdef inline double call_pure_declared_cap_solved(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_k = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_k = (<i64>(<u64>(cached_term_start_month(b, nd, s, t)) - <u64>(lazy_constant_duration_mth_init(b, nd, s, 0))))
    return call_pure_cap_solved_at_start(b, nd, s, max_i(l_k, lazy_constant_t_entry(b, nd, s, 0)))

cdef inline double cached_declared_cap_solved(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_declared_cap_solved != t:
        s.value_declared_cap_solved = call_pure_declared_cap_solved(b, nd, s, t)
        s.time_declared_cap_solved = t
    return s.value_declared_cap_solved

cdef inline double call_pure_edge_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_floor = 0
    cdef double l_rate = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_floor = call_keyed_guar_min_rate(b, nd, s, t, <i64>6)
    l_rate = s.k_declared_edge
    return max_d(l_floor, l_rate)

cdef inline double cached_edge_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_edge_rate != t:
        s.value_edge_rate = call_pure_edge_rate(b, nd, s, t)
        s.time_edge_rate = t
    return s.value_edge_rate

cdef inline double call_pure_deriv_proxy_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    if s.k_is_iv_legacy:
        return 0.0
    return cached_opt_portfolio_at_CURRENT(b, nd, s, t)

cdef inline double cached_deriv_proxy_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_deriv_proxy_factor != t:
        s.value_deriv_proxy_factor = call_pure_deriv_proxy_factor(b, nd, s, t)
        s.time_deriv_proxy_factor = t
    return s.value_deriv_proxy_factor

cdef inline double call_pure_cap_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_cap = 0
    cdef double l_floor = 0
    cdef double l_solved = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    if s.k_is_uncapped:
        return b.v_cap_uncapped
    if (s.k_nge_reset and ((cached_term_start_month(b, nd, s, t)) > (<i64>0))):
        if (((<i64>(<u64>(cached_term_start_month(b, nd, s, t)) - <u64>(lazy_constant_duration_mth_init(b, nd, s, 0))))) < (lazy_constant_t_entry(b, nd, s, 0))):
            return s.k_cap_rate_init
        l_floor = call_keyed_guar_min_rate(b, nd, s, t, <i64>4)
        l_solved = cached_declared_cap_solved(b, nd, s, t)
        return max_d(l_floor, l_solved)
    l_floor = call_keyed_guar_min_rate(b, nd, s, t, <i64>4)
    l_cap = s.k_declared_cap
    return max_d(l_floor, l_cap)

cdef inline double cached_cap_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_cap_rate != t:
        s.value_cap_rate = call_pure_cap_rate(b, nd, s, t)
        s.time_cap_rate = t
    return s.value_cap_rate

cdef inline i64 call_pure_policy_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(cached_duration_eom(b, nd, s, t)) + <u64>(<i64>1)))

cdef inline i64 cached_policy_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_policy_year != t:
        s.value_policy_year = call_pure_policy_year(b, nd, s, t)
        s.time_policy_year = t
    return s.value_policy_year

cdef inline double call_pure_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_b = 0
    cdef i64 l_e = 0
    cdef double l_p = 0
    l_b = 1.025
    l_e = floordiv_i_(&s.err, t, <i64>12)
    if ((((<double>(l_e))) != (0.0)) and ((l_b) != (0.0)) and ((fabs(l_b)) <= (1.7976931348623157e+308)) and (((<double>(abs_i(l_e)))) <= (1.7976931348623157e+308)) and (not (((((0.01) < (fabs(l_b))) and ((fabs(l_b)) < (100.0))) and (((<double>(abs_i(l_e)))) < (150.0))))) and (((((<double>(l_e))) * (log(fabs(l_b))))) > (709.7827128933845))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 11
        return 0
    l_p = pow_d_(&s.err, l_b, (<double>(l_e)))
    if (((fabs(l_p)) > (1.7976931348623157e+308)) and ((fabs(l_b)) <= (1.7976931348623157e+308)) and (((<double>(abs_i(l_e)))) <= (1.7976931348623157e+308))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 11
        return 0
    return l_p

cdef inline double cached_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_inflation_factor != t:
        s.value_inflation_factor = call_pure_inflation_factor(b, nd, s, t)
        s.time_inflation_factor = t
    return s.value_inflation_factor

cdef inline bint call_pure_is_anniv(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return False
    return ((mod_i_(&s.err, (<i64>(<u64>(cached_duration_mth(b, nd, s, t)) + <u64>(<i64>1))), <i64>12)) == (<i64>0))

cdef inline bint cached_is_anniv(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_is_anniv != t:
        s.value_is_anniv = call_pure_is_anniv(b, nd, s, t)
        s.time_is_anniv = t
    return s.value_is_anniv

cdef inline double call_pure_mort_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_rate = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_rate = call_keyed_mort_rate_base_at(b, nd, s, t, cached_age(b, nd, s, t))
    return min_d(((l_rate) * (1.0)), 1.0)

cdef inline double cached_mort_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate != t:
        s.value_mort_rate = call_pure_mort_rate(b, nd, s, t)
        s.time_mort_rate = t
    return s.value_mort_rate

cdef inline double call_pure_index_perf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return ((divc_d_(&s.err, cached_index_level(b, nd, s, t), cached_index_at_term_start(b, nd, s, t))) - (1.0))

cdef inline double cached_index_perf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_index_perf != t:
        s.value_index_perf = call_pure_index_perf(b, nd, s, t)
        s.time_index_perf = t
    return s.value_index_perf

cdef inline double call_pure_market_state_DIV_YIELD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_s = 0
    l_s = s.k_scenario_number
    if (((t) < (b.v_scenario_first_mths[1 * ix_(&s.err, l_s, 14)])) or ((t) > (b.v_scenario_last_mth))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 12
        return 0
    return b.v_div_yield_array[1 * ix_(&s.err, l_s, 14) + 1 * 14 * ix_(&s.err, t, 1203)]

cdef inline double cached_market_state_DIV_YIELD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_market_state_DIV_YIELD != t:
        s.value_market_state_DIV_YIELD = call_pure_market_state_DIV_YIELD(b, nd, s, t)
        s.time_market_state_DIV_YIELD = t
    return s.value_market_state_DIV_YIELD

cdef inline double call_pure_div_yield_at_term_start(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_k = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_k = (<i64>(<u64>(cached_term_start_month(b, nd, s, t)) - <u64>(lazy_constant_duration_mth_init(b, nd, s, 0))))
    if ((l_k) < (lazy_constant_t_entry(b, nd, s, 0))):
        return s.k_div_yield_at_term_start_init
    return call_pure_market_state_DIV_YIELD(b, nd, s, l_k)

cdef inline double cached_div_yield_at_term_start(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_div_yield_at_term_start != t:
        s.value_div_yield_at_term_start = call_pure_div_yield_at_term_start(b, nd, s, t)
        s.time_div_yield_at_term_start = t
    return s.value_div_yield_at_term_start

cdef inline double call_pure_tau(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return (((<double>((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>(lazy_constant_term_years(b, nd, s, 0))))) - <u64>(cached_term_elapsed_mth(b, nd, s, t))))))) / (12.0))

cdef inline double cached_tau(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_tau != t:
        s.value_tau = call_pure_tau(b, nd, s, t)
        s.time_tau = t
    return s.value_tau

cdef inline double call_pure_index_at_term_start(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_k = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_k = (<i64>(<u64>(cached_term_start_month(b, nd, s, t)) - <u64>(lazy_constant_duration_mth_init(b, nd, s, 0))))
    if ((l_k) < (lazy_constant_t_entry(b, nd, s, 0))):
        return s.k_index_at_term_start_init
    return call_pure_market_state_INDEX_LEVEL(b, nd, s, l_k)

cdef inline double cached_index_at_term_start(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_index_at_term_start != t:
        s.value_index_at_term_start = call_pure_index_at_term_start(b, nd, s, t)
        s.time_index_at_term_start = t
    return s.value_index_at_term_start

cdef inline double call_pure_mvr(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return call_pure_market_state_MVR(b, nd, s, (<i64>(<u64>(t) + <u64>(<i64>1))))

cdef inline double cached_mvr(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mvr != t:
        s.value_mvr = call_pure_mvr(b, nd, s, t)
        s.time_mvr = t
    return s.value_mvr

cdef inline double call_pure_budget_amort_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    if ((cached_tau(b, nd, s, t)) <= (0.0)):
        return 0.0
    if s.k_is_straight_line:
        return divc_d_(&s.err, ((cached_opt_budget(b, nd, s, t)) * (cached_tau(b, nd, s, t))), (<double>(lazy_constant_term_years(b, nd, s, 0))))
    else:
        if s.k_is_updated_expiry:
            return cached_opt_portfolio_at_UPDATED_EXPIRY(b, nd, s, t)
        else:
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 13
            return 0

cdef inline double cached_budget_amort_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_budget_amort_factor != t:
        s.value_budget_amort_factor = call_pure_budget_amort_factor(b, nd, s, t)
        s.time_budget_amort_factor = t
    return s.value_budget_amort_factor

cdef inline double call_pure_opt_portfolio_at_CURRENT(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_added = 0
    cdef double l_comp = 0
    cdef i64 l_i = 0
    cdef double l_total = 0
    cdef double l_x = 0
    l_total = 0.0
    l_comp = 0.0
    for l_i in range(<i64>0, lazy_constant_opt_leg_count(b, nd, s, 0), 1):
        l_x = call_pure_opt_component_at_any_CURRENT(b, nd, s, t, call_keyed_opt_leg(b, nd, s, t, l_i))
        l_added = ((l_total) + (l_x))
        if ((fabs(l_total)) >= (fabs(l_x))):
            l_comp = ((l_comp) + (((((l_total) - (l_added))) + (l_x))))
        else:
            l_comp = ((l_comp) + (((((l_x) - (l_added))) + (l_total))))
        l_total = l_added
    if (((l_comp) != (0.0)) and ((fabs(l_comp)) <= (1.7976931348623157e+308))):
        l_total = ((l_total) + (l_comp))
    return l_total

cdef inline double cached_opt_portfolio_at_CURRENT(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_opt_portfolio_at_CURRENT != t:
        s.value_opt_portfolio_at_CURRENT = call_pure_opt_portfolio_at_CURRENT(b, nd, s, t)
        s.time_opt_portfolio_at_CURRENT = t
    return s.value_opt_portfolio_at_CURRENT

cdef inline double call_pure_lapse_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return min_d(0.5, ((((cached_lapse_rate_base(b, nd, s, t)) * (cached_lapse_rate_sc_mult(b, nd, s, t)))) * (cached_lapse_iv_mult(b, nd, s, t))))

cdef inline double cached_lapse_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_lapse_rate != t:
        s.value_lapse_rate = call_pure_lapse_rate(b, nd, s, t)
        s.time_lapse_rate = t
    return s.value_lapse_rate

cdef inline i64 call_pure_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(lazy_constant_duration_mth_init(b, nd, s, 0)) + <u64>(t)))

cdef inline i64 cached_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_duration_mth != t:
        s.value_duration_mth = call_pure_duration_mth(b, nd, s, t)
        s.time_duration_mth = t
    return s.value_duration_mth

cdef inline double call_pure_fixed_proxy_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_b = 0
    cdef double l_e = 0
    cdef double l_p = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    if s.k_is_iv_portfolio:
        return ((((1.0) - (cached_budget_amort_factor(b, nd, s, t)))) * (cached_mva_factor(b, nd, s, t)))
    else:
        if s.k_is_iv_notional:
            l_b = ((((1.0) + (cached_risk_free(b, nd, s, t)))) + (0.01))
            l_e = (-(cached_tau(b, nd, s, t)))
            if (((l_e) != (0.0)) and ((l_b) == (0.0))):
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 14
                return 0
            if (((l_b) < (0.0)) and ((mod_i_(&s.err, (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>(lazy_constant_term_years(b, nd, s, 0))))) - <u64>(cached_term_elapsed_mth(b, nd, s, t)))), <i64>12)) != (<i64>0))):
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 14
                return 0
            if (((l_e) != (0.0)) and ((l_b) != (0.0)) and ((fabs(l_b)) <= (1.7976931348623157e+308)) and ((fabs(l_e)) <= (1.7976931348623157e+308)) and (not (((((0.01) < (fabs(l_b))) and ((fabs(l_b)) < (100.0))) and ((fabs(l_e)) < (150.0))))) and ((((l_e) * (log(fabs(l_b))))) > (709.7827128933845))):
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 14
                return 0
            l_p = pow_d_(&s.err, l_b, l_e)
            if (((fabs(l_p)) > (1.7976931348623157e+308)) and ((fabs(l_b)) <= (1.7976931348623157e+308)) and ((fabs(l_e)) <= (1.7976931348623157e+308))):
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 14
                return 0
            return l_p
        else:
            if s.k_is_iv_delta:
                return ((1.0) - (cached_budget_amort_factor(b, nd, s, t)))
            else:
                if s.k_is_iv_legacy:
                    return 0.0
                else:
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 14
                    return 0

cdef inline double cached_fixed_proxy_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_fixed_proxy_factor != t:
        s.value_fixed_proxy_factor = call_pure_fixed_proxy_factor(b, nd, s, t)
        s.time_fixed_proxy_factor = t
    return s.value_fixed_proxy_factor

cdef inline double call_pure_risk_free(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return call_pure_market_state_RISK_FREE(b, nd, s, (<i64>(<u64>(t) + <u64>(<i64>1))))

cdef inline double cached_risk_free(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_risk_free != t:
        s.value_risk_free = call_pure_risk_free(b, nd, s, t)
        s.time_risk_free = t
    return s.value_risk_free

cdef inline double call_pure_impl_vol_at_term_start(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_k = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_k = (<i64>(<u64>(cached_term_start_month(b, nd, s, t)) - <u64>(lazy_constant_duration_mth_init(b, nd, s, 0))))
    if ((l_k) < (lazy_constant_t_entry(b, nd, s, 0))):
        return s.k_impl_vol_at_term_start_init
    return call_pure_market_state_IMPL_VOL(b, nd, s, l_k)

cdef inline double cached_impl_vol_at_term_start(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_impl_vol_at_term_start != t:
        s.value_impl_vol_at_term_start = call_pure_impl_vol_at_term_start(b, nd, s, t)
        s.time_impl_vol_at_term_start = t
    return s.value_impl_vol_at_term_start

cdef inline double call_pure_credit_rate_accrued(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return cached_credit_rate_by_PRORATED(b, nd, s, t)

cdef inline double cached_credit_rate_accrued(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_credit_rate_accrued != t:
        s.value_credit_rate_accrued = call_pure_credit_rate_accrued(b, nd, s, t)
        s.time_credit_rate_accrued = t
    return s.value_credit_rate_accrued

cdef inline double call_pure_market_state_MVR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_s = 0
    l_s = s.k_scenario_number
    if (((t) < (b.v_scenario_first_mths[1 * ix_(&s.err, l_s, 14)])) or ((t) > (b.v_scenario_last_mth))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 15
        return 0
    return b.v_mvr_array[1 * ix_(&s.err, l_s, 14) + 1 * 14 * ix_(&s.err, t, 1203)]

cdef inline double cached_market_state_MVR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_market_state_MVR != t:
        s.value_market_state_MVR = call_pure_market_state_MVR(b, nd, s, t)
        s.time_market_state_MVR = t
    return s.value_market_state_MVR

cdef inline double call_pure_market_state_INDEX_LEVEL(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_s = 0
    l_s = s.k_scenario_number
    if (((t) < (b.v_scenario_first_mths[1 * ix_(&s.err, l_s, 14)])) or ((t) > (b.v_scenario_last_mth))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 16
        return 0
    return b.v_index_level_array[1 * ix_(&s.err, l_s, 14) + 1 * 14 * ix_(&s.err, t, 1203)]

cdef inline double cached_market_state_INDEX_LEVEL(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_market_state_INDEX_LEVEL != t:
        s.value_market_state_INDEX_LEVEL = call_pure_market_state_INDEX_LEVEL(b, nd, s, t)
        s.time_market_state_INDEX_LEVEL = t
    return s.value_market_state_INDEX_LEVEL

cdef inline double call_pure_premiums(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.k_premium_pp) * (cached_pols_new_biz(b, nd, s, t)))

cdef inline double cached_premiums(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_premiums != t:
        s.value_premiums = call_pure_premiums(b, nd, s, t)
        s.time_premiums = t
    return s.value_premiums

cdef inline double call_pure_credit_rate_term(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (cached_credit_rate_by_TERM_END(b, nd, s, t) if cached_is_term_end(b, nd, s, t) else 0.0)

cdef inline double cached_credit_rate_term(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_credit_rate_term != t:
        s.value_credit_rate_term = call_pure_credit_rate_term(b, nd, s, t)
        s.time_credit_rate_term = t
    return s.value_credit_rate_term

cdef inline double call_pure_step_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_floor = 0
    cdef double l_rate = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_floor = call_keyed_guar_min_rate(b, nd, s, t, <i64>5)
    l_rate = s.k_declared_step
    return max_d(l_floor, l_rate)

cdef inline double cached_step_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_step_rate != t:
        s.value_step_rate = call_pure_step_rate(b, nd, s, t)
        s.time_step_rate = t
    return s.value_step_rate

cdef inline i64 call_pure_duration_eom(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, (<i64>(<u64>(cached_duration_mth(b, nd, s, t)) + <u64>(<i64>1))), <i64>12)

cdef inline i64 cached_duration_eom(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_duration_eom != t:
        s.value_duration_eom = call_pure_duration_eom(b, nd, s, t)
        s.time_duration_eom = t
    return s.value_duration_eom

cdef inline double call_pure_cap_calc_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    if (not (s.k_is_iv_notional)):
        return 0.0
    return divc_d_(&s.err, ((0.001) * (cached_tau(b, nd, s, t))), (<double>(lazy_constant_term_years(b, nd, s, 0))))

cdef inline double cached_cap_calc_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_cap_calc_factor != t:
        s.value_cap_calc_factor = call_pure_cap_calc_factor(b, nd, s, t)
        s.time_cap_calc_factor = t
    return s.value_cap_calc_factor

cdef inline i64 call_pure_term_elapsed_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(mod_i_(&s.err, cached_duration_mth(b, nd, s, t), (<i64>(<u64>(<i64>12) * <u64>(lazy_constant_term_years(b, nd, s, 0)))))) + <u64>(<i64>1)))

cdef inline i64 cached_term_elapsed_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_term_elapsed_mth != t:
        s.value_term_elapsed_mth = call_pure_term_elapsed_mth(b, nd, s, t)
        s.time_term_elapsed_mth = t
    return s.value_term_elapsed_mth

cdef inline double call_pure_credit_rate_by_PRORATED(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_accrual = 0
    cdef double l_buff = 0
    cdef double l_cap = 0
    cdef double l_edge = 0
    cdef double l_perf = 0
    l_accrual = ((1.0) - (divc_d_(&s.err, cached_tau(b, nd, s, t), (<double>(lazy_constant_term_years(b, nd, s, 0))))))
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_perf = cached_index_perf(b, nd, s, t)
    l_buff = ((s.k_buffer) * (l_accrual))
    if s.k_is_cap_crediting:
        l_cap = cached_cap_rate(b, nd, s, t)
        l_cap = (l_cap if s.k_is_uncapped else ((l_cap) * (l_accrual)))
        return (min_d(((s.k_participation) * (l_perf)), l_cap) if ((l_perf) >= (0.0)) else min_d(0.0, ((l_perf) + (l_buff))))
    else:
        if s.k_is_step_crediting:
            return (((cached_step_rate(b, nd, s, t)) * (l_accrual)) if ((l_perf) >= (0.0)) else min_d(0.0, ((l_perf) + (l_buff))))
        else:
            if s.k_is_edge_crediting:
                l_edge = ((cached_edge_rate(b, nd, s, t)) * (l_accrual))
                return (l_edge if ((l_perf) >= ((-(l_buff)))) else ((l_perf) + (l_buff)))
            else:
                if s.k_is_floor_crediting:
                    l_cap = cached_cap_rate(b, nd, s, t)
                    l_cap = (l_cap if s.k_is_uncapped else ((l_cap) * (l_accrual)))
                    return min_d(max_d(l_perf, (((-(s.k_floor_rate))) * (l_accrual))), l_cap)
                else:
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 17
                    return 0

cdef inline double cached_credit_rate_by_PRORATED(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_credit_rate_by_PRORATED != t:
        s.value_credit_rate_by_PRORATED = call_pure_credit_rate_by_PRORATED(b, nd, s, t)
        s.time_credit_rate_by_PRORATED = t
    return s.value_credit_rate_by_PRORATED

cdef inline double call_pure_trading_cost_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    if ((not (s.k_is_iv_portfolio)) or ((cached_tau(b, nd, s, t)) <= (0.0))):
        return 0.0
    return ((0.001) * (cached_opt_portfolio_abs_at_CURRENT(b, nd, s, t)))

cdef inline double cached_trading_cost_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_trading_cost_factor != t:
        s.value_trading_cost_factor = call_pure_trading_cost_factor(b, nd, s, t)
        s.time_trading_cost_factor = t
    return s.value_trading_cost_factor

cdef inline double call_pure_pols_new_biz(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((cached_duration_mth(b, nd, s, t)) == (<i64>0)) else 0.0)

cdef inline double cached_pols_new_biz(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_pols_new_biz != t:
        s.value_pols_new_biz = call_pure_pols_new_biz(b, nd, s, t)
        s.time_pols_new_biz = t
    return s.value_pols_new_biz

cdef inline double call_pure_term_end_lapse_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_term_end(b, nd, s, t))):
        return 0.0
    return (0.1 if ((cached_surr_charge_rate(b, nd, s, t)) <= (0.0)) else 0.03)

cdef inline double cached_term_end_lapse_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_term_end_lapse_rate != t:
        s.value_term_end_lapse_rate = call_pure_term_end_lapse_rate(b, nd, s, t)
        s.time_term_end_lapse_rate = t
    return s.value_term_end_lapse_rate

cdef inline double call_pure_iv_ratio(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (1.0 if cached_is_term_end(b, nd, s, t) else cached_iv_factor(b, nd, s, t))

cdef inline double cached_iv_ratio(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_iv_ratio != t:
        s.value_iv_ratio = call_pure_iv_ratio(b, nd, s, t)
        s.time_iv_ratio = t
    return s.value_iv_ratio

cdef inline double call_pure_index_level(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return call_pure_market_state_INDEX_LEVEL(b, nd, s, (<i64>(<u64>(t) + <u64>(<i64>1))))

cdef inline double cached_index_level(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_index_level != t:
        s.value_index_level = call_pure_index_level(b, nd, s, t)
        s.time_index_level = t
    return s.value_index_level

cdef inline double call_pure_market_state_RISK_FREE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_s = 0
    l_s = s.k_scenario_number
    if (((t) < (b.v_scenario_first_mths[1 * ix_(&s.err, l_s, 14)])) or ((t) > (b.v_scenario_last_mth))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 18
        return 0
    return b.v_risk_free_array[1 * ix_(&s.err, l_s, 14) + 1 * 14 * ix_(&s.err, t, 1203)]

cdef inline double cached_market_state_RISK_FREE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_market_state_RISK_FREE != t:
        s.value_market_state_RISK_FREE = call_pure_market_state_RISK_FREE(b, nd, s, t)
        s.time_market_state_RISK_FREE = t
    return s.value_market_state_RISK_FREE

cdef inline double call_pure_risk_free_at_term_start(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_k = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_k = (<i64>(<u64>(cached_term_start_month(b, nd, s, t)) - <u64>(lazy_constant_duration_mth_init(b, nd, s, 0))))
    if ((l_k) < (lazy_constant_t_entry(b, nd, s, 0))):
        return s.k_risk_free_at_term_start_init
    return call_pure_market_state_RISK_FREE(b, nd, s, l_k)

cdef inline double cached_risk_free_at_term_start(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_risk_free_at_term_start != t:
        s.value_risk_free_at_term_start = call_pure_risk_free_at_term_start(b, nd, s, t)
        s.time_risk_free_at_term_start = t
    return s.value_risk_free_at_term_start

cdef inline double call_pure_cap_solved_at_start(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l__ = 0
    cdef double l_atm = 0
    cdef double l_d_1 = 0
    cdef double l_d_2 = 0
    cdef double l_disc_q = 0
    cdef double l_disc_r = 0
    cdef double l_divy = 0
    cdef double l_divy_cc = 0
    cdef double l_drift = 0
    cdef double l_hi = 0
    cdef double l_i_s = 0
    cdef double l_lo = 0
    cdef double l_mid = 0
    cdef double l_n_1 = 0
    cdef double l_n_2 = 0
    cdef double l_otm = 0
    cdef double l_otp = 0
    cdef double l_pr = 0
    cdef double l_rate = 0
    cdef double l_rate_cc = 0
    cdef double l_root = 0
    cdef double l_strike = 0
    cdef double l_target = 0
    cdef double l_tau_ = 0
    cdef double l_vol = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_target = lazy_constant_opt_budget_target(b, nd, s, 0)
    l_i_s = cached_index_at_term_start(b, nd, s, t)
    l_tau_ = (<double>(lazy_constant_term_years(b, nd, s, 0)))
    l_pr = s.k_participation
    l_rate = cached_risk_free_at_term_start(b, nd, s, t)
    l_divy = cached_div_yield_at_term_start(b, nd, s, t)
    l_vol = cached_impl_vol_at_term_start(b, nd, s, t)
    l_rate_cc = log(((1.0) + (l_rate)))
    l_divy_cc = log(((1.0) + (l_divy)))
    if (((1.3407807929942596e+154) < (fabs(l_vol))) and ((fabs(l_vol)) <= (1.7976931348623157e+308))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 19
        return 0
    l_root = sqrt(l_tau_)
    l_drift = ((((((l_rate_cc) - (l_divy_cc))) + (((pow_d_(&s.err, l_vol, (<double>(<i64>2)))) / (2.0))))) * (l_tau_))
    l_disc_q = exp((((-(l_divy_cc))) * (l_tau_)))
    l_disc_r = exp((((-(l_rate_cc))) * (l_tau_)))
    l_d_1 = divc_d_(&s.err, ((log(divc_d_(&s.err, l_i_s, l_i_s))) + (l_drift)), ((l_vol) * (l_root)))
    l_d_2 = ((l_d_1) - (((l_vol) * (l_root))))
    l_n_1 = ((0.5) * (((1.0) + (erf(((l_d_1) / (1.4142135623730951)))))))
    l_n_2 = ((0.5) * (((1.0) + (erf(((l_d_2) / (1.4142135623730951)))))))
    l_atm = divc_d_(&s.err, ((l_pr) * (((((((l_i_s) * (l_disc_q))) * (l_n_1))) - (((((l_i_s) * (l_disc_r))) * (l_n_2)))))), l_i_s)
    l_strike = ((l_i_s) * (((1.0) - (s.k_buffer))))
    l_d_1 = divc_d_(&s.err, ((log(divc_d_(&s.err, l_i_s, l_strike))) + (l_drift)), ((l_vol) * (l_root)))
    l_d_2 = ((l_d_1) - (((l_vol) * (l_root))))
    l_n_1 = ((0.5) * (((1.0) + (erf((((-(l_d_1))) / (1.4142135623730951)))))))
    l_n_2 = ((0.5) * (((1.0) + (erf((((-(l_d_2))) / (1.4142135623730951)))))))
    l_otp = divc_d_(&s.err, ((((((l_strike) * (l_disc_r))) * (l_n_2))) - (((((l_i_s) * (l_disc_q))) * (l_n_1)))), l_i_s)
    l_lo = 0.0
    l_hi = 5.0
    for l__ in range(<i64>0, <i64>80, 1):
        l_mid = ((0.5) * (((l_lo) + (l_hi))))
        l_strike = ((l_i_s) * (((1.0) + (divc_d_(&s.err, l_mid, l_pr)))))
        l_d_1 = divc_d_(&s.err, ((log(divc_d_(&s.err, l_i_s, l_strike))) + (l_drift)), ((l_vol) * (l_root)))
        l_d_2 = ((l_d_1) - (((l_vol) * (l_root))))
        l_n_1 = ((0.5) * (((1.0) + (erf(((l_d_1) / (1.4142135623730951)))))))
        l_n_2 = ((0.5) * (((1.0) + (erf(((l_d_2) / (1.4142135623730951)))))))
        l_otm = divc_d_(&s.err, ((l_pr) * (((((((l_i_s) * (l_disc_q))) * (l_n_1))) - (((((l_strike) * (l_disc_r))) * (l_n_2)))))), l_i_s)
        if ((((((l_atm) - (l_otm))) - (l_otp))) < (l_target)):
            l_lo = l_mid
        else:
            l_hi = l_mid
    return ((0.5) * (((l_lo) + (l_hi))))

cdef inline double cached_cap_solved_at_start(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_cap_solved_at_start != t:
        s.value_cap_solved_at_start = call_pure_cap_solved_at_start(b, nd, s, t)
        s.time_cap_solved_at_start = t
    return s.value_cap_solved_at_start

cdef inline double call_pure_lapse_rate_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return call_keyed_lapse_rate_base_py(b, nd, s, t, cached_policy_year(b, nd, s, t))

cdef inline double cached_lapse_rate_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_lapse_rate_base != t:
        s.value_lapse_rate_base = call_pure_lapse_rate_base(b, nd, s, t)
        s.time_lapse_rate_base = t
    return s.value_lapse_rate_base

cdef inline bint call_pure_is_term_end(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return False
    return ((cached_term_elapsed_mth(b, nd, s, t)) == ((<i64>(<u64>(<i64>12) * <u64>(lazy_constant_term_years(b, nd, s, 0))))))

cdef inline bint cached_is_term_end(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_is_term_end != t:
        s.value_is_term_end = call_pure_is_term_end(b, nd, s, t)
        s.time_is_term_end = t
    return s.value_is_term_end

cdef inline double call_pure_market_state_IMPL_VOL(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_s = 0
    l_s = s.k_scenario_number
    if (((t) < (b.v_scenario_first_mths[1 * ix_(&s.err, l_s, 14)])) or ((t) > (b.v_scenario_last_mth))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 20
        return 0
    return b.v_impl_vol_array[1 * ix_(&s.err, l_s, 14) + 1 * 14 * ix_(&s.err, t, 1203)]

cdef inline double cached_market_state_IMPL_VOL(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_market_state_IMPL_VOL != t:
        s.value_market_state_IMPL_VOL = call_pure_market_state_IMPL_VOL(b, nd, s, t)
        s.time_market_state_IMPL_VOL = t
    return s.value_market_state_IMPL_VOL

cdef inline double call_pure_lapse_iv_mult(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_m = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 1.0
    l_m = min_d(1.0, max_d(0.25, cached_iv_ratio(b, nd, s, t)))
    if (((1.3407807929942596e+154) < (fabs(l_m))) and ((fabs(l_m)) <= (1.7976931348623157e+308))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 21
        return 0
    return pow_d_(&s.err, l_m, (<double>(<i64>2)))

cdef inline double cached_lapse_iv_mult(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_lapse_iv_mult != t:
        s.value_lapse_iv_mult = call_pure_lapse_iv_mult(b, nd, s, t)
        s.time_lapse_iv_mult = t
    return s.value_lapse_iv_mult

cdef inline double call_pure_opt_component_at_any_UPDATED_EXPIRY(Book *b, i64 nd, State *s, i64 t, i64 p_leg) noexcept nogil:
    cdef double l_cap = 0
    cdef double l_d_1 = 0
    cdef double l_d_2 = 0
    cdef double l_disc_r = 0
    cdef double l_divy = 0
    cdef double l_divy_cc = 0
    cdef double l_i_s = 0
    cdef double l_moneyness = 0
    cdef double l_pr = 0
    cdef double l_price = 0
    cdef double l_rate = 0
    cdef double l_rate_cc = 0
    cdef double l_root = 0
    cdef double l_spot = 0
    cdef double l_strike = 0
    cdef double l_tau_ = 0
    cdef double l_vol = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_spot = cached_index_at_term_start(b, nd, s, t)
    l_tau_ = cached_tau(b, nd, s, t)
    l_rate = cached_risk_free_at_term_start(b, nd, s, t)
    l_divy = cached_div_yield_at_term_start(b, nd, s, t)
    l_vol = cached_impl_vol_at_term_start(b, nd, s, t)
    l_i_s = cached_index_at_term_start(b, nd, s, t)
    l_pr = (s.k_participation if s.k_is_cap_crediting else 1.0)
    if (((p_leg) == (<i64>0)) or ((p_leg) == (<i64>3)) or ((p_leg) == (<i64>5))):
        l_strike = l_i_s
    else:
        if ((p_leg) == (<i64>1)):
            l_cap = cached_cap_rate(b, nd, s, t)
            if s.k_is_uncapped:
                return 0.0
            l_strike = ((l_i_s) * (((1.0) + (divc_d_(&s.err, l_cap, l_pr)))))
        else:
            if (((p_leg) == (<i64>2)) or ((p_leg) == (<i64>6))):
                l_strike = ((l_i_s) * (((1.0) - (s.k_buffer))))
            else:
                if ((p_leg) == (<i64>4)):
                    l_strike = ((l_i_s) * (((1.0) - (s.k_floor_rate))))
                else:
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 22
                    return 0
    if (((p_leg) == (<i64>0)) or ((p_leg) == (<i64>1))):
        if ((l_tau_) <= (0.0)):
            l_price = max_d(((l_spot) - (l_strike)), 0.0)
        else:
            l_rate_cc = log(((1.0) + (l_rate)))
            l_divy_cc = log(((1.0) + (l_divy)))
            l_moneyness = log(divc_d_(&s.err, l_spot, l_strike))
            if (((1.3407807929942596e+154) < (fabs(l_vol))) and ((fabs(l_vol)) <= (1.7976931348623157e+308))):
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 22
                return 0
            l_root = sqrt(l_tau_)
            l_d_1 = divc_d_(&s.err, ((l_moneyness) + (((((((l_rate_cc) - (l_divy_cc))) + (((pow_d_(&s.err, l_vol, (<double>(<i64>2)))) / (2.0))))) * (l_tau_)))), ((l_vol) * (l_root)))
            l_d_2 = ((l_d_1) - (((l_vol) * (l_root))))
            l_price = ((((((l_spot) * (exp((((-(l_divy_cc))) * (l_tau_)))))) * (((0.5) * (((1.0) + (erf(((l_d_1) / (1.4142135623730951)))))))))) - (((((l_strike) * (exp((((-(l_rate_cc))) * (l_tau_)))))) * (((0.5) * (((1.0) + (erf(((l_d_2) / (1.4142135623730951)))))))))))
    else:
        if (((p_leg) == (<i64>5)) or ((p_leg) == (<i64>6))):
            if ((l_tau_) <= (0.0)):
                l_price = (1.0 if ((l_spot) >= (l_strike)) else 0.0)
            else:
                l_rate_cc = log(((1.0) + (l_rate)))
                l_disc_r = exp((((-(l_rate_cc))) * (l_tau_)))
                l_divy_cc = log(((1.0) + (l_divy)))
                l_moneyness = log(divc_d_(&s.err, l_spot, l_strike))
                if (((1.3407807929942596e+154) < (fabs(l_vol))) and ((fabs(l_vol)) <= (1.7976931348623157e+308))):
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 22
                    return 0
                l_root = sqrt(l_tau_)
                l_d_1 = divc_d_(&s.err, ((l_moneyness) + (((((((l_rate_cc) - (l_divy_cc))) + (((pow_d_(&s.err, l_vol, (<double>(<i64>2)))) / (2.0))))) * (l_tau_)))), ((l_vol) * (l_root)))
                l_d_2 = ((l_d_1) - (((l_vol) * (l_root))))
                l_price = ((l_disc_r) * (((0.5) * (((1.0) + (erf(((l_d_2) / (1.4142135623730951)))))))))
        else:
            if ((l_tau_) <= (0.0)):
                l_price = max_d(((l_strike) - (l_spot)), 0.0)
            else:
                l_rate_cc = log(((1.0) + (l_rate)))
                l_divy_cc = log(((1.0) + (l_divy)))
                l_moneyness = log(divc_d_(&s.err, l_spot, l_strike))
                if (((1.3407807929942596e+154) < (fabs(l_vol))) and ((fabs(l_vol)) <= (1.7976931348623157e+308))):
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 22
                    return 0
                l_root = sqrt(l_tau_)
                l_d_1 = divc_d_(&s.err, ((l_moneyness) + (((((((l_rate_cc) - (l_divy_cc))) + (((pow_d_(&s.err, l_vol, (<double>(<i64>2)))) / (2.0))))) * (l_tau_)))), ((l_vol) * (l_root)))
                l_d_2 = ((l_d_1) - (((l_vol) * (l_root))))
                l_price = ((((((l_strike) * (exp((((-(l_rate_cc))) * (l_tau_)))))) * (((0.5) * (((1.0) + (erf((((-(l_d_2))) / (1.4142135623730951)))))))))) - (((((l_spot) * (exp((((-(l_divy_cc))) * (l_tau_)))))) * (((0.5) * (((1.0) + (erf((((-(l_d_1))) / (1.4142135623730951)))))))))))
    if ((p_leg) == (<i64>0)):
        return divc_d_(&s.err, ((l_pr) * (l_price)), l_i_s)
    else:
        if ((p_leg) == (<i64>1)):
            return divc_d_(&s.err, (((-(l_pr))) * (l_price)), l_i_s)
        else:
            if (((p_leg) == (<i64>2)) or ((p_leg) == (<i64>3))):
                return divc_d_(&s.err, (-(l_price)), l_i_s)
            else:
                if ((p_leg) == (<i64>4)):
                    return divc_d_(&s.err, l_price, l_i_s)
                else:
                    if ((p_leg) == (<i64>5)):
                        return ((cached_step_rate(b, nd, s, t)) * (l_price))
                    else:
                        return ((cached_edge_rate(b, nd, s, t)) * (l_price))

cdef inline i64 call_pure_age(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(lazy_constant_age_at_entry(b, nd, s, 0)) + <u64>(cached_duration(b, nd, s, t))))

cdef inline i64 cached_age(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_age != t:
        s.value_age = call_pure_age(b, nd, s, t)
        s.time_age = t
    return s.value_age

cdef inline double call_pure_opt_budget(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return cached_opt_portfolio_at_TERM_START(b, nd, s, t)

cdef inline double cached_opt_budget(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_opt_budget != t:
        s.value_opt_budget = call_pure_opt_budget(b, nd, s, t)
        s.time_opt_budget = t
    return s.value_opt_budget

cdef inline double call_pure_premium_taxes(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((0.0) * (cached_premiums(b, nd, s, t)))

cdef inline double cached_premium_taxes(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_premium_taxes != t:
        s.value_premium_taxes = call_pure_premium_taxes(b, nd, s, t)
        s.time_premium_taxes = t
    return s.value_premium_taxes

cdef inline double call_pure_lapse_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_b = 0
    l_b = ((1.0) - (cached_lapse_rate(b, nd, s, t)))
    if ((l_b) < (0.0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 23
        return 0
    return ((1.0) - (pow_d_(&s.err, l_b, 0.08333333333333333)))

cdef inline double cached_lapse_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_lapse_rate_mth != t:
        s.value_lapse_rate_mth = call_pure_lapse_rate_mth(b, nd, s, t)
        s.time_lapse_rate_mth = t
    return s.value_lapse_rate_mth

cdef inline double call_pure_opt_component_at_any_CURRENT(Book *b, i64 nd, State *s, i64 t, i64 p_leg) noexcept nogil:
    cdef double l_cap = 0
    cdef double l_d_1 = 0
    cdef double l_d_2 = 0
    cdef double l_disc_r = 0
    cdef double l_divy = 0
    cdef double l_divy_cc = 0
    cdef double l_i_s = 0
    cdef i64 l_k = 0
    cdef double l_moneyness = 0
    cdef double l_pr = 0
    cdef double l_price = 0
    cdef double l_rate = 0
    cdef double l_rate_cc = 0
    cdef double l_root = 0
    cdef double l_spot = 0
    cdef double l_strike = 0
    cdef double l_tau_ = 0
    cdef double l_vol = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_spot = cached_index_level(b, nd, s, t)
    l_tau_ = cached_tau(b, nd, s, t)
    l_k = (<i64>(<u64>(t) + <u64>(<i64>1)))
    l_rate = call_pure_market_state_RISK_FREE(b, nd, s, l_k)
    l_divy = call_pure_market_state_DIV_YIELD(b, nd, s, l_k)
    l_vol = call_pure_market_state_IMPL_VOL(b, nd, s, l_k)
    l_i_s = cached_index_at_term_start(b, nd, s, t)
    l_pr = (s.k_participation if s.k_is_cap_crediting else 1.0)
    if (((p_leg) == (<i64>0)) or ((p_leg) == (<i64>3)) or ((p_leg) == (<i64>5))):
        l_strike = l_i_s
    else:
        if ((p_leg) == (<i64>1)):
            l_cap = cached_cap_rate(b, nd, s, t)
            if s.k_is_uncapped:
                return 0.0
            l_strike = ((l_i_s) * (((1.0) + (divc_d_(&s.err, l_cap, l_pr)))))
        else:
            if (((p_leg) == (<i64>2)) or ((p_leg) == (<i64>6))):
                l_strike = ((l_i_s) * (((1.0) - (s.k_buffer))))
            else:
                if ((p_leg) == (<i64>4)):
                    l_strike = ((l_i_s) * (((1.0) - (s.k_floor_rate))))
                else:
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 24
                    return 0
    if (((p_leg) == (<i64>0)) or ((p_leg) == (<i64>1))):
        if ((l_tau_) <= (0.0)):
            l_price = max_d(((l_spot) - (l_strike)), 0.0)
        else:
            l_rate_cc = log(((1.0) + (l_rate)))
            l_divy_cc = log(((1.0) + (l_divy)))
            l_moneyness = log(divc_d_(&s.err, l_spot, l_strike))
            if (((1.3407807929942596e+154) < (fabs(l_vol))) and ((fabs(l_vol)) <= (1.7976931348623157e+308))):
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 24
                return 0
            l_root = sqrt(l_tau_)
            l_d_1 = divc_d_(&s.err, ((l_moneyness) + (((((((l_rate_cc) - (l_divy_cc))) + (((pow_d_(&s.err, l_vol, (<double>(<i64>2)))) / (2.0))))) * (l_tau_)))), ((l_vol) * (l_root)))
            l_d_2 = ((l_d_1) - (((l_vol) * (l_root))))
            l_price = ((((((l_spot) * (exp((((-(l_divy_cc))) * (l_tau_)))))) * (((0.5) * (((1.0) + (erf(((l_d_1) / (1.4142135623730951)))))))))) - (((((l_strike) * (exp((((-(l_rate_cc))) * (l_tau_)))))) * (((0.5) * (((1.0) + (erf(((l_d_2) / (1.4142135623730951)))))))))))
    else:
        if (((p_leg) == (<i64>5)) or ((p_leg) == (<i64>6))):
            if ((l_tau_) <= (0.0)):
                l_price = (1.0 if ((l_spot) >= (l_strike)) else 0.0)
            else:
                l_rate_cc = log(((1.0) + (l_rate)))
                l_disc_r = exp((((-(l_rate_cc))) * (l_tau_)))
                l_divy_cc = log(((1.0) + (l_divy)))
                l_moneyness = log(divc_d_(&s.err, l_spot, l_strike))
                if (((1.3407807929942596e+154) < (fabs(l_vol))) and ((fabs(l_vol)) <= (1.7976931348623157e+308))):
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 24
                    return 0
                l_root = sqrt(l_tau_)
                l_d_1 = divc_d_(&s.err, ((l_moneyness) + (((((((l_rate_cc) - (l_divy_cc))) + (((pow_d_(&s.err, l_vol, (<double>(<i64>2)))) / (2.0))))) * (l_tau_)))), ((l_vol) * (l_root)))
                l_d_2 = ((l_d_1) - (((l_vol) * (l_root))))
                l_price = ((l_disc_r) * (((0.5) * (((1.0) + (erf(((l_d_2) / (1.4142135623730951)))))))))
        else:
            if ((l_tau_) <= (0.0)):
                l_price = max_d(((l_strike) - (l_spot)), 0.0)
            else:
                l_rate_cc = log(((1.0) + (l_rate)))
                l_divy_cc = log(((1.0) + (l_divy)))
                l_moneyness = log(divc_d_(&s.err, l_spot, l_strike))
                if (((1.3407807929942596e+154) < (fabs(l_vol))) and ((fabs(l_vol)) <= (1.7976931348623157e+308))):
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 24
                    return 0
                l_root = sqrt(l_tau_)
                l_d_1 = divc_d_(&s.err, ((l_moneyness) + (((((((l_rate_cc) - (l_divy_cc))) + (((pow_d_(&s.err, l_vol, (<double>(<i64>2)))) / (2.0))))) * (l_tau_)))), ((l_vol) * (l_root)))
                l_d_2 = ((l_d_1) - (((l_vol) * (l_root))))
                l_price = ((((((l_strike) * (exp((((-(l_rate_cc))) * (l_tau_)))))) * (((0.5) * (((1.0) + (erf((((-(l_d_2))) / (1.4142135623730951)))))))))) - (((((l_spot) * (exp((((-(l_divy_cc))) * (l_tau_)))))) * (((0.5) * (((1.0) + (erf((((-(l_d_1))) / (1.4142135623730951)))))))))))
    if ((p_leg) == (<i64>0)):
        return divc_d_(&s.err, ((l_pr) * (l_price)), l_i_s)
    else:
        if ((p_leg) == (<i64>1)):
            return divc_d_(&s.err, (((-(l_pr))) * (l_price)), l_i_s)
        else:
            if (((p_leg) == (<i64>2)) or ((p_leg) == (<i64>3))):
                return divc_d_(&s.err, (-(l_price)), l_i_s)
            else:
                if ((p_leg) == (<i64>4)):
                    return divc_d_(&s.err, l_price, l_i_s)
                else:
                    if ((p_leg) == (<i64>5)):
                        return ((cached_step_rate(b, nd, s, t)) * (l_price))
                    else:
                        return ((cached_edge_rate(b, nd, s, t)) * (l_price))

cdef inline double call_pure_iv_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    if s.k_is_iv_legacy:
        return ((1.0) + (cached_credit_rate_accrued(b, nd, s, t)))
    return ((((((cached_fixed_proxy_factor(b, nd, s, t)) + (cached_deriv_proxy_factor(b, nd, s, t)))) - (cached_trading_cost_factor(b, nd, s, t)))) + (cached_cap_calc_factor(b, nd, s, t)))

cdef inline double cached_iv_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_iv_factor != t:
        s.value_iv_factor = call_pure_iv_factor(b, nd, s, t)
        s.time_iv_factor = t
    return s.value_iv_factor

cdef inline double call_pure_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (cached_mort_rate(b, nd, s, t))), 0.08333333333333333)))

cdef inline double cached_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_mth != t:
        s.value_mort_rate_mth = call_pure_mort_rate_mth(b, nd, s, t)
        s.time_mort_rate_mth = t
    return s.value_mort_rate_mth

cdef inline double call_pure_opt_portfolio_abs_at_CURRENT(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_added = 0
    cdef double l_comp = 0
    cdef i64 l_i = 0
    cdef double l_total = 0
    cdef double l_x = 0
    l_total = 0.0
    l_comp = 0.0
    for l_i in range(<i64>0, lazy_constant_opt_leg_count(b, nd, s, 0), 1):
        l_x = fabs(call_pure_opt_component_at_any_CURRENT(b, nd, s, t, call_keyed_opt_leg(b, nd, s, t, l_i)))
        l_added = ((l_total) + (l_x))
        if ((fabs(l_total)) >= (fabs(l_x))):
            l_comp = ((l_comp) + (((((l_total) - (l_added))) + (l_x))))
        else:
            l_comp = ((l_comp) + (((((l_x) - (l_added))) + (l_total))))
        l_total = l_added
    if (((l_comp) != (0.0)) and ((fabs(l_comp)) <= (1.7976931348623157e+308))):
        l_total = ((l_total) + (l_comp))
    return l_total

cdef inline double cached_opt_portfolio_abs_at_CURRENT(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_opt_portfolio_abs_at_CURRENT != t:
        s.value_opt_portfolio_abs_at_CURRENT = call_pure_opt_portfolio_abs_at_CURRENT(b, nd, s, t)
        s.time_opt_portfolio_abs_at_CURRENT = t
    return s.value_opt_portfolio_abs_at_CURRENT

cdef inline i64 call_pure_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, cached_duration_mth(b, nd, s, t), <i64>12)

cdef inline i64 cached_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_duration != t:
        s.value_duration = call_pure_duration(b, nd, s, t)
        s.time_duration = t
    return s.value_duration

cdef inline i64 call_pure_term_start_month(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>((<i64>(<u64>(cached_duration_mth(b, nd, s, t)) + <u64>(<i64>1)))) - <u64>(cached_term_elapsed_mth(b, nd, s, t))))

cdef inline i64 cached_term_start_month(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_term_start_month != t:
        s.value_term_start_month = call_pure_term_start_month(b, nd, s, t)
        s.time_term_start_month = t
    return s.value_term_start_month

cdef inline bint call_pure_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (cached_duration_mth(b, nd, s, t))) and ((cached_duration_mth(b, nd, s, t)) < (lazy_constant_maturity_mth(b, nd, s, 0))))

cdef inline bint cached_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_is_active != t:
        s.value_is_active = call_pure_is_active(b, nd, s, t)
        s.time_is_active = t
    return s.value_is_active

cdef inline double call_pure_opt_portfolio_at_UPDATED_EXPIRY(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_added = 0
    cdef double l_comp = 0
    cdef i64 l_i = 0
    cdef double l_total = 0
    cdef double l_x = 0
    l_total = 0.0
    l_comp = 0.0
    for l_i in range(<i64>0, lazy_constant_opt_leg_count(b, nd, s, 0), 1):
        l_x = call_pure_opt_component_at_any_UPDATED_EXPIRY(b, nd, s, t, call_keyed_opt_leg(b, nd, s, t, l_i))
        l_added = ((l_total) + (l_x))
        if ((fabs(l_total)) >= (fabs(l_x))):
            l_comp = ((l_comp) + (((((l_total) - (l_added))) + (l_x))))
        else:
            l_comp = ((l_comp) + (((((l_x) - (l_added))) + (l_total))))
        l_total = l_added
    if (((l_comp) != (0.0)) and ((fabs(l_comp)) <= (1.7976931348623157e+308))):
        l_total = ((l_total) + (l_comp))
    return l_total

cdef inline double cached_opt_portfolio_at_UPDATED_EXPIRY(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_opt_portfolio_at_UPDATED_EXPIRY != t:
        s.value_opt_portfolio_at_UPDATED_EXPIRY = call_pure_opt_portfolio_at_UPDATED_EXPIRY(b, nd, s, t)
        s.time_opt_portfolio_at_UPDATED_EXPIRY = t
    return s.value_opt_portfolio_at_UPDATED_EXPIRY

cdef inline double call_pure_opt_component_at_any_TERM_START(Book *b, i64 nd, State *s, i64 t, i64 p_leg) noexcept nogil:
    cdef double l_cap = 0
    cdef double l_d_1 = 0
    cdef double l_d_2 = 0
    cdef double l_disc_r = 0
    cdef double l_divy = 0
    cdef double l_divy_cc = 0
    cdef double l_i_s = 0
    cdef double l_moneyness = 0
    cdef double l_pr = 0
    cdef double l_price = 0
    cdef double l_rate = 0
    cdef double l_rate_cc = 0
    cdef double l_root = 0
    cdef double l_spot = 0
    cdef double l_strike = 0
    cdef double l_tau_ = 0
    cdef double l_vol = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_spot = cached_index_at_term_start(b, nd, s, t)
    l_tau_ = (<double>(lazy_constant_term_years(b, nd, s, 0)))
    l_rate = cached_risk_free_at_term_start(b, nd, s, t)
    l_divy = cached_div_yield_at_term_start(b, nd, s, t)
    l_vol = cached_impl_vol_at_term_start(b, nd, s, t)
    l_i_s = cached_index_at_term_start(b, nd, s, t)
    l_pr = (s.k_participation if s.k_is_cap_crediting else 1.0)
    if (((p_leg) == (<i64>0)) or ((p_leg) == (<i64>3)) or ((p_leg) == (<i64>5))):
        l_strike = l_i_s
    else:
        if ((p_leg) == (<i64>1)):
            l_cap = cached_cap_rate(b, nd, s, t)
            if s.k_is_uncapped:
                return 0.0
            l_strike = ((l_i_s) * (((1.0) + (divc_d_(&s.err, l_cap, l_pr)))))
        else:
            if (((p_leg) == (<i64>2)) or ((p_leg) == (<i64>6))):
                l_strike = ((l_i_s) * (((1.0) - (s.k_buffer))))
            else:
                if ((p_leg) == (<i64>4)):
                    l_strike = ((l_i_s) * (((1.0) - (s.k_floor_rate))))
                else:
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 25
                    return 0
    if (((p_leg) == (<i64>0)) or ((p_leg) == (<i64>1))):
        if ((l_tau_) <= (0.0)):
            l_price = max_d(((l_spot) - (l_strike)), 0.0)
        else:
            l_rate_cc = log(((1.0) + (l_rate)))
            l_divy_cc = log(((1.0) + (l_divy)))
            l_moneyness = log(divc_d_(&s.err, l_spot, l_strike))
            if (((1.3407807929942596e+154) < (fabs(l_vol))) and ((fabs(l_vol)) <= (1.7976931348623157e+308))):
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 25
                return 0
            l_root = sqrt(l_tau_)
            l_d_1 = divc_d_(&s.err, ((l_moneyness) + (((((((l_rate_cc) - (l_divy_cc))) + (((pow_d_(&s.err, l_vol, (<double>(<i64>2)))) / (2.0))))) * (l_tau_)))), ((l_vol) * (l_root)))
            l_d_2 = ((l_d_1) - (((l_vol) * (l_root))))
            l_price = ((((((l_spot) * (exp((((-(l_divy_cc))) * (l_tau_)))))) * (((0.5) * (((1.0) + (erf(((l_d_1) / (1.4142135623730951)))))))))) - (((((l_strike) * (exp((((-(l_rate_cc))) * (l_tau_)))))) * (((0.5) * (((1.0) + (erf(((l_d_2) / (1.4142135623730951)))))))))))
    else:
        if (((p_leg) == (<i64>5)) or ((p_leg) == (<i64>6))):
            if ((l_tau_) <= (0.0)):
                l_price = (1.0 if ((l_spot) >= (l_strike)) else 0.0)
            else:
                l_rate_cc = log(((1.0) + (l_rate)))
                l_disc_r = exp((((-(l_rate_cc))) * (l_tau_)))
                l_divy_cc = log(((1.0) + (l_divy)))
                l_moneyness = log(divc_d_(&s.err, l_spot, l_strike))
                if (((1.3407807929942596e+154) < (fabs(l_vol))) and ((fabs(l_vol)) <= (1.7976931348623157e+308))):
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 25
                    return 0
                l_root = sqrt(l_tau_)
                l_d_1 = divc_d_(&s.err, ((l_moneyness) + (((((((l_rate_cc) - (l_divy_cc))) + (((pow_d_(&s.err, l_vol, (<double>(<i64>2)))) / (2.0))))) * (l_tau_)))), ((l_vol) * (l_root)))
                l_d_2 = ((l_d_1) - (((l_vol) * (l_root))))
                l_price = ((l_disc_r) * (((0.5) * (((1.0) + (erf(((l_d_2) / (1.4142135623730951)))))))))
        else:
            if ((l_tau_) <= (0.0)):
                l_price = max_d(((l_strike) - (l_spot)), 0.0)
            else:
                l_rate_cc = log(((1.0) + (l_rate)))
                l_divy_cc = log(((1.0) + (l_divy)))
                l_moneyness = log(divc_d_(&s.err, l_spot, l_strike))
                if (((1.3407807929942596e+154) < (fabs(l_vol))) and ((fabs(l_vol)) <= (1.7976931348623157e+308))):
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 25
                    return 0
                l_root = sqrt(l_tau_)
                l_d_1 = divc_d_(&s.err, ((l_moneyness) + (((((((l_rate_cc) - (l_divy_cc))) + (((pow_d_(&s.err, l_vol, (<double>(<i64>2)))) / (2.0))))) * (l_tau_)))), ((l_vol) * (l_root)))
                l_d_2 = ((l_d_1) - (((l_vol) * (l_root))))
                l_price = ((((((l_strike) * (exp((((-(l_rate_cc))) * (l_tau_)))))) * (((0.5) * (((1.0) + (erf((((-(l_d_2))) / (1.4142135623730951)))))))))) - (((((l_spot) * (exp((((-(l_divy_cc))) * (l_tau_)))))) * (((0.5) * (((1.0) + (erf((((-(l_d_1))) / (1.4142135623730951)))))))))))
    if ((p_leg) == (<i64>0)):
        return divc_d_(&s.err, ((l_pr) * (l_price)), l_i_s)
    else:
        if ((p_leg) == (<i64>1)):
            return divc_d_(&s.err, (((-(l_pr))) * (l_price)), l_i_s)
        else:
            if (((p_leg) == (<i64>2)) or ((p_leg) == (<i64>3))):
                return divc_d_(&s.err, (-(l_price)), l_i_s)
            else:
                if ((p_leg) == (<i64>4)):
                    return divc_d_(&s.err, l_price, l_i_s)
                else:
                    if ((p_leg) == (<i64>5)):
                        return ((cached_step_rate(b, nd, s, t)) * (l_price))
                    else:
                        return ((cached_edge_rate(b, nd, s, t)) * (l_price))

cdef inline double call_pure_opt_portfolio_at_TERM_START(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_added = 0
    cdef double l_comp = 0
    cdef i64 l_i = 0
    cdef double l_total = 0
    cdef double l_x = 0
    l_total = 0.0
    l_comp = 0.0
    for l_i in range(<i64>0, lazy_constant_opt_leg_count(b, nd, s, 0), 1):
        l_x = call_pure_opt_component_at_any_TERM_START(b, nd, s, t, call_keyed_opt_leg(b, nd, s, t, l_i))
        l_added = ((l_total) + (l_x))
        if ((fabs(l_total)) >= (fabs(l_x))):
            l_comp = ((l_comp) + (((((l_total) - (l_added))) + (l_x))))
        else:
            l_comp = ((l_comp) + (((((l_x) - (l_added))) + (l_total))))
        l_total = l_added
    if (((l_comp) != (0.0)) and ((fabs(l_comp)) <= (1.7976931348623157e+308))):
        l_total = ((l_total) + (l_comp))
    return l_total

cdef inline double cached_opt_portfolio_at_TERM_START(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_opt_portfolio_at_TERM_START != t:
        s.value_opt_portfolio_at_TERM_START = call_pure_opt_portfolio_at_TERM_START(b, nd, s, t)
        s.time_opt_portfolio_at_TERM_START = t
    return s.value_opt_portfolio_at_TERM_START

cdef inline double call_pure_mva_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_b = 0
    cdef double l_e = 0
    cdef double l_p = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_b = divc_d_(&s.err, ((1.0) + (cached_mvr_at_term_start(b, nd, s, t))), ((1.0) + (cached_mvr(b, nd, s, t))))
    l_e = cached_tau(b, nd, s, t)
    if (((l_e) != (0.0)) and ((l_b) != (0.0)) and ((fabs(l_b)) <= (1.7976931348623157e+308)) and ((fabs(l_e)) <= (1.7976931348623157e+308)) and (not (((((0.01) < (fabs(l_b))) and ((fabs(l_b)) < (100.0))) and ((fabs(l_e)) < (150.0))))) and ((((l_e) * (log(fabs(l_b))))) > (709.7827128933845))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 26
        return 0
    l_p = pow_d_(&s.err, l_b, l_e)
    if (((fabs(l_p)) > (1.7976931348623157e+308)) and ((fabs(l_b)) <= (1.7976931348623157e+308)) and ((fabs(l_e)) <= (1.7976931348623157e+308))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 26
        return 0
    return l_p

cdef inline double cached_mva_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mva_factor != t:
        s.value_mva_factor = call_pure_mva_factor(b, nd, s, t)
        s.time_mva_factor = t
    return s.value_mva_factor

cdef inline double call_pure_wd_scheduled_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return call_keyed_wd_amount_pm(b, nd, s, t, (<i64>(<u64>(cached_duration_mth(b, nd, s, t)) + <u64>(<i64>1))))

cdef inline double cached_wd_scheduled_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_wd_scheduled_pp != t:
        s.value_wd_scheduled_pp = call_pure_wd_scheduled_pp(b, nd, s, t)
        s.time_wd_scheduled_pp = t
    return s.value_wd_scheduled_pp

cdef inline double call_pure_credit_rate_by_TERM_END(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_accrual = 0
    cdef double l_buff = 0
    cdef double l_cap = 0
    cdef double l_edge = 0
    cdef double l_perf = 0
    l_accrual = 1.0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_perf = cached_index_perf(b, nd, s, t)
    l_buff = ((s.k_buffer) * (l_accrual))
    if s.k_is_cap_crediting:
        l_cap = cached_cap_rate(b, nd, s, t)
        l_cap = (l_cap if s.k_is_uncapped else ((l_cap) * (l_accrual)))
        return (min_d(((s.k_participation) * (l_perf)), l_cap) if ((l_perf) >= (0.0)) else min_d(0.0, ((l_perf) + (l_buff))))
    else:
        if s.k_is_step_crediting:
            return (((cached_step_rate(b, nd, s, t)) * (l_accrual)) if ((l_perf) >= (0.0)) else min_d(0.0, ((l_perf) + (l_buff))))
        else:
            if s.k_is_edge_crediting:
                l_edge = ((cached_edge_rate(b, nd, s, t)) * (l_accrual))
                return (l_edge if ((l_perf) >= ((-(l_buff)))) else ((l_perf) + (l_buff)))
            else:
                if s.k_is_floor_crediting:
                    l_cap = cached_cap_rate(b, nd, s, t)
                    l_cap = (l_cap if s.k_is_uncapped else ((l_cap) * (l_accrual)))
                    return min_d(max_d(l_perf, (((-(s.k_floor_rate))) * (l_accrual))), l_cap)
                else:
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 27
                    return 0

cdef inline double cached_credit_rate_by_TERM_END(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_credit_rate_by_TERM_END != t:
        s.value_credit_rate_by_TERM_END = call_pure_credit_rate_by_TERM_END(b, nd, s, t)
        s.time_credit_rate_by_TERM_END = t
    return s.value_credit_rate_by_TERM_END

cdef inline double call_pure_mvr_at_term_start(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_k = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_k = (<i64>(<u64>(cached_term_start_month(b, nd, s, t)) - <u64>(lazy_constant_duration_mth_init(b, nd, s, 0))))
    if ((l_k) < (lazy_constant_t_entry(b, nd, s, 0))):
        return s.k_mvr_at_term_start_init
    return call_pure_market_state_MVR(b, nd, s, l_k)

cdef inline double cached_mvr_at_term_start(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mvr_at_term_start != t:
        s.value_mvr_at_term_start = call_pure_mvr_at_term_start(b, nd, s, t)
        s.time_mvr_at_term_start = t
    return s.value_mvr_at_term_start

cdef inline double call_pure_lapse_rate_sc_mult(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 1.0
    return (3.0 if ((cached_policy_year(b, nd, s, t)) == (s.k_lapse_shock_year)) else 1.0)

cdef inline double cached_lapse_rate_sc_mult(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_lapse_rate_sc_mult != t:
        s.value_lapse_rate_sc_mult = call_pure_lapse_rate_sc_mult(b, nd, s, t)
        s.time_lapse_rate_sc_mult = t
    return s.value_lapse_rate_sc_mult

cdef inline double call_keyed_surr_charge_rate_at(Book *b, i64 nd, State *s, i64 t, i64 p_cy) noexcept nogil:
    cdef i64 l_n = 0
    l_n = b.v_surr_charge_count
    if (((p_cy) < (<i64>0)) or ((p_cy) >= (l_n))):
        return 0.0
    return b.v_surr_charge_array[1 * ix_(&s.err, p_cy, 7)]

cdef inline double call_keyed_lapse_rate_base_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_i = 0
    cdef i64 l_n = 0
    cdef i64 l_row = 0
    l_n = b.v_lapse_table_count
    l_row = <i64>-1
    for l_i in range(<i64>0, l_n, 1):
        if ((b.v_lapse_years[1 * ix_(&s.err, l_i, 3)]) <= ((<double>(p_y)))):
            if (((l_row) < (<i64>0)) or ((b.v_lapse_years[1 * ix_(&s.err, l_i, 3)]) > (b.v_lapse_years[1 * ix_(&s.err, l_row, 3)]))):
                l_row = l_i
    if ((l_row) < (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 28
        return 0
    return b.v_lapse_rates[1 * ix_(&s.err, l_row, 3)]

cdef inline i64 call_keyed_opt_leg(Book *b, i64 nd, State *s, i64 t, i64 p_i) noexcept nogil:
    if s.k_is_cap_crediting:
        if ((p_i) == (<i64>0)):
            return <i64>0
        else:
            if ((p_i) == (<i64>1)):
                return <i64>1
            else:
                if ((p_i) == (<i64>2)):
                    return <i64>2
    else:
        if s.k_is_step_crediting:
            if ((p_i) == (<i64>0)):
                return <i64>5
            else:
                if ((p_i) == (<i64>1)):
                    return <i64>2
        else:
            if s.k_is_edge_crediting:
                if ((p_i) == (<i64>0)):
                    return <i64>6
                else:
                    if ((p_i) == (<i64>1)):
                        return <i64>2
            else:
                if s.k_is_floor_crediting:
                    if ((p_i) == (<i64>0)):
                        return <i64>0
                    else:
                        if ((p_i) == (<i64>1)):
                            return <i64>1
                        else:
                            if ((p_i) == (<i64>2)):
                                return <i64>3
                            else:
                                if ((p_i) == (<i64>3)):
                                    return <i64>4
                else:
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 29
                    return 0
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 29
    return 0

cdef inline double call_keyed_guar_min_rate(Book *b, i64 nd, State *s, i64 t, i64 p_kind) noexcept nogil:
    if ((p_kind) == (<i64>4)):
        return b.v_guar_min_cap[nd]
    else:
        if ((p_kind) == (<i64>5)):
            return b.v_guar_min_step[nd]
        else:
            if ((p_kind) == (<i64>6)):
                return b.v_guar_min_edge[nd]
            else:
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 30
                return 0

cdef inline double call_keyed_mort_rate_base_at(Book *b, i64 nd, State *s, i64 t, i64 p_a) noexcept nogil:
    cdef i64 l_s = 0
    l_s = s.k_mort_schedule
    if (((p_a) < (b.v_mort_age_firsts[1 * ix_(&s.err, l_s, 3)])) or ((p_a) > (b.v_mort_age_lasts[1 * ix_(&s.err, l_s, 3)])) or ((p_a) > (b.v_mort_age_held))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 31
        return 0
    return b.v_mort_rate_array[1 * ix_(&s.err, l_s, 3) + 1 * 3 * ix_(&s.err, p_a, 122)]

cdef inline double call_keyed_roll_share(Book *b, i64 nd, State *s, i64 t, i64 p_bucket) noexcept nogil:
    if ((p_bucket) == (<i64>0)):
        return 0.8500000000000001
    else:
        if ((p_bucket) == (<i64>1)):
            return 0.15
        else:
            if ((p_bucket) == (<i64>2)):
                return 0.0
            else:
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 32
                return 0

cdef inline double call_keyed_wd_amount_pm(Book *b, i64 nd, State *s, i64 t, i64 p_m) noexcept nogil:
    if (((p_m) < (<i64>0)) or ((p_m) > (b.v_wd_last_mth))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 33
        return 0
    return b.v_wd_amount_array[1 * ix_(&s.err, s.k_wd_schedule_number, 4) + 1 * 4 * ix_(&s.err, p_m, 1203)]

cdef inline void initialize(Book *b, i64 nd, State *s, i64 horizon) noexcept nogil:
    s.err = 0
    s.cell_error = 0
    s.time_surr_charge_rate = -1
    s.time_declared_cap_solved = -1
    s.time_edge_rate = -1
    s.time_deriv_proxy_factor = -1
    s.time_cap_rate = -1
    s.time_policy_year = -1
    s.time_inflation_factor = -1
    s.time_is_anniv = -1
    s.time_mort_rate = -1
    s.time_index_perf = -1
    s.time_market_state_DIV_YIELD = -1
    s.time_div_yield_at_term_start = -1
    s.time_tau = -1
    s.time_index_at_term_start = -1
    s.time_mvr = -1
    s.time_budget_amort_factor = -1
    s.time_opt_portfolio_at_CURRENT = -1
    s.time_lapse_rate = -1
    s.time_duration_mth = -1
    s.time_fixed_proxy_factor = -1
    s.time_risk_free = -1
    s.time_impl_vol_at_term_start = -1
    s.time_credit_rate_accrued = -1
    s.time_market_state_MVR = -1
    s.time_market_state_INDEX_LEVEL = -1
    s.time_premiums = -1
    s.time_credit_rate_term = -1
    s.time_step_rate = -1
    s.time_duration_eom = -1
    s.time_cap_calc_factor = -1
    s.time_term_elapsed_mth = -1
    s.time_credit_rate_by_PRORATED = -1
    s.time_trading_cost_factor = -1
    s.time_pols_new_biz = -1
    s.time_term_end_lapse_rate = -1
    s.time_iv_ratio = -1
    s.time_index_level = -1
    s.time_market_state_RISK_FREE = -1
    s.time_risk_free_at_term_start = -1
    s.time_cap_solved_at_start = -1
    s.time_lapse_rate_base = -1
    s.time_is_term_end = -1
    s.time_market_state_IMPL_VOL = -1
    s.time_lapse_iv_mult = -1
    s.time_age = -1
    s.time_opt_budget = -1
    s.time_premium_taxes = -1
    s.time_lapse_rate_mth = -1
    s.time_iv_factor = -1
    s.time_mort_rate_mth = -1
    s.time_opt_portfolio_abs_at_CURRENT = -1
    s.time_duration = -1
    s.time_term_start_month = -1
    s.time_is_active = -1
    s.time_opt_portfolio_at_UPDATED_EXPIRY = -1
    s.time_opt_portfolio_at_TERM_START = -1
    s.time_mva_factor = -1
    s.time_wd_scheduled_pp = -1
    s.time_credit_rate_by_TERM_END = -1
    s.time_mvr_at_term_start = -1
    s.time_lapse_rate_sc_mult = -1
    s.ready_opt_leg_count = False
    s.ready_duration_mth_init = False
    s.ready_age_at_entry = False
    s.ready_policy_term = False
    s.ready_maturity_mth = False
    s.ready_proj_len = False
    s.ready_pols_if_init = False
    s.ready_t_entry = False
    s.ready_term_years = False
    s.ready_opt_budget_target = False
    s.k_is_cap_crediting = constant_is_cap_crediting(b, nd, s, 0)
    s.k_is_edge_crediting = constant_is_edge_crediting(b, nd, s, 0)
    s.k_is_step_crediting = constant_is_step_crediting(b, nd, s, 0)
    s.k_is_floor_crediting = constant_is_floor_crediting(b, nd, s, 0)
    s.k_policy_count = constant_policy_count(b, nd, s, 0)
    s.k_mort_schedule = constant_mort_schedule(b, nd, s, 0)
    s.k_free_wd_remain_init = constant_free_wd_remain_init(b, nd, s, 0)
    s.k_av_pp_prev_anniv_init = constant_av_pp_prev_anniv_init(b, nd, s, 0)
    s.k_fixed_acct_pp_init = constant_fixed_acct_pp_init(b, nd, s, 0)
    s.k_is_straight_line = constant_is_straight_line(b, nd, s, 0)
    s.k_is_iv_portfolio = constant_is_iv_portfolio(b, nd, s, 0)
    s.k_wd_rate_ann = constant_wd_rate_ann(b, nd, s, 0)
    s.k_is_iv_notional = constant_is_iv_notional(b, nd, s, 0)
    s.k_is_uncapped = constant_is_uncapped(b, nd, s, 0)
    s.k_risk_free_at_term_start_init = constant_risk_free_at_term_start_init(b, nd, s, 0)
    s.k_cap_rate_init = constant_cap_rate_init(b, nd, s, 0)
    s.k_premium_pp = constant_premium_pp(b, nd, s, 0)
    s.k_acct_rate = constant_acct_rate(b, nd, s, 0)
    s.k_inv_amt_pp_init = constant_inv_amt_pp_init(b, nd, s, 0)
    s.k_nge_reset = constant_nge_reset(b, nd, s, 0)
    s.k_div_yield_at_term_start_init = constant_div_yield_at_term_start_init(b, nd, s, 0)
    s.k_lapse_shock_year = constant_lapse_shock_year(b, nd, s, 0)
    s.k_declared_edge = constant_declared_edge(b, nd, s, 0)
    s.k_declared_cap = constant_declared_cap(b, nd, s, 0)
    s.k_buffer = constant_buffer(b, nd, s, 0)
    s.k_floor_rate = constant_floor_rate(b, nd, s, 0)
    s.k_impl_vol_at_term_start_init = constant_impl_vol_at_term_start_init(b, nd, s, 0)
    s.k_is_iv_legacy = constant_is_iv_legacy(b, nd, s, 0)
    s.k_participation = constant_participation(b, nd, s, 0)
    s.k_scenario_number = constant_scenario_number(b, nd, s, 0)
    s.k_is_iv_delta = constant_is_iv_delta(b, nd, s, 0)
    s.k_is_updated_expiry = constant_is_updated_expiry(b, nd, s, 0)
    s.k_mvr_at_term_start_init = constant_mvr_at_term_start_init(b, nd, s, 0)
    s.k_wd_schedule_number = constant_wd_schedule_number(b, nd, s, 0)
    s.k_index_at_term_start_init = constant_index_at_term_start_init(b, nd, s, 0)
    s.k_declared_step = constant_declared_step(b, nd, s, 0)
    s.k_holding_acct_pp_init = constant_holding_acct_pp_init(b, nd, s, 0)
    s.k_rop_pp_init = constant_rop_pp_init(b, nd, s, 0)
    s.length = lazy_constant_proj_len(b, nd, s, 0)
    if not 0 <= s.length <= horizon:
        s.err |= 32


cdef inline void report_boundary(State *s, i64 tick, i64 horizon, double *out) noexcept nogil:
    if 0 <= tick - 0 < s.length:
        out[0 * horizon + tick - 0] += s.v_pols_if
    if 0 <= tick - 0 < s.length:
        out[1 * horizon + tick - 0] += s.v_premiums
    if 0 <= tick - 0 < s.length:
        out[2 * horizon + tick - 0] += s.v_withdrawals
    if 0 <= tick - 0 < s.length:
        out[3 * horizon + tick - 0] += s.v_claims_DEATH
    if 0 <= tick - 0 < s.length:
        out[4 * horizon + tick - 0] += s.v_claims_LAPSE
    if 0 <= tick - 0 < s.length:
        out[5 * horizon + tick - 0] += s.v_claims_MATURITY
    if 0 <= tick - 0 < s.length:
        out[6 * horizon + tick - 0] += s.v_expenses
    if 0 <= tick - 0 < s.length:
        out[7 * horizon + tick - 0] += s.v_premium_taxes
    if 0 <= tick - 0 < s.length:
        out[8 * horizon + tick - 0] += s.v_net_cf

cdef inline void decisions_boundary(State *s, i64 tick, i64 horizon, i64 *out) noexcept nogil:
    pass

cdef void project(Book *b, State *s, i64 nd, i64 horizon, double *out,
                  i64 *decisions) noexcept nogil:
    cdef i64 t, _mx_loop_N, _mx_loop_c0
    initialize(b, nd, s, horizon)
    if s.err:
        return
    _mx_loop_N = s.length
    for _mx_loop_c0 in range(0, _mx_loop_N, 1):
        s.done_death_ben_pp = False
        s.done_fixed_acct_pp_at_BEF_WD = False
        s.done_free_wd_allow = False
        s.done_free_wd_base = False
        s.done_holding_acct_pp_at_BEF_WD = False
        s.done_interim_value_pp_at_AFT_WD = False
        s.done_interim_value_pp_at_BEF_WD = False
        s.done_inv_amt_basis_pp = False
        s.done_inv_amt_pp_at_BEF_ROLL = False
        s.done_inv_amt_pp_at_BEF_WD = False
        s.done_pols_death = False
        s.done_pols_if_at_AFT_DECR = False
        s.done_pols_if_at_BEF_DECR = False
        s.done_pols_if_at_BEF_LAPSE = False
        s.done_pols_if_at_BEF_TERM_SURR = False
        s.done_pols_lapse = False
        s.done_pols_lapse_term = False
        s.done_pols_maturity = False
        s.done_roll_to_acct_pp_FIXED = False
        s.done_roll_to_acct_pp_HOLDING = False
        s.done_surr_charge_pp = False
        s.done_wd_behavioral_pp = False
        s.done_wd_charge_pp = False
        s.done_wd_pp = False
        t = _mx_loop_c0
        s.v_pols_if_at_BEF_NB = phase_pols_if_at_BEF_NB(b, nd, s, t)
        s.r_pols_if_at_BEF_NB[t & 1] = s.v_pols_if_at_BEF_NB
        t = _mx_loop_c0
        s.v_pols_if = phase_pols_if(b, nd, s, t)
        t = _mx_loop_c0
        s.v_expenses = phase_expenses(b, nd, s, t)
        t = _mx_loop_c0
        s.v_av_pp_at_BEF_WD = phase_av_pp_at_BEF_WD(b, nd, s, t)
        s.r_av_pp_at_BEF_WD[t & 15] = s.v_av_pp_at_BEF_WD
        t = _mx_loop_c0
        s.v_free_wd_avail = phase_free_wd_avail(b, nd, s, t)
        s.r_free_wd_avail[t & 1] = s.v_free_wd_avail
        t = _mx_loop_c0
        s.v_wd_excess_pp = phase_wd_excess_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_payment_pp = phase_wd_payment_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_bucket_value_pp_2 = phase_wd_bucket_value_pp_2(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_bucket_value_pp_0 = phase_wd_bucket_value_pp_0(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_bucket_value_pp_1 = phase_wd_bucket_value_pp_1(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_alloc_pp_FIXED = phase_wd_alloc_pp_FIXED(b, nd, s, t)
        t = _mx_loop_c0
        s.v_fixed_acct_pp = phase_fixed_acct_pp(b, nd, s, t)
        s.r_fixed_acct_pp[t & 1] = s.v_fixed_acct_pp
        t = _mx_loop_c0
        s.v_wd_alloc_pp_OPTION = phase_wd_alloc_pp_OPTION(b, nd, s, t)
        t = _mx_loop_c0
        s.v_inv_amt_pp = phase_inv_amt_pp(b, nd, s, t)
        s.r_inv_amt_pp[t & 1] = s.v_inv_amt_pp
        t = _mx_loop_c0
        s.v_wd_alloc_pp_HOLDING = phase_wd_alloc_pp_HOLDING(b, nd, s, t)
        t = _mx_loop_c0
        s.v_holding_acct_pp = phase_holding_acct_pp(b, nd, s, t)
        s.r_holding_acct_pp[t & 1] = s.v_holding_acct_pp
        t = _mx_loop_c0
        s.v_av_pp = phase_av_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_decr_DEATH = phase_pols_decr_DEATH(b, nd, s, t)
        t = _mx_loop_c0
        s.v_rop_pp = phase_rop_pp(b, nd, s, t)
        s.r_rop_pp[t & 1] = s.v_rop_pp
        t = _mx_loop_c0
        s.v_claim_pp_DEATH = phase_claim_pp_DEATH(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_DEATH = phase_claims_DEATH(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_free_pp = phase_wd_free_pp(b, nd, s, t)
        s.r_wd_free_pp[t & 1] = s.v_wd_free_pp
        t = _mx_loop_c0
        s.v_free_wd_remain = phase_free_wd_remain(b, nd, s, t)
        t = _mx_loop_c0
        s.v_surr_excess_pp = phase_surr_excess_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_surr_value_pp = phase_surr_value_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claim_pp_LAPSE = phase_claim_pp_LAPSE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_decr_LAPSE = phase_pols_decr_LAPSE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_LAPSE = phase_claims_LAPSE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_decr_MATURITY = phase_pols_decr_MATURITY(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claim_pp_MATURITY = phase_claim_pp_MATURITY(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_MATURITY = phase_claims_MATURITY(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_ALL = phase_claims_ALL(b, nd, s, t)
        t = _mx_loop_c0
        s.v_withdrawals = phase_withdrawals(b, nd, s, t)
        t = _mx_loop_c0
        s.v_net_cf = phase_net_cf(b, nd, s, t)
        t = _mx_loop_c0
        s.v_premiums = phase_premiums(b, nd, s, t)
        t = _mx_loop_c0
        s.v_premium_taxes = phase_premium_taxes(b, nd, s, t)
        report_boundary(s, _mx_loop_c0, horizon, out)
        if decisions != NULL:
            decisions_boundary(s, _mx_loop_c0, horizon, decisions)

ctypedef void (*ProjectionFn)(Book *, State *, i64, i64, double *, i64 *) noexcept nogil
cdef volatile ProjectionFn run_projection = project

QUANTITIES = ('pols_if', 'premiums', 'withdrawals', 'claims_death', 'claims_lapse', 'claims_maturity', 'expenses', 'premium_taxes', 'net_cf')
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
        if self.space.issue_age_min != 0:
            raise ValueError("Scheduled reference issue_age_min has changed")
        if self.space.issue_age_max != 111:
            raise ValueError("Scheduled reference issue_age_max has changed")
        if self.space.maturity_age != 90:
            raise ValueError("Scheduled reference maturity_age has changed")
        if self.space.maturity_min_years != 10:
            raise ValueError("Scheduled reference maturity_min_years has changed")
        if float(self.space.free_wd_rate).hex() != '0x1.999999999999ap-4':
            raise ValueError("Scheduled reference free_wd_rate has changed")
        if float(self.space.trading_cost_rate).hex() != '0x1.0624dd2f1a9fcp-10':
            raise ValueError("Scheduled reference trading_cost_rate has changed")
        if float(self.space.iv_credit_spread).hex() != '0x1.47ae147ae147bp-7':
            raise ValueError("Scheduled reference iv_credit_spread has changed")
        if float(self.space.iv_expense_rate).hex() != '0x1.0624dd2f1a9fcp-10':
            raise ValueError("Scheduled reference iv_expense_rate has changed")
        if float(self.space.earned_rate).hex() != '0x1.47ae147ae147bp-5':
            raise ValueError("Scheduled reference earned_rate has changed")
        if float(self.space.nge_spread).hex() != '0x1.6bb98c7e28241p-6':
            raise ValueError("Scheduled reference nge_spread has changed")
        if float(self.space.nge_cap_search_max).hex() != '0x1.4000000000000p+2':
            raise ValueError("Scheduled reference nge_cap_search_max has changed")
        if self.space.nge_solve_iter != 80:
            raise ValueError("Scheduled reference nge_solve_iter has changed")
        if float(self.space.declared_acct_rate).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference declared_acct_rate has changed")
        if float(self.space.guar_min_acct_rate).hex() != '0x1.47ae147ae147bp-7':
            raise ValueError("Scheduled reference guar_min_acct_rate has changed")
        if float(self.space.roll_renew_same).hex() != '0x1.999999999999ap-1':
            raise ValueError("Scheduled reference roll_renew_same has changed")
        if float(self.space.roll_transfer_other).hex() != '0x1.999999999999ap-5':
            raise ValueError("Scheduled reference roll_transfer_other has changed")
        if float(self.space.roll_transfer_fixed).hex() != '0x1.3333333333333p-3':
            raise ValueError("Scheduled reference roll_transfer_fixed has changed")
        if float(self.space.roll_transfer_holding).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference roll_transfer_holding has changed")
        if self.space.db_rop_max_issue_age != 80:
            raise ValueError("Scheduled reference db_rop_max_issue_age has changed")
        if float(self.space.mort_ae_factor).hex() != '0x1.0000000000000p+0':
            raise ValueError("Scheduled reference mort_ae_factor has changed")
        if float(self.space.iv_moneyness_floor).hex() != '0x1.0000000000000p-2':
            raise ValueError("Scheduled reference iv_moneyness_floor has changed")
        if float(self.space.lapse_shock_mult).hex() != '0x1.8000000000000p+1':
            raise ValueError("Scheduled reference lapse_shock_mult has changed")
        if float(self.space.lapse_rate_max).hex() != '0x1.0000000000000p-1':
            raise ValueError("Scheduled reference lapse_rate_max has changed")
        if float(self.space.term_end_lapse_free).hex() != '0x1.999999999999ap-4':
            raise ValueError("Scheduled reference term_end_lapse_free has changed")
        if float(self.space.term_end_lapse_charged).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference term_end_lapse_charged has changed")
        if float(self.space.expense_acq_rate).hex() != '0x1.eb851eb851eb8p-5':
            raise ValueError("Scheduled reference expense_acq_rate has changed")
        if float(self.space.expense_acq_fixed).hex() != '0x1.9000000000000p+7':
            raise ValueError("Scheduled reference expense_acq_fixed has changed")
        if float(self.space.expense_maint).hex() != '0x1.e000000000000p+5':
            raise ValueError("Scheduled reference expense_maint has changed")
        if float(self.space.inflation_rate).hex() != '0x1.999999999999ap-6':
            raise ValueError("Scheduled reference inflation_rate has changed")
        if float(self.space.premium_tax_rate).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference premium_tax_rate has changed")
        if self.space.BEF_NB != 0:
            raise ValueError("Scheduled reference BEF_NB has changed")
        if self.space.BEF_DECR != 1:
            raise ValueError("Scheduled reference BEF_DECR has changed")
        if self.space.BEF_LAPSE != 2:
            raise ValueError("Scheduled reference BEF_LAPSE has changed")
        if self.space.BEF_TERM_SURR != 3:
            raise ValueError("Scheduled reference BEF_TERM_SURR has changed")
        if self.space.AFT_DECR != 4:
            raise ValueError("Scheduled reference AFT_DECR has changed")
        if self.space.BEF_CREDIT != 5:
            raise ValueError("Scheduled reference BEF_CREDIT has changed")
        if self.space.BEF_ROLL != 6:
            raise ValueError("Scheduled reference BEF_ROLL has changed")
        if self.space.BEF_WD != 7:
            raise ValueError("Scheduled reference BEF_WD has changed")
        if self.space.AFT_WD != 8:
            raise ValueError("Scheduled reference AFT_WD has changed")
        if self.space.DEATH != 0:
            raise ValueError("Scheduled reference DEATH has changed")
        if self.space.LAPSE != 1:
            raise ValueError("Scheduled reference LAPSE has changed")
        if self.space.MATURITY != 2:
            raise ValueError("Scheduled reference MATURITY has changed")
        if self.space.ALL != 3:
            raise ValueError("Scheduled reference ALL has changed")
        if self.space.CAP != 4:
            raise ValueError("Scheduled reference CAP has changed")
        if self.space.STEP != 5:
            raise ValueError("Scheduled reference STEP has changed")
        if self.space.EDGE != 6:
            raise ValueError("Scheduled reference EDGE has changed")
        if self.space.OPTION != 0:
            raise ValueError("Scheduled reference OPTION has changed")
        if self.space.FIXED != 1:
            raise ValueError("Scheduled reference FIXED has changed")
        if self.space.HOLDING != 2:
            raise ValueError("Scheduled reference HOLDING has changed")
        if self.space.ATM_CALL != 0:
            raise ValueError("Scheduled reference ATM_CALL has changed")
        if self.space.OTM_CALL != 1:
            raise ValueError("Scheduled reference OTM_CALL has changed")
        if self.space.OTM_PUT != 2:
            raise ValueError("Scheduled reference OTM_PUT has changed")
        if self.space.ATM_PUT != 3:
            raise ValueError("Scheduled reference ATM_PUT has changed")
        if self.space.FLOOR_PUT != 4:
            raise ValueError("Scheduled reference FLOOR_PUT has changed")
        if self.space.STEP_BINARY != 5:
            raise ValueError("Scheduled reference STEP_BINARY has changed")
        if self.space.EDGE_BINARY != 6:
            raise ValueError("Scheduled reference EDGE_BINARY has changed")
        if self.space.CURRENT != 0:
            raise ValueError("Scheduled reference CURRENT has changed")
        if self.space.TERM_START != 1:
            raise ValueError("Scheduled reference TERM_START has changed")
        if self.space.UPDATED_EXPIRY != 2:
            raise ValueError("Scheduled reference UPDATED_EXPIRY has changed")
        if self.space.INDEX_LEVEL != 0:
            raise ValueError("Scheduled reference INDEX_LEVEL has changed")
        if self.space.MVR != 1:
            raise ValueError("Scheduled reference MVR has changed")
        if self.space.RISK_FREE != 2:
            raise ValueError("Scheduled reference RISK_FREE has changed")
        if self.space.DIV_YIELD != 3:
            raise ValueError("Scheduled reference DIV_YIELD has changed")
        if self.space.IMPL_VOL != 4:
            raise ValueError("Scheduled reference IMPL_VOL has changed")
        if self.space.TERM_END != 0:
            raise ValueError("Scheduled reference TERM_END has changed")
        if self.space.PRORATED != 1:
            raise ValueError("Scheduled reference PRORATED has changed")
        if self.space.math is not math:
            raise ValueError("Scheduled reference math has changed")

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
        array = np.require(self.data.age_at_entry_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for age_at_entry_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_age_at_entry_ok = <const i64 *>&storage[0]
        array = np.require(self.data.av_pp_prev_anniv_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for av_pp_prev_anniv_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_av_pp_prev_anniv_init = <const double *>&storage[0]
        array = np.require(self.data.buffer(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for buffer")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_buffer = <const double *>&storage[0]
        array = np.require(self.data.cap_rate_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for cap_rate_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cap_rate_init = <const double *>&storage[0]
        self.book.v_cap_uncapped = self.data.cap_uncapped()
        array = np.require(self.data.declared_cap(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for declared_cap")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_declared_cap = <const double *>&storage[0]
        array = np.require(self.data.declared_edge(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for declared_edge")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_declared_edge = <const double *>&storage[0]
        array = np.require(self.data.declared_step(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for declared_step")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_declared_step = <const double *>&storage[0]
        array = np.require(self.data.div_yield_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (14, 1203):
            raise ValueError("Invalid table shape for div_yield_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_div_yield_array = <const double *>&storage[0]
        array = np.require(self.data.div_yield_at_term_start_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for div_yield_at_term_start_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_div_yield_at_term_start_init = <const double *>&storage[0]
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
        array = np.require(self.data.fixed_acct_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for fixed_acct_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_fixed_acct_pp_init = <const double *>&storage[0]
        array = np.require(self.data.floor_rate(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for floor_rate")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_floor_rate = <const double *>&storage[0]
        array = np.require(self.data.free_wd_remain_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for free_wd_remain_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_free_wd_remain_init = <const double *>&storage[0]
        array = np.require(self.data.guar_min_cap(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for guar_min_cap")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_guar_min_cap = <const double *>&storage[0]
        array = np.require(self.data.guar_min_edge(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for guar_min_edge")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_guar_min_edge = <const double *>&storage[0]
        array = np.require(self.data.guar_min_step(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for guar_min_step")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_guar_min_step = <const double *>&storage[0]
        array = np.require(self.data.holding_acct_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for holding_acct_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_holding_acct_pp_init = <const double *>&storage[0]
        array = np.require(self.data.impl_vol_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (14, 1203):
            raise ValueError("Invalid table shape for impl_vol_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_impl_vol_array = <const double *>&storage[0]
        array = np.require(self.data.impl_vol_at_term_start_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for impl_vol_at_term_start_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_impl_vol_at_term_start_init = <const double *>&storage[0]
        array = np.require(self.data.index_at_term_start_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for index_at_term_start_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_index_at_term_start_init = <const double *>&storage[0]
        array = np.require(self.data.index_level_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (14, 1203):
            raise ValueError("Invalid table shape for index_level_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_index_level_array = <const double *>&storage[0]
        array = np.require(self.data.inv_amt_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for inv_amt_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_inv_amt_pp_init = <const double *>&storage[0]
        array = np.require(self.data.is_cap_crediting(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_cap_crediting")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_cap_crediting = <const i64 *>&storage[0]
        array = np.require(self.data.is_edge_crediting(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_edge_crediting")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_edge_crediting = <const i64 *>&storage[0]
        array = np.require(self.data.is_floor_crediting(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_floor_crediting")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_floor_crediting = <const i64 *>&storage[0]
        array = np.require(self.data.is_iv_delta(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_iv_delta")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_iv_delta = <const i64 *>&storage[0]
        array = np.require(self.data.is_iv_legacy(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_iv_legacy")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_iv_legacy = <const i64 *>&storage[0]
        array = np.require(self.data.is_iv_notional(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_iv_notional")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_iv_notional = <const i64 *>&storage[0]
        array = np.require(self.data.is_iv_portfolio(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_iv_portfolio")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_iv_portfolio = <const i64 *>&storage[0]
        array = np.require(self.data.is_step_crediting(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_step_crediting")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_step_crediting = <const i64 *>&storage[0]
        array = np.require(self.data.is_straight_line(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_straight_line")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_straight_line = <const i64 *>&storage[0]
        array = np.require(self.data.is_uncapped(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_uncapped")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_uncapped = <const i64 *>&storage[0]
        array = np.require(self.data.is_updated_expiry(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_updated_expiry")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_updated_expiry = <const i64 *>&storage[0]
        array = np.require(self.data.lapse_rates(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3,):
            raise ValueError("Invalid table shape for lapse_rates")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_lapse_rates = <const double *>&storage[0]
        self.book.v_lapse_table_count = self.data.lapse_table_count()
        array = np.require(self.data.lapse_years(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3,):
            raise ValueError("Invalid table shape for lapse_years")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_lapse_years = <const double *>&storage[0]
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
        array = np.require(self.data.mort_rate_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3, 122):
            raise ValueError("Invalid table shape for mort_rate_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_rate_array = <const double *>&storage[0]
        array = np.require(self.data.mort_schedule(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for mort_schedule")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_schedule = <const i64 *>&storage[0]
        array = np.require(self.data.mvr_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (14, 1203):
            raise ValueError("Invalid table shape for mvr_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mvr_array = <const double *>&storage[0]
        array = np.require(self.data.mvr_at_term_start_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for mvr_at_term_start_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mvr_at_term_start_init = <const double *>&storage[0]
        array = np.require(self.data.nge_reset(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for nge_reset")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_nge_reset = <const i64 *>&storage[0]
        array = np.require(self.data.participation(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for participation")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_participation = <const double *>&storage[0]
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
        array = np.require(self.data.risk_free_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (14, 1203):
            raise ValueError("Invalid table shape for risk_free_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_risk_free_array = <const double *>&storage[0]
        array = np.require(self.data.risk_free_at_term_start_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for risk_free_at_term_start_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_risk_free_at_term_start_init = <const double *>&storage[0]
        array = np.require(self.data.rop_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for rop_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_rop_pp_init = <const double *>&storage[0]
        array = np.require(self.data.scenario_first_mths(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (14,):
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
        array = np.require(self.data.surr_charge_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (7,):
            raise ValueError("Invalid table shape for surr_charge_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_surr_charge_array = <const double *>&storage[0]
        self.book.v_surr_charge_count = self.data.surr_charge_count()
        array = np.require(self.data.term_years(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for term_years")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_term_years = <const i64 *>&storage[0]
        array = np.require(self.data.term_years_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for term_years_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_term_years_ok = <const i64 *>&storage[0]
        array = np.require(self.data.wd_amount_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (4, 1203):
            raise ValueError("Invalid table shape for wd_amount_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wd_amount_array = <const double *>&storage[0]
        self.book.v_wd_last_mth = self.data.wd_last_mth()
        array = np.require(self.data.wd_rate_ann(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for wd_rate_ann")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wd_rate_ann = <const double *>&storage[0]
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
        out = np.zeros((9, 373), dtype=np.float64)
        cdef double[:, ::1] view = out
        for item in range(count):
            run_projection(&self.book, &state, item % self.book.nrows, 373, &view[0, 0], NULL)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        return out

    def shipped(self, bint include_decisions=False):
        cdef State state
        cdef i64 item
        cdef i64 *trace = NULL
        cdef i64[:, :, ::1] discrete
        self.check_ready()
        out = np.zeros((self.book.nrows, 9, 373), dtype=np.float64)
        cdef double[:, :, ::1] view = out
        if include_decisions:
            decisions = np.zeros((self.book.nrows, 0, 373), dtype=np.int64)
            discrete = decisions
        for item in range(self.book.nrows):
            if include_decisions and 0:
                trace = &discrete[item, 0, 0]
            run_projection(&self.book, &state, item, 373, &view[item, 0, 0], trace)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        if include_decisions:
            return out, decisions
        return out
