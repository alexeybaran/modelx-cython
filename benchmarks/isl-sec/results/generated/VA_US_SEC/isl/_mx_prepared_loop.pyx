# cython: language_level=3, cdivision=True, boundscheck=False, wraparound=False
# distutils: language = c++
import numpy as np
from VA_US_SEC_nomx_cy._mx_classes cimport _c_Projection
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
    const double * v_adj_pp_init
    const i64 * v_age_at_entry
    const double * v_alloc_array
    const double * v_bb_pp_init
    const i64 * v_bonus_end_init
    const i64 * v_cdsc_last_years
    const i64 * v_cdsc_number
    const double * v_cmt10_array
    const i64 * v_duration_mth
    const double * v_free_wd_used_cum_pp_ytd_init
    const double * v_fund_expense_array
    const i64 * v_fund_held
    const i64 * v_fund_set_number
    const i64 * v_fund_sub_count
    const i64 * v_fund_sub_id_last
    const i64 * v_fund_sub_ids
    const i64 * v_gawa_grid_number
    const i64 * v_gawa_last_band
    const double * v_gawa_pct_array
    const double * v_gawa_pct_init
    const i64 * v_gawa_pct_zero_by_point
    const double * v_gawa_pp_init
    const double * v_gmdb_dfd_acc_pp_ytd_init
    const double * v_gmdb_factor_acc_ytd_init
    const double * v_gwb_pp_init
    const i64 * v_has_wd_init
    const i64 * v_is_fee_reset_none
    const i64 * v_is_fee_reset_quinquennial
    const i64 * v_is_fee_reset_vix
    const i64 * v_is_gmdb_basic
    const i64 * v_is_gmdb_ratchet
    const i64 * v_is_gmdb_rollup
    const i64 * v_is_rollup_cmt_linked
    const i64 * v_is_rollup_fixed
    const i64 * v_is_stepup_annual
    const i64 * v_is_stepup_highest_quarterly
    i64 v_mort_age_base
    const i64 * v_mort_age_firsts
    const i64 * v_mort_age_lasts
    i64 v_mort_last_age
    const i64 * v_mort_schedule
    const double * v_mort_table_array
    const double * v_np_pp_init
    const double * v_phi_glwb_init
    const i64 * v_point_id
    const double * v_policy_count
    const double * v_prem_amount_array
    const double * v_premium
    const double * v_premium_tax_rate
    const i64 * v_rate_first_mths
    const i64 * v_rate_scenario_number
    const double * v_rb_pp_init
    const double * v_rb_pp_prev_anniv_init
    i64 v_read_last_age
    i64 v_read_last_mth
    i64 v_read_last_sub_id
    const double * v_return_array
    const i64 * v_return_first_mths
    const i64 * v_return_scenario_number
    const double * v_rp_pp_init
    const double * v_sa_pp_init_array
    const double * v_stepup_base_pp_ytd_init
    const double * v_sum_wd_pp_ytd_init
    const double * v_surr_charge_rate_array
    const i64 * v_txn_number
    const double * v_vix_sq_array
    const double * v_wd_amount_array
    const double * v_wd_intensity
    const i64 * v_wd_start_age
    const i64 * v_wd_this_year_init

cdef struct State:
    i64 length, err, cell_error
    double k_premium_tax_rate
    i64 k_duration_mth_init
    double k_gawa_pct_init
    i64 k_age_at_entry
    i64 k_policy_term
    i64 k_maturity_mth
    double k_phi_glwb_init
    i64 k_fund_set_number
    i64 k_subaccount_count
    double k_av_pp_init
    bint k_is_fee_reset_vix
    bint k_is_gmdb_rollup
    double k_stepup_base_pp_ytd_init
    bint k_is_stepup_highest_quarterly
    bint k_is_gmdb_ratchet
    bint k_has_wd_init
    i64 k_proj_len
    bint ready_proj_len
    i64 k_gwb_adj_year
    bint k_is_inforce
    i64 k_t_entry
    double k_policy_count
    double k_pols_if_init
    double k_rollup_pct
    bint k_forlife_flag
    double k_gmdb_factor_acc_ytd_init
    i64 k_rate_scenario_number
    double k_adj_pp_init
    double k_bb_pp_init
    double k_sum_wd_pp_ytd_init
    i64 k_return_scenario_number
    double k_np_pp_init
    bint k_is_gmdb_basic
    i64 k_mort_schedule
    bint k_is_stepup_annual
    bint k_is_fee_reset_none
    double k_wd_intensity
    bint k_is_fee_reset_quinquennial
    i64 k_gawa_grid_number
    i64 k_point_id
    double k_gwb_pp_init
    i64 k_wd_start_age
    bint k_is_rollup_cmt_linked
    i64 k_txn_number
    bint k_wd_this_year_init
    double k_rp_pp_init
    i64 k_bonus_end_init
    i64 k_cdsc_number
    double k_rb_pp_init
    double k_gmdb_dfd_acc_pp_ytd_init
    double k_premium_single
    bint k_is_rollup_fixed
    double k_gawa_pp_init
    double k_rb_pp_prev_anniv_init
    double k_free_wd_used_cum_pp_ytd_init
    i64 v_duration_mth
    i64 r_duration_mth[16]
    bint v_is_active
    bint r_is_active[16]
    bint v_depleted_open
    bint v_is_year_start
    i64 v_duration
    i64 v_age
    bint v_is_wd_month
    double v_wd_scheduled_pp
    bint v_is_wd_taken
    i64 v_policy_year
    bint v_wd_in_year
    bint r_wd_in_year[16]
    double v_lapse_wd_factor
    double v_lapse_rate
    double v_lapse_rate_mth
    double v_pols_if_at_BEF_NB
    double r_pols_if_at_BEF_NB[2]
    double v_pols_if_at_BEF_DECR
    double r_pols_if_at_BEF_DECR[2]
    double v_pols_if
    double v_withdrawals
    double r_withdrawals[2]
    bint v_is_quarterly_anniv
    bint v_is_first_wd
    double v_prem_scheduled_pp
    double v_premium_pp
    double r_premium_pp[16]
    double v_prem_to_av_pp
    double v_gwb_pp_at_BEF_WD
    double v_gawa_pp_at_BEF_WD
    double v_wd_limit_pp
    double v_wd_glwb_pp
    double v_wd_pp_due
    double v_sa_pos_at_1_BEF_WD
    double v_sa_pos_at_0_BEF_WD
    double v_av_pp_at_BEF_WD
    double v_wd_pp
    double v_sum_wd_pp
    double r_sum_wd_pp[2]
    double v_wd_excess_pp
    double v_wd_nonexcess_pp
    double v_cv_pre_excess_pp
    double v_excess_factor
    double v_gwb_pp_at_BEF_ANNIV
    i64 v_contract_quarter
    i64 r_contract_quarter[2]
    double v_phi_glwb_vix_at
    double r_phi_glwb_vix_at[2]
    double v_phi_glwb
    double v_fee_glwb_pp_due
    double v_sa_pos_at_0_BEF_FEE
    double v_sa_pos_at_1_BEF_FEE
    double v_av_pp_at_BEF_FEE
    double v_phi_gmdb
    double v_rb_pp_at_BEF_ANNIV
    double v_fee_gmdb_pp_due
    bint v_is_anniv
    double v_maint_fee_pp_due
    double v_charge_pp_due
    double v_charge_scale
    double v_charge_pp
    double v_sa_pos_1
    double r_sa_pos_1[2]
    double v_sa_pos_0
    double r_sa_pos_0[2]
    double v_fee_gmdb_pp
    double r_fee_gmdb_pp[16]
    double v_free_wd_allow
    double v_free_wd_avail
    double v_wd_free_pp
    double v_free_wd_used_cum_pp
    double r_free_wd_used_cum_pp[2]
    double v_rp_reduction_pp
    double v_rp_pp
    double r_rp_pp[2]
    double v_av_pp
    double r_av_pp[16]
    double v_surr_free_pp
    double v_surr_chargeable_pp
    double v_surr_charge_rate
    double v_surr_charge_pp
    double v_surr_benefit_pp
    double v_claim_pp_LAPSE
    double r_claim_pp_LAPSE[16]
    double v_claim_pp_MATURITY
    double r_claim_pp_MATURITY[16]
    double v_wd_exempt_pp
    double v_wd_chargeable_pp
    double v_wd_charge_pp
    double v_wd_payment_pp
    double r_wd_payment_pp[16]
    bint v_is_gwb_adj_date
    bint v_has_wd_by
    bint r_has_wd_by[2]
    double v_rollup_rate
    i64 v_year_open_mth
    double v_rb_pp_at_BEF_WD
    double v_rb_entry_bef_wd
    double r_rb_entry_bef_wd[2]
    double v_rb_prior_anniv_pp
    double v_gmdb_allow_pp
    double v_gmdb_wd_dfd_pp
    double v_gmdb_dfd_acc_pp
    double r_gmdb_dfd_acc_pp[2]
    double v_gmdb_wd_excess_pp
    double v_gmdb_wd_factor
    double v_gmdb_factor_acc
    double r_gmdb_factor_acc[2]
    i64 v_age_at_anniv
    double v_rb_pp
    double r_rb_pp[16]
    double v_np_pp
    double r_np_pp[2]
    double v_gmdb_guarantee_pp
    double v_moneyness_gmdb
    double v_adj_pp_bef_anniv
    double v_bb_pp_bef_anniv
    double v_bonus_pp
    double v_gwb_pp_aft_bonus
    double v_stepup_base_pp
    double v_gwb_pp_aft_stepup
    bint v_depleted_flag
    bint r_depleted_flag[2]
    double v_glwb_payment_pp
    double r_glwb_payment_pp[16]
    double v_gwb_pp
    double r_gwb_pp[2]
    double v_moneyness_glwb
    double v_lapse_dyn_mult
    double r_lapse_dyn_mult[16]
    double v_gawa_pp_at_BEF_ANNIV
    double v_gawa_pct_fixed
    double r_gawa_pct_fixed[2]
    bint v_is_stepup
    double v_gawa_pp
    double r_gawa_pp[2]
    double v_bb_pp
    double r_bb_pp[2]
    i64 v_bonus_end
    i64 r_bonus_end[2]
    double v_db_pp
    double v_claim_pp_DEATH
    double r_claim_pp_DEATH[16]
    double v_adj_pp
    double r_adj_pp[2]
    double v_fee_glwb_pp
    double r_fee_glwb_pp[16]
    double v_maint_fee_pp
    double r_maint_fee_pp[16]
    double v_sa_pos_at_0_BEF_INV
    double v_sa_pos_at_1_BEF_INV
    double v_asset_charge_pp
    double r_asset_charge_pp[16]
    double v_mort_rate
    double v_mort_rate_mth
    double r_mort_rate_mth[16]
    double v_premiums
    double r_premiums[2]
    double v_commissions
    double r_commissions[2]
    double v_premium_taxes
    double r_premium_taxes[2]
    double v_pols_death
    double v_pols_decr_DEATH
    double v_claims_DEATH
    double r_claims_DEATH[2]
    double v_fees_gmdb
    double v_fees_glwb
    double v_maint_fees
    double v_asset_charges
    double v_charge_income
    double r_charge_income[2]
    double v_expenses
    double r_expenses[2]
    double v_pols_lapse
    double v_pols_decr_LAPSE
    double v_claims_LAPSE
    double v_pols_if_at_AFT_DECR
    double v_pols_maturity
    double v_pols_decr_MATURITY
    double v_claims_MATURITY
    double v_claims_ALL
    double v_net_cf
    double v_lapse_rate_base
    double r_lapse_rate_base[16]
    double v_glwb_payments
    double r_glwb_payments[2]
    double v_pols_if_at_BEF_LAPSE
    double r_pols_if_at_BEF_LAPSE[2]
    double v_pols_new_biz
    double r_pols_new_biz[16]
    i64 v_anniv_mth
    i64 r_anniv_mth[16]
    i64 time_cmt10
    double value_cmt10
    i64 time_scenario_rate_CMT10
    double value_scenario_rate_CMT10
    i64 time_inflation_factor
    double value_inflation_factor
    i64 time_scenario_rate_VIX_SQ
    double value_scenario_rate_VIX_SQ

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

cdef inline bint h_wd_in_year(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 11:
        s.err |= 16
        return 0
    return s.r_wd_in_year[month & 15]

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

cdef inline double h_withdrawals(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_withdrawals[month & 1]

cdef inline double h_premium_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 10:
        s.err |= 16
        return 0
    return s.r_premium_pp[month & 15]

cdef inline double h_sum_wd_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_sum_wd_pp[month & 1]

cdef inline i64 h_contract_quarter(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_contract_quarter[month & 1]

cdef inline double h_phi_glwb_vix_at(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_phi_glwb_vix_at[month & 1]

cdef inline double h_sa_pos_1(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_sa_pos_1[month & 1]

cdef inline double h_sa_pos_0(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_sa_pos_0[month & 1]

cdef inline double h_fee_gmdb_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 10:
        s.err |= 16
        return 0
    return s.r_fee_gmdb_pp[month & 15]

cdef inline double h_free_wd_used_cum_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_free_wd_used_cum_pp[month & 1]

cdef inline double h_rp_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_rp_pp[month & 1]

cdef inline double h_av_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 11:
        s.err |= 16
        return 0
    return s.r_av_pp[month & 15]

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

cdef inline double h_wd_payment_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 10:
        s.err |= 16
        return 0
    return s.r_wd_payment_pp[month & 15]

cdef inline bint h_has_wd_by(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_has_wd_by[month & 1]

cdef inline double h_rb_entry_bef_wd(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_rb_entry_bef_wd[month & 1]

cdef inline double h_gmdb_dfd_acc_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_gmdb_dfd_acc_pp[month & 1]

cdef inline double h_gmdb_factor_acc(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_gmdb_factor_acc[month & 1]

cdef inline double h_rb_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_rb_pp[month & 15]

cdef inline double h_np_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_np_pp[month & 1]

cdef inline bint h_depleted_flag(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_depleted_flag[month & 1]

cdef inline double h_glwb_payment_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 10:
        s.err |= 16
        return 0
    return s.r_glwb_payment_pp[month & 15]

cdef inline double h_gwb_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_gwb_pp[month & 1]

cdef inline double h_lapse_dyn_mult(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 11:
        s.err |= 16
        return 0
    return s.r_lapse_dyn_mult[month & 15]

cdef inline double h_gawa_pct_fixed(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_gawa_pct_fixed[month & 1]

cdef inline double h_gawa_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_gawa_pp[month & 1]

cdef inline double h_bb_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_bb_pp[month & 1]

cdef inline i64 h_bonus_end(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_bonus_end[month & 1]

cdef inline double h_claim_pp_DEATH(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 10:
        s.err |= 16
        return 0
    return s.r_claim_pp_DEATH[month & 15]

cdef inline double h_adj_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_adj_pp[month & 1]

cdef inline double h_fee_glwb_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 10:
        s.err |= 16
        return 0
    return s.r_fee_glwb_pp[month & 15]

cdef inline double h_maint_fee_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 10:
        s.err |= 16
        return 0
    return s.r_maint_fee_pp[month & 15]

cdef inline double h_asset_charge_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 10:
        s.err |= 16
        return 0
    return s.r_asset_charge_pp[month & 15]

cdef inline double h_mort_rate_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 11:
        s.err |= 16
        return 0
    return s.r_mort_rate_mth[month & 15]

cdef inline double h_premiums(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_premiums[month & 1]

cdef inline double h_commissions(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_commissions[month & 1]

cdef inline double h_premium_taxes(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_premium_taxes[month & 1]

cdef inline double h_claims_DEATH(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_claims_DEATH[month & 1]

cdef inline double h_charge_income(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_charge_income[month & 1]

cdef inline double h_expenses(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_expenses[month & 1]

cdef inline double h_lapse_rate_base(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 11:
        s.err |= 16
        return 0
    return s.r_lapse_rate_base[month & 15]

cdef inline double h_glwb_payments(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_glwb_payments[month & 1]

cdef inline double h_pols_if_at_BEF_LAPSE(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_pols_if_at_BEF_LAPSE[month & 1]

cdef inline double h_pols_new_biz(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 11:
        s.err |= 16
        return 0
    return s.r_pols_new_biz[month & 15]

cdef inline i64 h_anniv_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 11:
        s.err |= 16
        return 0
    return s.r_anniv_mth[month & 15]
cdef inline double constant_premium_tax_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_premium_tax_rate[nd]

cdef inline i64 constant_duration_mth_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_duration_mth[nd]

cdef inline double constant_gawa_pct_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_gawa_pct_init[nd]

cdef inline i64 constant_age_at_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_age_at_entry[nd]

cdef inline i64 constant_policy_term(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(<i64>120) - <u64>(s.k_age_at_entry)))

cdef inline i64 constant_maturity_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(<i64>12) * <u64>(s.k_policy_term)))

cdef inline double constant_phi_glwb_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_phi_glwb_init[nd]

cdef inline i64 constant_fund_set_number(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_fund_set_number[nd]

cdef inline i64 constant_subaccount_count(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_fund_sub_count[1 * ix_(&s.err, s.k_fund_set_number, 2)]

cdef inline double constant_av_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_total = 0
    l_total = 0.0
    if ((<i64>0) < (s.k_subaccount_count)):
        l_total = ((l_total) + (call_keyed_sa_pp_init(b, nd, s, t, call_keyed_subaccount_id(b, nd, s, t, <i64>0))))
    if ((<i64>1) < (s.k_subaccount_count)):
        l_total = ((l_total) + (call_keyed_sa_pp_init(b, nd, s, t, call_keyed_subaccount_id(b, nd, s, t, <i64>1))))
    return l_total

cdef inline bint constant_is_fee_reset_vix(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_fee_reset_vix[nd]) != (<i64>0))

cdef inline bint constant_is_gmdb_rollup(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_gmdb_rollup[nd]) != (<i64>0))

cdef inline double constant_stepup_base_pp_ytd_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_stepup_base_pp_ytd_init[nd]

cdef inline bint constant_is_stepup_highest_quarterly(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_stepup_highest_quarterly[nd]) != (<i64>0))

cdef inline bint constant_is_gmdb_ratchet(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_gmdb_ratchet[nd]) != (<i64>0))

cdef inline bint constant_has_wd_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_has_wd_init[nd]) != (<i64>0))

cdef inline i64 constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_curr = 0
    cdef i64 l_d = 0
    cdef double l_hi = 0
    cdef double l_lo = 0
    cdef i64 l_n = 0
    cdef double l_threshold = 0
    cdef i64 l_top = 0
    cdef i64 l_x = 0
    l_x = s.k_age_at_entry
    if ((l_x) < (<i64>35)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    else:
        if ((l_x) > (<i64>85)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 1
            return 0
        else:
            if ((l_x) > (<i64>80)):
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 1
                return 0
            else:
                if ((s.k_is_gmdb_rollup or s.k_is_gmdb_ratchet) and ((l_x) > (<i64>79))):
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 1
                    return 0
                else:
                    l_top = b.v_fund_sub_id_last[1 * ix_(&s.err, s.k_fund_set_number, 2)]
                    if ((l_top) > (<i64>9)):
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
                                l_d = s.k_duration_mth_init
                                if ((l_d) <= (<i64>0)):
                                    return l_n
                                else:
                                    l_threshold = 0.005
                                    if (((s.k_av_pp_init) <= (l_threshold)) and (not (((fabs(s.k_av_pp_init)) <= (1e-08))))):
                                        s.err |= 8
                                        if not s.cell_error:
                                            s.cell_error = 1
                                        return 0
                                    else:
                                        if ((not (s.k_has_wd_init)) and (not (((s.k_av_pp_init) <= (l_threshold)))) and ((s.k_gawa_pct_init) > (0.0))):
                                            s.err |= 8
                                            if not s.cell_error:
                                                s.cell_error = 1
                                            return 0
                                        else:
                                            if ((not (s.k_has_wd_init)) and ((s.k_av_pp_init) <= (l_threshold)) and ((s.k_gawa_pct_init) == (0.0)) and ((b.v_gawa_pct_zero_by_point[nd]) == (<i64>0))):
                                                s.err |= 8
                                                if not s.cell_error:
                                                    s.cell_error = 1
                                                return 0
                                            else:
                                                if (s.k_is_stepup_highest_quarterly and ((mod_i_(&s.err, l_d, <i64>12)) >= (<i64>3)) and (not (((s.k_av_pp_init) <= (l_threshold)))) and (not (((s.k_stepup_base_pp_ytd_init) > (l_threshold))))):
                                                    s.err |= 8
                                                    if not s.cell_error:
                                                        s.cell_error = 1
                                                    return 0
                                                else:
                                                    l_curr = 0.0125
                                                    l_lo = 0.006
                                                    l_hi = 0.025
                                                    if (s.k_is_fee_reset_vix and (((<i64>3) <= (l_d)) and ((l_d) < (<i64>6))) and ((s.k_phi_glwb_init) != (l_curr))):
                                                        s.err |= 8
                                                        if not s.cell_error:
                                                            s.cell_error = 1
                                                        return 0
                                                    else:
                                                        if (s.k_is_fee_reset_vix and ((l_d) >= (<i64>6)) and (not ((((s.k_phi_glwb_init) <= (l_hi)) and (((s.k_phi_glwb_init) >= (l_lo)) or (not ((((l_curr) >= (l_lo)) and ((l_lo) <= (l_hi)))))))))):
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

cdef inline i64 constant_gwb_adj_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_i(<i64>12, (<i64>(<u64>(<i64>70) - <u64>(s.k_age_at_entry))))

cdef inline bint constant_is_inforce(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.k_duration_mth_init) > (<i64>0))

cdef inline i64 constant_t_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_i(<i64>0, (<i64>(0 - <u64>(s.k_duration_mth_init))))

cdef inline double constant_policy_count(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_count[nd]

cdef inline double constant_pols_if_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.k_duration_mth_init) > (<i64>0)) else 0.0)

cdef inline double constant_rollup_pct(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((s.k_age_at_entry) >= (<i64>70)):
        return 0.05
    else:
        return 0.06

cdef inline bint constant_forlife_flag(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.k_age_at_entry) >= (<i64>60))

cdef inline double constant_gmdb_factor_acc_ytd_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_gmdb_factor_acc_ytd_init[nd]

cdef inline i64 constant_rate_scenario_number(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_rate_scenario_number[nd]

cdef inline double constant_adj_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_adj_pp_init[nd]

cdef inline double constant_bb_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_bb_pp_init[nd]

cdef inline double constant_sum_wd_pp_ytd_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_sum_wd_pp_ytd_init[nd]

cdef inline i64 constant_return_scenario_number(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_return_scenario_number[nd]

cdef inline double constant_np_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_np_pp_init[nd]

cdef inline bint constant_is_gmdb_basic(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_gmdb_basic[nd]) != (<i64>0))

cdef inline i64 constant_mort_schedule(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_mort_schedule[nd]

cdef inline bint constant_is_stepup_annual(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_stepup_annual[nd]) != (<i64>0))

cdef inline bint constant_is_fee_reset_none(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_fee_reset_none[nd]) != (<i64>0))

cdef inline double constant_wd_intensity(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_wd_intensity[nd]

cdef inline bint constant_is_fee_reset_quinquennial(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_fee_reset_quinquennial[nd]) != (<i64>0))

cdef inline i64 constant_gawa_grid_number(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_gawa_grid_number[nd]

cdef inline i64 constant_point_id(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_point_id[nd]

cdef inline double constant_gwb_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_gwb_pp_init[nd]

cdef inline i64 constant_wd_start_age(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_wd_start_age[nd]

cdef inline bint constant_is_rollup_cmt_linked(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_rollup_cmt_linked[nd]) != (<i64>0))

cdef inline i64 constant_txn_number(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_txn_number[nd]

cdef inline bint constant_wd_this_year_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_wd_this_year_init[nd]) != (<i64>0))

cdef inline double constant_rp_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_rp_pp_init[nd]

cdef inline i64 constant_bonus_end_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_bonus_end_init[nd]

cdef inline i64 constant_cdsc_number(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_cdsc_number[nd]

cdef inline double constant_rb_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_rb_pp_init[nd]

cdef inline double constant_gmdb_dfd_acc_pp_ytd_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_gmdb_dfd_acc_pp_ytd_init[nd]

cdef inline double constant_premium_single(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_premium[nd]

cdef inline bint constant_is_rollup_fixed(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_rollup_fixed[nd]) != (<i64>0))

cdef inline double constant_gawa_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_gawa_pp_init[nd]

cdef inline double constant_rb_pp_prev_anniv_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_rb_pp_prev_anniv_init[nd]

cdef inline double constant_free_wd_used_cum_pp_ytd_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_free_wd_used_cum_pp_ytd_init[nd]

cdef inline i64 phase_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline bint phase_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (s.v_duration_mth)) and ((s.v_duration_mth) < (s.k_maturity_mth)))

cdef inline bint phase_depleted_open(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return False
    else:
        if ((t) > (s.k_t_entry)):
            return h_depleted_flag(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
        else:
            return (((s.k_duration_mth_init) > (<i64>0)) and ((s.k_av_pp_init) <= (0.005)))

cdef inline bint phase_is_year_start(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.v_is_active and ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)))

cdef inline i64 phase_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, s.v_duration_mth, <i64>12)

cdef inline i64 phase_age(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_age_at_entry) + <u64>(s.v_duration)))

cdef inline bint phase_is_wd_month(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or ((s.k_wd_start_age) <= (<i64>0))):
        return False
    else:
        if (s.v_depleted_open or (not (s.v_is_year_start))):
            return False
        else:
            return ((s.v_age) >= (s.k_wd_start_age))

cdef inline double phase_wd_scheduled_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return call_keyed_wd_scheduled_pm(b, nd, s, t, s.v_duration_mth)

cdef inline bint phase_is_wd_taken(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or s.v_depleted_open):
        return False
    else:
        return (((s.v_wd_scheduled_pp) > (0.0)) or s.v_is_wd_month)

cdef inline i64 phase_policy_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(floordiv_i_(&s.err, s.v_duration_mth, <i64>12)) + <u64>(<i64>1)))

cdef inline bint phase_wd_in_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return False
    else:
        if s.v_is_wd_taken:
            return True
        else:
            if (((t) == (s.k_t_entry)) or s.v_is_year_start):
                return (((call_keyed_t_of_month(b, nd, s, t, (<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(s.v_policy_year) - <u64>(<i64>1)))))))) < (s.k_t_entry)) and s.k_wd_this_year_init)
            else:
                return h_wd_in_year(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))

cdef inline double phase_lapse_wd_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (h_is_active(s, t, t + (11)))):
        return 1.0
    else:
        return (0.6 if h_wd_in_year(s, h_anniv_mth(s, t, t + (11)), t + (11)) else 1.0)

cdef inline double phase_lapse_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (h_is_active(s, t, t + (11)))):
        return 0.0
    else:
        if ((h_av_pp(s, t, t + (11))) <= (0.0)):
            return 0.0
        else:
            return min_d(1.0, ((((h_lapse_rate_base(s, t, t + (11))) * (h_lapse_dyn_mult(s, t, t + (11))))) * (s.v_lapse_wd_factor)))

cdef inline double phase_lapse_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (s.v_lapse_rate)), 0.08333333333333333)))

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

cdef inline double phase_withdrawals(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (h_is_active(s, t, t + (10)))):
        return 0.0
    else:
        return ((h_wd_payment_pp(s, t, t + (10))) * (s.v_pols_if))

cdef inline bint phase_is_quarterly_anniv(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.v_is_active and ((mod_i_(&s.err, (<i64>(<u64>(s.v_duration_mth) + <u64>(<i64>1))), <i64>3)) == (<i64>0)))

cdef inline bint phase_is_first_wd(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.v_is_wd_taken and (not ((h_has_wd_by(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_has_wd_init))))

cdef inline double phase_prem_scheduled_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return call_keyed_prem_scheduled_pm(b, nd, s, t, s.v_duration_mth)

cdef inline double phase_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_single = 0
    if ((not (s.v_is_active)) or s.v_depleted_open):
        return 0.0
    else:
        l_single = (s.k_premium_single if ((s.v_duration_mth) == (<i64>0)) else 0.0)
        return ((l_single) + (s.v_prem_scheduled_pp))

cdef inline double phase_prem_to_av_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_premium_pp) * (((1.0) - (s.k_premium_tax_rate))))

cdef inline double phase_gwb_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_g = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_g = (h_gwb_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_gwb_pp_init)
        if s.v_depleted_open:
            return l_g
        else:
            l_g = min_d(10000000.0, ((l_g) + (s.v_prem_to_av_pp)))
            return l_g

cdef inline double phase_gawa_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_g = 0
    cdef bint l_had_wd = 0
    cdef double l_pct = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_g = (h_gawa_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_gawa_pp_init)
        if s.v_depleted_open:
            return l_g
        else:
            l_had_wd = (h_has_wd_by(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_has_wd_init)
            if (l_had_wd and ((s.v_prem_to_av_pp) > (0.0))):
                l_pct = (h_gawa_pct_fixed(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_gawa_pct_init)
                l_g = ((l_g) + (((l_pct) * (s.v_prem_to_av_pp))))
            return l_g

cdef inline double phase_wd_limit_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        if s.v_is_first_wd:
            return ((call_keyed_gawa_pct_at_age(b, nd, s, t, s.v_age)) * (s.v_gwb_pp_at_BEF_WD))
        else:
            return s.v_gawa_pp_at_BEF_WD

cdef inline double phase_wd_glwb_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((s.k_wd_intensity) * (s.v_wd_limit_pp)) if s.v_is_wd_month else 0.0)

cdef inline double phase_wd_pp_due(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or s.v_depleted_open):
        return 0.0
    else:
        return ((s.v_wd_scheduled_pp) + (s.v_wd_glwb_pp))

cdef inline double phase_sa_pos_at_1_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_i = 0
    cdef double l_sa = 0
    if ((<i64>1) >= (s.k_subaccount_count)):
        return 0.0
    else:
        if ((not (s.v_is_active)) or s.v_depleted_open):
            return 0.0
        else:
            l_i = call_keyed_subaccount_id(b, nd, s, t, <i64>1)
            l_sa = (h_sa_pos_1(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else call_keyed_sa_pp_init(b, nd, s, t, l_i))
            l_sa = ((l_sa) + (((call_keyed_alloc(b, nd, s, t, l_i)) * (s.v_prem_to_av_pp))))
            return l_sa

cdef inline double phase_sa_pos_at_0_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_i = 0
    cdef double l_sa = 0
    if ((<i64>0) >= (s.k_subaccount_count)):
        return 0.0
    else:
        if ((not (s.v_is_active)) or s.v_depleted_open):
            return 0.0
        else:
            l_i = call_keyed_subaccount_id(b, nd, s, t, <i64>0)
            l_sa = (h_sa_pos_0(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else call_keyed_sa_pp_init(b, nd, s, t, l_i))
            l_sa = ((l_sa) + (((call_keyed_alloc(b, nd, s, t, l_i)) * (s.v_prem_to_av_pp))))
            return l_sa

cdef inline double phase_av_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_total = 0
    l_total = 0.0
    if ((<i64>0) < (s.k_subaccount_count)):
        l_total = ((l_total) + (s.v_sa_pos_at_0_BEF_WD))
    if ((<i64>1) < (s.k_subaccount_count)):
        l_total = ((l_total) + (s.v_sa_pos_at_1_BEF_WD))
    return l_total

cdef inline double phase_wd_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_due = 0
    cdef double l_held = 0
    l_due = s.v_wd_pp_due
    l_held = s.v_av_pp_at_BEF_WD
    return min_d(l_due, l_held)

cdef inline double phase_sum_wd_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        if s.v_is_year_start:
            l_prev = 0.0
        else:
            if ((t) > (s.k_t_entry)):
                l_prev = h_sum_wd_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
            else:
                l_prev = s.k_sum_wd_pp_ytd_init
        return ((l_prev) + (s.v_wd_pp))

cdef inline double phase_wd_excess_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_over = 0
    if ((s.v_wd_pp) <= (0.0)):
        return 0.0
    else:
        l_over = ((s.v_sum_wd_pp) - (s.v_wd_limit_pp))
        return (min_d(s.v_wd_pp, l_over) if ((l_over) > (0.0)) else 0.0)

cdef inline double phase_wd_nonexcess_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_wd_pp) - (s.v_wd_excess_pp))

cdef inline double phase_cv_pre_excess_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_av_pp_at_BEF_WD) - (s.v_wd_nonexcess_pp))

cdef inline double phase_excess_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    l_base = s.v_cv_pre_excess_pp
    if ((l_base) <= (0.0)):
        return 0.0
    else:
        return max_d(0.0, ((1.0) - (divc_d_(&s.err, s.v_wd_excess_pp, l_base))))

cdef inline double phase_gwb_pp_at_BEF_ANNIV(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_g = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_g = (h_gwb_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_gwb_pp_init)
        if s.v_depleted_open:
            return l_g
        else:
            l_g = min_d(10000000.0, ((l_g) + (s.v_prem_to_av_pp)))
            if ((s.v_wd_pp) > (0.0)):
                if ((s.v_sum_wd_pp) <= (s.v_wd_limit_pp)):
                    l_g = max_d(((l_g) - (s.v_wd_pp)), 0.0)
                else:
                    l_g = max_d(((((l_g) - (s.v_wd_nonexcess_pp))) * (s.v_excess_factor)), 0.0)
            return l_g

cdef inline i64 phase_contract_quarter(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(floordiv_i_(&s.err, s.v_duration_mth, <i64>3)) + <u64>(<i64>1)))

cdef inline double phase_phi_glwb_vix_at(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_avg = 0
    cdef double l_hi = 0
    cdef i64 l_k = 0
    cdef double l_lo = 0
    cdef double l_prior = 0
    cdef double l_raw = 0
    if ((not (s.v_is_active)) or (not (s.k_is_fee_reset_vix))):
        return 0.0
    else:
        l_k = s.v_contract_quarter
        if ((l_k) <= (<i64>1)):
            return 0.0125
        else:
            if (((t) > (s.k_t_entry)) and ((h_contract_quarter(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) == (l_k))):
                return h_phi_glwb_vix_at(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
            else:
                if ((l_k) == ((<i64>(<u64>(floordiv_i_(&s.err, max_i(s.k_duration_mth_init, <i64>0), <i64>3)) + <u64>(<i64>1))))):
                    l_prior = s.k_phi_glwb_init
                else:
                    l_prior = h_phi_glwb_vix_at(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
                l_avg = call_keyed_vix_sq(b, nd, s, t, l_k)
                l_raw = ((0.0125) + (((0.0005) * (((((l_avg) / (33.0))) - (10.0))))))
                l_lo = max_d(0.006, ((l_prior) - (0.004)))
                l_hi = min_d(0.025, ((l_prior) + (0.004)))
                return min_d(l_hi, max_d(l_lo, l_raw))

cdef inline double phase_phi_glwb(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_steps = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        if s.k_is_fee_reset_none:
            return 0.0125
        else:
            if s.k_is_fee_reset_quinquennial:
                l_steps = floordiv_i_(&s.err, s.v_duration, <i64>5)
                return min_d(0.03, ((0.0125) + (((0.0025) * ((<double>(l_steps)))))))
            else:
                if s.k_is_fee_reset_vix:
                    return s.v_phi_glwb_vix_at
                else:
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 2
                    return 0

cdef inline double phase_fee_glwb_pp_due(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or s.v_depleted_open or (not (s.v_is_quarterly_anniv))):
        return 0.0
    else:
        return ((((s.v_phi_glwb) / (4.0))) * (s.v_gwb_pp_at_BEF_ANNIV))

cdef inline double phase_sa_pos_at_0_BEF_FEE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef i64 l_i = 0
    cdef double l_sa = 0
    if ((<i64>0) >= (s.k_subaccount_count)):
        return 0.0
    else:
        if ((not (s.v_is_active)) or s.v_depleted_open):
            return 0.0
        else:
            l_i = call_keyed_subaccount_id(b, nd, s, t, <i64>0)
            l_sa = (h_sa_pos_0(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else call_keyed_sa_pp_init(b, nd, s, t, l_i))
            l_sa = ((l_sa) + (((call_keyed_alloc(b, nd, s, t, l_i)) * (s.v_prem_to_av_pp))))
            l_base = s.v_av_pp_at_BEF_WD
            l_sa = (((l_sa) * (((1.0) - (divc_d_(&s.err, s.v_wd_pp, l_base))))) if ((l_base) > (0.0)) else 0.0)
            l_sa = ((l_sa) * (call_pure_unit_growth_any(b, nd, s, t, l_i)))
            return l_sa

cdef inline double phase_sa_pos_at_1_BEF_FEE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef i64 l_i = 0
    cdef double l_sa = 0
    if ((<i64>1) >= (s.k_subaccount_count)):
        return 0.0
    else:
        if ((not (s.v_is_active)) or s.v_depleted_open):
            return 0.0
        else:
            l_i = call_keyed_subaccount_id(b, nd, s, t, <i64>1)
            l_sa = (h_sa_pos_1(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else call_keyed_sa_pp_init(b, nd, s, t, l_i))
            l_sa = ((l_sa) + (((call_keyed_alloc(b, nd, s, t, l_i)) * (s.v_prem_to_av_pp))))
            l_base = s.v_av_pp_at_BEF_WD
            l_sa = (((l_sa) * (((1.0) - (divc_d_(&s.err, s.v_wd_pp, l_base))))) if ((l_base) > (0.0)) else 0.0)
            l_sa = ((l_sa) * (call_pure_unit_growth_any(b, nd, s, t, l_i)))
            return l_sa

cdef inline double phase_av_pp_at_BEF_FEE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_total = 0
    l_total = 0.0
    if ((<i64>0) < (s.k_subaccount_count)):
        l_total = ((l_total) + (s.v_sa_pos_at_0_BEF_FEE))
    if ((<i64>1) < (s.k_subaccount_count)):
        l_total = ((l_total) + (s.v_sa_pos_at_1_BEF_FEE))
    return l_total

cdef inline double phase_phi_gmdb(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return (0.0 if s.k_is_gmdb_basic else 0.009)

cdef inline double phase_rb_pp_at_BEF_ANNIV(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_r = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_r = (h_rb_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_rb_pp_init)
        if s.v_depleted_open:
            return l_r
        else:
            l_r = ((l_r) + (s.v_prem_to_av_pp))
            if (((s.v_wd_pp) > (0.0)) and (not (s.k_is_gmdb_rollup))):
                l_base = s.v_av_pp_at_BEF_WD
                l_r = (((l_r) * (max_d(0.0, ((1.0) - (divc_d_(&s.err, s.v_wd_pp, l_base)))))) if ((l_base) > (0.0)) else 0.0)
            return l_r

cdef inline double phase_fee_gmdb_pp_due(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or s.v_depleted_open or (not (s.v_is_quarterly_anniv))):
        return 0.0
    else:
        return ((((s.v_phi_gmdb) / (4.0))) * (s.v_rb_pp_at_BEF_ANNIV))

cdef inline bint phase_is_anniv(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.v_is_active and ((mod_i_(&s.err, (<i64>(<u64>(s.v_duration_mth) + <u64>(<i64>1))), <i64>12)) == (<i64>0)))

cdef inline double phase_maint_fee_pp_due(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_after_riders = 0
    if ((not (s.v_is_active)) or s.v_depleted_open or (not (s.v_is_anniv))):
        return 0.0
    else:
        l_after_riders = ((((s.v_av_pp_at_BEF_FEE) - (s.v_fee_glwb_pp_due))) - (s.v_fee_gmdb_pp_due))
        return (0.0 if ((l_after_riders) >= (50000.0)) else 35.0)

cdef inline double phase_charge_pp_due(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((s.v_fee_glwb_pp_due) + (s.v_fee_gmdb_pp_due))) + (s.v_maint_fee_pp_due))

cdef inline double phase_charge_scale(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_due = 0
    l_due = s.v_charge_pp_due
    if ((l_due) <= (0.0)):
        return 0.0
    else:
        return min_d(1.0, divc_d_(&s.err, s.v_av_pp_at_BEF_FEE, l_due))

cdef inline double phase_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_charge_pp_due) * (s.v_charge_scale))

cdef inline double phase_sa_pos_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef i64 l_i = 0
    cdef double l_sa = 0
    if ((<i64>1) >= (s.k_subaccount_count)):
        return 0.0
    else:
        if ((not (s.v_is_active)) or s.v_depleted_open):
            return 0.0
        else:
            l_i = call_keyed_subaccount_id(b, nd, s, t, <i64>1)
            l_sa = (h_sa_pos_1(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else call_keyed_sa_pp_init(b, nd, s, t, l_i))
            l_sa = ((l_sa) + (((call_keyed_alloc(b, nd, s, t, l_i)) * (s.v_prem_to_av_pp))))
            l_base = s.v_av_pp_at_BEF_WD
            l_sa = (((l_sa) * (((1.0) - (divc_d_(&s.err, s.v_wd_pp, l_base))))) if ((l_base) > (0.0)) else 0.0)
            l_sa = ((l_sa) * (call_pure_unit_growth_any(b, nd, s, t, l_i)))
            l_base = s.v_av_pp_at_BEF_FEE
            return (((l_sa) * (((1.0) - (divc_d_(&s.err, s.v_charge_pp, l_base))))) if ((l_base) > (0.0)) else 0.0)

cdef inline double phase_sa_pos_0(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef i64 l_i = 0
    cdef double l_sa = 0
    if ((<i64>0) >= (s.k_subaccount_count)):
        return 0.0
    else:
        if ((not (s.v_is_active)) or s.v_depleted_open):
            return 0.0
        else:
            l_i = call_keyed_subaccount_id(b, nd, s, t, <i64>0)
            l_sa = (h_sa_pos_0(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else call_keyed_sa_pp_init(b, nd, s, t, l_i))
            l_sa = ((l_sa) + (((call_keyed_alloc(b, nd, s, t, l_i)) * (s.v_prem_to_av_pp))))
            l_base = s.v_av_pp_at_BEF_WD
            l_sa = (((l_sa) * (((1.0) - (divc_d_(&s.err, s.v_wd_pp, l_base))))) if ((l_base) > (0.0)) else 0.0)
            l_sa = ((l_sa) * (call_pure_unit_growth_any(b, nd, s, t, l_i)))
            l_base = s.v_av_pp_at_BEF_FEE
            return (((l_sa) * (((1.0) - (divc_d_(&s.err, s.v_charge_pp, l_base))))) if ((l_base) > (0.0)) else 0.0)

cdef inline double phase_fee_gmdb_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_fee_gmdb_pp_due) * (s.v_charge_scale))

cdef inline double phase_free_wd_allow(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_earnings = 0
    cdef double l_rp = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_rp = (((h_rp_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_rp_pp_init)) + (s.v_premium_pp))
        l_earnings = max_d(0.0, ((s.v_av_pp_at_BEF_WD) - (l_rp)))
        return max_d(l_earnings, ((0.1) * (l_rp)))

cdef inline double phase_free_wd_avail(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_used = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        if s.v_is_year_start:
            l_used = 0.0
        else:
            if ((t) > (s.k_t_entry)):
                l_used = h_free_wd_used_cum_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
            else:
                l_used = s.k_free_wd_used_cum_pp_ytd_init
        return max_d(0.0, ((s.v_free_wd_allow) - (l_used)))

cdef inline double phase_wd_free_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_avail = 0
    cdef double l_excess = 0
    l_avail = s.v_free_wd_avail
    l_excess = s.v_wd_excess_pp
    return min_d(l_avail, l_excess)

cdef inline double phase_free_wd_used_cum_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        if s.v_is_year_start:
            l_prev = 0.0
        else:
            if ((t) > (s.k_t_entry)):
                l_prev = h_free_wd_used_cum_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
            else:
                l_prev = s.k_free_wd_used_cum_pp_ytd_init
        return ((l_prev) + (s.v_wd_free_pp))

cdef inline double phase_rp_reduction_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_earnings = 0
    cdef double l_rp = 0
    if ((not (s.v_is_active)) or ((s.v_wd_pp) <= (0.0))):
        return 0.0
    else:
        l_rp = (((h_rp_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_rp_pp_init)) + (s.v_premium_pp))
        l_earnings = max_d(0.0, ((s.v_av_pp_at_BEF_WD) - (l_rp)))
        return min_d(l_rp, max_d(0.0, ((s.v_wd_pp) - (l_earnings))))

cdef inline double phase_rp_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_prev = (h_rp_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_rp_pp_init)
        if s.v_depleted_open:
            return l_prev
        else:
            return max_d(0.0, ((((l_prev) + (s.v_premium_pp))) - (s.v_rp_reduction_pp)))

cdef inline double phase_av_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_total = 0
    l_total = 0.0
    if ((<i64>0) < (s.k_subaccount_count)):
        l_total = ((l_total) + (s.v_sa_pos_0))
    if ((<i64>1) < (s.k_subaccount_count)):
        l_total = ((l_total) + (s.v_sa_pos_1))
    return l_total

cdef inline double phase_surr_free_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_allow = 0
    cdef double l_earnings = 0
    cdef double l_rp = 0
    l_rp = s.v_rp_pp
    l_earnings = max_d(0.0, ((s.v_av_pp) - (l_rp)))
    l_allow = max_d(l_earnings, ((0.1) * (l_rp)))
    return max_d(0.0, ((l_allow) - (s.v_free_wd_used_cum_pp)))

cdef inline double phase_surr_chargeable_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_over = 0
    cdef double l_rp = 0
    l_rp = s.v_rp_pp
    l_over = max_d(0.0, ((s.v_av_pp) - (s.v_surr_free_pp)))
    return min_d(l_rp, l_over)

cdef inline double phase_surr_charge_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return call_keyed_surr_charge_rate_at(b, nd, s, t, s.v_duration)

cdef inline double phase_surr_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_surr_charge_rate) * (s.v_surr_chargeable_pp))

cdef inline double phase_surr_benefit_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_av_pp) - (s.v_surr_charge_pp))

cdef inline double phase_claim_pp_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_surr_benefit_pp

cdef inline double phase_claim_pp_MATURITY(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_surr_benefit_pp

cdef inline double phase_wd_exempt_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_cap = 0
    cdef double l_w = 0
    l_w = s.v_wd_pp
    l_cap = ((s.v_wd_nonexcess_pp) + (s.v_free_wd_avail))
    return min_d(l_w, l_cap)

cdef inline double phase_wd_chargeable_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_wd_pp) - (s.v_wd_exempt_pp))

cdef inline double phase_wd_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_surr_charge_rate) * (s.v_wd_chargeable_pp))

cdef inline double phase_wd_payment_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_wd_pp) - (s.v_wd_charge_pp))

cdef inline bint phase_is_gwb_adj_date(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.v_is_anniv and ((s.v_policy_year) == (s.k_gwb_adj_year)))

cdef inline bint phase_has_wd_by(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef bint l_prior = 0
    if (not (s.v_is_active)):
        return False
    else:
        l_prior = (h_has_wd_by(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_has_wd_init)
        return (l_prior or s.v_is_wd_taken)

cdef inline double phase_rollup_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_raw = 0
    cdef double l_rounded = 0
    cdef double l_spread = 0
    cdef double l_step = 0
    cdef double l_v = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        if s.k_is_rollup_fixed:
            return s.k_rollup_pct
        else:
            if s.k_is_rollup_cmt_linked:
                l_spread = (0.01 if s.v_has_wd_by else 0.015)
                l_raw = ((cached_cmt10(b, nd, s, t)) + (l_spread))
                l_step = 0.001
                if ((l_step) == (0.0)):
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 3
                    return 0
                else:
                    l_v = ((divc_d_(&s.err, l_raw, l_step)) + (0.5))
                    if ((l_v) != (l_v)):
                        s.err |= 8
                        if not s.cell_error:
                            s.cell_error = 3
                        return 0
                    else:
                        if ((((l_v) - (l_v))) != (0.0)):
                            s.err |= 8
                            if not s.cell_error:
                                s.cell_error = 3
                            return 0
                        else:
                            l_rounded = ((floordiv_d_(&s.err, l_v, 1.0)) * (l_step))
                            return max_d(0.04, min_d(0.08, l_rounded))
            else:
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 3
                return 0

cdef inline i64 phase_year_open_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>((<i64>(<u64>(t) - <u64>(<i64>1)))) - <u64>(mod_i_(&s.err, s.v_duration_mth, <i64>12))))

cdef inline double phase_rb_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_r = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_r = (h_rb_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_rb_pp_init)
        if s.v_depleted_open:
            return l_r
        else:
            l_r = ((l_r) + (s.v_prem_to_av_pp))
            return l_r

cdef inline double phase_rb_entry_bef_wd(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((t) <= (s.k_t_entry)):
        return s.v_rb_pp_at_BEF_WD
    else:
        return h_rb_entry_bef_wd(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))

cdef inline double phase_rb_prior_anniv_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_u = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_u = s.v_year_open_mth
        if ((l_u) >= (s.k_t_entry)):
            return h_rb_pp(s, l_u, t + (0))
        else:
            if ((s.k_duration_mth_init) > (<i64>0)):
                return s.k_rb_pp_prev_anniv_init
            else:
                return s.v_rb_entry_bef_wd

cdef inline double phase_gmdb_allow_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_rollup_rate) * (s.v_rb_prior_anniv_pp))

cdef inline double phase_gmdb_wd_dfd_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_left = 0
    cdef double l_used = 0
    cdef double l_w = 0
    if ((not (s.v_is_active)) or ((s.v_wd_pp) <= (0.0)) or (not (s.k_is_gmdb_rollup))):
        return 0.0
    else:
        if s.v_is_year_start:
            l_used = 0.0
        else:
            if ((t) > (s.k_t_entry)):
                l_used = h_gmdb_dfd_acc_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
            else:
                l_used = s.k_gmdb_dfd_acc_pp_ytd_init
        l_w = s.v_wd_pp
        l_left = max_d(0.0, ((s.v_gmdb_allow_pp) - (l_used)))
        return min_d(l_w, l_left)

cdef inline double phase_gmdb_dfd_acc_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        if s.v_is_year_start:
            l_prev = 0.0
        else:
            if ((t) > (s.k_t_entry)):
                l_prev = h_gmdb_dfd_acc_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
            else:
                l_prev = s.k_gmdb_dfd_acc_pp_ytd_init
        return ((l_prev) + (s.v_gmdb_wd_dfd_pp))

cdef inline double phase_gmdb_wd_excess_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or (not (s.k_is_gmdb_rollup))):
        return 0.0
    else:
        return ((s.v_wd_pp) - (s.v_gmdb_wd_dfd_pp))

cdef inline double phase_gmdb_wd_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    if ((s.v_gmdb_wd_excess_pp) <= (0.0)):
        return 1.0
    else:
        l_base = ((s.v_av_pp_at_BEF_WD) - (s.v_gmdb_wd_dfd_pp))
        if ((l_base) <= (0.0)):
            return 0.0
        else:
            return max_d(0.0, ((1.0) - (divc_d_(&s.err, s.v_gmdb_wd_excess_pp, l_base))))

cdef inline double phase_gmdb_factor_acc(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 1.0
    else:
        if s.v_is_year_start:
            l_prev = 1.0
        else:
            if ((t) > (s.k_t_entry)):
                l_prev = h_gmdb_factor_acc(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
            else:
                l_prev = s.k_gmdb_factor_acc_ytd_init
        return ((l_prev) * (s.v_gmdb_wd_factor))

cdef inline i64 phase_age_at_anniv(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_age_at_entry) + <u64>(s.v_policy_year)))

cdef inline double phase_rb_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev = 0
    cdef double l_r = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_prev = (h_rb_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_rb_pp_init)
        if s.v_depleted_open:
            return l_prev
        else:
            l_r = s.v_rb_pp_at_BEF_ANNIV
            if (not (s.v_is_anniv)):
                return l_r
            else:
                if s.k_is_gmdb_rollup:
                    l_r = max_d(0.0, ((((l_r) - (s.v_gmdb_dfd_acc_pp))) * (s.v_gmdb_factor_acc)))
                    if ((s.v_age_at_anniv) <= (<i64>80)):
                        l_r = ((l_r) * (((1.0) + (s.v_rollup_rate))))
                    return l_r
                else:
                    if s.k_is_gmdb_ratchet:
                        if ((s.v_age_at_anniv) <= (<i64>80)):
                            l_r = max_d(l_r, s.v_av_pp)
                        return l_r
                    else:
                        if s.k_is_gmdb_basic:
                            return l_r
                        else:
                            s.err |= 8
                            if not s.cell_error:
                                s.cell_error = 4
                            return 0

cdef inline double phase_np_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_prev = (h_np_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_np_pp_init)
        if s.v_depleted_open:
            return l_prev
        else:
            return ((l_prev) + (s.v_prem_to_av_pp))

cdef inline double phase_gmdb_guarantee_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_net = 0
    cdef double l_rb = 0
    if s.k_is_gmdb_basic:
        return s.v_rb_pp
    else:
        l_net = s.v_np_pp
        l_rb = s.v_rb_pp
        return max_d(l_net, l_rb)

cdef inline double phase_moneyness_gmdb(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (divc_d_(&s.err, s.v_gmdb_guarantee_pp, s.v_av_pp) if ((s.v_av_pp) > (0.0)) else 0.0)

cdef inline double phase_adj_pp_bef_anniv(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev = 0
    cdef double l_rate = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        if s.v_has_wd_by:
            return 0.0
        else:
            l_rate = (1.05 if ((s.v_duration_mth) < (<i64>12)) else 1.0)
            l_prev = (h_adj_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_adj_pp_init)
            return ((l_prev) + (((l_rate) * (s.v_prem_to_av_pp))))

cdef inline double phase_bb_pp_bef_anniv(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_b = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_prev = (h_bb_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_bb_pp_init)
        if s.v_depleted_open:
            return l_prev
        else:
            l_b = min_d(10000000.0, ((l_prev) + (s.v_prem_to_av_pp)))
            if (((s.v_wd_pp) > (0.0)) and ((s.v_sum_wd_pp) > (s.v_wd_limit_pp))):
                l_b = min_d(s.v_gwb_pp_at_BEF_ANNIV, l_b)
            return l_b

cdef inline double phase_bonus_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_prev_end = 0
    if ((not (s.v_is_anniv)) or s.v_depleted_open):
        return 0.0
    else:
        if ((t) > (s.k_t_entry)):
            l_prev_end = h_bonus_end(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
        else:
            l_prev_end = (s.k_bonus_end_init if s.k_is_inforce else <i64>10)
        if (((s.v_policy_year) > (l_prev_end)) or s.v_wd_in_year):
            return 0.0
        else:
            return ((0.06) * (s.v_bb_pp_bef_anniv))

cdef inline double phase_gwb_pp_aft_bonus(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_gwb_pp_at_BEF_ANNIV) + (s.v_bonus_pp))

cdef inline double phase_stepup_base_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_best = 0
    cdef i64 l_u = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        if s.k_is_stepup_annual:
            return s.v_av_pp
        else:
            if s.k_is_stepup_highest_quarterly:
                l_best = s.v_av_pp
                l_u = (<i64>(<u64>(t) - <u64>(<i64>3)))
                if ((l_u) >= (s.k_t_entry)):
                    l_best = max_d(l_best, h_av_pp(s, l_u, t + (0)))
                l_u = (<i64>(<u64>(t) - <u64>(<i64>6)))
                if ((l_u) >= (s.k_t_entry)):
                    l_best = max_d(l_best, h_av_pp(s, l_u, t + (0)))
                l_u = (<i64>(<u64>(t) - <u64>(<i64>9)))
                if ((l_u) >= (s.k_t_entry)):
                    l_best = max_d(l_best, h_av_pp(s, l_u, t + (0)))
                if (((s.k_duration_mth_init) > (<i64>0)) and ((s.v_year_open_mth) < (s.k_t_entry))):
                    l_best = max_d(l_best, s.k_stepup_base_pp_ytd_init)
                return l_best
            else:
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 5
                return 0

cdef inline double phase_gwb_pp_aft_stepup(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_cv = 0
    cdef double l_g = 0
    if (not (s.v_is_anniv)):
        return s.v_gwb_pp_aft_bonus
    else:
        l_g = s.v_gwb_pp_aft_bonus
        l_cv = s.v_stepup_base_pp
        return max_d(l_g, l_cv)

cdef inline bint phase_depleted_flag(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return False
    else:
        if ((t) > (s.k_t_entry)):
            if h_depleted_flag(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)):
                return True
            else:
                return ((s.v_av_pp) <= (0.005))
        else:
            if s.v_depleted_open:
                return True
            else:
                return ((s.v_av_pp) <= (0.005))

cdef inline double phase_glwb_payment_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_amount = 0
    if ((not (s.v_is_active)) or (not (s.v_depleted_open))):
        return 0.0
    else:
        if (not (s.v_is_year_start)):
            return 0.0
        else:
            l_amount = (h_gawa_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_gawa_pp_init)
            if s.k_forlife_flag:
                return l_amount
            else:
                return min_d(l_amount, (h_gwb_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_gwb_pp_init))

cdef inline double phase_gwb_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_g = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_prev = (h_gwb_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_gwb_pp_init)
        if s.v_depleted_open:
            return (l_prev if s.k_forlife_flag else max_d(0.0, ((l_prev) - (s.v_glwb_payment_pp))))
        else:
            l_g = s.v_gwb_pp_aft_stepup
            if (s.v_is_gwb_adj_date and (not (s.v_has_wd_by))):
                l_g = max_d(l_g, s.v_adj_pp_bef_anniv)
            return min_d(10000000.0, l_g)

cdef inline double phase_moneyness_glwb(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (divc_d_(&s.err, s.v_gwb_pp, s.v_av_pp) if ((s.v_av_pp) > (0.0)) else 0.0)

cdef inline double phase_lapse_dyn_mult(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_lam_d = 0
    cdef double l_lam_g = 0
    cdef double l_m_d = 0
    cdef double l_m_g = 0
    cdef double l_raw_d = 0
    cdef double l_raw_g = 0
    if (not (s.v_is_active)):
        return 1.0
    else:
        l_m_g = s.v_moneyness_glwb
        l_raw_g = ((1.0) - (((1.25) * (((l_m_g) - (1.1))))))
        l_lam_g = min_d(1.0, max_d(0.5, l_raw_g))
        l_m_d = s.v_moneyness_gmdb
        l_raw_d = ((1.0) - (((1.25) * (((l_m_d) - (1.1))))))
        l_lam_d = min_d(1.0, max_d(0.5, l_raw_d))
        return min_d(l_lam_g, l_lam_d)

cdef inline double phase_gawa_pp_at_BEF_ANNIV(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_cap = 0
    cdef double l_g = 0
    cdef bint l_had_wd = 0
    cdef double l_pct = 0
    cdef double l_scaled = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_g = (h_gawa_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_gawa_pp_init)
        if s.v_depleted_open:
            return l_g
        else:
            l_had_wd = (h_has_wd_by(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_has_wd_init)
            if (l_had_wd and ((s.v_prem_to_av_pp) > (0.0))):
                l_pct = (h_gawa_pct_fixed(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_gawa_pct_init)
                l_g = ((l_g) + (((l_pct) * (s.v_prem_to_av_pp))))
            if s.v_is_first_wd:
                l_g = ((call_keyed_gawa_pct_at_age(b, nd, s, t, s.v_age)) * (s.v_gwb_pp_at_BEF_WD))
            if (((s.v_wd_pp) > (0.0)) and ((s.v_sum_wd_pp) > (s.v_wd_limit_pp))):
                l_scaled = ((l_g) * (s.v_excess_factor))
                l_cap = s.v_gwb_pp_at_BEF_ANNIV
                l_g = min_d(l_scaled, l_cap)
            return l_g

cdef inline double phase_gawa_pct_fixed(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_prev = (h_gawa_pct_fixed(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_gawa_pct_init)
        if ((l_prev) > (0.0)):
            return l_prev
        else:
            if (s.v_is_first_wd or s.v_depleted_flag):
                return call_keyed_gawa_pct_at_age(b, nd, s, t, s.v_age)
            else:
                return 0.0

cdef inline bint phase_is_stepup(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.v_is_anniv and ((s.v_stepup_base_pp) > (s.v_gwb_pp_aft_bonus)))

cdef inline double phase_gawa_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_g = 0
    cdef double l_pct = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_prev = (h_gawa_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_gawa_pp_init)
        if s.v_depleted_open:
            return l_prev
        else:
            l_g = s.v_gawa_pp_at_BEF_ANNIV
            if s.v_is_anniv:
                l_pct = s.v_gawa_pct_fixed
                if (s.v_has_wd_by and ((l_pct) > (0.0))):
                    if ((s.v_bonus_pp) > (0.0)):
                        l_g = max_d(((l_pct) * (s.v_gwb_pp_aft_bonus)), l_g)
                    if s.v_is_stepup:
                        l_g = max_d(((l_pct) * (s.v_gwb_pp_aft_stepup)), l_g)
                if ((not (s.k_forlife_flag)) and ((s.v_gwb_pp) < (l_g))):
                    l_g = s.v_gwb_pp
            if (((l_g) <= (0.0)) and s.v_depleted_flag and ((s.v_gawa_pct_fixed) > (0.0))):
                l_g = ((s.v_gawa_pct_fixed) * (s.v_gwb_pp))
            return l_g

cdef inline double phase_bb_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_b = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_prev = (h_bb_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_bb_pp_init)
        if s.v_depleted_open:
            return l_prev
        else:
            l_b = s.v_bb_pp_bef_anniv
            if s.v_is_stepup:
                l_b = max_d(s.v_gwb_pp_aft_stepup, l_b)
            return min_d(10000000.0, l_b)

cdef inline i64 phase_bonus_end(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_prev = 0
    if (not (s.v_is_active)):
        return <i64>0
    else:
        if ((t) > (s.k_t_entry)):
            l_prev = h_bonus_end(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
        else:
            l_prev = (s.k_bonus_end_init if s.k_is_inforce else <i64>10)
        if (s.v_is_stepup and ((s.v_age_at_anniv) <= (<i64>81)) and ((s.v_gwb_pp_aft_stepup) > (s.v_bb_pp_bef_anniv))):
            return (<i64>(<u64>(s.v_policy_year) + <u64>(<i64>10)))
        else:
            return l_prev

cdef inline double phase_db_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_av = 0
    cdef double l_floor = 0
    if s.v_depleted_flag:
        return 0.0
    else:
        l_av = s.v_av_pp
        l_floor = s.v_gmdb_guarantee_pp
        return max_d(l_av, l_floor)

cdef inline double phase_claim_pp_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_db_pp

cdef inline double phase_adj_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev = 0
    cdef double l_rate = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        if (s.v_is_gwb_adj_date or ((s.v_policy_year) > (s.k_gwb_adj_year))):
            return 0.0
        else:
            l_prev = (h_adj_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_adj_pp_init)
            if s.v_has_wd_by:
                return 0.0
            else:
                l_rate = (1.05 if ((s.v_duration_mth) < (<i64>12)) else 1.0)
                return ((l_prev) + (((l_rate) * (s.v_prem_to_av_pp))))

cdef inline double phase_fee_glwb_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_fee_glwb_pp_due) * (s.v_charge_scale))

cdef inline double phase_maint_fee_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_maint_fee_pp_due) * (s.v_charge_scale))

cdef inline double phase_sa_pos_at_0_BEF_INV(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef i64 l_i = 0
    cdef double l_sa = 0
    if ((<i64>0) >= (s.k_subaccount_count)):
        return 0.0
    else:
        if ((not (s.v_is_active)) or s.v_depleted_open):
            return 0.0
        else:
            l_i = call_keyed_subaccount_id(b, nd, s, t, <i64>0)
            l_sa = (h_sa_pos_0(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else call_keyed_sa_pp_init(b, nd, s, t, l_i))
            l_sa = ((l_sa) + (((call_keyed_alloc(b, nd, s, t, l_i)) * (s.v_prem_to_av_pp))))
            l_base = s.v_av_pp_at_BEF_WD
            l_sa = (((l_sa) * (((1.0) - (divc_d_(&s.err, s.v_wd_pp, l_base))))) if ((l_base) > (0.0)) else 0.0)
            return l_sa

cdef inline double phase_sa_pos_at_1_BEF_INV(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef i64 l_i = 0
    cdef double l_sa = 0
    if ((<i64>1) >= (s.k_subaccount_count)):
        return 0.0
    else:
        if ((not (s.v_is_active)) or s.v_depleted_open):
            return 0.0
        else:
            l_i = call_keyed_subaccount_id(b, nd, s, t, <i64>1)
            l_sa = (h_sa_pos_1(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else call_keyed_sa_pp_init(b, nd, s, t, l_i))
            l_sa = ((l_sa) + (((call_keyed_alloc(b, nd, s, t, l_i)) * (s.v_prem_to_av_pp))))
            l_base = s.v_av_pp_at_BEF_WD
            l_sa = (((l_sa) * (((1.0) - (divc_d_(&s.err, s.v_wd_pp, l_base))))) if ((l_base) > (0.0)) else 0.0)
            return l_sa

cdef inline double phase_asset_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_i = 0
    cdef double l_rate = 0
    cdef double l_total = 0
    if ((not (s.v_is_active)) or s.v_depleted_open):
        return 0.0
    else:
        l_rate = 0.0010833333333333335
        l_total = 0.0
        if ((<i64>0) < (s.k_subaccount_count)):
            l_i = call_keyed_subaccount_id(b, nd, s, t, <i64>0)
            l_total = ((l_total) + (((((((s.v_sa_pos_at_0_BEF_INV) * (((1.0) + (call_pure_inv_return_mth_any(b, nd, s, t, l_i)))))) * (((1.0) - (((call_keyed_fund_expense_rate(b, nd, s, t, l_i)) / (12.0))))))) * (l_rate))))
        if ((<i64>1) < (s.k_subaccount_count)):
            l_i = call_keyed_subaccount_id(b, nd, s, t, <i64>1)
            l_total = ((l_total) + (((((((s.v_sa_pos_at_1_BEF_INV) * (((1.0) + (call_pure_inv_return_mth_any(b, nd, s, t, l_i)))))) * (((1.0) - (((call_keyed_fund_expense_rate(b, nd, s, t, l_i)) / (12.0))))))) * (l_rate))))
        return l_total

cdef inline double phase_mort_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return call_keyed_mort_rate_base_at(b, nd, s, t, s.v_age)

cdef inline double phase_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (s.v_mort_rate)), 0.08333333333333333)))

cdef inline double phase_premiums(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (h_is_active(s, t, t + (10)))):
        return 0.0
    else:
        return ((h_premium_pp(s, t, t + (10))) * (s.v_pols_if))

cdef inline double phase_commissions(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((0.0) * (s.v_premiums))

cdef inline double phase_premium_taxes(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.k_premium_tax_rate) * (s.v_premiums))

cdef inline double phase_pols_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (h_is_active(s, t, t + (10)))):
        return 0.0
    else:
        return ((s.v_pols_if) * (h_mort_rate_mth(s, t, t + (10))))

cdef inline double phase_pols_decr_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_pols_death

cdef inline double phase_claims_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((h_claim_pp_DEATH(s, t, t + (10))) * (s.v_pols_decr_DEATH))

cdef inline double phase_fees_gmdb(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (h_is_active(s, t, t + (10)))):
        return 0.0
    else:
        return ((h_fee_gmdb_pp(s, t, t + (10))) * (s.v_pols_if))

cdef inline double phase_fees_glwb(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (h_is_active(s, t, t + (10)))):
        return 0.0
    else:
        return ((h_fee_glwb_pp(s, t, t + (10))) * (s.v_pols_if))

cdef inline double phase_maint_fees(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (h_is_active(s, t, t + (10)))):
        return 0.0
    else:
        return ((h_maint_fee_pp(s, t, t + (10))) * (s.v_pols_if))

cdef inline double phase_asset_charges(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (h_is_active(s, t, t + (10)))):
        return 0.0
    else:
        return ((h_asset_charge_pp(s, t, t + (10))) * (s.v_pols_if))

cdef inline double phase_charge_income(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((((s.v_asset_charges) + (s.v_fees_glwb))) + (s.v_fees_gmdb))) + (s.v_maint_fees))

cdef inline double phase_expenses(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_acq = 0
    cdef double l_per_av = 0
    cdef double l_per_contract = 0
    if (not (h_is_active(s, t, t + (10)))):
        return 0.0
    else:
        l_acq = (0.0 if ((h_duration_mth(s, t, t + (10))) == (<i64>0)) else 0.0)
        l_per_contract = ((8.333333333333334) * (cached_inflation_factor(b, nd, s, t)))
        l_per_av = ((5.833333333333333e-05) * (h_av_pp(s, t, t + (10))))
        return ((((((l_acq) + (l_per_contract))) + (l_per_av))) * (s.v_pols_if))

cdef inline double phase_pols_lapse(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (h_is_active(s, t, t + (11)))):
        return 0.0
    else:
        return ((h_pols_if_at_BEF_LAPSE(s, t, t + (1))) * (s.v_lapse_rate_mth))

cdef inline double phase_pols_decr_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_pols_lapse

cdef inline double phase_claims_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((h_claim_pp_LAPSE(s, t, t + (11))) * (s.v_pols_decr_LAPSE))

cdef inline double phase_pols_if_at_AFT_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_pols = 0
    if (not (h_is_active(s, t, t + (11)))):
        return 0.0
    else:
        l_pols = ((h_pols_if_at_BEF_DECR(s, t, t + (1))) * (((1.0) - (h_mort_rate_mth(s, t, t + (11))))))
        return ((l_pols) * (((1.0) - (s.v_lapse_rate_mth))))

cdef inline double phase_pols_maturity(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((h_duration_mth(s, t, t + (11))) != ((<i64>(<u64>(s.k_maturity_mth) - <u64>(<i64>1))))):
        return 0.0
    else:
        return s.v_pols_if_at_AFT_DECR

cdef inline double phase_pols_decr_MATURITY(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_pols_maturity

cdef inline double phase_claims_MATURITY(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((h_claim_pp_MATURITY(s, t, t + (11))) * (s.v_pols_decr_MATURITY))

cdef inline double phase_claims_ALL(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((h_claims_DEATH(s, t, t + (1))) + (s.v_claims_LAPSE))) + (s.v_claims_MATURITY))

cdef inline double phase_net_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((((((((((((h_premiums(s, t, t + (1))) + (h_charge_income(s, t, t + (1))))) - (h_withdrawals(s, t, t + (1))))) - (h_glwb_payments(s, t, t + (1))))) - (s.v_claims_ALL))) - (h_expenses(s, t, t + (1))))) - (h_commissions(s, t, t + (1))))) - (h_premium_taxes(s, t, t + (1))))

cdef inline double phase_lapse_rate_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_year = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_year = s.v_policy_year
        if ((l_year) <= (<i64>7)):
            return 0.04
        else:
            if ((l_year) == (<i64>8)):
                return 0.25
            else:
                return 0.15

cdef inline double phase_glwb_payments(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (h_is_active(s, t, t + (10)))):
        return 0.0
    else:
        return ((h_glwb_payment_pp(s, t, t + (10))) * (s.v_pols_if))

cdef inline double phase_pols_if_at_BEF_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_pols = 0
    if (not (h_is_active(s, t, t + (10)))):
        return 0.0
    else:
        l_pols = ((s.v_pols_if_at_BEF_DECR) * (((1.0) - (h_mort_rate_mth(s, t, t + (10))))))
        return l_pols

cdef inline double phase_pols_new_biz(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.v_duration_mth) == (<i64>0)) else 0.0)

cdef inline i64 phase_anniv_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>((<i64>(<u64>(t) + <u64>(<i64>11)))) - <u64>(mod_i_(&s.err, s.v_duration_mth, <i64>12))))

cdef inline double call_pure_cmt10(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return cached_scenario_rate_CMT10(b, nd, s, t)

cdef inline double cached_cmt10(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_cmt10 != t:
        s.value_cmt10 = call_pure_cmt10(b, nd, s, t)
        s.time_cmt10 = t
    return s.value_cmt10

cdef inline double call_pure_scenario_rate_CMT10(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_s = 0
    l_s = s.k_rate_scenario_number
    if ((t) < (b.v_rate_first_mths[1 * ix_(&s.err, l_s, 18)])):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 6
        return 0
    else:
        if ((t) > (b.v_read_last_mth)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 6
            return 0
        else:
            return b.v_cmt10_array[1 * ix_(&s.err, l_s, 18) + 1 * 18 * ix_(&s.err, t, 1142)]

cdef inline double cached_scenario_rate_CMT10(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_scenario_rate_CMT10 != t:
        s.value_scenario_rate_CMT10 = call_pure_scenario_rate_CMT10(b, nd, s, t)
        s.time_scenario_rate_CMT10 = t
    return s.value_scenario_rate_CMT10

cdef inline double call_pure_unit_growth_any(Book *b, i64 nd, State *s, i64 t, i64 p_i) noexcept nogil:
    return ((((((1.0) + (call_pure_inv_return_mth_any(b, nd, s, t, p_i)))) * (((1.0) - (((call_keyed_fund_expense_rate(b, nd, s, t, p_i)) / (12.0))))))) * (0.9989166666666667))

cdef inline double call_pure_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_factor = 0
    cdef i64 l_n = 0
    l_base = 1.025
    l_n = (<i64>(<u64>(<i64>11) + <u64>(floordiv_i_(&s.err, t, <i64>12))))
    if (((l_base) == (0.0)) and ((l_n) < (<i64>0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 7
        return 0
    else:
        l_factor = pow_d_(&s.err, l_base, (<double>(l_n)))
        if (((((l_factor) - (l_factor))) != (0.0)) and ((((l_base) - (l_base))) == (0.0))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 7
            return 0
        else:
            return l_factor

cdef inline double cached_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_inflation_factor != t:
        s.value_inflation_factor = call_pure_inflation_factor(b, nd, s, t)
        s.time_inflation_factor = t
    return s.value_inflation_factor

cdef inline double call_pure_scenario_rate_VIX_SQ(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_s = 0
    l_s = s.k_rate_scenario_number
    if ((t) < (b.v_rate_first_mths[1 * ix_(&s.err, l_s, 18)])):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 8
        return 0
    else:
        if ((t) > (b.v_read_last_mth)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 8
            return 0
        else:
            return b.v_vix_sq_array[1 * ix_(&s.err, l_s, 18) + 1 * 18 * ix_(&s.err, t, 1142)]

cdef inline double cached_scenario_rate_VIX_SQ(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_scenario_rate_VIX_SQ != t:
        s.value_scenario_rate_VIX_SQ = call_pure_scenario_rate_VIX_SQ(b, nd, s, t)
        s.time_scenario_rate_VIX_SQ = t
    return s.value_scenario_rate_VIX_SQ

cdef inline double call_pure_inv_return_mth_any(Book *b, i64 nd, State *s, i64 t, i64 p_i) noexcept nogil:
    cdef i64 l_s = 0
    if (((p_i) < (<i64>1)) or ((p_i) > (b.v_read_last_sub_id))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 9
        return 0
    else:
        l_s = s.k_return_scenario_number
        if ((t) < (b.v_return_first_mths[1 * ix_(&s.err, l_s, 18) + 1 * 18 * ix_(&s.err, p_i, 10)])):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 9
            return 0
        else:
            if ((t) > (b.v_read_last_mth)):
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 9
                return 0
            else:
                return b.v_return_array[1 * ix_(&s.err, l_s, 18) + 1 * 18 * ix_(&s.err, p_i, 10) + 1 * 18 * 10 * ix_(&s.err, t, 1142)]

cdef inline double call_keyed_sa_pp_init(Book *b, i64 nd, State *s, i64 t, i64 p_i) noexcept nogil:
    if (((p_i) < (<i64>1)) or ((p_i) > (b.v_read_last_sub_id))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 10
        return 0
    else:
        return b.v_sa_pp_init_array[nd + b.nrows * ix_(&s.err, p_i, 10)]

cdef inline i64 call_keyed_subaccount_id(Book *b, i64 nd, State *s, i64 t, i64 p_j) noexcept nogil:
    cdef i64 l_f = 0
    l_f = s.k_fund_set_number
    if ((b.v_fund_sub_id_last[1 * ix_(&s.err, l_f, 2)]) > (b.v_read_last_sub_id)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 11
        return 0
    else:
        if (((p_j) < (<i64>0)) or ((p_j) >= (s.k_subaccount_count))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 11
            return 0
        else:
            return b.v_fund_sub_ids[1 * ix_(&s.err, l_f, 2) + 1 * 2 * ix_(&s.err, p_j, 9)]

cdef inline double call_keyed_alloc(Book *b, i64 nd, State *s, i64 t, i64 p_i) noexcept nogil:
    cdef i64 l_f = 0
    l_f = s.k_fund_set_number
    if (((p_i) < (<i64>1)) or ((p_i) > (b.v_read_last_sub_id)) or ((b.v_fund_held[1 * ix_(&s.err, l_f, 2) + 1 * 2 * ix_(&s.err, p_i, 10)]) == (<i64>0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 12
        return 0
    else:
        return b.v_alloc_array[1 * ix_(&s.err, l_f, 2) + 1 * 2 * ix_(&s.err, p_i, 10)]

cdef inline double call_keyed_wd_scheduled_pm(Book *b, i64 nd, State *s, i64 t, i64 p_m) noexcept nogil:
    if ((p_m) < (<i64>0)):
        return 0.0
    else:
        if ((p_m) > (b.v_read_last_mth)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 13
            return 0
        else:
            return b.v_wd_amount_array[1 * ix_(&s.err, s.k_txn_number, 3) + 1 * 3 * ix_(&s.err, p_m, 1142)]

cdef inline double call_keyed_vix_sq(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    return call_pure_scenario_rate_VIX_SQ(b, nd, s, call_keyed_t_of_month(b, nd, s, t, (<i64>(<u64>((<i64>(<u64>(<i64>3) * <u64>(p_k)))) - <u64>(<i64>1)))))

cdef inline i64 call_keyed_t_of_month(Book *b, i64 nd, State *s, i64 t, i64 p_m) noexcept nogil:
    return (<i64>(<u64>(p_m) - <u64>(s.k_duration_mth_init)))

cdef inline double call_keyed_gawa_pct_at_age(Book *b, i64 nd, State *s, i64 t, i64 p_a) noexcept nogil:
    cdef i64 l_g = 0
    l_g = s.k_gawa_grid_number
    if ((p_a) < (<i64>0)):
        return 0.0
    else:
        if ((p_a) > (b.v_read_last_age)):
            if ((b.v_gawa_last_band[1 * ix_(&s.err, l_g, 2)]) > (b.v_read_last_age)):
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 14
                return 0
            else:
                p_a = b.v_read_last_age
                return b.v_gawa_pct_array[1 * ix_(&s.err, l_g, 2) + 1 * 2 * ix_(&s.err, p_a, 121)]
        else:
            return b.v_gawa_pct_array[1 * ix_(&s.err, l_g, 2) + 1 * 2 * ix_(&s.err, p_a, 121)]

cdef inline double call_keyed_prem_scheduled_pm(Book *b, i64 nd, State *s, i64 t, i64 p_m) noexcept nogil:
    if ((p_m) < (<i64>0)):
        return 0.0
    else:
        if ((p_m) > (b.v_read_last_mth)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 15
            return 0
        else:
            return b.v_prem_amount_array[1 * ix_(&s.err, s.k_txn_number, 3) + 1 * 3 * ix_(&s.err, p_m, 1142)]

cdef inline double call_keyed_fund_expense_rate(Book *b, i64 nd, State *s, i64 t, i64 p_i) noexcept nogil:
    cdef i64 l_f = 0
    l_f = s.k_fund_set_number
    if (((p_i) < (<i64>1)) or ((p_i) > (b.v_read_last_sub_id)) or ((b.v_fund_held[1 * ix_(&s.err, l_f, 2) + 1 * 2 * ix_(&s.err, p_i, 10)]) == (<i64>0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 16
        return 0
    else:
        return b.v_fund_expense_array[1 * ix_(&s.err, l_f, 2) + 1 * 2 * ix_(&s.err, p_i, 10)]

cdef inline double call_keyed_mort_rate_base_at(Book *b, i64 nd, State *s, i64 t, i64 p_x) noexcept nogil:
    cdef i64 l_b = 0
    cdef i64 l_base = 0
    cdef i64 l_s = 0
    cdef i64 l_top = 0
    l_top = b.v_mort_last_age
    l_b = min_i(p_x, l_top)
    l_s = s.k_mort_schedule
    if (((l_b) < (b.v_mort_age_firsts[1 * ix_(&s.err, l_s, 3)])) or ((l_b) > (b.v_mort_age_lasts[1 * ix_(&s.err, l_s, 3)]))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 17
        return 0
    else:
        l_base = b.v_mort_age_base
        if (((l_b) < (l_base)) or ((l_b) > (b.v_read_last_age))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 17
            return 0
        else:
            return b.v_mort_table_array[1 * ix_(&s.err, l_s, 3) + 1 * 3 * ix_(&s.err, (<i64>(<u64>(l_b) - <u64>(l_base))), 81)]

cdef inline double call_keyed_surr_charge_rate_at(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef i64 l_c = 0
    cdef i64 l_last = 0
    cdef i64 l_y = 0
    l_c = s.k_cdsc_number
    if ((p_k) < (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 18
        return 0
    else:
        l_last = b.v_cdsc_last_years[1 * ix_(&s.err, l_c, 3)]
        l_y = min_i(p_k, l_last)
        if ((l_y) > (floordiv_i_(&s.err, b.v_read_last_mth, <i64>12))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 18
            return 0
        else:
            return b.v_surr_charge_rate_array[1 * ix_(&s.err, l_c, 3) + 1 * 3 * ix_(&s.err, l_y, 96)]

cdef inline void initialize(Book *b, i64 nd, State *s, i64 horizon) noexcept nogil:
    s.err = 0
    s.cell_error = 0
    s.time_cmt10 = -1
    s.time_scenario_rate_CMT10 = -1
    s.time_inflation_factor = -1
    s.time_scenario_rate_VIX_SQ = -1
    s.ready_proj_len = False
    s.k_premium_tax_rate = constant_premium_tax_rate(b, nd, s, 0)
    s.k_duration_mth_init = constant_duration_mth_init(b, nd, s, 0)
    s.k_gawa_pct_init = constant_gawa_pct_init(b, nd, s, 0)
    s.k_age_at_entry = constant_age_at_entry(b, nd, s, 0)
    s.k_policy_term = constant_policy_term(b, nd, s, 0)
    s.k_maturity_mth = constant_maturity_mth(b, nd, s, 0)
    s.k_phi_glwb_init = constant_phi_glwb_init(b, nd, s, 0)
    s.k_fund_set_number = constant_fund_set_number(b, nd, s, 0)
    s.k_subaccount_count = constant_subaccount_count(b, nd, s, 0)
    s.k_av_pp_init = constant_av_pp_init(b, nd, s, 0)
    s.k_is_fee_reset_vix = constant_is_fee_reset_vix(b, nd, s, 0)
    s.k_is_gmdb_rollup = constant_is_gmdb_rollup(b, nd, s, 0)
    s.k_stepup_base_pp_ytd_init = constant_stepup_base_pp_ytd_init(b, nd, s, 0)
    s.k_is_stepup_highest_quarterly = constant_is_stepup_highest_quarterly(b, nd, s, 0)
    s.k_is_gmdb_ratchet = constant_is_gmdb_ratchet(b, nd, s, 0)
    s.k_has_wd_init = constant_has_wd_init(b, nd, s, 0)
    s.k_gwb_adj_year = constant_gwb_adj_year(b, nd, s, 0)
    s.k_is_inforce = constant_is_inforce(b, nd, s, 0)
    s.k_t_entry = constant_t_entry(b, nd, s, 0)
    s.k_policy_count = constant_policy_count(b, nd, s, 0)
    s.k_pols_if_init = constant_pols_if_init(b, nd, s, 0)
    s.k_rollup_pct = constant_rollup_pct(b, nd, s, 0)
    s.k_forlife_flag = constant_forlife_flag(b, nd, s, 0)
    s.k_gmdb_factor_acc_ytd_init = constant_gmdb_factor_acc_ytd_init(b, nd, s, 0)
    s.k_rate_scenario_number = constant_rate_scenario_number(b, nd, s, 0)
    s.k_adj_pp_init = constant_adj_pp_init(b, nd, s, 0)
    s.k_bb_pp_init = constant_bb_pp_init(b, nd, s, 0)
    s.k_sum_wd_pp_ytd_init = constant_sum_wd_pp_ytd_init(b, nd, s, 0)
    s.k_return_scenario_number = constant_return_scenario_number(b, nd, s, 0)
    s.k_np_pp_init = constant_np_pp_init(b, nd, s, 0)
    s.k_is_gmdb_basic = constant_is_gmdb_basic(b, nd, s, 0)
    s.k_mort_schedule = constant_mort_schedule(b, nd, s, 0)
    s.k_is_stepup_annual = constant_is_stepup_annual(b, nd, s, 0)
    s.k_is_fee_reset_none = constant_is_fee_reset_none(b, nd, s, 0)
    s.k_wd_intensity = constant_wd_intensity(b, nd, s, 0)
    s.k_is_fee_reset_quinquennial = constant_is_fee_reset_quinquennial(b, nd, s, 0)
    s.k_gawa_grid_number = constant_gawa_grid_number(b, nd, s, 0)
    s.k_point_id = constant_point_id(b, nd, s, 0)
    s.k_gwb_pp_init = constant_gwb_pp_init(b, nd, s, 0)
    s.k_wd_start_age = constant_wd_start_age(b, nd, s, 0)
    s.k_is_rollup_cmt_linked = constant_is_rollup_cmt_linked(b, nd, s, 0)
    s.k_txn_number = constant_txn_number(b, nd, s, 0)
    s.k_wd_this_year_init = constant_wd_this_year_init(b, nd, s, 0)
    s.k_rp_pp_init = constant_rp_pp_init(b, nd, s, 0)
    s.k_bonus_end_init = constant_bonus_end_init(b, nd, s, 0)
    s.k_cdsc_number = constant_cdsc_number(b, nd, s, 0)
    s.k_rb_pp_init = constant_rb_pp_init(b, nd, s, 0)
    s.k_gmdb_dfd_acc_pp_ytd_init = constant_gmdb_dfd_acc_pp_ytd_init(b, nd, s, 0)
    s.k_premium_single = constant_premium_single(b, nd, s, 0)
    s.k_is_rollup_fixed = constant_is_rollup_fixed(b, nd, s, 0)
    s.k_gawa_pp_init = constant_gawa_pp_init(b, nd, s, 0)
    s.k_rb_pp_prev_anniv_init = constant_rb_pp_prev_anniv_init(b, nd, s, 0)
    s.k_free_wd_used_cum_pp_ytd_init = constant_free_wd_used_cum_pp_ytd_init(b, nd, s, 0)
    s.length = lazy_constant_proj_len(b, nd, s, 0)
    if not 0 <= s.length <= horizon:
        s.err |= 32


cdef inline void report_boundary(State *s, i64 tick, i64 horizon, double *out) noexcept nogil:
    if 0 <= tick - 10 < s.length:
        out[0 * horizon + tick - 10] += s.v_pols_if
    if 0 <= tick - 10 < s.length:
        out[1 * horizon + tick - 10] += s.v_premiums
    if 0 <= tick - 10 < s.length:
        out[2 * horizon + tick - 10] += s.v_asset_charges
    if 0 <= tick - 10 < s.length:
        out[3 * horizon + tick - 10] += s.v_fees_glwb
    if 0 <= tick - 10 < s.length:
        out[4 * horizon + tick - 10] += s.v_fees_gmdb
    if 0 <= tick - 10 < s.length:
        out[5 * horizon + tick - 10] += s.v_maint_fees
    if 0 <= tick - 10 < s.length:
        out[6 * horizon + tick - 10] += s.v_withdrawals
    if 0 <= tick - 10 < s.length:
        out[7 * horizon + tick - 10] += s.v_glwb_payments
    if 0 <= tick - 10 < s.length:
        out[8 * horizon + tick - 10] += s.v_claims_DEATH
    if 0 <= tick - 11 < s.length:
        out[9 * horizon + tick - 11] += s.v_claims_LAPSE
    if 0 <= tick - 11 < s.length:
        out[10 * horizon + tick - 11] += s.v_claims_MATURITY
    if 0 <= tick - 10 < s.length:
        out[11 * horizon + tick - 10] += s.v_expenses
    if 0 <= tick - 10 < s.length:
        out[12 * horizon + tick - 10] += s.v_commissions
    if 0 <= tick - 10 < s.length:
        out[13 * horizon + tick - 10] += s.v_premium_taxes
    if 0 <= tick - 11 < s.length:
        out[14 * horizon + tick - 11] += s.v_net_cf

cdef inline void decisions_boundary(State *s, i64 tick, i64 horizon, i64 *out) noexcept nogil:
    if 0 <= tick - 0 < s.length:
        out[0 * horizon + tick - 0] = s.v_duration_mth
    if 0 <= tick - 0 < s.length:
        out[1 * horizon + tick - 0] = s.v_is_active
    if 0 <= tick - 0 < s.length:
        out[2 * horizon + tick - 0] = s.v_depleted_open
    if 0 <= tick - 0 < s.length:
        out[3 * horizon + tick - 0] = s.v_is_year_start
    if 0 <= tick - 0 < s.length:
        out[4 * horizon + tick - 0] = s.v_duration
    if 0 <= tick - 0 < s.length:
        out[5 * horizon + tick - 0] = s.v_age
    if 0 <= tick - 0 < s.length:
        out[6 * horizon + tick - 0] = s.v_is_wd_month
    if 0 <= tick - 0 < s.length:
        out[7 * horizon + tick - 0] = s.v_is_wd_taken
    if 0 <= tick - 0 < s.length:
        out[8 * horizon + tick - 0] = s.v_policy_year
    if 0 <= tick - 0 < s.length:
        out[9 * horizon + tick - 0] = s.v_wd_in_year
    if 0 <= tick - 0 < s.length:
        out[10 * horizon + tick - 0] = s.v_is_quarterly_anniv
    if 0 <= tick - 0 < s.length:
        out[11 * horizon + tick - 0] = s.v_is_first_wd
    if 0 <= tick - 0 < s.length:
        out[12 * horizon + tick - 0] = s.v_contract_quarter
    if 0 <= tick - 0 < s.length:
        out[13 * horizon + tick - 0] = s.v_is_anniv
    if 0 <= tick - 0 < s.length:
        out[14 * horizon + tick - 0] = s.v_is_gwb_adj_date
    if 0 <= tick - 0 < s.length:
        out[15 * horizon + tick - 0] = s.v_has_wd_by
    if 0 <= tick - 0 < s.length:
        out[16 * horizon + tick - 0] = s.v_year_open_mth
    if 0 <= tick - 0 < s.length:
        out[17 * horizon + tick - 0] = s.v_age_at_anniv
    if 0 <= tick - 0 < s.length:
        out[18 * horizon + tick - 0] = s.v_depleted_flag
    if 0 <= tick - 0 < s.length:
        out[19 * horizon + tick - 0] = s.v_is_stepup
    if 0 <= tick - 0 < s.length:
        out[20 * horizon + tick - 0] = s.v_bonus_end
    if 0 <= tick - 0 < s.length:
        out[21 * horizon + tick - 0] = s.v_anniv_mth

cdef void project(Book *b, State *s, i64 nd, i64 horizon, double *out,
                  i64 *decisions) noexcept nogil:
    cdef i64 t, _mx_loop_N, _mx_loop_c0
    initialize(b, nd, s, horizon)
    if s.err:
        return
    _mx_loop_N = s.length
    for _mx_loop_c0 in range(0, (_mx_loop_N + 10) + 1, 1):
        if (_mx_loop_N >= (_mx_loop_c0 + 1)):
            t = _mx_loop_c0
            s.v_duration_mth = phase_duration_mth(b, nd, s, t)
            s.r_duration_mth[t & 15] = s.v_duration_mth
            t = _mx_loop_c0
            s.v_is_active = phase_is_active(b, nd, s, t)
            s.r_is_active[t & 15] = s.v_is_active
            t = _mx_loop_c0
            s.v_depleted_open = phase_depleted_open(b, nd, s, t)
            t = _mx_loop_c0
            s.v_is_year_start = phase_is_year_start(b, nd, s, t)
            t = _mx_loop_c0
            s.v_duration = phase_duration(b, nd, s, t)
            t = _mx_loop_c0
            s.v_age = phase_age(b, nd, s, t)
            t = _mx_loop_c0
            s.v_is_wd_month = phase_is_wd_month(b, nd, s, t)
            t = _mx_loop_c0
            s.v_wd_scheduled_pp = phase_wd_scheduled_pp(b, nd, s, t)
            t = _mx_loop_c0
            s.v_is_wd_taken = phase_is_wd_taken(b, nd, s, t)
            t = _mx_loop_c0
            s.v_policy_year = phase_policy_year(b, nd, s, t)
            t = _mx_loop_c0
            s.v_wd_in_year = phase_wd_in_year(b, nd, s, t)
            s.r_wd_in_year[t & 15] = s.v_wd_in_year
        else:
            s.v_duration_mth = 0
            s.v_is_active = 0
            s.v_depleted_open = 0
            s.v_is_year_start = 0
            s.v_duration = 0
            s.v_age = 0
            s.v_is_wd_month = 0
            s.v_wd_scheduled_pp = 0
            s.v_is_wd_taken = 0
            s.v_policy_year = 0
            s.v_wd_in_year = 0
        if (_mx_loop_c0 >= 11):
            t = (_mx_loop_c0 - 11)
            s.v_lapse_wd_factor = phase_lapse_wd_factor(b, nd, s, t)
            t = (_mx_loop_c0 - 11)
            s.v_lapse_rate = phase_lapse_rate(b, nd, s, t)
            t = (_mx_loop_c0 - 11)
            s.v_lapse_rate_mth = phase_lapse_rate_mth(b, nd, s, t)
        else:
            s.v_lapse_wd_factor = 0
            s.v_lapse_rate = 0
            s.v_lapse_rate_mth = 0
            if (_mx_loop_c0 <= 9):
                s.v_pols_if_at_BEF_NB = 0
        if (_mx_loop_c0 == (_mx_loop_N + 10)):
            s.v_pols_if_at_BEF_NB = 0
            s.v_pols_if_at_BEF_DECR = 0
            s.v_pols_if = 0
            s.v_withdrawals = 0
        else:
            if (_mx_loop_c0 <= 9):
                s.v_pols_if_at_BEF_DECR = 0
            if (_mx_loop_c0 <= 9):
                s.v_pols_if = 0
            else:
                t = (_mx_loop_c0 - 10)
                s.v_pols_if_at_BEF_NB = phase_pols_if_at_BEF_NB(b, nd, s, t)
                s.r_pols_if_at_BEF_NB[t & 1] = s.v_pols_if_at_BEF_NB
                t = (_mx_loop_c0 - 10)
                s.v_pols_if_at_BEF_DECR = phase_pols_if_at_BEF_DECR(b, nd, s, t)
                s.r_pols_if_at_BEF_DECR[t & 1] = s.v_pols_if_at_BEF_DECR
            if (_mx_loop_c0 <= 9):
                s.v_withdrawals = 0
            else:
                t = (_mx_loop_c0 - 10)
                s.v_pols_if = phase_pols_if(b, nd, s, t)
                t = (_mx_loop_c0 - 10)
                s.v_withdrawals = phase_withdrawals(b, nd, s, t)
                s.r_withdrawals[t & 1] = s.v_withdrawals
            if (_mx_loop_N >= (_mx_loop_c0 + 1)):
                t = _mx_loop_c0
                s.v_is_quarterly_anniv = phase_is_quarterly_anniv(b, nd, s, t)
                t = _mx_loop_c0
                s.v_is_first_wd = phase_is_first_wd(b, nd, s, t)
                t = _mx_loop_c0
                s.v_prem_scheduled_pp = phase_prem_scheduled_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_premium_pp = phase_premium_pp(b, nd, s, t)
                s.r_premium_pp[t & 15] = s.v_premium_pp
                t = _mx_loop_c0
                s.v_prem_to_av_pp = phase_prem_to_av_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_gwb_pp_at_BEF_WD = phase_gwb_pp_at_BEF_WD(b, nd, s, t)
                t = _mx_loop_c0
                s.v_gawa_pp_at_BEF_WD = phase_gawa_pp_at_BEF_WD(b, nd, s, t)
                t = _mx_loop_c0
                s.v_wd_limit_pp = phase_wd_limit_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_wd_glwb_pp = phase_wd_glwb_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_wd_pp_due = phase_wd_pp_due(b, nd, s, t)
                t = _mx_loop_c0
                s.v_sa_pos_at_1_BEF_WD = phase_sa_pos_at_1_BEF_WD(b, nd, s, t)
                t = _mx_loop_c0
                s.v_sa_pos_at_0_BEF_WD = phase_sa_pos_at_0_BEF_WD(b, nd, s, t)
                t = _mx_loop_c0
                s.v_av_pp_at_BEF_WD = phase_av_pp_at_BEF_WD(b, nd, s, t)
                t = _mx_loop_c0
                s.v_wd_pp = phase_wd_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_sum_wd_pp = phase_sum_wd_pp(b, nd, s, t)
                s.r_sum_wd_pp[t & 1] = s.v_sum_wd_pp
                t = _mx_loop_c0
                s.v_wd_excess_pp = phase_wd_excess_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_wd_nonexcess_pp = phase_wd_nonexcess_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_cv_pre_excess_pp = phase_cv_pre_excess_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_excess_factor = phase_excess_factor(b, nd, s, t)
                t = _mx_loop_c0
                s.v_gwb_pp_at_BEF_ANNIV = phase_gwb_pp_at_BEF_ANNIV(b, nd, s, t)
                t = _mx_loop_c0
                s.v_contract_quarter = phase_contract_quarter(b, nd, s, t)
                s.r_contract_quarter[t & 1] = s.v_contract_quarter
                t = _mx_loop_c0
                s.v_phi_glwb_vix_at = phase_phi_glwb_vix_at(b, nd, s, t)
                s.r_phi_glwb_vix_at[t & 1] = s.v_phi_glwb_vix_at
                t = _mx_loop_c0
                s.v_phi_glwb = phase_phi_glwb(b, nd, s, t)
                t = _mx_loop_c0
                s.v_fee_glwb_pp_due = phase_fee_glwb_pp_due(b, nd, s, t)
                t = _mx_loop_c0
                s.v_sa_pos_at_0_BEF_FEE = phase_sa_pos_at_0_BEF_FEE(b, nd, s, t)
                t = _mx_loop_c0
                s.v_sa_pos_at_1_BEF_FEE = phase_sa_pos_at_1_BEF_FEE(b, nd, s, t)
                t = _mx_loop_c0
                s.v_av_pp_at_BEF_FEE = phase_av_pp_at_BEF_FEE(b, nd, s, t)
                t = _mx_loop_c0
                s.v_phi_gmdb = phase_phi_gmdb(b, nd, s, t)
                t = _mx_loop_c0
                s.v_rb_pp_at_BEF_ANNIV = phase_rb_pp_at_BEF_ANNIV(b, nd, s, t)
                t = _mx_loop_c0
                s.v_fee_gmdb_pp_due = phase_fee_gmdb_pp_due(b, nd, s, t)
                t = _mx_loop_c0
                s.v_is_anniv = phase_is_anniv(b, nd, s, t)
                t = _mx_loop_c0
                s.v_maint_fee_pp_due = phase_maint_fee_pp_due(b, nd, s, t)
                t = _mx_loop_c0
                s.v_charge_pp_due = phase_charge_pp_due(b, nd, s, t)
                t = _mx_loop_c0
                s.v_charge_scale = phase_charge_scale(b, nd, s, t)
                t = _mx_loop_c0
                s.v_charge_pp = phase_charge_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_sa_pos_1 = phase_sa_pos_1(b, nd, s, t)
                s.r_sa_pos_1[t & 1] = s.v_sa_pos_1
                t = _mx_loop_c0
                s.v_sa_pos_0 = phase_sa_pos_0(b, nd, s, t)
                s.r_sa_pos_0[t & 1] = s.v_sa_pos_0
                t = _mx_loop_c0
                s.v_fee_gmdb_pp = phase_fee_gmdb_pp(b, nd, s, t)
                s.r_fee_gmdb_pp[t & 15] = s.v_fee_gmdb_pp
                t = _mx_loop_c0
                s.v_free_wd_allow = phase_free_wd_allow(b, nd, s, t)
                t = _mx_loop_c0
                s.v_free_wd_avail = phase_free_wd_avail(b, nd, s, t)
                t = _mx_loop_c0
                s.v_wd_free_pp = phase_wd_free_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_free_wd_used_cum_pp = phase_free_wd_used_cum_pp(b, nd, s, t)
                s.r_free_wd_used_cum_pp[t & 1] = s.v_free_wd_used_cum_pp
                t = _mx_loop_c0
                s.v_rp_reduction_pp = phase_rp_reduction_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_rp_pp = phase_rp_pp(b, nd, s, t)
                s.r_rp_pp[t & 1] = s.v_rp_pp
                t = _mx_loop_c0
                s.v_av_pp = phase_av_pp(b, nd, s, t)
                s.r_av_pp[t & 15] = s.v_av_pp
                t = _mx_loop_c0
                s.v_surr_free_pp = phase_surr_free_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_surr_chargeable_pp = phase_surr_chargeable_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_surr_charge_rate = phase_surr_charge_rate(b, nd, s, t)
                t = _mx_loop_c0
                s.v_surr_charge_pp = phase_surr_charge_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_surr_benefit_pp = phase_surr_benefit_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_claim_pp_LAPSE = phase_claim_pp_LAPSE(b, nd, s, t)
                s.r_claim_pp_LAPSE[t & 15] = s.v_claim_pp_LAPSE
                t = _mx_loop_c0
                s.v_claim_pp_MATURITY = phase_claim_pp_MATURITY(b, nd, s, t)
                s.r_claim_pp_MATURITY[t & 15] = s.v_claim_pp_MATURITY
                t = _mx_loop_c0
                s.v_wd_exempt_pp = phase_wd_exempt_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_wd_chargeable_pp = phase_wd_chargeable_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_wd_charge_pp = phase_wd_charge_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_wd_payment_pp = phase_wd_payment_pp(b, nd, s, t)
                s.r_wd_payment_pp[t & 15] = s.v_wd_payment_pp
                t = _mx_loop_c0
                s.v_is_gwb_adj_date = phase_is_gwb_adj_date(b, nd, s, t)
                t = _mx_loop_c0
                s.v_has_wd_by = phase_has_wd_by(b, nd, s, t)
                s.r_has_wd_by[t & 1] = s.v_has_wd_by
                t = _mx_loop_c0
                s.v_rollup_rate = phase_rollup_rate(b, nd, s, t)
                t = _mx_loop_c0
                s.v_year_open_mth = phase_year_open_mth(b, nd, s, t)
                t = _mx_loop_c0
                s.v_rb_pp_at_BEF_WD = phase_rb_pp_at_BEF_WD(b, nd, s, t)
                t = _mx_loop_c0
                s.v_rb_entry_bef_wd = phase_rb_entry_bef_wd(b, nd, s, t)
                s.r_rb_entry_bef_wd[t & 1] = s.v_rb_entry_bef_wd
                t = _mx_loop_c0
                s.v_rb_prior_anniv_pp = phase_rb_prior_anniv_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_gmdb_allow_pp = phase_gmdb_allow_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_gmdb_wd_dfd_pp = phase_gmdb_wd_dfd_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_gmdb_dfd_acc_pp = phase_gmdb_dfd_acc_pp(b, nd, s, t)
                s.r_gmdb_dfd_acc_pp[t & 1] = s.v_gmdb_dfd_acc_pp
                t = _mx_loop_c0
                s.v_gmdb_wd_excess_pp = phase_gmdb_wd_excess_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_gmdb_wd_factor = phase_gmdb_wd_factor(b, nd, s, t)
                t = _mx_loop_c0
                s.v_gmdb_factor_acc = phase_gmdb_factor_acc(b, nd, s, t)
                s.r_gmdb_factor_acc[t & 1] = s.v_gmdb_factor_acc
                t = _mx_loop_c0
                s.v_age_at_anniv = phase_age_at_anniv(b, nd, s, t)
                t = _mx_loop_c0
                s.v_rb_pp = phase_rb_pp(b, nd, s, t)
                s.r_rb_pp[t & 15] = s.v_rb_pp
                t = _mx_loop_c0
                s.v_np_pp = phase_np_pp(b, nd, s, t)
                s.r_np_pp[t & 1] = s.v_np_pp
                t = _mx_loop_c0
                s.v_gmdb_guarantee_pp = phase_gmdb_guarantee_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_moneyness_gmdb = phase_moneyness_gmdb(b, nd, s, t)
                t = _mx_loop_c0
                s.v_adj_pp_bef_anniv = phase_adj_pp_bef_anniv(b, nd, s, t)
                t = _mx_loop_c0
                s.v_bb_pp_bef_anniv = phase_bb_pp_bef_anniv(b, nd, s, t)
                t = _mx_loop_c0
                s.v_bonus_pp = phase_bonus_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_gwb_pp_aft_bonus = phase_gwb_pp_aft_bonus(b, nd, s, t)
                t = _mx_loop_c0
                s.v_stepup_base_pp = phase_stepup_base_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_gwb_pp_aft_stepup = phase_gwb_pp_aft_stepup(b, nd, s, t)
                t = _mx_loop_c0
                s.v_depleted_flag = phase_depleted_flag(b, nd, s, t)
                s.r_depleted_flag[t & 1] = s.v_depleted_flag
                t = _mx_loop_c0
                s.v_glwb_payment_pp = phase_glwb_payment_pp(b, nd, s, t)
                s.r_glwb_payment_pp[t & 15] = s.v_glwb_payment_pp
                t = _mx_loop_c0
                s.v_gwb_pp = phase_gwb_pp(b, nd, s, t)
                s.r_gwb_pp[t & 1] = s.v_gwb_pp
                t = _mx_loop_c0
                s.v_moneyness_glwb = phase_moneyness_glwb(b, nd, s, t)
                t = _mx_loop_c0
                s.v_lapse_dyn_mult = phase_lapse_dyn_mult(b, nd, s, t)
                s.r_lapse_dyn_mult[t & 15] = s.v_lapse_dyn_mult
                t = _mx_loop_c0
                s.v_gawa_pp_at_BEF_ANNIV = phase_gawa_pp_at_BEF_ANNIV(b, nd, s, t)
                t = _mx_loop_c0
                s.v_gawa_pct_fixed = phase_gawa_pct_fixed(b, nd, s, t)
                s.r_gawa_pct_fixed[t & 1] = s.v_gawa_pct_fixed
                t = _mx_loop_c0
                s.v_is_stepup = phase_is_stepup(b, nd, s, t)
                t = _mx_loop_c0
                s.v_gawa_pp = phase_gawa_pp(b, nd, s, t)
                s.r_gawa_pp[t & 1] = s.v_gawa_pp
                t = _mx_loop_c0
                s.v_bb_pp = phase_bb_pp(b, nd, s, t)
                s.r_bb_pp[t & 1] = s.v_bb_pp
                t = _mx_loop_c0
                s.v_bonus_end = phase_bonus_end(b, nd, s, t)
                s.r_bonus_end[t & 1] = s.v_bonus_end
                t = _mx_loop_c0
                s.v_db_pp = phase_db_pp(b, nd, s, t)
                t = _mx_loop_c0
                s.v_claim_pp_DEATH = phase_claim_pp_DEATH(b, nd, s, t)
                s.r_claim_pp_DEATH[t & 15] = s.v_claim_pp_DEATH
                t = _mx_loop_c0
                s.v_adj_pp = phase_adj_pp(b, nd, s, t)
                s.r_adj_pp[t & 1] = s.v_adj_pp
                t = _mx_loop_c0
                s.v_fee_glwb_pp = phase_fee_glwb_pp(b, nd, s, t)
                s.r_fee_glwb_pp[t & 15] = s.v_fee_glwb_pp
                t = _mx_loop_c0
                s.v_maint_fee_pp = phase_maint_fee_pp(b, nd, s, t)
                s.r_maint_fee_pp[t & 15] = s.v_maint_fee_pp
                t = _mx_loop_c0
                s.v_sa_pos_at_0_BEF_INV = phase_sa_pos_at_0_BEF_INV(b, nd, s, t)
                t = _mx_loop_c0
                s.v_sa_pos_at_1_BEF_INV = phase_sa_pos_at_1_BEF_INV(b, nd, s, t)
                t = _mx_loop_c0
                s.v_asset_charge_pp = phase_asset_charge_pp(b, nd, s, t)
                s.r_asset_charge_pp[t & 15] = s.v_asset_charge_pp
                t = _mx_loop_c0
                s.v_mort_rate = phase_mort_rate(b, nd, s, t)
                t = _mx_loop_c0
                s.v_mort_rate_mth = phase_mort_rate_mth(b, nd, s, t)
                s.r_mort_rate_mth[t & 15] = s.v_mort_rate_mth
        if (_mx_loop_c0 >= _mx_loop_N):
            s.v_is_quarterly_anniv = 0
            s.v_is_first_wd = 0
            s.v_prem_scheduled_pp = 0
            s.v_premium_pp = 0
            s.v_prem_to_av_pp = 0
            s.v_gwb_pp_at_BEF_WD = 0
            s.v_gawa_pp_at_BEF_WD = 0
            s.v_wd_limit_pp = 0
            s.v_wd_glwb_pp = 0
            s.v_wd_pp_due = 0
            s.v_sa_pos_at_1_BEF_WD = 0
            s.v_sa_pos_at_0_BEF_WD = 0
            s.v_av_pp_at_BEF_WD = 0
            s.v_wd_pp = 0
            s.v_sum_wd_pp = 0
            s.v_wd_excess_pp = 0
            s.v_wd_nonexcess_pp = 0
            s.v_cv_pre_excess_pp = 0
            s.v_excess_factor = 0
            s.v_gwb_pp_at_BEF_ANNIV = 0
            s.v_contract_quarter = 0
            s.v_phi_glwb_vix_at = 0
            s.v_phi_glwb = 0
            s.v_fee_glwb_pp_due = 0
            s.v_sa_pos_at_0_BEF_FEE = 0
            s.v_sa_pos_at_1_BEF_FEE = 0
            s.v_av_pp_at_BEF_FEE = 0
            s.v_phi_gmdb = 0
            s.v_rb_pp_at_BEF_ANNIV = 0
            s.v_fee_gmdb_pp_due = 0
            s.v_is_anniv = 0
            s.v_maint_fee_pp_due = 0
            s.v_charge_pp_due = 0
            s.v_charge_scale = 0
            s.v_charge_pp = 0
            s.v_sa_pos_1 = 0
            s.v_sa_pos_0 = 0
            s.v_fee_gmdb_pp = 0
            s.v_free_wd_allow = 0
            s.v_free_wd_avail = 0
            s.v_wd_free_pp = 0
            s.v_free_wd_used_cum_pp = 0
            s.v_rp_reduction_pp = 0
            s.v_rp_pp = 0
            s.v_av_pp = 0
            s.v_surr_free_pp = 0
            s.v_surr_chargeable_pp = 0
            s.v_surr_charge_rate = 0
            s.v_surr_charge_pp = 0
            s.v_surr_benefit_pp = 0
            s.v_claim_pp_LAPSE = 0
            s.v_claim_pp_MATURITY = 0
            s.v_wd_exempt_pp = 0
            s.v_wd_chargeable_pp = 0
            s.v_wd_charge_pp = 0
            s.v_wd_payment_pp = 0
            s.v_is_gwb_adj_date = 0
            s.v_has_wd_by = 0
            s.v_rollup_rate = 0
            s.v_year_open_mth = 0
            s.v_rb_pp_at_BEF_WD = 0
            s.v_rb_entry_bef_wd = 0
            s.v_rb_prior_anniv_pp = 0
            s.v_gmdb_allow_pp = 0
            s.v_gmdb_wd_dfd_pp = 0
            s.v_gmdb_dfd_acc_pp = 0
            s.v_gmdb_wd_excess_pp = 0
            s.v_gmdb_wd_factor = 0
            s.v_gmdb_factor_acc = 0
            s.v_age_at_anniv = 0
            s.v_rb_pp = 0
            s.v_np_pp = 0
            s.v_gmdb_guarantee_pp = 0
            s.v_moneyness_gmdb = 0
            s.v_adj_pp_bef_anniv = 0
            s.v_bb_pp_bef_anniv = 0
            s.v_bonus_pp = 0
            s.v_gwb_pp_aft_bonus = 0
            s.v_stepup_base_pp = 0
            s.v_gwb_pp_aft_stepup = 0
            s.v_depleted_flag = 0
            s.v_glwb_payment_pp = 0
            s.v_gwb_pp = 0
            s.v_moneyness_glwb = 0
            s.v_lapse_dyn_mult = 0
            s.v_gawa_pp_at_BEF_ANNIV = 0
            s.v_gawa_pct_fixed = 0
            s.v_is_stepup = 0
            s.v_gawa_pp = 0
            s.v_bb_pp = 0
            s.v_bonus_end = 0
            s.v_db_pp = 0
            s.v_claim_pp_DEATH = 0
            s.v_adj_pp = 0
            s.v_fee_glwb_pp = 0
            s.v_maint_fee_pp = 0
            s.v_sa_pos_at_0_BEF_INV = 0
            s.v_sa_pos_at_1_BEF_INV = 0
            s.v_asset_charge_pp = 0
            s.v_mort_rate = 0
            s.v_mort_rate_mth = 0
        if (_mx_loop_c0 <= 9):
            s.v_premiums = 0
            s.v_commissions = 0
            s.v_premium_taxes = 0
            s.v_pols_death = 0
            s.v_pols_decr_DEATH = 0
            s.v_claims_DEATH = 0
            s.v_fees_gmdb = 0
            s.v_fees_glwb = 0
            s.v_maint_fees = 0
            s.v_asset_charges = 0
            s.v_charge_income = 0
            s.v_expenses = 0
        else:
            if (_mx_loop_c0 == (_mx_loop_N + 10)):
                s.v_premiums = 0
            if (_mx_loop_c0 == (_mx_loop_N + 10)):
                s.v_commissions = 0
            if (_mx_loop_c0 == (_mx_loop_N + 10)):
                s.v_premium_taxes = 0
            if (_mx_loop_c0 == (_mx_loop_N + 10)):
                s.v_pols_death = 0
            if (_mx_loop_c0 == (_mx_loop_N + 10)):
                s.v_pols_decr_DEATH = 0
            if (_mx_loop_c0 == (_mx_loop_N + 10)):
                s.v_claims_DEATH = 0
            if (_mx_loop_c0 == (_mx_loop_N + 10)):
                s.v_fees_gmdb = 0
            if (_mx_loop_c0 == (_mx_loop_N + 10)):
                s.v_fees_glwb = 0
            if (_mx_loop_c0 == (_mx_loop_N + 10)):
                s.v_maint_fees = 0
            if ((_mx_loop_N + 9) >= _mx_loop_c0):
                t = (_mx_loop_c0 - 10)
                s.v_premiums = phase_premiums(b, nd, s, t)
                s.r_premiums[t & 1] = s.v_premiums
                t = (_mx_loop_c0 - 10)
                s.v_commissions = phase_commissions(b, nd, s, t)
                s.r_commissions[t & 1] = s.v_commissions
                t = (_mx_loop_c0 - 10)
                s.v_premium_taxes = phase_premium_taxes(b, nd, s, t)
                s.r_premium_taxes[t & 1] = s.v_premium_taxes
                t = (_mx_loop_c0 - 10)
                s.v_pols_death = phase_pols_death(b, nd, s, t)
                t = (_mx_loop_c0 - 10)
                s.v_pols_decr_DEATH = phase_pols_decr_DEATH(b, nd, s, t)
                t = (_mx_loop_c0 - 10)
                s.v_claims_DEATH = phase_claims_DEATH(b, nd, s, t)
                s.r_claims_DEATH[t & 1] = s.v_claims_DEATH
                t = (_mx_loop_c0 - 10)
                s.v_fees_gmdb = phase_fees_gmdb(b, nd, s, t)
                t = (_mx_loop_c0 - 10)
                s.v_fees_glwb = phase_fees_glwb(b, nd, s, t)
                t = (_mx_loop_c0 - 10)
                s.v_maint_fees = phase_maint_fees(b, nd, s, t)
                t = (_mx_loop_c0 - 10)
                s.v_asset_charges = phase_asset_charges(b, nd, s, t)
                t = (_mx_loop_c0 - 10)
                s.v_charge_income = phase_charge_income(b, nd, s, t)
                s.r_charge_income[t & 1] = s.v_charge_income
            else:
                s.v_asset_charges = 0
            if (_mx_loop_c0 == (_mx_loop_N + 10)):
                s.v_charge_income = 0
            if ((_mx_loop_N + 9) >= _mx_loop_c0):
                t = (_mx_loop_c0 - 10)
                s.v_expenses = phase_expenses(b, nd, s, t)
                s.r_expenses[t & 1] = s.v_expenses
            else:
                s.v_expenses = 0
            if (_mx_loop_c0 >= 11):
                t = (_mx_loop_c0 - 11)
                s.v_pols_lapse = phase_pols_lapse(b, nd, s, t)
                t = (_mx_loop_c0 - 11)
                s.v_pols_decr_LAPSE = phase_pols_decr_LAPSE(b, nd, s, t)
                t = (_mx_loop_c0 - 11)
                s.v_claims_LAPSE = phase_claims_LAPSE(b, nd, s, t)
                t = (_mx_loop_c0 - 11)
                s.v_pols_if_at_AFT_DECR = phase_pols_if_at_AFT_DECR(b, nd, s, t)
                t = (_mx_loop_c0 - 11)
                s.v_pols_maturity = phase_pols_maturity(b, nd, s, t)
                t = (_mx_loop_c0 - 11)
                s.v_pols_decr_MATURITY = phase_pols_decr_MATURITY(b, nd, s, t)
                t = (_mx_loop_c0 - 11)
                s.v_claims_MATURITY = phase_claims_MATURITY(b, nd, s, t)
                t = (_mx_loop_c0 - 11)
                s.v_claims_ALL = phase_claims_ALL(b, nd, s, t)
                t = (_mx_loop_c0 - 11)
                s.v_net_cf = phase_net_cf(b, nd, s, t)
        if (_mx_loop_c0 <= 10):
            s.v_pols_lapse = 0
            s.v_pols_decr_LAPSE = 0
            s.v_claims_LAPSE = 0
            s.v_pols_if_at_AFT_DECR = 0
            s.v_pols_maturity = 0
            s.v_pols_decr_MATURITY = 0
            s.v_claims_MATURITY = 0
            s.v_claims_ALL = 0
            s.v_net_cf = 0
        if (_mx_loop_N >= (_mx_loop_c0 + 1)):
            t = _mx_loop_c0
            s.v_lapse_rate_base = phase_lapse_rate_base(b, nd, s, t)
            s.r_lapse_rate_base[t & 15] = s.v_lapse_rate_base
        else:
            s.v_lapse_rate_base = 0
        if (_mx_loop_c0 <= 9):
            s.v_glwb_payments = 0
            s.v_pols_if_at_BEF_LAPSE = 0
        else:
            if ((_mx_loop_N + 9) >= _mx_loop_c0):
                t = (_mx_loop_c0 - 10)
                s.v_glwb_payments = phase_glwb_payments(b, nd, s, t)
                s.r_glwb_payments[t & 1] = s.v_glwb_payments
            else:
                s.v_glwb_payments = 0
            if ((_mx_loop_N + 9) >= _mx_loop_c0):
                t = (_mx_loop_c0 - 10)
                s.v_pols_if_at_BEF_LAPSE = phase_pols_if_at_BEF_LAPSE(b, nd, s, t)
                s.r_pols_if_at_BEF_LAPSE[t & 1] = s.v_pols_if_at_BEF_LAPSE
        if (_mx_loop_N >= (_mx_loop_c0 + 1)):
            t = _mx_loop_c0
            s.v_pols_new_biz = phase_pols_new_biz(b, nd, s, t)
            s.r_pols_new_biz[t & 15] = s.v_pols_new_biz
            t = _mx_loop_c0
            s.v_anniv_mth = phase_anniv_mth(b, nd, s, t)
            s.r_anniv_mth[t & 15] = s.v_anniv_mth
        else:
            if (_mx_loop_c0 == (_mx_loop_N + 10)):
                s.v_pols_if_at_BEF_LAPSE = 0
            s.v_pols_new_biz = 0
            s.v_anniv_mth = 0
        report_boundary(s, _mx_loop_c0, horizon, out)
        if decisions != NULL:
            decisions_boundary(s, _mx_loop_c0, horizon, decisions)

ctypedef void (*ProjectionFn)(Book *, State *, i64, i64, double *, i64 *) noexcept nogil
cdef volatile ProjectionFn run_projection = project

QUANTITIES = ('pols_if', 'premiums', 'asset_charges', 'fees_glwb', 'fees_gmdb', 'maint_fees', 'withdrawals', 'glwb_payments', 'claims_death', 'claims_lapse', 'claims_maturity', 'expenses', 'commissions', 'premium_taxes', 'net_cf')
DECISIONS = ('duration_mth', 'is_active', 'depleted_open', 'is_year_start', 'duration', 'age', 'is_wd_month', 'is_wd_taken', 'policy_year', 'wd_in_year', 'is_quarterly_anniv', 'is_first_wd', 'contract_quarter', 'is_anniv', 'is_gwb_adj_date', 'has_wd_by', 'year_open_mth', 'age_at_anniv', 'depleted_flag', 'is_stepup', 'bonus_end', 'anniv_mth')

cdef class PreparedLoop:
    cdef Book book
    cdef list owners
    cdef _c_Projection space
    cdef object data
    cdef bint ready

    cdef void check_binding(self) except *:
        if self.space is None or self.data is not self.space.data:
            raise ValueError("The scheduled input space changed. Bind the report again.")
        if self.space.issue_age_min != 35:
            raise ValueError("Scheduled reference issue_age_min has changed")
        if self.space.issue_age_max != 85:
            raise ValueError("Scheduled reference issue_age_max has changed")
        if self.space.glwb_issue_age_max != 80:
            raise ValueError("Scheduled reference glwb_issue_age_max has changed")
        if self.space.gmdb_issue_age_max != 79:
            raise ValueError("Scheduled reference gmdb_issue_age_max has changed")
        if self.space.subaccount_id_max != 9:
            raise ValueError("Scheduled reference subaccount_id_max has changed")
        if self.space.omega_age != 120:
            raise ValueError("Scheduled reference omega_age has changed")
        if float(self.space.asset_charge_me).hex() != '0x1.47ae147ae147bp-7':
            raise ValueError("Scheduled reference asset_charge_me has changed")
        if float(self.space.asset_charge_admin).hex() != '0x1.89374bc6a7efap-9':
            raise ValueError("Scheduled reference asset_charge_admin has changed")
        if float(self.space.phi_glwb_curr).hex() != '0x1.999999999999ap-7':
            raise ValueError("Scheduled reference phi_glwb_curr has changed")
        if float(self.space.phi_glwb_max).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference phi_glwb_max has changed")
        if float(self.space.phi_gmdb_curr).hex() != '0x1.26e978d4fdf3bp-7':
            raise ValueError("Scheduled reference phi_gmdb_curr has changed")
        if float(self.space.phi_gmdb_max).hex() != '0x1.26e978d4fdf3bp-6':
            raise ValueError("Scheduled reference phi_gmdb_max has changed")
        if float(self.space.fee_increase_max).hex() != '0x1.47ae147ae147bp-9':
            raise ValueError("Scheduled reference fee_increase_max has changed")
        if self.space.fee_reset_years != 5:
            raise ValueError("Scheduled reference fee_reset_years has changed")
        if float(self.space.maint_fee).hex() != '0x1.1800000000000p+5':
            raise ValueError("Scheduled reference maint_fee has changed")
        if float(self.space.maint_fee_waiver_av).hex() != '0x1.86a0000000000p+15':
            raise ValueError("Scheduled reference maint_fee_waiver_av has changed")
        if float(self.space.free_wd_rate).hex() != '0x1.999999999999ap-4':
            raise ValueError("Scheduled reference free_wd_rate has changed")
        if self.space.surr_charge_years != 7:
            raise ValueError("Scheduled reference surr_charge_years has changed")
        if float(self.space.bonus_pct).hex() != '0x1.eb851eb851eb8p-5':
            raise ValueError("Scheduled reference bonus_pct has changed")
        if self.space.bonus_period_years != 10:
            raise ValueError("Scheduled reference bonus_period_years has changed")
        if self.space.bonus_restart_age != 81:
            raise ValueError("Scheduled reference bonus_restart_age has changed")
        if float(self.space.gwb_cap).hex() != '0x1.312d000000000p+23':
            raise ValueError("Scheduled reference gwb_cap has changed")
        if float(self.space.gwb_adj_pct).hex() != '0x1.0cccccccccccdp+0':
            raise ValueError("Scheduled reference gwb_adj_pct has changed")
        if self.space.gwb_adj_age != 70:
            raise ValueError("Scheduled reference gwb_adj_age has changed")
        if self.space.gwb_adj_min_year != 12:
            raise ValueError("Scheduled reference gwb_adj_min_year has changed")
        if float(self.space.rollup_pct_young).hex() != '0x1.eb851eb851eb8p-5':
            raise ValueError("Scheduled reference rollup_pct_young has changed")
        if float(self.space.rollup_pct_old).hex() != '0x1.999999999999ap-5':
            raise ValueError("Scheduled reference rollup_pct_old has changed")
        if self.space.rollup_age_split != 70:
            raise ValueError("Scheduled reference rollup_age_split has changed")
        if self.space.gmdb_growth_cutoff_age != 80:
            raise ValueError("Scheduled reference gmdb_growth_cutoff_age has changed")
        if self.space.forlife_age != 60:
            raise ValueError("Scheduled reference forlife_age has changed")
        if float(self.space.av_depletion_threshold).hex() != '0x1.47ae147ae147bp-8':
            raise ValueError("Scheduled reference av_depletion_threshold has changed")
        if float(self.space.lapse_rate_sc).hex() != '0x1.47ae147ae147bp-5':
            raise ValueError("Scheduled reference lapse_rate_sc has changed")
        if float(self.space.lapse_rate_shock).hex() != '0x1.0000000000000p-2':
            raise ValueError("Scheduled reference lapse_rate_shock has changed")
        if float(self.space.lapse_rate_ult).hex() != '0x1.3333333333333p-3':
            raise ValueError("Scheduled reference lapse_rate_ult has changed")
        if float(self.space.lapse_itm_upper).hex() != '0x1.0000000000000p+0':
            raise ValueError("Scheduled reference lapse_itm_upper has changed")
        if float(self.space.lapse_itm_lower).hex() != '0x1.0000000000000p-1':
            raise ValueError("Scheduled reference lapse_itm_lower has changed")
        if float(self.space.lapse_itm_mult_coef).hex() != '0x1.4000000000000p+0':
            raise ValueError("Scheduled reference lapse_itm_mult_coef has changed")
        if float(self.space.lapse_itm_threshold).hex() != '0x1.199999999999ap+0':
            raise ValueError("Scheduled reference lapse_itm_threshold has changed")
        if float(self.space.lapse_wd_year_factor).hex() != '0x1.3333333333333p-1':
            raise ValueError("Scheduled reference lapse_wd_year_factor has changed")
        if float(self.space.vix_fee_coef).hex() != '0x1.0624dd2f1a9fcp-11':
            raise ValueError("Scheduled reference vix_fee_coef has changed")
        if float(self.space.vix_divisor).hex() != '0x1.0800000000000p+5':
            raise ValueError("Scheduled reference vix_divisor has changed")
        if float(self.space.vix_offset).hex() != '0x1.4000000000000p+3':
            raise ValueError("Scheduled reference vix_offset has changed")
        if float(self.space.vix_band).hex() != '0x1.0624dd2f1a9fcp-8':
            raise ValueError("Scheduled reference vix_band has changed")
        if float(self.space.vix_corridor_lo).hex() != '0x1.89374bc6a7efap-8':
            raise ValueError("Scheduled reference vix_corridor_lo has changed")
        if float(self.space.vix_corridor_hi).hex() != '0x1.999999999999ap-6':
            raise ValueError("Scheduled reference vix_corridor_hi has changed")
        if float(self.space.cmt_spread).hex() != '0x1.47ae147ae147bp-7':
            raise ValueError("Scheduled reference cmt_spread has changed")
        if float(self.space.cmt_spread_predraw).hex() != '0x1.eb851eb851eb8p-7':
            raise ValueError("Scheduled reference cmt_spread_predraw has changed")
        if float(self.space.cmt_round_step).hex() != '0x1.0624dd2f1a9fcp-10':
            raise ValueError("Scheduled reference cmt_round_step has changed")
        if float(self.space.cmt_floor).hex() != '0x1.47ae147ae147bp-5':
            raise ValueError("Scheduled reference cmt_floor has changed")
        if float(self.space.cmt_cap).hex() != '0x1.47ae147ae147bp-4':
            raise ValueError("Scheduled reference cmt_cap has changed")
        if float(self.space.expense_maint).hex() != '0x1.9000000000000p+6':
            raise ValueError("Scheduled reference expense_maint has changed")
        if self.space.expense_base_year != 2015:
            raise ValueError("Scheduled reference expense_base_year has changed")
        if self.space.valuation_year != 2026:
            raise ValueError("Scheduled reference valuation_year has changed")
        if float(self.space.expense_av_rate).hex() != '0x1.6f0068db8bac7p-11':
            raise ValueError("Scheduled reference expense_av_rate has changed")
        if float(self.space.inflation_rate).hex() != '0x1.999999999999ap-6':
            raise ValueError("Scheduled reference inflation_rate has changed")
        if float(self.space.expense_acq).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference expense_acq has changed")
        if float(self.space.comm_rate_acq).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference comm_rate_acq has changed")
        if float(self.space.check_tol_av).hex() != '0x1.0c6f7a0b5ed8dp-20':
            raise ValueError("Scheduled reference check_tol_av has changed")
        if float(self.space.check_tol_pols).hex() != '0x1.19799812dea11p-40':
            raise ValueError("Scheduled reference check_tol_pols has changed")
        if float(self.space.check_tol_charge).hex() != '0x1.5798ee2308c3ap-27':
            raise ValueError("Scheduled reference check_tol_charge has changed")
        if self.space.BEF_NB != 0:
            raise ValueError("Scheduled reference BEF_NB has changed")
        if self.space.BEF_DECR != 1:
            raise ValueError("Scheduled reference BEF_DECR has changed")
        if self.space.BEF_LAPSE != 2:
            raise ValueError("Scheduled reference BEF_LAPSE has changed")
        if self.space.AFT_DECR != 3:
            raise ValueError("Scheduled reference AFT_DECR has changed")
        if self.space.BEF_PREM != 4:
            raise ValueError("Scheduled reference BEF_PREM has changed")
        if self.space.BEF_WD != 5:
            raise ValueError("Scheduled reference BEF_WD has changed")
        if self.space.BEF_INV != 6:
            raise ValueError("Scheduled reference BEF_INV has changed")
        if self.space.BEF_FEE != 7:
            raise ValueError("Scheduled reference BEF_FEE has changed")
        if self.space.EOM != 8:
            raise ValueError("Scheduled reference EOM has changed")
        if self.space.BEF_ANNIV != 9:
            raise ValueError("Scheduled reference BEF_ANNIV has changed")
        if self.space.DEATH != 0:
            raise ValueError("Scheduled reference DEATH has changed")
        if self.space.LAPSE != 1:
            raise ValueError("Scheduled reference LAPSE has changed")
        if self.space.MATURITY != 2:
            raise ValueError("Scheduled reference MATURITY has changed")
        if self.space.ALL != 3:
            raise ValueError("Scheduled reference ALL has changed")
        if self.space.VIX_SQ != 0:
            raise ValueError("Scheduled reference VIX_SQ has changed")
        if self.space.CMT10 != 1:
            raise ValueError("Scheduled reference CMT10 has changed")
        if self.space.PRE_ISSUE != 0:
            raise ValueError("Scheduled reference PRE_ISSUE has changed")
        if self.space.ACCUM != 1:
            raise ValueError("Scheduled reference ACCUM has changed")
        if self.space.DEPLETED != 2:
            raise ValueError("Scheduled reference DEPLETED has changed")
        if self.space.EXPIRED != 3:
            raise ValueError("Scheduled reference EXPIRED has changed")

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
        if self.data.fund_sub_count_max() != 2:
            raise ValueError("Compiled input count fund_sub_count_max has changed")
        array = np.require(self.data.adj_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for adj_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_adj_pp_init = <const double *>&storage[0]
        array = np.require(self.data.age_at_entry(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for age_at_entry")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_age_at_entry = <const i64 *>&storage[0]
        array = np.require(self.data.alloc_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2, 10):
            raise ValueError("Invalid table shape for alloc_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_alloc_array = <const double *>&storage[0]
        array = np.require(self.data.bb_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for bb_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_bb_pp_init = <const double *>&storage[0]
        array = np.require(self.data.bonus_end_init(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for bonus_end_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_bonus_end_init = <const i64 *>&storage[0]
        array = np.require(self.data.cdsc_last_years(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3,):
            raise ValueError("Invalid table shape for cdsc_last_years")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cdsc_last_years = <const i64 *>&storage[0]
        array = np.require(self.data.cdsc_number(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for cdsc_number")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cdsc_number = <const i64 *>&storage[0]
        array = np.require(self.data.cmt10_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (18, 1142):
            raise ValueError("Invalid table shape for cmt10_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cmt10_array = <const double *>&storage[0]
        array = np.require(self.data.duration_mth(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for duration_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_duration_mth = <const i64 *>&storage[0]
        array = np.require(self.data.free_wd_used_cum_pp_ytd_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for free_wd_used_cum_pp_ytd_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_free_wd_used_cum_pp_ytd_init = <const double *>&storage[0]
        array = np.require(self.data.fund_expense_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2, 10):
            raise ValueError("Invalid table shape for fund_expense_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_fund_expense_array = <const double *>&storage[0]
        array = np.require(self.data.fund_held(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2, 10):
            raise ValueError("Invalid table shape for fund_held")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_fund_held = <const i64 *>&storage[0]
        array = np.require(self.data.fund_set_number(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for fund_set_number")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_fund_set_number = <const i64 *>&storage[0]
        array = np.require(self.data.fund_sub_count(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2,):
            raise ValueError("Invalid table shape for fund_sub_count")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_fund_sub_count = <const i64 *>&storage[0]
        array = np.require(self.data.fund_sub_id_last(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2,):
            raise ValueError("Invalid table shape for fund_sub_id_last")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_fund_sub_id_last = <const i64 *>&storage[0]
        array = np.require(self.data.fund_sub_ids(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2, 9):
            raise ValueError("Invalid table shape for fund_sub_ids")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_fund_sub_ids = <const i64 *>&storage[0]
        array = np.require(self.data.gawa_grid_number(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for gawa_grid_number")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_gawa_grid_number = <const i64 *>&storage[0]
        array = np.require(self.data.gawa_last_band(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2,):
            raise ValueError("Invalid table shape for gawa_last_band")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_gawa_last_band = <const i64 *>&storage[0]
        array = np.require(self.data.gawa_pct_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2, 121):
            raise ValueError("Invalid table shape for gawa_pct_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_gawa_pct_array = <const double *>&storage[0]
        array = np.require(self.data.gawa_pct_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for gawa_pct_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_gawa_pct_init = <const double *>&storage[0]
        array = np.require(self.data.gawa_pct_zero_by_point(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for gawa_pct_zero_by_point")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_gawa_pct_zero_by_point = <const i64 *>&storage[0]
        array = np.require(self.data.gawa_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for gawa_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_gawa_pp_init = <const double *>&storage[0]
        array = np.require(self.data.gmdb_dfd_acc_pp_ytd_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for gmdb_dfd_acc_pp_ytd_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_gmdb_dfd_acc_pp_ytd_init = <const double *>&storage[0]
        array = np.require(self.data.gmdb_factor_acc_ytd_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for gmdb_factor_acc_ytd_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_gmdb_factor_acc_ytd_init = <const double *>&storage[0]
        array = np.require(self.data.gwb_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for gwb_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_gwb_pp_init = <const double *>&storage[0]
        array = np.require(self.data.has_wd_init(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for has_wd_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_has_wd_init = <const i64 *>&storage[0]
        array = np.require(self.data.is_fee_reset_none(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_fee_reset_none")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_fee_reset_none = <const i64 *>&storage[0]
        array = np.require(self.data.is_fee_reset_quinquennial(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_fee_reset_quinquennial")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_fee_reset_quinquennial = <const i64 *>&storage[0]
        array = np.require(self.data.is_fee_reset_vix(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_fee_reset_vix")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_fee_reset_vix = <const i64 *>&storage[0]
        array = np.require(self.data.is_gmdb_basic(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_gmdb_basic")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_gmdb_basic = <const i64 *>&storage[0]
        array = np.require(self.data.is_gmdb_ratchet(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_gmdb_ratchet")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_gmdb_ratchet = <const i64 *>&storage[0]
        array = np.require(self.data.is_gmdb_rollup(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_gmdb_rollup")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_gmdb_rollup = <const i64 *>&storage[0]
        array = np.require(self.data.is_rollup_cmt_linked(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_rollup_cmt_linked")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_rollup_cmt_linked = <const i64 *>&storage[0]
        array = np.require(self.data.is_rollup_fixed(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_rollup_fixed")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_rollup_fixed = <const i64 *>&storage[0]
        array = np.require(self.data.is_stepup_annual(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_stepup_annual")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_stepup_annual = <const i64 *>&storage[0]
        array = np.require(self.data.is_stepup_highest_quarterly(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_stepup_highest_quarterly")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_stepup_highest_quarterly = <const i64 *>&storage[0]
        self.book.v_mort_age_base = self.data.mort_age_base()
        array = np.require(self.data.mort_age_firsts(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3,):
            raise ValueError("Invalid table shape for mort_age_firsts")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_age_firsts = <const i64 *>&storage[0]
        array = np.require(self.data.mort_age_lasts(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3,):
            raise ValueError("Invalid table shape for mort_age_lasts")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_age_lasts = <const i64 *>&storage[0]
        self.book.v_mort_last_age = self.data.mort_last_age()
        array = np.require(self.data.mort_schedule(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for mort_schedule")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_schedule = <const i64 *>&storage[0]
        array = np.require(self.data.mort_table_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3, 81):
            raise ValueError("Invalid table shape for mort_table_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_table_array = <const double *>&storage[0]
        array = np.require(self.data.np_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for np_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_np_pp_init = <const double *>&storage[0]
        array = np.require(self.data.phi_glwb_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for phi_glwb_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_phi_glwb_init = <const double *>&storage[0]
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
        array = np.require(self.data.prem_amount_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3, 1142):
            raise ValueError("Invalid table shape for prem_amount_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_prem_amount_array = <const double *>&storage[0]
        array = np.require(self.data.premium(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for premium")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium = <const double *>&storage[0]
        array = np.require(self.data.premium_tax_rate(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for premium_tax_rate")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium_tax_rate = <const double *>&storage[0]
        array = np.require(self.data.rate_first_mths(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (18,):
            raise ValueError("Invalid table shape for rate_first_mths")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_rate_first_mths = <const i64 *>&storage[0]
        array = np.require(self.data.rate_scenario_number(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for rate_scenario_number")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_rate_scenario_number = <const i64 *>&storage[0]
        array = np.require(self.data.rb_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for rb_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_rb_pp_init = <const double *>&storage[0]
        array = np.require(self.data.rb_pp_prev_anniv_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for rb_pp_prev_anniv_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_rb_pp_prev_anniv_init = <const double *>&storage[0]
        self.book.v_read_last_age = self.data.read_last_age
        self.book.v_read_last_mth = self.data.read_last_mth
        self.book.v_read_last_sub_id = self.data.read_last_sub_id
        array = np.require(self.data.return_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (18, 10, 1142):
            raise ValueError("Invalid table shape for return_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_return_array = <const double *>&storage[0]
        array = np.require(self.data.return_first_mths(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (18, 10):
            raise ValueError("Invalid table shape for return_first_mths")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_return_first_mths = <const i64 *>&storage[0]
        array = np.require(self.data.return_scenario_number(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for return_scenario_number")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_return_scenario_number = <const i64 *>&storage[0]
        array = np.require(self.data.rp_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for rp_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_rp_pp_init = <const double *>&storage[0]
        array = np.require(self.data.sa_pp_init_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, 10, ):
            raise ValueError("Invalid table shape for sa_pp_init_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_sa_pp_init_array = <const double *>&storage[0]
        array = np.require(self.data.stepup_base_pp_ytd_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for stepup_base_pp_ytd_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_stepup_base_pp_ytd_init = <const double *>&storage[0]
        array = np.require(self.data.sum_wd_pp_ytd_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for sum_wd_pp_ytd_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_sum_wd_pp_ytd_init = <const double *>&storage[0]
        array = np.require(self.data.surr_charge_rate_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3, 96):
            raise ValueError("Invalid table shape for surr_charge_rate_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_surr_charge_rate_array = <const double *>&storage[0]
        array = np.require(self.data.txn_number(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for txn_number")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_txn_number = <const i64 *>&storage[0]
        array = np.require(self.data.vix_sq_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (18, 1142):
            raise ValueError("Invalid table shape for vix_sq_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_vix_sq_array = <const double *>&storage[0]
        array = np.require(self.data.wd_amount_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3, 1142):
            raise ValueError("Invalid table shape for wd_amount_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wd_amount_array = <const double *>&storage[0]
        array = np.require(self.data.wd_intensity(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for wd_intensity")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wd_intensity = <const double *>&storage[0]
        array = np.require(self.data.wd_start_age(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for wd_start_age")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wd_start_age = <const i64 *>&storage[0]
        array = np.require(self.data.wd_this_year_init(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for wd_this_year_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wd_this_year_init = <const i64 *>&storage[0]
        self.ready = True

    def totals(self, i64 count):
        cdef State state
        cdef i64 item
        self.check_ready()
        if count < 0:
            raise ValueError("Negative policy count")
        out = np.zeros((15, 735), dtype=np.float64)
        cdef double[:, ::1] view = out
        for item in range(count):
            run_projection(&self.book, &state, item % self.book.nrows, 735, &view[0, 0], NULL)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        return out

    def shipped(self, bint include_decisions=False):
        cdef State state
        cdef i64 item
        cdef i64 *trace = NULL
        cdef i64[:, :, ::1] discrete
        self.check_ready()
        out = np.zeros((self.book.nrows, 15, 735), dtype=np.float64)
        cdef double[:, :, ::1] view = out
        if include_decisions:
            decisions = np.zeros((self.book.nrows, 22, 735), dtype=np.int64)
            discrete = decisions
        for item in range(self.book.nrows):
            if include_decisions and 22:
                trace = &discrete[item, 0, 0]
            run_projection(&self.book, &state, item, 735, &view[item, 0, 0], trace)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        if include_decisions:
            return out, decisions
        return out
