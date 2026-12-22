# cython: language_level=3, cdivision=True, boundscheck=False, wraparound=False
# distutils: language = c++
import numpy as np
from IUL_US_SEC_nomx_cy._mx_classes cimport _c_Projection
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
    const double * v_av_pp_init
    const double * v_class_factor
    const double * v_coi_rate_array
    const i64 * v_coi_rate_last_years
    const i64 * v_coi_schedule
    i64 v_corridor_age_first
    i64 v_corridor_age_last
    const double * v_corridor_factor_array
    const double * v_cum_prem_init
    const double * v_cum_prem_net_init
    const i64 * v_duration_mth
    const double * v_fa_pp_init
    const double * v_glp
    const double * v_gsp
    const i64 * v_has_surr_charge
    const i64 * v_has_surr_charge_schedule
    const double * v_index_alloc_rate
    const i64 * v_inforce_segment_count
    const i64 * v_inforce_segment_last
    const i64 * v_is_annual_premium
    const i64 * v_is_db_option_a
    const i64 * v_is_db_option_b
    const i64 * v_is_gpt
    const i64 * v_is_level_premium
    const i64 * v_is_monthly_premium
    const i64 * v_is_single_premium
    const i64 * v_is_target_premium
    i64 v_lapse_last_year
    const double * v_lapse_rate_array
    const double * v_lca_pp_init
    const double * v_load_prem_rate
    const double * v_loan_bal_init
    const i64 * v_loan_first_year
    const double * v_loan_new_pp_ann
    const double * v_mnlp_rate
    i64 v_mort_age_first
    i64 v_mort_age_last
    const double * v_mort_table_array
    const i64 * v_point_id
    const double * v_policy_count
    const double * v_premium_pp_ann
    const double * v_seg_bal_pp_init
    const double * v_seg_ded_cum_pp_init
    const double * v_seg_index_cap_init
    const double * v_seg_index_start_init
    const double * v_seg_wd_cum_pp_init
    const double * v_sum_assured
    const double * v_sum_assured_init
    const double * v_surr_charge_rate_max
    const double * v_surr_charge_runoff_years
    const i64 * v_wd_first_year
    const double * v_wd_pp

from libc.math cimport erf, exp, log, sqrt

cdef struct State:
    i64 length, err, cell_error
    i64 k_age_at_entry
    double k_sum_assured
    bint k_is_db_option_a
    bint k_is_db_option_b
    bint k_is_gpt
    bint k_is_level_premium
    bint k_is_single_premium
    bint k_is_target_premium
    bint k_is_annual_premium
    bint k_is_monthly_premium
    double k_premium_pp_ann
    double k_index_alloc_rate
    double k_av_pp_init
    double k_loan_bal_init
    double k_fa_pp_init
    double k_lca_pp_init
    double k_sum_assured_init
    double k_cum_prem_init
    double k_cum_prem_net_init
    double k_policy_count
    i64 k_duration_mth_init
    double k_pols_if_init
    bint k_has_surr_charge
    double k_surr_charge_rate_max
    bint ready_surr_charge_rate_max
    double k_surr_charge_runoff_years
    bint ready_surr_charge_runoff_years
    i64 k_wd_first_year
    double k_wd_pp_mth
    i64 k_loan_first_year
    double k_loan_new_pp_ann
    double k_mnlp_rate
    double k_gsp
    double k_glp
    i64 k_maturity_mth
    i64 k_proj_len
    bint ready_proj_len
    i64 k_t_entry
    bint k_is_guaranteed_basis
    double k_load_prem_rate
    double k_guar_rate_mth
    double k_naar_factor
    double k_loan_rate_mth
    i64 k_coi_schedule
    i64 k_coi_rate_last_year
    bint ready_coi_rate_last_year
    i64 k_nlg_period_years
    double k_mnlp_pp_mth
    double k_class_factor
    i64 k_lapse_shock_year
    bint ready_lapse_shock_year
    i64 v_duration_mth
    i64 v_duration
    i64 v_policy_year
    i64 v_age
    bint v_is_active
    double v_fixed_rate_ann
    double v_inv_return_mth
    double r_inv_return_mth[2]
    double v_loan_credit_rate_ann
    double v_loan_credit_rate_mth
    double r_loan_credit_rate_mth[2]
    double v_index_cap_at
    double r_index_cap_at[16]
    double v_index_level
    double r_index_level[16]
    double v_prem_persistency
    double v_gpt_limit
    double v_premium_pp
    bint done_premium_pp
    double v_prem_to_av_pp
    double r_prem_to_av_pp[2]
    double v_pols_if_at_BEF_NB
    double r_pols_if_at_BEF_NB[2]
    double v_pols_new_biz
    double r_pols_new_biz[2]
    double v_pols_if_at_BEF_DECR
    double v_pols_if
    double v_premiums
    double v_wd_pp
    double r_wd_pp[2]
    double v_wd_fee_pp
    double v_loan_new_pp
    double r_loan_new_pp[2]
    double v_face_reduction_pp
    double v_sum_assured_at
    double r_sum_assured_at[2]
    double v_units
    double v_corridor_factor
    bint done_corridor_factor
    double v_seg_index_cap
    bint done_seg_index_cap
    double v_seg_index_start
    bint done_seg_index_start
    double v_seg_return
    double v_seg_credit_rate
    double v_index_credit_pp
    double r_index_credit_pp[2]
    double v_av_pp_at_BEF_PREM
    double r_av_pp_at_BEF_PREM[2]
    double v_av_pp_at_BEF_CREDIT
    double v_av_pp_at_BEF_WD
    double v_av_pp_at_BEF_FEE
    double v_db_pp
    bint done_db_pp
    double v_net_amt_at_risk
    double v_coi_rate_guar
    bint done_coi_rate_guar
    double v_coi_rate
    double v_coi_pp
    double v_rider_charge_pp
    double v_expense_pol_mth_at
    double v_expense_unit_mth_at
    double v_maint_fee_pp
    double v_mth_deduction_pp
    double r_mth_deduction_pp[2]
    double v_draw_pp
    double v_seg_bal_active_pp
    bint done_seg_bal_active_pp
    double v_seg_roll_pp
    double r_seg_roll_pp[2]
    double v_fa_pp_at_BEF_PREM
    double r_fa_pp_at_BEF_PREM[2]
    double v_fa_pp_at_BEF_CREDIT
    double v_fa_pp_at_BEF_WD
    double v_draw_from_seg_pp
    double v_draw_from_fa_pp
    double r_draw_from_fa_pp[2]
    double v_fa_pp_at_BEF_FEE
    double v_mth_deduction_from_seg_pp
    double v_mth_deduction_from_fa_pp
    double r_mth_deduction_from_fa_pp[2]
    double v_seg_share_1
    bint done_seg_share_1
    double v_seg_share_10
    bint done_seg_share_10
    double v_seg_share_11
    bint done_seg_share_11
    double v_seg_share_2
    bint done_seg_share_2
    double v_seg_share_3
    bint done_seg_share_3
    double v_seg_share_4
    bint done_seg_share_4
    double v_seg_share_5
    bint done_seg_share_5
    double v_seg_share_6
    bint done_seg_share_6
    double v_seg_share_7
    bint done_seg_share_7
    double v_seg_share_8
    bint done_seg_share_8
    double v_seg_share_9
    bint done_seg_share_9
    double v_seg_wd_pp_1
    double v_seg_wd_pp_10
    double v_seg_wd_pp_11
    double v_seg_wd_pp_2
    double v_seg_wd_pp_3
    double v_seg_wd_pp_4
    double v_seg_wd_pp_5
    double v_seg_wd_pp_6
    double v_seg_wd_pp_7
    double v_seg_wd_pp_8
    double v_seg_wd_pp_9
    double v_seg_ded_pp_1
    double v_seg_ded_pp_10
    double v_seg_ded_pp_11
    double v_seg_ded_pp_2
    double v_seg_ded_pp_3
    double v_seg_ded_pp_4
    double v_seg_ded_pp_5
    double v_seg_ded_pp_6
    double v_seg_ded_pp_7
    double v_seg_ded_pp_8
    double v_seg_ded_pp_9
    double v_fa_pp_at_BEF_SWEEP
    double v_sweep_pp
    double r_sweep_pp[16]
    double v_seg_bal_pp_0
    double r_seg_bal_pp_0[2]
    double v_seg_bal_pp_1
    double r_seg_bal_pp_1[2]
    double v_seg_bal_pp_10
    double r_seg_bal_pp_10[2]
    double v_seg_bal_pp_11
    double r_seg_bal_pp_11[2]
    double v_seg_bal_pp_2
    double r_seg_bal_pp_2[2]
    double v_seg_bal_pp_3
    double r_seg_bal_pp_3[2]
    double v_seg_bal_pp_4
    double r_seg_bal_pp_4[2]
    double v_seg_bal_pp_5
    double r_seg_bal_pp_5[2]
    double v_seg_bal_pp_6
    double r_seg_bal_pp_6[2]
    double v_seg_bal_pp_7
    double r_seg_bal_pp_7[2]
    double v_seg_bal_pp_8
    double r_seg_bal_pp_8[2]
    double v_seg_bal_pp_9
    double r_seg_bal_pp_9[2]
    double v_seg_ded_cum_pp_0
    double r_seg_ded_cum_pp_0[2]
    double v_seg_ded_cum_pp_1
    double r_seg_ded_cum_pp_1[2]
    double v_seg_ded_cum_pp_10
    double r_seg_ded_cum_pp_10[2]
    double v_seg_ded_cum_pp_11
    double r_seg_ded_cum_pp_11[2]
    double v_seg_ded_cum_pp_2
    double r_seg_ded_cum_pp_2[2]
    double v_seg_ded_cum_pp_3
    double r_seg_ded_cum_pp_3[2]
    double v_seg_ded_cum_pp_4
    double r_seg_ded_cum_pp_4[2]
    double v_seg_ded_cum_pp_5
    double r_seg_ded_cum_pp_5[2]
    double v_seg_ded_cum_pp_6
    double r_seg_ded_cum_pp_6[2]
    double v_seg_ded_cum_pp_7
    double r_seg_ded_cum_pp_7[2]
    double v_seg_ded_cum_pp_8
    double r_seg_ded_cum_pp_8[2]
    double v_seg_ded_cum_pp_9
    double r_seg_ded_cum_pp_9[2]
    double v_seg_wd_cum_pp_0
    double r_seg_wd_cum_pp_0[2]
    double v_seg_wd_cum_pp_1
    double r_seg_wd_cum_pp_1[2]
    double v_seg_wd_cum_pp_10
    double r_seg_wd_cum_pp_10[2]
    double v_seg_wd_cum_pp_11
    double r_seg_wd_cum_pp_11[2]
    double v_seg_wd_cum_pp_2
    double r_seg_wd_cum_pp_2[2]
    double v_seg_wd_cum_pp_3
    double r_seg_wd_cum_pp_3[2]
    double v_seg_wd_cum_pp_4
    double r_seg_wd_cum_pp_4[2]
    double v_seg_wd_cum_pp_5
    double r_seg_wd_cum_pp_5[2]
    double v_seg_wd_cum_pp_6
    double r_seg_wd_cum_pp_6[2]
    double v_seg_wd_cum_pp_7
    double r_seg_wd_cum_pp_7[2]
    double v_seg_wd_cum_pp_8
    double r_seg_wd_cum_pp_8[2]
    double v_seg_wd_cum_pp_9
    double r_seg_wd_cum_pp_9[2]
    double v_fa_pp_at_BEF_INV
    double v_lca_pp_at_BEF_PREM
    double r_lca_pp_at_BEF_PREM[2]
    double v_lca_pp_at_BEF_INV
    double v_loan_bal_pp
    double r_loan_bal_pp[2]
    double v_inv_income_pp
    double r_inv_income_pp[2]
    double v_av_pp_at_BEF_INV
    double v_av_pp
    double v_surr_charge_rate
    bint done_surr_charge_rate
    double v_surr_charge_pp
    double v_csv_pp
    double v_ncsv_pp
    double v_cum_prem_pp
    double r_cum_prem_pp[2]
    double v_cum_prem_net_pp
    double r_cum_prem_net_pp[2]
    double v_cum_mnlp_pp
    bint v_nlg_test_ok
    bint v_nlg_in_effect
    bint v_nlg_expiry_shock
    double v_mort_rate
    double v_mort_rate_mth
    double r_mort_rate_mth[2]
    double v_lapse_rate_base
    bint done_lapse_rate_base
    double v_lapse_rate_sc_mult
    bint done_lapse_rate_sc_mult
    double v_cred_rate_ann
    double v_comp_rate_ann
    double v_lapse_rate_dyn_mult
    double v_lapse_rate
    double v_lapse_rate_mth
    double r_lapse_rate_mth[2]
    double v_pols_death
    double v_pols_lapse
    double v_claim_pp_DEATH
    double v_claim_pp_LAPSE
    double v_claim_pp_WITHDRAWAL
    double v_claims_death
    double v_claims_lapse
    double v_claims
    double v_withdrawals
    double v_net_loan_cf
    double v_inflation_factor
    double v_expenses
    double v_premium_taxes
    double v_net_cf

cdef inline double h_inv_return_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_inv_return_mth[month & 1]

cdef inline double h_loan_credit_rate_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_loan_credit_rate_mth[month & 1]

cdef inline double h_index_cap_at(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_index_cap_at[month & 15]

cdef inline double h_index_level(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_index_level[month & 15]

cdef inline double h_prem_to_av_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_prem_to_av_pp[month & 1]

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

cdef inline double h_wd_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_wd_pp[month & 1]

cdef inline double h_loan_new_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_loan_new_pp[month & 1]

cdef inline double h_sum_assured_at(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_sum_assured_at[month & 1]

cdef inline double h_index_credit_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_index_credit_pp[month & 1]

cdef inline double h_av_pp_at_BEF_PREM(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_av_pp_at_BEF_PREM[month & 1]

cdef inline double h_mth_deduction_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_mth_deduction_pp[month & 1]

cdef inline double h_seg_roll_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_roll_pp[month & 1]

cdef inline double h_fa_pp_at_BEF_PREM(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_fa_pp_at_BEF_PREM[month & 1]

cdef inline double h_draw_from_fa_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_draw_from_fa_pp[month & 1]

cdef inline double h_mth_deduction_from_fa_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_mth_deduction_from_fa_pp[month & 1]

cdef inline double h_sweep_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_sweep_pp[month & 15]

cdef inline double h_seg_bal_pp_0(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_bal_pp_0[month & 1]

cdef inline double h_seg_bal_pp_1(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_bal_pp_1[month & 1]

cdef inline double h_seg_bal_pp_10(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_bal_pp_10[month & 1]

cdef inline double h_seg_bal_pp_11(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_bal_pp_11[month & 1]

cdef inline double h_seg_bal_pp_2(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_bal_pp_2[month & 1]

cdef inline double h_seg_bal_pp_3(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_bal_pp_3[month & 1]

cdef inline double h_seg_bal_pp_4(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_bal_pp_4[month & 1]

cdef inline double h_seg_bal_pp_5(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_bal_pp_5[month & 1]

cdef inline double h_seg_bal_pp_6(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_bal_pp_6[month & 1]

cdef inline double h_seg_bal_pp_7(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_bal_pp_7[month & 1]

cdef inline double h_seg_bal_pp_8(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_bal_pp_8[month & 1]

cdef inline double h_seg_bal_pp_9(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_bal_pp_9[month & 1]

cdef inline double h_seg_ded_cum_pp_0(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_ded_cum_pp_0[month & 1]

cdef inline double h_seg_ded_cum_pp_1(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_ded_cum_pp_1[month & 1]

cdef inline double h_seg_ded_cum_pp_10(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_ded_cum_pp_10[month & 1]

cdef inline double h_seg_ded_cum_pp_11(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_ded_cum_pp_11[month & 1]

cdef inline double h_seg_ded_cum_pp_2(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_ded_cum_pp_2[month & 1]

cdef inline double h_seg_ded_cum_pp_3(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_ded_cum_pp_3[month & 1]

cdef inline double h_seg_ded_cum_pp_4(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_ded_cum_pp_4[month & 1]

cdef inline double h_seg_ded_cum_pp_5(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_ded_cum_pp_5[month & 1]

cdef inline double h_seg_ded_cum_pp_6(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_ded_cum_pp_6[month & 1]

cdef inline double h_seg_ded_cum_pp_7(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_ded_cum_pp_7[month & 1]

cdef inline double h_seg_ded_cum_pp_8(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_ded_cum_pp_8[month & 1]

cdef inline double h_seg_ded_cum_pp_9(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_ded_cum_pp_9[month & 1]

cdef inline double h_seg_wd_cum_pp_0(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_wd_cum_pp_0[month & 1]

cdef inline double h_seg_wd_cum_pp_1(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_wd_cum_pp_1[month & 1]

cdef inline double h_seg_wd_cum_pp_10(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_wd_cum_pp_10[month & 1]

cdef inline double h_seg_wd_cum_pp_11(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_wd_cum_pp_11[month & 1]

cdef inline double h_seg_wd_cum_pp_2(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_wd_cum_pp_2[month & 1]

cdef inline double h_seg_wd_cum_pp_3(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_wd_cum_pp_3[month & 1]

cdef inline double h_seg_wd_cum_pp_4(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_wd_cum_pp_4[month & 1]

cdef inline double h_seg_wd_cum_pp_5(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_wd_cum_pp_5[month & 1]

cdef inline double h_seg_wd_cum_pp_6(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_wd_cum_pp_6[month & 1]

cdef inline double h_seg_wd_cum_pp_7(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_wd_cum_pp_7[month & 1]

cdef inline double h_seg_wd_cum_pp_8(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_wd_cum_pp_8[month & 1]

cdef inline double h_seg_wd_cum_pp_9(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_seg_wd_cum_pp_9[month & 1]

cdef inline double h_lca_pp_at_BEF_PREM(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_lca_pp_at_BEF_PREM[month & 1]

cdef inline double h_loan_bal_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_loan_bal_pp[month & 1]

cdef inline double h_inv_income_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_inv_income_pp[month & 1]

cdef inline double h_cum_prem_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_cum_prem_pp[month & 1]

cdef inline double h_cum_prem_net_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_cum_prem_net_pp[month & 1]

cdef inline double h_mort_rate_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_mort_rate_mth[month & 1]

cdef inline double h_lapse_rate_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_lapse_rate_mth[month & 1]
cdef inline i64 constant_age_at_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_age_at_entry[nd]

cdef inline double constant_sum_assured(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_sum_assured[nd]

cdef inline bint constant_is_db_option_a(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_db_option_a[nd]) != (<i64>0))

cdef inline bint constant_is_db_option_b(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_db_option_b[nd]) != (<i64>0))

cdef inline bint constant_is_gpt(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_gpt[nd]) != (<i64>0))

cdef inline bint constant_is_level_premium(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_level_premium[nd]) != (<i64>0))

cdef inline bint constant_is_single_premium(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_single_premium[nd]) != (<i64>0))

cdef inline bint constant_is_target_premium(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_target_premium[nd]) != (<i64>0))

cdef inline bint constant_is_annual_premium(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_annual_premium[nd]) != (<i64>0))

cdef inline bint constant_is_monthly_premium(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_monthly_premium[nd]) != (<i64>0))

cdef inline double constant_premium_pp_ann(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_premium_pp_ann[nd]

cdef inline double constant_index_alloc_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_index_alloc_rate[nd]

cdef inline double constant_av_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_av_pp_init[nd]

cdef inline double constant_loan_bal_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_loan_bal_init[nd]

cdef inline double constant_fa_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_fa_pp_init[nd]

cdef inline double constant_lca_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_lca_pp_init[nd]

cdef inline double constant_sum_assured_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_sum_assured_init[nd]

cdef inline double constant_cum_prem_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_cum_prem_init[nd]

cdef inline double constant_cum_prem_net_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_cum_prem_net_init[nd]

cdef inline double constant_policy_count(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_count[nd]

cdef inline i64 constant_duration_mth_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_duration_mth[nd]

cdef inline double constant_pols_if_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.k_duration_mth_init) > (<i64>0)) else 0.0)

cdef inline bint constant_has_surr_charge(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_has_surr_charge[nd]) != (<i64>0))

cdef inline double constant_surr_charge_rate_max(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_value = 0
    l_value = b.v_surr_charge_rate_max[nd]
    if (not (((b.v_has_surr_charge_schedule[nd]) != (<i64>0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    return l_value

cdef inline double lazy_constant_surr_charge_rate_max(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_surr_charge_rate_max:
        s.k_surr_charge_rate_max = constant_surr_charge_rate_max(b, nd, s, 0)
        s.ready_surr_charge_rate_max = True
    return s.k_surr_charge_rate_max

cdef inline double constant_surr_charge_runoff_years(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_value = 0
    l_value = b.v_surr_charge_runoff_years[nd]
    if (not (((b.v_has_surr_charge_schedule[nd]) != (<i64>0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 2
        return 0
    return l_value

cdef inline double lazy_constant_surr_charge_runoff_years(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_surr_charge_runoff_years:
        s.k_surr_charge_runoff_years = constant_surr_charge_runoff_years(b, nd, s, 0)
        s.ready_surr_charge_runoff_years = True
    return s.k_surr_charge_runoff_years

cdef inline i64 constant_wd_first_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_wd_first_year[nd]

cdef inline double constant_wd_pp_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_wd_pp[nd]

cdef inline i64 constant_loan_first_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_loan_first_year[nd]

cdef inline double constant_loan_new_pp_ann(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_loan_new_pp_ann[nd]

cdef inline double constant_mnlp_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_mnlp_rate[nd]

cdef inline double constant_gsp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_gsp[nd]

cdef inline double constant_glp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_glp[nd]

cdef inline i64 constant_maturity_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(<i64>121) - <u64>(s.k_age_at_entry))))))

cdef inline i64 constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_n = 0
    cdef i64 l_want = 0
    if ((s.k_maturity_mth) <= (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 3
        return 0
    l_n = (<i64>(<u64>(s.k_maturity_mth) - <u64>(s.k_duration_mth_init)))
    if ((l_n) <= (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 3
        return 0
    if ((((<double>(<i64>0))) < (s.k_wd_pp_mth)) and ((s.k_wd_pp_mth) < (25.0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 3
        return 0
    l_want = min_i(<i64>12, max_i(s.k_duration_mth_init, <i64>0))
    if (((b.v_inforce_segment_count[nd]) != (l_want)) or ((b.v_inforce_segment_last[nd]) != (l_want))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 3
        return 0
    if ((s.k_age_at_entry) < (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 3
        return 0
    if ((s.k_age_at_entry) > (<i64>85)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 3
        return 0
    return l_n

cdef inline i64 lazy_constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_proj_len:
        s.k_proj_len = constant_proj_len(b, nd, s, 0)
        s.ready_proj_len = True
    return s.k_proj_len

cdef inline i64 constant_t_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_i(<i64>0, (<i64>(0 - <u64>(s.k_duration_mth_init))))

cdef inline bint constant_is_guaranteed_basis(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return False

cdef inline double constant_load_prem_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.k_is_guaranteed_basis:
        return 0.08
    return b.v_load_prem_rate[nd]

cdef inline double constant_guar_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((pow_d_(&s.err, 1.01, 0.08333333333333333)) - ((<double>(<i64>1))))

cdef inline double constant_naar_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<double>(<i64>1))) + (s.k_guar_rate_mth))

cdef inline double constant_loan_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((pow_d_(&s.err, 1.03, 0.08333333333333333)) - ((<double>(<i64>1))))

cdef inline i64 constant_coi_schedule(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_coi_schedule[nd]

cdef inline i64 constant_coi_rate_last_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_coi_rate_last_years[1 * ix_(&s.err, s.k_coi_schedule, 2)]) < (<i64>1)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 4
        return 0
    return b.v_coi_rate_last_years[1 * ix_(&s.err, s.k_coi_schedule, 2)]

cdef inline i64 lazy_constant_coi_rate_last_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_coi_rate_last_year:
        s.k_coi_rate_last_year = constant_coi_rate_last_year(b, nd, s, 0)
        s.ready_coi_rate_last_year = True
    return s.k_coi_rate_last_year

cdef inline i64 constant_nlg_period_years(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_x = 0
    l_x = s.k_age_at_entry
    if ((l_x) <= (<i64>45)):
        return <i64>20
    else:
        if ((l_x) <= (<i64>60)):
            return max_i(<i64>0, (<i64>(<u64>(<i64>65) - <u64>(l_x))))
    return <i64>5

cdef inline double constant_mnlp_pp_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((((s.k_mnlp_rate) * (s.k_sum_assured))) / ((<double>(<i64>1000))))) / ((<double>(<i64>12))))

cdef inline double constant_class_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_class_factor[nd]

cdef inline i64 constant_lapse_shock_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.k_has_surr_charge)):
        return <i64>0
    return (<i64>(<u64>(f2i(lazy_constant_surr_charge_runoff_years(b, nd, s, 0))) + <u64>(<i64>1)))

cdef inline i64 lazy_constant_lapse_shock_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_lapse_shock_year:
        s.k_lapse_shock_year = constant_lapse_shock_year(b, nd, s, 0)
        s.ready_lapse_shock_year = True
    return s.k_lapse_shock_year

cdef inline i64 phase_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline i64 phase_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, s.v_duration_mth, <i64>12)

cdef inline i64 phase_policy_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.v_duration) + <u64>(<i64>1)))

cdef inline i64 phase_age(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_age_at_entry) + <u64>(s.v_duration)))

cdef inline bint phase_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (s.v_duration_mth)) and ((s.v_duration_mth) < (s.k_maturity_mth)))

cdef inline double phase_fixed_rate_ann(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.k_is_guaranteed_basis:
        return 0.01
    return 0.045

cdef inline double phase_inv_return_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((pow_d_(&s.err, (((<double>(<i64>1))) + (s.v_fixed_rate_ann)), 0.08333333333333333)) - ((<double>(<i64>1))))

cdef inline double phase_loan_credit_rate_ann(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    if ((s.v_policy_year) <= (<i64>10)):
        return 0.02
    return 0.03

cdef inline double phase_loan_credit_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((pow_d_(&s.err, (((<double>(<i64>1))) + (s.v_loan_credit_rate_ann)), 0.08333333333333333)) - ((<double>(<i64>1))))

cdef inline double phase_index_cap_at(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.k_is_guaranteed_basis:
        return 0.02
    return 0.1

cdef inline double phase_index_level(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((4500.0) * (pow_d_(&s.err, 1.064, (((<double>(t))) / ((<double>(<i64>12)))))))

cdef inline double phase_prem_persistency(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return pow_d_(&s.err, 0.98, (<double>((<i64>(<u64>(s.v_policy_year) - <u64>(<i64>1))))))

cdef inline double phase_gpt_limit(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return max_d(s.k_gsp, ((s.k_glp) * ((<double>(s.v_policy_year)))))

cdef inline double phase_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_gross = 0
    cdef double l_paid = 0
    if ((not (s.v_is_active)) or ((s.v_age) >= (<i64>121))):
        return 0.0
    if s.k_is_single_premium:
        return (min_d(s.k_premium_pp_ann, s.k_gsp) if ((s.v_duration_mth) == (<i64>0)) else 0.0)
    if s.k_is_annual_premium:
        if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) != (<i64>0)):
            return 0.0
        l_gross = ((s.k_premium_pp_ann) * (s.v_prem_persistency))
    else:
        if s.k_is_monthly_premium:
            l_gross = ((((s.k_premium_pp_ann) / ((<double>(<i64>12))))) * (s.v_prem_persistency))
        else:
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 5
            return 0
    if s.k_is_level_premium:
        return l_gross
    else:
        if s.k_is_target_premium:
            l_paid = (h_cum_prem_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_cum_prem_init)
            return min_d(l_gross, max_d(0.0, ((s.v_gpt_limit) - (l_paid))))
        else:
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 5
            return 0

cdef inline double conditional_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_premium_pp:
        s.v_premium_pp = phase_premium_pp(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_premium_pp = True
    return s.v_premium_pp

cdef inline double phase_prem_to_av_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((conditional_premium_pp(b, nd, s, t + (0))) * ((((<double>(<i64>1))) - (s.k_load_prem_rate))))

cdef inline double phase_pols_if_at_BEF_NB(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev = 0
    cdef double l_q = 0
    if (not ((((<i64>0) <= (s.v_duration_mth)) and ((s.v_duration_mth) <= (s.k_maturity_mth))))):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return s.k_pols_if_init
    l_prev = ((h_pols_if_at_BEF_NB(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (h_pols_new_biz(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))
    l_q = h_mort_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    return ((((l_prev) - (((l_prev) * (l_q))))) - (((((l_prev) * ((((<double>(<i64>1))) - (l_q))))) * (h_lapse_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))

cdef inline double phase_pols_new_biz(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.v_duration_mth) == (<i64>0)) else 0.0)

cdef inline double phase_pols_if_at_BEF_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_pols_if_at_BEF_NB) + (s.v_pols_new_biz))

cdef inline double phase_pols_if(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_pols_if_at_BEF_DECR

cdef inline double phase_premiums(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((conditional_premium_pp(b, nd, s, t + (0))) * (s.v_pols_if))

cdef inline double phase_wd_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or ((s.v_policy_year) < (s.k_wd_first_year))):
        return 0.0
    if ((s.v_age) >= (<i64>121)):
        return 0.0
    return s.k_wd_pp_mth

cdef inline double phase_wd_fee_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (25.0 if ((s.v_wd_pp) > ((<double>(<i64>0)))) else 0.0)

cdef inline double phase_loan_new_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or ((s.v_policy_year) < (s.k_loan_first_year))):
        return 0.0
    if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) != (<i64>0)):
        return 0.0
    return s.k_loan_new_pp_ann

cdef inline double phase_face_reduction_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_opening = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((not (s.k_is_db_option_a)) or ((s.v_wd_pp) <= ((<double>(<i64>0))))):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_opening = h_sum_assured_at(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        if ((s.k_duration_mth_init) > (<i64>0)):
            l_opening = s.k_sum_assured_init
        else:
            l_opening = s.k_sum_assured
    return min_d(s.v_wd_pp, l_opening)

cdef inline double phase_sum_assured_at(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_opening = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_opening = h_sum_assured_at(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        if ((s.k_duration_mth_init) > (<i64>0)):
            l_opening = s.k_sum_assured_init
        else:
            l_opening = s.k_sum_assured
    return max_d(0.0, ((l_opening) - (s.v_face_reduction_pp)))

cdef inline double phase_units(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_sum_assured_at) / ((<double>(<i64>1000))))

cdef inline double phase_corridor_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.k_is_gpt)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 6
        return 0
    return (call_keyed_corridor_factor_at(b, nd, s, t, s.v_age) if s.v_is_active else 0.0)

cdef inline double conditional_corridor_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_corridor_factor:
        s.v_corridor_factor = phase_corridor_factor(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_corridor_factor = True
    return s.v_corridor_factor

cdef inline double phase_seg_index_cap(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or ((s.v_duration_mth) < (<i64>12))):
        return 0.0
    if (((<i64>(<u64>(t) - <u64>(<i64>12)))) >= (s.k_t_entry)):
        return h_index_cap_at(s, (<i64>(<u64>(t) - <u64>(<i64>12))), t + (0))
    return call_keyed_seg_index_cap_init(b, nd, s, t, (<i64>(<u64>(<i64>12) - <u64>(t))))

cdef inline double conditional_seg_index_cap(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_seg_index_cap:
        s.v_seg_index_cap = phase_seg_index_cap(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_seg_index_cap = True
    return s.v_seg_index_cap

cdef inline double phase_seg_index_start(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or ((s.v_duration_mth) < (<i64>12))):
        return 0.0
    if (((<i64>(<u64>(t) - <u64>(<i64>12)))) >= (s.k_t_entry)):
        return h_index_level(s, (<i64>(<u64>(t) - <u64>(<i64>12))), t + (0))
    return call_keyed_seg_index_start_init(b, nd, s, t, (<i64>(<u64>(<i64>12) - <u64>(t))))

cdef inline double conditional_seg_index_start(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_seg_index_start:
        s.v_seg_index_start = phase_seg_index_start(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_seg_index_start = True
    return s.v_seg_index_start

cdef inline double phase_seg_return(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or ((s.v_duration_mth) < (<i64>12))):
        return 0.0
    return ((divc_d_(&s.err, s.v_index_level, conditional_seg_index_start(b, nd, s, t + (0)))) - ((<double>(<i64>1))))

cdef inline double phase_seg_credit_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or ((s.v_duration_mth) < (<i64>12))):
        return 0.0
    return max_d(0.0, min_d(conditional_seg_index_cap(b, nd, s, t + (0)), ((1.0) * (s.v_seg_return))))

cdef inline double phase_index_credit_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_ded = 0
    cdef double l_init = 0
    cdef i64 l_m = 0
    cdef double l_rate = 0
    cdef double l_wd = 0
    if (not (s.v_is_active)):
        return 0.0
    l_m = (<i64>(<u64>(s.v_duration_mth) - <u64>(<i64>12)))
    if ((l_m) < (<i64>0)):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_wd = h_seg_wd_cum_pp_11(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
        l_ded = h_seg_ded_cum_pp_11(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_wd = call_keyed_seg_wd_cum_pp_init(b, nd, s, t, <i64>12)
        l_ded = call_keyed_seg_ded_cum_pp_init(b, nd, s, t, <i64>12)
    l_init = ((call_keyed_seg_new_pp(b, nd, s, t, l_m)) - (l_wd))
    l_rate = s.v_seg_credit_rate
    l_base = ((l_init) - (l_ded))
    return ((l_rate) * (l_base))

cdef inline double phase_av_pp_at_BEF_PREM(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_av = 0
    cdef double l_c = 0
    cdef i64 l_k = 0
    cdef double l_s = 0
    cdef double l_u = 0
    cdef double l_x = 0
    if (not ((((<i64>0) <= (s.v_duration_mth)) and ((s.v_duration_mth) <= (s.k_maturity_mth))))):
        return 0.0
    if ((t) == (s.k_t_entry)):
        if ((s.k_duration_mth_init) <= (<i64>0)):
            return s.k_av_pp_init
        l_s = s.k_fa_pp_init
        l_c = 0.0
        for l_k in range(<i64>0, (<i64>(<u64>(min_i(<i64>12, s.k_duration_mth_init)) + <u64>(<i64>1))), 1):
            l_x = (s.k_lca_pp_init if ((l_k) == (<i64>0)) else call_keyed_seg_bal_pp_init(b, nd, s, t, l_k))
            l_u = ((l_s) + (l_x))
            if ((fabs(l_s)) >= (fabs(l_x))):
                l_c = ((l_c) + (((((l_s) - (l_u))) + (l_x))))
            else:
                l_c = ((l_c) + (((((l_x) - (l_u))) + (l_s))))
            l_s = l_u
        if (((l_c) != (0.0)) and ((fabs(l_c)) <= (1.7976931348623157e+308))):
            l_s = ((l_s) + (l_c))
        return l_s
    l_av = ((((((((h_av_pp_at_BEF_PREM(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (h_prem_to_av_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))) + (h_index_credit_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))) - (h_wd_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))) - (h_mth_deduction_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))
    return ((l_av) + (h_inv_income_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))

cdef inline double phase_av_pp_at_BEF_CREDIT(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return ((s.v_av_pp_at_BEF_PREM) + (s.v_prem_to_av_pp))

cdef inline double phase_av_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_av_pp_at_BEF_CREDIT) + (s.v_index_credit_pp))

cdef inline double phase_av_pp_at_BEF_FEE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_av_pp_at_BEF_WD) - (s.v_wd_pp))

cdef inline double phase_db_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_av = 0
    cdef double l_opt = 0
    if (not (s.v_is_active)):
        return 0.0
    l_av = s.v_av_pp_at_BEF_FEE
    if s.k_is_db_option_a:
        l_opt = s.v_sum_assured_at
    else:
        if s.k_is_db_option_b:
            l_opt = ((s.v_sum_assured_at) + (l_av))
        else:
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 7
            return 0
    return max_d(l_opt, ((conditional_corridor_factor(b, nd, s, t + (0))) * (l_av)))

cdef inline double conditional_db_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_db_pp:
        s.v_db_pp = phase_db_pp(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_db_pp = True
    return s.v_db_pp

cdef inline double phase_net_amt_at_risk(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0, ((divc_d_(&s.err, conditional_db_pp(b, nd, s, t + (0)), s.k_naar_factor)) - (s.v_av_pp_at_BEF_FEE)))

cdef inline double phase_coi_rate_guar(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (call_keyed_coi_rate_guar_py(b, nd, s, t, s.v_policy_year) if s.v_is_active else 0.0)

cdef inline double conditional_coi_rate_guar(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_coi_rate_guar:
        s.v_coi_rate_guar = phase_coi_rate_guar(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_coi_rate_guar = True
    return s.v_coi_rate_guar

cdef inline double phase_coi_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.k_is_guaranteed_basis:
        return conditional_coi_rate_guar(b, nd, s, t + (0))
    return ((0.65) * (conditional_coi_rate_guar(b, nd, s, t + (0))))

cdef inline double phase_coi_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or ((s.v_age) >= (<i64>121))):
        return 0.0
    return ((((s.v_coi_rate) / ((<double>(<i64>1000))))) * (s.v_net_amt_at_risk))

cdef inline double phase_rider_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return 0.0

cdef inline double phase_expense_pol_mth_at(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.k_is_guaranteed_basis:
        return 15.0
    return 10.0

cdef inline double phase_expense_unit_mth_at(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    if s.k_is_guaranteed_basis:
        return 0.4
    if ((s.v_policy_year) <= (<i64>10)):
        return 0.3
    return 0.0

cdef inline double phase_maint_fee_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or ((s.v_age) >= (<i64>121))):
        return 0.0
    return ((((s.v_expense_pol_mth_at) + (((s.v_expense_unit_mth_at) * (s.v_units))))) + (s.v_rider_charge_pp))

cdef inline double phase_mth_deduction_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_maint_fee_pp) + (s.v_coi_pp))

cdef inline double phase_draw_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_wd_pp) + (s.v_loan_new_pp))

cdef inline double phase_seg_bal_active_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_c = 0
    cdef i64 l_d = 0
    cdef i64 l_m = 0
    cdef double l_s = 0
    cdef double l_u = 0
    cdef double l_x = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    l_s = 0.0
    l_c = 0.0
    if ((<i64>10) < (l_d)):
        if ((t) > (s.k_t_entry)):
            l_x = h_seg_bal_pp_10(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
        else:
            l_m = (<i64>(<u64>((<i64>(<u64>(l_d) - <u64>(<i64>1)))) - <u64>(<i64>10)))
            l_x = call_keyed_seg_bal_pp_init(b, nd, s, t, (<i64>(<u64>(s.k_duration_mth_init) - <u64>(l_m))))
        l_u = ((l_s) + (l_x))
        if ((fabs(l_s)) >= (fabs(l_x))):
            l_c = ((l_c) + (((((l_s) - (l_u))) + (l_x))))
        else:
            l_c = ((l_c) + (((((l_x) - (l_u))) + (l_s))))
        l_s = l_u
    if ((<i64>9) < (l_d)):
        if ((t) > (s.k_t_entry)):
            l_x = h_seg_bal_pp_9(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
        else:
            l_m = (<i64>(<u64>((<i64>(<u64>(l_d) - <u64>(<i64>1)))) - <u64>(<i64>9)))
            l_x = call_keyed_seg_bal_pp_init(b, nd, s, t, (<i64>(<u64>(s.k_duration_mth_init) - <u64>(l_m))))
        l_u = ((l_s) + (l_x))
        if ((fabs(l_s)) >= (fabs(l_x))):
            l_c = ((l_c) + (((((l_s) - (l_u))) + (l_x))))
        else:
            l_c = ((l_c) + (((((l_x) - (l_u))) + (l_s))))
        l_s = l_u
    if ((<i64>8) < (l_d)):
        if ((t) > (s.k_t_entry)):
            l_x = h_seg_bal_pp_8(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
        else:
            l_m = (<i64>(<u64>((<i64>(<u64>(l_d) - <u64>(<i64>1)))) - <u64>(<i64>8)))
            l_x = call_keyed_seg_bal_pp_init(b, nd, s, t, (<i64>(<u64>(s.k_duration_mth_init) - <u64>(l_m))))
        l_u = ((l_s) + (l_x))
        if ((fabs(l_s)) >= (fabs(l_x))):
            l_c = ((l_c) + (((((l_s) - (l_u))) + (l_x))))
        else:
            l_c = ((l_c) + (((((l_x) - (l_u))) + (l_s))))
        l_s = l_u
    if ((<i64>7) < (l_d)):
        if ((t) > (s.k_t_entry)):
            l_x = h_seg_bal_pp_7(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
        else:
            l_m = (<i64>(<u64>((<i64>(<u64>(l_d) - <u64>(<i64>1)))) - <u64>(<i64>7)))
            l_x = call_keyed_seg_bal_pp_init(b, nd, s, t, (<i64>(<u64>(s.k_duration_mth_init) - <u64>(l_m))))
        l_u = ((l_s) + (l_x))
        if ((fabs(l_s)) >= (fabs(l_x))):
            l_c = ((l_c) + (((((l_s) - (l_u))) + (l_x))))
        else:
            l_c = ((l_c) + (((((l_x) - (l_u))) + (l_s))))
        l_s = l_u
    if ((<i64>6) < (l_d)):
        if ((t) > (s.k_t_entry)):
            l_x = h_seg_bal_pp_6(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
        else:
            l_m = (<i64>(<u64>((<i64>(<u64>(l_d) - <u64>(<i64>1)))) - <u64>(<i64>6)))
            l_x = call_keyed_seg_bal_pp_init(b, nd, s, t, (<i64>(<u64>(s.k_duration_mth_init) - <u64>(l_m))))
        l_u = ((l_s) + (l_x))
        if ((fabs(l_s)) >= (fabs(l_x))):
            l_c = ((l_c) + (((((l_s) - (l_u))) + (l_x))))
        else:
            l_c = ((l_c) + (((((l_x) - (l_u))) + (l_s))))
        l_s = l_u
    if ((<i64>5) < (l_d)):
        if ((t) > (s.k_t_entry)):
            l_x = h_seg_bal_pp_5(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
        else:
            l_m = (<i64>(<u64>((<i64>(<u64>(l_d) - <u64>(<i64>1)))) - <u64>(<i64>5)))
            l_x = call_keyed_seg_bal_pp_init(b, nd, s, t, (<i64>(<u64>(s.k_duration_mth_init) - <u64>(l_m))))
        l_u = ((l_s) + (l_x))
        if ((fabs(l_s)) >= (fabs(l_x))):
            l_c = ((l_c) + (((((l_s) - (l_u))) + (l_x))))
        else:
            l_c = ((l_c) + (((((l_x) - (l_u))) + (l_s))))
        l_s = l_u
    if ((<i64>4) < (l_d)):
        if ((t) > (s.k_t_entry)):
            l_x = h_seg_bal_pp_4(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
        else:
            l_m = (<i64>(<u64>((<i64>(<u64>(l_d) - <u64>(<i64>1)))) - <u64>(<i64>4)))
            l_x = call_keyed_seg_bal_pp_init(b, nd, s, t, (<i64>(<u64>(s.k_duration_mth_init) - <u64>(l_m))))
        l_u = ((l_s) + (l_x))
        if ((fabs(l_s)) >= (fabs(l_x))):
            l_c = ((l_c) + (((((l_s) - (l_u))) + (l_x))))
        else:
            l_c = ((l_c) + (((((l_x) - (l_u))) + (l_s))))
        l_s = l_u
    if ((<i64>3) < (l_d)):
        if ((t) > (s.k_t_entry)):
            l_x = h_seg_bal_pp_3(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
        else:
            l_m = (<i64>(<u64>((<i64>(<u64>(l_d) - <u64>(<i64>1)))) - <u64>(<i64>3)))
            l_x = call_keyed_seg_bal_pp_init(b, nd, s, t, (<i64>(<u64>(s.k_duration_mth_init) - <u64>(l_m))))
        l_u = ((l_s) + (l_x))
        if ((fabs(l_s)) >= (fabs(l_x))):
            l_c = ((l_c) + (((((l_s) - (l_u))) + (l_x))))
        else:
            l_c = ((l_c) + (((((l_x) - (l_u))) + (l_s))))
        l_s = l_u
    if ((<i64>2) < (l_d)):
        if ((t) > (s.k_t_entry)):
            l_x = h_seg_bal_pp_2(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
        else:
            l_m = (<i64>(<u64>((<i64>(<u64>(l_d) - <u64>(<i64>1)))) - <u64>(<i64>2)))
            l_x = call_keyed_seg_bal_pp_init(b, nd, s, t, (<i64>(<u64>(s.k_duration_mth_init) - <u64>(l_m))))
        l_u = ((l_s) + (l_x))
        if ((fabs(l_s)) >= (fabs(l_x))):
            l_c = ((l_c) + (((((l_s) - (l_u))) + (l_x))))
        else:
            l_c = ((l_c) + (((((l_x) - (l_u))) + (l_s))))
        l_s = l_u
    if ((<i64>1) < (l_d)):
        if ((t) > (s.k_t_entry)):
            l_x = h_seg_bal_pp_1(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
        else:
            l_m = (<i64>(<u64>((<i64>(<u64>(l_d) - <u64>(<i64>1)))) - <u64>(<i64>1)))
            l_x = call_keyed_seg_bal_pp_init(b, nd, s, t, (<i64>(<u64>(s.k_duration_mth_init) - <u64>(l_m))))
        l_u = ((l_s) + (l_x))
        if ((fabs(l_s)) >= (fabs(l_x))):
            l_c = ((l_c) + (((((l_s) - (l_u))) + (l_x))))
        else:
            l_c = ((l_c) + (((((l_x) - (l_u))) + (l_s))))
        l_s = l_u
    if ((<i64>0) < (l_d)):
        if ((t) > (s.k_t_entry)):
            l_x = h_seg_bal_pp_0(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
        else:
            l_m = (<i64>(<u64>((<i64>(<u64>(l_d) - <u64>(<i64>1)))) - <u64>(<i64>0)))
            l_x = call_keyed_seg_bal_pp_init(b, nd, s, t, (<i64>(<u64>(s.k_duration_mth_init) - <u64>(l_m))))
        l_u = ((l_s) + (l_x))
        if ((fabs(l_s)) >= (fabs(l_x))):
            l_c = ((l_c) + (((((l_s) - (l_u))) + (l_x))))
        else:
            l_c = ((l_c) + (((((l_x) - (l_u))) + (l_s))))
        l_s = l_u
    if (((l_c) != (0.0)) and ((fabs(l_c)) <= (1.7976931348623157e+308))):
        l_s = ((l_s) + (l_c))
    return l_s

cdef inline double conditional_seg_bal_active_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_seg_bal_active_pp:
        s.v_seg_bal_active_pp = phase_seg_bal_active_pp(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_seg_bal_active_pp = True
    return s.v_seg_bal_active_pp

cdef inline double phase_seg_roll_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_m = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_m = (<i64>(<u64>(s.v_duration_mth) - <u64>(<i64>12)))
    if ((l_m) < (<i64>0)):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_11(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>12)
    return ((l_prev) + (s.v_index_credit_pp))

cdef inline double phase_fa_pp_at_BEF_PREM(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_bef = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return s.k_fa_pp_init
    l_bef = ((h_fa_pp_at_BEF_PREM(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (h_prem_to_av_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))
    l_bef = ((l_bef) + (h_seg_roll_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))
    l_bef = ((l_bef) - (h_draw_from_fa_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))
    l_bef = ((l_bef) - (h_mth_deduction_from_fa_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))
    l_bef = ((l_bef) - (h_sweep_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))
    return ((l_bef) * ((((<double>(<i64>1))) + (h_inv_return_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))

cdef inline double phase_fa_pp_at_BEF_CREDIT(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_fa_pp_at_BEF_PREM) + (s.v_prem_to_av_pp))

cdef inline double phase_fa_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_fa_pp_at_BEF_CREDIT) + (s.v_seg_roll_pp))

cdef inline double phase_draw_from_seg_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_short = 0
    l_short = ((s.v_draw_pp) - (max_d(0.0, s.v_fa_pp_at_BEF_WD)))
    if ((l_short) <= ((<double>(<i64>0)))):
        return 0.0
    return min_d(l_short, max_d(0.0, conditional_seg_bal_active_pp(b, nd, s, t + (0))))

cdef inline double phase_draw_from_fa_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_draw_pp) - (s.v_draw_from_seg_pp))

cdef inline double phase_fa_pp_at_BEF_FEE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_fa_pp_at_BEF_WD) - (s.v_draw_from_fa_pp))

cdef inline double phase_mth_deduction_from_seg_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_short = 0
    l_short = ((s.v_mth_deduction_pp) - (max_d(0.0, s.v_fa_pp_at_BEF_FEE)))
    if ((l_short) <= ((<double>(<i64>0)))):
        return 0.0
    return min_d(l_short, max_d(0.0, ((conditional_seg_bal_active_pp(b, nd, s, t + (0))) - (s.v_draw_from_seg_pp))))

cdef inline double phase_mth_deduction_from_fa_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_mth_deduction_pp) - (s.v_mth_deduction_from_seg_pp))

cdef inline double phase_seg_share_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_pool = 0
    cdef double l_prev = 0
    l_pool = conditional_seg_bal_active_pp(b, nd, s, t + (0))
    if ((l_pool) <= ((<double>(<i64>0)))):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_0(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        if ((<i64>1) <= (min_i(<i64>12, s.k_duration_mth_init))):
            l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>1)
        else:
            l_prev = 0.0
    return divc_d_(&s.err, l_prev, l_pool)

cdef inline double conditional_seg_share_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_seg_share_1:
        s.v_seg_share_1 = phase_seg_share_1(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_seg_share_1 = True
    return s.v_seg_share_1

cdef inline double phase_seg_share_10(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_pool = 0
    cdef double l_prev = 0
    l_pool = conditional_seg_bal_active_pp(b, nd, s, t + (0))
    if ((l_pool) <= ((<double>(<i64>0)))):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_9(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        if ((<i64>10) <= (min_i(<i64>12, s.k_duration_mth_init))):
            l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>10)
        else:
            l_prev = 0.0
    return divc_d_(&s.err, l_prev, l_pool)

cdef inline double conditional_seg_share_10(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_seg_share_10:
        s.v_seg_share_10 = phase_seg_share_10(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_seg_share_10 = True
    return s.v_seg_share_10

cdef inline double phase_seg_share_11(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_pool = 0
    cdef double l_prev = 0
    l_pool = conditional_seg_bal_active_pp(b, nd, s, t + (0))
    if ((l_pool) <= ((<double>(<i64>0)))):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_10(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        if ((<i64>11) <= (min_i(<i64>12, s.k_duration_mth_init))):
            l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>11)
        else:
            l_prev = 0.0
    return divc_d_(&s.err, l_prev, l_pool)

cdef inline double conditional_seg_share_11(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_seg_share_11:
        s.v_seg_share_11 = phase_seg_share_11(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_seg_share_11 = True
    return s.v_seg_share_11

cdef inline double phase_seg_share_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_pool = 0
    cdef double l_prev = 0
    l_pool = conditional_seg_bal_active_pp(b, nd, s, t + (0))
    if ((l_pool) <= ((<double>(<i64>0)))):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_1(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        if ((<i64>2) <= (min_i(<i64>12, s.k_duration_mth_init))):
            l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>2)
        else:
            l_prev = 0.0
    return divc_d_(&s.err, l_prev, l_pool)

cdef inline double conditional_seg_share_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_seg_share_2:
        s.v_seg_share_2 = phase_seg_share_2(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_seg_share_2 = True
    return s.v_seg_share_2

cdef inline double phase_seg_share_3(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_pool = 0
    cdef double l_prev = 0
    l_pool = conditional_seg_bal_active_pp(b, nd, s, t + (0))
    if ((l_pool) <= ((<double>(<i64>0)))):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_2(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        if ((<i64>3) <= (min_i(<i64>12, s.k_duration_mth_init))):
            l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>3)
        else:
            l_prev = 0.0
    return divc_d_(&s.err, l_prev, l_pool)

cdef inline double conditional_seg_share_3(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_seg_share_3:
        s.v_seg_share_3 = phase_seg_share_3(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_seg_share_3 = True
    return s.v_seg_share_3

cdef inline double phase_seg_share_4(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_pool = 0
    cdef double l_prev = 0
    l_pool = conditional_seg_bal_active_pp(b, nd, s, t + (0))
    if ((l_pool) <= ((<double>(<i64>0)))):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_3(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        if ((<i64>4) <= (min_i(<i64>12, s.k_duration_mth_init))):
            l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>4)
        else:
            l_prev = 0.0
    return divc_d_(&s.err, l_prev, l_pool)

cdef inline double conditional_seg_share_4(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_seg_share_4:
        s.v_seg_share_4 = phase_seg_share_4(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_seg_share_4 = True
    return s.v_seg_share_4

cdef inline double phase_seg_share_5(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_pool = 0
    cdef double l_prev = 0
    l_pool = conditional_seg_bal_active_pp(b, nd, s, t + (0))
    if ((l_pool) <= ((<double>(<i64>0)))):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_4(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        if ((<i64>5) <= (min_i(<i64>12, s.k_duration_mth_init))):
            l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>5)
        else:
            l_prev = 0.0
    return divc_d_(&s.err, l_prev, l_pool)

cdef inline double conditional_seg_share_5(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_seg_share_5:
        s.v_seg_share_5 = phase_seg_share_5(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_seg_share_5 = True
    return s.v_seg_share_5

cdef inline double phase_seg_share_6(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_pool = 0
    cdef double l_prev = 0
    l_pool = conditional_seg_bal_active_pp(b, nd, s, t + (0))
    if ((l_pool) <= ((<double>(<i64>0)))):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_5(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        if ((<i64>6) <= (min_i(<i64>12, s.k_duration_mth_init))):
            l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>6)
        else:
            l_prev = 0.0
    return divc_d_(&s.err, l_prev, l_pool)

cdef inline double conditional_seg_share_6(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_seg_share_6:
        s.v_seg_share_6 = phase_seg_share_6(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_seg_share_6 = True
    return s.v_seg_share_6

cdef inline double phase_seg_share_7(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_pool = 0
    cdef double l_prev = 0
    l_pool = conditional_seg_bal_active_pp(b, nd, s, t + (0))
    if ((l_pool) <= ((<double>(<i64>0)))):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_6(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        if ((<i64>7) <= (min_i(<i64>12, s.k_duration_mth_init))):
            l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>7)
        else:
            l_prev = 0.0
    return divc_d_(&s.err, l_prev, l_pool)

cdef inline double conditional_seg_share_7(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_seg_share_7:
        s.v_seg_share_7 = phase_seg_share_7(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_seg_share_7 = True
    return s.v_seg_share_7

cdef inline double phase_seg_share_8(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_pool = 0
    cdef double l_prev = 0
    l_pool = conditional_seg_bal_active_pp(b, nd, s, t + (0))
    if ((l_pool) <= ((<double>(<i64>0)))):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_7(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        if ((<i64>8) <= (min_i(<i64>12, s.k_duration_mth_init))):
            l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>8)
        else:
            l_prev = 0.0
    return divc_d_(&s.err, l_prev, l_pool)

cdef inline double conditional_seg_share_8(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_seg_share_8:
        s.v_seg_share_8 = phase_seg_share_8(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_seg_share_8 = True
    return s.v_seg_share_8

cdef inline double phase_seg_share_9(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_pool = 0
    cdef double l_prev = 0
    l_pool = conditional_seg_bal_active_pp(b, nd, s, t + (0))
    if ((l_pool) <= ((<double>(<i64>0)))):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_8(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        if ((<i64>9) <= (min_i(<i64>12, s.k_duration_mth_init))):
            l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>9)
        else:
            l_prev = 0.0
    return divc_d_(&s.err, l_prev, l_pool)

cdef inline double conditional_seg_share_9(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_seg_share_9:
        s.v_seg_share_9 = phase_seg_share_9(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_seg_share_9 = True
    return s.v_seg_share_9

cdef inline double phase_seg_wd_pp_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_draw_from_seg_pp) * (conditional_seg_share_1(b, nd, s, t + (0))))

cdef inline double phase_seg_wd_pp_10(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_draw_from_seg_pp) * (conditional_seg_share_10(b, nd, s, t + (0))))

cdef inline double phase_seg_wd_pp_11(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_draw_from_seg_pp) * (conditional_seg_share_11(b, nd, s, t + (0))))

cdef inline double phase_seg_wd_pp_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_draw_from_seg_pp) * (conditional_seg_share_2(b, nd, s, t + (0))))

cdef inline double phase_seg_wd_pp_3(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_draw_from_seg_pp) * (conditional_seg_share_3(b, nd, s, t + (0))))

cdef inline double phase_seg_wd_pp_4(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_draw_from_seg_pp) * (conditional_seg_share_4(b, nd, s, t + (0))))

cdef inline double phase_seg_wd_pp_5(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_draw_from_seg_pp) * (conditional_seg_share_5(b, nd, s, t + (0))))

cdef inline double phase_seg_wd_pp_6(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_draw_from_seg_pp) * (conditional_seg_share_6(b, nd, s, t + (0))))

cdef inline double phase_seg_wd_pp_7(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_draw_from_seg_pp) * (conditional_seg_share_7(b, nd, s, t + (0))))

cdef inline double phase_seg_wd_pp_8(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_draw_from_seg_pp) * (conditional_seg_share_8(b, nd, s, t + (0))))

cdef inline double phase_seg_wd_pp_9(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_draw_from_seg_pp) * (conditional_seg_share_9(b, nd, s, t + (0))))

cdef inline double phase_seg_ded_pp_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_mth_deduction_from_seg_pp) * (conditional_seg_share_1(b, nd, s, t + (0))))

cdef inline double phase_seg_ded_pp_10(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_mth_deduction_from_seg_pp) * (conditional_seg_share_10(b, nd, s, t + (0))))

cdef inline double phase_seg_ded_pp_11(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_mth_deduction_from_seg_pp) * (conditional_seg_share_11(b, nd, s, t + (0))))

cdef inline double phase_seg_ded_pp_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_mth_deduction_from_seg_pp) * (conditional_seg_share_2(b, nd, s, t + (0))))

cdef inline double phase_seg_ded_pp_3(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_mth_deduction_from_seg_pp) * (conditional_seg_share_3(b, nd, s, t + (0))))

cdef inline double phase_seg_ded_pp_4(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_mth_deduction_from_seg_pp) * (conditional_seg_share_4(b, nd, s, t + (0))))

cdef inline double phase_seg_ded_pp_5(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_mth_deduction_from_seg_pp) * (conditional_seg_share_5(b, nd, s, t + (0))))

cdef inline double phase_seg_ded_pp_6(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_mth_deduction_from_seg_pp) * (conditional_seg_share_6(b, nd, s, t + (0))))

cdef inline double phase_seg_ded_pp_7(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_mth_deduction_from_seg_pp) * (conditional_seg_share_7(b, nd, s, t + (0))))

cdef inline double phase_seg_ded_pp_8(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_mth_deduction_from_seg_pp) * (conditional_seg_share_8(b, nd, s, t + (0))))

cdef inline double phase_seg_ded_pp_9(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_mth_deduction_from_seg_pp) * (conditional_seg_share_9(b, nd, s, t + (0))))

cdef inline double phase_fa_pp_at_BEF_SWEEP(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_fa_pp_at_BEF_FEE) - (s.v_mth_deduction_from_fa_pp))

cdef inline double phase_sweep_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return ((s.k_index_alloc_rate) * (max_d(0.0, s.v_fa_pp_at_BEF_SWEEP)))

cdef inline double phase_seg_bal_pp_0(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>0) > (l_d)) or False):
        return 0.0
    return call_keyed_seg_new_pp(b, nd, s, t, l_d)

cdef inline double phase_seg_bal_pp_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>1) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_0(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>1)
    return ((((l_prev) - (s.v_seg_wd_pp_1))) - (s.v_seg_ded_pp_1))

cdef inline double phase_seg_bal_pp_10(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>10) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_9(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>10)
    return ((((l_prev) - (s.v_seg_wd_pp_10))) - (s.v_seg_ded_pp_10))

cdef inline double phase_seg_bal_pp_11(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>11) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_10(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>11)
    return ((((l_prev) - (s.v_seg_wd_pp_11))) - (s.v_seg_ded_pp_11))

cdef inline double phase_seg_bal_pp_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>2) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_1(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>2)
    return ((((l_prev) - (s.v_seg_wd_pp_2))) - (s.v_seg_ded_pp_2))

cdef inline double phase_seg_bal_pp_3(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>3) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_2(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>3)
    return ((((l_prev) - (s.v_seg_wd_pp_3))) - (s.v_seg_ded_pp_3))

cdef inline double phase_seg_bal_pp_4(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>4) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_3(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>4)
    return ((((l_prev) - (s.v_seg_wd_pp_4))) - (s.v_seg_ded_pp_4))

cdef inline double phase_seg_bal_pp_5(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>5) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_4(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>5)
    return ((((l_prev) - (s.v_seg_wd_pp_5))) - (s.v_seg_ded_pp_5))

cdef inline double phase_seg_bal_pp_6(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>6) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_5(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>6)
    return ((((l_prev) - (s.v_seg_wd_pp_6))) - (s.v_seg_ded_pp_6))

cdef inline double phase_seg_bal_pp_7(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>7) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_6(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>7)
    return ((((l_prev) - (s.v_seg_wd_pp_7))) - (s.v_seg_ded_pp_7))

cdef inline double phase_seg_bal_pp_8(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>8) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_7(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>8)
    return ((((l_prev) - (s.v_seg_wd_pp_8))) - (s.v_seg_ded_pp_8))

cdef inline double phase_seg_bal_pp_9(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>9) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_bal_pp_8(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_bal_pp_init(b, nd, s, t, <i64>9)
    return ((((l_prev) - (s.v_seg_wd_pp_9))) - (s.v_seg_ded_pp_9))

cdef inline double phase_seg_ded_cum_pp_0(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    return 0.0

cdef inline double phase_seg_ded_cum_pp_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>1) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_ded_cum_pp_0(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_ded_cum_pp_init(b, nd, s, t, <i64>1)
    return ((l_prev) + (s.v_seg_ded_pp_1))

cdef inline double phase_seg_ded_cum_pp_10(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>10) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_ded_cum_pp_9(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_ded_cum_pp_init(b, nd, s, t, <i64>10)
    return ((l_prev) + (s.v_seg_ded_pp_10))

cdef inline double phase_seg_ded_cum_pp_11(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>11) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_ded_cum_pp_10(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_ded_cum_pp_init(b, nd, s, t, <i64>11)
    return ((l_prev) + (s.v_seg_ded_pp_11))

cdef inline double phase_seg_ded_cum_pp_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>2) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_ded_cum_pp_1(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_ded_cum_pp_init(b, nd, s, t, <i64>2)
    return ((l_prev) + (s.v_seg_ded_pp_2))

cdef inline double phase_seg_ded_cum_pp_3(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>3) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_ded_cum_pp_2(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_ded_cum_pp_init(b, nd, s, t, <i64>3)
    return ((l_prev) + (s.v_seg_ded_pp_3))

cdef inline double phase_seg_ded_cum_pp_4(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>4) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_ded_cum_pp_3(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_ded_cum_pp_init(b, nd, s, t, <i64>4)
    return ((l_prev) + (s.v_seg_ded_pp_4))

cdef inline double phase_seg_ded_cum_pp_5(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>5) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_ded_cum_pp_4(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_ded_cum_pp_init(b, nd, s, t, <i64>5)
    return ((l_prev) + (s.v_seg_ded_pp_5))

cdef inline double phase_seg_ded_cum_pp_6(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>6) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_ded_cum_pp_5(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_ded_cum_pp_init(b, nd, s, t, <i64>6)
    return ((l_prev) + (s.v_seg_ded_pp_6))

cdef inline double phase_seg_ded_cum_pp_7(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>7) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_ded_cum_pp_6(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_ded_cum_pp_init(b, nd, s, t, <i64>7)
    return ((l_prev) + (s.v_seg_ded_pp_7))

cdef inline double phase_seg_ded_cum_pp_8(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>8) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_ded_cum_pp_7(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_ded_cum_pp_init(b, nd, s, t, <i64>8)
    return ((l_prev) + (s.v_seg_ded_pp_8))

cdef inline double phase_seg_ded_cum_pp_9(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>9) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_ded_cum_pp_8(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_ded_cum_pp_init(b, nd, s, t, <i64>9)
    return ((l_prev) + (s.v_seg_ded_pp_9))

cdef inline double phase_seg_wd_cum_pp_0(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    return 0.0

cdef inline double phase_seg_wd_cum_pp_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>1) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_wd_cum_pp_0(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_wd_cum_pp_init(b, nd, s, t, <i64>1)
    return ((l_prev) + (s.v_seg_wd_pp_1))

cdef inline double phase_seg_wd_cum_pp_10(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>10) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_wd_cum_pp_9(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_wd_cum_pp_init(b, nd, s, t, <i64>10)
    return ((l_prev) + (s.v_seg_wd_pp_10))

cdef inline double phase_seg_wd_cum_pp_11(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>11) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_wd_cum_pp_10(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_wd_cum_pp_init(b, nd, s, t, <i64>11)
    return ((l_prev) + (s.v_seg_wd_pp_11))

cdef inline double phase_seg_wd_cum_pp_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>2) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_wd_cum_pp_1(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_wd_cum_pp_init(b, nd, s, t, <i64>2)
    return ((l_prev) + (s.v_seg_wd_pp_2))

cdef inline double phase_seg_wd_cum_pp_3(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>3) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_wd_cum_pp_2(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_wd_cum_pp_init(b, nd, s, t, <i64>3)
    return ((l_prev) + (s.v_seg_wd_pp_3))

cdef inline double phase_seg_wd_cum_pp_4(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>4) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_wd_cum_pp_3(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_wd_cum_pp_init(b, nd, s, t, <i64>4)
    return ((l_prev) + (s.v_seg_wd_pp_4))

cdef inline double phase_seg_wd_cum_pp_5(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>5) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_wd_cum_pp_4(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_wd_cum_pp_init(b, nd, s, t, <i64>5)
    return ((l_prev) + (s.v_seg_wd_pp_5))

cdef inline double phase_seg_wd_cum_pp_6(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>6) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_wd_cum_pp_5(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_wd_cum_pp_init(b, nd, s, t, <i64>6)
    return ((l_prev) + (s.v_seg_wd_pp_6))

cdef inline double phase_seg_wd_cum_pp_7(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>7) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_wd_cum_pp_6(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_wd_cum_pp_init(b, nd, s, t, <i64>7)
    return ((l_prev) + (s.v_seg_wd_pp_7))

cdef inline double phase_seg_wd_cum_pp_8(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>8) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_wd_cum_pp_7(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_wd_cum_pp_init(b, nd, s, t, <i64>8)
    return ((l_prev) + (s.v_seg_wd_pp_8))

cdef inline double phase_seg_wd_cum_pp_9(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    l_d = s.v_duration_mth
    if (((<i64>9) > (l_d)) or False):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_seg_wd_cum_pp_8(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        l_prev = call_keyed_seg_wd_cum_pp_init(b, nd, s, t, <i64>9)
    return ((l_prev) + (s.v_seg_wd_pp_9))

cdef inline double phase_fa_pp_at_BEF_INV(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_fa_pp_at_BEF_SWEEP) - (s.v_sweep_pp))

cdef inline double phase_lca_pp_at_BEF_PREM(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return s.k_lca_pp_init
    return ((((h_lca_pp_at_BEF_PREM(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (h_loan_new_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))) * ((((<double>(<i64>1))) + (h_loan_credit_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))

cdef inline double phase_lca_pp_at_BEF_INV(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_lca_pp_at_BEF_PREM) + (s.v_loan_new_pp))

cdef inline double phase_loan_bal_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_opening = 0
    if (not (s.v_is_active)):
        return 0.0
    l_opening = (s.k_loan_bal_init if ((t) == (s.k_t_entry)) else h_loan_bal_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)))
    return ((((l_opening) + (s.v_loan_new_pp))) * ((((<double>(<i64>1))) + (s.k_loan_rate_mth))))

cdef inline double phase_inv_income_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((s.v_fa_pp_at_BEF_INV) * (s.v_inv_return_mth))) + (((s.v_lca_pp_at_BEF_INV) * (s.v_loan_credit_rate_mth))))

cdef inline double phase_av_pp_at_BEF_INV(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_av_pp_at_BEF_FEE) - (s.v_mth_deduction_pp))

cdef inline double phase_av_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_av_pp_at_BEF_INV) + (s.v_inv_income_pp))

cdef inline double phase_surr_charge_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_init = 0
    cdef i64 l_m = 0
    cdef double l_yrs = 0
    if ((not (s.v_is_active)) or (not (s.k_has_surr_charge))):
        return 0.0
    l_init = lazy_constant_surr_charge_rate_max(b, nd, s, 0)
    l_yrs = lazy_constant_surr_charge_runoff_years(b, nd, s, 0)
    l_m = (<i64>(<u64>(s.v_duration_mth) + <u64>(<i64>1)))
    return max_d(0.0, ((l_init) - (((divc_d_(&s.err, l_init, l_yrs)) * ((((<double>(l_m))) / ((<double>(<i64>12)))))))))

cdef inline double conditional_surr_charge_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_surr_charge_rate:
        s.v_surr_charge_rate = phase_surr_charge_rate(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_surr_charge_rate = True
    return s.v_surr_charge_rate

cdef inline double phase_surr_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((conditional_surr_charge_rate(b, nd, s, t + (0))) * (s.k_sum_assured))) / ((<double>(<i64>1000))))

cdef inline double phase_csv_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0, ((s.v_av_pp) - (s.v_surr_charge_pp)))

cdef inline double phase_ncsv_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0, ((s.v_csv_pp) - (s.v_loan_bal_pp)))

cdef inline double phase_cum_prem_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_opening = 0
    if (not (s.v_is_active)):
        return 0.0
    l_opening = (h_cum_prem_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_cum_prem_init)
    return ((((l_opening) + (conditional_premium_pp(b, nd, s, t + (0))))) - (s.v_wd_pp))

cdef inline double phase_cum_prem_net_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_opening = 0
    if (not (s.v_is_active)):
        return 0.0
    l_opening = (h_cum_prem_net_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_cum_prem_net_init)
    return ((((((l_opening) + (conditional_premium_pp(b, nd, s, t + (0))))) - (s.v_wd_pp))) - (s.v_loan_new_pp))

cdef inline double phase_cum_mnlp_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return ((s.k_mnlp_pp_mth) * ((<double>((<i64>(<u64>(s.v_duration_mth) + <u64>(<i64>1)))))))

cdef inline bint phase_nlg_test_ok(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return False
    return ((s.v_cum_prem_net_pp) >= (s.v_cum_mnlp_pp))

cdef inline bint phase_nlg_in_effect(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return False
    return (((s.v_policy_year) <= (s.k_nlg_period_years)) and s.v_nlg_test_ok)

cdef inline bint phase_nlg_expiry_shock(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return False
    return (((s.v_policy_year) == ((<i64>(<u64>(s.k_nlg_period_years) + <u64>(<i64>1))))) and ((s.v_ncsv_pp) <= ((<double>(<i64>0)))))

cdef inline double phase_mort_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_q = 0
    if (not (s.v_is_active)):
        return 0.0
    l_q = ((((call_keyed_mort_rate_base_at(b, nd, s, t, s.v_age)) * (s.k_class_factor))) * (1.0))
    return min_d(l_q, 1.0)

cdef inline double phase_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<double>(<i64>1))) - (pow_d_(&s.err, (((<double>(<i64>1))) - (s.v_mort_rate)), 0.08333333333333333)))

cdef inline double phase_lapse_rate_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (call_keyed_lapse_rate_base_py(b, nd, s, t, s.v_policy_year) if s.v_is_active else 0.0)

cdef inline double conditional_lapse_rate_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_lapse_rate_base:
        s.v_lapse_rate_base = phase_lapse_rate_base(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_lapse_rate_base = True
    return s.v_lapse_rate_base

cdef inline double phase_lapse_rate_sc_mult(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 1.0
    return (2.0 if ((s.v_policy_year) == (lazy_constant_lapse_shock_year(b, nd, s, 0))) else 1.0)

cdef inline double conditional_lapse_rate_sc_mult(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_lapse_rate_sc_mult:
        s.v_lapse_rate_sc_mult = phase_lapse_rate_sc_mult(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_lapse_rate_sc_mult = True
    return s.v_lapse_rate_sc_mult

cdef inline double phase_cred_rate_ann(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    if (((s.k_index_alloc_rate) <= ((<double>(<i64>0)))) or ((s.v_duration_mth) < (<i64>12))):
        return s.v_fixed_rate_ann
    return s.v_seg_credit_rate

cdef inline double phase_comp_rate_ann(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_cred_rate_ann

cdef inline double phase_lapse_rate_dyn_mult(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_raw = 0
    if (not (s.v_is_active)):
        return 1.0
    l_raw = (((<double>(<i64>1))) + (((3.0) * (((s.v_comp_rate_ann) - (s.v_cred_rate_ann))))))
    return min_d(2.0, max_d(0.5, l_raw))

cdef inline double phase_lapse_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_rate = 0
    if (not (s.v_is_active)):
        return 0.0
    if (s.v_nlg_in_effect and ((s.v_ncsv_pp) <= ((<double>(<i64>0))))):
        return 0.0
    if s.v_nlg_expiry_shock:
        return 0.25
    l_rate = ((((conditional_lapse_rate_base(b, nd, s, t + (0))) * (conditional_lapse_rate_sc_mult(b, nd, s, t + (0))))) * (s.v_lapse_rate_dyn_mult))
    return min_d(1.0, l_rate)

cdef inline double phase_lapse_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<double>(<i64>1))) - (pow_d_(&s.err, (((<double>(<i64>1))) - (s.v_lapse_rate)), 0.08333333333333333)))

cdef inline double phase_pols_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((s.v_pols_if) * (s.v_mort_rate_mth)) if s.v_is_active else 0.0)

cdef inline double phase_pols_lapse(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return ((((s.v_pols_if) * ((((<double>(<i64>1))) - (s.v_mort_rate_mth))))) * (s.v_lapse_rate_mth))

cdef inline double phase_claim_pp_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0, ((conditional_db_pp(b, nd, s, t + (0))) - (s.v_loan_bal_pp)))

cdef inline double phase_claim_pp_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_ncsv_pp

cdef inline double phase_claim_pp_WITHDRAWAL(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0, ((s.v_wd_pp) - (s.v_wd_fee_pp)))

cdef inline double phase_claims_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_claim_pp_DEATH) * (s.v_pols_death))

cdef inline double phase_claims_lapse(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_claim_pp_LAPSE) * (s.v_pols_lapse))

cdef inline double phase_claims(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((0.0) + (s.v_claims_death))) + (s.v_claims_lapse))

cdef inline double phase_withdrawals(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_claim_pp_WITHDRAWAL) * (s.v_pols_if))

cdef inline double phase_net_loan_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((-(s.v_loan_new_pp))) * (s.v_pols_if))

cdef inline double phase_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return pow_d_(&s.err, 1.0, (<double>(floordiv_i_(&s.err, t, <i64>12))))

cdef inline double phase_expenses(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_acq = 0
    if (not (s.v_is_active)):
        return 0.0
    l_acq = (150.0 if ((s.v_duration_mth) == (<i64>0)) else 0.0)
    return ((((l_acq) + (((6.25) * (s.v_inflation_factor))))) * (s.v_pols_if))

cdef inline double phase_premium_taxes(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((0.02) * (s.v_premiums))

cdef inline double phase_net_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((((((((s.v_premiums) - (s.v_claims))) - (s.v_withdrawals))) - (s.v_expenses))) - (s.v_premium_taxes))) + (s.v_net_loan_cf))

cdef inline double call_keyed_mort_rate_base_at(Book *b, i64 nd, State *s, i64 t, i64 p_a) noexcept nogil:
    cdef i64 l_last = 0
    l_last = b.v_mort_age_last
    p_a = min_i(max_i(p_a, b.v_mort_age_first), l_last)
    return b.v_mort_table_array[1 * ix_(&s.err, p_a, 121)]

cdef inline double call_keyed_lapse_rate_base_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_last = 0
    l_last = b.v_lapse_last_year
    if ((p_y) < (<i64>1)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 8
        return 0
    return b.v_lapse_rate_array[1 * ix_(&s.err, min_i(p_y, l_last), 12)]

cdef inline double call_keyed_seg_bal_pp_init(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    lazy_constant_proj_len(b, nd, s, 0)
    if (((p_k) < (<i64>1)) or ((p_k) > (b.v_inforce_segment_last[nd]))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 9
        return 0
    return b.v_seg_bal_pp_init[nd + b.nrows * ix_(&s.err, p_k, 13)]

cdef inline double call_keyed_seg_wd_cum_pp_init(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    lazy_constant_proj_len(b, nd, s, 0)
    if (((p_k) < (<i64>1)) or ((p_k) > (b.v_inforce_segment_last[nd]))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 10
        return 0
    return b.v_seg_wd_cum_pp_init[nd + b.nrows * ix_(&s.err, p_k, 13)]

cdef inline double call_keyed_seg_ded_cum_pp_init(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    lazy_constant_proj_len(b, nd, s, 0)
    if (((p_k) < (<i64>1)) or ((p_k) > (b.v_inforce_segment_last[nd]))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 11
        return 0
    return b.v_seg_ded_cum_pp_init[nd + b.nrows * ix_(&s.err, p_k, 13)]

cdef inline double call_keyed_seg_new_pp(Book *b, i64 nd, State *s, i64 t, i64 p_m) noexcept nogil:
    cdef i64 l_d0 = 0
    cdef i64 l_k = 0
    l_d0 = s.k_duration_mth_init
    if ((p_m) < (<i64>0)):
        return 0.0
    if ((p_m) >= (l_d0)):
        return h_sweep_pp(s, (<i64>(<u64>(p_m) - <u64>(l_d0))), t + (0))
    l_k = (<i64>(<u64>(l_d0) - <u64>(p_m)))
    if ((l_k) > (<i64>12)):
        return 0.0
    return ((((call_keyed_seg_bal_pp_init(b, nd, s, t, l_k)) + (call_keyed_seg_ded_cum_pp_init(b, nd, s, t, l_k)))) + (call_keyed_seg_wd_cum_pp_init(b, nd, s, t, l_k)))

cdef inline double call_keyed_seg_index_start_init(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    lazy_constant_proj_len(b, nd, s, 0)
    if (((p_k) < (<i64>1)) or ((p_k) > (b.v_inforce_segment_last[nd]))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 12
        return 0
    return b.v_seg_index_start_init[nd + b.nrows * ix_(&s.err, p_k, 13)]

cdef inline double call_keyed_seg_index_cap_init(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    lazy_constant_proj_len(b, nd, s, 0)
    if (((p_k) < (<i64>1)) or ((p_k) > (b.v_inforce_segment_last[nd]))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 13
        return 0
    return b.v_seg_index_cap_init[nd + b.nrows * ix_(&s.err, p_k, 13)]

cdef inline double call_keyed_coi_rate_guar_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_last = 0
    l_last = lazy_constant_coi_rate_last_year(b, nd, s, 0)
    if ((p_y) < (<i64>1)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 14
        return 0
    return b.v_coi_rate_array[1 * ix_(&s.err, s.k_coi_schedule, 2) + 1 * 2 * ix_(&s.err, min_i(p_y, l_last), 77)]

cdef inline double call_keyed_corridor_factor_at(Book *b, i64 nd, State *s, i64 t, i64 p_a) noexcept nogil:
    cdef i64 l_last = 0
    l_last = b.v_corridor_age_last
    p_a = min_i(max_i(p_a, b.v_corridor_age_first), l_last)
    return b.v_corridor_factor_array[1 * ix_(&s.err, p_a, 122)]

cdef inline void initialize(Book *b, i64 nd, State *s, i64 horizon) noexcept nogil:
    s.err = 0
    s.cell_error = 0
    s.ready_surr_charge_rate_max = False
    s.ready_surr_charge_runoff_years = False
    s.ready_proj_len = False
    s.ready_coi_rate_last_year = False
    s.ready_lapse_shock_year = False
    s.k_age_at_entry = constant_age_at_entry(b, nd, s, 0)
    s.k_sum_assured = constant_sum_assured(b, nd, s, 0)
    s.k_is_db_option_a = constant_is_db_option_a(b, nd, s, 0)
    s.k_is_db_option_b = constant_is_db_option_b(b, nd, s, 0)
    s.k_is_gpt = constant_is_gpt(b, nd, s, 0)
    s.k_is_level_premium = constant_is_level_premium(b, nd, s, 0)
    s.k_is_single_premium = constant_is_single_premium(b, nd, s, 0)
    s.k_is_target_premium = constant_is_target_premium(b, nd, s, 0)
    s.k_is_annual_premium = constant_is_annual_premium(b, nd, s, 0)
    s.k_is_monthly_premium = constant_is_monthly_premium(b, nd, s, 0)
    s.k_premium_pp_ann = constant_premium_pp_ann(b, nd, s, 0)
    s.k_index_alloc_rate = constant_index_alloc_rate(b, nd, s, 0)
    s.k_av_pp_init = constant_av_pp_init(b, nd, s, 0)
    s.k_loan_bal_init = constant_loan_bal_init(b, nd, s, 0)
    s.k_fa_pp_init = constant_fa_pp_init(b, nd, s, 0)
    s.k_lca_pp_init = constant_lca_pp_init(b, nd, s, 0)
    s.k_sum_assured_init = constant_sum_assured_init(b, nd, s, 0)
    s.k_cum_prem_init = constant_cum_prem_init(b, nd, s, 0)
    s.k_cum_prem_net_init = constant_cum_prem_net_init(b, nd, s, 0)
    s.k_policy_count = constant_policy_count(b, nd, s, 0)
    s.k_duration_mth_init = constant_duration_mth_init(b, nd, s, 0)
    s.k_pols_if_init = constant_pols_if_init(b, nd, s, 0)
    s.k_has_surr_charge = constant_has_surr_charge(b, nd, s, 0)
    s.k_wd_first_year = constant_wd_first_year(b, nd, s, 0)
    s.k_wd_pp_mth = constant_wd_pp_mth(b, nd, s, 0)
    s.k_loan_first_year = constant_loan_first_year(b, nd, s, 0)
    s.k_loan_new_pp_ann = constant_loan_new_pp_ann(b, nd, s, 0)
    s.k_mnlp_rate = constant_mnlp_rate(b, nd, s, 0)
    s.k_gsp = constant_gsp(b, nd, s, 0)
    s.k_glp = constant_glp(b, nd, s, 0)
    s.k_maturity_mth = constant_maturity_mth(b, nd, s, 0)
    s.k_t_entry = constant_t_entry(b, nd, s, 0)
    s.k_is_guaranteed_basis = constant_is_guaranteed_basis(b, nd, s, 0)
    s.k_load_prem_rate = constant_load_prem_rate(b, nd, s, 0)
    s.k_guar_rate_mth = constant_guar_rate_mth(b, nd, s, 0)
    s.k_naar_factor = constant_naar_factor(b, nd, s, 0)
    s.k_loan_rate_mth = constant_loan_rate_mth(b, nd, s, 0)
    s.k_coi_schedule = constant_coi_schedule(b, nd, s, 0)
    s.k_nlg_period_years = constant_nlg_period_years(b, nd, s, 0)
    s.k_mnlp_pp_mth = constant_mnlp_pp_mth(b, nd, s, 0)
    s.k_class_factor = constant_class_factor(b, nd, s, 0)
    s.length = lazy_constant_proj_len(b, nd, s, 0)
    if not 0 <= s.length <= horizon:
        s.err |= 32

cdef inline void boundary(Book *b, i64 nd, State *s, i64 tick) noexcept nogil:
    cdef i64 t
    s.done_premium_pp = False
    s.done_corridor_factor = False
    s.done_seg_index_cap = False
    s.done_seg_index_start = False
    s.done_db_pp = False
    s.done_coi_rate_guar = False
    s.done_seg_bal_active_pp = False
    s.done_seg_share_1 = False
    s.done_seg_share_10 = False
    s.done_seg_share_11 = False
    s.done_seg_share_2 = False
    s.done_seg_share_3 = False
    s.done_seg_share_4 = False
    s.done_seg_share_5 = False
    s.done_seg_share_6 = False
    s.done_seg_share_7 = False
    s.done_seg_share_8 = False
    s.done_seg_share_9 = False
    s.done_surr_charge_rate = False
    s.done_lapse_rate_base = False
    s.done_lapse_rate_sc_mult = False
    t = tick - 0
    if 0 <= t < s.length:
        s.v_duration_mth = phase_duration_mth(b, nd, s, t)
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
        s.v_age = phase_age(b, nd, s, t)
    else:
        s.v_age = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_is_active = phase_is_active(b, nd, s, t)
    else:
        s.v_is_active = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_fixed_rate_ann = phase_fixed_rate_ann(b, nd, s, t)
    else:
        s.v_fixed_rate_ann = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_inv_return_mth = phase_inv_return_mth(b, nd, s, t)
        s.r_inv_return_mth[t & 1] = s.v_inv_return_mth
    else:
        s.v_inv_return_mth = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_loan_credit_rate_ann = phase_loan_credit_rate_ann(b, nd, s, t)
    else:
        s.v_loan_credit_rate_ann = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_loan_credit_rate_mth = phase_loan_credit_rate_mth(b, nd, s, t)
        s.r_loan_credit_rate_mth[t & 1] = s.v_loan_credit_rate_mth
    else:
        s.v_loan_credit_rate_mth = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_index_cap_at = phase_index_cap_at(b, nd, s, t)
        s.r_index_cap_at[t & 15] = s.v_index_cap_at
    else:
        s.v_index_cap_at = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_index_level = phase_index_level(b, nd, s, t)
        s.r_index_level[t & 15] = s.v_index_level
    else:
        s.v_index_level = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_prem_persistency = phase_prem_persistency(b, nd, s, t)
    else:
        s.v_prem_persistency = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_gpt_limit = phase_gpt_limit(b, nd, s, t)
    else:
        s.v_gpt_limit = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_prem_to_av_pp = phase_prem_to_av_pp(b, nd, s, t)
        s.r_prem_to_av_pp[t & 1] = s.v_prem_to_av_pp
    else:
        s.v_prem_to_av_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_pols_if_at_BEF_NB = phase_pols_if_at_BEF_NB(b, nd, s, t)
        s.r_pols_if_at_BEF_NB[t & 1] = s.v_pols_if_at_BEF_NB
    else:
        s.v_pols_if_at_BEF_NB = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_pols_new_biz = phase_pols_new_biz(b, nd, s, t)
        s.r_pols_new_biz[t & 1] = s.v_pols_new_biz
    else:
        s.v_pols_new_biz = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_pols_if_at_BEF_DECR = phase_pols_if_at_BEF_DECR(b, nd, s, t)
    else:
        s.v_pols_if_at_BEF_DECR = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_pols_if = phase_pols_if(b, nd, s, t)
    else:
        s.v_pols_if = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_premiums = phase_premiums(b, nd, s, t)
    else:
        s.v_premiums = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_wd_pp = phase_wd_pp(b, nd, s, t)
        s.r_wd_pp[t & 1] = s.v_wd_pp
    else:
        s.v_wd_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_wd_fee_pp = phase_wd_fee_pp(b, nd, s, t)
    else:
        s.v_wd_fee_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_loan_new_pp = phase_loan_new_pp(b, nd, s, t)
        s.r_loan_new_pp[t & 1] = s.v_loan_new_pp
    else:
        s.v_loan_new_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_face_reduction_pp = phase_face_reduction_pp(b, nd, s, t)
    else:
        s.v_face_reduction_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_sum_assured_at = phase_sum_assured_at(b, nd, s, t)
        s.r_sum_assured_at[t & 1] = s.v_sum_assured_at
    else:
        s.v_sum_assured_at = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_units = phase_units(b, nd, s, t)
    else:
        s.v_units = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_return = phase_seg_return(b, nd, s, t)
    else:
        s.v_seg_return = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_credit_rate = phase_seg_credit_rate(b, nd, s, t)
    else:
        s.v_seg_credit_rate = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_index_credit_pp = phase_index_credit_pp(b, nd, s, t)
        s.r_index_credit_pp[t & 1] = s.v_index_credit_pp
    else:
        s.v_index_credit_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_av_pp_at_BEF_PREM = phase_av_pp_at_BEF_PREM(b, nd, s, t)
        s.r_av_pp_at_BEF_PREM[t & 1] = s.v_av_pp_at_BEF_PREM
    else:
        s.v_av_pp_at_BEF_PREM = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_av_pp_at_BEF_CREDIT = phase_av_pp_at_BEF_CREDIT(b, nd, s, t)
    else:
        s.v_av_pp_at_BEF_CREDIT = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_av_pp_at_BEF_WD = phase_av_pp_at_BEF_WD(b, nd, s, t)
    else:
        s.v_av_pp_at_BEF_WD = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_av_pp_at_BEF_FEE = phase_av_pp_at_BEF_FEE(b, nd, s, t)
    else:
        s.v_av_pp_at_BEF_FEE = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_net_amt_at_risk = phase_net_amt_at_risk(b, nd, s, t)
    else:
        s.v_net_amt_at_risk = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_coi_rate = phase_coi_rate(b, nd, s, t)
    else:
        s.v_coi_rate = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_coi_pp = phase_coi_pp(b, nd, s, t)
    else:
        s.v_coi_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_rider_charge_pp = phase_rider_charge_pp(b, nd, s, t)
    else:
        s.v_rider_charge_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_expense_pol_mth_at = phase_expense_pol_mth_at(b, nd, s, t)
    else:
        s.v_expense_pol_mth_at = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_expense_unit_mth_at = phase_expense_unit_mth_at(b, nd, s, t)
    else:
        s.v_expense_unit_mth_at = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_maint_fee_pp = phase_maint_fee_pp(b, nd, s, t)
    else:
        s.v_maint_fee_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_mth_deduction_pp = phase_mth_deduction_pp(b, nd, s, t)
        s.r_mth_deduction_pp[t & 1] = s.v_mth_deduction_pp
    else:
        s.v_mth_deduction_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_draw_pp = phase_draw_pp(b, nd, s, t)
    else:
        s.v_draw_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_roll_pp = phase_seg_roll_pp(b, nd, s, t)
        s.r_seg_roll_pp[t & 1] = s.v_seg_roll_pp
    else:
        s.v_seg_roll_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_fa_pp_at_BEF_PREM = phase_fa_pp_at_BEF_PREM(b, nd, s, t)
        s.r_fa_pp_at_BEF_PREM[t & 1] = s.v_fa_pp_at_BEF_PREM
    else:
        s.v_fa_pp_at_BEF_PREM = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_fa_pp_at_BEF_CREDIT = phase_fa_pp_at_BEF_CREDIT(b, nd, s, t)
    else:
        s.v_fa_pp_at_BEF_CREDIT = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_fa_pp_at_BEF_WD = phase_fa_pp_at_BEF_WD(b, nd, s, t)
    else:
        s.v_fa_pp_at_BEF_WD = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_draw_from_seg_pp = phase_draw_from_seg_pp(b, nd, s, t)
    else:
        s.v_draw_from_seg_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_draw_from_fa_pp = phase_draw_from_fa_pp(b, nd, s, t)
        s.r_draw_from_fa_pp[t & 1] = s.v_draw_from_fa_pp
    else:
        s.v_draw_from_fa_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_fa_pp_at_BEF_FEE = phase_fa_pp_at_BEF_FEE(b, nd, s, t)
    else:
        s.v_fa_pp_at_BEF_FEE = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_mth_deduction_from_seg_pp = phase_mth_deduction_from_seg_pp(b, nd, s, t)
    else:
        s.v_mth_deduction_from_seg_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_mth_deduction_from_fa_pp = phase_mth_deduction_from_fa_pp(b, nd, s, t)
        s.r_mth_deduction_from_fa_pp[t & 1] = s.v_mth_deduction_from_fa_pp
    else:
        s.v_mth_deduction_from_fa_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_pp_1 = phase_seg_wd_pp_1(b, nd, s, t)
    else:
        s.v_seg_wd_pp_1 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_pp_10 = phase_seg_wd_pp_10(b, nd, s, t)
    else:
        s.v_seg_wd_pp_10 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_pp_11 = phase_seg_wd_pp_11(b, nd, s, t)
    else:
        s.v_seg_wd_pp_11 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_pp_2 = phase_seg_wd_pp_2(b, nd, s, t)
    else:
        s.v_seg_wd_pp_2 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_pp_3 = phase_seg_wd_pp_3(b, nd, s, t)
    else:
        s.v_seg_wd_pp_3 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_pp_4 = phase_seg_wd_pp_4(b, nd, s, t)
    else:
        s.v_seg_wd_pp_4 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_pp_5 = phase_seg_wd_pp_5(b, nd, s, t)
    else:
        s.v_seg_wd_pp_5 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_pp_6 = phase_seg_wd_pp_6(b, nd, s, t)
    else:
        s.v_seg_wd_pp_6 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_pp_7 = phase_seg_wd_pp_7(b, nd, s, t)
    else:
        s.v_seg_wd_pp_7 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_pp_8 = phase_seg_wd_pp_8(b, nd, s, t)
    else:
        s.v_seg_wd_pp_8 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_pp_9 = phase_seg_wd_pp_9(b, nd, s, t)
    else:
        s.v_seg_wd_pp_9 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_pp_1 = phase_seg_ded_pp_1(b, nd, s, t)
    else:
        s.v_seg_ded_pp_1 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_pp_10 = phase_seg_ded_pp_10(b, nd, s, t)
    else:
        s.v_seg_ded_pp_10 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_pp_11 = phase_seg_ded_pp_11(b, nd, s, t)
    else:
        s.v_seg_ded_pp_11 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_pp_2 = phase_seg_ded_pp_2(b, nd, s, t)
    else:
        s.v_seg_ded_pp_2 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_pp_3 = phase_seg_ded_pp_3(b, nd, s, t)
    else:
        s.v_seg_ded_pp_3 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_pp_4 = phase_seg_ded_pp_4(b, nd, s, t)
    else:
        s.v_seg_ded_pp_4 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_pp_5 = phase_seg_ded_pp_5(b, nd, s, t)
    else:
        s.v_seg_ded_pp_5 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_pp_6 = phase_seg_ded_pp_6(b, nd, s, t)
    else:
        s.v_seg_ded_pp_6 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_pp_7 = phase_seg_ded_pp_7(b, nd, s, t)
    else:
        s.v_seg_ded_pp_7 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_pp_8 = phase_seg_ded_pp_8(b, nd, s, t)
    else:
        s.v_seg_ded_pp_8 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_pp_9 = phase_seg_ded_pp_9(b, nd, s, t)
    else:
        s.v_seg_ded_pp_9 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_fa_pp_at_BEF_SWEEP = phase_fa_pp_at_BEF_SWEEP(b, nd, s, t)
    else:
        s.v_fa_pp_at_BEF_SWEEP = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_sweep_pp = phase_sweep_pp(b, nd, s, t)
        s.r_sweep_pp[t & 15] = s.v_sweep_pp
    else:
        s.v_sweep_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_bal_pp_0 = phase_seg_bal_pp_0(b, nd, s, t)
        s.r_seg_bal_pp_0[t & 1] = s.v_seg_bal_pp_0
    else:
        s.v_seg_bal_pp_0 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_bal_pp_1 = phase_seg_bal_pp_1(b, nd, s, t)
        s.r_seg_bal_pp_1[t & 1] = s.v_seg_bal_pp_1
    else:
        s.v_seg_bal_pp_1 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_bal_pp_10 = phase_seg_bal_pp_10(b, nd, s, t)
        s.r_seg_bal_pp_10[t & 1] = s.v_seg_bal_pp_10
    else:
        s.v_seg_bal_pp_10 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_bal_pp_11 = phase_seg_bal_pp_11(b, nd, s, t)
        s.r_seg_bal_pp_11[t & 1] = s.v_seg_bal_pp_11
    else:
        s.v_seg_bal_pp_11 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_bal_pp_2 = phase_seg_bal_pp_2(b, nd, s, t)
        s.r_seg_bal_pp_2[t & 1] = s.v_seg_bal_pp_2
    else:
        s.v_seg_bal_pp_2 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_bal_pp_3 = phase_seg_bal_pp_3(b, nd, s, t)
        s.r_seg_bal_pp_3[t & 1] = s.v_seg_bal_pp_3
    else:
        s.v_seg_bal_pp_3 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_bal_pp_4 = phase_seg_bal_pp_4(b, nd, s, t)
        s.r_seg_bal_pp_4[t & 1] = s.v_seg_bal_pp_4
    else:
        s.v_seg_bal_pp_4 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_bal_pp_5 = phase_seg_bal_pp_5(b, nd, s, t)
        s.r_seg_bal_pp_5[t & 1] = s.v_seg_bal_pp_5
    else:
        s.v_seg_bal_pp_5 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_bal_pp_6 = phase_seg_bal_pp_6(b, nd, s, t)
        s.r_seg_bal_pp_6[t & 1] = s.v_seg_bal_pp_6
    else:
        s.v_seg_bal_pp_6 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_bal_pp_7 = phase_seg_bal_pp_7(b, nd, s, t)
        s.r_seg_bal_pp_7[t & 1] = s.v_seg_bal_pp_7
    else:
        s.v_seg_bal_pp_7 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_bal_pp_8 = phase_seg_bal_pp_8(b, nd, s, t)
        s.r_seg_bal_pp_8[t & 1] = s.v_seg_bal_pp_8
    else:
        s.v_seg_bal_pp_8 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_bal_pp_9 = phase_seg_bal_pp_9(b, nd, s, t)
        s.r_seg_bal_pp_9[t & 1] = s.v_seg_bal_pp_9
    else:
        s.v_seg_bal_pp_9 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_cum_pp_0 = phase_seg_ded_cum_pp_0(b, nd, s, t)
        s.r_seg_ded_cum_pp_0[t & 1] = s.v_seg_ded_cum_pp_0
    else:
        s.v_seg_ded_cum_pp_0 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_cum_pp_1 = phase_seg_ded_cum_pp_1(b, nd, s, t)
        s.r_seg_ded_cum_pp_1[t & 1] = s.v_seg_ded_cum_pp_1
    else:
        s.v_seg_ded_cum_pp_1 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_cum_pp_10 = phase_seg_ded_cum_pp_10(b, nd, s, t)
        s.r_seg_ded_cum_pp_10[t & 1] = s.v_seg_ded_cum_pp_10
    else:
        s.v_seg_ded_cum_pp_10 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_cum_pp_11 = phase_seg_ded_cum_pp_11(b, nd, s, t)
        s.r_seg_ded_cum_pp_11[t & 1] = s.v_seg_ded_cum_pp_11
    else:
        s.v_seg_ded_cum_pp_11 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_cum_pp_2 = phase_seg_ded_cum_pp_2(b, nd, s, t)
        s.r_seg_ded_cum_pp_2[t & 1] = s.v_seg_ded_cum_pp_2
    else:
        s.v_seg_ded_cum_pp_2 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_cum_pp_3 = phase_seg_ded_cum_pp_3(b, nd, s, t)
        s.r_seg_ded_cum_pp_3[t & 1] = s.v_seg_ded_cum_pp_3
    else:
        s.v_seg_ded_cum_pp_3 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_cum_pp_4 = phase_seg_ded_cum_pp_4(b, nd, s, t)
        s.r_seg_ded_cum_pp_4[t & 1] = s.v_seg_ded_cum_pp_4
    else:
        s.v_seg_ded_cum_pp_4 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_cum_pp_5 = phase_seg_ded_cum_pp_5(b, nd, s, t)
        s.r_seg_ded_cum_pp_5[t & 1] = s.v_seg_ded_cum_pp_5
    else:
        s.v_seg_ded_cum_pp_5 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_cum_pp_6 = phase_seg_ded_cum_pp_6(b, nd, s, t)
        s.r_seg_ded_cum_pp_6[t & 1] = s.v_seg_ded_cum_pp_6
    else:
        s.v_seg_ded_cum_pp_6 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_cum_pp_7 = phase_seg_ded_cum_pp_7(b, nd, s, t)
        s.r_seg_ded_cum_pp_7[t & 1] = s.v_seg_ded_cum_pp_7
    else:
        s.v_seg_ded_cum_pp_7 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_cum_pp_8 = phase_seg_ded_cum_pp_8(b, nd, s, t)
        s.r_seg_ded_cum_pp_8[t & 1] = s.v_seg_ded_cum_pp_8
    else:
        s.v_seg_ded_cum_pp_8 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_ded_cum_pp_9 = phase_seg_ded_cum_pp_9(b, nd, s, t)
        s.r_seg_ded_cum_pp_9[t & 1] = s.v_seg_ded_cum_pp_9
    else:
        s.v_seg_ded_cum_pp_9 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_cum_pp_0 = phase_seg_wd_cum_pp_0(b, nd, s, t)
        s.r_seg_wd_cum_pp_0[t & 1] = s.v_seg_wd_cum_pp_0
    else:
        s.v_seg_wd_cum_pp_0 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_cum_pp_1 = phase_seg_wd_cum_pp_1(b, nd, s, t)
        s.r_seg_wd_cum_pp_1[t & 1] = s.v_seg_wd_cum_pp_1
    else:
        s.v_seg_wd_cum_pp_1 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_cum_pp_10 = phase_seg_wd_cum_pp_10(b, nd, s, t)
        s.r_seg_wd_cum_pp_10[t & 1] = s.v_seg_wd_cum_pp_10
    else:
        s.v_seg_wd_cum_pp_10 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_cum_pp_11 = phase_seg_wd_cum_pp_11(b, nd, s, t)
        s.r_seg_wd_cum_pp_11[t & 1] = s.v_seg_wd_cum_pp_11
    else:
        s.v_seg_wd_cum_pp_11 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_cum_pp_2 = phase_seg_wd_cum_pp_2(b, nd, s, t)
        s.r_seg_wd_cum_pp_2[t & 1] = s.v_seg_wd_cum_pp_2
    else:
        s.v_seg_wd_cum_pp_2 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_cum_pp_3 = phase_seg_wd_cum_pp_3(b, nd, s, t)
        s.r_seg_wd_cum_pp_3[t & 1] = s.v_seg_wd_cum_pp_3
    else:
        s.v_seg_wd_cum_pp_3 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_cum_pp_4 = phase_seg_wd_cum_pp_4(b, nd, s, t)
        s.r_seg_wd_cum_pp_4[t & 1] = s.v_seg_wd_cum_pp_4
    else:
        s.v_seg_wd_cum_pp_4 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_cum_pp_5 = phase_seg_wd_cum_pp_5(b, nd, s, t)
        s.r_seg_wd_cum_pp_5[t & 1] = s.v_seg_wd_cum_pp_5
    else:
        s.v_seg_wd_cum_pp_5 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_cum_pp_6 = phase_seg_wd_cum_pp_6(b, nd, s, t)
        s.r_seg_wd_cum_pp_6[t & 1] = s.v_seg_wd_cum_pp_6
    else:
        s.v_seg_wd_cum_pp_6 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_cum_pp_7 = phase_seg_wd_cum_pp_7(b, nd, s, t)
        s.r_seg_wd_cum_pp_7[t & 1] = s.v_seg_wd_cum_pp_7
    else:
        s.v_seg_wd_cum_pp_7 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_cum_pp_8 = phase_seg_wd_cum_pp_8(b, nd, s, t)
        s.r_seg_wd_cum_pp_8[t & 1] = s.v_seg_wd_cum_pp_8
    else:
        s.v_seg_wd_cum_pp_8 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_seg_wd_cum_pp_9 = phase_seg_wd_cum_pp_9(b, nd, s, t)
        s.r_seg_wd_cum_pp_9[t & 1] = s.v_seg_wd_cum_pp_9
    else:
        s.v_seg_wd_cum_pp_9 = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_fa_pp_at_BEF_INV = phase_fa_pp_at_BEF_INV(b, nd, s, t)
    else:
        s.v_fa_pp_at_BEF_INV = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_lca_pp_at_BEF_PREM = phase_lca_pp_at_BEF_PREM(b, nd, s, t)
        s.r_lca_pp_at_BEF_PREM[t & 1] = s.v_lca_pp_at_BEF_PREM
    else:
        s.v_lca_pp_at_BEF_PREM = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_lca_pp_at_BEF_INV = phase_lca_pp_at_BEF_INV(b, nd, s, t)
    else:
        s.v_lca_pp_at_BEF_INV = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_loan_bal_pp = phase_loan_bal_pp(b, nd, s, t)
        s.r_loan_bal_pp[t & 1] = s.v_loan_bal_pp
    else:
        s.v_loan_bal_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_inv_income_pp = phase_inv_income_pp(b, nd, s, t)
        s.r_inv_income_pp[t & 1] = s.v_inv_income_pp
    else:
        s.v_inv_income_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_av_pp_at_BEF_INV = phase_av_pp_at_BEF_INV(b, nd, s, t)
    else:
        s.v_av_pp_at_BEF_INV = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_av_pp = phase_av_pp(b, nd, s, t)
    else:
        s.v_av_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_surr_charge_pp = phase_surr_charge_pp(b, nd, s, t)
    else:
        s.v_surr_charge_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_csv_pp = phase_csv_pp(b, nd, s, t)
    else:
        s.v_csv_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_ncsv_pp = phase_ncsv_pp(b, nd, s, t)
    else:
        s.v_ncsv_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_cum_prem_pp = phase_cum_prem_pp(b, nd, s, t)
        s.r_cum_prem_pp[t & 1] = s.v_cum_prem_pp
    else:
        s.v_cum_prem_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_cum_prem_net_pp = phase_cum_prem_net_pp(b, nd, s, t)
        s.r_cum_prem_net_pp[t & 1] = s.v_cum_prem_net_pp
    else:
        s.v_cum_prem_net_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_cum_mnlp_pp = phase_cum_mnlp_pp(b, nd, s, t)
    else:
        s.v_cum_mnlp_pp = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_nlg_test_ok = phase_nlg_test_ok(b, nd, s, t)
    else:
        s.v_nlg_test_ok = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_nlg_in_effect = phase_nlg_in_effect(b, nd, s, t)
    else:
        s.v_nlg_in_effect = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_nlg_expiry_shock = phase_nlg_expiry_shock(b, nd, s, t)
    else:
        s.v_nlg_expiry_shock = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_mort_rate = phase_mort_rate(b, nd, s, t)
    else:
        s.v_mort_rate = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_mort_rate_mth = phase_mort_rate_mth(b, nd, s, t)
        s.r_mort_rate_mth[t & 1] = s.v_mort_rate_mth
    else:
        s.v_mort_rate_mth = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_cred_rate_ann = phase_cred_rate_ann(b, nd, s, t)
    else:
        s.v_cred_rate_ann = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_comp_rate_ann = phase_comp_rate_ann(b, nd, s, t)
    else:
        s.v_comp_rate_ann = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_lapse_rate_dyn_mult = phase_lapse_rate_dyn_mult(b, nd, s, t)
    else:
        s.v_lapse_rate_dyn_mult = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_lapse_rate = phase_lapse_rate(b, nd, s, t)
    else:
        s.v_lapse_rate = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_lapse_rate_mth = phase_lapse_rate_mth(b, nd, s, t)
        s.r_lapse_rate_mth[t & 1] = s.v_lapse_rate_mth
    else:
        s.v_lapse_rate_mth = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_pols_death = phase_pols_death(b, nd, s, t)
    else:
        s.v_pols_death = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_pols_lapse = phase_pols_lapse(b, nd, s, t)
    else:
        s.v_pols_lapse = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_claim_pp_DEATH = phase_claim_pp_DEATH(b, nd, s, t)
    else:
        s.v_claim_pp_DEATH = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_claim_pp_LAPSE = phase_claim_pp_LAPSE(b, nd, s, t)
    else:
        s.v_claim_pp_LAPSE = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_claim_pp_WITHDRAWAL = phase_claim_pp_WITHDRAWAL(b, nd, s, t)
    else:
        s.v_claim_pp_WITHDRAWAL = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_claims_death = phase_claims_death(b, nd, s, t)
    else:
        s.v_claims_death = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_claims_lapse = phase_claims_lapse(b, nd, s, t)
    else:
        s.v_claims_lapse = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_claims = phase_claims(b, nd, s, t)
    else:
        s.v_claims = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_withdrawals = phase_withdrawals(b, nd, s, t)
    else:
        s.v_withdrawals = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_net_loan_cf = phase_net_loan_cf(b, nd, s, t)
    else:
        s.v_net_loan_cf = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_inflation_factor = phase_inflation_factor(b, nd, s, t)
    else:
        s.v_inflation_factor = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_expenses = phase_expenses(b, nd, s, t)
    else:
        s.v_expenses = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_premium_taxes = phase_premium_taxes(b, nd, s, t)
    else:
        s.v_premium_taxes = 0
    t = tick - 0
    if 0 <= t < s.length:
        s.v_net_cf = phase_net_cf(b, nd, s, t)
    else:
        s.v_net_cf = 0


cdef inline void report_boundary(State *s, i64 tick, i64 horizon, double *out) noexcept nogil:
    if 0 <= tick - 0 < s.length:
        out[0 * horizon + tick - 0] += s.v_pols_if
    if 0 <= tick - 0 < s.length:
        out[1 * horizon + tick - 0] += s.v_premiums
    if 0 <= tick - 0 < s.length:
        out[2 * horizon + tick - 0] += s.v_claims_death
    if 0 <= tick - 0 < s.length:
        out[3 * horizon + tick - 0] += s.v_claims_lapse
    if 0 <= tick - 0 < s.length:
        out[4 * horizon + tick - 0] += s.v_withdrawals
    if 0 <= tick - 0 < s.length:
        out[5 * horizon + tick - 0] += s.v_expenses
    if 0 <= tick - 0 < s.length:
        out[6 * horizon + tick - 0] += s.v_premium_taxes
    if 0 <= tick - 0 < s.length:
        out[7 * horizon + tick - 0] += s.v_net_loan_cf
    if 0 <= tick - 0 < s.length:
        out[8 * horizon + tick - 0] += s.v_net_cf

cdef inline void decisions_boundary(State *s, i64 tick, i64 horizon, i64 *out) noexcept nogil:
    if 0 <= tick - 0 < s.length:
        out[0 * horizon + tick - 0] = s.v_duration_mth
    if 0 <= tick - 0 < s.length:
        out[1 * horizon + tick - 0] = s.v_duration
    if 0 <= tick - 0 < s.length:
        out[2 * horizon + tick - 0] = s.v_policy_year
    if 0 <= tick - 0 < s.length:
        out[3 * horizon + tick - 0] = s.v_age
    if 0 <= tick - 0 < s.length:
        out[4 * horizon + tick - 0] = s.v_is_active
    if 0 <= tick - 0 < s.length:
        out[5 * horizon + tick - 0] = s.v_nlg_test_ok
    if 0 <= tick - 0 < s.length:
        out[6 * horizon + tick - 0] = s.v_nlg_in_effect
    if 0 <= tick - 0 < s.length:
        out[7 * horizon + tick - 0] = s.v_nlg_expiry_shock

cdef void project(Book *b, State *s, i64 nd, i64 horizon, double *out,
                  i64 *decisions) noexcept nogil:
    cdef i64 tick
    initialize(b, nd, s, horizon)
    if s.err:
        return
    for tick in range(s.length + 0):
        boundary(b, nd, s, tick)
        report_boundary(s, tick, horizon, out)
        if decisions != NULL:
            decisions_boundary(s, tick, horizon, decisions)

ctypedef void (*ProjectionFn)(Book *, State *, i64, i64, double *, i64 *) noexcept nogil
cdef volatile ProjectionFn run_projection = project

QUANTITIES = ('pols_if', 'premiums', 'claims_death', 'claims_lapse', 'withdrawals', 'expenses', 'premium_taxes', 'net_loan_cf', 'net_cf')
DECISIONS = ('duration_mth', 'duration', 'policy_year', 'age', 'is_active', 'nlg_test_ok', 'nlg_in_effect', 'nlg_expiry_shock')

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
        if self.space.BEF_MAT != 2:
            raise ValueError("Scheduled reference BEF_MAT has changed")
        if self.space.BEF_PREM != 3:
            raise ValueError("Scheduled reference BEF_PREM has changed")
        if self.space.BEF_CREDIT != 4:
            raise ValueError("Scheduled reference BEF_CREDIT has changed")
        if self.space.BEF_WD != 5:
            raise ValueError("Scheduled reference BEF_WD has changed")
        if self.space.BEF_FEE != 6:
            raise ValueError("Scheduled reference BEF_FEE has changed")
        if self.space.BEF_SWEEP != 7:
            raise ValueError("Scheduled reference BEF_SWEEP has changed")
        if self.space.BEF_INV != 8:
            raise ValueError("Scheduled reference BEF_INV has changed")
        if self.space.EOM != 9:
            raise ValueError("Scheduled reference EOM has changed")
        if self.space.DEATH != 0:
            raise ValueError("Scheduled reference DEATH has changed")
        if self.space.LAPSE != 1:
            raise ValueError("Scheduled reference LAPSE has changed")
        if self.space.MATURITY != 2:
            raise ValueError("Scheduled reference MATURITY has changed")
        if self.space.WITHDRAWAL != 3:
            raise ValueError("Scheduled reference WITHDRAWAL has changed")
        if self.space.CURRENT != 0:
            raise ValueError("Scheduled reference CURRENT has changed")
        if self.space.GUARANTEED != 1:
            raise ValueError("Scheduled reference GUARANTEED has changed")
        if self.space.REMAINING != 0:
            raise ValueError("Scheduled reference REMAINING has changed")
        if self.space.ADJ_BEGIN != 1:
            raise ValueError("Scheduled reference ADJ_BEGIN has changed")
        if self.space.issue_age_min != 0:
            raise ValueError("Scheduled reference issue_age_min has changed")
        if self.space.issue_age_max != 85:
            raise ValueError("Scheduled reference issue_age_max has changed")
        if self.space.basis != 0:
            raise ValueError("Scheduled reference basis has changed")
        if self.space.maturity_age != 121:
            raise ValueError("Scheduled reference maturity_age has changed")
        if self.space.omega_age != 120:
            raise ValueError("Scheduled reference omega_age has changed")
        if self.space.charges_cease_age != 121:
            raise ValueError("Scheduled reference charges_cease_age has changed")
        if float(self.space.guar_rate_ann).hex() != '0x1.47ae147ae147bp-7':
            raise ValueError("Scheduled reference guar_rate_ann has changed")
        if float(self.space.fixed_rate_curr).hex() != '0x1.70a3d70a3d70ap-5':
            raise ValueError("Scheduled reference fixed_rate_curr has changed")
        if float(self.space.index_cap_curr).hex() != '0x1.999999999999ap-4':
            raise ValueError("Scheduled reference index_cap_curr has changed")
        if float(self.space.index_cap_guar).hex() != '0x1.47ae147ae147bp-6':
            raise ValueError("Scheduled reference index_cap_guar has changed")
        if float(self.space.index_par).hex() != '0x1.0000000000000p+0':
            raise ValueError("Scheduled reference index_par has changed")
        if float(self.space.index_floor).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference index_floor has changed")
        if float(self.space.index_return_ann).hex() != '0x1.0624dd2f1a9fcp-4':
            raise ValueError("Scheduled reference index_return_ann has changed")
        if float(self.space.index_level_init).hex() != '0x1.1940000000000p+12':
            raise ValueError("Scheduled reference index_level_init has changed")
        if self.space.seg_term_mth != 12:
            raise ValueError("Scheduled reference seg_term_mth has changed")
        if self.space.seg_credit_base_conv != 0:
            raise ValueError("Scheduled reference seg_credit_base_conv has changed")
        if float(self.space.load_prem_rate_guar).hex() != '0x1.47ae147ae147bp-4':
            raise ValueError("Scheduled reference load_prem_rate_guar has changed")
        if float(self.space.expense_pol_mth).hex() != '0x1.4000000000000p+3':
            raise ValueError("Scheduled reference expense_pol_mth has changed")
        if float(self.space.expense_pol_mth_guar).hex() != '0x1.e000000000000p+3':
            raise ValueError("Scheduled reference expense_pol_mth_guar has changed")
        if float(self.space.expense_unit_mth_1).hex() != '0x1.3333333333333p-2':
            raise ValueError("Scheduled reference expense_unit_mth_1 has changed")
        if float(self.space.expense_unit_mth_2).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference expense_unit_mth_2 has changed")
        if float(self.space.expense_unit_mth_guar).hex() != '0x1.999999999999ap-2':
            raise ValueError("Scheduled reference expense_unit_mth_guar has changed")
        if self.space.expense_unit_step_year != 10:
            raise ValueError("Scheduled reference expense_unit_step_year has changed")
        if float(self.space.coi_curr_factor).hex() != '0x1.4cccccccccccdp-1':
            raise ValueError("Scheduled reference coi_curr_factor has changed")
        if float(self.space.loan_rate_ann).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference loan_rate_ann has changed")
        if float(self.space.loan_credit_rate_ann_1).hex() != '0x1.47ae147ae147bp-6':
            raise ValueError("Scheduled reference loan_credit_rate_ann_1 has changed")
        if float(self.space.loan_credit_rate_ann_2).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference loan_credit_rate_ann_2 has changed")
        if self.space.loan_credit_step_year != 10:
            raise ValueError("Scheduled reference loan_credit_step_year has changed")
        if float(self.space.wd_fee).hex() != '0x1.9000000000000p+4':
            raise ValueError("Scheduled reference wd_fee has changed")
        if float(self.space.prem_persistency_rate).hex() != '0x1.f5c28f5c28f5cp-1':
            raise ValueError("Scheduled reference prem_persistency_rate has changed")
        if float(self.space.mort_ae_factor).hex() != '0x1.0000000000000p+0':
            raise ValueError("Scheduled reference mort_ae_factor has changed")
        if float(self.space.lapse_shock_mult).hex() != '0x1.0000000000000p+1':
            raise ValueError("Scheduled reference lapse_shock_mult has changed")
        if float(self.space.lapse_dyn_slope).hex() != '0x1.8000000000000p+1':
            raise ValueError("Scheduled reference lapse_dyn_slope has changed")
        if float(self.space.lapse_dyn_cap).hex() != '0x1.0000000000000p+1':
            raise ValueError("Scheduled reference lapse_dyn_cap has changed")
        if float(self.space.lapse_dyn_floor).hex() != '0x1.0000000000000p-1':
            raise ValueError("Scheduled reference lapse_dyn_floor has changed")
        if float(self.space.lapse_rate_cap).hex() != '0x1.0000000000000p+0':
            raise ValueError("Scheduled reference lapse_rate_cap has changed")
        if float(self.space.nlg_shock_lapse).hex() != '0x1.0000000000000p-2':
            raise ValueError("Scheduled reference nlg_shock_lapse has changed")
        if float(self.space.expense_acq).hex() != '0x1.2c00000000000p+7':
            raise ValueError("Scheduled reference expense_acq has changed")
        if float(self.space.expense_maint).hex() != '0x1.2c00000000000p+6':
            raise ValueError("Scheduled reference expense_maint has changed")
        if float(self.space.inflation_rate).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference inflation_rate has changed")
        if float(self.space.premium_tax_rate).hex() != '0x1.47ae147ae147bp-6':
            raise ValueError("Scheduled reference premium_tax_rate has changed")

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
        array = np.require(self.data.av_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for av_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_av_pp_init = <const double *>&storage[0]
        array = np.require(self.data.class_factor(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for class_factor")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_class_factor = <const double *>&storage[0]
        array = np.require(self.data.coi_rate_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2, 77):
            raise ValueError("Invalid table shape for coi_rate_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_coi_rate_array = <const double *>&storage[0]
        array = np.require(self.data.coi_rate_last_years(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2,):
            raise ValueError("Invalid table shape for coi_rate_last_years")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_coi_rate_last_years = <const i64 *>&storage[0]
        array = np.require(self.data.coi_schedule(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for coi_schedule")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_coi_schedule = <const i64 *>&storage[0]
        self.book.v_corridor_age_first = self.data.corridor_age_first()
        self.book.v_corridor_age_last = self.data.corridor_age_last()
        array = np.require(self.data.corridor_factor_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (122,):
            raise ValueError("Invalid table shape for corridor_factor_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_corridor_factor_array = <const double *>&storage[0]
        array = np.require(self.data.cum_prem_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for cum_prem_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cum_prem_init = <const double *>&storage[0]
        array = np.require(self.data.cum_prem_net_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for cum_prem_net_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cum_prem_net_init = <const double *>&storage[0]
        array = np.require(self.data.duration_mth(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for duration_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_duration_mth = <const i64 *>&storage[0]
        array = np.require(self.data.fa_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for fa_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_fa_pp_init = <const double *>&storage[0]
        array = np.require(self.data.glp(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for glp")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_glp = <const double *>&storage[0]
        array = np.require(self.data.gsp(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for gsp")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_gsp = <const double *>&storage[0]
        array = np.require(self.data.has_surr_charge(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for has_surr_charge")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_has_surr_charge = <const i64 *>&storage[0]
        array = np.require(self.data.has_surr_charge_schedule(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for has_surr_charge_schedule")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_has_surr_charge_schedule = <const i64 *>&storage[0]
        array = np.require(self.data.index_alloc_rate(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for index_alloc_rate")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_index_alloc_rate = <const double *>&storage[0]
        array = np.require(self.data.inforce_segment_count(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for inforce_segment_count")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_inforce_segment_count = <const i64 *>&storage[0]
        array = np.require(self.data.inforce_segment_last(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for inforce_segment_last")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_inforce_segment_last = <const i64 *>&storage[0]
        array = np.require(self.data.is_annual_premium(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_annual_premium")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_annual_premium = <const i64 *>&storage[0]
        array = np.require(self.data.is_db_option_a(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_db_option_a")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_db_option_a = <const i64 *>&storage[0]
        array = np.require(self.data.is_db_option_b(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_db_option_b")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_db_option_b = <const i64 *>&storage[0]
        array = np.require(self.data.is_gpt(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_gpt")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_gpt = <const i64 *>&storage[0]
        array = np.require(self.data.is_level_premium(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_level_premium")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_level_premium = <const i64 *>&storage[0]
        array = np.require(self.data.is_monthly_premium(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_monthly_premium")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_monthly_premium = <const i64 *>&storage[0]
        array = np.require(self.data.is_single_premium(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_single_premium")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_single_premium = <const i64 *>&storage[0]
        array = np.require(self.data.is_target_premium(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_target_premium")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_target_premium = <const i64 *>&storage[0]
        self.book.v_lapse_last_year = self.data.lapse_last_year()
        array = np.require(self.data.lapse_rate_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (12,):
            raise ValueError("Invalid table shape for lapse_rate_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_lapse_rate_array = <const double *>&storage[0]
        array = np.require(self.data.lca_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for lca_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_lca_pp_init = <const double *>&storage[0]
        array = np.require(self.data.load_prem_rate(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for load_prem_rate")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_load_prem_rate = <const double *>&storage[0]
        array = np.require(self.data.loan_bal_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for loan_bal_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_loan_bal_init = <const double *>&storage[0]
        array = np.require(self.data.loan_first_year(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for loan_first_year")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_loan_first_year = <const i64 *>&storage[0]
        array = np.require(self.data.loan_new_pp_ann(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for loan_new_pp_ann")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_loan_new_pp_ann = <const double *>&storage[0]
        array = np.require(self.data.mnlp_rate(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for mnlp_rate")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mnlp_rate = <const double *>&storage[0]
        self.book.v_mort_age_first = self.data.mort_age_first()
        self.book.v_mort_age_last = self.data.mort_age_last()
        array = np.require(self.data.mort_table_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (121,):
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
        array = np.require(self.data.premium_pp_ann(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for premium_pp_ann")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium_pp_ann = <const double *>&storage[0]
        array = np.require(self.data.seg_bal_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, 13, ):
            raise ValueError("Invalid table shape for seg_bal_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_seg_bal_pp_init = <const double *>&storage[0]
        array = np.require(self.data.seg_ded_cum_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, 13, ):
            raise ValueError("Invalid table shape for seg_ded_cum_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_seg_ded_cum_pp_init = <const double *>&storage[0]
        array = np.require(self.data.seg_index_cap_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, 13, ):
            raise ValueError("Invalid table shape for seg_index_cap_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_seg_index_cap_init = <const double *>&storage[0]
        array = np.require(self.data.seg_index_start_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, 13, ):
            raise ValueError("Invalid table shape for seg_index_start_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_seg_index_start_init = <const double *>&storage[0]
        array = np.require(self.data.seg_wd_cum_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, 13, ):
            raise ValueError("Invalid table shape for seg_wd_cum_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_seg_wd_cum_pp_init = <const double *>&storage[0]
        array = np.require(self.data.sum_assured(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for sum_assured")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_sum_assured = <const double *>&storage[0]
        array = np.require(self.data.sum_assured_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for sum_assured_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_sum_assured_init = <const double *>&storage[0]
        array = np.require(self.data.surr_charge_rate_max(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for surr_charge_rate_max")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_surr_charge_rate_max = <const double *>&storage[0]
        array = np.require(self.data.surr_charge_runoff_years(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for surr_charge_runoff_years")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_surr_charge_runoff_years = <const double *>&storage[0]
        array = np.require(self.data.wd_first_year(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for wd_first_year")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wd_first_year = <const i64 *>&storage[0]
        array = np.require(self.data.wd_pp(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for wd_pp")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wd_pp = <const double *>&storage[0]
        self.ready = True

    def totals(self, i64 count):
        cdef State state
        cdef i64 item
        self.check_ready()
        if count < 0:
            raise ValueError("Negative policy count")
        out = np.zeros((9, 937), dtype=np.float64)
        cdef double[:, ::1] view = out
        for item in range(count):
            run_projection(&self.book, &state, item % self.book.nrows, 937, &view[0, 0], NULL)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        return out

    def shipped(self, bint include_decisions=False):
        cdef State state
        cdef i64 item
        cdef i64 *trace = NULL
        cdef i64[:, :, ::1] discrete
        self.check_ready()
        out = np.zeros((self.book.nrows, 9, 937), dtype=np.float64)
        cdef double[:, :, ::1] view = out
        if include_decisions:
            decisions = np.zeros((self.book.nrows, 8, 937), dtype=np.int64)
            discrete = decisions
        for item in range(self.book.nrows):
            if include_decisions and 8:
                trace = &discrete[item, 0, 0]
            run_projection(&self.book, &state, item, 937, &view[item, 0, 0], trace)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        if include_decisions:
            return out, decisions
        return out
