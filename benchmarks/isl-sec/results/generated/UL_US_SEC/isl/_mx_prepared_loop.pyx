# cython: language_level=3, cdivision=True, boundscheck=False, wraparound=False
# distutils: language = c++
import numpy as np
from UL_US_SEC_nomx_cy._mx_classes cimport _c_Projection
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
    const i64 * v_duration_mth
    const double * v_glp
    const double * v_gsp
    const i64 * v_has_surr_charge
    const i64 * v_has_surr_charge_schedule
    const i64 * v_is_db_option_a
    const i64 * v_is_db_option_b
    const i64 * v_is_gpt
    const i64 * v_is_level_premium
    const i64 * v_is_single_premium
    const i64 * v_is_target_premium
    i64 v_lapse_last_year
    const double * v_lapse_rate_array
    const double * v_load_prem_rate
    const double * v_loan_bal_init
    i64 v_mort_age_first
    i64 v_mort_age_last
    const double * v_mort_table_array
    const i64 * v_point_id
    const double * v_policy_count
    const double * v_prem_persistency_array
    i64 v_prem_persistency_last_year
    const double * v_premium_pp_ann
    const double * v_sum_assured
    const double * v_sum_assured_init
    const double * v_surr_charge_rate_max
    const double * v_surr_charge_runoff_years
    const double * v_wd_pp
    const double * v_wd_used_year_init

cdef struct State:
    i64 length, err, cell_error
    double k_sum_assured
    i64 k_point_id
    double k_policy_count
    i64 k_duration_mth_init
    double k_pols_if_init
    i64 k_age_at_entry
    i64 k_omega_mth
    i64 k_proj_len
    bint ready_proj_len
    i64 k_t_entry
    double k_guar_rate_mth
    double k_naar_factor
    double k_wd_pp_mth
    double k_cum_prem_init
    bint k_has_surr_charge
    double k_surr_charge_runoff_years
    bint ready_surr_charge_runoff_years
    i64 k_lapse_shock_year
    bint ready_lapse_shock_year
    bint k_is_level_premium
    double k_class_factor
    double k_load_prem_rate
    double k_gsp
    double k_loan_rate_mth
    bint k_is_gpt
    double k_wd_used_year_init
    bint k_is_db_option_a
    bint k_is_db_option_b
    double k_premium_pp_ann
    i64 k_coi_schedule
    double k_av_pp_init
    double k_loan_bal_init
    double k_glp
    double k_surr_charge_rate_max
    bint ready_surr_charge_rate_max
    double k_sum_assured_init
    i64 k_coi_rate_last_year
    bint ready_coi_rate_last_year
    bint k_is_single_premium
    bint k_is_target_premium
    i64 v_duration_mth
    double v_pols_if_at_BEF_NB
    double r_pols_if_at_BEF_NB[2]
    double v_pols_new_biz
    double r_pols_new_biz[2]
    double v_pols_if_at_BEF_DECR
    i64 v_duration
    i64 v_policy_year
    bint v_is_active
    double v_lapse_rate_sc_mult
    double v_crediting_rate_ann
    double v_comp_rate_ann
    double v_lapse_rate_dyn_mult
    double v_lapse_rate_base
    double v_lapse_rate
    double v_lapse_rate_mth
    double r_lapse_rate_mth[2]
    double v_pols_if
    double v_loan_bal_pp_bom
    double r_loan_bal_pp_bom[2]
    double v_loan_bal_pp
    double v_prem_persistency
    i64 v_age
    double v_wd_pp
    double r_wd_pp[2]
    double v_av_pp_at_BEF_PREM
    double r_av_pp_at_BEF_PREM[2]
    double v_gpt_limit
    double v_premium_pp
    double v_prem_to_av_pp
    double r_prem_to_av_pp[2]
    double v_av_pp_at_BEF_WD
    double v_wd_used_year
    double r_wd_used_year[2]
    double v_wd_free_pp
    double r_wd_free_pp[2]
    double v_face_reduction_pp
    double v_sum_assured_at
    double r_sum_assured_at[2]
    double v_wd_fee_pp
    double r_wd_fee_pp[2]
    double v_av_pp_at_BEF_FEE
    double v_av_pp_db_basis
    double v_corridor_factor
    double v_db_pp
    double v_claim_pp_DEATH
    double v_coi_rate_guar
    double v_coi_rate
    double v_rider_charge_pp
    double v_units
    double v_maint_fee_pp
    double v_net_amt_at_risk
    double v_mort_rate
    double v_mort_rate_mth
    double r_mort_rate_mth[2]
    double v_pols_death
    double v_claims_death
    double v_inv_return_mth
    double r_inv_return_mth[2]
    double v_coi_pp
    double v_mth_deduction_pp
    double r_mth_deduction_pp[2]
    double v_av_pp_at_BEF_INV
    double v_inv_income_pp
    double v_av_pp
    double v_surr_charge_rate
    double v_surr_charge_pp
    double v_csv_pp
    double v_ncsv_pp
    double v_claim_pp_LAPSE
    double v_pols_lapse
    double v_claims_lapse
    double v_claims
    double v_inflation_factor
    double v_expenses
    double v_withdrawals
    double v_premiums
    double v_premium_taxes
    double v_net_cf
    double v_cum_prem_pp
    double r_cum_prem_pp[2]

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

cdef inline double h_lapse_rate_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_lapse_rate_mth[month & 1]

cdef inline double h_loan_bal_pp_bom(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_loan_bal_pp_bom[month & 1]

cdef inline double h_wd_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_wd_pp[month & 1]

cdef inline double h_av_pp_at_BEF_PREM(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_av_pp_at_BEF_PREM[month & 1]

cdef inline double h_prem_to_av_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_prem_to_av_pp[month & 1]

cdef inline double h_wd_used_year(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_wd_used_year[month & 1]

cdef inline double h_wd_free_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_wd_free_pp[month & 1]

cdef inline double h_sum_assured_at(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_sum_assured_at[month & 1]

cdef inline double h_wd_fee_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_wd_fee_pp[month & 1]

cdef inline double h_mort_rate_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_mort_rate_mth[month & 1]

cdef inline double h_inv_return_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_inv_return_mth[month & 1]

cdef inline double h_mth_deduction_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_mth_deduction_pp[month & 1]

cdef inline double h_cum_prem_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_cum_prem_pp[month & 1]
cdef inline double constant_sum_assured(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_sum_assured[nd]

cdef inline i64 constant_point_id(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_point_id[nd]

cdef inline double constant_policy_count(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_count[nd]

cdef inline i64 constant_duration_mth_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_duration_mth[nd]

cdef inline double constant_pols_if_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.k_duration_mth_init) > (<i64>0)) else 0.0)

cdef inline i64 constant_age_at_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_age_at_entry[nd]

cdef inline i64 constant_omega_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>((<i64>(<u64>(<i64>120) - <u64>(s.k_age_at_entry)))) + <u64>(<i64>1))))))

cdef inline i64 constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_n = 0
    if ((s.k_omega_mth) <= (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    else:
        l_n = (<i64>(<u64>(s.k_omega_mth) - <u64>(s.k_duration_mth_init)))
        if ((l_n) <= (<i64>0)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 1
            return 0
        else:
            if ((s.k_age_at_entry) < (<i64>18)):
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

cdef inline double constant_guar_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((pow_d_(&s.err, 1.02, 0.08333333333333333)) - ((<double>(<i64>1))))

cdef inline double constant_naar_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<double>(<i64>1))) + (s.k_guar_rate_mth))

cdef inline double constant_wd_pp_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_wd_pp[nd]

cdef inline double constant_cum_prem_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_cum_prem_init[nd]

cdef inline bint constant_has_surr_charge(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_has_surr_charge[nd]) != (<i64>0))

cdef inline double constant_surr_charge_runoff_years(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_years = 0
    l_years = b.v_surr_charge_runoff_years[nd]
    if (not (((b.v_has_surr_charge_schedule[nd]) != (<i64>0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 2
        return 0
    else:
        return l_years

cdef inline double lazy_constant_surr_charge_runoff_years(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_surr_charge_runoff_years:
        s.k_surr_charge_runoff_years = constant_surr_charge_runoff_years(b, nd, s, 0)
        s.ready_surr_charge_runoff_years = True
    return s.k_surr_charge_runoff_years

cdef inline i64 constant_lapse_shock_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.k_has_surr_charge)):
        return <i64>0
    else:
        return (<i64>(<u64>(f2i(lazy_constant_surr_charge_runoff_years(b, nd, s, 0))) + <u64>(<i64>1)))

cdef inline i64 lazy_constant_lapse_shock_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_lapse_shock_year:
        s.k_lapse_shock_year = constant_lapse_shock_year(b, nd, s, 0)
        s.ready_lapse_shock_year = True
    return s.k_lapse_shock_year

cdef inline bint constant_is_level_premium(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_level_premium[nd]) != (<i64>0))

cdef inline double constant_class_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_class_factor[nd]

cdef inline double constant_load_prem_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_load_prem_rate[nd]

cdef inline double constant_gsp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_gsp[nd]

cdef inline double constant_loan_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((pow_d_(&s.err, 1.0275, 0.08333333333333333)) - ((<double>(<i64>1))))

cdef inline bint constant_is_gpt(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_gpt[nd]) != (<i64>0))

cdef inline double constant_wd_used_year_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_wd_used_year_init[nd]

cdef inline bint constant_is_db_option_a(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_db_option_a[nd]) != (<i64>0))

cdef inline bint constant_is_db_option_b(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_db_option_b[nd]) != (<i64>0))

cdef inline double constant_premium_pp_ann(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_premium_pp_ann[nd]

cdef inline i64 constant_coi_schedule(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_coi_schedule[nd]

cdef inline double constant_av_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_av_pp_init[nd]

cdef inline double constant_loan_bal_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_loan_bal_init[nd]

cdef inline double constant_glp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_glp[nd]

cdef inline double constant_surr_charge_rate_max(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_rate = 0
    l_rate = b.v_surr_charge_rate_max[nd]
    if (not (((b.v_has_surr_charge_schedule[nd]) != (<i64>0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 3
        return 0
    else:
        return l_rate

cdef inline double lazy_constant_surr_charge_rate_max(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_surr_charge_rate_max:
        s.k_surr_charge_rate_max = constant_surr_charge_rate_max(b, nd, s, 0)
        s.ready_surr_charge_rate_max = True
    return s.k_surr_charge_rate_max

cdef inline double constant_sum_assured_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_sum_assured_init[nd]

cdef inline i64 constant_coi_rate_last_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_coi_rate_last_years[nd]) < (<i64>1)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 4
        return 0
    else:
        return b.v_coi_rate_last_years[nd]

cdef inline i64 lazy_constant_coi_rate_last_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_coi_rate_last_year:
        s.k_coi_rate_last_year = constant_coi_rate_last_year(b, nd, s, 0)
        s.ready_coi_rate_last_year = True
    return s.k_coi_rate_last_year

cdef inline bint constant_is_single_premium(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_single_premium[nd]) != (<i64>0))

cdef inline bint constant_is_target_premium(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_target_premium[nd]) != (<i64>0))

cdef inline i64 phase_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline double phase_pols_if_at_BEF_NB(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev = 0
    cdef double l_q = 0
    if (not ((((<i64>0) <= (s.v_duration_mth)) and ((s.v_duration_mth) <= (s.k_omega_mth))))):
        return 0.0
    else:
        if ((t) == (s.k_t_entry)):
            return s.k_pols_if_init
        else:
            l_prev = ((h_pols_if_at_BEF_NB(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (h_pols_new_biz(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))
            l_q = h_mort_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
            return ((((l_prev) - (((l_prev) * (l_q))))) - (((((l_prev) * ((((<double>(<i64>1))) - (l_q))))) * (h_lapse_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))

cdef inline double phase_pols_new_biz(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.v_duration_mth) == (<i64>0)) else 0.0)

cdef inline double phase_pols_if_at_BEF_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_pols_if_at_BEF_NB) + (s.v_pols_new_biz))

cdef inline i64 phase_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, s.v_duration_mth, <i64>12)

cdef inline i64 phase_policy_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.v_duration) + <u64>(<i64>1)))

cdef inline bint phase_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (s.v_duration_mth)) and ((s.v_duration_mth) < (s.k_omega_mth)))

cdef inline double phase_lapse_rate_sc_mult(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 1.0
    else:
        return (2.0 if ((s.v_policy_year) == (lazy_constant_lapse_shock_year(b, nd, s, 0))) else 1.0)

cdef inline double phase_crediting_rate_ann(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return 0.04

cdef inline double phase_comp_rate_ann(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_crediting_rate_ann

cdef inline double phase_lapse_rate_dyn_mult(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_excess = 0
    l_excess = max_d(0.0, ((((s.v_comp_rate_ann) - (s.v_crediting_rate_ann))) - (0.01)))
    return min_d(3.0, (((<double>(<i64>1))) + (((5.0) * (l_excess)))))

cdef inline double phase_lapse_rate_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (call_keyed_lapse_rate_base_py(b, nd, s, t, s.v_policy_year) if s.v_is_active else 0.0)

cdef inline double phase_lapse_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_rate = 0
    l_rate = ((((s.v_lapse_rate_base) * (s.v_lapse_rate_sc_mult))) * (s.v_lapse_rate_dyn_mult))
    return min_d(0.35, l_rate)

cdef inline double phase_lapse_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<double>(<i64>1))) - (pow_d_(&s.err, (((<double>(<i64>1))) - (s.v_lapse_rate)), 0.08333333333333333)))

cdef inline double phase_pols_if(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_pols_if_at_BEF_DECR

cdef inline double phase_loan_bal_pp_bom(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        if ((t) == (s.k_t_entry)):
            return s.k_loan_bal_init
        else:
            return ((h_loan_bal_pp_bom(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) * ((((<double>(<i64>1))) + (s.k_loan_rate_mth))))

cdef inline double phase_loan_bal_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_loan_bal_pp_bom) * ((((<double>(<i64>1))) + (s.k_loan_rate_mth))))

cdef inline double phase_prem_persistency(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (call_keyed_prem_persistency_py(b, nd, s, t, s.v_policy_year) if s.v_is_active else 0.0)

cdef inline i64 phase_age(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_age_at_entry) + <u64>(s.v_duration)))

cdef inline double phase_wd_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        if ((s.v_duration_mth) < (<i64>12)):
            return 0.0
        else:
            if ((s.v_age) >= (<i64>121)):
                return 0.0
            else:
                return s.k_wd_pp_mth

cdef inline double phase_av_pp_at_BEF_PREM(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_av = 0
    cdef double l_loaned = 0
    if (not ((((<i64>0) <= (s.v_duration_mth)) and ((s.v_duration_mth) <= (s.k_omega_mth))))):
        return 0.0
    else:
        if ((t) == (s.k_t_entry)):
            return s.k_av_pp_init
        else:
            l_av = ((((((((h_av_pp_at_BEF_PREM(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (h_prem_to_av_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))) - (h_wd_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))) - (h_wd_fee_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))) - (h_mth_deduction_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))
            l_loaned = h_loan_bal_pp_bom(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
            return ((l_av) + (((((((l_av) - (l_loaned))) * (h_inv_return_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))) + (((l_loaned) * (s.k_guar_rate_mth))))))

cdef inline double phase_gpt_limit(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return max_d(s.k_gsp, ((s.k_glp) * ((<double>(s.v_policy_year)))))

cdef inline double phase_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_level = 0
    cdef double l_paid = 0
    if ((not (s.v_is_active)) or ((s.v_age) >= (<i64>121))):
        return 0.0
    else:
        if s.k_is_single_premium:
            return (min_d(s.k_premium_pp_ann, s.k_gsp) if ((s.v_duration_mth) == (<i64>0)) else 0.0)
        else:
            if s.k_is_level_premium:
                return ((((s.k_premium_pp_ann) / ((<double>(<i64>12))))) * (s.v_prem_persistency))
            else:
                if s.k_is_target_premium:
                    l_level = ((((s.k_premium_pp_ann) / ((<double>(<i64>12))))) * (s.v_prem_persistency))
                    l_paid = (h_cum_prem_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_cum_prem_init)
                    return min_d(l_level, max_d(0.0, ((s.v_gpt_limit) - (l_paid))))
                else:
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 5
                    return 0

cdef inline double phase_prem_to_av_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_premium_pp) * ((((<double>(<i64>1))) - (s.k_load_prem_rate))))

cdef inline double phase_av_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return ((s.v_av_pp_at_BEF_PREM) + (s.v_prem_to_av_pp))

cdef inline double phase_wd_used_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0))):
        return 0.0
    else:
        if ((t) == (s.k_t_entry)):
            return s.k_wd_used_year_init
        else:
            return ((h_wd_used_year(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (min_d(h_wd_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)), h_wd_free_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)))))

cdef inline double phase_wd_free_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_allowance = 0
    l_allowance = ((0.1) * (s.v_av_pp_at_BEF_WD))
    return max_d(0.0, ((l_allowance) - (s.v_wd_used_year)))

cdef inline double phase_face_reduction_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.k_is_db_option_a)) or ((s.v_wd_pp) <= ((<double>(<i64>0))))):
        return 0.0
    else:
        return max_d(0.0, ((s.v_wd_pp) - (s.v_wd_free_pp)))

cdef inline double phase_sum_assured_at(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        if ((t) > (s.k_t_entry)):
            l_prev = h_sum_assured_at(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
        else:
            if ((s.k_duration_mth_init) > (<i64>0)):
                l_prev = s.k_sum_assured_init
            else:
                l_prev = s.k_sum_assured
        return max_d(0.0, ((l_prev) - (s.v_face_reduction_pp)))

cdef inline double phase_wd_fee_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (25.0 if ((s.v_wd_pp) > ((<double>(<i64>0)))) else 0.0)

cdef inline double phase_av_pp_at_BEF_FEE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((s.v_av_pp_at_BEF_WD) - (s.v_wd_pp))) - (s.v_wd_fee_pp))

cdef inline double phase_av_pp_db_basis(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0, s.v_av_pp_at_BEF_FEE)

cdef inline double phase_corridor_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.k_is_gpt)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 6
        return 0
    else:
        return (call_keyed_corridor_factor_at(b, nd, s, t, s.v_age) if s.v_is_active else 0.0)

cdef inline double phase_db_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_av = 0
    cdef double l_opt = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_av = s.v_av_pp_db_basis
        if s.k_is_db_option_a:
            l_opt = s.v_sum_assured_at
            return max_d(l_opt, ((s.v_corridor_factor) * (l_av)))
        else:
            if s.k_is_db_option_b:
                l_opt = ((s.v_sum_assured_at) + (l_av))
                return max_d(l_opt, ((s.v_corridor_factor) * (l_av)))
            else:
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 7
                return 0

cdef inline double phase_claim_pp_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_db_pp) - (s.v_loan_bal_pp_bom))

cdef inline double phase_coi_rate_guar(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (call_keyed_coi_rate_guar_py(b, nd, s, t, s.v_policy_year) if s.v_is_active else 0.0)

cdef inline double phase_coi_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((0.6) * (s.v_coi_rate_guar))

cdef inline double phase_rider_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return 0.0

cdef inline double phase_units(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_sum_assured_at) / ((<double>(<i64>1000))))

cdef inline double phase_maint_fee_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_e_unit = 0
    if ((not (s.v_is_active)) or ((s.v_age) >= (<i64>121))):
        return 0.0
    else:
        if ((s.v_policy_year) <= (<i64>10)):
            l_e_unit = 0.26
        else:
            l_e_unit = 0.156
        return ((((7.5) + (((l_e_unit) * (s.v_units))))) + (s.v_rider_charge_pp))

cdef inline double phase_net_amt_at_risk(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0, ((divc_d_(&s.err, s.v_db_pp, s.k_naar_factor)) - (s.v_av_pp_db_basis)))

cdef inline double phase_mort_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_q = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_q = ((((call_keyed_mort_rate_base_at(b, nd, s, t, s.v_age)) * (s.k_class_factor))) * (1.0))
        return min_d(l_q, 1.0)

cdef inline double phase_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<double>(<i64>1))) - (pow_d_(&s.err, (((<double>(<i64>1))) - (s.v_mort_rate)), 0.08333333333333333)))

cdef inline double phase_pols_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((s.v_pols_if) * (s.v_mort_rate_mth)) if s.v_is_active else 0.0)

cdef inline double phase_claims_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_claim_pp_DEATH) * (s.v_pols_death))

cdef inline double phase_inv_return_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((pow_d_(&s.err, (((<double>(<i64>1))) + (s.v_crediting_rate_ann)), 0.08333333333333333)) - ((<double>(<i64>1))))

cdef inline double phase_coi_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or ((s.v_age) >= (<i64>121))):
        return 0.0
    else:
        return ((((s.v_coi_rate) / ((<double>(<i64>1000))))) * (s.v_net_amt_at_risk))

cdef inline double phase_mth_deduction_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_maint_fee_pp) + (s.v_coi_pp))

cdef inline double phase_av_pp_at_BEF_INV(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_av_pp_at_BEF_FEE) - (s.v_mth_deduction_pp))

cdef inline double phase_inv_income_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_loaned = 0
    cdef double l_unloaned = 0
    l_loaned = s.v_loan_bal_pp_bom
    l_unloaned = ((s.v_av_pp_at_BEF_INV) - (l_loaned))
    return ((((l_unloaned) * (s.v_inv_return_mth))) + (((l_loaned) * (s.k_guar_rate_mth))))

cdef inline double phase_av_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_av_pp_at_BEF_INV) + (s.v_inv_income_pp))

cdef inline double phase_surr_charge_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_init = 0
    cdef i64 l_m = 0
    cdef double l_yrs = 0
    if ((not (s.v_is_active)) or (not (s.k_has_surr_charge))):
        return 0.0
    else:
        l_init = lazy_constant_surr_charge_rate_max(b, nd, s, 0)
        l_yrs = lazy_constant_surr_charge_runoff_years(b, nd, s, 0)
        l_m = (<i64>(<u64>(s.v_duration_mth) + <u64>(<i64>1)))
        return max_d(0.0, ((l_init) - (((divc_d_(&s.err, l_init, l_yrs)) * ((((<double>(l_m))) / ((<double>(<i64>12)))))))))

cdef inline double phase_surr_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((s.v_surr_charge_rate) * (s.k_sum_assured))) / ((<double>(<i64>1000))))

cdef inline double phase_csv_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0, ((s.v_av_pp) - (s.v_surr_charge_pp)))

cdef inline double phase_ncsv_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0, ((s.v_csv_pp) - (s.v_loan_bal_pp)))

cdef inline double phase_claim_pp_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_ncsv_pp

cdef inline double phase_pols_lapse(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return ((((s.v_pols_if) * ((((<double>(<i64>1))) - (s.v_mort_rate_mth))))) * (s.v_lapse_rate_mth))

cdef inline double phase_claims_lapse(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_claim_pp_LAPSE) * (s.v_pols_lapse))

cdef inline double phase_claims(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((0.0) + (s.v_claims_death))) + (s.v_claims_lapse))

cdef inline double phase_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return pow_d_(&s.err, 1.025, (<double>(floordiv_i_(&s.err, t, <i64>12))))

cdef inline double phase_expenses(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_acq = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_acq = (0.0 if ((s.v_duration_mth) == (<i64>0)) else 0.0)
        return ((((l_acq) + (((6.25) * (s.v_inflation_factor))))) * (s.v_pols_if))

cdef inline double phase_withdrawals(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_wd_pp) * (s.v_pols_if))

cdef inline double phase_premiums(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_premium_pp) * (s.v_pols_if))

cdef inline double phase_premium_taxes(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((0.025) * (s.v_premiums))

cdef inline double phase_net_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((((((s.v_premiums) - (s.v_claims))) - (s.v_withdrawals))) - (s.v_expenses))) - (s.v_premium_taxes))

cdef inline double phase_cum_prem_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_prev = (h_cum_prem_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_cum_prem_init)
        return ((((l_prev) + (s.v_premium_pp))) - (s.v_wd_pp))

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
    else:
        return b.v_lapse_rate_array[1 * ix_(&s.err, min_i(p_y, l_last), 12)]

cdef inline double call_keyed_coi_rate_guar_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_last = 0
    l_last = lazy_constant_coi_rate_last_year(b, nd, s, 0)
    if ((p_y) < (<i64>1)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 9
        return 0
    else:
        return b.v_coi_rate_array[1 * ix_(&s.err, s.k_coi_schedule, 2) + 1 * 2 * ix_(&s.err, min_i(p_y, l_last), 88)]

cdef inline double call_keyed_corridor_factor_at(Book *b, i64 nd, State *s, i64 t, i64 p_a) noexcept nogil:
    cdef i64 l_last = 0
    l_last = b.v_corridor_age_last
    p_a = min_i(max_i(p_a, b.v_corridor_age_first), l_last)
    return b.v_corridor_factor_array[1 * ix_(&s.err, p_a, 122)]

cdef inline double call_keyed_prem_persistency_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_last = 0
    l_last = b.v_prem_persistency_last_year
    if ((p_y) < (<i64>1)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 10
        return 0
    else:
        return b.v_prem_persistency_array[1 * ix_(&s.err, min_i(p_y, l_last), 17)]

cdef inline void initialize(Book *b, i64 nd, State *s, i64 horizon) noexcept nogil:
    s.err = 0
    s.cell_error = 0
    s.ready_proj_len = False
    s.ready_surr_charge_runoff_years = False
    s.ready_lapse_shock_year = False
    s.ready_surr_charge_rate_max = False
    s.ready_coi_rate_last_year = False
    s.k_sum_assured = constant_sum_assured(b, nd, s, 0)
    s.k_point_id = constant_point_id(b, nd, s, 0)
    s.k_policy_count = constant_policy_count(b, nd, s, 0)
    s.k_duration_mth_init = constant_duration_mth_init(b, nd, s, 0)
    s.k_pols_if_init = constant_pols_if_init(b, nd, s, 0)
    s.k_age_at_entry = constant_age_at_entry(b, nd, s, 0)
    s.k_omega_mth = constant_omega_mth(b, nd, s, 0)
    s.k_t_entry = constant_t_entry(b, nd, s, 0)
    s.k_guar_rate_mth = constant_guar_rate_mth(b, nd, s, 0)
    s.k_naar_factor = constant_naar_factor(b, nd, s, 0)
    s.k_wd_pp_mth = constant_wd_pp_mth(b, nd, s, 0)
    s.k_cum_prem_init = constant_cum_prem_init(b, nd, s, 0)
    s.k_has_surr_charge = constant_has_surr_charge(b, nd, s, 0)
    s.k_is_level_premium = constant_is_level_premium(b, nd, s, 0)
    s.k_class_factor = constant_class_factor(b, nd, s, 0)
    s.k_load_prem_rate = constant_load_prem_rate(b, nd, s, 0)
    s.k_gsp = constant_gsp(b, nd, s, 0)
    s.k_loan_rate_mth = constant_loan_rate_mth(b, nd, s, 0)
    s.k_is_gpt = constant_is_gpt(b, nd, s, 0)
    s.k_wd_used_year_init = constant_wd_used_year_init(b, nd, s, 0)
    s.k_is_db_option_a = constant_is_db_option_a(b, nd, s, 0)
    s.k_is_db_option_b = constant_is_db_option_b(b, nd, s, 0)
    s.k_premium_pp_ann = constant_premium_pp_ann(b, nd, s, 0)
    s.k_coi_schedule = constant_coi_schedule(b, nd, s, 0)
    s.k_av_pp_init = constant_av_pp_init(b, nd, s, 0)
    s.k_loan_bal_init = constant_loan_bal_init(b, nd, s, 0)
    s.k_glp = constant_glp(b, nd, s, 0)
    s.k_sum_assured_init = constant_sum_assured_init(b, nd, s, 0)
    s.k_is_single_premium = constant_is_single_premium(b, nd, s, 0)
    s.k_is_target_premium = constant_is_target_premium(b, nd, s, 0)
    s.length = lazy_constant_proj_len(b, nd, s, 0)
    if not 0 <= s.length <= horizon:
        s.err |= 32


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
        out[7 * horizon + tick - 0] += s.v_net_cf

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
        out[4 * horizon + tick - 0] = s.v_age

cdef void project(Book *b, State *s, i64 nd, i64 horizon, double *out,
                  i64 *decisions) noexcept nogil:
    cdef i64 t, _mx_loop_N, _mx_loop_c0
    initialize(b, nd, s, horizon)
    if s.err:
        return
    _mx_loop_N = s.length
    for _mx_loop_c0 in range(0, _mx_loop_N, 1):
        t = _mx_loop_c0
        s.v_duration_mth = phase_duration_mth(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_if_at_BEF_NB = phase_pols_if_at_BEF_NB(b, nd, s, t)
        s.r_pols_if_at_BEF_NB[t & 1] = s.v_pols_if_at_BEF_NB
        t = _mx_loop_c0
        s.v_pols_new_biz = phase_pols_new_biz(b, nd, s, t)
        s.r_pols_new_biz[t & 1] = s.v_pols_new_biz
        t = _mx_loop_c0
        s.v_pols_if_at_BEF_DECR = phase_pols_if_at_BEF_DECR(b, nd, s, t)
        t = _mx_loop_c0
        s.v_duration = phase_duration(b, nd, s, t)
        t = _mx_loop_c0
        s.v_policy_year = phase_policy_year(b, nd, s, t)
        t = _mx_loop_c0
        s.v_is_active = phase_is_active(b, nd, s, t)
        t = _mx_loop_c0
        s.v_lapse_rate_sc_mult = phase_lapse_rate_sc_mult(b, nd, s, t)
        t = _mx_loop_c0
        s.v_crediting_rate_ann = phase_crediting_rate_ann(b, nd, s, t)
        t = _mx_loop_c0
        s.v_comp_rate_ann = phase_comp_rate_ann(b, nd, s, t)
        t = _mx_loop_c0
        s.v_lapse_rate_dyn_mult = phase_lapse_rate_dyn_mult(b, nd, s, t)
        t = _mx_loop_c0
        s.v_lapse_rate_base = phase_lapse_rate_base(b, nd, s, t)
        t = _mx_loop_c0
        s.v_lapse_rate = phase_lapse_rate(b, nd, s, t)
        t = _mx_loop_c0
        s.v_lapse_rate_mth = phase_lapse_rate_mth(b, nd, s, t)
        s.r_lapse_rate_mth[t & 1] = s.v_lapse_rate_mth
        t = _mx_loop_c0
        s.v_pols_if = phase_pols_if(b, nd, s, t)
        t = _mx_loop_c0
        s.v_loan_bal_pp_bom = phase_loan_bal_pp_bom(b, nd, s, t)
        s.r_loan_bal_pp_bom[t & 1] = s.v_loan_bal_pp_bom
        t = _mx_loop_c0
        s.v_loan_bal_pp = phase_loan_bal_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_prem_persistency = phase_prem_persistency(b, nd, s, t)
        t = _mx_loop_c0
        s.v_age = phase_age(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_pp = phase_wd_pp(b, nd, s, t)
        s.r_wd_pp[t & 1] = s.v_wd_pp
        t = _mx_loop_c0
        s.v_av_pp_at_BEF_PREM = phase_av_pp_at_BEF_PREM(b, nd, s, t)
        s.r_av_pp_at_BEF_PREM[t & 1] = s.v_av_pp_at_BEF_PREM
        t = _mx_loop_c0
        s.v_gpt_limit = phase_gpt_limit(b, nd, s, t)
        t = _mx_loop_c0
        s.v_premium_pp = phase_premium_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_prem_to_av_pp = phase_prem_to_av_pp(b, nd, s, t)
        s.r_prem_to_av_pp[t & 1] = s.v_prem_to_av_pp
        t = _mx_loop_c0
        s.v_av_pp_at_BEF_WD = phase_av_pp_at_BEF_WD(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_used_year = phase_wd_used_year(b, nd, s, t)
        s.r_wd_used_year[t & 1] = s.v_wd_used_year
        t = _mx_loop_c0
        s.v_wd_free_pp = phase_wd_free_pp(b, nd, s, t)
        s.r_wd_free_pp[t & 1] = s.v_wd_free_pp
        t = _mx_loop_c0
        s.v_face_reduction_pp = phase_face_reduction_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_sum_assured_at = phase_sum_assured_at(b, nd, s, t)
        s.r_sum_assured_at[t & 1] = s.v_sum_assured_at
        t = _mx_loop_c0
        s.v_wd_fee_pp = phase_wd_fee_pp(b, nd, s, t)
        s.r_wd_fee_pp[t & 1] = s.v_wd_fee_pp
        t = _mx_loop_c0
        s.v_av_pp_at_BEF_FEE = phase_av_pp_at_BEF_FEE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_av_pp_db_basis = phase_av_pp_db_basis(b, nd, s, t)
        t = _mx_loop_c0
        s.v_corridor_factor = phase_corridor_factor(b, nd, s, t)
        t = _mx_loop_c0
        s.v_db_pp = phase_db_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claim_pp_DEATH = phase_claim_pp_DEATH(b, nd, s, t)
        t = _mx_loop_c0
        s.v_coi_rate_guar = phase_coi_rate_guar(b, nd, s, t)
        t = _mx_loop_c0
        s.v_coi_rate = phase_coi_rate(b, nd, s, t)
        t = _mx_loop_c0
        s.v_rider_charge_pp = phase_rider_charge_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_units = phase_units(b, nd, s, t)
        t = _mx_loop_c0
        s.v_maint_fee_pp = phase_maint_fee_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_net_amt_at_risk = phase_net_amt_at_risk(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mort_rate = phase_mort_rate(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mort_rate_mth = phase_mort_rate_mth(b, nd, s, t)
        s.r_mort_rate_mth[t & 1] = s.v_mort_rate_mth
        t = _mx_loop_c0
        s.v_pols_death = phase_pols_death(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_death = phase_claims_death(b, nd, s, t)
        t = _mx_loop_c0
        s.v_inv_return_mth = phase_inv_return_mth(b, nd, s, t)
        s.r_inv_return_mth[t & 1] = s.v_inv_return_mth
        t = _mx_loop_c0
        s.v_coi_pp = phase_coi_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mth_deduction_pp = phase_mth_deduction_pp(b, nd, s, t)
        s.r_mth_deduction_pp[t & 1] = s.v_mth_deduction_pp
        t = _mx_loop_c0
        s.v_av_pp_at_BEF_INV = phase_av_pp_at_BEF_INV(b, nd, s, t)
        t = _mx_loop_c0
        s.v_inv_income_pp = phase_inv_income_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_av_pp = phase_av_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_surr_charge_rate = phase_surr_charge_rate(b, nd, s, t)
        t = _mx_loop_c0
        s.v_surr_charge_pp = phase_surr_charge_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_csv_pp = phase_csv_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_ncsv_pp = phase_ncsv_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claim_pp_LAPSE = phase_claim_pp_LAPSE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_lapse = phase_pols_lapse(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_lapse = phase_claims_lapse(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims = phase_claims(b, nd, s, t)
        t = _mx_loop_c0
        s.v_inflation_factor = phase_inflation_factor(b, nd, s, t)
        t = _mx_loop_c0
        s.v_expenses = phase_expenses(b, nd, s, t)
        t = _mx_loop_c0
        s.v_withdrawals = phase_withdrawals(b, nd, s, t)
        t = _mx_loop_c0
        s.v_premiums = phase_premiums(b, nd, s, t)
        t = _mx_loop_c0
        s.v_premium_taxes = phase_premium_taxes(b, nd, s, t)
        t = _mx_loop_c0
        s.v_net_cf = phase_net_cf(b, nd, s, t)
        t = _mx_loop_c0
        s.v_cum_prem_pp = phase_cum_prem_pp(b, nd, s, t)
        s.r_cum_prem_pp[t & 1] = s.v_cum_prem_pp
        report_boundary(s, _mx_loop_c0, horizon, out)
        if decisions != NULL:
            decisions_boundary(s, _mx_loop_c0, horizon, decisions)

ctypedef void (*ProjectionFn)(Book *, State *, i64, i64, double *, i64 *) noexcept nogil
cdef volatile ProjectionFn run_projection = project

QUANTITIES = ('pols_if', 'premiums', 'claims_death', 'claims_lapse', 'withdrawals', 'expenses', 'premium_taxes', 'net_cf')
DECISIONS = ('duration_mth', 'duration', 'policy_year', 'is_active', 'age')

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
        if self.space.BEF_WD != 4:
            raise ValueError("Scheduled reference BEF_WD has changed")
        if self.space.BEF_FEE != 5:
            raise ValueError("Scheduled reference BEF_FEE has changed")
        if self.space.BEF_INV != 6:
            raise ValueError("Scheduled reference BEF_INV has changed")
        if self.space.EOM != 7:
            raise ValueError("Scheduled reference EOM has changed")
        if self.space.DEATH != 0:
            raise ValueError("Scheduled reference DEATH has changed")
        if self.space.LAPSE != 1:
            raise ValueError("Scheduled reference LAPSE has changed")
        if self.space.MATURITY != 2:
            raise ValueError("Scheduled reference MATURITY has changed")
        if self.space.issue_age_min != 18:
            raise ValueError("Scheduled reference issue_age_min has changed")
        if self.space.omega_age != 120:
            raise ValueError("Scheduled reference omega_age has changed")
        if self.space.charges_cease_age != 121:
            raise ValueError("Scheduled reference charges_cease_age has changed")
        if float(self.space.guar_rate_ann).hex() != '0x1.47ae147ae147bp-6':
            raise ValueError("Scheduled reference guar_rate_ann has changed")
        if float(self.space.crediting_rate_curr).hex() != '0x1.47ae147ae147bp-5':
            raise ValueError("Scheduled reference crediting_rate_curr has changed")
        if float(self.space.coi_curr_factor).hex() != '0x1.3333333333333p-1':
            raise ValueError("Scheduled reference coi_curr_factor has changed")
        if float(self.space.expense_pol_mth).hex() != '0x1.e000000000000p+2':
            raise ValueError("Scheduled reference expense_pol_mth has changed")
        if float(self.space.expense_unit_mth_1).hex() != '0x1.0a3d70a3d70a4p-2':
            raise ValueError("Scheduled reference expense_unit_mth_1 has changed")
        if float(self.space.expense_unit_mth_2).hex() != '0x1.3f7ced916872bp-3':
            raise ValueError("Scheduled reference expense_unit_mth_2 has changed")
        if self.space.expense_unit_step_year != 10:
            raise ValueError("Scheduled reference expense_unit_step_year has changed")
        if float(self.space.loan_rate_ann).hex() != '0x1.c28f5c28f5c29p-6':
            raise ValueError("Scheduled reference loan_rate_ann has changed")
        if float(self.space.wd_fee).hex() != '0x1.9000000000000p+4':
            raise ValueError("Scheduled reference wd_fee has changed")
        if float(self.space.wd_free_rate).hex() != '0x1.999999999999ap-4':
            raise ValueError("Scheduled reference wd_free_rate has changed")
        if self.space.wd_first_year != 1:
            raise ValueError("Scheduled reference wd_first_year has changed")
        if float(self.space.mort_ae_factor).hex() != '0x1.0000000000000p+0':
            raise ValueError("Scheduled reference mort_ae_factor has changed")
        if float(self.space.lapse_shock_mult).hex() != '0x1.0000000000000p+1':
            raise ValueError("Scheduled reference lapse_shock_mult has changed")
        if float(self.space.lapse_dyn_slope).hex() != '0x1.4000000000000p+2':
            raise ValueError("Scheduled reference lapse_dyn_slope has changed")
        if float(self.space.lapse_dyn_threshold).hex() != '0x1.47ae147ae147bp-7':
            raise ValueError("Scheduled reference lapse_dyn_threshold has changed")
        if float(self.space.lapse_dyn_cap).hex() != '0x1.8000000000000p+1':
            raise ValueError("Scheduled reference lapse_dyn_cap has changed")
        if float(self.space.lapse_rate_cap).hex() != '0x1.6666666666666p-2':
            raise ValueError("Scheduled reference lapse_rate_cap has changed")
        if float(self.space.expense_acq).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference expense_acq has changed")
        if float(self.space.expense_maint).hex() != '0x1.2c00000000000p+6':
            raise ValueError("Scheduled reference expense_maint has changed")
        if float(self.space.inflation_rate).hex() != '0x1.999999999999ap-6':
            raise ValueError("Scheduled reference inflation_rate has changed")
        if float(self.space.premium_tax_rate).hex() != '0x1.999999999999ap-6':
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
        if tuple(np.shape(array)) != (2, 88):
            raise ValueError("Invalid table shape for coi_rate_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_coi_rate_array = <const double *>&storage[0]
        array = np.require(self.data.coi_rate_last_years(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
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
        array = np.require(self.data.duration_mth(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for duration_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_duration_mth = <const i64 *>&storage[0]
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
        array = np.require(self.data.prem_persistency_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (17,):
            raise ValueError("Invalid table shape for prem_persistency_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_prem_persistency_array = <const double *>&storage[0]
        self.book.v_prem_persistency_last_year = self.data.prem_persistency_last_year()
        array = np.require(self.data.premium_pp_ann(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for premium_pp_ann")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium_pp_ann = <const double *>&storage[0]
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
        array = np.require(self.data.wd_pp(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for wd_pp")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wd_pp = <const double *>&storage[0]
        array = np.require(self.data.wd_used_year_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for wd_used_year_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wd_used_year_init = <const double *>&storage[0]
        self.ready = True

    def totals(self, i64 count):
        cdef State state
        cdef i64 item
        self.check_ready()
        if count < 0:
            raise ValueError("Negative policy count")
        out = np.zeros((8, 1057), dtype=np.float64)
        cdef double[:, ::1] view = out
        for item in range(count):
            run_projection(&self.book, &state, item % self.book.nrows, 1057, &view[0, 0], NULL)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        return out

    def shipped(self, bint include_decisions=False):
        cdef State state
        cdef i64 item
        cdef i64 *trace = NULL
        cdef i64[:, :, ::1] discrete
        self.check_ready()
        out = np.zeros((self.book.nrows, 8, 1057), dtype=np.float64)
        cdef double[:, :, ::1] view = out
        if include_decisions:
            decisions = np.zeros((self.book.nrows, 5, 1057), dtype=np.int64)
            discrete = decisions
        for item in range(self.book.nrows):
            if include_decisions and 5:
                trace = &discrete[item, 0, 0]
            run_projection(&self.book, &state, item, 1057, &view[item, 0, 0], trace)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        if include_decisions:
            return out, decisions
        return out
