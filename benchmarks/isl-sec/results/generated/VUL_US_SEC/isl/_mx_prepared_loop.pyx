# cython: language_level=3, cdivision=True, boundscheck=False, wraparound=False
# distutils: language = c++
import numpy as np
from VUL_US_SEC_nomx_cy._mx_classes cimport _c_Projection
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
    const double * v_alloc
    const double * v_alloc_fixed
    const double * v_class_factor
    const double * v_coi_rate_array
    const i64 * v_coi_rate_last_years
    const double * v_coi_rate_override_m1
    const i64 * v_coi_schedule
    i64 v_corridor_age_first
    i64 v_corridor_age_last
    const double * v_corridor_factor_array
    const double * v_corridor_override_m1
    const i64 * v_duration_mth
    const double * v_fa_pp_init
    const double * v_fund_expense_ann
    const double * v_gross_return_array
    const i64 * v_has_coi_rate_override_m1
    const i64 * v_has_corridor_override_m1
    const i64 * v_has_surr_charge
    const i64 * v_has_surr_charge_schedule
    const i64 * v_is_db_option_a
    const i64 * v_is_db_option_b
    const i64 * v_is_gpt
    const i64 * v_is_level_premium
    const i64 * v_is_single_premium
    const double * v_la_pp_init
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
    i64 v_return_horizon_mth
    const double * v_sa_pp_init
    const i64 * v_scenario_first_mths
    const i64 * v_scenario_index
    const i64 * v_scenario_last_mths
    const double * v_sum_assured
    const double * v_sum_assured_init
    const double * v_surr_charge_rate_max
    const double * v_surr_charge_runoff_years
    const double * v_wd_pp

from libc.math cimport erf, exp, log, sqrt

cdef struct State:
    i64 length, err, cell_error
    double k_surr_charge_rate_max
    bint ready_surr_charge_rate_max
    double k_wd_pp_mth
    i64 k_duration_mth_init
    double k_policy_count
    double k_pols_if_init
    i64 k_age_at_entry
    i64 k_omega_mth
    i64 k_proj_len
    bint ready_proj_len
    i64 k_t_entry
    i64 k_coi_schedule
    i64 k_coi_rate_last_year
    bint ready_coi_rate_last_year
    double k_class_factor
    double k_fa_pp_init
    double k_surr_charge_runoff_years
    bint ready_surr_charge_runoff_years
    bint k_has_surr_charge
    i64 k_lapse_shock_month
    bint ready_lapse_shock_month
    bint k_has_coi_rate_override_m1
    double k_load_prem_rate
    double k_corridor_override_m1
    double k_premium_pp_ann
    double k_loan_bal_init
    bint k_is_db_option_b
    bint k_has_corridor_override_m1
    double k_la_pp_init
    bint k_is_db_option_a
    bint k_is_level_premium
    double k_sum_assured
    double k_units
    i64 k_scenario_index
    double k_alloc_fixed
    bint k_is_gpt
    double k_coi_rate_override_m1
    double k_sum_assured_init
    bint k_is_single_premium
    i64 v_duration_mth
    i64 v_duration
    i64 v_age
    bint v_is_active
    double v_wd_pp
    double v_wd_fee_pp
    double v_sa_pp_at_0_BEF_PREM
    double r_sa_pp_at_0_BEF_PREM[2]
    double v_sa_pp_at_0_BEF_WD
    bint done_sa_pp_at_0_BEF_WD
    double v_fa_pp_at_BEF_PREM
    double r_fa_pp_at_BEF_PREM[2]
    double v_fa_pp_at_BEF_WD
    bint done_fa_pp_at_BEF_WD
    double v_sa_pp_at_1_BEF_PREM
    double r_sa_pp_at_1_BEF_PREM[2]
    double v_sa_pp_at_1_BEF_WD
    bint done_sa_pp_at_1_BEF_WD
    double v_unloaned_av_pp_at_BEF_WD
    double v_wd_sa_pp_0
    double r_wd_sa_pp_0[2]
    double v_sa_pp_at_0_BEF_FEE
    double v_wd_fa_pp
    double r_wd_fa_pp[2]
    double v_fa_pp_at_BEF_FEE
    double v_wd_sa_pp_1
    double r_wd_sa_pp_1[2]
    double v_sa_pp_at_1_BEF_FEE
    double v_unloaned_av_pp_at_BEF_FEE
    double v_rider_charge_pp
    double v_maint_fee_pp
    double v_la_pp_at_BEF_FEE
    double v_av_pp_at_BEF_FEE
    double v_db_corridor_pp
    bint done_db_corridor_pp
    double v_la_pp_at_BEF_WD
    double v_av_pp_at_BEF_WD
    double v_face_reduction_pp
    double v_sum_assured_at
    double r_sum_assured_at[2]
    double v_db_pp
    bint done_db_pp
    double v_net_amt_at_risk
    double v_coi_pp
    bint done_coi_pp
    double v_mth_deduction_pp
    double v_mth_deduction_sa_pp_0
    double r_mth_deduction_sa_pp_0[2]
    double v_sa_pp_at_0_BEF_INV
    double v_pols_new_biz
    double r_pols_new_biz[2]
    double v_pols_if_at_BEF_NB
    double r_pols_if_at_BEF_NB[2]
    double v_pols_if_at_BEF_DECR
    double v_pols_if
    double v_mort_rate
    double v_mort_rate_mth
    double r_mort_rate_mth[2]
    double v_pols_lapse
    bint done_pols_lapse
    double v_loan_bal_pp_at_BEF_PREM
    double r_loan_bal_pp_at_BEF_PREM[2]
    double v_mth_deduction_sa_pp_1
    double r_mth_deduction_sa_pp_1[2]
    double v_sa_pp_at_1_BEF_INV
    double v_sa_pp_at_1_BEF_ME
    bint done_sa_pp_at_1_BEF_ME
    double v_sa_pp_1
    double v_loan_cr_rate_ann
    double v_loan_cr_rate_mth
    double r_loan_cr_rate_mth[2]
    double v_la_pp_at_BEF_PREM
    double r_la_pp_at_BEF_PREM[2]
    double v_la_pp
    double v_mth_deduction_fa_pp
    double r_mth_deduction_fa_pp[2]
    double v_fa_pp_at_BEF_INV
    double v_crediting_rate_ann
    double v_fixed_return_mth
    double r_fixed_return_mth[2]
    double v_fa_pp
    double v_sa_pp_at_0_BEF_ME
    bint done_sa_pp_at_0_BEF_ME
    double v_sa_pp_0
    double v_av_pp
    double v_db_pp_eom
    bint done_db_pp_eom
    double v_pols_death
    i64 v_policy_year
    double v_loan_rate_ann
    double v_loan_rate_mth
    double r_loan_rate_mth[2]
    double v_loan_bal_pp
    double v_claim_pp_DEATH
    double v_claims_death
    double v_csv_pp
    bint done_csv_pp
    double v_ncsv_pp
    double v_claim_pp_LAPSE
    double v_claims_lapse
    double v_claims
    double v_inflation_factor
    double v_expenses
    double v_claim_pp_WITHDRAWAL
    double v_withdrawals
    double v_premiums
    double v_premium_taxes
    double v_net_cf
    i64 time_lapse_rate_base
    double value_lapse_rate_base
    i64 time_coi_rate_guar
    double value_coi_rate_guar
    i64 time_coi_rate
    double value_coi_rate
    i64 time_surr_charge_rate
    double value_surr_charge_rate
    i64 time_lapse_rate_sc_mult
    double value_lapse_rate_sc_mult
    i64 time_corridor_factor
    double value_corridor_factor
    i64 time_premium_pp
    double value_premium_pp
    i64 time_gross_return_mth_0
    double value_gross_return_mth_0
    i64 time_surr_charge_pp
    double value_surr_charge_pp
    i64 time_lapse_rate_mth
    double value_lapse_rate_mth
    i64 time_lapse_rate
    double value_lapse_rate
    i64 time_prem_to_av_pp
    double value_prem_to_av_pp
    i64 time_gross_return_mth_1
    double value_gross_return_mth_1

cdef inline double h_sa_pp_at_0_BEF_PREM(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_sa_pp_at_0_BEF_PREM[month & 1]

cdef inline double h_fa_pp_at_BEF_PREM(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_fa_pp_at_BEF_PREM[month & 1]

cdef inline double h_sa_pp_at_1_BEF_PREM(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_sa_pp_at_1_BEF_PREM[month & 1]

cdef inline double h_wd_sa_pp_0(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_wd_sa_pp_0[month & 1]

cdef inline double h_wd_fa_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_wd_fa_pp[month & 1]

cdef inline double h_wd_sa_pp_1(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_wd_sa_pp_1[month & 1]

cdef inline double h_sum_assured_at(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_sum_assured_at[month & 1]

cdef inline double h_mth_deduction_sa_pp_0(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_mth_deduction_sa_pp_0[month & 1]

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

cdef inline double h_mort_rate_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_mort_rate_mth[month & 1]

cdef inline double h_loan_bal_pp_at_BEF_PREM(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_loan_bal_pp_at_BEF_PREM[month & 1]

cdef inline double h_mth_deduction_sa_pp_1(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_mth_deduction_sa_pp_1[month & 1]

cdef inline double h_loan_cr_rate_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_loan_cr_rate_mth[month & 1]

cdef inline double h_la_pp_at_BEF_PREM(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_la_pp_at_BEF_PREM[month & 1]

cdef inline double h_mth_deduction_fa_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_mth_deduction_fa_pp[month & 1]

cdef inline double h_fixed_return_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_fixed_return_mth[month & 1]

cdef inline double h_loan_rate_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_loan_rate_mth[month & 1]
cdef inline double constant_surr_charge_rate_max(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_rate = 0
    l_rate = b.v_surr_charge_rate_max[nd]
    if (not (((b.v_has_surr_charge_schedule[nd]) != (<i64>0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    return l_rate

cdef inline double lazy_constant_surr_charge_rate_max(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_surr_charge_rate_max:
        s.k_surr_charge_rate_max = constant_surr_charge_rate_max(b, nd, s, 0)
        s.ready_surr_charge_rate_max = True
    return s.k_surr_charge_rate_max

cdef inline double constant_wd_pp_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_wd_pp[nd]

cdef inline i64 constant_duration_mth_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_duration_mth[nd]

cdef inline double constant_policy_count(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_count[nd]

cdef inline double constant_pols_if_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.k_duration_mth_init) > (<i64>0)) else 0.0)

cdef inline i64 constant_age_at_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_age_at_entry[nd]

cdef inline i64 constant_omega_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>((<i64>(<u64>(<i64>121) - <u64>(s.k_age_at_entry)))) + <u64>(<i64>1))))))

cdef inline i64 constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_n = 0
    if ((s.k_omega_mth) <= (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 2
        return 0
    l_n = (<i64>(<u64>(s.k_omega_mth) - <u64>(s.k_duration_mth_init)))
    if ((l_n) <= (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 2
        return 0
    if ((s.k_age_at_entry) < (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 2
        return 0
    if ((s.k_age_at_entry) > (<i64>85)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 2
        return 0
    return l_n

cdef inline i64 lazy_constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_proj_len:
        s.k_proj_len = constant_proj_len(b, nd, s, 0)
        s.ready_proj_len = True
    return s.k_proj_len

cdef inline i64 constant_t_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_i(<i64>0, (<i64>(0 - <u64>(s.k_duration_mth_init))))

cdef inline i64 constant_coi_schedule(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_coi_schedule[nd]

cdef inline i64 constant_coi_rate_last_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_coi_rate_last_years[1 * ix_(&s.err, s.k_coi_schedule, 2)]) < (<i64>1)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 3
        return 0
    return b.v_coi_rate_last_years[1 * ix_(&s.err, s.k_coi_schedule, 2)]

cdef inline i64 lazy_constant_coi_rate_last_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_coi_rate_last_year:
        s.k_coi_rate_last_year = constant_coi_rate_last_year(b, nd, s, 0)
        s.ready_coi_rate_last_year = True
    return s.k_coi_rate_last_year

cdef inline double constant_class_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_class_factor[nd]

cdef inline double constant_fa_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_fa_pp_init[nd]

cdef inline double constant_surr_charge_runoff_years(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_years = 0
    l_years = b.v_surr_charge_runoff_years[nd]
    if (not (((b.v_has_surr_charge_schedule[nd]) != (<i64>0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 4
        return 0
    return l_years

cdef inline double lazy_constant_surr_charge_runoff_years(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_surr_charge_runoff_years:
        s.k_surr_charge_runoff_years = constant_surr_charge_runoff_years(b, nd, s, 0)
        s.ready_surr_charge_runoff_years = True
    return s.k_surr_charge_runoff_years

cdef inline bint constant_has_surr_charge(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_has_surr_charge[nd]) != (<i64>0))

cdef inline i64 constant_lapse_shock_month(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.k_has_surr_charge)):
        return <i64>-1
    return (<i64>(<u64>(<i64>12) * <u64>(f2i(lazy_constant_surr_charge_runoff_years(b, nd, s, 0)))))

cdef inline i64 lazy_constant_lapse_shock_month(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_lapse_shock_month:
        s.k_lapse_shock_month = constant_lapse_shock_month(b, nd, s, 0)
        s.ready_lapse_shock_month = True
    return s.k_lapse_shock_month

cdef inline bint constant_has_coi_rate_override_m1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_has_coi_rate_override_m1[nd]) != (<i64>0))

cdef inline double constant_load_prem_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_load_prem_rate[nd]

cdef inline double constant_corridor_override_m1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_corridor_override_m1[nd]

cdef inline double constant_premium_pp_ann(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_premium_pp_ann[nd]

cdef inline double constant_loan_bal_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_loan_bal_init[nd]

cdef inline bint constant_is_db_option_b(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_db_option_b[nd]) != (<i64>0))

cdef inline bint constant_has_corridor_override_m1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_has_corridor_override_m1[nd]) != (<i64>0))

cdef inline double constant_la_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_la_pp_init[nd]

cdef inline bint constant_is_db_option_a(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_db_option_a[nd]) != (<i64>0))

cdef inline bint constant_is_level_premium(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_level_premium[nd]) != (<i64>0))

cdef inline double constant_sum_assured(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_sum_assured[nd]

cdef inline double constant_units(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.k_sum_assured) / ((<double>(<i64>1000))))

cdef inline i64 constant_scenario_index(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_scenario_index[nd]

cdef inline double constant_alloc_fixed(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_alloc_fixed[nd]

cdef inline bint constant_is_gpt(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_gpt[nd]) != (<i64>0))

cdef inline double constant_coi_rate_override_m1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_coi_rate_override_m1[nd]

cdef inline double constant_sum_assured_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_sum_assured_init[nd]

cdef inline bint constant_is_single_premium(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_single_premium[nd]) != (<i64>0))

cdef inline i64 phase_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline i64 phase_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, s.v_duration_mth, <i64>12)

cdef inline i64 phase_age(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_age_at_entry) + <u64>(s.v_duration)))

cdef inline bint phase_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (s.v_duration_mth)) and ((s.v_duration_mth) < (s.k_omega_mth)))

cdef inline double phase_wd_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or ((s.v_age) >= (<i64>121))):
        return 0.0
    return s.k_wd_pp_mth

cdef inline double phase_wd_fee_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (25.0 if ((s.v_wd_pp) > ((<double>(<i64>0)))) else 0.0)

cdef inline double phase_sa_pp_at_0_BEF_PREM(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_bef = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return call_keyed_sa_pp_init(b, nd, s, t, <i64>0)
    l_bef = ((h_sa_pp_at_0_BEF_PREM(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (((call_keyed_alloc(b, nd, s, t, <i64>0)) * (call_pure_prem_to_av_pp(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))
    l_bef = ((l_bef) - (h_wd_sa_pp_0(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))
    l_bef = ((l_bef) - (h_mth_deduction_sa_pp_0(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))
    l_bef = ((((l_bef) * ((((<double>(<i64>1))) + (call_pure_gross_return_mth_0(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))) * ((((<double>(<i64>1))) - (((call_keyed_fund_expense_ann(b, nd, s, t, <i64>0)) / ((<double>(<i64>12))))))))
    return ((l_bef) * (0.999625))

cdef inline double phase_sa_pp_at_0_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_sa_pp_at_0_BEF_PREM) + (((call_keyed_alloc(b, nd, s, t, <i64>0)) * (cached_prem_to_av_pp(b, nd, s, t)))))

cdef inline double conditional_sa_pp_at_0_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_sa_pp_at_0_BEF_WD:
        s.v_sa_pp_at_0_BEF_WD = phase_sa_pp_at_0_BEF_WD(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_sa_pp_at_0_BEF_WD = True
    return s.v_sa_pp_at_0_BEF_WD

cdef inline double phase_fa_pp_at_BEF_PREM(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_bef = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return s.k_fa_pp_init
    l_bef = ((h_fa_pp_at_BEF_PREM(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (((s.k_alloc_fixed) * (call_pure_prem_to_av_pp(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))
    l_bef = ((l_bef) - (h_wd_fa_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))
    l_bef = ((l_bef) - (h_mth_deduction_fa_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))
    return ((l_bef) * ((((<double>(<i64>1))) + (h_fixed_return_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))

cdef inline double phase_fa_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_fa_pp_at_BEF_PREM) + (((s.k_alloc_fixed) * (cached_prem_to_av_pp(b, nd, s, t)))))

cdef inline double conditional_fa_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_fa_pp_at_BEF_WD:
        s.v_fa_pp_at_BEF_WD = phase_fa_pp_at_BEF_WD(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_fa_pp_at_BEF_WD = True
    return s.v_fa_pp_at_BEF_WD

cdef inline double phase_sa_pp_at_1_BEF_PREM(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_bef = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return call_keyed_sa_pp_init(b, nd, s, t, <i64>1)
    l_bef = ((h_sa_pp_at_1_BEF_PREM(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (((call_keyed_alloc(b, nd, s, t, <i64>1)) * (call_pure_prem_to_av_pp(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))
    l_bef = ((l_bef) - (h_wd_sa_pp_1(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))
    l_bef = ((l_bef) - (h_mth_deduction_sa_pp_1(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))
    l_bef = ((((l_bef) * ((((<double>(<i64>1))) + (call_pure_gross_return_mth_1(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))) * ((((<double>(<i64>1))) - (((call_keyed_fund_expense_ann(b, nd, s, t, <i64>1)) / ((<double>(<i64>12))))))))
    return ((l_bef) * (0.999625))

cdef inline double phase_sa_pp_at_1_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_sa_pp_at_1_BEF_PREM) + (((call_keyed_alloc(b, nd, s, t, <i64>1)) * (cached_prem_to_av_pp(b, nd, s, t)))))

cdef inline double conditional_sa_pp_at_1_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_sa_pp_at_1_BEF_WD:
        s.v_sa_pp_at_1_BEF_WD = phase_sa_pp_at_1_BEF_WD(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_sa_pp_at_1_BEF_WD = True
    return s.v_sa_pp_at_1_BEF_WD

cdef inline double phase_unloaned_av_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_av = 0
    l_av = 0.0
    l_av = ((l_av) + (conditional_sa_pp_at_0_BEF_WD(b, nd, s, t + (0))))
    l_av = ((l_av) + (conditional_sa_pp_at_1_BEF_WD(b, nd, s, t + (0))))
    return ((l_av) + (conditional_fa_pp_at_BEF_WD(b, nd, s, t + (0))))

cdef inline double phase_wd_sa_pp_0(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_den = 0
    cdef double l_share = 0
    l_den = s.v_unloaned_av_pp_at_BEF_WD
    l_share = (divc_d_(&s.err, conditional_sa_pp_at_0_BEF_WD(b, nd, s, t + (0)), l_den) if ((l_den) > ((<double>(<i64>0)))) else call_keyed_alloc(b, nd, s, t, <i64>0))
    return ((((s.v_wd_pp) + (s.v_wd_fee_pp))) * (l_share))

cdef inline double phase_sa_pp_at_0_BEF_FEE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((conditional_sa_pp_at_0_BEF_WD(b, nd, s, t + (0))) - (s.v_wd_sa_pp_0))

cdef inline double phase_wd_fa_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_den = 0
    cdef double l_share = 0
    l_den = s.v_unloaned_av_pp_at_BEF_WD
    l_share = (divc_d_(&s.err, conditional_fa_pp_at_BEF_WD(b, nd, s, t + (0)), l_den) if ((l_den) > ((<double>(<i64>0)))) else s.k_alloc_fixed)
    return ((((s.v_wd_pp) + (s.v_wd_fee_pp))) * (l_share))

cdef inline double phase_fa_pp_at_BEF_FEE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((conditional_fa_pp_at_BEF_WD(b, nd, s, t + (0))) - (s.v_wd_fa_pp))

cdef inline double phase_wd_sa_pp_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_den = 0
    cdef double l_share = 0
    l_den = s.v_unloaned_av_pp_at_BEF_WD
    l_share = (divc_d_(&s.err, conditional_sa_pp_at_1_BEF_WD(b, nd, s, t + (0)), l_den) if ((l_den) > ((<double>(<i64>0)))) else call_keyed_alloc(b, nd, s, t, <i64>1))
    return ((((s.v_wd_pp) + (s.v_wd_fee_pp))) * (l_share))

cdef inline double phase_sa_pp_at_1_BEF_FEE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((conditional_sa_pp_at_1_BEF_WD(b, nd, s, t + (0))) - (s.v_wd_sa_pp_1))

cdef inline double phase_unloaned_av_pp_at_BEF_FEE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_av = 0
    l_av = 0.0
    l_av = ((l_av) + (s.v_sa_pp_at_0_BEF_FEE))
    l_av = ((l_av) + (s.v_sa_pp_at_1_BEF_FEE))
    return ((l_av) + (s.v_fa_pp_at_BEF_FEE))

cdef inline double phase_rider_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return 0.0

cdef inline double phase_maint_fee_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or ((s.v_age) >= (<i64>121))):
        return 0.0
    return ((((10.0) + (((0.2) * (s.k_units))))) + (s.v_rider_charge_pp))

cdef inline double phase_la_pp_at_BEF_FEE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return s.k_la_pp_init
    return ((h_la_pp_at_BEF_PREM(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) * ((((<double>(<i64>1))) + (h_loan_cr_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))

cdef inline double phase_av_pp_at_BEF_FEE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_unloaned_av_pp_at_BEF_FEE) + (s.v_la_pp_at_BEF_FEE))

cdef inline double phase_db_corridor_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((cached_corridor_factor(b, nd, s, t)) * (s.v_av_pp_at_BEF_FEE))

cdef inline double conditional_db_corridor_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_db_corridor_pp:
        s.v_db_corridor_pp = phase_db_corridor_pp(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_db_corridor_pp = True
    return s.v_db_corridor_pp

cdef inline double phase_la_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return s.k_la_pp_init
    return ((h_la_pp_at_BEF_PREM(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) * ((((<double>(<i64>1))) + (h_loan_cr_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))

cdef inline double phase_av_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_unloaned_av_pp_at_BEF_WD) + (s.v_la_pp_at_BEF_WD))

cdef inline double phase_face_reduction_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_av = 0
    cdef double l_face = 0
    if ((not (s.k_is_db_option_a)) or ((s.v_wd_pp) <= ((<double>(<i64>0))))):
        return 0.0
    l_av = s.v_av_pp_at_BEF_WD
    if ((l_av) <= ((<double>(<i64>0)))):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_face = h_sum_assured_at(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        if ((s.k_duration_mth_init) > (<i64>0)):
            l_face = s.k_sum_assured_init
        else:
            l_face = s.k_sum_assured
    return divc_d_(&s.err, ((l_face) * (s.v_wd_pp)), l_av)

cdef inline double phase_sum_assured_at(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((t) > (s.k_t_entry)):
        l_prev = h_sum_assured_at(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    else:
        if ((s.k_duration_mth_init) > (<i64>0)):
            l_prev = s.k_sum_assured_init
        else:
            l_prev = s.k_sum_assured
    return max_d(0.0, ((l_prev) - (s.v_face_reduction_pp)))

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
                s.cell_error = 5
            return 0
    return max_d(l_opt, conditional_db_corridor_pp(b, nd, s, t + (0)))

cdef inline double conditional_db_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_db_pp:
        s.v_db_pp = phase_db_pp(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_db_pp = True
    return s.v_db_pp

cdef inline double phase_net_amt_at_risk(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0, ((conditional_db_pp(b, nd, s, t + (0))) - (s.v_av_pp_at_BEF_FEE)))

cdef inline double phase_coi_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or ((s.v_age) >= (<i64>121))):
        return 0.0
    return ((((cached_coi_rate(b, nd, s, t)) / ((<double>(<i64>1000))))) * (s.v_net_amt_at_risk))

cdef inline double conditional_coi_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_coi_pp:
        s.v_coi_pp = phase_coi_pp(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_coi_pp = True
    return s.v_coi_pp

cdef inline double phase_mth_deduction_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_maint_fee_pp) + (conditional_coi_pp(b, nd, s, t + (0))))

cdef inline double phase_mth_deduction_sa_pp_0(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_den = 0
    cdef double l_share = 0
    l_den = s.v_unloaned_av_pp_at_BEF_FEE
    l_share = (divc_d_(&s.err, s.v_sa_pp_at_0_BEF_FEE, l_den) if ((l_den) > ((<double>(<i64>0)))) else call_keyed_alloc(b, nd, s, t, <i64>0))
    return ((s.v_mth_deduction_pp) * (l_share))

cdef inline double phase_sa_pp_at_0_BEF_INV(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_sa_pp_at_0_BEF_FEE) - (s.v_mth_deduction_sa_pp_0))

cdef inline double phase_pols_new_biz(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.v_duration_mth) == (<i64>0)) else 0.0)

cdef inline double phase_pols_if_at_BEF_NB(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev = 0
    cdef double l_q = 0
    if (not ((((<i64>0) <= (s.v_duration_mth)) and ((s.v_duration_mth) <= (s.k_omega_mth))))):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return s.k_pols_if_init
    l_prev = ((h_pols_if_at_BEF_NB(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (h_pols_new_biz(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))
    l_q = h_mort_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    return ((((l_prev) - (((l_prev) * (l_q))))) - (((((l_prev) * ((((<double>(<i64>1))) - (l_q))))) * (call_pure_lapse_rate_mth(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))

cdef inline double phase_pols_if_at_BEF_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_pols_if_at_BEF_NB) + (s.v_pols_new_biz))

cdef inline double phase_pols_if(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_pols_if_at_BEF_DECR

cdef inline double phase_mort_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_q = 0
    if (not (s.v_is_active)):
        return 0.0
    l_q = ((((call_keyed_mort_rate_base_at(b, nd, s, t, s.v_age)) * (s.k_class_factor))) * (1.0))
    return min_d(l_q, 1.0)

cdef inline double phase_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<double>(<i64>1))) - (pow_d_(&s.err, (((<double>(<i64>1))) - (s.v_mort_rate)), 0.08333333333333333)))

cdef inline double phase_pols_lapse(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return ((((s.v_pols_if) * ((((<double>(<i64>1))) - (s.v_mort_rate_mth))))) * (cached_lapse_rate_mth(b, nd, s, t)))

cdef inline double conditional_pols_lapse(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_pols_lapse:
        s.v_pols_lapse = phase_pols_lapse(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_pols_lapse = True
    return s.v_pols_lapse

cdef inline double phase_loan_bal_pp_at_BEF_PREM(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return s.k_loan_bal_init
    return ((h_loan_bal_pp_at_BEF_PREM(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) * ((((<double>(<i64>1))) + (h_loan_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))

cdef inline double phase_mth_deduction_sa_pp_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_den = 0
    cdef double l_share = 0
    l_den = s.v_unloaned_av_pp_at_BEF_FEE
    l_share = (divc_d_(&s.err, s.v_sa_pp_at_1_BEF_FEE, l_den) if ((l_den) > ((<double>(<i64>0)))) else call_keyed_alloc(b, nd, s, t, <i64>1))
    return ((s.v_mth_deduction_pp) * (l_share))

cdef inline double phase_sa_pp_at_1_BEF_INV(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_sa_pp_at_1_BEF_FEE) - (s.v_mth_deduction_sa_pp_1))

cdef inline double phase_sa_pp_at_1_BEF_ME(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return ((((s.v_sa_pp_at_1_BEF_INV) * ((((<double>(<i64>1))) + (cached_gross_return_mth_1(b, nd, s, t)))))) * ((((<double>(<i64>1))) - (((call_keyed_fund_expense_ann(b, nd, s, t, <i64>1)) / ((<double>(<i64>12))))))))

cdef inline double conditional_sa_pp_at_1_BEF_ME(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_sa_pp_at_1_BEF_ME:
        s.v_sa_pp_at_1_BEF_ME = phase_sa_pp_at_1_BEF_ME(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_sa_pp_at_1_BEF_ME = True
    return s.v_sa_pp_at_1_BEF_ME

cdef inline double phase_sa_pp_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((conditional_sa_pp_at_1_BEF_ME(b, nd, s, t + (0))) * (0.999625))

cdef inline double phase_loan_cr_rate_ann(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return 0.01

cdef inline double phase_loan_cr_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((pow_d_(&s.err, (((<double>(<i64>1))) + (s.v_loan_cr_rate_ann)), 0.08333333333333333)) - ((<double>(<i64>1))))

cdef inline double phase_la_pp_at_BEF_PREM(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return s.k_la_pp_init
    return ((h_la_pp_at_BEF_PREM(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) * ((((<double>(<i64>1))) + (h_loan_cr_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))

cdef inline double phase_la_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_la_pp_at_BEF_PREM) * ((((<double>(<i64>1))) + (s.v_loan_cr_rate_mth))))

cdef inline double phase_mth_deduction_fa_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_den = 0
    cdef double l_share = 0
    l_den = s.v_unloaned_av_pp_at_BEF_FEE
    l_share = (divc_d_(&s.err, s.v_fa_pp_at_BEF_FEE, l_den) if ((l_den) > ((<double>(<i64>0)))) else s.k_alloc_fixed)
    return ((s.v_mth_deduction_pp) * (l_share))

cdef inline double phase_fa_pp_at_BEF_INV(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_fa_pp_at_BEF_FEE) - (s.v_mth_deduction_fa_pp))

cdef inline double phase_crediting_rate_ann(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.01, 0.01)

cdef inline double phase_fixed_return_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((pow_d_(&s.err, (((<double>(<i64>1))) + (s.v_crediting_rate_ann)), 0.08333333333333333)) - ((<double>(<i64>1))))

cdef inline double phase_fa_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_fa_pp_at_BEF_INV) * ((((<double>(<i64>1))) + (s.v_fixed_return_mth))))

cdef inline double phase_sa_pp_at_0_BEF_ME(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return ((((s.v_sa_pp_at_0_BEF_INV) * ((((<double>(<i64>1))) + (cached_gross_return_mth_0(b, nd, s, t)))))) * ((((<double>(<i64>1))) - (((call_keyed_fund_expense_ann(b, nd, s, t, <i64>0)) / ((<double>(<i64>12))))))))

cdef inline double conditional_sa_pp_at_0_BEF_ME(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_sa_pp_at_0_BEF_ME:
        s.v_sa_pp_at_0_BEF_ME = phase_sa_pp_at_0_BEF_ME(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_sa_pp_at_0_BEF_ME = True
    return s.v_sa_pp_at_0_BEF_ME

cdef inline double phase_sa_pp_0(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((conditional_sa_pp_at_0_BEF_ME(b, nd, s, t + (0))) * (0.999625))

cdef inline double phase_av_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_av = 0
    l_av = 0.0
    l_av = ((l_av) + (s.v_sa_pp_0))
    l_av = ((l_av) + (s.v_sa_pp_1))
    return ((((l_av) + (s.v_fa_pp))) + (s.v_la_pp))

cdef inline double phase_db_pp_eom(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_av = 0
    cdef double l_opt = 0
    if (not (s.v_is_active)):
        return 0.0
    l_av = s.v_av_pp
    if s.k_is_db_option_a:
        l_opt = s.v_sum_assured_at
    else:
        if s.k_is_db_option_b:
            l_opt = ((s.v_sum_assured_at) + (l_av))
        else:
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 6
            return 0
    return max_d(l_opt, ((cached_corridor_factor(b, nd, s, t)) * (l_av)))

cdef inline double conditional_db_pp_eom(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_db_pp_eom:
        s.v_db_pp_eom = phase_db_pp_eom(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_db_pp_eom = True
    return s.v_db_pp_eom

cdef inline double phase_pols_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((s.v_pols_if) * (s.v_mort_rate_mth)) if s.v_is_active else 0.0)

cdef inline i64 phase_policy_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.v_duration) + <u64>(<i64>1)))

cdef inline double phase_loan_rate_ann(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    if ((s.v_policy_year) < (<i64>10)):
        return 0.02
    return 0.0105

cdef inline double phase_loan_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((pow_d_(&s.err, (((<double>(<i64>1))) + (s.v_loan_rate_ann)), 0.08333333333333333)) - ((<double>(<i64>1))))

cdef inline double phase_loan_bal_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_loan_bal_pp_at_BEF_PREM) * ((((<double>(<i64>1))) + (s.v_loan_rate_mth))))

cdef inline double phase_claim_pp_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((conditional_db_pp_eom(b, nd, s, t + (0))) - (s.v_loan_bal_pp))

cdef inline double phase_claims_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_claim_pp_DEATH) * (s.v_pols_death))

cdef inline double phase_csv_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0, ((s.v_av_pp) - (cached_surr_charge_pp(b, nd, s, t))))

cdef inline double conditional_csv_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_csv_pp:
        s.v_csv_pp = phase_csv_pp(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_csv_pp = True
    return s.v_csv_pp

cdef inline double phase_ncsv_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0, ((conditional_csv_pp(b, nd, s, t + (0))) - (s.v_loan_bal_pp)))

cdef inline double phase_claim_pp_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_ncsv_pp

cdef inline double phase_claims_lapse(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_claim_pp_LAPSE) * (conditional_pols_lapse(b, nd, s, t + (0))))

cdef inline double phase_claims(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((0.0) + (s.v_claims_death))) + (s.v_claims_lapse))

cdef inline double phase_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return pow_d_(&s.err, 1.0, (<double>(floordiv_i_(&s.err, t, <i64>12))))

cdef inline double phase_expenses(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_acq = 0
    if (not (s.v_is_active)):
        return 0.0
    l_acq = (0.0 if ((s.v_duration_mth) == (<i64>0)) else 0.0)
    return ((((l_acq) + (((6.25) * (s.v_inflation_factor))))) * (s.v_pols_if))

cdef inline double phase_claim_pp_WITHDRAWAL(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_wd_pp

cdef inline double phase_withdrawals(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_claim_pp_WITHDRAWAL) * (s.v_pols_if))

cdef inline double phase_premiums(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((cached_premium_pp(b, nd, s, t)) * (s.v_pols_if))

cdef inline double phase_premium_taxes(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((0.02) * (s.v_premiums))

cdef inline double phase_net_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((((((s.v_premiums) - (s.v_claims))) - (s.v_withdrawals))) - (s.v_expenses))) - (s.v_premium_taxes))

cdef inline i64 call_pure_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline i64 call_pure_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, call_pure_duration_mth(b, nd, s, t), <i64>12)

cdef inline i64 call_pure_age(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_age_at_entry) + <u64>(call_pure_duration(b, nd, s, t))))

cdef inline bint call_pure_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (call_pure_duration_mth(b, nd, s, t))) and ((call_pure_duration_mth(b, nd, s, t)) < (s.k_omega_mth)))

cdef inline i64 call_pure_policy_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(call_pure_duration(b, nd, s, t)) + <u64>(<i64>1)))

cdef inline double call_pure_lapse_rate_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (call_keyed_lapse_rate_base_py(b, nd, s, t, call_pure_policy_year(b, nd, s, t)) if call_pure_is_active(b, nd, s, t) else 0.0)

cdef inline double cached_lapse_rate_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_lapse_rate_base != t:
        s.value_lapse_rate_base = call_pure_lapse_rate_base(b, nd, s, t)
        s.time_lapse_rate_base = t
    return s.value_lapse_rate_base

cdef inline double call_pure_coi_rate_guar(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (call_keyed_coi_rate_guar_at(b, nd, s, t, call_pure_policy_year(b, nd, s, t)) if call_pure_is_active(b, nd, s, t) else 0.0)

cdef inline double cached_coi_rate_guar(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_coi_rate_guar != t:
        s.value_coi_rate_guar = call_pure_coi_rate_guar(b, nd, s, t)
        s.time_coi_rate_guar = t
    return s.value_coi_rate_guar

cdef inline double call_pure_coi_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    if (((t) == (<i64>0)) and s.k_has_coi_rate_override_m1):
        return min_d(min_d(s.k_coi_rate_override_m1, cached_coi_rate_guar(b, nd, s, t)), 83.34)
    return call_keyed_coi_rate_at(b, nd, s, t, call_pure_policy_year(b, nd, s, t))

cdef inline double cached_coi_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_coi_rate != t:
        s.value_coi_rate = call_pure_coi_rate(b, nd, s, t)
        s.time_coi_rate = t
    return s.value_coi_rate

cdef inline double call_pure_surr_charge_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_init = 0
    cdef double l_yrs = 0
    if ((not (call_pure_is_active(b, nd, s, t))) or (not (s.k_has_surr_charge))):
        return 0.0
    l_init = lazy_constant_surr_charge_rate_max(b, nd, s, 0)
    l_yrs = lazy_constant_surr_charge_runoff_years(b, nd, s, 0)
    return max_d(0.0, divc_d_(&s.err, ((l_init) * (((((l_yrs) + ((<double>(<i64>1))))) - ((<double>(call_pure_policy_year(b, nd, s, t))))))), l_yrs))

cdef inline double cached_surr_charge_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_surr_charge_rate != t:
        s.value_surr_charge_rate = call_pure_surr_charge_rate(b, nd, s, t)
        s.time_surr_charge_rate = t
    return s.value_surr_charge_rate

cdef inline double call_pure_lapse_rate_sc_mult(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (call_pure_is_active(b, nd, s, t))):
        return 1.0
    if (not (s.k_has_surr_charge)):
        return 1.0
    if ((call_pure_duration_mth(b, nd, s, t)) == (lazy_constant_lapse_shock_month(b, nd, s, 0))):
        return 1.0
    return 1.0

cdef inline double cached_lapse_rate_sc_mult(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_lapse_rate_sc_mult != t:
        s.value_lapse_rate_sc_mult = call_pure_lapse_rate_sc_mult(b, nd, s, t)
        s.time_lapse_rate_sc_mult = t
    return s.value_lapse_rate_sc_mult

cdef inline double call_pure_corridor_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.k_is_gpt)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 7
        return 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    if (((t) == (<i64>0)) and s.k_has_corridor_override_m1):
        return s.k_corridor_override_m1
    return call_keyed_corridor_factor_at(b, nd, s, t, call_pure_age(b, nd, s, t))

cdef inline double cached_corridor_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_corridor_factor != t:
        s.value_corridor_factor = call_pure_corridor_factor(b, nd, s, t)
        s.time_corridor_factor = t
    return s.value_corridor_factor

cdef inline double call_pure_prem_persistency(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    return 1.0

cdef inline double call_pure_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (call_pure_is_active(b, nd, s, t))) or ((call_pure_age(b, nd, s, t)) >= (<i64>121))):
        return 0.0
    if s.k_is_single_premium:
        return (s.k_premium_pp_ann if ((call_pure_duration_mth(b, nd, s, t)) == (<i64>0)) else 0.0)
    else:
        if s.k_is_level_premium:
            return ((((s.k_premium_pp_ann) / ((<double>(<i64>12))))) * (call_pure_prem_persistency(b, nd, s, t)))
        else:
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 8
            return 0

cdef inline double cached_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_premium_pp != t:
        s.value_premium_pp = call_pure_premium_pp(b, nd, s, t)
        s.time_premium_pp = t
    return s.value_premium_pp

cdef inline double call_pure_gross_return_mth_0(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_first = 0
    cdef i64 l_last = 0
    l_last = call_keyed_scenario_last_mth(b, nd, s, t, <i64>0)
    l_first = b.v_scenario_first_mths[1 * ix_(&s.err, s.k_scenario_index, 3) + 1 * 3 * ix_(&s.err, <i64>0, 2)]
    if ((t) < (l_first)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 9
        return 0
    if (((t) > (b.v_return_horizon_mth)) or ((l_last) < (l_first))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 9
        return 0
    return b.v_gross_return_array[1 * ix_(&s.err, s.k_scenario_index, 3) + 1 * 3 * ix_(&s.err, <i64>0, 2) + 1 * 3 * 2 * ix_(&s.err, min_i(t, l_last), 2)]

cdef inline double cached_gross_return_mth_0(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_gross_return_mth_0 != t:
        s.value_gross_return_mth_0 = call_pure_gross_return_mth_0(b, nd, s, t)
        s.time_gross_return_mth_0 = t
    return s.value_gross_return_mth_0

cdef inline double call_pure_surr_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((cached_surr_charge_rate(b, nd, s, t)) * (s.k_units))

cdef inline double cached_surr_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_surr_charge_pp != t:
        s.value_surr_charge_pp = call_pure_surr_charge_pp(b, nd, s, t)
        s.time_surr_charge_pp = t
    return s.value_surr_charge_pp

cdef inline double call_pure_lapse_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<double>(<i64>1))) - (pow_d_(&s.err, (((<double>(<i64>1))) - (cached_lapse_rate(b, nd, s, t))), 0.08333333333333333)))

cdef inline double cached_lapse_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_lapse_rate_mth != t:
        s.value_lapse_rate_mth = call_pure_lapse_rate_mth(b, nd, s, t)
        s.time_lapse_rate_mth = t
    return s.value_lapse_rate_mth

cdef inline double call_pure_lapse_rate_dyn_mult(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return 1.0

cdef inline double call_pure_lapse_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((cached_lapse_rate_base(b, nd, s, t)) * (cached_lapse_rate_sc_mult(b, nd, s, t)))) * (call_pure_lapse_rate_dyn_mult(b, nd, s, t)))

cdef inline double cached_lapse_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_lapse_rate != t:
        s.value_lapse_rate = call_pure_lapse_rate(b, nd, s, t)
        s.time_lapse_rate = t
    return s.value_lapse_rate

cdef inline double call_pure_prem_to_av_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((cached_premium_pp(b, nd, s, t)) * ((((<double>(<i64>1))) - (s.k_load_prem_rate))))

cdef inline double cached_prem_to_av_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_prem_to_av_pp != t:
        s.value_prem_to_av_pp = call_pure_prem_to_av_pp(b, nd, s, t)
        s.time_prem_to_av_pp = t
    return s.value_prem_to_av_pp

cdef inline double call_pure_gross_return_mth_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_first = 0
    cdef i64 l_last = 0
    l_last = call_keyed_scenario_last_mth(b, nd, s, t, <i64>1)
    l_first = b.v_scenario_first_mths[1 * ix_(&s.err, s.k_scenario_index, 3) + 1 * 3 * ix_(&s.err, <i64>1, 2)]
    if ((t) < (l_first)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 10
        return 0
    if (((t) > (b.v_return_horizon_mth)) or ((l_last) < (l_first))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 10
        return 0
    return b.v_gross_return_array[1 * ix_(&s.err, s.k_scenario_index, 3) + 1 * 3 * ix_(&s.err, <i64>1, 2) + 1 * 3 * 2 * ix_(&s.err, min_i(t, l_last), 2)]

cdef inline double cached_gross_return_mth_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_gross_return_mth_1 != t:
        s.value_gross_return_mth_1 = call_pure_gross_return_mth_1(b, nd, s, t)
        s.time_gross_return_mth_1 = t
    return s.value_gross_return_mth_1

cdef inline double call_keyed_mort_rate_base_at(Book *b, i64 nd, State *s, i64 t, i64 p_a) noexcept nogil:
    cdef i64 l_last = 0
    l_last = b.v_mort_age_last
    p_a = min_i(max_i(p_a, b.v_mort_age_first), l_last)
    return b.v_mort_table_array[1 * ix_(&s.err, p_a, 122)]

cdef inline double call_keyed_lapse_rate_base_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_last = 0
    l_last = b.v_lapse_last_year
    if ((p_y) < (<i64>1)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 11
        return 0
    return b.v_lapse_rate_array[1 * ix_(&s.err, min_i(p_y, l_last), 12)]

cdef inline double call_keyed_coi_rate_at(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef double l_rate = 0
    l_rate = ((0.5) * (call_keyed_coi_rate_guar_at(b, nd, s, t, p_y)))
    return min_d(min_d(l_rate, call_keyed_coi_rate_guar_at(b, nd, s, t, p_y)), 83.34)

cdef inline double call_keyed_coi_rate_guar_at(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_last = 0
    l_last = lazy_constant_coi_rate_last_year(b, nd, s, 0)
    if ((p_y) < (<i64>1)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 12
        return 0
    return min_d(b.v_coi_rate_array[1 * ix_(&s.err, s.k_coi_schedule, 2) + 1 * 2 * ix_(&s.err, min_i(p_y, l_last), 78)], 83.34)

cdef inline double call_keyed_corridor_factor_at(Book *b, i64 nd, State *s, i64 t, i64 p_a) noexcept nogil:
    cdef i64 l_last = 0
    l_last = b.v_corridor_age_last
    p_a = min_i(max_i(p_a, b.v_corridor_age_first), l_last)
    return b.v_corridor_factor_array[1 * ix_(&s.err, p_a, 122)]

cdef inline double call_keyed_alloc(Book *b, i64 nd, State *s, i64 t, i64 p_i) noexcept nogil:
    if (not ((((<i64>0) <= (p_i)) and ((p_i) < (<i64>2))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 13
        return 0
    return b.v_alloc[nd + b.nrows * ix_(&s.err, p_i, 2)]

cdef inline double call_keyed_sa_pp_init(Book *b, i64 nd, State *s, i64 t, i64 p_i) noexcept nogil:
    if (not ((((<i64>0) <= (p_i)) and ((p_i) < (<i64>2))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 14
        return 0
    return b.v_sa_pp_init[nd + b.nrows * ix_(&s.err, p_i, 2)]

cdef inline double call_keyed_fund_expense_ann(Book *b, i64 nd, State *s, i64 t, i64 p_i) noexcept nogil:
    if (not ((((<i64>0) <= (p_i)) and ((p_i) < (<i64>2))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 15
        return 0
    return b.v_fund_expense_ann[1 * ix_(&s.err, p_i, 2)]

cdef inline i64 call_keyed_scenario_last_mth(Book *b, i64 nd, State *s, i64 t, i64 p_i) noexcept nogil:
    if (not ((((<i64>0) <= (p_i)) and ((p_i) < (<i64>2))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 16
        return 0
    return b.v_scenario_last_mths[1 * ix_(&s.err, s.k_scenario_index, 3) + 1 * 3 * ix_(&s.err, p_i, 2)]

cdef inline void initialize(Book *b, i64 nd, State *s, i64 horizon) noexcept nogil:
    s.err = 0
    s.cell_error = 0
    s.time_lapse_rate_base = -1
    s.time_coi_rate_guar = -1
    s.time_coi_rate = -1
    s.time_surr_charge_rate = -1
    s.time_lapse_rate_sc_mult = -1
    s.time_corridor_factor = -1
    s.time_premium_pp = -1
    s.time_gross_return_mth_0 = -1
    s.time_surr_charge_pp = -1
    s.time_lapse_rate_mth = -1
    s.time_lapse_rate = -1
    s.time_prem_to_av_pp = -1
    s.time_gross_return_mth_1 = -1
    s.ready_surr_charge_rate_max = False
    s.ready_proj_len = False
    s.ready_coi_rate_last_year = False
    s.ready_surr_charge_runoff_years = False
    s.ready_lapse_shock_month = False
    s.k_wd_pp_mth = constant_wd_pp_mth(b, nd, s, 0)
    s.k_duration_mth_init = constant_duration_mth_init(b, nd, s, 0)
    s.k_policy_count = constant_policy_count(b, nd, s, 0)
    s.k_pols_if_init = constant_pols_if_init(b, nd, s, 0)
    s.k_age_at_entry = constant_age_at_entry(b, nd, s, 0)
    s.k_omega_mth = constant_omega_mth(b, nd, s, 0)
    s.k_t_entry = constant_t_entry(b, nd, s, 0)
    s.k_coi_schedule = constant_coi_schedule(b, nd, s, 0)
    s.k_class_factor = constant_class_factor(b, nd, s, 0)
    s.k_fa_pp_init = constant_fa_pp_init(b, nd, s, 0)
    s.k_has_surr_charge = constant_has_surr_charge(b, nd, s, 0)
    s.k_has_coi_rate_override_m1 = constant_has_coi_rate_override_m1(b, nd, s, 0)
    s.k_load_prem_rate = constant_load_prem_rate(b, nd, s, 0)
    s.k_corridor_override_m1 = constant_corridor_override_m1(b, nd, s, 0)
    s.k_premium_pp_ann = constant_premium_pp_ann(b, nd, s, 0)
    s.k_loan_bal_init = constant_loan_bal_init(b, nd, s, 0)
    s.k_is_db_option_b = constant_is_db_option_b(b, nd, s, 0)
    s.k_has_corridor_override_m1 = constant_has_corridor_override_m1(b, nd, s, 0)
    s.k_la_pp_init = constant_la_pp_init(b, nd, s, 0)
    s.k_is_db_option_a = constant_is_db_option_a(b, nd, s, 0)
    s.k_is_level_premium = constant_is_level_premium(b, nd, s, 0)
    s.k_sum_assured = constant_sum_assured(b, nd, s, 0)
    s.k_units = constant_units(b, nd, s, 0)
    s.k_scenario_index = constant_scenario_index(b, nd, s, 0)
    s.k_alloc_fixed = constant_alloc_fixed(b, nd, s, 0)
    s.k_is_gpt = constant_is_gpt(b, nd, s, 0)
    s.k_coi_rate_override_m1 = constant_coi_rate_override_m1(b, nd, s, 0)
    s.k_sum_assured_init = constant_sum_assured_init(b, nd, s, 0)
    s.k_is_single_premium = constant_is_single_premium(b, nd, s, 0)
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
        out[2 * horizon + tick - 0] = s.v_age
    if 0 <= tick - 0 < s.length:
        out[3 * horizon + tick - 0] = s.v_is_active
    if 0 <= tick - 0 < s.length:
        out[4 * horizon + tick - 0] = s.v_policy_year

cdef void project(Book *b, State *s, i64 nd, i64 horizon, double *out,
                  i64 *decisions) noexcept nogil:
    cdef i64 t, _mx_loop_N, _mx_loop_c0
    initialize(b, nd, s, horizon)
    if s.err:
        return
    _mx_loop_N = s.length
    for _mx_loop_c0 in range(0, _mx_loop_N, 1):
        s.done_coi_pp = False
        s.done_csv_pp = False
        s.done_db_corridor_pp = False
        s.done_db_pp = False
        s.done_db_pp_eom = False
        s.done_fa_pp_at_BEF_WD = False
        s.done_pols_lapse = False
        s.done_sa_pp_at_0_BEF_ME = False
        s.done_sa_pp_at_0_BEF_WD = False
        s.done_sa_pp_at_1_BEF_ME = False
        s.done_sa_pp_at_1_BEF_WD = False
        t = _mx_loop_c0
        s.v_duration_mth = phase_duration_mth(b, nd, s, t)
        t = _mx_loop_c0
        s.v_duration = phase_duration(b, nd, s, t)
        t = _mx_loop_c0
        s.v_age = phase_age(b, nd, s, t)
        t = _mx_loop_c0
        s.v_is_active = phase_is_active(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_pp = phase_wd_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_fee_pp = phase_wd_fee_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_sa_pp_at_0_BEF_PREM = phase_sa_pp_at_0_BEF_PREM(b, nd, s, t)
        s.r_sa_pp_at_0_BEF_PREM[t & 1] = s.v_sa_pp_at_0_BEF_PREM
        t = _mx_loop_c0
        s.v_fa_pp_at_BEF_PREM = phase_fa_pp_at_BEF_PREM(b, nd, s, t)
        s.r_fa_pp_at_BEF_PREM[t & 1] = s.v_fa_pp_at_BEF_PREM
        t = _mx_loop_c0
        s.v_sa_pp_at_1_BEF_PREM = phase_sa_pp_at_1_BEF_PREM(b, nd, s, t)
        s.r_sa_pp_at_1_BEF_PREM[t & 1] = s.v_sa_pp_at_1_BEF_PREM
        t = _mx_loop_c0
        s.v_unloaned_av_pp_at_BEF_WD = phase_unloaned_av_pp_at_BEF_WD(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_sa_pp_0 = phase_wd_sa_pp_0(b, nd, s, t)
        s.r_wd_sa_pp_0[t & 1] = s.v_wd_sa_pp_0
        t = _mx_loop_c0
        s.v_sa_pp_at_0_BEF_FEE = phase_sa_pp_at_0_BEF_FEE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_fa_pp = phase_wd_fa_pp(b, nd, s, t)
        s.r_wd_fa_pp[t & 1] = s.v_wd_fa_pp
        t = _mx_loop_c0
        s.v_fa_pp_at_BEF_FEE = phase_fa_pp_at_BEF_FEE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_sa_pp_1 = phase_wd_sa_pp_1(b, nd, s, t)
        s.r_wd_sa_pp_1[t & 1] = s.v_wd_sa_pp_1
        t = _mx_loop_c0
        s.v_sa_pp_at_1_BEF_FEE = phase_sa_pp_at_1_BEF_FEE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_unloaned_av_pp_at_BEF_FEE = phase_unloaned_av_pp_at_BEF_FEE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_rider_charge_pp = phase_rider_charge_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_maint_fee_pp = phase_maint_fee_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_la_pp_at_BEF_FEE = phase_la_pp_at_BEF_FEE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_av_pp_at_BEF_FEE = phase_av_pp_at_BEF_FEE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_la_pp_at_BEF_WD = phase_la_pp_at_BEF_WD(b, nd, s, t)
        t = _mx_loop_c0
        s.v_av_pp_at_BEF_WD = phase_av_pp_at_BEF_WD(b, nd, s, t)
        t = _mx_loop_c0
        s.v_face_reduction_pp = phase_face_reduction_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_sum_assured_at = phase_sum_assured_at(b, nd, s, t)
        s.r_sum_assured_at[t & 1] = s.v_sum_assured_at
        t = _mx_loop_c0
        s.v_net_amt_at_risk = phase_net_amt_at_risk(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mth_deduction_pp = phase_mth_deduction_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mth_deduction_sa_pp_0 = phase_mth_deduction_sa_pp_0(b, nd, s, t)
        s.r_mth_deduction_sa_pp_0[t & 1] = s.v_mth_deduction_sa_pp_0
        t = _mx_loop_c0
        s.v_sa_pp_at_0_BEF_INV = phase_sa_pp_at_0_BEF_INV(b, nd, s, t)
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
        s.v_mort_rate = phase_mort_rate(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mort_rate_mth = phase_mort_rate_mth(b, nd, s, t)
        s.r_mort_rate_mth[t & 1] = s.v_mort_rate_mth
        t = _mx_loop_c0
        s.v_loan_bal_pp_at_BEF_PREM = phase_loan_bal_pp_at_BEF_PREM(b, nd, s, t)
        s.r_loan_bal_pp_at_BEF_PREM[t & 1] = s.v_loan_bal_pp_at_BEF_PREM
        t = _mx_loop_c0
        s.v_mth_deduction_sa_pp_1 = phase_mth_deduction_sa_pp_1(b, nd, s, t)
        s.r_mth_deduction_sa_pp_1[t & 1] = s.v_mth_deduction_sa_pp_1
        t = _mx_loop_c0
        s.v_sa_pp_at_1_BEF_INV = phase_sa_pp_at_1_BEF_INV(b, nd, s, t)
        t = _mx_loop_c0
        s.v_sa_pp_1 = phase_sa_pp_1(b, nd, s, t)
        t = _mx_loop_c0
        s.v_loan_cr_rate_ann = phase_loan_cr_rate_ann(b, nd, s, t)
        t = _mx_loop_c0
        s.v_loan_cr_rate_mth = phase_loan_cr_rate_mth(b, nd, s, t)
        s.r_loan_cr_rate_mth[t & 1] = s.v_loan_cr_rate_mth
        t = _mx_loop_c0
        s.v_la_pp_at_BEF_PREM = phase_la_pp_at_BEF_PREM(b, nd, s, t)
        s.r_la_pp_at_BEF_PREM[t & 1] = s.v_la_pp_at_BEF_PREM
        t = _mx_loop_c0
        s.v_la_pp = phase_la_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mth_deduction_fa_pp = phase_mth_deduction_fa_pp(b, nd, s, t)
        s.r_mth_deduction_fa_pp[t & 1] = s.v_mth_deduction_fa_pp
        t = _mx_loop_c0
        s.v_fa_pp_at_BEF_INV = phase_fa_pp_at_BEF_INV(b, nd, s, t)
        t = _mx_loop_c0
        s.v_crediting_rate_ann = phase_crediting_rate_ann(b, nd, s, t)
        t = _mx_loop_c0
        s.v_fixed_return_mth = phase_fixed_return_mth(b, nd, s, t)
        s.r_fixed_return_mth[t & 1] = s.v_fixed_return_mth
        t = _mx_loop_c0
        s.v_fa_pp = phase_fa_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_sa_pp_0 = phase_sa_pp_0(b, nd, s, t)
        t = _mx_loop_c0
        s.v_av_pp = phase_av_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_death = phase_pols_death(b, nd, s, t)
        t = _mx_loop_c0
        s.v_policy_year = phase_policy_year(b, nd, s, t)
        t = _mx_loop_c0
        s.v_loan_rate_ann = phase_loan_rate_ann(b, nd, s, t)
        t = _mx_loop_c0
        s.v_loan_rate_mth = phase_loan_rate_mth(b, nd, s, t)
        s.r_loan_rate_mth[t & 1] = s.v_loan_rate_mth
        t = _mx_loop_c0
        s.v_loan_bal_pp = phase_loan_bal_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claim_pp_DEATH = phase_claim_pp_DEATH(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_death = phase_claims_death(b, nd, s, t)
        t = _mx_loop_c0
        s.v_ncsv_pp = phase_ncsv_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claim_pp_LAPSE = phase_claim_pp_LAPSE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_lapse = phase_claims_lapse(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims = phase_claims(b, nd, s, t)
        t = _mx_loop_c0
        s.v_inflation_factor = phase_inflation_factor(b, nd, s, t)
        t = _mx_loop_c0
        s.v_expenses = phase_expenses(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claim_pp_WITHDRAWAL = phase_claim_pp_WITHDRAWAL(b, nd, s, t)
        t = _mx_loop_c0
        s.v_withdrawals = phase_withdrawals(b, nd, s, t)
        t = _mx_loop_c0
        s.v_premiums = phase_premiums(b, nd, s, t)
        t = _mx_loop_c0
        s.v_premium_taxes = phase_premium_taxes(b, nd, s, t)
        t = _mx_loop_c0
        s.v_net_cf = phase_net_cf(b, nd, s, t)
        report_boundary(s, _mx_loop_c0, horizon, out)
        if decisions != NULL:
            decisions_boundary(s, _mx_loop_c0, horizon, decisions)

ctypedef void (*ProjectionFn)(Book *, State *, i64, i64, double *, i64 *) noexcept nogil
cdef volatile ProjectionFn run_projection = project

QUANTITIES = ('pols_if', 'premiums', 'claims_death', 'claims_lapse', 'withdrawals', 'expenses', 'premium_taxes', 'net_cf')
DECISIONS = ('duration_mth', 'duration', 'age', 'is_active', 'policy_year')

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
        if self.space.BEF_ME != 7:
            raise ValueError("Scheduled reference BEF_ME has changed")
        if self.space.EOM != 8:
            raise ValueError("Scheduled reference EOM has changed")
        if self.space.DEATH != 0:
            raise ValueError("Scheduled reference DEATH has changed")
        if self.space.LAPSE != 1:
            raise ValueError("Scheduled reference LAPSE has changed")
        if self.space.MATURITY != 2:
            raise ValueError("Scheduled reference MATURITY has changed")
        if self.space.WITHDRAWAL != 3:
            raise ValueError("Scheduled reference WITHDRAWAL has changed")
        if self.space.issue_age_min != 0:
            raise ValueError("Scheduled reference issue_age_min has changed")
        if self.space.issue_age_max != 85:
            raise ValueError("Scheduled reference issue_age_max has changed")
        if self.space.subaccount_max != 9:
            raise ValueError("Scheduled reference subaccount_max has changed")
        if self.space.omega_age != 121:
            raise ValueError("Scheduled reference omega_age has changed")
        if self.space.charges_cease_age != 121:
            raise ValueError("Scheduled reference charges_cease_age has changed")
        if float(self.space.expense_pol_mth).hex() != '0x1.4000000000000p+3':
            raise ValueError("Scheduled reference expense_pol_mth has changed")
        if float(self.space.expense_unit_mth).hex() != '0x1.999999999999ap-3':
            raise ValueError("Scheduled reference expense_unit_mth has changed")
        if float(self.space.me_rate_ann).hex() != '0x1.26e978d4fdf3bp-8':
            raise ValueError("Scheduled reference me_rate_ann has changed")
        if float(self.space.coi_curr_factor).hex() != '0x1.0000000000000p-1':
            raise ValueError("Scheduled reference coi_curr_factor has changed")
        if float(self.space.coi_rate_cap).hex() != '0x1.4d5c28f5c28f6p+6':
            raise ValueError("Scheduled reference coi_rate_cap has changed")
        if float(self.space.guar_rate_ann).hex() != '0x1.47ae147ae147bp-7':
            raise ValueError("Scheduled reference guar_rate_ann has changed")
        if float(self.space.crediting_rate_curr).hex() != '0x1.47ae147ae147bp-7':
            raise ValueError("Scheduled reference crediting_rate_curr has changed")
        if float(self.space.loan_rate_ann_std).hex() != '0x1.47ae147ae147bp-6':
            raise ValueError("Scheduled reference loan_rate_ann_std has changed")
        if float(self.space.loan_rate_ann_pref).hex() != '0x1.5810624dd2f1bp-7':
            raise ValueError("Scheduled reference loan_rate_ann_pref has changed")
        if float(self.space.loan_cr_rate_ann_lvl).hex() != '0x1.47ae147ae147bp-7':
            raise ValueError("Scheduled reference loan_cr_rate_ann_lvl has changed")
        if self.space.loan_pref_year != 10:
            raise ValueError("Scheduled reference loan_pref_year has changed")
        if float(self.space.wd_fee).hex() != '0x1.9000000000000p+4':
            raise ValueError("Scheduled reference wd_fee has changed")
        if float(self.space.mort_ae_factor).hex() != '0x1.0000000000000p+0':
            raise ValueError("Scheduled reference mort_ae_factor has changed")
        if float(self.space.lapse_shock_mult).hex() != '0x1.0000000000000p+0':
            raise ValueError("Scheduled reference lapse_shock_mult has changed")
        if self.space.dyn_behavior_on != False:
            raise ValueError("Scheduled reference dyn_behavior_on has changed")
        if float(self.space.pricing_return_ann).hex() != '0x1.eb851eb851eb8p-5':
            raise ValueError("Scheduled reference pricing_return_ann has changed")
        if float(self.space.lapse_dyn_beta).hex() != '0x1.0000000000000p-1':
            raise ValueError("Scheduled reference lapse_dyn_beta has changed")
        if float(self.space.lapse_dyn_floor).hex() != '0x1.0000000000000p-1':
            raise ValueError("Scheduled reference lapse_dyn_floor has changed")
        if float(self.space.lapse_dyn_cap).hex() != '0x1.0000000000000p+1':
            raise ValueError("Scheduled reference lapse_dyn_cap has changed")
        if float(self.space.prem_pers_delta).hex() != '0x1.0000000000000p-2':
            raise ValueError("Scheduled reference prem_pers_delta has changed")
        if float(self.space.prem_pers_floor).hex() != '0x1.6666666666666p-1':
            raise ValueError("Scheduled reference prem_pers_floor has changed")
        if float(self.space.prem_pers_cap).hex() != '0x1.4cccccccccccdp+0':
            raise ValueError("Scheduled reference prem_pers_cap has changed")
        if float(self.space.expense_acq).hex() != '0x0.0p+0':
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
        if self.data.subaccount_count() != 2:
            raise ValueError("Compiled input count subaccount_count has changed")
        array = np.require(self.data.age_at_entry(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for age_at_entry")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_age_at_entry = <const i64 *>&storage[0]
        array = np.require(self.data.alloc(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, 2, ):
            raise ValueError("Invalid table shape for alloc")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_alloc = <const double *>&storage[0]
        array = np.require(self.data.alloc_fixed(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for alloc_fixed")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_alloc_fixed = <const double *>&storage[0]
        array = np.require(self.data.class_factor(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for class_factor")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_class_factor = <const double *>&storage[0]
        array = np.require(self.data.coi_rate_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2, 78):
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
        array = np.require(self.data.coi_rate_override_m1(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for coi_rate_override_m1")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_coi_rate_override_m1 = <const double *>&storage[0]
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
        array = np.require(self.data.corridor_override_m1(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for corridor_override_m1")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_corridor_override_m1 = <const double *>&storage[0]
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
        array = np.require(self.data.fund_expense_ann(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2,):
            raise ValueError("Invalid table shape for fund_expense_ann")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_fund_expense_ann = <const double *>&storage[0]
        array = np.require(self.data.gross_return_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3, 2, 2):
            raise ValueError("Invalid table shape for gross_return_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_gross_return_array = <const double *>&storage[0]
        array = np.require(self.data.has_coi_rate_override_m1(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for has_coi_rate_override_m1")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_has_coi_rate_override_m1 = <const i64 *>&storage[0]
        array = np.require(self.data.has_corridor_override_m1(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for has_corridor_override_m1")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_has_corridor_override_m1 = <const i64 *>&storage[0]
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
        array = np.require(self.data.la_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for la_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_la_pp_init = <const double *>&storage[0]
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
        if tuple(np.shape(array)) != (122,):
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
        if tuple(np.shape(array)) != (7,):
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
        self.book.v_return_horizon_mth = self.data.return_horizon_mth
        array = np.require(self.data.sa_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, 2, ):
            raise ValueError("Invalid table shape for sa_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_sa_pp_init = <const double *>&storage[0]
        array = np.require(self.data.scenario_first_mths(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3, 2):
            raise ValueError("Invalid table shape for scenario_first_mths")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_scenario_first_mths = <const i64 *>&storage[0]
        array = np.require(self.data.scenario_index(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for scenario_index")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_scenario_index = <const i64 *>&storage[0]
        array = np.require(self.data.scenario_last_mths(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3, 2):
            raise ValueError("Invalid table shape for scenario_last_mths")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_scenario_last_mths = <const i64 *>&storage[0]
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
        self.ready = True

    def totals(self, i64 count):
        cdef State state
        cdef i64 item
        self.check_ready()
        if count < 0:
            raise ValueError("Negative policy count")
        out = np.zeros((8, 949), dtype=np.float64)
        cdef double[:, ::1] view = out
        for item in range(count):
            run_projection(&self.book, &state, item % self.book.nrows, 949, &view[0, 0], NULL)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        return out

    def shipped(self, bint include_decisions=False):
        cdef State state
        cdef i64 item
        cdef i64 *trace = NULL
        cdef i64[:, :, ::1] discrete
        self.check_ready()
        out = np.zeros((self.book.nrows, 8, 949), dtype=np.float64)
        cdef double[:, :, ::1] view = out
        if include_decisions:
            decisions = np.zeros((self.book.nrows, 5, 949), dtype=np.int64)
            discrete = decisions
        for item in range(self.book.nrows):
            if include_decisions and 5:
                trace = &discrete[item, 0, 0]
            run_projection(&self.book, &state, item, 949, &view[item, 0, 0], trace)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        if include_decisions:
            return out, decisions
        return out
