# cython: language_level=3, cdivision=True, boundscheck=False, wraparound=False
# distutils: language = c++
import numpy as np
from MYGA_US_SEC_nomx_cy._mx_classes cimport _c_Projection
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
    const double * v_credit_rate_init
    const double * v_declared_rate_initial
    const i64 * v_duration_mth
    const double * v_free_wd_allow_init
    const i64 * v_free_wd_mva_exempt
    const double * v_free_wd_rate
    const double * v_free_wd_remain_init
    const double * v_gmir
    const i64 * v_guar_period
    const double * v_interest_credited_pp_init
    const double * v_interest_credited_pp_prev_anniv_init
    const i64 * v_is_annual_redeclare
    const i64 * v_is_cap_asym_sc_snfl
    const i64 * v_is_cap_gmir_floor
    const i64 * v_is_cap_min_sc_interest
    const i64 * v_is_cap_none
    const i64 * v_is_cap_sym_sc
    const i64 * v_is_declared_differential
    const i64 * v_is_geometric
    const i64 * v_is_interest_only
    const i64 * v_is_linear_duration
    const i64 * v_is_pct_av
    const i64 * v_is_rollover
    const i64 * v_is_wd_gross
    const i64 * v_is_wd_net_of_charges
    const double * v_market_rate_array
    const double * v_mgsv_annual_charge
    const double * v_mgsv_pp_init
    const double * v_mgsv_rate
    const i64 * v_mort_age_firsts
    const i64 * v_mort_age_lasts
    const i64 * v_mort_schedule
    const double * v_mort_table_array
    const double * v_mva_factor_array
    i64 v_mva_factor_last_year
    const double * v_mva_ref_yield_array
    const double * v_mva_ref_yield_at_issue
    const double * v_mva_ref_yield_locked_init
    const i64 * v_point_id
    const double * v_policy_count
    const double * v_prem_accum_gmir_pp_init
    const double * v_premium
    const double * v_premium_tax_rate
    const i64 * v_scenario_first_mths
    i64 v_scenario_last_mth
    const i64 * v_scenario_number
    const double * v_surr_charge_age_cap_array
    i64 v_surr_charge_age_cap_first
    i64 v_surr_charge_age_cap_last
    const double * v_surr_charge_array
    const i64 * v_surr_charge_last_years
    const double * v_wd_amount_array
    i64 v_wd_last_mth
    const i64 * v_wd_schedule_number

cdef struct State:
    i64 length, err, cell_error
    double k_gmir
    double k_gmir_factor
    i64 k_mort_schedule
    i64 k_age_at_entry
    i64 k_duration_mth_init
    i64 k_t_entry
    double k_policy_count
    double k_pols_if_init
    i64 k_policy_term
    i64 k_maturity_mth
    i64 k_proj_len
    bint ready_proj_len
    bint k_is_interest_only
    double k_mva_ref_yield_locked_init
    bint k_is_pct_av
    bint k_is_geometric
    double k_mgsv_annual_charge
    bint k_is_declared_differential
    double k_av_pp_init
    i64 k_point_id
    double k_prem_accum_gmir_pp_init
    double k_premium_tax_rate
    bint k_is_cap_sym_sc
    double k_free_wd_rate
    double k_interest_credited_pp_prev_anniv_init
    double k_free_wd_allow_init
    bint k_is_wd_net_of_charges
    bint k_is_cap_gmir_floor
    bint k_is_annual_redeclare
    double k_mgsv_pp_init
    bint k_is_wd_gross
    double k_premium_pp
    i64 k_wd_schedule_number
    bint k_is_cap_asym_sc_snfl
    i64 k_guar_period
    bint k_is_rollover
    bint k_is_linear_duration
    double k_mva_ref_yield_at_issue
    bint k_free_wd_mva_exempt
    i64 k_scenario_number
    double k_free_wd_remain_init
    double k_interest_credited_pp_init
    double k_declared_rate_initial
    double k_mgsv_rate
    double k_mgsv_rate_mth
    double k_credit_rate_init
    bint k_is_cap_none
    bint k_is_cap_min_sc_interest
    i64 v_duration_mth
    bint v_is_active
    double v_pols_if_at_BEF_NB
    double r_pols_if_at_BEF_NB[2]
    double v_pols_new_biz
    double r_pols_new_biz[2]
    double v_pols_if_at_BEF_DECR
    bint v_in_gp_window
    double v_annuitization_rate
    double r_annuitization_rate[2]
    i64 v_duration
    i64 v_age
    double v_mort_rate
    double v_mort_rate_mth
    double r_mort_rate_mth[2]
    double v_pols_if_at_BEF_LAPSE
    i64 v_gp_index
    i64 v_surr_charge_id
    i64 v_policy_year
    i64 v_surr_charge_year
    double v_surr_charge_age_cap
    double v_pols_annuitization
    double v_pols_decr_ANNUITIZATION
    double v_wd_scheduled_pp
    double v_wd_pp
    double v_prem_to_av_pp
    double v_av_pp
    double r_av_pp[2]
    double v_surr_charge_rate
    double v_av_pp_at_BEF_WD
    double r_av_pp_at_BEF_WD[1]
    double v_free_wd_avail
    double r_free_wd_avail[2]
    double v_wd_free_pp
    double r_wd_free_pp[2]
    double v_free_wd_remain
    double v_surr_excess_pp
    double v_surr_charge_pp
    double v_av_pp_at_BEF_INV
    double v_inv_income_pp
    double v_interest_credited_pp
    double r_interest_credited_pp[16]
    double v_prem_accum_gmir_pp
    double r_prem_accum_gmir_pp[2]
    double v_mva_pp
    double v_surr_value_pp
    double v_wd_excess_pp
    double v_wd_charge_pp
    double v_wd_mva_pp
    double v_wd_payment_pp
    double v_mgsv_wd_deduct_pp
    double v_mgsv_charge_pp
    double v_prem_to_mgsv_pp
    double v_mgsv_pp
    double r_mgsv_pp[2]
    double v_surr_benefit_pp
    double v_lapse_dyn_rate
    double v_lapse_rate_base
    i64 v_mva_term_years
    double v_mva_term
    bint v_mva_in_force
    double v_mva_lapse_factor_at
    double v_lapse_rate
    double v_lapse_rate_mth
    double r_lapse_rate_mth[2]
    double v_pols_if_at_AFT_DECR
    double v_pols_maturity
    double v_pols_decr_MATURITY
    double v_claim_pp_MATURITY
    double v_claims_MATURITY
    double v_pols_lapse
    double v_pols_decr_LAPSE
    double v_claim_pp_LAPSE
    double v_claims_LAPSE
    double v_pols_if_at_BEF_MORT
    double v_pols_death
    double v_pols_decr_DEATH
    double v_claim_pp_DEATH
    double v_claims_DEATH
    double v_pols_if
    double v_withdrawals
    double v_annuitization_pp
    double v_claim_pp_ANNUITIZATION
    double v_claims_ANNUITIZATION
    double v_claims_ALL
    double v_inflation_factor
    double v_expenses
    double v_premiums
    double v_premium_taxes
    double v_commissions
    double v_net_cf
    i64 time_mva_rate
    double value_mva_rate
    i64 time_mva_duration_factor
    double value_mva_duration_factor
    i64 time_credit_rate
    double value_credit_rate
    i64 time_mva_ref_yield_locked
    double value_mva_ref_yield_locked
    i64 time_lapse_dyn_market
    double value_lapse_dyn_market
    i64 time_market_rate
    double value_market_rate
    i64 time_scenario_rate_MARKET_RATE
    double value_scenario_rate_MARKET_RATE
    i64 time_credit_rate_mth
    double value_credit_rate_mth
    i64 time_mva_ref_yield
    double value_mva_ref_yield
    i64 time_scenario_rate_MVA_REF_YIELD
    double value_scenario_rate_MVA_REF_YIELD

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

cdef inline double h_annuitization_rate(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_annuitization_rate[month & 1]

cdef inline double h_mort_rate_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_mort_rate_mth[month & 1]

cdef inline double h_av_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_av_pp[month & 1]

cdef inline double h_av_pp_at_BEF_WD(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 0:
        s.err |= 16
        return 0
    return s.r_av_pp_at_BEF_WD[month & 0]

cdef inline double h_free_wd_avail(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_free_wd_avail[month & 1]

cdef inline double h_wd_free_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_wd_free_pp[month & 1]

cdef inline double h_interest_credited_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 13:
        s.err |= 16
        return 0
    return s.r_interest_credited_pp[month & 15]

cdef inline double h_prem_accum_gmir_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_prem_accum_gmir_pp[month & 1]

cdef inline double h_mgsv_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_mgsv_pp[month & 1]

cdef inline double h_lapse_rate_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_lapse_rate_mth[month & 1]
cdef inline double constant_gmir(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_gmir[nd]

cdef inline double constant_gmir_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_rate = 0
    l_rate = s.k_gmir
    if ((l_rate) <= (0.01)):
        return 1.25
    else:
        if ((l_rate) <= (0.025)):
            return 1.0
        else:
            return 0.7

cdef inline i64 constant_mort_schedule(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_mort_schedule[nd]

cdef inline i64 constant_age_at_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_age_at_entry[nd]

cdef inline i64 constant_duration_mth_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_duration_mth[nd]

cdef inline i64 constant_t_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_i(<i64>0, (<i64>(0 - <u64>(s.k_duration_mth_init))))

cdef inline double constant_policy_count(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_count[nd]

cdef inline double constant_pols_if_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.k_duration_mth_init) > (<i64>0)) else 0.0)

cdef inline i64 constant_policy_term(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(<i64>100) - <u64>(s.k_age_at_entry)))

cdef inline i64 constant_maturity_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(<i64>12) * <u64>(s.k_policy_term)))

cdef inline i64 constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_n = 0
    if ((s.k_age_at_entry) < (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    else:
        if ((s.k_age_at_entry) > (<i64>85)):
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
                if ((b.v_mort_age_lasts[1 * ix_(&s.err, s.k_mort_schedule, 3)]) < (<i64>99)):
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

cdef inline bint constant_is_interest_only(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_interest_only[nd]) != (<i64>0))

cdef inline double constant_mva_ref_yield_locked_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_mva_ref_yield_locked_init[nd]

cdef inline bint constant_is_pct_av(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_pct_av[nd]) != (<i64>0))

cdef inline bint constant_is_geometric(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_geometric[nd]) != (<i64>0))

cdef inline double constant_mgsv_annual_charge(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_mgsv_annual_charge[nd]

cdef inline bint constant_is_declared_differential(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_declared_differential[nd]) != (<i64>0))

cdef inline double constant_av_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_av_pp_init[nd]

cdef inline i64 constant_point_id(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_point_id[nd]

cdef inline double constant_prem_accum_gmir_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_prem_accum_gmir_pp_init[nd]

cdef inline double constant_premium_tax_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_premium_tax_rate[nd]

cdef inline bint constant_is_cap_sym_sc(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_cap_sym_sc[nd]) != (<i64>0))

cdef inline double constant_free_wd_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_free_wd_rate[nd]

cdef inline double constant_interest_credited_pp_prev_anniv_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_interest_credited_pp_prev_anniv_init[nd]

cdef inline double constant_free_wd_allow_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_free_wd_allow_init[nd]

cdef inline bint constant_is_wd_net_of_charges(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_wd_net_of_charges[nd]) != (<i64>0))

cdef inline bint constant_is_cap_gmir_floor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_cap_gmir_floor[nd]) != (<i64>0))

cdef inline bint constant_is_annual_redeclare(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_annual_redeclare[nd]) != (<i64>0))

cdef inline double constant_mgsv_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_mgsv_pp_init[nd]

cdef inline bint constant_is_wd_gross(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_wd_gross[nd]) != (<i64>0))

cdef inline double constant_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_premium[nd]

cdef inline i64 constant_wd_schedule_number(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_wd_schedule_number[nd]

cdef inline bint constant_is_cap_asym_sc_snfl(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_cap_asym_sc_snfl[nd]) != (<i64>0))

cdef inline i64 constant_guar_period(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_guar_period[nd]

cdef inline bint constant_is_rollover(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_rollover[nd]) != (<i64>0))

cdef inline bint constant_is_linear_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_linear_duration[nd]) != (<i64>0))

cdef inline double constant_mva_ref_yield_at_issue(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_mva_ref_yield_at_issue[nd]

cdef inline bint constant_free_wd_mva_exempt(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_free_wd_mva_exempt[nd]) != (<i64>0))

cdef inline i64 constant_scenario_number(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_scenario_number[nd]

cdef inline double constant_free_wd_remain_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_free_wd_remain_init[nd]

cdef inline double constant_interest_credited_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_interest_credited_pp_init[nd]

cdef inline double constant_declared_rate_initial(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_declared_rate_initial[nd]

cdef inline double constant_mgsv_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_mgsv_rate[nd]

cdef inline double constant_mgsv_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((pow_d_(&s.err, ((1.0) + (s.k_mgsv_rate)), 0.08333333333333333)) - (1.0))

cdef inline double constant_credit_rate_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_credit_rate_init[nd]

cdef inline bint constant_is_cap_none(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_cap_none[nd]) != (<i64>0))

cdef inline bint constant_is_cap_min_sc_interest(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_cap_min_sc_interest[nd]) != (<i64>0))

cdef inline i64 phase_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline bint phase_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (s.v_duration_mth)) and ((s.v_duration_mth) < (s.k_maturity_mth)))

cdef inline double phase_pols_if_at_BEF_NB(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        if ((t) == (s.k_t_entry)):
            return s.k_pols_if_init
        else:
            return ((((((((h_pols_if_at_BEF_NB(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (h_pols_new_biz(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))) * (((1.0) - (h_annuitization_rate(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))) * (((1.0) - (h_mort_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))) * (((1.0) - (h_lapse_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))

cdef inline double phase_pols_new_biz(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.v_duration_mth) == (<i64>0)) else 0.0)

cdef inline double phase_pols_if_at_BEF_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_pols_if_at_BEF_NB) + (s.v_pols_new_biz))

cdef inline bint phase_in_gp_window(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_n12 = 0
    if (not (s.v_is_active)):
        return False
    else:
        l_n12 = (<i64>(<u64>(<i64>12) * <u64>(s.k_guar_period)))
        l_d = s.v_duration_mth
        if (((l_d) <= (<i64>0)) or ((mod_i_(&s.err, l_d, l_n12)) != (<i64>0))):
            return False
        else:
            if s.k_is_annual_redeclare:
                return ((l_d) == (l_n12))
            else:
                return True

cdef inline double phase_annuitization_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (0.01 if s.v_in_gp_window else 0.0)

cdef inline i64 phase_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, s.v_duration_mth, <i64>12)

cdef inline i64 phase_age(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_age_at_entry) + <u64>(s.v_duration)))

cdef inline double phase_mort_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return call_keyed_mort_rate_at(b, nd, s, t, s.v_age)

cdef inline double phase_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (s.v_mort_rate)), 0.08333333333333333)))

cdef inline double phase_pols_if_at_BEF_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_pols = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_pols = s.v_pols_if_at_BEF_DECR
        l_pols = ((l_pols) * (((1.0) - (s.v_annuitization_rate))))
        l_pols = ((l_pols) * (((1.0) - (s.v_mort_rate_mth))))
        return l_pols

cdef inline i64 phase_gp_index(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(floordiv_i_(&s.err, s.v_duration_mth, (<i64>(<u64>(<i64>12) * <u64>(s.k_guar_period))))) + <u64>(<i64>1)))

cdef inline i64 phase_surr_charge_id(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((s.v_gp_index) <= (<i64>1)):
        return <i64>1
    else:
        if s.k_is_annual_redeclare:
            return <i64>0
        else:
            return <i64>2

cdef inline i64 phase_policy_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.v_duration) + <u64>(<i64>1)))

cdef inline i64 phase_surr_charge_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.v_policy_year) - <u64>((<i64>(<u64>(s.k_guar_period) * <u64>((<i64>(<u64>(s.v_gp_index) - <u64>(<i64>1)))))))))

cdef inline double phase_surr_charge_age_cap(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return call_keyed_surr_charge_age_cap_at(b, nd, s, t, s.v_age)

cdef inline double phase_pols_annuitization(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return ((s.v_pols_if_at_BEF_DECR) * (s.v_annuitization_rate))

cdef inline double phase_pols_decr_ANNUITIZATION(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_pols_annuitization

cdef inline double phase_wd_scheduled_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_m = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_m = s.v_duration_mth
        if ((l_m) > (b.v_wd_last_mth)):
            return 0.0
        else:
            return b.v_wd_amount_array[1 * ix_(&s.err, s.k_wd_schedule_number, 4) + 1 * 4 * ix_(&s.err, l_m, 30)]

cdef inline double phase_wd_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_util = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_util = 0.0
        return ((s.v_wd_scheduled_pp) + (l_util))

cdef inline double phase_prem_to_av_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((s.v_duration_mth) == (<i64>0)):
        return ((s.k_premium_pp) * (1.0))
    else:
        return 0.0

cdef inline double phase_av_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_opening = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_opening = (h_av_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_av_pp_init)
        return ((((((l_opening) + (s.v_prem_to_av_pp))) - (s.v_wd_pp))) * (((1.0) + (cached_credit_rate_mth(b, nd, s, t)))))

cdef inline double phase_surr_charge_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_cap = 0
    cdef double l_rate = 0
    cdef i64 l_schedule = 0
    cdef i64 l_y = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_schedule = s.v_surr_charge_id
        if (((l_schedule) == (<i64>0)) or s.v_in_gp_window):
            return 0.0
        else:
            l_y = s.v_surr_charge_year
            if (((l_y) < (<i64>1)) or ((l_y) > (b.v_surr_charge_last_years[1 * ix_(&s.err, l_schedule, 3)]))):
                return 0.0
            else:
                l_rate = b.v_surr_charge_array[1 * ix_(&s.err, l_schedule, 3) + 1 * 3 * ix_(&s.err, l_y, 6)]
                l_cap = s.v_surr_charge_age_cap
                return min_d(l_rate, l_cap)

cdef inline double phase_av_pp_at_BEF_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_opening = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_opening = (h_av_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_av_pp_init)
        return ((l_opening) + (s.v_prem_to_av_pp))

cdef inline double phase_free_wd_avail(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
            return call_keyed_free_wd_allow(b, nd, s, t, s.v_policy_year)
        else:
            if ((t) > (s.k_t_entry)):
                return ((h_free_wd_avail(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) - (h_wd_free_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))
            else:
                return s.k_free_wd_remain_init

cdef inline double phase_wd_free_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_allowance = 0
    cdef double l_withdrawal = 0
    l_withdrawal = s.v_wd_pp
    l_allowance = s.v_free_wd_avail
    return min_d(l_withdrawal, l_allowance)

cdef inline double phase_free_wd_remain(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_free_wd_avail) - (s.v_wd_free_pp))

cdef inline double phase_surr_excess_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.k_free_wd_mva_exempt:
        return max_d(0.0, ((s.v_av_pp) - (s.v_free_wd_remain)))
    else:
        return s.v_av_pp

cdef inline double phase_surr_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_surr_charge_rate) * (s.v_surr_excess_pp))

cdef inline double phase_av_pp_at_BEF_INV(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_av_pp_at_BEF_WD) - (s.v_wd_pp))

cdef inline double phase_inv_income_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_av_pp_at_BEF_INV) * (cached_credit_rate_mth(b, nd, s, t)))

cdef inline double phase_interest_credited_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prior = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_prior = (h_interest_credited_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_interest_credited_pp_init)
        return ((l_prior) + (s.v_inv_income_pp))

cdef inline double phase_prem_accum_gmir_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_opening = 0
    cdef double l_premium = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_opening = (h_prem_accum_gmir_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_prem_accum_gmir_pp_init)
        l_premium = (s.k_premium_pp if ((s.v_duration_mth) == (<i64>0)) else 0.0)
        return ((((((l_opening) + (l_premium))) - (s.v_wd_pp))) * (pow_d_(&s.err, ((1.0) + (s.k_gmir)), 0.08333333333333333)))

cdef inline double phase_mva_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_charge = 0
    cdef double l_limit = 0
    cdef double l_raw = 0
    l_base = s.v_surr_excess_pp
    l_raw = ((cached_mva_rate(b, nd, s, t)) * (l_base))
    if s.k_is_cap_none:
        return l_raw
    else:
        l_charge = ((s.v_surr_charge_rate) * (l_base))
        if s.k_is_cap_sym_sc:
            return max_d((-(l_charge)), min_d(l_charge, l_raw))
        else:
            if s.k_is_cap_min_sc_interest:
                l_limit = min_d(l_charge, s.v_interest_credited_pp)
                return max_d((-(l_limit)), min_d(l_limit, l_raw))
            else:
                if s.k_is_cap_asym_sc_snfl:
                    return min_d(l_charge, l_raw)
                else:
                    if s.k_is_cap_gmir_floor:
                        return max_d(l_raw, ((s.v_prem_accum_gmir_pp) - (s.v_av_pp)))
                    else:
                        s.err |= 8
                        if not s.cell_error:
                            s.cell_error = 2
                        return 0

cdef inline double phase_surr_value_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((s.v_av_pp) + (s.v_mva_pp))) - (s.v_surr_charge_pp))

cdef inline double phase_wd_excess_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.k_free_wd_mva_exempt:
        return max_d(0.0, ((s.v_wd_pp) - (s.v_free_wd_avail)))
    else:
        return s.v_wd_pp

cdef inline double phase_wd_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_surr_charge_rate) * (s.v_wd_excess_pp))

cdef inline double phase_wd_mva_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_charge = 0
    cdef double l_limit = 0
    cdef double l_raw = 0
    l_base = s.v_wd_excess_pp
    l_raw = ((cached_mva_rate(b, nd, s, t)) * (l_base))
    if s.k_is_cap_none:
        return l_raw
    else:
        l_charge = ((s.v_surr_charge_rate) * (l_base))
        if s.k_is_cap_sym_sc:
            return max_d((-(l_charge)), min_d(l_charge, l_raw))
        else:
            if s.k_is_cap_min_sc_interest:
                l_limit = min_d(l_charge, s.v_interest_credited_pp)
                return max_d((-(l_limit)), min_d(l_limit, l_raw))
            else:
                if s.k_is_cap_asym_sc_snfl:
                    return min_d(l_charge, l_raw)
                else:
                    if s.k_is_cap_gmir_floor:
                        return max_d(l_raw, ((s.v_prem_accum_gmir_pp) - (s.v_av_pp)))
                    else:
                        s.err |= 8
                        if not s.cell_error:
                            s.cell_error = 3
                        return 0

cdef inline double phase_wd_payment_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((s.v_wd_pp) + (s.v_wd_mva_pp))) - (s.v_wd_charge_pp))

cdef inline double phase_mgsv_wd_deduct_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.k_is_wd_gross:
        return s.v_wd_pp
    else:
        if s.k_is_wd_net_of_charges:
            return s.v_wd_payment_pp
        else:
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 4
            return 0

cdef inline double phase_mgsv_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return ((s.k_mgsv_annual_charge) / (12.0))

cdef inline double phase_prem_to_mgsv_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((s.v_duration_mth) == (<i64>0)):
        return ((0.875) * (s.k_premium_pp))
    else:
        return 0.0

cdef inline double phase_mgsv_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_opening = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_opening = (h_mgsv_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_mgsv_pp_init)
        return ((((((((l_opening) + (s.v_prem_to_mgsv_pp))) - (s.v_mgsv_wd_deduct_pp))) - (s.v_mgsv_charge_pp))) * (((1.0) + (s.k_mgsv_rate_mth))))

cdef inline double phase_surr_benefit_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_cash = 0
    cdef double l_guaranteed = 0
    l_cash = s.v_surr_value_pp
    l_guaranteed = s.v_mgsv_pp
    return max_d(l_cash, l_guaranteed)

cdef inline double phase_lapse_dyn_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_account = 0
    cdef double l_benefit = 0
    cdef double l_haircut = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_benefit = s.v_surr_benefit_pp
        l_account = s.v_av_pp
        if ((l_account) == (0.0)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 5
            return 0
        else:
            l_haircut = ((1.0) - (divc_d_(&s.err, l_benefit, l_account)))
            return ((cached_lapse_dyn_market(b, nd, s, t)) * (max_d(0.0, ((1.0) - (((5.0) * (l_haircut)))))))

cdef inline double phase_lapse_rate_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_n = 0
    cdef i64 l_year = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_year = s.v_policy_year
        l_n = s.k_guar_period
        if s.k_is_rollover:
            if (((l_year) > (l_n)) and ((mod_i_(&s.err, (<i64>(<u64>(l_year) - <u64>(<i64>1))), l_n)) == (<i64>0))):
                return 0.75
            else:
                return 0.01
        else:
            if ((l_year) <= (l_n)):
                return 0.01
            else:
                if ((l_year) == ((<i64>(<u64>(l_n) + <u64>(<i64>1))))):
                    return 0.75
                else:
                    if ((l_year) == ((<i64>(<u64>(l_n) + <u64>(<i64>2))))):
                        return 0.1
                    else:
                        if ((l_year) == ((<i64>(<u64>(l_n) + <u64>(<i64>3))))):
                            return 0.075
                        else:
                            return 0.03

cdef inline i64 phase_mva_term_years(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return <i64>0
    else:
        if (s.k_is_annual_redeclare and ((s.v_duration_mth) >= ((<i64>(<u64>(<i64>12) * <u64>(s.k_guar_period)))))):
            return <i64>0
        else:
            return (<i64>(<u64>((<i64>(<u64>(s.k_guar_period) * <u64>(s.v_gp_index)))) - <u64>(s.v_policy_year)))

cdef inline double phase_mva_term(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_months_to_year_end = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_d = s.v_duration_mth
        if (s.k_is_annual_redeclare and ((l_d) >= ((<i64>(<u64>(<i64>12) * <u64>(s.k_guar_period)))))):
            return 0.0
        else:
            l_months_to_year_end = (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>(s.v_policy_year)))) - <u64>((<i64>(<u64>(l_d) + <u64>(<i64>1))))))
            return (((((<double>(l_months_to_year_end))) / (12.0))) + ((<double>(s.v_mva_term_years))))

cdef inline bint phase_mva_in_force(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return False
    else:
        return (((s.v_mva_term) > (0.0)) and (not (s.v_in_gp_window)))

cdef inline double phase_mva_lapse_factor_at(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (0.35 if s.v_mva_in_force else 1.0)

cdef inline double phase_lapse_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_rate = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_rate = ((((s.v_lapse_rate_base) * (s.k_gmir_factor))) + (((s.v_lapse_dyn_rate) * (s.v_mva_lapse_factor_at))))
        return min_d(0.9, max_d(0.005, l_rate))

cdef inline double phase_lapse_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (s.v_lapse_rate)), 0.08333333333333333)))

cdef inline double phase_pols_if_at_AFT_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_pols = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_pols = s.v_pols_if_at_BEF_DECR
        l_pols = ((l_pols) * (((1.0) - (s.v_annuitization_rate))))
        l_pols = ((l_pols) * (((1.0) - (s.v_mort_rate_mth))))
        return ((l_pols) * (((1.0) - (s.v_lapse_rate_mth))))

cdef inline double phase_pols_maturity(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((s.v_duration_mth) != ((<i64>(<u64>(s.k_maturity_mth) - <u64>(<i64>1))))):
        return 0.0
    else:
        return s.v_pols_if_at_AFT_DECR

cdef inline double phase_pols_decr_MATURITY(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_pols_maturity

cdef inline double phase_claim_pp_MATURITY(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_account = 0
    cdef double l_guaranteed = 0
    l_account = s.v_av_pp
    l_guaranteed = s.v_mgsv_pp
    return max_d(l_account, l_guaranteed)

cdef inline double phase_claims_MATURITY(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_claim_pp_MATURITY) * (s.v_pols_decr_MATURITY))

cdef inline double phase_pols_lapse(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return ((s.v_pols_if_at_BEF_LAPSE) * (s.v_lapse_rate_mth))

cdef inline double phase_pols_decr_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_pols_lapse

cdef inline double phase_claim_pp_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_surr_benefit_pp

cdef inline double phase_claims_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_claim_pp_LAPSE) * (s.v_pols_decr_LAPSE))

cdef inline double phase_pols_if_at_BEF_MORT(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_pols = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_pols = s.v_pols_if_at_BEF_DECR
        l_pols = ((l_pols) * (((1.0) - (s.v_annuitization_rate))))
        return l_pols

cdef inline double phase_pols_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return ((s.v_pols_if_at_BEF_MORT) * (s.v_mort_rate_mth))

cdef inline double phase_pols_decr_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_pols_death

cdef inline double phase_claim_pp_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_account = 0
    cdef double l_benefit = 0
    l_account = s.v_av_pp
    l_benefit = s.v_surr_benefit_pp
    return max_d(l_account, l_benefit)

cdef inline double phase_claims_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_claim_pp_DEATH) * (s.v_pols_decr_DEATH))

cdef inline double phase_pols_if(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_pols_if_at_BEF_DECR

cdef inline double phase_withdrawals(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return ((s.v_wd_payment_pp) * (s.v_pols_if))

cdef inline double phase_annuitization_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_account = 0
    cdef double l_excess = 0
    l_account = s.v_av_pp_at_BEF_INV
    if s.v_in_gp_window:
        return l_account
    else:
        l_excess = (max_d(0.0, ((l_account) - (s.v_free_wd_remain))) if s.k_free_wd_mva_exempt else l_account)
        return ((l_account) - (((s.v_surr_charge_rate) * (l_excess))))

cdef inline double phase_claim_pp_ANNUITIZATION(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_annuitization_pp

cdef inline double phase_claims_ANNUITIZATION(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_claim_pp_ANNUITIZATION) * (s.v_pols_decr_ANNUITIZATION))

cdef inline double phase_claims_ALL(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((((s.v_claims_DEATH) + (s.v_claims_LAPSE))) + (s.v_claims_ANNUITIZATION))) + (s.v_claims_MATURITY))

cdef inline double phase_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return pow_d_(&s.err, 1.025, (<double>(floordiv_i_(&s.err, t, <i64>12))))

cdef inline double phase_expenses(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_acquisition = 0
    cdef double l_maintenance = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_acquisition = ((0.0) * (s.v_pols_new_biz))
        l_maintenance = ((4.166666666666667) * (s.v_inflation_factor))
        return ((l_acquisition) + (((l_maintenance) * (s.v_pols_if))))

cdef inline double phase_premiums(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.k_premium_pp) * (s.v_pols_new_biz))

cdef inline double phase_premium_taxes(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.k_premium_tax_rate) * (s.v_premiums))

cdef inline double phase_commissions(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((0.02) * (s.v_premiums))

cdef inline double phase_net_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((((((((s.v_premiums) - (s.v_withdrawals))) - (s.v_claims_ALL))) - (s.v_commissions))) - (s.v_expenses))) - (s.v_premium_taxes))

cdef inline i64 call_pure_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline bint call_pure_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (call_pure_duration_mth(b, nd, s, t))) and ((call_pure_duration_mth(b, nd, s, t)) < (s.k_maturity_mth)))

cdef inline bint call_pure_in_gp_window(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_n12 = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return False
    else:
        l_n12 = (<i64>(<u64>(<i64>12) * <u64>(s.k_guar_period)))
        l_d = call_pure_duration_mth(b, nd, s, t)
        if (((l_d) <= (<i64>0)) or ((mod_i_(&s.err, l_d, l_n12)) != (<i64>0))):
            return False
        else:
            if s.k_is_annual_redeclare:
                return ((l_d) == (l_n12))
            else:
                return True

cdef inline i64 call_pure_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, call_pure_duration_mth(b, nd, s, t), <i64>12)

cdef inline i64 call_pure_gp_index(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(floordiv_i_(&s.err, call_pure_duration_mth(b, nd, s, t), (<i64>(<u64>(<i64>12) * <u64>(s.k_guar_period))))) + <u64>(<i64>1)))

cdef inline i64 call_pure_policy_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(call_pure_duration(b, nd, s, t)) + <u64>(<i64>1)))

cdef inline i64 call_pure_mva_term_years(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (call_pure_is_active(b, nd, s, t))):
        return <i64>0
    else:
        if (s.k_is_annual_redeclare and ((call_pure_duration_mth(b, nd, s, t)) >= ((<i64>(<u64>(<i64>12) * <u64>(s.k_guar_period)))))):
            return <i64>0
        else:
            return (<i64>(<u64>((<i64>(<u64>(s.k_guar_period) * <u64>(call_pure_gp_index(b, nd, s, t))))) - <u64>(call_pure_policy_year(b, nd, s, t))))

cdef inline double call_pure_mva_term(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_months_to_year_end = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    else:
        l_d = call_pure_duration_mth(b, nd, s, t)
        if (s.k_is_annual_redeclare and ((l_d) >= ((<i64>(<u64>(<i64>12) * <u64>(s.k_guar_period)))))):
            return 0.0
        else:
            l_months_to_year_end = (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>(call_pure_policy_year(b, nd, s, t))))) - <u64>((<i64>(<u64>(l_d) + <u64>(<i64>1))))))
            return (((((<double>(l_months_to_year_end))) / (12.0))) + ((<double>(call_pure_mva_term_years(b, nd, s, t)))))

cdef inline bint call_pure_mva_in_force(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (call_pure_is_active(b, nd, s, t))):
        return False
    else:
        return (((call_pure_mva_term(b, nd, s, t)) > (0.0)) and (not (call_pure_in_gp_window(b, nd, s, t))))

cdef inline double call_pure_mva_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_current = 0
    cdef double l_locked = 0
    if (not (call_pure_mva_in_force(b, nd, s, t))):
        return 0.0
    else:
        if s.k_is_linear_duration:
            return ((((cached_mva_ref_yield_locked(b, nd, s, t)) - (cached_mva_ref_yield(b, nd, s, t)))) * (call_pure_mva_term(b, nd, s, t)))
        else:
            if s.k_is_geometric:
                l_locked = ((1.0) + (cached_mva_ref_yield_locked(b, nd, s, t)))
                l_current = ((((1.0) + (cached_mva_ref_yield(b, nd, s, t)))) + (0.0025))
                if ((l_current) == (0.0)):
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 6
                    return 0
                else:
                    return ((pow_d_(&s.err, divc_d_(&s.err, l_locked, l_current), call_pure_mva_term(b, nd, s, t))) - (1.0))
            else:
                if s.k_is_declared_differential:
                    return ((((cached_credit_rate(b, nd, s, t)) - (cached_market_rate(b, nd, s, t)))) * (cached_mva_duration_factor(b, nd, s, t)))
                else:
                    s.err |= 8
                    if not s.cell_error:
                        s.cell_error = 6
                    return 0

cdef inline double cached_mva_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mva_rate != t:
        s.value_mva_rate = call_pure_mva_rate(b, nd, s, t)
        s.time_mva_rate = t
    return s.value_mva_rate

cdef inline double call_pure_mva_duration_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_column = 0
    cdef double l_f0 = 0
    cdef double l_f1 = 0
    cdef i64 l_last = 0
    cdef i64 l_lower = 0
    cdef double l_years = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    else:
        l_column = (<i64>0 if ((cached_credit_rate(b, nd, s, t)) < (0.06)) else <i64>1)
        l_years = call_pure_mva_term(b, nd, s, t)
        l_last = b.v_mva_factor_last_year
        l_lower = call_pure_mva_term_years(b, nd, s, t)
        if ((l_lower) >= (l_last)):
            return b.v_mva_factor_array[1 * ix_(&s.err, l_last, 11) + 1 * 11 * ix_(&s.err, l_column, 2)]
        else:
            l_f0 = b.v_mva_factor_array[1 * ix_(&s.err, l_lower, 11) + 1 * 11 * ix_(&s.err, l_column, 2)]
            l_f1 = b.v_mva_factor_array[1 * ix_(&s.err, (<i64>(<u64>(l_lower) + <u64>(<i64>1))), 11) + 1 * 11 * ix_(&s.err, l_column, 2)]
            return ((l_f0) + (((((l_f1) - (l_f0))) * (((l_years) - ((<double>(l_lower))))))))

cdef inline double cached_mva_duration_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mva_duration_factor != t:
        s.value_mva_duration_factor = call_pure_mva_duration_factor(b, nd, s, t)
        s.time_mva_duration_factor = t
    return s.value_mva_duration_factor

cdef inline i64 call_pure_redeclare_month(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_n12 = 0
    l_n12 = (<i64>(<u64>(<i64>12) * <u64>(s.k_guar_period)))
    if ((call_pure_duration_mth(b, nd, s, t)) < (l_n12)):
        return <i64>0
    else:
        if s.k_is_rollover:
            return (<i64>(<u64>(l_n12) * <u64>((<i64>(<u64>(call_pure_gp_index(b, nd, s, t)) - <u64>(<i64>1))))))
        else:
            return (<i64>(<u64>(<i64>12) * <u64>(call_pure_duration(b, nd, s, t))))

cdef inline double call_pure_credit_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_floor_rate = 0
    cdef i64 l_m = 0
    cdef double l_renewal = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    else:
        if ((call_pure_duration_mth(b, nd, s, t)) < ((<i64>(<u64>(<i64>12) * <u64>(s.k_guar_period))))):
            return s.k_declared_rate_initial
        else:
            l_m = (<i64>(<u64>(call_pure_redeclare_month(b, nd, s, t)) - <u64>(s.k_duration_mth_init)))
            if ((l_m) < (s.k_t_entry)):
                return s.k_credit_rate_init
            else:
                l_floor_rate = s.k_gmir
                l_renewal = ((call_pure_market_rate(b, nd, s, l_m)) - (0.0))
                return max_d(l_floor_rate, l_renewal)

cdef inline double cached_credit_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_credit_rate != t:
        s.value_credit_rate = call_pure_credit_rate(b, nd, s, t)
        s.time_credit_rate = t
    return s.value_credit_rate

cdef inline i64 call_pure_gp_start_month(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>(s.k_guar_period)))) * <u64>((<i64>(<u64>(call_pure_gp_index(b, nd, s, t)) - <u64>(<i64>1))))))

cdef inline double call_pure_mva_ref_yield_locked(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_m = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    else:
        if ((call_pure_gp_index(b, nd, s, t)) <= (<i64>1)):
            return s.k_mva_ref_yield_at_issue
        else:
            l_m = (<i64>(<u64>(call_pure_gp_start_month(b, nd, s, t)) - <u64>(s.k_duration_mth_init)))
            return (call_pure_mva_ref_yield(b, nd, s, l_m) if ((l_m) >= (s.k_t_entry)) else s.k_mva_ref_yield_locked_init)

cdef inline double cached_mva_ref_yield_locked(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mva_ref_yield_locked != t:
        s.value_mva_ref_yield_locked = call_pure_mva_ref_yield_locked(b, nd, s, t)
        s.time_mva_ref_yield_locked = t
    return s.value_mva_ref_yield_locked

cdef inline double call_pure_lapse_dyn_exponent(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    else:
        if ((call_pure_policy_year(b, nd, s, t)) <= (s.k_guar_period)):
            return 2.0
        else:
            return 2.5

cdef inline double call_pure_lapse_dyn_market(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_cr = 0
    cdef double l_mr = 0
    cdef double l_power = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    else:
        l_cr = cached_credit_rate(b, nd, s, t)
        l_mr = cached_market_rate(b, nd, s, t)
        l_power = call_pure_lapse_dyn_exponent(b, nd, s, t)
        if ((l_cr) >= (l_mr)):
            return ((-1.25) * (pow_d_(&s.err, ((l_cr) - (l_mr)), l_power)))
        else:
            if ((l_cr) >= (((l_mr) - (0.005)))):
                return 0.0
            else:
                return ((1.25) * (pow_d_(&s.err, ((((l_mr) - (0.005))) - (l_cr)), l_power)))

cdef inline double cached_lapse_dyn_market(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_lapse_dyn_market != t:
        s.value_lapse_dyn_market = call_pure_lapse_dyn_market(b, nd, s, t)
        s.time_lapse_dyn_market = t
    return s.value_lapse_dyn_market

cdef inline double call_pure_market_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return cached_scenario_rate_MARKET_RATE(b, nd, s, t)

cdef inline double cached_market_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_market_rate != t:
        s.value_market_rate = call_pure_market_rate(b, nd, s, t)
        s.time_market_rate = t
    return s.value_market_rate

cdef inline double call_pure_scenario_rate_MARKET_RATE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_m = 0
    cdef i64 l_s = 0
    l_s = s.k_scenario_number
    if ((t) < (b.v_scenario_first_mths[1 * ix_(&s.err, l_s, 4)])):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 7
        return 0
    else:
        l_m = min_i(t, b.v_scenario_last_mth)
        return b.v_market_rate_array[1 * ix_(&s.err, l_s, 4) + 1 * 4 * ix_(&s.err, l_m, 1)]

cdef inline double cached_scenario_rate_MARKET_RATE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_scenario_rate_MARKET_RATE != t:
        s.value_scenario_rate_MARKET_RATE = call_pure_scenario_rate_MARKET_RATE(b, nd, s, t)
        s.time_scenario_rate_MARKET_RATE = t
    return s.value_scenario_rate_MARKET_RATE

cdef inline double call_pure_credit_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((pow_d_(&s.err, ((1.0) + (cached_credit_rate(b, nd, s, t))), 0.08333333333333333)) - (1.0))

cdef inline double cached_credit_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_credit_rate_mth != t:
        s.value_credit_rate_mth = call_pure_credit_rate_mth(b, nd, s, t)
        s.time_credit_rate_mth = t
    return s.value_credit_rate_mth

cdef inline double call_pure_mva_ref_yield(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return cached_scenario_rate_MVA_REF_YIELD(b, nd, s, t)

cdef inline double cached_mva_ref_yield(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mva_ref_yield != t:
        s.value_mva_ref_yield = call_pure_mva_ref_yield(b, nd, s, t)
        s.time_mva_ref_yield = t
    return s.value_mva_ref_yield

cdef inline double call_pure_scenario_rate_MVA_REF_YIELD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_m = 0
    cdef i64 l_s = 0
    l_s = s.k_scenario_number
    if ((t) < (b.v_scenario_first_mths[1 * ix_(&s.err, l_s, 4)])):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 8
        return 0
    else:
        l_m = min_i(t, b.v_scenario_last_mth)
        return b.v_mva_ref_yield_array[1 * ix_(&s.err, l_s, 4) + 1 * 4 * ix_(&s.err, l_m, 1)]

cdef inline double cached_scenario_rate_MVA_REF_YIELD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_scenario_rate_MVA_REF_YIELD != t:
        s.value_scenario_rate_MVA_REF_YIELD = call_pure_scenario_rate_MVA_REF_YIELD(b, nd, s, t)
        s.time_scenario_rate_MVA_REF_YIELD = t
    return s.value_scenario_rate_MVA_REF_YIELD

cdef inline double call_keyed_surr_charge_age_cap_at(Book *b, i64 nd, State *s, i64 t, i64 p_a) noexcept nogil:
    cdef i64 l_hi = 0
    cdef i64 l_lo = 0
    l_lo = b.v_surr_charge_age_cap_first
    l_hi = b.v_surr_charge_age_cap_last
    if ((p_a) < (l_lo)):
        return 1.0
    else:
        return b.v_surr_charge_age_cap_array[1 * ix_(&s.err, min_i(p_a, l_hi), 101)]

cdef inline double call_keyed_free_wd_allow(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef double l_prior = 0
    cdef i64 l_start = 0
    l_start = (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>1))))))) - <u64>(s.k_duration_mth_init)))
    if (((p_y) > (<i64>1)) and ((l_start) <= (s.k_t_entry))):
        return s.k_free_wd_allow_init
    else:
        if s.k_is_pct_av:
            return ((s.k_free_wd_rate) * (call_keyed_free_wd_base(b, nd, s, t, p_y)))
        else:
            if s.k_is_interest_only:
                if ((p_y) <= (<i64>1)):
                    return 0.0
                else:
                    l_prior = (h_interest_credited_pp(s, (<i64>(<u64>(l_start) - <u64>(<i64>13))), t + (0)) if (((<i64>(<u64>(l_start) - <u64>(<i64>13)))) >= (s.k_t_entry)) else s.k_interest_credited_pp_prev_anniv_init)
                    return ((h_interest_credited_pp(s, (<i64>(<u64>(l_start) - <u64>(<i64>1))), t + (0))) - (l_prior))
            else:
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 9
                return 0

cdef inline double call_keyed_free_wd_base(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    if ((p_y) <= (<i64>1)):
        return s.k_premium_pp
    else:
        return h_av_pp_at_BEF_WD(s, (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>1))))))) - <u64>(s.k_duration_mth_init))), t + (0))

cdef inline double call_keyed_mort_rate_at(Book *b, i64 nd, State *s, i64 t, i64 p_a) noexcept nogil:
    cdef i64 l_s = 0
    l_s = s.k_mort_schedule
    if (((p_a) < (b.v_mort_age_firsts[1 * ix_(&s.err, l_s, 3)])) or ((p_a) > (b.v_mort_age_lasts[1 * ix_(&s.err, l_s, 3)]))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 10
        return 0
    else:
        return b.v_mort_table_array[1 * ix_(&s.err, l_s, 3) + 1 * 3 * ix_(&s.err, p_a, 121)]

cdef inline void initialize(Book *b, i64 nd, State *s, i64 horizon) noexcept nogil:
    s.err = 0
    s.cell_error = 0
    s.time_mva_rate = -1
    s.time_mva_duration_factor = -1
    s.time_credit_rate = -1
    s.time_mva_ref_yield_locked = -1
    s.time_lapse_dyn_market = -1
    s.time_market_rate = -1
    s.time_scenario_rate_MARKET_RATE = -1
    s.time_credit_rate_mth = -1
    s.time_mva_ref_yield = -1
    s.time_scenario_rate_MVA_REF_YIELD = -1
    s.ready_proj_len = False
    s.k_gmir = constant_gmir(b, nd, s, 0)
    s.k_gmir_factor = constant_gmir_factor(b, nd, s, 0)
    s.k_mort_schedule = constant_mort_schedule(b, nd, s, 0)
    s.k_age_at_entry = constant_age_at_entry(b, nd, s, 0)
    s.k_duration_mth_init = constant_duration_mth_init(b, nd, s, 0)
    s.k_t_entry = constant_t_entry(b, nd, s, 0)
    s.k_policy_count = constant_policy_count(b, nd, s, 0)
    s.k_pols_if_init = constant_pols_if_init(b, nd, s, 0)
    s.k_policy_term = constant_policy_term(b, nd, s, 0)
    s.k_maturity_mth = constant_maturity_mth(b, nd, s, 0)
    s.k_is_interest_only = constant_is_interest_only(b, nd, s, 0)
    s.k_mva_ref_yield_locked_init = constant_mva_ref_yield_locked_init(b, nd, s, 0)
    s.k_is_pct_av = constant_is_pct_av(b, nd, s, 0)
    s.k_is_geometric = constant_is_geometric(b, nd, s, 0)
    s.k_mgsv_annual_charge = constant_mgsv_annual_charge(b, nd, s, 0)
    s.k_is_declared_differential = constant_is_declared_differential(b, nd, s, 0)
    s.k_av_pp_init = constant_av_pp_init(b, nd, s, 0)
    s.k_point_id = constant_point_id(b, nd, s, 0)
    s.k_prem_accum_gmir_pp_init = constant_prem_accum_gmir_pp_init(b, nd, s, 0)
    s.k_premium_tax_rate = constant_premium_tax_rate(b, nd, s, 0)
    s.k_is_cap_sym_sc = constant_is_cap_sym_sc(b, nd, s, 0)
    s.k_free_wd_rate = constant_free_wd_rate(b, nd, s, 0)
    s.k_interest_credited_pp_prev_anniv_init = constant_interest_credited_pp_prev_anniv_init(b, nd, s, 0)
    s.k_free_wd_allow_init = constant_free_wd_allow_init(b, nd, s, 0)
    s.k_is_wd_net_of_charges = constant_is_wd_net_of_charges(b, nd, s, 0)
    s.k_is_cap_gmir_floor = constant_is_cap_gmir_floor(b, nd, s, 0)
    s.k_is_annual_redeclare = constant_is_annual_redeclare(b, nd, s, 0)
    s.k_mgsv_pp_init = constant_mgsv_pp_init(b, nd, s, 0)
    s.k_is_wd_gross = constant_is_wd_gross(b, nd, s, 0)
    s.k_premium_pp = constant_premium_pp(b, nd, s, 0)
    s.k_wd_schedule_number = constant_wd_schedule_number(b, nd, s, 0)
    s.k_is_cap_asym_sc_snfl = constant_is_cap_asym_sc_snfl(b, nd, s, 0)
    s.k_guar_period = constant_guar_period(b, nd, s, 0)
    s.k_is_rollover = constant_is_rollover(b, nd, s, 0)
    s.k_is_linear_duration = constant_is_linear_duration(b, nd, s, 0)
    s.k_mva_ref_yield_at_issue = constant_mva_ref_yield_at_issue(b, nd, s, 0)
    s.k_free_wd_mva_exempt = constant_free_wd_mva_exempt(b, nd, s, 0)
    s.k_scenario_number = constant_scenario_number(b, nd, s, 0)
    s.k_free_wd_remain_init = constant_free_wd_remain_init(b, nd, s, 0)
    s.k_interest_credited_pp_init = constant_interest_credited_pp_init(b, nd, s, 0)
    s.k_declared_rate_initial = constant_declared_rate_initial(b, nd, s, 0)
    s.k_mgsv_rate = constant_mgsv_rate(b, nd, s, 0)
    s.k_mgsv_rate_mth = constant_mgsv_rate_mth(b, nd, s, 0)
    s.k_credit_rate_init = constant_credit_rate_init(b, nd, s, 0)
    s.k_is_cap_none = constant_is_cap_none(b, nd, s, 0)
    s.k_is_cap_min_sc_interest = constant_is_cap_min_sc_interest(b, nd, s, 0)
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
        out[5 * horizon + tick - 0] += s.v_claims_ANNUITIZATION
    if 0 <= tick - 0 < s.length:
        out[6 * horizon + tick - 0] += s.v_claims_MATURITY
    if 0 <= tick - 0 < s.length:
        out[7 * horizon + tick - 0] += s.v_commissions
    if 0 <= tick - 0 < s.length:
        out[8 * horizon + tick - 0] += s.v_expenses
    if 0 <= tick - 0 < s.length:
        out[9 * horizon + tick - 0] += s.v_premium_taxes
    if 0 <= tick - 0 < s.length:
        out[10 * horizon + tick - 0] += s.v_net_cf

cdef inline void decisions_boundary(State *s, i64 tick, i64 horizon, i64 *out) noexcept nogil:
    if 0 <= tick - 0 < s.length:
        out[0 * horizon + tick - 0] = s.v_duration_mth
    if 0 <= tick - 0 < s.length:
        out[1 * horizon + tick - 0] = s.v_is_active
    if 0 <= tick - 0 < s.length:
        out[2 * horizon + tick - 0] = s.v_in_gp_window
    if 0 <= tick - 0 < s.length:
        out[3 * horizon + tick - 0] = s.v_duration
    if 0 <= tick - 0 < s.length:
        out[4 * horizon + tick - 0] = s.v_age
    if 0 <= tick - 0 < s.length:
        out[5 * horizon + tick - 0] = s.v_gp_index
    if 0 <= tick - 0 < s.length:
        out[6 * horizon + tick - 0] = s.v_surr_charge_id
    if 0 <= tick - 0 < s.length:
        out[7 * horizon + tick - 0] = s.v_policy_year
    if 0 <= tick - 0 < s.length:
        out[8 * horizon + tick - 0] = s.v_surr_charge_year
    if 0 <= tick - 0 < s.length:
        out[9 * horizon + tick - 0] = s.v_mva_term_years
    if 0 <= tick - 0 < s.length:
        out[10 * horizon + tick - 0] = s.v_mva_in_force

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
        s.v_is_active = phase_is_active(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_if_at_BEF_NB = phase_pols_if_at_BEF_NB(b, nd, s, t)
        s.r_pols_if_at_BEF_NB[t & 1] = s.v_pols_if_at_BEF_NB
        t = _mx_loop_c0
        s.v_pols_new_biz = phase_pols_new_biz(b, nd, s, t)
        s.r_pols_new_biz[t & 1] = s.v_pols_new_biz
        t = _mx_loop_c0
        s.v_pols_if_at_BEF_DECR = phase_pols_if_at_BEF_DECR(b, nd, s, t)
        t = _mx_loop_c0
        s.v_in_gp_window = phase_in_gp_window(b, nd, s, t)
        t = _mx_loop_c0
        s.v_annuitization_rate = phase_annuitization_rate(b, nd, s, t)
        s.r_annuitization_rate[t & 1] = s.v_annuitization_rate
        t = _mx_loop_c0
        s.v_duration = phase_duration(b, nd, s, t)
        t = _mx_loop_c0
        s.v_age = phase_age(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mort_rate = phase_mort_rate(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mort_rate_mth = phase_mort_rate_mth(b, nd, s, t)
        s.r_mort_rate_mth[t & 1] = s.v_mort_rate_mth
        t = _mx_loop_c0
        s.v_pols_if_at_BEF_LAPSE = phase_pols_if_at_BEF_LAPSE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_gp_index = phase_gp_index(b, nd, s, t)
        t = _mx_loop_c0
        s.v_surr_charge_id = phase_surr_charge_id(b, nd, s, t)
        t = _mx_loop_c0
        s.v_policy_year = phase_policy_year(b, nd, s, t)
        t = _mx_loop_c0
        s.v_surr_charge_year = phase_surr_charge_year(b, nd, s, t)
        t = _mx_loop_c0
        s.v_surr_charge_age_cap = phase_surr_charge_age_cap(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_annuitization = phase_pols_annuitization(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_decr_ANNUITIZATION = phase_pols_decr_ANNUITIZATION(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_scheduled_pp = phase_wd_scheduled_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_pp = phase_wd_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_prem_to_av_pp = phase_prem_to_av_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_av_pp = phase_av_pp(b, nd, s, t)
        s.r_av_pp[t & 1] = s.v_av_pp
        t = _mx_loop_c0
        s.v_surr_charge_rate = phase_surr_charge_rate(b, nd, s, t)
        t = _mx_loop_c0
        s.v_av_pp_at_BEF_WD = phase_av_pp_at_BEF_WD(b, nd, s, t)
        s.r_av_pp_at_BEF_WD[t & 0] = s.v_av_pp_at_BEF_WD
        t = _mx_loop_c0
        s.v_free_wd_avail = phase_free_wd_avail(b, nd, s, t)
        s.r_free_wd_avail[t & 1] = s.v_free_wd_avail
        t = _mx_loop_c0
        s.v_wd_free_pp = phase_wd_free_pp(b, nd, s, t)
        s.r_wd_free_pp[t & 1] = s.v_wd_free_pp
        t = _mx_loop_c0
        s.v_free_wd_remain = phase_free_wd_remain(b, nd, s, t)
        t = _mx_loop_c0
        s.v_surr_excess_pp = phase_surr_excess_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_surr_charge_pp = phase_surr_charge_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_av_pp_at_BEF_INV = phase_av_pp_at_BEF_INV(b, nd, s, t)
        t = _mx_loop_c0
        s.v_inv_income_pp = phase_inv_income_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_interest_credited_pp = phase_interest_credited_pp(b, nd, s, t)
        s.r_interest_credited_pp[t & 15] = s.v_interest_credited_pp
        t = _mx_loop_c0
        s.v_prem_accum_gmir_pp = phase_prem_accum_gmir_pp(b, nd, s, t)
        s.r_prem_accum_gmir_pp[t & 1] = s.v_prem_accum_gmir_pp
        t = _mx_loop_c0
        s.v_mva_pp = phase_mva_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_surr_value_pp = phase_surr_value_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_excess_pp = phase_wd_excess_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_charge_pp = phase_wd_charge_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_mva_pp = phase_wd_mva_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_payment_pp = phase_wd_payment_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mgsv_wd_deduct_pp = phase_mgsv_wd_deduct_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mgsv_charge_pp = phase_mgsv_charge_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_prem_to_mgsv_pp = phase_prem_to_mgsv_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mgsv_pp = phase_mgsv_pp(b, nd, s, t)
        s.r_mgsv_pp[t & 1] = s.v_mgsv_pp
        t = _mx_loop_c0
        s.v_surr_benefit_pp = phase_surr_benefit_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_lapse_dyn_rate = phase_lapse_dyn_rate(b, nd, s, t)
        t = _mx_loop_c0
        s.v_lapse_rate_base = phase_lapse_rate_base(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mva_term_years = phase_mva_term_years(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mva_term = phase_mva_term(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mva_in_force = phase_mva_in_force(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mva_lapse_factor_at = phase_mva_lapse_factor_at(b, nd, s, t)
        t = _mx_loop_c0
        s.v_lapse_rate = phase_lapse_rate(b, nd, s, t)
        t = _mx_loop_c0
        s.v_lapse_rate_mth = phase_lapse_rate_mth(b, nd, s, t)
        s.r_lapse_rate_mth[t & 1] = s.v_lapse_rate_mth
        t = _mx_loop_c0
        s.v_pols_if_at_AFT_DECR = phase_pols_if_at_AFT_DECR(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_maturity = phase_pols_maturity(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_decr_MATURITY = phase_pols_decr_MATURITY(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claim_pp_MATURITY = phase_claim_pp_MATURITY(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_MATURITY = phase_claims_MATURITY(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_lapse = phase_pols_lapse(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_decr_LAPSE = phase_pols_decr_LAPSE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claim_pp_LAPSE = phase_claim_pp_LAPSE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_LAPSE = phase_claims_LAPSE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_if_at_BEF_MORT = phase_pols_if_at_BEF_MORT(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_death = phase_pols_death(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_decr_DEATH = phase_pols_decr_DEATH(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claim_pp_DEATH = phase_claim_pp_DEATH(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_DEATH = phase_claims_DEATH(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_if = phase_pols_if(b, nd, s, t)
        t = _mx_loop_c0
        s.v_withdrawals = phase_withdrawals(b, nd, s, t)
        t = _mx_loop_c0
        s.v_annuitization_pp = phase_annuitization_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claim_pp_ANNUITIZATION = phase_claim_pp_ANNUITIZATION(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_ANNUITIZATION = phase_claims_ANNUITIZATION(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_ALL = phase_claims_ALL(b, nd, s, t)
        t = _mx_loop_c0
        s.v_inflation_factor = phase_inflation_factor(b, nd, s, t)
        t = _mx_loop_c0
        s.v_expenses = phase_expenses(b, nd, s, t)
        t = _mx_loop_c0
        s.v_premiums = phase_premiums(b, nd, s, t)
        t = _mx_loop_c0
        s.v_premium_taxes = phase_premium_taxes(b, nd, s, t)
        t = _mx_loop_c0
        s.v_commissions = phase_commissions(b, nd, s, t)
        t = _mx_loop_c0
        s.v_net_cf = phase_net_cf(b, nd, s, t)
        report_boundary(s, _mx_loop_c0, horizon, out)
        if decisions != NULL:
            decisions_boundary(s, _mx_loop_c0, horizon, decisions)

ctypedef void (*ProjectionFn)(Book *, State *, i64, i64, double *, i64 *) noexcept nogil
cdef volatile ProjectionFn run_projection = project

QUANTITIES = ('pols_if', 'premiums', 'withdrawals', 'claims_death', 'claims_lapse', 'claims_annuitization', 'claims_maturity', 'commissions', 'expenses', 'premium_taxes', 'net_cf')
DECISIONS = ('duration_mth', 'is_active', 'in_gp_window', 'duration', 'age', 'gp_index', 'surr_charge_id', 'policy_year', 'surr_charge_year', 'mva_term_years', 'mva_in_force')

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
        if self.space.issue_age_max != 85:
            raise ValueError("Scheduled reference issue_age_max has changed")
        if self.space.maturity_age != 100:
            raise ValueError("Scheduled reference maturity_age has changed")
        if float(self.space.net_consideration_ratio).hex() != '0x1.c000000000000p-1':
            raise ValueError("Scheduled reference net_consideration_ratio has changed")
        if float(self.space.load_prem_rate).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference load_prem_rate has changed")
        if float(self.space.renewal_spread).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference renewal_spread has changed")
        if float(self.space.comm_rate_acq).hex() != '0x1.47ae147ae147bp-6':
            raise ValueError("Scheduled reference comm_rate_acq has changed")
        if float(self.space.expense_acq).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference expense_acq has changed")
        if float(self.space.expense_maint).hex() != '0x1.9000000000000p+5':
            raise ValueError("Scheduled reference expense_maint has changed")
        if float(self.space.inflation_rate).hex() != '0x1.999999999999ap-6':
            raise ValueError("Scheduled reference inflation_rate has changed")
        if float(self.space.free_wd_util).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference free_wd_util has changed")
        if float(self.space.annuitization_rate_window).hex() != '0x1.47ae147ae147bp-7':
            raise ValueError("Scheduled reference annuitization_rate_window has changed")
        if float(self.space.lapse_base_igp).hex() != '0x1.47ae147ae147bp-7':
            raise ValueError("Scheduled reference lapse_base_igp has changed")
        if float(self.space.lapse_base_shock).hex() != '0x1.8000000000000p-1':
            raise ValueError("Scheduled reference lapse_base_shock has changed")
        if float(self.space.lapse_base_post1).hex() != '0x1.999999999999ap-4':
            raise ValueError("Scheduled reference lapse_base_post1 has changed")
        if float(self.space.lapse_base_post2).hex() != '0x1.3333333333333p-4':
            raise ValueError("Scheduled reference lapse_base_post2 has changed")
        if float(self.space.lapse_base_ult).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference lapse_base_ult has changed")
        if float(self.space.lapse_rate_min).hex() != '0x1.47ae147ae147bp-8':
            raise ValueError("Scheduled reference lapse_rate_min has changed")
        if float(self.space.lapse_rate_max).hex() != '0x1.ccccccccccccdp-1':
            raise ValueError("Scheduled reference lapse_rate_max has changed")
        if float(self.space.lapse_slope).hex() != '0x1.4000000000000p+0':
            raise ValueError("Scheduled reference lapse_slope has changed")
        if float(self.space.lapse_buffer).hex() != '0x1.47ae147ae147bp-8':
            raise ValueError("Scheduled reference lapse_buffer has changed")
        if float(self.space.lapse_itm_gate).hex() != '0x1.4000000000000p+2':
            raise ValueError("Scheduled reference lapse_itm_gate has changed")
        if float(self.space.lapse_exp_sc).hex() != '0x1.0000000000000p+1':
            raise ValueError("Scheduled reference lapse_exp_sc has changed")
        if float(self.space.lapse_exp_post).hex() != '0x1.4000000000000p+1':
            raise ValueError("Scheduled reference lapse_exp_post has changed")
        if float(self.space.gmir_band_low).hex() != '0x1.47ae147ae147bp-7':
            raise ValueError("Scheduled reference gmir_band_low has changed")
        if float(self.space.gmir_band_high).hex() != '0x1.999999999999ap-6':
            raise ValueError("Scheduled reference gmir_band_high has changed")
        if float(self.space.gmir_factor_low).hex() != '0x1.4000000000000p+0':
            raise ValueError("Scheduled reference gmir_factor_low has changed")
        if float(self.space.gmir_factor_mid).hex() != '0x1.0000000000000p+0':
            raise ValueError("Scheduled reference gmir_factor_mid has changed")
        if float(self.space.gmir_factor_high).hex() != '0x1.6666666666666p-1':
            raise ValueError("Scheduled reference gmir_factor_high has changed")
        if float(self.space.mva_lapse_factor).hex() != '0x1.6666666666666p-2':
            raise ValueError("Scheduled reference mva_lapse_factor has changed")
        if float(self.space.mva_admin_spread).hex() != '0x1.47ae147ae147bp-9':
            raise ValueError("Scheduled reference mva_admin_spread has changed")
        if float(self.space.mva_factor_rate_split).hex() != '0x1.eb851eb851eb8p-5':
            raise ValueError("Scheduled reference mva_factor_rate_split has changed")
        if float(self.space.mgsv_stat_step).hex() != '0x1.0624dd2f1a9fcp-11':
            raise ValueError("Scheduled reference mgsv_stat_step has changed")
        if float(self.space.mgsv_stat_spread).hex() != '0x1.999999999999ap-7':
            raise ValueError("Scheduled reference mgsv_stat_spread has changed")
        if float(self.space.mgsv_stat_cap).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference mgsv_stat_cap has changed")
        if float(self.space.mgsv_stat_floor).hex() != '0x1.89374bc6a7efap-10':
            raise ValueError("Scheduled reference mgsv_stat_floor has changed")
        if float(self.space.check_tol_av).hex() != '0x1.0c6f7a0b5ed8dp-20':
            raise ValueError("Scheduled reference check_tol_av has changed")
        if float(self.space.check_tol_pols).hex() != '0x1.19799812dea11p-40':
            raise ValueError("Scheduled reference check_tol_pols has changed")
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
        if self.space.BEF_WD != 5:
            raise ValueError("Scheduled reference BEF_WD has changed")
        if self.space.BEF_INV != 6:
            raise ValueError("Scheduled reference BEF_INV has changed")
        if self.space.EOM != 7:
            raise ValueError("Scheduled reference EOM has changed")
        if self.space.DEATH != 0:
            raise ValueError("Scheduled reference DEATH has changed")
        if self.space.LAPSE != 1:
            raise ValueError("Scheduled reference LAPSE has changed")
        if self.space.ANNUITIZATION != 2:
            raise ValueError("Scheduled reference ANNUITIZATION has changed")
        if self.space.MATURITY != 3:
            raise ValueError("Scheduled reference MATURITY has changed")
        if self.space.ALL != 4:
            raise ValueError("Scheduled reference ALL has changed")
        if self.space.MVA_REF_YIELD != 0:
            raise ValueError("Scheduled reference MVA_REF_YIELD has changed")
        if self.space.MARKET_RATE != 1:
            raise ValueError("Scheduled reference MARKET_RATE has changed")
        if self.space.NONE != 0:
            raise ValueError("Scheduled reference NONE has changed")
        if self.space.INITIAL != 1:
            raise ValueError("Scheduled reference INITIAL has changed")
        if self.space.RENEWAL != 2:
            raise ValueError("Scheduled reference RENEWAL has changed")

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
        array = np.require(self.data.credit_rate_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for credit_rate_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_credit_rate_init = <const double *>&storage[0]
        array = np.require(self.data.declared_rate_initial(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for declared_rate_initial")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_declared_rate_initial = <const double *>&storage[0]
        array = np.require(self.data.duration_mth(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for duration_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_duration_mth = <const i64 *>&storage[0]
        array = np.require(self.data.free_wd_allow_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for free_wd_allow_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_free_wd_allow_init = <const double *>&storage[0]
        array = np.require(self.data.free_wd_mva_exempt(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for free_wd_mva_exempt")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_free_wd_mva_exempt = <const i64 *>&storage[0]
        array = np.require(self.data.free_wd_rate(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for free_wd_rate")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_free_wd_rate = <const double *>&storage[0]
        array = np.require(self.data.free_wd_remain_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for free_wd_remain_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_free_wd_remain_init = <const double *>&storage[0]
        array = np.require(self.data.gmir(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for gmir")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_gmir = <const double *>&storage[0]
        array = np.require(self.data.guar_period(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for guar_period")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_guar_period = <const i64 *>&storage[0]
        array = np.require(self.data.interest_credited_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for interest_credited_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_interest_credited_pp_init = <const double *>&storage[0]
        array = np.require(self.data.interest_credited_pp_prev_anniv_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for interest_credited_pp_prev_anniv_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_interest_credited_pp_prev_anniv_init = <const double *>&storage[0]
        array = np.require(self.data.is_annual_redeclare(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_annual_redeclare")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_annual_redeclare = <const i64 *>&storage[0]
        array = np.require(self.data.is_cap_asym_sc_snfl(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_cap_asym_sc_snfl")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_cap_asym_sc_snfl = <const i64 *>&storage[0]
        array = np.require(self.data.is_cap_gmir_floor(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_cap_gmir_floor")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_cap_gmir_floor = <const i64 *>&storage[0]
        array = np.require(self.data.is_cap_min_sc_interest(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_cap_min_sc_interest")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_cap_min_sc_interest = <const i64 *>&storage[0]
        array = np.require(self.data.is_cap_none(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_cap_none")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_cap_none = <const i64 *>&storage[0]
        array = np.require(self.data.is_cap_sym_sc(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_cap_sym_sc")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_cap_sym_sc = <const i64 *>&storage[0]
        array = np.require(self.data.is_declared_differential(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_declared_differential")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_declared_differential = <const i64 *>&storage[0]
        array = np.require(self.data.is_geometric(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_geometric")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_geometric = <const i64 *>&storage[0]
        array = np.require(self.data.is_interest_only(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_interest_only")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_interest_only = <const i64 *>&storage[0]
        array = np.require(self.data.is_linear_duration(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_linear_duration")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_linear_duration = <const i64 *>&storage[0]
        array = np.require(self.data.is_pct_av(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_pct_av")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_pct_av = <const i64 *>&storage[0]
        array = np.require(self.data.is_rollover(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_rollover")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_rollover = <const i64 *>&storage[0]
        array = np.require(self.data.is_wd_gross(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_wd_gross")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_wd_gross = <const i64 *>&storage[0]
        array = np.require(self.data.is_wd_net_of_charges(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_wd_net_of_charges")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_wd_net_of_charges = <const i64 *>&storage[0]
        array = np.require(self.data.market_rate_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (4, 1):
            raise ValueError("Invalid table shape for market_rate_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_market_rate_array = <const double *>&storage[0]
        array = np.require(self.data.mgsv_annual_charge(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for mgsv_annual_charge")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mgsv_annual_charge = <const double *>&storage[0]
        array = np.require(self.data.mgsv_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for mgsv_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mgsv_pp_init = <const double *>&storage[0]
        array = np.require(self.data.mgsv_rate(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for mgsv_rate")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mgsv_rate = <const double *>&storage[0]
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
        array = np.require(self.data.mort_schedule(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for mort_schedule")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_schedule = <const i64 *>&storage[0]
        array = np.require(self.data.mort_table_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3, 121):
            raise ValueError("Invalid table shape for mort_table_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_table_array = <const double *>&storage[0]
        array = np.require(self.data.mva_factor_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (11, 2):
            raise ValueError("Invalid table shape for mva_factor_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mva_factor_array = <const double *>&storage[0]
        self.book.v_mva_factor_last_year = self.data.mva_factor_last_year()
        array = np.require(self.data.mva_ref_yield_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (4, 1):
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
        array = np.require(self.data.mva_ref_yield_locked_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for mva_ref_yield_locked_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mva_ref_yield_locked_init = <const double *>&storage[0]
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
        array = np.require(self.data.prem_accum_gmir_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for prem_accum_gmir_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_prem_accum_gmir_pp_init = <const double *>&storage[0]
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
        array = np.require(self.data.scenario_first_mths(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (4,):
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
        array = np.require(self.data.surr_charge_age_cap_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (101,):
            raise ValueError("Invalid table shape for surr_charge_age_cap_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_surr_charge_age_cap_array = <const double *>&storage[0]
        self.book.v_surr_charge_age_cap_first = self.data.surr_charge_age_cap_first()
        self.book.v_surr_charge_age_cap_last = self.data.surr_charge_age_cap_last()
        array = np.require(self.data.surr_charge_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3, 6):
            raise ValueError("Invalid table shape for surr_charge_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_surr_charge_array = <const double *>&storage[0]
        array = np.require(self.data.surr_charge_last_years(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3,):
            raise ValueError("Invalid table shape for surr_charge_last_years")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_surr_charge_last_years = <const i64 *>&storage[0]
        array = np.require(self.data.wd_amount_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (4, 30):
            raise ValueError("Invalid table shape for wd_amount_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wd_amount_array = <const double *>&storage[0]
        self.book.v_wd_last_mth = self.data.wd_last_mth()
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
        out = np.zeros((11, 495), dtype=np.float64)
        cdef double[:, ::1] view = out
        for item in range(count):
            run_projection(&self.book, &state, item % self.book.nrows, 495, &view[0, 0], NULL)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        return out

    def shipped(self, bint include_decisions=False):
        cdef State state
        cdef i64 item
        cdef i64 *trace = NULL
        cdef i64[:, :, ::1] discrete
        self.check_ready()
        out = np.zeros((self.book.nrows, 11, 495), dtype=np.float64)
        cdef double[:, :, ::1] view = out
        if include_decisions:
            decisions = np.zeros((self.book.nrows, 11, 495), dtype=np.int64)
            discrete = decisions
        for item in range(self.book.nrows):
            if include_decisions and 11:
                trace = &discrete[item, 0, 0]
            run_projection(&self.book, &state, item, 495, &view[item, 0, 0], trace)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        if include_decisions:
            return out, decisions
        return out
