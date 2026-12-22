# cython: language_level=3, cdivision=True, boundscheck=False, wraparound=False
# distutils: language = c++
import numpy as np
from ULB_UK_SEC_nomx_cy._mx_classes cimport _c_Projection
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
    const i64 * v__mx_bound_proj_len
    const i64 * v_age_at_entry
    const double * v_amc_rate
    const double * v_av_pp_init
    const double * v_db_uplift
    const i64 * v_duration_mth
    const double * v_further_costs_rate
    const i64 * v_gmdb_flag
    i64 v_mort_age_first
    i64 v_mort_age_last
    const i64 * v_mort_schedule
    const double * v_mort_table_array
    const double * v_oac_rate
    const i64 * v_point_id
    const double * v_policy_count
    const double * v_premium
    i64 v_surr_last_year
    const double * v_surr_table_array
    const double * v_tax_provision_rate
    const double * v_wd_cum_pp_init
    const i64 * v_wd_pattern_code
    const double * v_wd_rate_custom
    double *assumption_mort_rate_mth
    double *assumption_surr_rate_mth

from libc.math cimport erf, exp, log, sqrt
from libc.string cimport memcpy

cdef struct State:
    i64 length, err, cell_error
    double k_further_costs_rate
    double k_further_costs_rate_mth
    double k_av_pp_init
    i64 k_wd_pattern_code
    double k_wd_rate
    double k_wd_cum_pp_init
    i64 k_age_at_entry
    i64 k_horizon_mths
    double k_policy_count
    i64 k_duration_mth_init
    double k_pols_if_init
    i64 k_t_entry
    double k_db_uplift
    i64 k_proj_len
    double k_oac_rate
    double k_amc_rate
    double k_amc_rate_mth
    double k_fund_return_mth
    bint k_gmdb_flag
    double k_premium
    double k_tax_provision_rate
    i64 k_mort_schedule
    i64 v_duration_mth
    bint v_is_active
    i64 v_duration
    i64 v_policy_year
    double v_pols_if_at_BEF_NB
    double r_pols_if_at_BEF_NB[16]
    double v_pols_new_biz
    double r_pols_new_biz[2]
    double v_pols_if_at_BEF_DECR
    double v_pols_if
    double v_pols_death
    bint done_pols_death
    double v_gmdb_guarantee_pp
    double v_av_pp
    double r_av_pp[16]
    double v_fund_growth_pp
    double v_tax_provision_pp
    double v_av_pp_grown_refusal
    bint done_av_pp_grown_refusal
    double v_av_pp_at_AFT_GROWTH
    double v_further_costs_pp
    double v_amc_pp
    double v_av_pp_at_AFT_CHARGE
    double v_gmdb_charge_pp
    double r_gmdb_charge_pp[2]
    double v_amc_charges
    double v_wd_cap_pp
    double v_further_costs
    double v_adviser_charge_pp
    double r_adviser_charge_pp[2]
    double v_pols_if_at_BEF_SURR
    bint done_pols_if_at_BEF_SURR
    double v_pols_if_at_AFT_DECR
    double r_pols_if_at_AFT_DECR[2]
    double v_expenses
    double v_wd_pp
    double r_wd_pp[2]
    double v_av_pp_at_AFT_WD
    double r_av_pp_at_AFT_WD[2]
    double v_death_strain_pp
    double v_death_strain
    double v_gmdb_charges
    double v_net_cf
    double v_pols_surr
    bint done_pols_surr
    double v_unit_releases
    double v_claims_SURRENDER
    double v_claims_DEATH
    double v_wd_cum_pp
    double r_wd_cum_pp[16]
    double v_withdrawals
    double v_tax_provisions
    i64 time_surr_rate
    double value_surr_rate
    i64 time_mort_rate
    double value_mort_rate
    i64 time_inflation_factor
    double value_inflation_factor
    i64 time_mort_rate_mth
    double value_mort_rate_mth
    i64 time_surr_rate_mth
    double value_surr_rate_mth

cdef inline double h_pols_if_at_BEF_NB(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_pols_if_at_BEF_NB[month & 15]

cdef inline double h_pols_new_biz(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_pols_new_biz[month & 1]

cdef inline double h_av_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_av_pp[month & 15]

cdef inline double h_gmdb_charge_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_gmdb_charge_pp[month & 1]

cdef inline double h_adviser_charge_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_adviser_charge_pp[month & 1]

cdef inline double h_pols_if_at_AFT_DECR(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_pols_if_at_AFT_DECR[month & 1]

cdef inline double h_wd_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_wd_pp[month & 1]

cdef inline double h_av_pp_at_AFT_WD(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_av_pp_at_AFT_WD[month & 1]

cdef inline double h_wd_cum_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_wd_cum_pp[month & 15]
cdef inline double constant_further_costs_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_further_costs_rate[nd]

cdef inline double constant_further_costs_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.k_further_costs_rate) / (12.0))

cdef inline double constant_av_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_av_pp_init[nd]

cdef inline i64 constant_wd_pattern_code(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_wd_pattern_code[nd]

cdef inline double constant_wd_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_p = 0
    l_p = s.k_wd_pattern_code
    if ((l_p) == (<i64>0)):
        return 0.0
    if ((l_p) == (<i64>1)):
        return 0.05
    return b.v_wd_rate_custom[nd]

cdef inline double constant_wd_cum_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_wd_cum_pp_init[nd]

cdef inline i64 constant_age_at_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_age_at_entry[nd]

cdef inline i64 constant_horizon_mths(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(<i64>120) - <u64>(s.k_age_at_entry))))))

cdef inline double constant_policy_count(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_count[nd]

cdef inline i64 constant_duration_mth_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_duration_mth[nd]

cdef inline double constant_pols_if_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.k_duration_mth_init) > (<i64>0)) else 0.0)

cdef inline i64 constant_t_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_i(<i64>0, (<i64>(0 - <u64>(s.k_duration_mth_init))))

cdef inline double constant_db_uplift(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_db_uplift[nd]

cdef inline i64 constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v__mx_bound_proj_len[nd]

cdef inline double constant_oac_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_oac_rate[nd]

cdef inline double constant_amc_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_amc_rate[nd]

cdef inline double constant_amc_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.k_amc_rate) / (12.0))

cdef inline double constant_fund_return_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((pow_d_(&s.err, 1.05, 0.08333333333333333)) - (1.0))

cdef inline bint constant_gmdb_flag(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_gmdb_flag[nd]) != (<i64>0))

cdef inline double constant_premium(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_premium[nd]

cdef inline double constant_tax_provision_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_tax_provision_rate[nd]

cdef inline i64 constant_mort_schedule(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_mort_schedule[nd]

cdef inline i64 phase_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline bint phase_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (s.v_duration_mth)) and ((s.v_duration_mth) < (s.k_horizon_mths)))

cdef inline i64 phase_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, s.v_duration_mth, <i64>12)

cdef inline i64 phase_policy_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.v_duration) + <u64>(<i64>1)))

cdef inline double phase_pols_if_at_BEF_NB(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or ((t) >= (s.k_proj_len))):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return s.k_pols_if_init
    if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
        return call_keyed_pols_if_py(b, nd, s, t, s.v_policy_year)
    return ((((((h_pols_if_at_BEF_NB(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (h_pols_new_biz(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))) * (((1.0) - (bound_input_mort_rate_mth(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))) * (((1.0) - (bound_input_surr_rate_mth(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))

cdef inline double phase_pols_new_biz(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.v_duration_mth) == (<i64>0)) else 0.0)

cdef inline double phase_pols_if_at_BEF_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_pols_if_at_BEF_NB) + (s.v_pols_new_biz))

cdef inline double phase_pols_if(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_pols_if_at_BEF_DECR

cdef inline double phase_pols_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or ((t) >= (s.k_proj_len))):
        return 0.0
    return ((s.v_pols_if) * (bound_input_mort_rate_mth(b, nd, s, t)))

cdef inline double conditional_pols_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_pols_death:
        s.v_pols_death = phase_pols_death(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_pols_death = True
    return s.v_pols_death

cdef inline double phase_gmdb_guarantee_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_drawn = 0
    if ((not (s.k_gmdb_flag)) or (not (s.v_is_active))):
        return 0.0
    l_drawn = (h_wd_cum_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_wd_cum_pp_init)
    return max_d(0.0, ((s.k_premium) - (l_drawn)))

cdef inline double phase_av_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_charged = 0
    cdef double l_grown = 0
    cdef double l_growth = 0
    cdef double l_uf = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return s.k_av_pp_init
    if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
        return call_keyed_av_pp_py(b, nd, s, t, s.v_policy_year)
    l_uf = h_av_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    l_growth = ((s.k_fund_return_mth) * (l_uf))
    l_grown = ((((l_uf) + (l_growth))) - (((s.k_tax_provision_rate) * (l_growth))))
    l_charged = ((((l_grown) - (((s.k_amc_rate_mth) * (l_grown))))) - (((s.k_further_costs_rate_mth) * (l_grown))))
    return max_d(0.0, ((((((l_charged) - (h_wd_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))) - (h_adviser_charge_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))) - (h_gmdb_charge_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)))))

cdef inline double phase_fund_growth_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.k_fund_return_mth) * (s.v_av_pp))

cdef inline double phase_tax_provision_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.k_tax_provision_rate) * (s.v_fund_growth_pp))

cdef inline double phase_av_pp_grown_refusal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_grown = 0
    l_grown = ((((s.v_av_pp) + (s.v_fund_growth_pp))) - (s.v_tax_provision_pp))
    if (not (((l_grown) <= (1.7976931348623157e+308)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    return l_grown

cdef inline double conditional_av_pp_grown_refusal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_av_pp_grown_refusal:
        s.v_av_pp_grown_refusal = phase_av_pp_grown_refusal(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_av_pp_grown_refusal = True
    return s.v_av_pp_grown_refusal

cdef inline double phase_av_pp_at_AFT_GROWTH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_grown = 0
    l_grown = ((((s.v_av_pp) + (s.v_fund_growth_pp))) - (s.v_tax_provision_pp))
    if (not (((l_grown) <= (1.7976931348623157e+308)))):
        return conditional_av_pp_grown_refusal(b, nd, s, t + (0))
    return l_grown

cdef inline double phase_further_costs_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.k_further_costs_rate_mth) * (s.v_av_pp_at_AFT_GROWTH))

cdef inline double phase_amc_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.k_amc_rate_mth) * (s.v_av_pp_at_AFT_GROWTH))

cdef inline double phase_av_pp_at_AFT_CHARGE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((s.v_av_pp_at_AFT_GROWTH) - (s.v_amc_pp))) - (s.v_further_costs_pp))

cdef inline double phase_gmdb_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_naar = 0
    if ((not (s.k_gmdb_flag)) or (not (s.v_is_active))):
        return 0.0
    l_naar = max_d(0.0, ((s.v_gmdb_guarantee_pp) - (((s.k_db_uplift) * (s.v_av_pp_at_AFT_CHARGE)))))
    return ((bound_input_mort_rate_mth(b, nd, s, t)) * (l_naar))

cdef inline double phase_amc_charges(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_amc_pp) * (s.v_pols_if))

cdef inline double phase_wd_cap_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_floor = 0
    cdef double l_fund = 0
    if (not (s.v_is_active)):
        return 0.0
    l_fund = s.v_av_pp_at_AFT_CHARGE
    l_floor = s.k_premium
    return ((0.075) * (max_d(l_fund, l_floor)))

cdef inline double phase_further_costs(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_further_costs_pp) * (s.v_pols_if))

cdef inline double phase_adviser_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((s.k_oac_rate) / (12.0))) * (s.v_av_pp_at_AFT_CHARGE))

cdef inline double phase_pols_if_at_BEF_SURR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or ((t) >= (s.k_proj_len))):
        return 0.0
    return ((s.v_pols_if) * (((1.0) - (bound_input_mort_rate_mth(b, nd, s, t)))))

cdef inline double conditional_pols_if_at_BEF_SURR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_pols_if_at_BEF_SURR:
        s.v_pols_if_at_BEF_SURR = phase_pols_if_at_BEF_SURR(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_pols_if_at_BEF_SURR = True
    return s.v_pols_if_at_BEF_SURR

cdef inline double phase_pols_if_at_AFT_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or ((t) >= ((<i64>(<u64>(s.k_proj_len) - <u64>(<i64>1)))))):
        return 0.0
    return ((conditional_pols_if_at_BEF_SURR(b, nd, s, t + (0))) * (((1.0) - (bound_input_surr_rate_mth(b, nd, s, t)))))

cdef inline double phase_expenses(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((300.0) * (s.v_pols_new_biz))) + (((((5.0) * (cached_inflation_factor(b, nd, s, t)))) * (s.v_pols_if))))

cdef inline double phase_wd_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_ac = 0
    cdef double l_available = 0
    cdef double l_gc = 0
    cdef double l_room = 0
    cdef double l_scheduled = 0
    if (not (s.v_is_active)):
        return 0.0
    l_scheduled = ((((s.k_wd_rate) * (s.k_premium))) / (12.0))
    l_ac = s.v_adviser_charge_pp
    l_gc = s.v_gmdb_charge_pp
    l_room = max_d(0.0, ((((s.v_wd_cap_pp) / (12.0))) - (l_ac)))
    l_available = max_d(0.0, ((((s.v_av_pp_at_AFT_CHARGE) - (l_ac))) - (l_gc)))
    return min_d(min_d(l_scheduled, l_room), l_available)

cdef inline double phase_av_pp_at_AFT_WD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0, ((((((s.v_av_pp_at_AFT_CHARGE) - (s.v_wd_pp))) - (s.v_adviser_charge_pp))) - (s.v_gmdb_charge_pp)))

cdef inline double phase_death_strain_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_strain = 0
    cdef double l_uf = 0
    l_uf = s.v_av_pp_at_AFT_WD
    l_strain = ((((s.k_db_uplift) - (1.0))) * (l_uf))
    if s.k_gmdb_flag:
        l_strain = ((l_strain) + (max_d(0.0, ((s.v_gmdb_guarantee_pp) - (((s.k_db_uplift) * (l_uf)))))))
    return l_strain

cdef inline double phase_death_strain(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_death_strain_pp) * (conditional_pols_death(b, nd, s, t + (0))))

cdef inline double phase_gmdb_charges(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_gmdb_charge_pp) * (s.v_pols_if))

cdef inline double phase_net_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((((s.v_amc_charges) + (s.v_gmdb_charges))) - (s.v_expenses))) - (s.v_death_strain))

cdef inline double phase_pols_surr(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or ((t) >= (s.k_proj_len))):
        return 0.0
    return ((conditional_pols_if_at_BEF_SURR(b, nd, s, t + (0))) * (bound_input_surr_rate_mth(b, nd, s, t)))

cdef inline double conditional_pols_surr(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_pols_surr:
        s.v_pols_surr = phase_pols_surr(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_pols_surr = True
    return s.v_pols_surr

cdef inline double phase_unit_releases(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_av_pp_at_AFT_WD) * (((conditional_pols_death(b, nd, s, t + (0))) + (conditional_pols_surr(b, nd, s, t + (0))))))

cdef inline double phase_claims_SURRENDER(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_uf = 0
    l_uf = s.v_av_pp_at_AFT_WD
    return ((l_uf) * (conditional_pols_surr(b, nd, s, t + (0))))

cdef inline double phase_claims_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_benefit = 0
    cdef double l_uf = 0
    l_uf = s.v_av_pp_at_AFT_WD
    l_benefit = ((s.k_db_uplift) * (l_uf))
    if s.k_gmdb_flag:
        l_benefit = max_d(l_benefit, s.v_gmdb_guarantee_pp)
    return ((l_benefit) * (conditional_pols_death(b, nd, s, t + (0))))

cdef inline double phase_wd_cum_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prior = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        l_prior = s.k_wd_cum_pp_init
    else:
        if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
            l_prior = call_keyed_wd_cum_pp_py(b, nd, s, t, s.v_policy_year)
        else:
            l_prior = h_wd_cum_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    return ((((l_prior) + (s.v_wd_pp))) + (s.v_adviser_charge_pp))

cdef inline double phase_withdrawals(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((s.v_wd_pp) + (s.v_adviser_charge_pp))) * (s.v_pols_if))

cdef inline double phase_tax_provisions(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_tax_provision_pp) * (s.v_pols_if))

cdef inline i64 call_pure_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline bint call_pure_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (call_pure_duration_mth(b, nd, s, t))) and ((call_pure_duration_mth(b, nd, s, t)) < (s.k_horizon_mths)))

cdef inline i64 call_pure_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, call_pure_duration_mth(b, nd, s, t), <i64>12)

cdef inline i64 call_pure_policy_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(call_pure_duration(b, nd, s, t)) + <u64>(<i64>1)))

cdef inline double call_pure_allow_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    return (1.5 if ((call_pure_policy_year(b, nd, s, t)) > (<i64>20)) else 1.0)

cdef inline double call_pure_surr_rate_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_y = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    l_y = min_i(call_pure_policy_year(b, nd, s, t), b.v_surr_last_year)
    return b.v_surr_table_array[1 * ix_(&s.err, l_y, 12)]

cdef inline double call_pure_return_12m(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return 0.05

cdef inline double call_pure_perf_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_shortfall = 0
    l_shortfall = max_d(0.0, ((0.05) - (call_pure_return_12m(b, nd, s, t))))
    return min_d(2.0, ((1.0) + (((2.0) * (l_shortfall)))))

cdef inline double call_pure_surr_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_w = 0
    l_w = min_d(0.35, ((((call_pure_surr_rate_base(b, nd, s, t)) * (call_pure_perf_factor(b, nd, s, t)))) * (call_pure_allow_factor(b, nd, s, t))))
    if (not ((((l_w) >= (0.0)) and ((l_w) <= (1.0))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 2
        return 0
    return l_w

cdef inline double cached_surr_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_surr_rate != t:
        s.value_surr_rate = call_pure_surr_rate(b, nd, s, t)
        s.time_surr_rate = t
    return s.value_surr_rate

cdef inline i64 call_pure_age(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_age_at_entry) + <u64>(call_pure_duration(b, nd, s, t))))

cdef inline double call_pure_mort_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_x = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    l_x = min_i(call_pure_age(b, nd, s, t), <i64>120)
    if (((l_x) < (b.v_mort_age_first)) or ((l_x) > (b.v_mort_age_last))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 3
        return 0
    return min_d(((b.v_mort_table_array[1 * ix_(&s.err, s.k_mort_schedule, 2) + 1 * 2 * ix_(&s.err, l_x, 121)]) * (0.8)), 1.0)

cdef inline double cached_mort_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate != t:
        s.value_mort_rate = call_pure_mort_rate(b, nd, s, t)
        s.time_mort_rate = t
    return s.value_mort_rate

cdef inline double call_pure_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_factor = 0
    cdef i64 l_n = 0
    l_base = 1.025
    l_n = floordiv_i_(&s.err, t, <i64>12)
    l_factor = pow_d_(&s.err, l_base, (<double>(l_n)))
    if (((((l_factor) - (l_factor))) != (0.0)) and ((((l_base) - (l_base))) == (0.0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 4
        return 0
    return l_factor

cdef inline double cached_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_inflation_factor != t:
        s.value_inflation_factor = call_pure_inflation_factor(b, nd, s, t)
        s.time_inflation_factor = t
    return s.value_inflation_factor

cdef inline double call_pure_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (cached_mort_rate(b, nd, s, t))), 0.08333333333333333)))

cdef inline double cached_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_mth != t:
        s.value_mort_rate_mth = call_pure_mort_rate_mth(b, nd, s, t)
        s.time_mort_rate_mth = t
    return s.value_mort_rate_mth

cdef inline double bound_input_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double value
    if b.assumption_mort_rate_mth != NULL and 0 <= t < 780:
        value = b.assumption_mort_rate_mth[nd * 780 + t]
        if value == value:
            return value
    return call_pure_mort_rate_mth(b, nd, s, t)

cdef inline double call_pure_surr_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (cached_surr_rate(b, nd, s, t))), 0.08333333333333333)))

cdef inline double cached_surr_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_surr_rate_mth != t:
        s.value_surr_rate_mth = call_pure_surr_rate_mth(b, nd, s, t)
        s.time_surr_rate_mth = t
    return s.value_surr_rate_mth

cdef inline double bound_input_surr_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double value
    if b.assumption_surr_rate_mth != NULL and 0 <= t < 780:
        value = b.assumption_surr_rate_mth[nd * 780 + t]
        if value == value:
            return value
    return call_pure_surr_rate_mth(b, nd, s, t)

cdef inline double call_keyed_wd_cum_pp_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_first = 0
    cdef i64 l_last = 0
    cdef i64 l_s = 0
    l_d = s.k_duration_mth_init
    l_first = max_i(s.k_t_entry, (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>2))))))) - <u64>(l_d))))
    l_last = (<i64>(<u64>((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>1))))))) - <u64>(<i64>1)))) - <u64>(l_d)))
    for l_s in range(l_first, l_last, 1):
        h_wd_cum_pp(s, l_s, t + (0))
    return h_wd_cum_pp(s, l_last, t + (0))

cdef inline double call_keyed_av_pp_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_first = 0
    cdef i64 l_last = 0
    cdef i64 l_s = 0
    l_d = s.k_duration_mth_init
    l_first = max_i(s.k_t_entry, (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>2))))))) - <u64>(l_d))))
    l_last = (<i64>(<u64>((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>1))))))) - <u64>(<i64>1)))) - <u64>(l_d)))
    for l_s in range(l_first, l_last, 1):
        h_av_pp(s, l_s, t + (0))
    return h_av_pp_at_AFT_WD(s, l_last, t + (0))

cdef inline double call_keyed_pols_if_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_first = 0
    cdef i64 l_last = 0
    cdef i64 l_s = 0
    l_d = s.k_duration_mth_init
    l_first = max_i(s.k_t_entry, (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>2))))))) - <u64>(l_d))))
    l_last = (<i64>(<u64>((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>1))))))) - <u64>(<i64>1)))) - <u64>(l_d)))
    for l_s in range(l_first, l_last, 1):
        h_pols_if_at_BEF_NB(s, l_s, t + (0))
    return h_pols_if_at_AFT_DECR(s, l_last, t + (0))

cdef inline void initialize(Book *b, i64 nd, State *s, i64 horizon) noexcept nogil:
    s.err = 0
    s.cell_error = 0
    s.time_surr_rate = -1
    s.time_mort_rate = -1
    s.time_inflation_factor = -1
    s.time_mort_rate_mth = -1
    s.time_surr_rate_mth = -1
    s.k_further_costs_rate = constant_further_costs_rate(b, nd, s, 0)
    s.k_further_costs_rate_mth = constant_further_costs_rate_mth(b, nd, s, 0)
    s.k_av_pp_init = constant_av_pp_init(b, nd, s, 0)
    s.k_wd_pattern_code = constant_wd_pattern_code(b, nd, s, 0)
    s.k_wd_rate = constant_wd_rate(b, nd, s, 0)
    s.k_wd_cum_pp_init = constant_wd_cum_pp_init(b, nd, s, 0)
    s.k_age_at_entry = constant_age_at_entry(b, nd, s, 0)
    s.k_horizon_mths = constant_horizon_mths(b, nd, s, 0)
    s.k_policy_count = constant_policy_count(b, nd, s, 0)
    s.k_duration_mth_init = constant_duration_mth_init(b, nd, s, 0)
    s.k_pols_if_init = constant_pols_if_init(b, nd, s, 0)
    s.k_t_entry = constant_t_entry(b, nd, s, 0)
    s.k_db_uplift = constant_db_uplift(b, nd, s, 0)
    s.k_proj_len = constant_proj_len(b, nd, s, 0)
    s.k_oac_rate = constant_oac_rate(b, nd, s, 0)
    s.k_amc_rate = constant_amc_rate(b, nd, s, 0)
    s.k_amc_rate_mth = constant_amc_rate_mth(b, nd, s, 0)
    s.k_fund_return_mth = constant_fund_return_mth(b, nd, s, 0)
    s.k_gmdb_flag = constant_gmdb_flag(b, nd, s, 0)
    s.k_premium = constant_premium(b, nd, s, 0)
    s.k_tax_provision_rate = constant_tax_provision_rate(b, nd, s, 0)
    s.k_mort_schedule = constant_mort_schedule(b, nd, s, 0)
    s.length = s.k_proj_len
    if not 0 <= s.length <= horizon:
        s.err |= 32

cdef void bind_input_mort_rate_mth(Book *b, i64 row, State *s, double *out) noexcept nogil:
    cdef i64 t, when, written = 0
    cdef double value
    if s.err:
        for t in range(780):
            out[t] = NAN
        return
    for t in range(s.length):
        value = call_pure_mort_rate_mth(b, row, s, t)
        if s.err:
            break
        out[t] = value
        written = t + 1
    for t in range(written, 780):
        out[t] = NAN

cdef void bind_input_surr_rate_mth(Book *b, i64 row, State *s, double *out) noexcept nogil:
    cdef i64 t, when, written = 0
    cdef double value
    if s.err:
        for t in range(780):
            out[t] = NAN
        return
    for t in range(s.length):
        value = call_pure_surr_rate_mth(b, row, s, t)
        if s.err:
            break
        out[t] = value
        written = t + 1
    for t in range(written, 780):
        out[t] = NAN

cdef void bind_inputs(Book *b) noexcept nogil:
    cdef Book available = b[0]
    cdef State initial, state
    cdef i64 row
    for row in range(b.nrows):
        available.assumption_mort_rate_mth = NULL
        available.assumption_surr_rate_mth = NULL
        initialize(&available, row, &initial, 780)
        memcpy(&state, &initial, sizeof(State))
        bind_input_mort_rate_mth(&available, row, &state, b.assumption_mort_rate_mth + row * 780)
        available.assumption_mort_rate_mth = b.assumption_mort_rate_mth
        memcpy(&state, &initial, sizeof(State))
        bind_input_surr_rate_mth(&available, row, &state, b.assumption_surr_rate_mth + row * 780)
        available.assumption_surr_rate_mth = b.assumption_surr_rate_mth


cdef inline void report_boundary(State *s, i64 tick, i64 horizon, double *out) noexcept nogil:
    if 0 <= tick - 0 < s.length:
        out[0 * horizon + tick - 0] += s.v_pols_if
    if 0 <= tick - 0 < s.length:
        out[1 * horizon + tick - 0] += s.v_av_pp
    if 0 <= tick - 0 < s.length:
        out[2 * horizon + tick - 0] += s.v_amc_charges
    if 0 <= tick - 0 < s.length:
        out[3 * horizon + tick - 0] += s.v_gmdb_charges
    if 0 <= tick - 0 < s.length:
        out[4 * horizon + tick - 0] += s.v_further_costs
    if 0 <= tick - 0 < s.length:
        out[5 * horizon + tick - 0] += s.v_tax_provisions
    if 0 <= tick - 0 < s.length:
        out[6 * horizon + tick - 0] += s.v_withdrawals
    if 0 <= tick - 0 < s.length:
        out[7 * horizon + tick - 0] += s.v_claims_DEATH
    if 0 <= tick - 0 < s.length:
        out[8 * horizon + tick - 0] += s.v_claims_SURRENDER
    if 0 <= tick - 0 < s.length:
        out[9 * horizon + tick - 0] += s.v_unit_releases
    if 0 <= tick - 0 < s.length:
        out[10 * horizon + tick - 0] += s.v_death_strain
    if 0 <= tick - 0 < s.length:
        out[11 * horizon + tick - 0] += s.v_expenses
    if 0 <= tick - 0 < s.length:
        out[12 * horizon + tick - 0] += s.v_net_cf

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
        s.done_av_pp_grown_refusal = False
        s.done_pols_death = False
        s.done_pols_if_at_BEF_SURR = False
        s.done_pols_surr = False
        t = _mx_loop_c0
        s.v_duration_mth = phase_duration_mth(b, nd, s, t)
        t = _mx_loop_c0
        s.v_is_active = phase_is_active(b, nd, s, t)
        t = _mx_loop_c0
        s.v_duration = phase_duration(b, nd, s, t)
        t = _mx_loop_c0
        s.v_policy_year = phase_policy_year(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_if_at_BEF_NB = phase_pols_if_at_BEF_NB(b, nd, s, t)
        s.r_pols_if_at_BEF_NB[t & 15] = s.v_pols_if_at_BEF_NB
        t = _mx_loop_c0
        s.v_pols_new_biz = phase_pols_new_biz(b, nd, s, t)
        s.r_pols_new_biz[t & 1] = s.v_pols_new_biz
        t = _mx_loop_c0
        s.v_pols_if_at_BEF_DECR = phase_pols_if_at_BEF_DECR(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_if = phase_pols_if(b, nd, s, t)
        t = _mx_loop_c0
        s.v_gmdb_guarantee_pp = phase_gmdb_guarantee_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_av_pp = phase_av_pp(b, nd, s, t)
        s.r_av_pp[t & 15] = s.v_av_pp
        t = _mx_loop_c0
        s.v_fund_growth_pp = phase_fund_growth_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_tax_provision_pp = phase_tax_provision_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_av_pp_at_AFT_GROWTH = phase_av_pp_at_AFT_GROWTH(b, nd, s, t)
        t = _mx_loop_c0
        s.v_further_costs_pp = phase_further_costs_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_amc_pp = phase_amc_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_av_pp_at_AFT_CHARGE = phase_av_pp_at_AFT_CHARGE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_gmdb_charge_pp = phase_gmdb_charge_pp(b, nd, s, t)
        s.r_gmdb_charge_pp[t & 1] = s.v_gmdb_charge_pp
        t = _mx_loop_c0
        s.v_amc_charges = phase_amc_charges(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_cap_pp = phase_wd_cap_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_further_costs = phase_further_costs(b, nd, s, t)
        t = _mx_loop_c0
        s.v_adviser_charge_pp = phase_adviser_charge_pp(b, nd, s, t)
        s.r_adviser_charge_pp[t & 1] = s.v_adviser_charge_pp
        t = _mx_loop_c0
        s.v_pols_if_at_AFT_DECR = phase_pols_if_at_AFT_DECR(b, nd, s, t)
        s.r_pols_if_at_AFT_DECR[t & 1] = s.v_pols_if_at_AFT_DECR
        t = _mx_loop_c0
        s.v_expenses = phase_expenses(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_pp = phase_wd_pp(b, nd, s, t)
        s.r_wd_pp[t & 1] = s.v_wd_pp
        t = _mx_loop_c0
        s.v_av_pp_at_AFT_WD = phase_av_pp_at_AFT_WD(b, nd, s, t)
        s.r_av_pp_at_AFT_WD[t & 1] = s.v_av_pp_at_AFT_WD
        t = _mx_loop_c0
        s.v_death_strain_pp = phase_death_strain_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_death_strain = phase_death_strain(b, nd, s, t)
        t = _mx_loop_c0
        s.v_gmdb_charges = phase_gmdb_charges(b, nd, s, t)
        t = _mx_loop_c0
        s.v_net_cf = phase_net_cf(b, nd, s, t)
        t = _mx_loop_c0
        s.v_unit_releases = phase_unit_releases(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_SURRENDER = phase_claims_SURRENDER(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_DEATH = phase_claims_DEATH(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_cum_pp = phase_wd_cum_pp(b, nd, s, t)
        s.r_wd_cum_pp[t & 15] = s.v_wd_cum_pp
        t = _mx_loop_c0
        s.v_withdrawals = phase_withdrawals(b, nd, s, t)
        t = _mx_loop_c0
        s.v_tax_provisions = phase_tax_provisions(b, nd, s, t)
        report_boundary(s, _mx_loop_c0, horizon, out)
        if decisions != NULL:
            decisions_boundary(s, _mx_loop_c0, horizon, decisions)

ctypedef void (*ProjectionFn)(Book *, State *, i64, i64, double *, i64 *) noexcept nogil
cdef volatile ProjectionFn run_projection = project

QUANTITIES = ('pols_if', 'av_pp', 'amc_charges', 'gmdb_charges', 'further_costs', 'tax_provisions', 'withdrawals', 'claims_death', 'claims_surrender', 'unit_releases', 'death_strain', 'expenses', 'net_cf')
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
        if self.space.BEF_SURR != 2:
            raise ValueError("Scheduled reference BEF_SURR has changed")
        if self.space.AFT_DECR != 3:
            raise ValueError("Scheduled reference AFT_DECR has changed")
        if self.space.BEF_GROWTH != 4:
            raise ValueError("Scheduled reference BEF_GROWTH has changed")
        if self.space.AFT_GROWTH != 5:
            raise ValueError("Scheduled reference AFT_GROWTH has changed")
        if self.space.AFT_CHARGE != 6:
            raise ValueError("Scheduled reference AFT_CHARGE has changed")
        if self.space.AFT_WD != 7:
            raise ValueError("Scheduled reference AFT_WD has changed")
        if self.space.DEATH != 0:
            raise ValueError("Scheduled reference DEATH has changed")
        if self.space.SURRENDER != 1:
            raise ValueError("Scheduled reference SURRENDER has changed")
        if self.space.ALL != 2:
            raise ValueError("Scheduled reference ALL has changed")
        if self.space.NONE != 0:
            raise ValueError("Scheduled reference NONE has changed")
        if self.space.ALLOWANCE_5PCT != 1:
            raise ValueError("Scheduled reference ALLOWANCE_5PCT has changed")
        if self.space.CUSTOM != 2:
            raise ValueError("Scheduled reference CUSTOM has changed")
        if self.space.issue_age_min != 18:
            raise ValueError("Scheduled reference issue_age_min has changed")
        if self.space.omega_age != 120:
            raise ValueError("Scheduled reference omega_age has changed")
        if self.space.omega_age_max != 121:
            raise ValueError("Scheduled reference omega_age_max has changed")
        if float(self.space.depletion_threshold).hex() != '0x1.47ae147ae147bp-8':
            raise ValueError("Scheduled reference depletion_threshold has changed")
        if float(self.space.mort_be_factor).hex() != '0x1.999999999999ap-1':
            raise ValueError("Scheduled reference mort_be_factor has changed")
        if float(self.space.fund_return).hex() != '0x1.999999999999ap-5':
            raise ValueError("Scheduled reference fund_return has changed")
        if float(self.space.return_shock).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference return_shock has changed")
        if float(self.space.perf_factor_slope).hex() != '0x1.0000000000000p+1':
            raise ValueError("Scheduled reference perf_factor_slope has changed")
        if float(self.space.perf_factor_cap).hex() != '0x1.0000000000000p+1':
            raise ValueError("Scheduled reference perf_factor_cap has changed")
        if float(self.space.surr_rate_cap).hex() != '0x1.6666666666666p-2':
            raise ValueError("Scheduled reference surr_rate_cap has changed")
        if float(self.space.allow_step).hex() != '0x1.8000000000000p+0':
            raise ValueError("Scheduled reference allow_step has changed")
        if self.space.allowance_years != 20:
            raise ValueError("Scheduled reference allowance_years has changed")
        if float(self.space.wd_allowance_rate).hex() != '0x1.999999999999ap-5':
            raise ValueError("Scheduled reference wd_allowance_rate has changed")
        if float(self.space.wd_cap_rate).hex() != '0x1.3333333333333p-4':
            raise ValueError("Scheduled reference wd_cap_rate has changed")
        if float(self.space.expense_acq).hex() != '0x1.2c00000000000p+8':
            raise ValueError("Scheduled reference expense_acq has changed")
        if float(self.space.expense_maint).hex() != '0x1.e000000000000p+5':
            raise ValueError("Scheduled reference expense_maint has changed")
        if float(self.space.inflation_rate).hex() != '0x1.999999999999ap-6':
            raise ValueError("Scheduled reference inflation_rate has changed")

    cdef void check_ready(self) except *:
        if not self.ready:
            raise ValueError("Incomplete report binding")
        self.check_binding()

    def __init__(self, _c_Projection space not None, bound_values_override=None):
        cdef const unsigned char[::1] storage
        cdef double[:, ::1] assumption
        if self.space is not None or type(space) is not _c_Projection:
            raise TypeError("Expected an exact compiled space and a new report binding")
        self.space = space
        self.data = space.data
        self.check_binding()
        self.owners = []
        self.book.nrows = len(self.data.model_point_table())
        if not self.book.nrows:
            raise ValueError("The book is empty")
        if bound_values_override is None:
            bound_values = np.empty(self.book.nrows, dtype=np.int64)
            for row in range(self.book.nrows):
                count = self.space[row].proj_len()
                if not isinstance(count, (int, np.integer)):
                    raise TypeError("Bound policy Cell proj_len must return an integer")
                bound_values[row] = count
        else:
            bound_values = bound_values_override
        array = np.require(bound_values, dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for _mx_bound_proj_len")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v__mx_bound_proj_len = <const i64 *>&storage[0]
        array = np.require(self.data.age_at_entry(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for age_at_entry")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_age_at_entry = <const i64 *>&storage[0]
        array = np.require(self.data.amc_rate(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for amc_rate")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_amc_rate = <const double *>&storage[0]
        array = np.require(self.data.av_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for av_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_av_pp_init = <const double *>&storage[0]
        array = np.require(self.data.db_uplift(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for db_uplift")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_db_uplift = <const double *>&storage[0]
        array = np.require(self.data.duration_mth(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for duration_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_duration_mth = <const i64 *>&storage[0]
        array = np.require(self.data.further_costs_rate(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for further_costs_rate")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_further_costs_rate = <const double *>&storage[0]
        array = np.require(self.data.gmdb_flag(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for gmdb_flag")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_gmdb_flag = <const i64 *>&storage[0]
        self.book.v_mort_age_first = self.data.mort_age_first()
        self.book.v_mort_age_last = self.data.mort_age_last()
        array = np.require(self.data.mort_schedule(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for mort_schedule")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_schedule = <const i64 *>&storage[0]
        array = np.require(self.data.mort_table_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2, 121):
            raise ValueError("Invalid table shape for mort_table_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_table_array = <const double *>&storage[0]
        array = np.require(self.data.oac_rate(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for oac_rate")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_oac_rate = <const double *>&storage[0]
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
        self.book.v_surr_last_year = self.data.surr_last_year()
        array = np.require(self.data.surr_table_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (12,):
            raise ValueError("Invalid table shape for surr_table_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_surr_table_array = <const double *>&storage[0]
        array = np.require(self.data.tax_provision_rate(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for tax_provision_rate")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_tax_provision_rate = <const double *>&storage[0]
        array = np.require(self.data.wd_cum_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for wd_cum_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wd_cum_pp_init = <const double *>&storage[0]
        array = np.require(self.data.wd_pattern_code(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for wd_pattern_code")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wd_pattern_code = <const i64 *>&storage[0]
        array = np.require(self.data.wd_rate_custom(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for wd_rate_custom")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wd_rate_custom = <const double *>&storage[0]
        array = np.empty((self.book.nrows, 780), dtype=np.float64)
        assumption = array
        self.owners.append(array)
        self.book.assumption_mort_rate_mth = &assumption[0, 0]
        array = np.empty((self.book.nrows, 780), dtype=np.float64)
        assumption = array
        self.owners.append(array)
        self.book.assumption_surr_rate_mth = &assumption[0, 0]
        bind_inputs(&self.book)
        self.ready = True

    def totals(self, i64 count):
        cdef State state
        cdef i64 item
        self.check_ready()
        if count < 0:
            raise ValueError("Negative policy count")
        out = np.zeros((13, 780), dtype=np.float64)
        cdef double[:, ::1] view = out
        for item in range(count):
            run_projection(&self.book, &state, item % self.book.nrows, 780, &view[0, 0], NULL)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        return out

    def shipped(self, bint include_decisions=False):
        cdef State state
        cdef i64 item
        cdef i64 *trace = NULL
        cdef i64[:, :, ::1] discrete
        self.check_ready()
        out = np.zeros((self.book.nrows, 13, 780), dtype=np.float64)
        cdef double[:, :, ::1] view = out
        if include_decisions:
            decisions = np.zeros((self.book.nrows, 4, 780), dtype=np.int64)
            discrete = decisions
        for item in range(self.book.nrows):
            if include_decisions and 4:
                trace = &discrete[item, 0, 0]
            run_projection(&self.book, &state, item, 780, &view[item, 0, 0], trace)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        if include_decisions:
            return out, decisions
        return out
