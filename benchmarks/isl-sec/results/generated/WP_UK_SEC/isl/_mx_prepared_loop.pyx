# cython: language_level=3, cdivision=True, boundscheck=False, wraparound=False
# distutils: language = c++
import numpy as np
from WP_UK_SEC_nomx_cy._mx_classes cimport _c_Projection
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
    const i64 * v__mx_bound_fund_exhaust_mth
    const i64 * v_age_at_entry
    const double * v_asset_share_init
    const double * v_attaching_bonus_init
    const double * v_bonus_rate_init
    const i64 * v_chassis_code
    const i64 * v_duration_mth
    const double * v_fund_return
    const double * v_guar_charge_cum_pp_init
    const i64 * v_guarantee_flags
    i64 v_guarantee_year_last
    const i64 * v_lapse_last_year
    const double * v_lapse_table_array
    i64 v_mort_age_first
    i64 v_mort_age_last
    const i64 * v_mort_schedule
    const double * v_mort_table_array
    const i64 * v_point_id
    const double * v_policy_count
    const i64 * v_policy_term
    const double * v_premium_regular
    const double * v_premium_single
    const double * v_smoothed_payout_init
    const double * v_sum_assured
    const double * v_unit_price_init
    const double * v_units_init
    const double * v_wd_rate
    double *assumption_premium_pp
    double *assumption_mort_rate_mth

from libc.math cimport erf, exp, log, sqrt
from libc.string cimport memcpy

cdef struct State:
    i64 length, err, cell_error
    double k_unit_price_init
    i64 k_fund_exhaust_mth
    i64 k_age_at_entry
    i64 k_policy_term
    i64 k_chassis_code
    bint k_is_unitised
    i64 k_cover_end_mth
    double k_amc_rate_mth
    i64 k_duration_mth_init
    i64 k_proj_len
    bint ready_proj_len
    double k_policy_count
    double k_pols_if_init
    i64 k_t_entry
    i64 k_lapse_last_year
    bint k_is_forced_encashment
    double k_smoothed_payout_init
    double k_premium_regular_pp
    double k_guar_charge_cum_pp_init
    double k_asset_share_init
    double k_sum_assured
    double k_smooth_cap_dn_mth
    double k_smooth_cap_up_mth
    double k_attaching_bonus_init
    double k_wd_rate
    double k_bonus_rate_init
    double k_units_init
    i64 k_mort_schedule
    double k_premium_single_pp
    double k_fund_return
    double k_fund_return_mth
    i64 v_duration_mth
    bint v_is_active
    double v_asset_share_at_BEF_PREM
    double v_guar_benefit_open
    bint done_guar_benefit_open
    double v_wd_pp
    double v_smoothed_payout_open
    double v_policy_value_open
    double v_wd_as_pp
    bint done_wd_as_pp
    double v_asset_share_at_BEF_RETURN
    bint done_asset_share_at_BEF_RETURN
    double v_pols_new_biz
    double r_pols_new_biz[2]
    i64 v_duration
    i64 v_policy_year
    double v_pols_if_at_BEF_NB
    double r_pols_if_at_BEF_NB[16]
    double v_pols_if_at_BEF_DECR
    double v_pols_if
    double v_pols_if_at_BEF_SURR
    bint done_pols_if_at_BEF_SURR
    double v_surr_rate_base
    double v_bonus_rate
    double v_units_refusal
    bint done_units_refusal
    double v_units
    double r_units[16]
    bint v_is_declaration_month
    double v_unit_price_refusal
    bint done_unit_price_refusal
    double v_unit_price
    double r_unit_price[16]
    double v_guar_benefit_refusal
    bint done_guar_benefit_refusal
    double v_guar_benefit_pp
    double r_guar_benefit_pp[16]
    double v_misc_surplus_pp
    bint done_misc_surplus_pp
    double v_death_guar_pp
    bint done_death_guar_pp
    double v_asset_share_at_AFT_RETURN
    double v_guar_charge_rate
    double v_guar_charge_rate_mth
    double v_asset_share_at_AFT_CHARGE
    double v_cost_of_bonus_pp
    bint done_cost_of_bonus_pp
    double v_shareholder_transfer_pp
    bint done_shareholder_transfer_pp
    double v_asset_share_at_AFT_ST
    double v_mort_charge_pp
    bint done_mort_charge_pp
    double v_asset_share_at_AFT_MC
    double v_asset_share_refusal
    bint done_asset_share_refusal
    double v_asset_share
    double r_asset_share[16]
    double v_smoothed_payout
    double r_smoothed_payout[16]
    double v_mvr_pp
    bint v_is_guarantee_date
    double v_mvr_applied_pp
    double v_mvr_deterrent
    double v_guarantee_imminent
    double v_surr_rate
    double v_guarantee_exercise
    double v_surr_rate_mth
    double r_surr_rate_mth[2]
    double v_pols_surr
    double v_premiums
    double v_final_bonus_pp
    double v_claim_pp_SURRENDER
    double v_claims_SURRENDER
    double v_claim_pp_MATURITY
    bint done_claim_pp_MATURITY
    double v_pols_death
    bint done_pols_death
    double v_pols_maturity
    bint done_pols_maturity
    double v_claims_MATURITY
    double v_claim_pp_DEATH
    bint done_claim_pp_DEATH
    double v_claims_DEATH
    double v_claims_ALL
    bint done_claims_ALL
    double v_smoothing_cost_pp_DEATH
    double v_smoothing_cost_pp_MATURITY
    double v_smoothing_cost_pp_SURRENDER
    double v_smoothing_cost
    double v_withdrawals
    double v_expenses
    double v_shareholder_transfers
    double v_net_cf
    double v_guar_charge_pp
    double v_guar_charge_cum_refusal
    bint done_guar_charge_cum_refusal
    double v_guar_charge_cum_pp
    double r_guar_charge_cum_pp[16]
    i64 time_mort_rate
    double value_mort_rate
    i64 time_premium_pp
    double value_premium_pp
    i64 time_mort_rate_mth
    double value_mort_rate_mth
    i64 time_inflation_factor
    double value_inflation_factor

cdef inline double h_pols_new_biz(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_pols_new_biz[month & 1]

cdef inline double h_pols_if_at_BEF_NB(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_pols_if_at_BEF_NB[month & 15]

cdef inline double h_units(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_units[month & 15]

cdef inline double h_unit_price(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_unit_price[month & 15]

cdef inline double h_guar_benefit_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_guar_benefit_pp[month & 15]

cdef inline double h_asset_share(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_asset_share[month & 15]

cdef inline double h_smoothed_payout(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_smoothed_payout[month & 15]

cdef inline double h_surr_rate_mth(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_surr_rate_mth[month & 1]

cdef inline double h_guar_charge_cum_pp(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_guar_charge_cum_pp[month & 15]
cdef inline double constant_unit_price_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_unit_price_init[nd]

cdef inline i64 constant_fund_exhaust_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v__mx_bound_fund_exhaust_mth[nd]

cdef inline i64 constant_age_at_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_age_at_entry[nd]

cdef inline i64 constant_policy_term(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_term[nd]

cdef inline i64 constant_chassis_code(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_chassis_code[nd]

cdef inline bint constant_is_unitised(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.k_chassis_code) == (<i64>0))

cdef inline i64 constant_cover_end_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.k_is_unitised)):
        return (<i64>(<u64>(<i64>12) * <u64>(s.k_policy_term)))
    return (<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(<i64>120) - <u64>(s.k_age_at_entry))))))

cdef inline double constant_amc_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, 0.99, 0.08333333333333333)))

cdef inline i64 constant_duration_mth_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_duration_mth[nd]

cdef inline i64 constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_charged = 0
    cdef i64 l_d = 0
    cdef i64 l_exhaust = 0
    cdef i64 l_n = 0
    cdef i64 l_x = 0
    if (not (((<i64>18) == (floordiv_i_(&s.err, <i64>18, <i64>1))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    l_x = s.k_age_at_entry
    if ((l_x) < (<i64>18)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if (not (((<i64>120) == (floordiv_i_(&s.err, <i64>120, <i64>1))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if (not (((<i64>120) <= ((<i64>(<u64>(b.v_mort_age_last) + <u64>(<i64>1))))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if s.k_is_unitised:
        if ((s.k_cover_end_mth) <= (<i64>0)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 1
            return 0
    else:
        if (((<i64>(<u64>(l_x) + <u64>(s.k_policy_term)))) > (<i64>120)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 1
            return 0
    if ((s.k_cover_end_mth) > (<i64>1236)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    l_d = s.k_duration_mth_init
    if ((l_d) >= (s.k_cover_end_mth)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    l_charged = ((s.k_amc_rate_mth) + (((1.0) - (pow_d_(&s.err, 0.999, 0.08333333333333333)))))
    if (not (((l_charged) <= (1.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if (not (((<i64>10) == (floordiv_i_(&s.err, <i64>10, <i64>1))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    l_exhaust = s.k_fund_exhaust_mth
    if ((l_exhaust) <= (max_i(l_d, <i64>0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    l_n = (<i64>(<u64>(min_i(s.k_cover_end_mth, l_exhaust)) - <u64>(l_d)))
    if ((l_n) > (<i64>1356)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    return l_n

cdef inline i64 lazy_constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_proj_len:
        s.k_proj_len = constant_proj_len(b, nd, s, 0)
        s.ready_proj_len = True
    return s.k_proj_len

cdef inline double constant_policy_count(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_count[nd]

cdef inline double constant_pols_if_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.k_duration_mth_init) > (<i64>0)) else 0.0)

cdef inline i64 constant_t_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_i(<i64>0, (<i64>(0 - <u64>(s.k_duration_mth_init))))

cdef inline i64 constant_lapse_last_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_lapse_last_year[1 * ix_(&s.err, s.k_chassis_code, 2)]

cdef inline bint constant_is_forced_encashment(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_is_unitised and ((s.k_fund_exhaust_mth) < (s.k_cover_end_mth)))

cdef inline double constant_smoothed_payout_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_smoothed_payout_init[nd]

cdef inline double constant_premium_regular_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_premium_regular[nd]

cdef inline double constant_guar_charge_cum_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_guar_charge_cum_pp_init[nd]

cdef inline double constant_asset_share_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_asset_share_init[nd]

cdef inline double constant_sum_assured(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_sum_assured[nd]

cdef inline double constant_smooth_cap_dn_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return pow_d_(&s.err, 0.9, 0.08333333333333333)

cdef inline double constant_smooth_cap_up_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return pow_d_(&s.err, 1.1, 0.08333333333333333)

cdef inline double constant_attaching_bonus_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_attaching_bonus_init[nd]

cdef inline double constant_wd_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_wd_rate[nd]

cdef inline double constant_bonus_rate_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_bonus_rate_init[nd]

cdef inline double constant_units_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_units_init[nd]

cdef inline i64 constant_mort_schedule(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_mort_schedule[nd]

cdef inline double constant_premium_single_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_premium_single[nd]

cdef inline double constant_fund_return(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_fund_return[nd]

cdef inline double constant_fund_return_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((pow_d_(&s.err, ((1.0) + (s.k_fund_return)), 0.08333333333333333)) - (1.0))

cdef inline i64 phase_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline bint phase_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (s.v_duration_mth)) and ((s.v_duration_mth) < (s.k_cover_end_mth)))

cdef inline double phase_asset_share_at_BEF_PREM(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return s.k_asset_share_init
    return h_asset_share(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))

cdef inline double phase_guar_benefit_open(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((t) > (s.k_t_entry)):
        return h_guar_benefit_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    if s.k_is_unitised:
        l_v = ((s.k_units_init) * (s.k_unit_price_init))
        if (not (((((l_v) - (l_v))) == (0.0)))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 2
            return 0
        return l_v
    l_v = ((s.k_sum_assured) + (s.k_attaching_bonus_init))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 2
        return 0
    return l_v

cdef inline double conditional_guar_benefit_open(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_guar_benefit_open:
        s.v_guar_benefit_open = phase_guar_benefit_open(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_guar_benefit_open = True
    return s.v_guar_benefit_open

cdef inline double phase_wd_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_w = 0
    if (not (s.v_is_active)):
        return 0.0
    l_w = ((((s.k_wd_rate) * (s.k_premium_single_pp))) / (12.0))
    if ((l_w) <= (0.0)):
        return 0.0
    return min_d(l_w, max_d(0.0, conditional_guar_benefit_open(b, nd, s, t + (0))))

cdef inline double phase_smoothed_payout_open(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    if ((t) > (s.k_t_entry)):
        return h_smoothed_payout(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    return s.k_smoothed_payout_init

cdef inline double phase_policy_value_open(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((conditional_guar_benefit_open(b, nd, s, t + (0))) + (max_d(0.0, ((s.v_smoothed_payout_open) - (conditional_guar_benefit_open(b, nd, s, t + (0)))))))

cdef inline double phase_wd_as_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_pv = 0
    cdef double l_v = 0
    cdef double l_w = 0
    l_w = s.v_wd_pp
    if ((l_w) <= (0.0)):
        return 0.0
    l_pv = s.v_policy_value_open
    if ((l_pv) <= (0.0)):
        return 0.0
    l_v = divc_d_(&s.err, ((s.v_asset_share_at_BEF_PREM) * (l_w)), l_pv)
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 3
        return 0
    return l_v

cdef inline double conditional_wd_as_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_wd_as_pp:
        s.v_wd_as_pp = phase_wd_as_pp(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_wd_as_pp = True
    return s.v_wd_as_pp

cdef inline double phase_asset_share_at_BEF_RETURN(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((s.v_asset_share_at_BEF_PREM) + (bound_input_premium_pp(b, nd, s, t)))) - (conditional_wd_as_pp(b, nd, s, t + (0))))

cdef inline double conditional_asset_share_at_BEF_RETURN(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_asset_share_at_BEF_RETURN:
        s.v_asset_share_at_BEF_RETURN = phase_asset_share_at_BEF_RETURN(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_asset_share_at_BEF_RETURN = True
    return s.v_asset_share_at_BEF_RETURN

cdef inline double phase_pols_new_biz(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.v_duration_mth) == (<i64>0)) else 0.0)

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
    return ((((((h_pols_if_at_BEF_NB(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (h_pols_new_biz(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))) * (((1.0) - (bound_input_mort_rate_mth(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))) * (((1.0) - (h_surr_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))

cdef inline double phase_pols_if_at_BEF_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_pols_if_at_BEF_NB) + (s.v_pols_new_biz))

cdef inline double phase_pols_if(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_pols_if_at_BEF_DECR

cdef inline double phase_pols_if_at_BEF_SURR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return ((s.v_pols_if) * (((1.0) - (bound_input_mort_rate_mth(b, nd, s, t)))))

cdef inline double conditional_pols_if_at_BEF_SURR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_pols_if_at_BEF_SURR:
        s.v_pols_if_at_BEF_SURR = phase_pols_if_at_BEF_SURR(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_pols_if_at_BEF_SURR = True
    return s.v_pols_if_at_BEF_SURR

cdef inline double phase_surr_rate_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_y = 0
    if (not (s.v_is_active)):
        return 0.0
    l_y = min_i(s.v_policy_year, s.k_lapse_last_year)
    return b.v_lapse_table_array[1 * ix_(&s.err, s.k_chassis_code, 2) + 1 * 2 * ix_(&s.err, l_y, 5)]

cdef inline double phase_bonus_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return s.k_bonus_rate_init

cdef inline double phase_units_refusal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_q = 0
    cdef double l_u = 0
    cdef double l_v = 0
    if ((not (s.k_is_unitised)) or (not (s.v_is_active))):
        return 0.0
    if ((t) == (s.k_t_entry)):
        l_u = s.k_units_init
    else:
        if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
            l_u = call_keyed_units_py(b, nd, s, t, s.v_policy_year)
        else:
            l_u = h_units(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    l_q = (s.k_unit_price_init if ((t) == (s.k_t_entry)) else h_unit_price(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)))
    if ((l_q) <= (0.0)):
        return l_u
    l_v = ((((l_u) + (divc_d_(&s.err, ((1.0) * (bound_input_premium_pp(b, nd, s, t))), l_q)))) - (divc_d_(&s.err, s.v_wd_pp, l_q)))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 4
        return 0
    return l_v

cdef inline double conditional_units_refusal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_units_refusal:
        s.v_units_refusal = phase_units_refusal(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_units_refusal = True
    return s.v_units_refusal

cdef inline double phase_units(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_q = 0
    cdef double l_u = 0
    cdef double l_v = 0
    if ((not (s.k_is_unitised)) or (not (s.v_is_active))):
        return 0.0
    if ((t) == (s.k_t_entry)):
        l_u = s.k_units_init
    else:
        if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
            l_u = call_keyed_units_py(b, nd, s, t, s.v_policy_year)
        else:
            l_u = h_units(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    l_q = (s.k_unit_price_init if ((t) == (s.k_t_entry)) else h_unit_price(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)))
    if ((l_q) <= (0.0)):
        return l_u
    l_v = ((((l_u) + (divc_d_(&s.err, ((1.0) * (bound_input_premium_pp(b, nd, s, t))), l_q)))) - (divc_d_(&s.err, s.v_wd_pp, l_q)))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        return conditional_units_refusal(b, nd, s, t + (0))
    return l_v

cdef inline bint phase_is_declaration_month(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.v_is_active and ((mod_i_(&s.err, (<i64>(<u64>(s.v_duration_mth) + <u64>(<i64>1))), <i64>12)) == (<i64>0)))

cdef inline double phase_unit_price_refusal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_q = 0
    cdef double l_v = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        l_q = s.k_unit_price_init
    else:
        if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
            l_q = call_keyed_unit_price_py(b, nd, s, t, s.v_policy_year)
        else:
            l_q = h_unit_price(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    l_v = (((l_q) * (((1.0) + (s.v_bonus_rate)))) if s.v_is_declaration_month else l_q)
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 5
        return 0
    return l_v

cdef inline double conditional_unit_price_refusal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_unit_price_refusal:
        s.v_unit_price_refusal = phase_unit_price_refusal(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_unit_price_refusal = True
    return s.v_unit_price_refusal

cdef inline double phase_unit_price(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_q = 0
    cdef double l_v = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        l_q = s.k_unit_price_init
    else:
        if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
            l_q = call_keyed_unit_price_py(b, nd, s, t, s.v_policy_year)
        else:
            l_q = h_unit_price(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    l_v = (((l_q) * (((1.0) + (s.v_bonus_rate)))) if s.v_is_declaration_month else l_q)
    if (not (((((l_v) - (l_v))) == (0.0)))):
        return conditional_unit_price_refusal(b, nd, s, t + (0))
    return l_v

cdef inline double phase_guar_benefit_refusal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_g = 0
    cdef double l_v = 0
    if (not (s.v_is_active)):
        return 0.0
    if s.k_is_unitised:
        l_v = ((s.v_units) * (s.v_unit_price))
        if (not (((((l_v) - (l_v))) == (0.0)))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 6
            return 0
        return l_v
    if ((t) == (s.k_t_entry)):
        l_g = ((s.k_sum_assured) + (s.k_attaching_bonus_init))
    else:
        if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
            l_g = call_keyed_guar_benefit_pp_py(b, nd, s, t, s.v_policy_year)
        else:
            l_g = h_guar_benefit_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    l_v = (((l_g) * (((1.0) + (s.v_bonus_rate)))) if s.v_is_declaration_month else l_g)
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 6
        return 0
    return l_v

cdef inline double conditional_guar_benefit_refusal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_guar_benefit_refusal:
        s.v_guar_benefit_refusal = phase_guar_benefit_refusal(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_guar_benefit_refusal = True
    return s.v_guar_benefit_refusal

cdef inline double phase_guar_benefit_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_g = 0
    cdef double l_v = 0
    if (not (s.v_is_active)):
        return 0.0
    if s.k_is_unitised:
        l_v = ((s.v_units) * (s.v_unit_price))
    else:
        if ((t) == (s.k_t_entry)):
            l_g = ((s.k_sum_assured) + (s.k_attaching_bonus_init))
        else:
            if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
                l_g = call_keyed_guar_benefit_pp_py(b, nd, s, t, s.v_policy_year)
            else:
                l_g = h_guar_benefit_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
        l_v = (((l_g) * (((1.0) + (s.v_bonus_rate)))) if s.v_is_declaration_month else l_g)
    if (not (((((l_v) - (l_v))) == (0.0)))):
        return conditional_guar_benefit_refusal(b, nd, s, t + (0))
    return l_v

cdef inline double phase_misc_surplus_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    l_v = ((0.0) * (s.v_asset_share_at_BEF_PREM))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 7
        return 0
    return l_v

cdef inline double conditional_misc_surplus_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_misc_surplus_pp:
        s.v_misc_surplus_pp = phase_misc_surplus_pp(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_misc_surplus_pp = True
    return s.v_misc_surplus_pp

cdef inline double phase_death_guar_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    if (not (s.k_is_unitised)):
        return s.v_guar_benefit_pp
    l_v = ((1.01) * (s.v_guar_benefit_pp))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 8
        return 0
    return l_v

cdef inline double conditional_death_guar_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_death_guar_pp:
        s.v_death_guar_pp = phase_death_guar_pp(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_death_guar_pp = True
    return s.v_death_guar_pp

cdef inline double phase_asset_share_at_AFT_RETURN(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((conditional_asset_share_at_BEF_RETURN(b, nd, s, t + (0))) * (((1.0) + (s.k_fund_return_mth))))

cdef inline double phase_guar_charge_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev_as = 0
    cdef double l_prev_cum = 0
    if (not (s.v_is_active)):
        return 0.0
    l_prev_as = s.v_asset_share_at_BEF_PREM
    l_prev_cum = (h_guar_charge_cum_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_guar_charge_cum_pp_init)
    if (((l_prev_as) > (0.0)) and ((l_prev_cum) >= (((0.02) * (l_prev_as))))):
        return 0.0
    return 0.001

cdef inline double phase_guar_charge_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (s.v_guar_charge_rate)), 0.08333333333333333)))

cdef inline double phase_asset_share_at_AFT_CHARGE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_asset_share_at_AFT_RETURN) * (((((1.0) - (s.k_amc_rate_mth))) - (s.v_guar_charge_rate_mth))))

cdef inline double phase_cost_of_bonus_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_delta = 0
    cdef double l_discount = 0
    cdef double l_v = 0
    cdef i64 l_years = 0
    if (not (s.v_is_declaration_month)):
        return 0.0
    if s.k_is_unitised:
        l_v = ((s.v_bonus_rate) * (conditional_guar_benefit_open(b, nd, s, t + (0))))
    else:
        l_delta = ((s.v_guar_benefit_pp) - (conditional_guar_benefit_open(b, nd, s, t + (0))))
        l_years = max_i(<i64>0, (<i64>(<u64>(s.k_policy_term) - <u64>(s.v_policy_year))))
        l_base = 1.04
        l_discount = pow_d_(&s.err, l_base, (<double>(l_years)))
        if (((((l_discount) - (l_discount))) != (0.0)) and ((((l_base) - (l_base))) == (0.0))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 9
            return 0
        if (not (((l_discount) <= (1.7976931348623157e+308)))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 9
            return 0
        if (not (((l_discount) > (0.0)))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 9
            return 0
        l_v = divc_d_(&s.err, l_delta, l_discount)
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 9
        return 0
    return l_v

cdef inline double conditional_cost_of_bonus_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_cost_of_bonus_pp:
        s.v_cost_of_bonus_pp = phase_cost_of_bonus_pp(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_cost_of_bonus_pp = True
    return s.v_cost_of_bonus_pp

cdef inline double phase_shareholder_transfer_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    l_v = ((conditional_cost_of_bonus_pp(b, nd, s, t + (0))) / (9.0))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 10
        return 0
    return l_v

cdef inline double conditional_shareholder_transfer_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_shareholder_transfer_pp:
        s.v_shareholder_transfer_pp = phase_shareholder_transfer_pp(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_shareholder_transfer_pp = True
    return s.v_shareholder_transfer_pp

cdef inline double phase_asset_share_at_AFT_ST(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_asset_share_at_AFT_CHARGE) - (conditional_shareholder_transfer_pp(b, nd, s, t + (0))))

cdef inline double phase_mort_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return ((bound_input_mort_rate_mth(b, nd, s, t)) * (max_d(0.0, ((conditional_death_guar_pp(b, nd, s, t + (0))) - (s.v_asset_share_at_AFT_ST)))))

cdef inline double conditional_mort_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_mort_charge_pp:
        s.v_mort_charge_pp = phase_mort_charge_pp(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_mort_charge_pp = True
    return s.v_mort_charge_pp

cdef inline double phase_asset_share_at_AFT_MC(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((s.v_asset_share_at_AFT_ST) - (conditional_mort_charge_pp(b, nd, s, t + (0))))) + (conditional_misc_surplus_pp(b, nd, s, t + (0))))

cdef inline double phase_asset_share_refusal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    if (not (s.v_is_active)):
        return 0.0
    l_v = s.v_asset_share_at_AFT_MC
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 11
        return 0
    return max_d(0.0, l_v)

cdef inline double conditional_asset_share_refusal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_asset_share_refusal:
        s.v_asset_share_refusal = phase_asset_share_refusal(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_asset_share_refusal = True
    return s.v_asset_share_refusal

cdef inline double phase_asset_share(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_after_charge = 0
    cdef double l_after_mc = 0
    cdef double l_after_return = 0
    cdef double l_after_st = 0
    cdef double l_before = 0
    cdef double l_opened = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        l_opened = s.k_asset_share_init
    else:
        if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
            l_opened = call_keyed_asset_share_py(b, nd, s, t, s.v_policy_year)
        else:
            l_opened = h_asset_share(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    l_before = ((((l_opened) + (bound_input_premium_pp(b, nd, s, t)))) - (conditional_wd_as_pp(b, nd, s, t + (0))))
    l_after_return = ((l_before) * (((1.0) + (s.k_fund_return_mth))))
    l_after_charge = ((l_after_return) * (((((1.0) - (s.k_amc_rate_mth))) - (s.v_guar_charge_rate_mth))))
    l_after_st = ((l_after_charge) - (conditional_shareholder_transfer_pp(b, nd, s, t + (0))))
    l_after_mc = ((((l_after_st) - (conditional_mort_charge_pp(b, nd, s, t + (0))))) + (conditional_misc_surplus_pp(b, nd, s, t + (0))))
    if (not (((((l_after_mc) - (l_after_mc))) == (0.0)))):
        return conditional_asset_share_refusal(b, nd, s, t + (0))
    return max_d(0.0, l_after_mc)

cdef inline double phase_smoothed_payout(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_as_t = 0
    cdef double l_capped = 0
    cdef double l_hi = 0
    cdef double l_lo = 0
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        l_prev = s.k_smoothed_payout_init
    else:
        if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
            l_prev = call_keyed_smoothed_payout_py(b, nd, s, t, s.v_policy_year)
        else:
            l_prev = h_smoothed_payout(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    l_as_t = s.v_asset_share
    if ((l_prev) <= (0.0)):
        l_capped = l_as_t
    else:
        l_capped = max_d(((s.k_smooth_cap_dn_mth) * (l_prev)), min_d(((s.k_smooth_cap_up_mth) * (l_prev)), l_as_t))
    l_lo = ((0.8) * (l_as_t))
    l_hi = ((1.2) * (l_as_t))
    return max_d(l_lo, min_d(l_hi, l_capped))

cdef inline double phase_mvr_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_gb = 0
    if (not (s.k_is_unitised)):
        return 0.0
    l_gb = s.v_guar_benefit_pp
    return min_d(max_d(0.0, ((l_gb) - (s.v_smoothed_payout))), max_d(0.0, ((l_gb) - (s.v_asset_share))))

cdef inline bint phase_is_guarantee_date(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.v_is_declaration_month and call_keyed_is_guarantee_year(b, nd, s, t, s.v_policy_year))

cdef inline double phase_mvr_applied_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.v_is_guarantee_date:
        return 0.0
    return s.v_mvr_pp

cdef inline double phase_mvr_deterrent(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (0.6 if ((s.v_mvr_applied_pp) > (0.0)) else 1.0)

cdef inline double phase_guarantee_imminent(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_g = 0
    l_g = floordiv_i_(&s.err, (<i64>(<u64>(s.v_duration_mth) + <u64>(<i64>13))), <i64>12)
    if (((l_g) >= (<i64>1)) and call_keyed_is_guarantee_year(b, nd, s, t, l_g)):
        return 0.8
    return 1.0

cdef inline double phase_surr_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return min_d(1.0, ((((s.v_surr_rate_base) * (s.v_mvr_deterrent))) * (s.v_guarantee_imminent)))

cdef inline double phase_guarantee_exercise(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (s.v_is_guarantee_date and ((s.v_guar_benefit_pp) > (s.v_asset_share))):
        return 0.075
    return 0.0

cdef inline double phase_surr_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_ordinary = 0
    l_ordinary = ((1.0) - (pow_d_(&s.err, ((1.0) - (s.v_surr_rate)), 0.08333333333333333)))
    return min_d(1.0, ((1.0) - (((((1.0) - (l_ordinary))) * (((1.0) - (s.v_guarantee_exercise)))))))

cdef inline double phase_pols_surr(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return ((conditional_pols_if_at_BEF_SURR(b, nd, s, t + (0))) * (s.v_surr_rate_mth))

cdef inline double phase_premiums(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    l_v = ((bound_input_premium_pp(b, nd, s, t)) * (s.v_pols_if))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 12
        return 0
    return l_v

cdef inline double phase_final_bonus_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(0.0, ((s.v_smoothed_payout) - (s.v_guar_benefit_pp)))

cdef inline double phase_claim_pp_SURRENDER(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    l_base = ((s.v_guar_benefit_pp) + (s.v_final_bonus_pp))
    if (not (s.k_is_unitised)):
        return max_d(0.0, min_d(s.v_smoothed_payout, l_base))
    return ((l_base) - (s.v_mvr_applied_pp))

cdef inline double phase_claims_SURRENDER(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_n = 0
    cdef double l_v = 0
    l_n = s.v_pols_surr
    l_v = ((s.v_claim_pp_SURRENDER) * (l_n))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 13
        return 0
    return l_v

cdef inline double phase_claim_pp_MATURITY(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    l_base = ((s.v_guar_benefit_pp) + (s.v_final_bonus_pp))
    if ((t) != ((<i64>(<u64>(s.k_proj_len) - <u64>(<i64>1))))):
        return 0.0
    if (s.k_is_unitised and (not (s.k_is_forced_encashment))):
        return 0.0
    return l_base

cdef inline double conditional_claim_pp_MATURITY(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_claim_pp_MATURITY:
        s.v_claim_pp_MATURITY = phase_claim_pp_MATURITY(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_claim_pp_MATURITY = True
    return s.v_claim_pp_MATURITY

cdef inline double phase_pols_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return ((s.v_pols_if) * (bound_input_mort_rate_mth(b, nd, s, t)))

cdef inline double conditional_pols_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_pols_death:
        s.v_pols_death = phase_pols_death(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_pols_death = True
    return s.v_pols_death

cdef inline double phase_pols_maturity(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((t) != ((<i64>(<u64>(s.k_proj_len) - <u64>(<i64>1))))):
        return 0.0
    return ((((s.v_pols_if) - (conditional_pols_death(b, nd, s, t + (0))))) - (s.v_pols_surr))

cdef inline double conditional_pols_maturity(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_pols_maturity:
        s.v_pols_maturity = phase_pols_maturity(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_pols_maturity = True
    return s.v_pols_maturity

cdef inline double phase_claims_MATURITY(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_n = 0
    cdef double l_v = 0
    l_n = conditional_pols_maturity(b, nd, s, t + (0))
    l_v = ((conditional_claim_pp_MATURITY(b, nd, s, t + (0))) * (l_n))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 14
        return 0
    return l_v

cdef inline double phase_claim_pp_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_v = 0
    l_base = ((s.v_guar_benefit_pp) + (s.v_final_bonus_pp))
    if (not (s.k_is_unitised)):
        return l_base
    l_v = ((1.01) * (l_base))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 15
        return 0
    return l_v

cdef inline double conditional_claim_pp_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_claim_pp_DEATH:
        s.v_claim_pp_DEATH = phase_claim_pp_DEATH(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_claim_pp_DEATH = True
    return s.v_claim_pp_DEATH

cdef inline double phase_claims_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_n = 0
    cdef double l_v = 0
    l_n = conditional_pols_death(b, nd, s, t + (0))
    l_v = ((conditional_claim_pp_DEATH(b, nd, s, t + (0))) * (l_n))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 16
        return 0
    return l_v

cdef inline double phase_claims_ALL(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_c = 0
    cdef double l_f = 0
    cdef double l_s = 0
    cdef double l_x = 0
    l_f = ((0.0) + (s.v_claims_DEATH))
    l_c = 0.0
    l_x = s.v_claims_SURRENDER
    l_s = ((l_f) + (l_x))
    if ((fabs(l_f)) >= (fabs(l_x))):
        l_c = ((l_c) + (((((l_f) - (l_s))) + (l_x))))
    else:
        l_c = ((l_c) + (((((l_x) - (l_s))) + (l_f))))
    l_f = l_s
    l_x = s.v_claims_MATURITY
    l_s = ((l_f) + (l_x))
    if ((fabs(l_f)) >= (fabs(l_x))):
        l_c = ((l_c) + (((((l_f) - (l_s))) + (l_x))))
    else:
        l_c = ((l_c) + (((((l_x) - (l_s))) + (l_f))))
    l_f = l_s
    if (((l_c) != (0.0)) and ((fabs(l_c)) <= (1.7976931348623157e+308))):
        l_f = ((l_f) + (l_c))
    if (not (((((l_f) - (l_f))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 17
        return 0
    return l_f

cdef inline double conditional_claims_ALL(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_claims_ALL:
        s.v_claims_ALL = phase_claims_ALL(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_claims_ALL = True
    return s.v_claims_ALL

cdef inline double phase_smoothing_cost_pp_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((conditional_claim_pp_DEATH(b, nd, s, t + (0))) - (s.v_asset_share))

cdef inline double phase_smoothing_cost_pp_MATURITY(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((conditional_claim_pp_MATURITY(b, nd, s, t + (0))) - (s.v_asset_share))

cdef inline double phase_smoothing_cost_pp_SURRENDER(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_claim_pp_SURRENDER) - (s.v_asset_share))

cdef inline double phase_smoothing_cost(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    l_v = ((((((s.v_smoothing_cost_pp_DEATH) * (conditional_pols_death(b, nd, s, t + (0))))) + (((s.v_smoothing_cost_pp_SURRENDER) * (s.v_pols_surr))))) + (((s.v_smoothing_cost_pp_MATURITY) * (conditional_pols_maturity(b, nd, s, t + (0))))))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 18
        return 0
    return l_v

cdef inline double phase_withdrawals(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    l_v = ((s.v_wd_pp) * (s.v_pols_if))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 19
        return 0
    return l_v

cdef inline double phase_expenses(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    l_v = ((((2.5) * (cached_inflation_factor(b, nd, s, t)))) * (s.v_pols_if))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 20
        return 0
    return l_v

cdef inline double phase_shareholder_transfers(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_exits = 0
    cdef double l_on_declaration = 0
    cdef double l_on_final_bonus = 0
    cdef double l_v = 0
    l_on_declaration = ((conditional_shareholder_transfer_pp(b, nd, s, t + (0))) * (s.v_pols_if))
    l_exits = ((((conditional_pols_death(b, nd, s, t + (0))) + (s.v_pols_surr))) + (conditional_pols_maturity(b, nd, s, t + (0))))
    l_on_final_bonus = ((((s.v_final_bonus_pp) * (l_exits))) / (9.0))
    l_v = ((l_on_declaration) + (l_on_final_bonus))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 21
        return 0
    return l_v

cdef inline double phase_net_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    l_v = ((((((((s.v_premiums) - (conditional_claims_ALL(b, nd, s, t + (0))))) - (s.v_withdrawals))) - (s.v_expenses))) - (s.v_shareholder_transfers))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 22
        return 0
    return l_v

cdef inline double phase_guar_charge_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_guar_charge_rate_mth) * (s.v_asset_share_at_AFT_RETURN))

cdef inline double phase_guar_charge_cum_refusal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev = 0
    cdef double l_v = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        l_prev = s.k_guar_charge_cum_pp_init
    else:
        if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
            l_prev = call_keyed_guar_charge_cum_pp_py(b, nd, s, t, s.v_policy_year)
        else:
            l_prev = h_guar_charge_cum_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    l_v = ((l_prev) + (s.v_guar_charge_pp))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 23
        return 0
    return l_v

cdef inline double conditional_guar_charge_cum_refusal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_guar_charge_cum_refusal:
        s.v_guar_charge_cum_refusal = phase_guar_charge_cum_refusal(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_guar_charge_cum_refusal = True
    return s.v_guar_charge_cum_refusal

cdef inline double phase_guar_charge_cum_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev = 0
    cdef double l_v = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        l_prev = s.k_guar_charge_cum_pp_init
    else:
        if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
            l_prev = call_keyed_guar_charge_cum_pp_py(b, nd, s, t, s.v_policy_year)
        else:
            l_prev = h_guar_charge_cum_pp(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    l_v = ((l_prev) + (s.v_guar_charge_pp))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        return conditional_guar_charge_cum_refusal(b, nd, s, t + (0))
    return l_v

cdef inline i64 call_pure_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline bint call_pure_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (call_pure_duration_mth(b, nd, s, t))) and ((call_pure_duration_mth(b, nd, s, t)) < (s.k_cover_end_mth)))

cdef inline i64 call_pure_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, call_pure_duration_mth(b, nd, s, t), <i64>12)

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
            s.cell_error = 24
        return 0
    return min_d(((b.v_mort_table_array[1 * ix_(&s.err, s.k_mort_schedule, 2) + 1 * 2 * ix_(&s.err, l_x, 121)]) * (0.6)), 1.0)

cdef inline double cached_mort_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate != t:
        s.value_mort_rate = call_pure_mort_rate(b, nd, s, t)
        s.time_mort_rate = t
    return s.value_mort_rate

cdef inline double call_pure_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_p = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    l_p = ((s.k_premium_regular_pp) / (12.0))
    if ((call_pure_duration_mth(b, nd, s, t)) == (<i64>0)):
        l_p = ((l_p) + (s.k_premium_single_pp))
        if (not (((((l_p) - (l_p))) == (0.0)))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 25
            return 0
    return l_p

cdef inline double cached_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_premium_pp != t:
        s.value_premium_pp = call_pure_premium_pp(b, nd, s, t)
        s.time_premium_pp = t
    return s.value_premium_pp

cdef inline double bound_input_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double value
    if b.assumption_premium_pp != NULL and 0 <= t < 720:
        value = b.assumption_premium_pp[nd * 720 + t]
        if value == value:
            return value
    return call_pure_premium_pp(b, nd, s, t)

cdef inline double call_pure_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (cached_mort_rate(b, nd, s, t))), 0.08333333333333333)))

cdef inline double cached_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_mth != t:
        s.value_mort_rate_mth = call_pure_mort_rate_mth(b, nd, s, t)
        s.time_mort_rate_mth = t
    return s.value_mort_rate_mth

cdef inline double bound_input_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double value
    if b.assumption_mort_rate_mth != NULL and 0 <= t < 720:
        value = b.assumption_mort_rate_mth[nd * 720 + t]
        if value == value:
            return value
    return call_pure_mort_rate_mth(b, nd, s, t)

cdef inline double call_pure_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_factor = 0
    cdef i64 l_n = 0
    l_base = 1.03
    l_n = floordiv_i_(&s.err, t, <i64>12)
    l_factor = pow_d_(&s.err, l_base, (<double>(l_n)))
    if (((((l_factor) - (l_factor))) != (0.0)) and ((((l_base) - (l_base))) == (0.0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 26
        return 0
    if (not (((l_factor) <= (1.7976931348623157e+308)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 26
        return 0
    return l_factor

cdef inline double cached_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_inflation_factor != t:
        s.value_inflation_factor = call_pure_inflation_factor(b, nd, s, t)
        s.time_inflation_factor = t
    return s.value_inflation_factor

cdef inline double call_keyed_guar_benefit_pp_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_first = 0
    cdef i64 l_last = 0
    cdef i64 l_s = 0
    l_d = s.k_duration_mth_init
    l_first = max_i(s.k_t_entry, (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>2))))))) - <u64>(l_d))))
    l_last = (<i64>(<u64>((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>1))))))) - <u64>(<i64>1)))) - <u64>(l_d)))
    for l_s in range(l_first, l_last, 1):
        h_guar_benefit_pp(s, l_s, t + (0))
    return h_guar_benefit_pp(s, l_last, t + (0))

cdef inline double call_keyed_unit_price_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_first = 0
    cdef i64 l_last = 0
    cdef i64 l_s = 0
    l_d = s.k_duration_mth_init
    l_first = max_i(s.k_t_entry, (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>2))))))) - <u64>(l_d))))
    l_last = (<i64>(<u64>((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>1))))))) - <u64>(<i64>1)))) - <u64>(l_d)))
    for l_s in range(l_first, l_last, 1):
        h_unit_price(s, l_s, t + (0))
    return h_unit_price(s, l_last, t + (0))

cdef inline double call_keyed_units_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_first = 0
    cdef i64 l_last = 0
    cdef i64 l_s = 0
    l_d = s.k_duration_mth_init
    l_first = max_i(s.k_t_entry, (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>2))))))) - <u64>(l_d))))
    l_last = (<i64>(<u64>((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>1))))))) - <u64>(<i64>1)))) - <u64>(l_d)))
    for l_s in range(l_first, l_last, 1):
        h_units(s, l_s, t + (0))
    return h_units(s, l_last, t + (0))

cdef inline bint call_keyed_is_guarantee_year(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    if (((p_y) < (<i64>1)) or ((p_y) > (b.v_guarantee_year_last))):
        return False
    return ((b.v_guarantee_flags[nd + b.nrows * ix_(&s.err, p_y, 123)]) == (<i64>1))

cdef inline double call_keyed_smoothed_payout_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_first = 0
    cdef i64 l_last = 0
    cdef i64 l_s = 0
    l_d = s.k_duration_mth_init
    l_first = max_i(s.k_t_entry, (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>2))))))) - <u64>(l_d))))
    l_last = (<i64>(<u64>((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>1))))))) - <u64>(<i64>1)))) - <u64>(l_d)))
    for l_s in range(l_first, l_last, 1):
        h_smoothed_payout(s, l_s, t + (0))
    return h_smoothed_payout(s, l_last, t + (0))

cdef inline double call_keyed_asset_share_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_first = 0
    cdef i64 l_last = 0
    cdef i64 l_s = 0
    l_d = s.k_duration_mth_init
    l_first = max_i(s.k_t_entry, (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>2))))))) - <u64>(l_d))))
    l_last = (<i64>(<u64>((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>1))))))) - <u64>(<i64>1)))) - <u64>(l_d)))
    for l_s in range(l_first, l_last, 1):
        h_asset_share(s, l_s, t + (0))
    return h_asset_share(s, l_last, t + (0))

cdef inline double call_keyed_guar_charge_cum_pp_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_first = 0
    cdef i64 l_last = 0
    cdef i64 l_s = 0
    l_d = s.k_duration_mth_init
    l_first = max_i(s.k_t_entry, (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>2))))))) - <u64>(l_d))))
    l_last = (<i64>(<u64>((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>1))))))) - <u64>(<i64>1)))) - <u64>(l_d)))
    for l_s in range(l_first, l_last, 1):
        h_guar_charge_cum_pp(s, l_s, t + (0))
    return h_guar_charge_cum_pp(s, l_last, t + (0))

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
    return ((((((h_pols_if_at_BEF_NB(s, l_last, t + (0))) + (h_pols_new_biz(s, l_last, t + (0))))) * (((1.0) - (bound_input_mort_rate_mth(b, nd, s, l_last)))))) * (((1.0) - (h_surr_rate_mth(s, l_last, t + (0))))))

cdef inline void initialize(Book *b, i64 nd, State *s, i64 horizon) noexcept nogil:
    s.err = 0
    s.cell_error = 0
    s.time_mort_rate = -1
    s.time_premium_pp = -1
    s.time_mort_rate_mth = -1
    s.time_inflation_factor = -1
    s.ready_proj_len = False
    s.k_unit_price_init = constant_unit_price_init(b, nd, s, 0)
    s.k_fund_exhaust_mth = constant_fund_exhaust_mth(b, nd, s, 0)
    s.k_age_at_entry = constant_age_at_entry(b, nd, s, 0)
    s.k_policy_term = constant_policy_term(b, nd, s, 0)
    s.k_chassis_code = constant_chassis_code(b, nd, s, 0)
    s.k_is_unitised = constant_is_unitised(b, nd, s, 0)
    s.k_cover_end_mth = constant_cover_end_mth(b, nd, s, 0)
    s.k_amc_rate_mth = constant_amc_rate_mth(b, nd, s, 0)
    s.k_duration_mth_init = constant_duration_mth_init(b, nd, s, 0)
    s.k_policy_count = constant_policy_count(b, nd, s, 0)
    s.k_pols_if_init = constant_pols_if_init(b, nd, s, 0)
    s.k_t_entry = constant_t_entry(b, nd, s, 0)
    s.k_lapse_last_year = constant_lapse_last_year(b, nd, s, 0)
    s.k_is_forced_encashment = constant_is_forced_encashment(b, nd, s, 0)
    s.k_smoothed_payout_init = constant_smoothed_payout_init(b, nd, s, 0)
    s.k_premium_regular_pp = constant_premium_regular_pp(b, nd, s, 0)
    s.k_guar_charge_cum_pp_init = constant_guar_charge_cum_pp_init(b, nd, s, 0)
    s.k_asset_share_init = constant_asset_share_init(b, nd, s, 0)
    s.k_sum_assured = constant_sum_assured(b, nd, s, 0)
    s.k_smooth_cap_dn_mth = constant_smooth_cap_dn_mth(b, nd, s, 0)
    s.k_smooth_cap_up_mth = constant_smooth_cap_up_mth(b, nd, s, 0)
    s.k_attaching_bonus_init = constant_attaching_bonus_init(b, nd, s, 0)
    s.k_wd_rate = constant_wd_rate(b, nd, s, 0)
    s.k_bonus_rate_init = constant_bonus_rate_init(b, nd, s, 0)
    s.k_units_init = constant_units_init(b, nd, s, 0)
    s.k_mort_schedule = constant_mort_schedule(b, nd, s, 0)
    s.k_premium_single_pp = constant_premium_single_pp(b, nd, s, 0)
    s.k_fund_return = constant_fund_return(b, nd, s, 0)
    s.k_fund_return_mth = constant_fund_return_mth(b, nd, s, 0)
    s.length = lazy_constant_proj_len(b, nd, s, 0)
    if not 0 <= s.length <= horizon:
        s.err |= 32

cdef void bind_input_premium_pp(Book *b, i64 row, State *s, double *out) noexcept nogil:
    cdef i64 t, when, written = 0
    cdef double value
    if s.err:
        for t in range(720):
            out[t] = NAN
        return
    for t in range(s.length):
        value = call_pure_premium_pp(b, row, s, t)
        if s.err:
            break
        out[t] = value
        written = t + 1
    for t in range(written, 720):
        out[t] = NAN

cdef void bind_input_mort_rate_mth(Book *b, i64 row, State *s, double *out) noexcept nogil:
    cdef i64 t, when, written = 0
    cdef double value
    if s.err:
        for t in range(720):
            out[t] = NAN
        return
    for t in range(s.length):
        value = call_pure_mort_rate_mth(b, row, s, t)
        if s.err:
            break
        out[t] = value
        written = t + 1
    for t in range(written, 720):
        out[t] = NAN

cdef void bind_inputs(Book *b) noexcept nogil:
    cdef Book available = b[0]
    cdef State initial, state
    cdef i64 row
    for row in range(b.nrows):
        available.assumption_premium_pp = NULL
        available.assumption_mort_rate_mth = NULL
        initialize(&available, row, &initial, 720)
        memcpy(&state, &initial, sizeof(State))
        bind_input_premium_pp(&available, row, &state, b.assumption_premium_pp + row * 720)
        available.assumption_premium_pp = b.assumption_premium_pp
        memcpy(&state, &initial, sizeof(State))
        bind_input_mort_rate_mth(&available, row, &state, b.assumption_mort_rate_mth + row * 720)
        available.assumption_mort_rate_mth = b.assumption_mort_rate_mth


cdef inline void report_boundary(State *s, i64 tick, i64 horizon, double *out) noexcept nogil:
    if 0 <= tick - 0 < s.length:
        out[0 * horizon + tick - 0] += s.v_pols_if
    if 0 <= tick - 0 < s.length:
        out[1 * horizon + tick - 0] += s.v_asset_share
    if 0 <= tick - 0 < s.length:
        out[2 * horizon + tick - 0] += s.v_premiums
    if 0 <= tick - 0 < s.length:
        out[3 * horizon + tick - 0] += s.v_claims_DEATH
    if 0 <= tick - 0 < s.length:
        out[4 * horizon + tick - 0] += s.v_claims_SURRENDER
    if 0 <= tick - 0 < s.length:
        out[5 * horizon + tick - 0] += s.v_claims_MATURITY
    if 0 <= tick - 0 < s.length:
        out[6 * horizon + tick - 0] += s.v_withdrawals
    if 0 <= tick - 0 < s.length:
        out[7 * horizon + tick - 0] += s.v_expenses
    if 0 <= tick - 0 < s.length:
        out[8 * horizon + tick - 0] += s.v_shareholder_transfers
    if 0 <= tick - 0 < s.length:
        out[9 * horizon + tick - 0] += s.v_smoothing_cost
    if 0 <= tick - 0 < s.length:
        out[10 * horizon + tick - 0] += s.v_net_cf

cdef inline void decisions_boundary(State *s, i64 tick, i64 horizon, i64 *out) noexcept nogil:
    if 0 <= tick - 0 < s.length:
        out[0 * horizon + tick - 0] = s.v_duration_mth
    if 0 <= tick - 0 < s.length:
        out[1 * horizon + tick - 0] = s.v_is_active
    if 0 <= tick - 0 < s.length:
        out[2 * horizon + tick - 0] = s.v_duration
    if 0 <= tick - 0 < s.length:
        out[3 * horizon + tick - 0] = s.v_policy_year
    if 0 <= tick - 0 < s.length:
        out[4 * horizon + tick - 0] = s.v_is_declaration_month
    if 0 <= tick - 0 < s.length:
        out[5 * horizon + tick - 0] = s.v_is_guarantee_date

cdef void project(Book *b, State *s, i64 nd, i64 horizon, double *out,
                  i64 *decisions) noexcept nogil:
    cdef i64 t, _mx_loop_N, _mx_loop_c0
    initialize(b, nd, s, horizon)
    if s.err:
        return
    _mx_loop_N = s.length
    for _mx_loop_c0 in range(0, _mx_loop_N, 1):
        s.done_asset_share_at_BEF_RETURN = False
        s.done_asset_share_refusal = False
        s.done_claim_pp_DEATH = False
        s.done_claim_pp_MATURITY = False
        s.done_claims_ALL = False
        s.done_cost_of_bonus_pp = False
        s.done_death_guar_pp = False
        s.done_guar_benefit_open = False
        s.done_guar_benefit_refusal = False
        s.done_guar_charge_cum_refusal = False
        s.done_misc_surplus_pp = False
        s.done_mort_charge_pp = False
        s.done_pols_death = False
        s.done_pols_if_at_BEF_SURR = False
        s.done_pols_maturity = False
        s.done_shareholder_transfer_pp = False
        s.done_unit_price_refusal = False
        s.done_units_refusal = False
        s.done_wd_as_pp = False
        t = _mx_loop_c0
        s.v_duration_mth = phase_duration_mth(b, nd, s, t)
        t = _mx_loop_c0
        s.v_is_active = phase_is_active(b, nd, s, t)
        t = _mx_loop_c0
        s.v_asset_share_at_BEF_PREM = phase_asset_share_at_BEF_PREM(b, nd, s, t)
        t = _mx_loop_c0
        s.v_wd_pp = phase_wd_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_smoothed_payout_open = phase_smoothed_payout_open(b, nd, s, t)
        t = _mx_loop_c0
        s.v_policy_value_open = phase_policy_value_open(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_new_biz = phase_pols_new_biz(b, nd, s, t)
        s.r_pols_new_biz[t & 1] = s.v_pols_new_biz
        t = _mx_loop_c0
        s.v_duration = phase_duration(b, nd, s, t)
        t = _mx_loop_c0
        s.v_policy_year = phase_policy_year(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_if_at_BEF_NB = phase_pols_if_at_BEF_NB(b, nd, s, t)
        s.r_pols_if_at_BEF_NB[t & 15] = s.v_pols_if_at_BEF_NB
        t = _mx_loop_c0
        s.v_pols_if_at_BEF_DECR = phase_pols_if_at_BEF_DECR(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_if = phase_pols_if(b, nd, s, t)
        t = _mx_loop_c0
        s.v_surr_rate_base = phase_surr_rate_base(b, nd, s, t)
        t = _mx_loop_c0
        s.v_bonus_rate = phase_bonus_rate(b, nd, s, t)
        t = _mx_loop_c0
        s.v_units = phase_units(b, nd, s, t)
        s.r_units[t & 15] = s.v_units
        t = _mx_loop_c0
        s.v_is_declaration_month = phase_is_declaration_month(b, nd, s, t)
        t = _mx_loop_c0
        s.v_unit_price = phase_unit_price(b, nd, s, t)
        s.r_unit_price[t & 15] = s.v_unit_price
        t = _mx_loop_c0
        s.v_guar_benefit_pp = phase_guar_benefit_pp(b, nd, s, t)
        s.r_guar_benefit_pp[t & 15] = s.v_guar_benefit_pp
        t = _mx_loop_c0
        s.v_asset_share_at_AFT_RETURN = phase_asset_share_at_AFT_RETURN(b, nd, s, t)
        t = _mx_loop_c0
        s.v_guar_charge_rate = phase_guar_charge_rate(b, nd, s, t)
        t = _mx_loop_c0
        s.v_guar_charge_rate_mth = phase_guar_charge_rate_mth(b, nd, s, t)
        t = _mx_loop_c0
        s.v_asset_share_at_AFT_CHARGE = phase_asset_share_at_AFT_CHARGE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_asset_share_at_AFT_ST = phase_asset_share_at_AFT_ST(b, nd, s, t)
        t = _mx_loop_c0
        s.v_asset_share_at_AFT_MC = phase_asset_share_at_AFT_MC(b, nd, s, t)
        t = _mx_loop_c0
        s.v_asset_share = phase_asset_share(b, nd, s, t)
        s.r_asset_share[t & 15] = s.v_asset_share
        t = _mx_loop_c0
        s.v_smoothed_payout = phase_smoothed_payout(b, nd, s, t)
        s.r_smoothed_payout[t & 15] = s.v_smoothed_payout
        t = _mx_loop_c0
        s.v_mvr_pp = phase_mvr_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_is_guarantee_date = phase_is_guarantee_date(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mvr_applied_pp = phase_mvr_applied_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mvr_deterrent = phase_mvr_deterrent(b, nd, s, t)
        t = _mx_loop_c0
        s.v_guarantee_imminent = phase_guarantee_imminent(b, nd, s, t)
        t = _mx_loop_c0
        s.v_surr_rate = phase_surr_rate(b, nd, s, t)
        t = _mx_loop_c0
        s.v_guarantee_exercise = phase_guarantee_exercise(b, nd, s, t)
        t = _mx_loop_c0
        s.v_surr_rate_mth = phase_surr_rate_mth(b, nd, s, t)
        s.r_surr_rate_mth[t & 1] = s.v_surr_rate_mth
        t = _mx_loop_c0
        s.v_pols_surr = phase_pols_surr(b, nd, s, t)
        t = _mx_loop_c0
        s.v_premiums = phase_premiums(b, nd, s, t)
        t = _mx_loop_c0
        s.v_final_bonus_pp = phase_final_bonus_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claim_pp_SURRENDER = phase_claim_pp_SURRENDER(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_SURRENDER = phase_claims_SURRENDER(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_MATURITY = phase_claims_MATURITY(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_DEATH = phase_claims_DEATH(b, nd, s, t)
        t = _mx_loop_c0
        s.v_smoothing_cost_pp_DEATH = phase_smoothing_cost_pp_DEATH(b, nd, s, t)
        t = _mx_loop_c0
        s.v_smoothing_cost_pp_MATURITY = phase_smoothing_cost_pp_MATURITY(b, nd, s, t)
        t = _mx_loop_c0
        s.v_smoothing_cost_pp_SURRENDER = phase_smoothing_cost_pp_SURRENDER(b, nd, s, t)
        t = _mx_loop_c0
        s.v_smoothing_cost = phase_smoothing_cost(b, nd, s, t)
        t = _mx_loop_c0
        s.v_withdrawals = phase_withdrawals(b, nd, s, t)
        t = _mx_loop_c0
        s.v_expenses = phase_expenses(b, nd, s, t)
        t = _mx_loop_c0
        s.v_shareholder_transfers = phase_shareholder_transfers(b, nd, s, t)
        t = _mx_loop_c0
        s.v_net_cf = phase_net_cf(b, nd, s, t)
        t = _mx_loop_c0
        s.v_guar_charge_pp = phase_guar_charge_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_guar_charge_cum_pp = phase_guar_charge_cum_pp(b, nd, s, t)
        s.r_guar_charge_cum_pp[t & 15] = s.v_guar_charge_cum_pp
        report_boundary(s, _mx_loop_c0, horizon, out)
        if decisions != NULL:
            decisions_boundary(s, _mx_loop_c0, horizon, decisions)

ctypedef void (*ProjectionFn)(Book *, State *, i64, i64, double *, i64 *) noexcept nogil
cdef volatile ProjectionFn run_projection = project

QUANTITIES = ('pols_if', 'asset_share', 'premiums', 'claims_death', 'claims_surrender', 'claims_maturity', 'withdrawals', 'expenses', 'shareholder_transfers', 'smoothing_cost', 'net_cf')
DECISIONS = ('duration_mth', 'is_active', 'duration', 'policy_year', 'is_declaration_month', 'is_guarantee_date')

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
        if self.space.BEF_PREM != 4:
            raise ValueError("Scheduled reference BEF_PREM has changed")
        if self.space.BEF_RETURN != 5:
            raise ValueError("Scheduled reference BEF_RETURN has changed")
        if self.space.AFT_RETURN != 6:
            raise ValueError("Scheduled reference AFT_RETURN has changed")
        if self.space.AFT_CHARGE != 7:
            raise ValueError("Scheduled reference AFT_CHARGE has changed")
        if self.space.AFT_ST != 8:
            raise ValueError("Scheduled reference AFT_ST has changed")
        if self.space.AFT_MC != 9:
            raise ValueError("Scheduled reference AFT_MC has changed")
        if self.space.DEATH != 0:
            raise ValueError("Scheduled reference DEATH has changed")
        if self.space.SURRENDER != 1:
            raise ValueError("Scheduled reference SURRENDER has changed")
        if self.space.GUARANTEE != 2:
            raise ValueError("Scheduled reference GUARANTEE has changed")
        if self.space.MATURITY != 3:
            raise ValueError("Scheduled reference MATURITY has changed")
        if self.space.ALL != 4:
            raise ValueError("Scheduled reference ALL has changed")
        if self.space.UWP_BOND != 0:
            raise ValueError("Scheduled reference UWP_BOND has changed")
        if self.space.CWP_ENDOWMENT != 1:
            raise ValueError("Scheduled reference CWP_ENDOWMENT has changed")
        if self.space.issue_age_min != 18:
            raise ValueError("Scheduled reference issue_age_min has changed")
        if self.space.omega_age != 120:
            raise ValueError("Scheduled reference omega_age has changed")
        if float(self.space.mort_be_factor).hex() != '0x1.3333333333333p-1':
            raise ValueError("Scheduled reference mort_be_factor has changed")
        if float(self.space.amc_rate).hex() != '0x1.47ae147ae147bp-7':
            raise ValueError("Scheduled reference amc_rate has changed")
        if float(self.space.guar_charge_rate_base).hex() != '0x1.0624dd2f1a9fcp-10':
            raise ValueError("Scheduled reference guar_charge_rate_base has changed")
        if float(self.space.guar_charge_cap).hex() != '0x1.47ae147ae147bp-6':
            raise ValueError("Scheduled reference guar_charge_cap has changed")
        if float(self.space.misc_surplus_rate).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference misc_surplus_rate has changed")
        if float(self.space.prem_alloc_rate).hex() != '0x1.0000000000000p+0':
            raise ValueError("Scheduled reference prem_alloc_rate has changed")
        if float(self.space.death_benefit_factor).hex() != '0x1.028f5c28f5c29p+0':
            raise ValueError("Scheduled reference death_benefit_factor has changed")
        if float(self.space.shareholder_transfer_divisor).hex() != '0x1.2000000000000p+3':
            raise ValueError("Scheduled reference shareholder_transfer_divisor has changed")
        if float(self.space.surr_disc_rate).hex() != '0x1.47ae147ae147bp-5':
            raise ValueError("Scheduled reference surr_disc_rate has changed")
        if float(self.space.smooth_cap).hex() != '0x1.999999999999ap-4':
            raise ValueError("Scheduled reference smooth_cap has changed")
        if float(self.space.corridor_lo).hex() != '0x1.999999999999ap-1':
            raise ValueError("Scheduled reference corridor_lo has changed")
        if float(self.space.corridor_hi).hex() != '0x1.3333333333333p+0':
            raise ValueError("Scheduled reference corridor_hi has changed")
        if self.space.bonus_rule_on != False:
            raise ValueError("Scheduled reference bonus_rule_on has changed")
        if float(self.space.guar_fill_target).hex() != '0x1.999999999999ap-1':
            raise ValueError("Scheduled reference guar_fill_target has changed")
        if float(self.space.bonus_speed).hex() != '0x1.0000000000000p-1':
            raise ValueError("Scheduled reference bonus_speed has changed")
        if float(self.space.bonus_change_cap).hex() != '0x1.47ae147ae147bp-7':
            raise ValueError("Scheduled reference bonus_change_cap has changed")
        if self.space.bonus_horizon != 10:
            raise ValueError("Scheduled reference bonus_horizon has changed")
        if float(self.space.mvr_deterrent_factor).hex() != '0x1.3333333333333p-1':
            raise ValueError("Scheduled reference mvr_deterrent_factor has changed")
        if float(self.space.guarantee_exercise_rate).hex() != '0x1.3333333333333p-4':
            raise ValueError("Scheduled reference guarantee_exercise_rate has changed")
        if float(self.space.guarantee_imminent_factor).hex() != '0x1.999999999999ap-1':
            raise ValueError("Scheduled reference guarantee_imminent_factor has changed")
        if float(self.space.expense_maint).hex() != '0x1.e000000000000p+4':
            raise ValueError("Scheduled reference expense_maint has changed")
        if float(self.space.inflation_rate).hex() != '0x1.eb851eb851eb8p-6':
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
                count = self.space[row].fund_exhaust_mth()
                if not isinstance(count, (int, np.integer)):
                    raise TypeError("Bound policy Cell fund_exhaust_mth must return an integer")
                bound_values[row] = count
        else:
            bound_values = bound_values_override
        array = np.require(bound_values, dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for _mx_bound_fund_exhaust_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v__mx_bound_fund_exhaust_mth = <const i64 *>&storage[0]
        array = np.require(self.data.age_at_entry(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for age_at_entry")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_age_at_entry = <const i64 *>&storage[0]
        array = np.require(self.data.asset_share_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for asset_share_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_asset_share_init = <const double *>&storage[0]
        array = np.require(self.data.attaching_bonus_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for attaching_bonus_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_attaching_bonus_init = <const double *>&storage[0]
        array = np.require(self.data.bonus_rate_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for bonus_rate_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_bonus_rate_init = <const double *>&storage[0]
        array = np.require(self.data.chassis_code(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for chassis_code")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_chassis_code = <const i64 *>&storage[0]
        array = np.require(self.data.duration_mth(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for duration_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_duration_mth = <const i64 *>&storage[0]
        array = np.require(self.data.fund_return(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for fund_return")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_fund_return = <const double *>&storage[0]
        array = np.require(self.data.guar_charge_cum_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for guar_charge_cum_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_guar_charge_cum_pp_init = <const double *>&storage[0]
        array = np.require(self.data.guarantee_flags(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, 123, ):
            raise ValueError("Invalid table shape for guarantee_flags")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_guarantee_flags = <const i64 *>&storage[0]
        self.book.v_guarantee_year_last = self.data.guarantee_year_last()
        array = np.require(self.data.lapse_last_year(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2,):
            raise ValueError("Invalid table shape for lapse_last_year")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_lapse_last_year = <const i64 *>&storage[0]
        array = np.require(self.data.lapse_table_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2, 5):
            raise ValueError("Invalid table shape for lapse_table_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_lapse_table_array = <const double *>&storage[0]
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
        array = np.require(self.data.policy_term(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for policy_term")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_policy_term = <const i64 *>&storage[0]
        array = np.require(self.data.premium_regular(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for premium_regular")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium_regular = <const double *>&storage[0]
        array = np.require(self.data.premium_single(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for premium_single")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium_single = <const double *>&storage[0]
        array = np.require(self.data.smoothed_payout_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for smoothed_payout_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_smoothed_payout_init = <const double *>&storage[0]
        array = np.require(self.data.sum_assured(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for sum_assured")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_sum_assured = <const double *>&storage[0]
        array = np.require(self.data.unit_price_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for unit_price_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_unit_price_init = <const double *>&storage[0]
        array = np.require(self.data.units_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for units_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_units_init = <const double *>&storage[0]
        array = np.require(self.data.wd_rate(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for wd_rate")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_wd_rate = <const double *>&storage[0]
        array = np.empty((self.book.nrows, 720), dtype=np.float64)
        assumption = array
        self.owners.append(array)
        self.book.assumption_premium_pp = &assumption[0, 0]
        array = np.empty((self.book.nrows, 720), dtype=np.float64)
        assumption = array
        self.owners.append(array)
        self.book.assumption_mort_rate_mth = &assumption[0, 0]
        bind_inputs(&self.book)
        self.ready = True

    def totals(self, i64 count):
        cdef State state
        cdef i64 item
        self.check_ready()
        if count < 0:
            raise ValueError("Negative policy count")
        out = np.zeros((11, 720), dtype=np.float64)
        cdef double[:, ::1] view = out
        for item in range(count):
            run_projection(&self.book, &state, item % self.book.nrows, 720, &view[0, 0], NULL)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        return out

    def shipped(self, bint include_decisions=False):
        cdef State state
        cdef i64 item
        cdef i64 *trace = NULL
        cdef i64[:, :, ::1] discrete
        self.check_ready()
        out = np.zeros((self.book.nrows, 11, 720), dtype=np.float64)
        cdef double[:, :, ::1] view = out
        if include_decisions:
            decisions = np.zeros((self.book.nrows, 6, 720), dtype=np.int64)
            discrete = decisions
        for item in range(self.book.nrows):
            if include_decisions and 6:
                trace = &discrete[item, 0, 0]
            run_projection(&self.book, &state, item, 720, &view[item, 0, 0], trace)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        if include_decisions:
            return out, decisions
        return out
