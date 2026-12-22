# cython: language_level=3, cdivision=True, boundscheck=False, wraparound=False
# distutils: language = c++
import numpy as np
from WholeLife_US_SEC_nomx_cy._mx_classes cimport _c_Projection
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
    const double * v_annual_premium
    const double * v_cv_array
    const i64 * v_cv_schedule
    const i64 * v_cv_year_first
    const i64 * v_cv_year_last
    const double * v_div_accum_init
    const double * v_div_prev_anniv_init
    const i64 * v_dividend_option_code
    const i64 * v_duration_mth
    const double * v_face_amount
    const i64 * v_has_np_guar
    const i64 * v_has_premium_rate
    const i64 * v_is_graded
    const i64 * v_is_par
    const i64 * v_issue_age
    const double * v_loan_bal_init
    const double * v_loan_bal_prev_anniv_init
    const double * v_loan_utilization
    const i64 * v_mort_age_first
    const i64 * v_mort_age_last
    const i64 * v_mort_schedule
    const double * v_mort_table_array
    const double * v_np_guar_per_1000
    const i64 * v_nsp_age_first
    const i64 * v_nsp_age_last
    const double * v_nsp_array
    const i64 * v_nsp_schedule
    const i64 * v_point_id
    const double * v_policy_count
    const double * v_prem_cum_init
    const i64 * v_prem_cycle
    const i64 * v_premium_period_code
    const double * v_premium_rate_per_1000
    const double * v_pua_face_init
    const double * v_pua_face_prev_anniv_init
    const double * v_pua_rider_premium
    const double * v_term_blend_target

cdef struct State:
    i64 length, err, cell_error
    i64 k_cv_schedule
    i64 k_point_id
    i64 k_age_at_entry
    i64 k_maturity_mth
    double k_policy_count
    i64 k_duration_mth_init
    i64 k_t_entry
    i64 k_proj_len
    bint ready_proj_len
    i64 k_premium_period_code
    i64 k_policy_term
    double k_pols_if_init
    i64 k_nsp_schedule
    bint k_is_par
    i64 k_dividend_option_code
    i64 k_prem_cycle
    double k_term_blend_target
    double k_sum_assured
    bint k_is_blended
    double k_modal_factor
    double k_np_guar
    bint ready_np_guar
    double k_div_accum_init
    i64 k_mort_schedule
    double k_div_prev_anniv_init
    double k_loan_bal_init
    double k_pua_rider_premium
    double k_pua_face_prev_anniv_init
    double k_premium_rate
    bint ready_premium_rate
    double k_loan_bal_prev_anniv_init
    double k_pua_face_init
    double k_prem_cum_init
    double k_loan_utilization
    bint k_is_graded
    double k_annual_premium
    i64 v_duration_mth
    bint v_is_active
    double v_pols_if_at_BEF_NB
    double r_pols_if_at_BEF_NB[2]
    double v_pols_new_biz
    double r_pols_new_biz[2]
    double v_pols_if_at_BEF_DECR
    i64 v_duration
    i64 v_age
    double v_mort_rate_guar
    double v_mort_rate
    double v_mort_rate_mth
    double r_mort_rate_mth[2]
    double v_pols_death
    double v_lapse_rate
    double v_lapse_rate_mth
    double r_lapse_rate_mth[2]
    double v_pols_if_at_BEF_SURR
    double v_pols_if_at_BEF_MAT
    double v_pols_maturity
    bint v_is_anniv
    double v_loan_int
    double v_div_int
    double v_cv_pp
    double v_net_amt_at_risk
    double v_div_exp
    double v_mort_rate_scale
    double v_div_mort
    double v_div_base
    i64 v_age_anniv
    double v_nsp_mth
    double v_rider_premium_pp_ann
    double v_div_pua
    double v_div_credited
    double r_div_credited[16]
    double v_div_accum
    double r_div_accum[2]
    bint v_prem_due
    double v_rider_premium_pp
    double v_pua_face_rider
    i64 v_anniv_mth
    double v_oyt_face
    double v_oyt_cost
    double v_div_to_pua
    double v_pua_face_purch
    double v_div_prev_anniv
    double v_premium_pp_ann
    double v_pua_face_offset
    double v_pua_face
    double r_pua_face[16]
    double v_loan_bal
    double r_loan_bal[16]
    double v_claim_pp_MATURITY
    double v_pua_cv
    double v_claim_pp_LAPSE
    double v_pols_lapse
    double v_claims_lapse
    double v_claims_maturity
    double v_premium_pp
    double v_prem_cum
    double r_prem_cum[2]
    double v_claim_pp_DEATH
    double v_claims_death
    double v_claims
    double v_loan_draw
    double v_loan_draws
    double v_rider_premiums
    double v_premium_net_pp_ann
    double v_premium_net_pp
    double v_premiums
    double v_premium_taxes
    double v_inflation_factor
    double v_expenses
    double v_div_cash
    double v_div_cash_paid
    double v_liability_cf
    double v_net_cf
    double v_pols_if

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

cdef inline double h_div_credited(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_div_credited[month & 15]

cdef inline double h_div_accum(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_div_accum[month & 1]

cdef inline double h_pua_face(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_pua_face[month & 15]

cdef inline double h_loan_bal(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_loan_bal[month & 15]

cdef inline double h_prem_cum(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_prem_cum[month & 1]
cdef inline i64 constant_cv_schedule(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_cv_schedule[nd]

cdef inline i64 constant_point_id(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_point_id[nd]

cdef inline i64 constant_age_at_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_issue_age[nd]

cdef inline i64 constant_maturity_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(<i64>100) - <u64>(s.k_age_at_entry))))))

cdef inline double constant_policy_count(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_count[nd]

cdef inline i64 constant_duration_mth_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_duration_mth[nd]

cdef inline i64 constant_t_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_i(<i64>0, (<i64>(0 - <u64>(s.k_duration_mth_init))))

cdef inline i64 constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_n = 0
    l_n = (<i64>(<u64>(s.k_maturity_mth) - <u64>(s.k_duration_mth_init)))
    if ((l_n) <= (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    else:
        if ((s.k_age_at_entry) < (<i64>0)):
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

cdef inline i64 constant_premium_period_code(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_premium_period_code[nd]

cdef inline i64 constant_policy_term(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_c = 0
    l_c = s.k_premium_period_code
    if ((l_c) == (<i64>0)):
        return (<i64>(<u64>(<i64>100) - <u64>(s.k_age_at_entry)))
    else:
        if ((l_c) == (<i64>1)):
            return <i64>10
        else:
            if ((l_c) == (<i64>2)):
                return <i64>20
            else:
                return max_i((<i64>(<u64>(<i64>65) - <u64>(s.k_age_at_entry))), <i64>1)

cdef inline double constant_pols_if_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.k_duration_mth_init) > (<i64>0)) else 0.0)

cdef inline i64 constant_nsp_schedule(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_nsp_schedule[nd]

cdef inline bint constant_is_par(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_par[nd]) != (<i64>0))

cdef inline i64 constant_dividend_option_code(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_dividend_option_code[nd]

cdef inline i64 constant_prem_cycle(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_prem_cycle[nd]

cdef inline double constant_term_blend_target(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_term_blend_target[nd]

cdef inline double constant_sum_assured(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_face_amount[nd]

cdef inline bint constant_is_blended(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_is_par and ((s.k_dividend_option_code) == (<i64>0)) and ((s.k_term_blend_target) > (s.k_sum_assured)))

cdef inline double constant_modal_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_c = 0
    l_c = s.k_prem_cycle
    if ((l_c) == (<i64>12)):
        return 1.0
    else:
        if ((l_c) == (<i64>6)):
            return (0.515 if s.k_is_par else 0.52)
        else:
            if ((l_c) == (<i64>3)):
                return (0.26265 if s.k_is_par else 0.275)
            else:
                return (0.085833 if s.k_is_par else 0.089)

cdef inline double constant_np_guar(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (((b.v_has_np_guar[nd]) != (<i64>0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 2
        return 0
    else:
        return ((((s.k_sum_assured) / (1000.0))) * (b.v_np_guar_per_1000[nd]))

cdef inline double lazy_constant_np_guar(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_np_guar:
        s.k_np_guar = constant_np_guar(b, nd, s, 0)
        s.ready_np_guar = True
    return s.k_np_guar

cdef inline double constant_div_accum_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_div_accum_init[nd]

cdef inline i64 constant_mort_schedule(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_mort_schedule[nd]

cdef inline double constant_div_prev_anniv_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_div_prev_anniv_init[nd]

cdef inline double constant_loan_bal_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_loan_bal_init[nd]

cdef inline double constant_pua_rider_premium(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_pua_rider_premium[nd]

cdef inline double constant_pua_face_prev_anniv_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_pua_face_prev_anniv_init[nd]

cdef inline double constant_premium_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (((b.v_has_premium_rate[nd]) != (<i64>0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 3
        return 0
    else:
        return b.v_premium_rate_per_1000[nd]

cdef inline double lazy_constant_premium_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_premium_rate:
        s.k_premium_rate = constant_premium_rate(b, nd, s, 0)
        s.ready_premium_rate = True
    return s.k_premium_rate

cdef inline double constant_loan_bal_prev_anniv_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_loan_bal_prev_anniv_init[nd]

cdef inline double constant_pua_face_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_pua_face_init[nd]

cdef inline double constant_prem_cum_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_prem_cum_init[nd]

cdef inline double constant_loan_utilization(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_loan_utilization[nd]

cdef inline bint constant_is_graded(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_graded[nd]) != (<i64>0))

cdef inline double constant_annual_premium(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_annual_premium[nd]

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
            return ((((((h_pols_if_at_BEF_NB(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (h_pols_new_biz(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))) * ((((<double>(<i64>1))) - (h_mort_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))) * ((((<double>(<i64>1))) - (h_lapse_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))

cdef inline double phase_pols_new_biz(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.v_duration_mth) == (<i64>0)) else 0.0)

cdef inline double phase_pols_if_at_BEF_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_pols_if_at_BEF_NB) + (s.v_pols_new_biz))

cdef inline i64 phase_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, s.v_duration_mth, <i64>12)

cdef inline i64 phase_age(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_age_at_entry) + <u64>(s.v_duration)))

cdef inline double phase_mort_rate_guar(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return call_keyed_mort_rate_guar_at(b, nd, s, t, s.v_age)

cdef inline double phase_mort_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return min_d(((0.7) * (s.v_mort_rate_guar)), 1.0)

cdef inline double phase_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (s.v_mort_rate)), 0.08333333333333333)))

cdef inline double phase_pols_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((s.v_pols_if_at_BEF_DECR) * (s.v_mort_rate_mth)) if s.v_is_active else 0.0)

cdef inline double phase_lapse_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_w = 0
    cdef i64 l_y = 0
    l_y = s.v_duration
    if ((l_y) >= ((<i64>(<u64>(floordiv_i_(&s.err, s.k_maturity_mth, <i64>12)) - <u64>(<i64>1))))):
        return 0.0
    else:
        if s.k_is_par:
            l_w = ((0.05) - (((((0.03) * ((<double>(min_i(l_y, <i64>9)))))) / (9.0))))
        else:
            if ((l_y) == (<i64>0)):
                l_w = 0.12
            else:
                if ((l_y) == (<i64>1)):
                    l_w = 0.1
                else:
                    l_w = max_d(((0.1) - (((0.013333333333333334) * ((<double>((<i64>(<u64>(l_y) - <u64>(<i64>1))))))))), 0.06)
        return l_w

cdef inline double phase_lapse_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (s.v_lapse_rate)), 0.08333333333333333)))

cdef inline double phase_pols_if_at_BEF_SURR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return ((s.v_pols_if_at_BEF_DECR) * ((((<double>(<i64>1))) - (s.v_mort_rate_mth))))

cdef inline double phase_pols_if_at_BEF_MAT(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return ((s.v_pols_if_at_BEF_SURR) * ((((<double>(<i64>1))) - (s.v_lapse_rate_mth))))

cdef inline double phase_pols_maturity(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.v_pols_if_at_BEF_MAT if ((s.v_duration_mth) == ((<i64>(<u64>(s.k_maturity_mth) - <u64>(<i64>1))))) else 0.0)

cdef inline bint phase_is_anniv(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.v_is_active and ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>11)))

cdef inline double phase_loan_int(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_opening = 0
    if (not (s.v_is_anniv)):
        return 0.0
    else:
        l_opening = (h_loan_bal(s, (<i64>(<u64>(t) - <u64>(<i64>12))), t + (0)) if (((<i64>(<u64>(t) - <u64>(<i64>12)))) >= (s.k_t_entry)) else s.k_loan_bal_prev_anniv_init)
        return ((l_opening) * (0.06))

cdef inline double phase_div_int(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_fund = 0
    cdef double l_loan = 0
    if (not (s.v_is_anniv)):
        return 0.0
    else:
        l_fund = ((call_keyed_cv_pp_anniv(b, nd, s, t, s.v_duration)) + (lazy_constant_np_guar(b, nd, s, 0)))
        l_loan = (h_loan_bal(s, (<i64>(<u64>(t) - <u64>(<i64>12))), t + (0)) if (((<i64>(<u64>(t) - <u64>(<i64>12)))) >= (s.k_t_entry)) else s.k_loan_bal_prev_anniv_init)
        return ((((0.019999999999999997) * (((l_fund) - (l_loan))))) + (((0.019999999999999997) * (l_loan))))

cdef inline double phase_cv_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_hi = 0
    cdef double l_lo = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_lo = call_keyed_cv_pp_anniv(b, nd, s, t, s.v_duration)
        l_hi = call_keyed_cv_pp_anniv(b, nd, s, t, (<i64>(<u64>(s.v_duration) + <u64>(<i64>1))))
        return ((l_lo) + (((((((l_hi) - (l_lo))) * ((<double>((<i64>(<u64>(mod_i_(&s.err, s.v_duration_mth, <i64>12)) + <u64>(<i64>1)))))))) / ((<double>(<i64>12))))))

cdef inline double phase_net_amt_at_risk(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.k_sum_assured) - (s.v_cv_pp))

cdef inline double phase_div_exp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return 25.0

cdef inline double phase_mort_rate_scale(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((0.7) * (s.v_mort_rate_guar))

cdef inline double phase_div_mort(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((s.v_mort_rate_guar) - (s.v_mort_rate_scale))) * (s.v_net_amt_at_risk))

cdef inline double phase_div_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_d = 0
    if ((not (s.v_is_anniv)) or (not (s.k_is_par)) or ((s.v_duration) < (<i64>1))):
        return 0.0
    else:
        l_d = max_d(((((s.v_div_int) + (s.v_div_mort))) + (s.v_div_exp)), 0.0)
        return round_n_(&s.err, l_d, <i64>2)

cdef inline i64 phase_age_anniv(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>((<i64>(<u64>(s.k_age_at_entry) + <u64>(s.v_duration)))) + <u64>(<i64>1)))

cdef inline double phase_nsp_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_hi = 0
    cdef double l_lo = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_lo = call_keyed_nsp(b, nd, s, t, s.v_age)
        l_hi = call_keyed_nsp(b, nd, s, t, s.v_age_anniv)
        return ((l_lo) + (((((((l_hi) - (l_lo))) * ((<double>((<i64>(<u64>(mod_i_(&s.err, s.v_duration_mth, <i64>12)) + <u64>(<i64>1)))))))) / ((<double>(<i64>12))))))

cdef inline double phase_rider_premium_pp_ann(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.k_is_par)) or (not (s.v_is_active)) or ((s.v_duration) >= (s.k_policy_term))):
        return 0.0
    else:
        return s.k_pua_rider_premium

cdef inline double phase_div_pua(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return 0.0

cdef inline double phase_div_credited(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return ((s.v_div_base) + (s.v_div_pua))

cdef inline double phase_div_accum(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev = 0
    if ((not (s.v_is_active)) or ((s.k_dividend_option_code) != (<i64>2))):
        return 0.0
    else:
        l_prev = (h_div_accum(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_div_accum_init)
        return ((((l_prev) * (pow_d_(&s.err, 1.06, 0.08333333333333333)))) + (s.v_div_credited))

cdef inline bint phase_prem_due(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.v_is_active and ((mod_i_(&s.err, s.v_duration_mth, s.k_prem_cycle)) == (<i64>0)))

cdef inline double phase_rider_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((s.k_modal_factor) * (s.v_rider_premium_pp_ann)) if s.v_prem_due else 0.0)

cdef inline double phase_pua_face_rider(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_a = 0
    cdef double l_hi = 0
    cdef double l_lo = 0
    cdef double l_price = 0
    l_a = s.v_rider_premium_pp
    if (not (((l_a) != (0.0)))):
        return 0.0
    else:
        l_lo = call_keyed_nsp(b, nd, s, t, s.v_age)
        l_hi = call_keyed_nsp(b, nd, s, t, s.v_age_anniv)
        l_price = ((l_lo) + (((((((l_hi) - (l_lo))) * ((<double>(mod_i_(&s.err, s.v_duration_mth, <i64>12)))))) / ((<double>(<i64>12))))))
        return divc_d_(&s.err, ((l_a) * (0.9)), l_price)

cdef inline i64 phase_anniv_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>((<i64>(<u64>(t) + <u64>(<i64>11)))) - <u64>(mod_i_(&s.err, s.v_duration_mth, <i64>12))))

cdef inline double phase_oyt_face(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_a = 0
    cdef double l_gap = 0
    cdef i64 l_prev = 0
    cdef double l_puaf = 0
    cdef double l_q = 0
    if ((not (s.k_is_blended)) or (not (s.v_is_active))):
        return 0.0
    else:
        l_a = s.v_anniv_mth
        l_prev = (<i64>(<u64>(l_a) - <u64>(<i64>12)))
        l_puaf = (h_pua_face(s, l_prev, t + (0)) if ((l_prev) >= (s.k_t_entry)) else s.k_pua_face_prev_anniv_init)
        l_gap = max_d(((((s.k_term_blend_target) - (s.k_sum_assured))) - (l_puaf)), 0.0)
        l_q = ((0.7) * (call_keyed_mort_rate_guar_at(b, nd, s, t, s.v_age_anniv)))
        if (((l_gap) == (0.0)) or ((l_q) <= (0.0))):
            return l_gap
        else:
            return min_d(l_gap, divc_d_(&s.err, ((call_pure_div_credited(b, nd, s, l_a)) * (1.04)), l_q))

cdef inline double phase_oyt_cost(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_anniv)) or ((s.v_oyt_face) == (0.0))):
        return 0.0
    else:
        return ((((((0.7) * (call_keyed_mort_rate_guar_at(b, nd, s, t, s.v_age_anniv)))) * (s.v_oyt_face))) / (1.04))

cdef inline double phase_div_to_pua(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        if ((s.k_dividend_option_code) == (<i64>0)):
            return max_d(((s.v_div_credited) - (s.v_oyt_cost)), 0.0)
        else:
            if (((s.k_dividend_option_code) == (<i64>3)) and ((s.v_duration_mth) == ((<i64>(<u64>(s.k_maturity_mth) - <u64>(<i64>1)))))):
                return s.v_div_credited
            else:
                return 0.0

cdef inline double phase_pua_face_purch(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_d = 0
    l_d = s.v_div_to_pua
    return (divc_d_(&s.err, l_d, call_keyed_nsp(b, nd, s, t, s.v_age_anniv)) if ((l_d) != (0.0)) else 0.0)

cdef inline double phase_div_prev_anniv(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_prev = (<i64>(<u64>(s.v_anniv_mth) - <u64>(<i64>12)))
        return (h_div_credited(s, l_prev, t + (0)) if ((l_prev) >= (s.k_t_entry)) else s.k_div_prev_anniv_init)

cdef inline double phase_premium_pp_ann(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or ((s.v_duration) >= (s.k_policy_term))):
        return 0.0
    else:
        if s.k_is_par:
            return s.k_annual_premium
        else:
            return ((((((s.k_sum_assured) / (1000.0))) * (lazy_constant_premium_rate(b, nd, s, 0)))) + (36.0))

cdef inline double phase_pua_face_offset(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_excess = 0
    if (((s.k_dividend_option_code) != (<i64>3)) or (not (s.v_is_active)) or ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) != (<i64>0))):
        return 0.0
    else:
        l_excess = max_d(((s.v_div_prev_anniv) - (s.v_premium_pp_ann)), 0.0)
        return (divc_d_(&s.err, l_excess, call_keyed_nsp(b, nd, s, t, s.v_age)) if ((l_excess) != (0.0)) else 0.0)

cdef inline double phase_pua_face(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_prev = (h_pua_face(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_pua_face_init)
        return ((((((l_prev) + (s.v_pua_face_purch))) + (s.v_pua_face_rider))) + (s.v_pua_face_offset))

cdef inline double phase_loan_bal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return ((s.k_loan_utilization) * (s.v_cv_pp))

cdef inline double phase_claim_pp_MATURITY(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((s.v_duration_mth) != ((<i64>(<u64>(s.k_maturity_mth) - <u64>(<i64>1))))):
        return 0.0
    else:
        return ((((((s.k_sum_assured) + (s.v_pua_face))) + (s.v_div_accum))) - (s.v_loan_bal))

cdef inline double phase_pua_cv(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    else:
        return ((s.v_pua_face) * (s.v_nsp_mth))

cdef inline double phase_claim_pp_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((((s.v_cv_pp) + (s.v_pua_cv))) + (s.v_div_accum))) - (s.v_loan_bal))

cdef inline double phase_pols_lapse(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((s.v_pols_if_at_BEF_SURR) * (s.v_lapse_rate_mth)) if s.v_is_active else 0.0)

cdef inline double phase_claims_lapse(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_claim_pp_LAPSE) * (s.v_pols_lapse))

cdef inline double phase_claims_maturity(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_claim_pp_MATURITY) * (s.v_pols_maturity))

cdef inline double phase_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((s.k_modal_factor) * (s.v_premium_pp_ann)) if s.v_prem_due else 0.0)

cdef inline double phase_prem_cum(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_prev = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_prev = (h_prem_cum(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_prem_cum_init)
        return ((l_prev) + (s.v_premium_pp))

cdef inline double phase_claim_pp_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_accum = 0
    cdef double l_face = 0
    cdef double l_loan = 0
    cdef double l_puaf = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        if (s.k_is_graded and ((s.v_duration) < (<i64>2))):
            return ((((1.067) * (s.v_prem_cum))) + (((0.03) * (s.k_sum_assured))))
        else:
            l_puaf = (h_pua_face(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_pua_face_init)
            l_accum = (h_div_accum(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_div_accum_init)
            l_loan = (h_loan_bal(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_loan_bal_init)
            l_face = ((((s.k_sum_assured) + (l_puaf))) + (s.v_oyt_face))
            return ((((l_face) + (l_accum))) - (l_loan))

cdef inline double phase_claims_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_claim_pp_DEATH) * (s.v_pols_death))

cdef inline double phase_claims(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((((0.0) + (s.v_claims_death))) + (s.v_claims_lapse))) + (s.v_claims_maturity))

cdef inline double phase_loan_draw(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_opening = 0
    if (not (s.v_is_active)):
        return 0.0
    else:
        l_opening = (h_loan_bal(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)) if ((t) > (s.k_t_entry)) else s.k_loan_bal_init)
        return ((((s.v_loan_bal) - (l_opening))) - (s.v_loan_int))

cdef inline double phase_loan_draws(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_loan_draw) * (s.v_pols_if_at_BEF_MAT))

cdef inline double phase_rider_premiums(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_rider_premium_pp) * (s.v_pols_if_at_BEF_DECR))

cdef inline double phase_premium_net_pp_ann(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_d = 0
    cdef double l_g = 0
    l_g = s.v_premium_pp_ann
    if ((l_g) == (0.0)):
        return 0.0
    else:
        l_d = s.v_div_prev_anniv
        if ((s.k_dividend_option_code) == (<i64>3)):
            return max_d(((l_g) - (l_d)), 0.0)
        else:
            return l_g

cdef inline double phase_premium_net_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((s.k_modal_factor) * (s.v_premium_net_pp_ann)) if s.v_prem_due else 0.0)

cdef inline double phase_premiums(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_premium_net_pp) * (s.v_pols_if_at_BEF_DECR))

cdef inline double phase_premium_taxes(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((0.02) * (((s.v_premiums) + (s.v_rider_premiums))))

cdef inline double phase_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return pow_d_(&s.err, 1.02, (((<double>(t))) / ((<double>(<i64>12)))))

cdef inline double phase_expenses(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_acq = 0
    l_acq = ((((((0.9) * (s.v_premium_pp_ann))) + (250.0))) * (s.v_pols_new_biz))
    return ((l_acq) + (((((5.0) * (s.v_inflation_factor))) * (s.v_pols_if_at_BEF_DECR))))

cdef inline double phase_div_cash(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.v_div_credited if ((s.k_dividend_option_code) == (<i64>1)) else 0.0)

cdef inline double phase_div_cash_paid(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_div_cash) * (s.v_pols_if_at_BEF_SURR))

cdef inline double phase_liability_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((((((((((((-(s.v_premiums))) - (s.v_rider_premiums))) + (s.v_expenses))) + (s.v_premium_taxes))) + (s.v_claims))) + (s.v_div_cash_paid))) + (s.v_loan_draws))

cdef inline double phase_net_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (-(s.v_liability_cf))

cdef inline double phase_pols_if(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_pols_if_at_BEF_DECR

cdef inline i64 call_pure_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline bint call_pure_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (call_pure_duration_mth(b, nd, s, t))) and ((call_pure_duration_mth(b, nd, s, t)) < (s.k_maturity_mth)))

cdef inline i64 call_pure_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, call_pure_duration_mth(b, nd, s, t), <i64>12)

cdef inline i64 call_pure_age(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_age_at_entry) + <u64>(call_pure_duration(b, nd, s, t))))

cdef inline double call_pure_mort_rate_guar(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    else:
        return call_keyed_mort_rate_guar_at(b, nd, s, t, call_pure_age(b, nd, s, t))

cdef inline bint call_pure_is_anniv(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (call_pure_is_active(b, nd, s, t) and ((mod_i_(&s.err, call_pure_duration_mth(b, nd, s, t), <i64>12)) == (<i64>11)))

cdef inline double call_pure_div_int(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_fund = 0
    cdef double l_loan = 0
    if (not (call_pure_is_anniv(b, nd, s, t))):
        return 0.0
    else:
        l_fund = ((call_keyed_cv_pp_anniv(b, nd, s, t, call_pure_duration(b, nd, s, t))) + (lazy_constant_np_guar(b, nd, s, 0)))
        l_loan = (call_pure_loan_bal(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>12)))) if (((<i64>(<u64>(t) - <u64>(<i64>12)))) >= (s.k_t_entry)) else s.k_loan_bal_prev_anniv_init)
        return ((((0.019999999999999997) * (((l_fund) - (l_loan))))) + (((0.019999999999999997) * (l_loan))))

cdef inline double call_pure_cv_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_hi = 0
    cdef double l_lo = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    else:
        l_lo = call_keyed_cv_pp_anniv(b, nd, s, t, call_pure_duration(b, nd, s, t))
        l_hi = call_keyed_cv_pp_anniv(b, nd, s, t, (<i64>(<u64>(call_pure_duration(b, nd, s, t)) + <u64>(<i64>1))))
        return ((l_lo) + (((((((l_hi) - (l_lo))) * ((<double>((<i64>(<u64>(mod_i_(&s.err, call_pure_duration_mth(b, nd, s, t), <i64>12)) + <u64>(<i64>1)))))))) / ((<double>(<i64>12))))))

cdef inline double call_pure_net_amt_at_risk(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.k_sum_assured) - (call_pure_cv_pp(b, nd, s, t)))

cdef inline double call_pure_div_exp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return 25.0

cdef inline double call_pure_mort_rate_scale(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((0.7) * (call_pure_mort_rate_guar(b, nd, s, t)))

cdef inline double call_pure_div_mort(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((call_pure_mort_rate_guar(b, nd, s, t)) - (call_pure_mort_rate_scale(b, nd, s, t)))) * (call_pure_net_amt_at_risk(b, nd, s, t)))

cdef inline double call_pure_div_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_d = 0
    if ((not (call_pure_is_anniv(b, nd, s, t))) or (not (s.k_is_par)) or ((call_pure_duration(b, nd, s, t)) < (<i64>1))):
        return 0.0
    else:
        l_d = max_d(((((call_pure_div_int(b, nd, s, t)) + (call_pure_div_mort(b, nd, s, t)))) + (call_pure_div_exp(b, nd, s, t))), 0.0)
        return round_n_(&s.err, l_d, <i64>2)

cdef inline double call_pure_div_pua(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return 0.0

cdef inline double call_pure_div_credited(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    else:
        return ((call_pure_div_base(b, nd, s, t)) + (call_pure_div_pua(b, nd, s, t)))

cdef inline double call_pure_loan_bal(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    else:
        return ((s.k_loan_utilization) * (call_pure_cv_pp(b, nd, s, t)))

cdef inline double call_keyed_mort_rate_guar_at(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_s = 0
    l_s = s.k_mort_schedule
    if (((p_y) < (b.v_mort_age_first[1 * ix_(&s.err, l_s, 3)])) or ((p_y) > (b.v_mort_age_last[1 * ix_(&s.err, l_s, 3)]))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 4
        return 0
    else:
        return b.v_mort_table_array[1 * ix_(&s.err, l_s, 3) + 1 * 3 * ix_(&s.err, p_y, 101)]

cdef inline double call_keyed_cv_pp_anniv(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_s = 0
    if (((p_y) <= (<i64>0)) or ((p_y) > (floordiv_i_(&s.err, s.k_maturity_mth, <i64>12)))):
        return 0.0
    else:
        l_s = s.k_cv_schedule
        if (((p_y) < (b.v_cv_year_first[1 * ix_(&s.err, l_s, 13)])) or ((p_y) > (b.v_cv_year_last[1 * ix_(&s.err, l_s, 13)]))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 5
            return 0
        else:
            return ((((s.k_sum_assured) / (1000.0))) * (b.v_cv_array[1 * ix_(&s.err, l_s, 13) + 1 * 13 * ix_(&s.err, p_y, 56)]))

cdef inline double call_keyed_nsp(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_s = 0
    l_s = s.k_nsp_schedule
    if (((p_y) < (b.v_nsp_age_first[1 * ix_(&s.err, l_s, 3)])) or ((p_y) > (b.v_nsp_age_last[1 * ix_(&s.err, l_s, 3)]))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 6
        return 0
    else:
        return b.v_nsp_array[1 * ix_(&s.err, l_s, 3) + 1 * 3 * ix_(&s.err, p_y, 101)]

cdef inline void initialize(Book *b, i64 nd, State *s, i64 horizon) noexcept nogil:
    s.err = 0
    s.cell_error = 0
    s.ready_proj_len = False
    s.ready_np_guar = False
    s.ready_premium_rate = False
    s.k_cv_schedule = constant_cv_schedule(b, nd, s, 0)
    s.k_point_id = constant_point_id(b, nd, s, 0)
    s.k_age_at_entry = constant_age_at_entry(b, nd, s, 0)
    s.k_maturity_mth = constant_maturity_mth(b, nd, s, 0)
    s.k_policy_count = constant_policy_count(b, nd, s, 0)
    s.k_duration_mth_init = constant_duration_mth_init(b, nd, s, 0)
    s.k_t_entry = constant_t_entry(b, nd, s, 0)
    s.k_premium_period_code = constant_premium_period_code(b, nd, s, 0)
    s.k_policy_term = constant_policy_term(b, nd, s, 0)
    s.k_pols_if_init = constant_pols_if_init(b, nd, s, 0)
    s.k_nsp_schedule = constant_nsp_schedule(b, nd, s, 0)
    s.k_is_par = constant_is_par(b, nd, s, 0)
    s.k_dividend_option_code = constant_dividend_option_code(b, nd, s, 0)
    s.k_prem_cycle = constant_prem_cycle(b, nd, s, 0)
    s.k_term_blend_target = constant_term_blend_target(b, nd, s, 0)
    s.k_sum_assured = constant_sum_assured(b, nd, s, 0)
    s.k_is_blended = constant_is_blended(b, nd, s, 0)
    s.k_modal_factor = constant_modal_factor(b, nd, s, 0)
    s.k_div_accum_init = constant_div_accum_init(b, nd, s, 0)
    s.k_mort_schedule = constant_mort_schedule(b, nd, s, 0)
    s.k_div_prev_anniv_init = constant_div_prev_anniv_init(b, nd, s, 0)
    s.k_loan_bal_init = constant_loan_bal_init(b, nd, s, 0)
    s.k_pua_rider_premium = constant_pua_rider_premium(b, nd, s, 0)
    s.k_pua_face_prev_anniv_init = constant_pua_face_prev_anniv_init(b, nd, s, 0)
    s.k_loan_bal_prev_anniv_init = constant_loan_bal_prev_anniv_init(b, nd, s, 0)
    s.k_pua_face_init = constant_pua_face_init(b, nd, s, 0)
    s.k_prem_cum_init = constant_prem_cum_init(b, nd, s, 0)
    s.k_loan_utilization = constant_loan_utilization(b, nd, s, 0)
    s.k_is_graded = constant_is_graded(b, nd, s, 0)
    s.k_annual_premium = constant_annual_premium(b, nd, s, 0)
    s.length = lazy_constant_proj_len(b, nd, s, 0)
    if not 0 <= s.length <= horizon:
        s.err |= 32


cdef inline void report_boundary(State *s, i64 tick, i64 horizon, double *out) noexcept nogil:
    if 0 <= tick - 0 < s.length:
        out[0 * horizon + tick - 0] += s.v_pols_if
    if 0 <= tick - 0 < s.length:
        out[1 * horizon + tick - 0] += s.v_premiums
    if 0 <= tick - 0 < s.length:
        out[2 * horizon + tick - 0] += s.v_rider_premiums
    if 0 <= tick - 0 < s.length:
        out[3 * horizon + tick - 0] += s.v_expenses
    if 0 <= tick - 0 < s.length:
        out[4 * horizon + tick - 0] += s.v_premium_taxes
    if 0 <= tick - 0 < s.length:
        out[5 * horizon + tick - 0] += s.v_claims_death
    if 0 <= tick - 0 < s.length:
        out[6 * horizon + tick - 0] += s.v_claims_lapse
    if 0 <= tick - 0 < s.length:
        out[7 * horizon + tick - 0] += s.v_claims_maturity
    if 0 <= tick - 0 < s.length:
        out[8 * horizon + tick - 0] += s.v_div_cash_paid
    if 0 <= tick - 0 < s.length:
        out[9 * horizon + tick - 0] += s.v_loan_draws
    if 0 <= tick - 0 < s.length:
        out[10 * horizon + tick - 0] += s.v_net_cf
    if 0 <= tick - 0 < s.length:
        out[11 * horizon + tick - 0] += s.v_liability_cf

cdef inline void decisions_boundary(State *s, i64 tick, i64 horizon, i64 *out) noexcept nogil:
    if 0 <= tick - 0 < s.length:
        out[0 * horizon + tick - 0] = s.v_duration_mth
    if 0 <= tick - 0 < s.length:
        out[1 * horizon + tick - 0] = s.v_is_active
    if 0 <= tick - 0 < s.length:
        out[2 * horizon + tick - 0] = s.v_duration
    if 0 <= tick - 0 < s.length:
        out[3 * horizon + tick - 0] = s.v_age
    if 0 <= tick - 0 < s.length:
        out[4 * horizon + tick - 0] = s.v_is_anniv
    if 0 <= tick - 0 < s.length:
        out[5 * horizon + tick - 0] = s.v_age_anniv
    if 0 <= tick - 0 < s.length:
        out[6 * horizon + tick - 0] = s.v_prem_due
    if 0 <= tick - 0 < s.length:
        out[7 * horizon + tick - 0] = s.v_anniv_mth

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
        s.v_duration = phase_duration(b, nd, s, t)
        t = _mx_loop_c0
        s.v_age = phase_age(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mort_rate_guar = phase_mort_rate_guar(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mort_rate = phase_mort_rate(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mort_rate_mth = phase_mort_rate_mth(b, nd, s, t)
        s.r_mort_rate_mth[t & 1] = s.v_mort_rate_mth
        t = _mx_loop_c0
        s.v_pols_death = phase_pols_death(b, nd, s, t)
        t = _mx_loop_c0
        s.v_lapse_rate = phase_lapse_rate(b, nd, s, t)
        t = _mx_loop_c0
        s.v_lapse_rate_mth = phase_lapse_rate_mth(b, nd, s, t)
        s.r_lapse_rate_mth[t & 1] = s.v_lapse_rate_mth
        t = _mx_loop_c0
        s.v_pols_if_at_BEF_SURR = phase_pols_if_at_BEF_SURR(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_if_at_BEF_MAT = phase_pols_if_at_BEF_MAT(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_maturity = phase_pols_maturity(b, nd, s, t)
        t = _mx_loop_c0
        s.v_is_anniv = phase_is_anniv(b, nd, s, t)
        t = _mx_loop_c0
        s.v_loan_int = phase_loan_int(b, nd, s, t)
        t = _mx_loop_c0
        s.v_div_int = phase_div_int(b, nd, s, t)
        t = _mx_loop_c0
        s.v_cv_pp = phase_cv_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_net_amt_at_risk = phase_net_amt_at_risk(b, nd, s, t)
        t = _mx_loop_c0
        s.v_div_exp = phase_div_exp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_mort_rate_scale = phase_mort_rate_scale(b, nd, s, t)
        t = _mx_loop_c0
        s.v_div_mort = phase_div_mort(b, nd, s, t)
        t = _mx_loop_c0
        s.v_div_base = phase_div_base(b, nd, s, t)
        t = _mx_loop_c0
        s.v_age_anniv = phase_age_anniv(b, nd, s, t)
        t = _mx_loop_c0
        s.v_nsp_mth = phase_nsp_mth(b, nd, s, t)
        t = _mx_loop_c0
        s.v_rider_premium_pp_ann = phase_rider_premium_pp_ann(b, nd, s, t)
        t = _mx_loop_c0
        s.v_div_pua = phase_div_pua(b, nd, s, t)
        t = _mx_loop_c0
        s.v_div_credited = phase_div_credited(b, nd, s, t)
        s.r_div_credited[t & 15] = s.v_div_credited
        t = _mx_loop_c0
        s.v_div_accum = phase_div_accum(b, nd, s, t)
        s.r_div_accum[t & 1] = s.v_div_accum
        t = _mx_loop_c0
        s.v_prem_due = phase_prem_due(b, nd, s, t)
        t = _mx_loop_c0
        s.v_rider_premium_pp = phase_rider_premium_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pua_face_rider = phase_pua_face_rider(b, nd, s, t)
        t = _mx_loop_c0
        s.v_anniv_mth = phase_anniv_mth(b, nd, s, t)
        t = _mx_loop_c0
        s.v_oyt_face = phase_oyt_face(b, nd, s, t)
        t = _mx_loop_c0
        s.v_oyt_cost = phase_oyt_cost(b, nd, s, t)
        t = _mx_loop_c0
        s.v_div_to_pua = phase_div_to_pua(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pua_face_purch = phase_pua_face_purch(b, nd, s, t)
        t = _mx_loop_c0
        s.v_div_prev_anniv = phase_div_prev_anniv(b, nd, s, t)
        t = _mx_loop_c0
        s.v_premium_pp_ann = phase_premium_pp_ann(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pua_face_offset = phase_pua_face_offset(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pua_face = phase_pua_face(b, nd, s, t)
        s.r_pua_face[t & 15] = s.v_pua_face
        t = _mx_loop_c0
        s.v_loan_bal = phase_loan_bal(b, nd, s, t)
        s.r_loan_bal[t & 15] = s.v_loan_bal
        t = _mx_loop_c0
        s.v_claim_pp_MATURITY = phase_claim_pp_MATURITY(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pua_cv = phase_pua_cv(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claim_pp_LAPSE = phase_claim_pp_LAPSE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_lapse = phase_pols_lapse(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_lapse = phase_claims_lapse(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_maturity = phase_claims_maturity(b, nd, s, t)
        t = _mx_loop_c0
        s.v_premium_pp = phase_premium_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_prem_cum = phase_prem_cum(b, nd, s, t)
        s.r_prem_cum[t & 1] = s.v_prem_cum
        t = _mx_loop_c0
        s.v_claim_pp_DEATH = phase_claim_pp_DEATH(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_death = phase_claims_death(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims = phase_claims(b, nd, s, t)
        t = _mx_loop_c0
        s.v_loan_draw = phase_loan_draw(b, nd, s, t)
        t = _mx_loop_c0
        s.v_loan_draws = phase_loan_draws(b, nd, s, t)
        t = _mx_loop_c0
        s.v_rider_premiums = phase_rider_premiums(b, nd, s, t)
        t = _mx_loop_c0
        s.v_premium_net_pp_ann = phase_premium_net_pp_ann(b, nd, s, t)
        t = _mx_loop_c0
        s.v_premium_net_pp = phase_premium_net_pp(b, nd, s, t)
        t = _mx_loop_c0
        s.v_premiums = phase_premiums(b, nd, s, t)
        t = _mx_loop_c0
        s.v_premium_taxes = phase_premium_taxes(b, nd, s, t)
        t = _mx_loop_c0
        s.v_inflation_factor = phase_inflation_factor(b, nd, s, t)
        t = _mx_loop_c0
        s.v_expenses = phase_expenses(b, nd, s, t)
        t = _mx_loop_c0
        s.v_div_cash = phase_div_cash(b, nd, s, t)
        t = _mx_loop_c0
        s.v_div_cash_paid = phase_div_cash_paid(b, nd, s, t)
        t = _mx_loop_c0
        s.v_liability_cf = phase_liability_cf(b, nd, s, t)
        t = _mx_loop_c0
        s.v_net_cf = phase_net_cf(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_if = phase_pols_if(b, nd, s, t)
        report_boundary(s, _mx_loop_c0, horizon, out)
        if decisions != NULL:
            decisions_boundary(s, _mx_loop_c0, horizon, decisions)

ctypedef void (*ProjectionFn)(Book *, State *, i64, i64, double *, i64 *) noexcept nogil
cdef volatile ProjectionFn run_projection = project

QUANTITIES = ('pols_if', 'premiums', 'rider_premiums', 'expenses', 'premium_taxes', 'claims_death', 'claims_lapse', 'claims_maturity', 'div_cash_paid', 'loan_draws', 'net_cf', 'liability_cf')
DECISIONS = ('duration_mth', 'is_active', 'duration', 'age', 'is_anniv', 'age_anniv', 'prem_due', 'anniv_mth')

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
        if self.space.BEF_MAT != 3:
            raise ValueError("Scheduled reference BEF_MAT has changed")
        if self.space.AFT_DECR != 4:
            raise ValueError("Scheduled reference AFT_DECR has changed")
        if self.space.DEATH != 0:
            raise ValueError("Scheduled reference DEATH has changed")
        if self.space.LAPSE != 1:
            raise ValueError("Scheduled reference LAPSE has changed")
        if self.space.MATURITY != 2:
            raise ValueError("Scheduled reference MATURITY has changed")
        if self.space.TO_100 != 0:
            raise ValueError("Scheduled reference TO_100 has changed")
        if self.space.PAY_10 != 1:
            raise ValueError("Scheduled reference PAY_10 has changed")
        if self.space.PAY_20 != 2:
            raise ValueError("Scheduled reference PAY_20 has changed")
        if self.space.TO_65 != 3:
            raise ValueError("Scheduled reference TO_65 has changed")
        if self.space.PUA != 0:
            raise ValueError("Scheduled reference PUA has changed")
        if self.space.CASH != 1:
            raise ValueError("Scheduled reference CASH has changed")
        if self.space.ACCUM != 2:
            raise ValueError("Scheduled reference ACCUM has changed")
        if self.space.REDUCE_PREM != 3:
            raise ValueError("Scheduled reference REDUCE_PREM has changed")
        if self.space.NONE != 4:
            raise ValueError("Scheduled reference NONE has changed")
        if self.space.maturity_age != 100:
            raise ValueError("Scheduled reference maturity_age has changed")
        if self.space.issue_age_min != 0:
            raise ValueError("Scheduled reference issue_age_min has changed")
        if float(self.space.modal_factor_par_sa).hex() != '0x1.07ae147ae147bp-1':
            raise ValueError("Scheduled reference modal_factor_par_sa has changed")
        if float(self.space.modal_factor_par_q).hex() != '0x1.0cf41f212d773p-2':
            raise ValueError("Scheduled reference modal_factor_par_q has changed")
        if float(self.space.modal_factor_par_m).hex() != '0x1.5f926c7eae5bdp-4':
            raise ValueError("Scheduled reference modal_factor_par_m has changed")
        if float(self.space.modal_factor_fe_sa).hex() != '0x1.0a3d70a3d70a4p-1':
            raise ValueError("Scheduled reference modal_factor_fe_sa has changed")
        if float(self.space.modal_factor_fe_q).hex() != '0x1.199999999999ap-2':
            raise ValueError("Scheduled reference modal_factor_fe_q has changed")
        if float(self.space.modal_factor_fe_m).hex() != '0x1.6c8b439581062p-4':
            raise ValueError("Scheduled reference modal_factor_fe_m has changed")
        if float(self.space.int_rate_guar).hex() != '0x1.47ae147ae147bp-5':
            raise ValueError("Scheduled reference int_rate_guar has changed")
        if float(self.space.int_rate_div).hex() != '0x1.eb851eb851eb8p-5':
            raise ValueError("Scheduled reference int_rate_div has changed")
        if float(self.space.int_rate_loan).hex() != '0x1.eb851eb851eb8p-5':
            raise ValueError("Scheduled reference int_rate_loan has changed")
        if float(self.space.ae_scale).hex() != '0x1.6666666666666p-1':
            raise ValueError("Scheduled reference ae_scale has changed")
        if float(self.space.ae_best_est).hex() != '0x1.6666666666666p-1':
            raise ValueError("Scheduled reference ae_best_est has changed")
        if float(self.space.expense_margin).hex() != '0x1.9000000000000p+4':
            raise ValueError("Scheduled reference expense_margin has changed")
        if self.space.div_first_year != 2:
            raise ValueError("Scheduled reference div_first_year has changed")
        if self.space.div_round_digits != 2:
            raise ValueError("Scheduled reference div_round_digits has changed")
        if self.space.pua_div_on != False:
            raise ValueError("Scheduled reference pua_div_on has changed")
        if float(self.space.pua_rider_load).hex() != '0x1.999999999999ap-4':
            raise ValueError("Scheduled reference pua_rider_load has changed")
        if float(self.space.expense_acq_prem_rate).hex() != '0x1.ccccccccccccdp-1':
            raise ValueError("Scheduled reference expense_acq_prem_rate has changed")
        if float(self.space.expense_acq).hex() != '0x1.f400000000000p+7':
            raise ValueError("Scheduled reference expense_acq has changed")
        if float(self.space.expense_maint).hex() != '0x1.e000000000000p+5':
            raise ValueError("Scheduled reference expense_maint has changed")
        if float(self.space.inflation_rate).hex() != '0x1.47ae147ae147bp-6':
            raise ValueError("Scheduled reference inflation_rate has changed")
        if float(self.space.premium_tax_rate).hex() != '0x1.47ae147ae147bp-6':
            raise ValueError("Scheduled reference premium_tax_rate has changed")
        if float(self.space.fe_policy_fee).hex() != '0x1.2000000000000p+5':
            raise ValueError("Scheduled reference fe_policy_fee has changed")
        if self.space.fe_graded_years != 2:
            raise ValueError("Scheduled reference fe_graded_years has changed")
        if float(self.space.fe_graded_factor).hex() != '0x1.199999999999ap+0':
            raise ValueError("Scheduled reference fe_graded_factor has changed")
        if float(self.space.fe_accid_share).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference fe_accid_share has changed")
        if self.space.dyn_lapse_on != False:
            raise ValueError("Scheduled reference dyn_lapse_on has changed")
        if float(self.space.competitor_rate).hex() != '0x1.eb851eb851eb8p-5':
            raise ValueError("Scheduled reference competitor_rate has changed")
        if self.space.prem_offset_on != False:
            raise ValueError("Scheduled reference prem_offset_on has changed")
        if float(self.space.prem_offset_share).hex() != '0x1.0000000000000p-1':
            raise ValueError("Scheduled reference prem_offset_share has changed")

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
        array = np.require(self.data.annual_premium(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for annual_premium")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_annual_premium = <const double *>&storage[0]
        array = np.require(self.data.cv_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (13, 56):
            raise ValueError("Invalid table shape for cv_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cv_array = <const double *>&storage[0]
        array = np.require(self.data.cv_schedule(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for cv_schedule")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cv_schedule = <const i64 *>&storage[0]
        array = np.require(self.data.cv_year_first(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (13,):
            raise ValueError("Invalid table shape for cv_year_first")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cv_year_first = <const i64 *>&storage[0]
        array = np.require(self.data.cv_year_last(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (13,):
            raise ValueError("Invalid table shape for cv_year_last")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cv_year_last = <const i64 *>&storage[0]
        array = np.require(self.data.div_accum_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for div_accum_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_div_accum_init = <const double *>&storage[0]
        array = np.require(self.data.div_prev_anniv_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for div_prev_anniv_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_div_prev_anniv_init = <const double *>&storage[0]
        array = np.require(self.data.dividend_option_code(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for dividend_option_code")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_dividend_option_code = <const i64 *>&storage[0]
        array = np.require(self.data.duration_mth(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for duration_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_duration_mth = <const i64 *>&storage[0]
        array = np.require(self.data.face_amount(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for face_amount")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_face_amount = <const double *>&storage[0]
        array = np.require(self.data.has_np_guar(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for has_np_guar")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_has_np_guar = <const i64 *>&storage[0]
        array = np.require(self.data.has_premium_rate(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for has_premium_rate")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_has_premium_rate = <const i64 *>&storage[0]
        array = np.require(self.data.is_graded(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_graded")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_graded = <const i64 *>&storage[0]
        array = np.require(self.data.is_par(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_par")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_par = <const i64 *>&storage[0]
        array = np.require(self.data.issue_age(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for issue_age")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_issue_age = <const i64 *>&storage[0]
        array = np.require(self.data.loan_bal_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for loan_bal_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_loan_bal_init = <const double *>&storage[0]
        array = np.require(self.data.loan_bal_prev_anniv_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for loan_bal_prev_anniv_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_loan_bal_prev_anniv_init = <const double *>&storage[0]
        array = np.require(self.data.loan_utilization(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for loan_utilization")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_loan_utilization = <const double *>&storage[0]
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
        array = np.require(self.data.mort_schedule(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for mort_schedule")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_schedule = <const i64 *>&storage[0]
        array = np.require(self.data.mort_table_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3, 101):
            raise ValueError("Invalid table shape for mort_table_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_table_array = <const double *>&storage[0]
        array = np.require(self.data.np_guar_per_1000(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for np_guar_per_1000")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_np_guar_per_1000 = <const double *>&storage[0]
        array = np.require(self.data.nsp_age_first(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3,):
            raise ValueError("Invalid table shape for nsp_age_first")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_nsp_age_first = <const i64 *>&storage[0]
        array = np.require(self.data.nsp_age_last(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3,):
            raise ValueError("Invalid table shape for nsp_age_last")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_nsp_age_last = <const i64 *>&storage[0]
        array = np.require(self.data.nsp_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3, 101):
            raise ValueError("Invalid table shape for nsp_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_nsp_array = <const double *>&storage[0]
        array = np.require(self.data.nsp_schedule(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for nsp_schedule")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_nsp_schedule = <const i64 *>&storage[0]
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
        array = np.require(self.data.prem_cum_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for prem_cum_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_prem_cum_init = <const double *>&storage[0]
        array = np.require(self.data.prem_cycle(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for prem_cycle")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_prem_cycle = <const i64 *>&storage[0]
        array = np.require(self.data.premium_period_code(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for premium_period_code")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium_period_code = <const i64 *>&storage[0]
        array = np.require(self.data.premium_rate_per_1000(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for premium_rate_per_1000")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium_rate_per_1000 = <const double *>&storage[0]
        array = np.require(self.data.pua_face_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for pua_face_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_pua_face_init = <const double *>&storage[0]
        array = np.require(self.data.pua_face_prev_anniv_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for pua_face_prev_anniv_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_pua_face_prev_anniv_init = <const double *>&storage[0]
        array = np.require(self.data.pua_rider_premium(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for pua_rider_premium")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_pua_rider_premium = <const double *>&storage[0]
        array = np.require(self.data.term_blend_target(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for term_blend_target")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_term_blend_target = <const double *>&storage[0]
        self.ready = True

    def totals(self, i64 count):
        cdef State state
        cdef i64 item
        self.check_ready()
        if count < 0:
            raise ValueError("Negative policy count")
        out = np.zeros((12, 663), dtype=np.float64)
        cdef double[:, ::1] view = out
        for item in range(count):
            run_projection(&self.book, &state, item % self.book.nrows, 663, &view[0, 0], NULL)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        return out

    def shipped(self, bint include_decisions=False):
        cdef State state
        cdef i64 item
        cdef i64 *trace = NULL
        cdef i64[:, :, ::1] discrete
        self.check_ready()
        out = np.zeros((self.book.nrows, 12, 663), dtype=np.float64)
        cdef double[:, :, ::1] view = out
        if include_decisions:
            decisions = np.zeros((self.book.nrows, 8, 663), dtype=np.int64)
            discrete = decisions
        for item in range(self.book.nrows):
            if include_decisions and 8:
                trace = &discrete[item, 0, 0]
            run_projection(&self.book, &state, item, 663, &view[item, 0, 0], trace)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        if include_decisions:
            return out, decisions
        return out
