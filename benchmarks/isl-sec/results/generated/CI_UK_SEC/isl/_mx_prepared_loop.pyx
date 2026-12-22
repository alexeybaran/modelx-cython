# cython: language_level=3, cdivision=True, boundscheck=False, wraparound=False
# distutils: language = c++
import numpy as np
from CI_UK_SEC_nomx_cy._mx_classes cimport _c_Projection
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
    const i64 * v_children_cover
    const double * v_ci_sel_factor_init
    const i64 * v_ci_sel_latched_init
    const i64 * v_duration_mth
    const double * v_i_ci_array
    const double * v_idx_factor_init
    const double * v_idx_prem_factor_init
    const i64 * v_indexation
    const i64 * v_is_accelerated
    const i64 * v_is_joint
    const i64 * v_is_reviewable
    const i64 * v_joint_age
    const i64 * v_joint_rate_group
    i64 v_lapse_last_year
    const double * v_lapse_table_array
    const i64 * v_point_id
    const double * v_policy_count
    const i64 * v_policy_term
    const double * v_premium_mth
    const double * v_q_d_array
    i64 v_rate_age_first
    i64 v_rate_age_last
    const i64 * v_rate_group
    const double * v_review_prem_factor_init
    const double * v_review_prem_shock_init
    const double * v_sum_assured

from libc.math cimport erf, exp, log, sqrt

cdef struct State:
    i64 length, err, cell_error
    double k_idx_factor_init
    i64 k_duration_mth_init
    i64 k_t_entry
    double k_policy_count
    double k_pols_if_init
    double k_review_prem_shock_init
    i64 k_policy_term
    i64 k_expiry_mth
    bint k_is_reviewable
    i64 k_ci_sel_latched_init
    double k_review_prem_factor_init
    bint k_is_joint
    i64 k_proj_len
    bint ready_proj_len
    bint k_children_cover
    double k_child_rate_mth
    bint k_is_accelerated
    double k_premium_mth_pp
    double k_idx_prem_factor_init
    bint k_indexation
    double k_ci_sel_factor_init
    double k_idx_increase
    double k_sum_assured
    i64 v_duration_mth
    bint v_is_active
    double v_pols_if_at_BEF_NB
    double r_pols_if_at_BEF_NB[2]
    double v_pols_new_biz
    double r_pols_new_biz[2]
    double v_pols_if_at_BEF_DECR
    double v_pols_if
    double v_claims_MAIN
    double v_claims_CHILD
    double v_premiums
    double v_claims_LAPSE
    double v_claims_AP
    double v_claims_ALL
    double v_claim_expenses
    double v_expenses
    double v_net_cf
    i64 v_duration
    i64 v_reviews_passed
    double v_review_prem_change
    bint v_review_shock_active
    i64 v_policy_year
    double v_lapse_rate_base
    double v_lapse_rate
    double v_lapse_rate_mth
    double r_lapse_rate_mth[2]
    i64 time_claim_rate_life_2
    double value_claim_rate_life_2
    i64 time_ci_rate_base_1
    double value_ci_rate_base_1
    i64 time_idx_prem_factor
    double value_idx_prem_factor
    i64 time_ci_rate_1
    double value_ci_rate_1
    i64 time_ci_rate_2
    double value_ci_rate_2
    i64 time_review_prem_factor
    double value_review_prem_factor
    i64 time_idx_factor
    double value_idx_factor
    i64 time_age_2
    i64 value_age_2
    i64 time_age_1
    i64 value_age_1
    i64 time_mort_rate_2
    double value_mort_rate_2
    i64 time_benefit_pp_CHILD
    double value_benefit_pp_CHILD
    i64 time_benefit_pp_MAIN
    double value_benefit_pp_MAIN
    i64 time_benefit_pp_AP
    double value_benefit_pp_AP
    i64 time_ci_rate_base_2
    double value_ci_rate_base_2
    i64 time_premium_pp
    double value_premium_pp
    i64 time_mort_rate_1
    double value_mort_rate_1
    i64 time_ci_trend_factor
    double value_ci_trend_factor
    i64 time_inflation_factor
    double value_inflation_factor
    i64 time_claim_rate_paid_mth
    double value_claim_rate_paid_mth
    i64 time_claim_rate
    double value_claim_rate
    i64 time_claim_rate_mth
    double value_claim_rate_mth
    i64 time_claim_rate_paid
    double value_claim_rate_paid
    i64 time_claim_rate_life_1
    double value_claim_rate_life_1
    i64 time_ap_rate
    double value_ap_rate
    i64 time_ap_rate_mth
    double value_ap_rate_mth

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
cdef inline double constant_idx_factor_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_idx_factor_init[nd]

cdef inline i64 constant_duration_mth_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_duration_mth[nd]

cdef inline i64 constant_t_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_i(<i64>0, (<i64>(0 - <u64>(s.k_duration_mth_init))))

cdef inline double constant_policy_count(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_count[nd]

cdef inline double constant_pols_if_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.k_duration_mth_init) > (<i64>0)) else 0.0)

cdef inline double constant_review_prem_shock_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_review_prem_shock_init[nd]

cdef inline i64 constant_policy_term(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_term[nd]

cdef inline i64 constant_expiry_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(<i64>12) * <u64>(s.k_policy_term)))

cdef inline bint constant_is_reviewable(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_reviewable[nd]) != (<i64>0))

cdef inline i64 constant_ci_sel_latched_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_ci_sel_latched_init[nd]

cdef inline double constant_review_prem_factor_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_review_prem_factor_init[nd]

cdef inline bint constant_is_joint(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_joint[nd]) != (<i64>0))

cdef inline i64 constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_life = 0
    cdef i64 l_n = 0
    cdef double l_once = 0
    l_n = (<i64>(<u64>(s.k_expiry_mth) - <u64>(s.k_duration_mth_init)))
    if ((l_n) <= (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if (not (((mod_i_(&s.err, <i64>5, <i64>1)) == (<i64>0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if (not (((mod_i_(&s.err, <i64>50, <i64>1)) == (<i64>0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if (not (((mod_i_(&s.err, <i64>18, <i64>1)) == (<i64>0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if (not (((mod_i_(&s.err, <i64>64, <i64>1)) == (<i64>0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if (not (((mod_i_(&s.err, <i64>75, <i64>1)) == (<i64>0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if ((s.k_policy_term) < (<i64>5)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if ((s.k_policy_term) > (<i64>50)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    for l_life in range(<i64>1, (<i64>3 if s.k_is_joint else <i64>2), 1):
        if ((call_keyed_age_at_entry(b, nd, s, t, l_life)) < (<i64>18)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 1
            return 0
        if ((call_keyed_age_at_entry(b, nd, s, t, l_life)) > (<i64>64)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 1
            return 0
        if (((<i64>(<u64>(call_keyed_age_at_entry(b, nd, s, t, l_life)) + <u64>(s.k_policy_term)))) > (<i64>75)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 1
            return 0
    if s.k_is_reviewable:
        if (not (((mod_i_(&s.err, <i64>60, <i64>1)) == (<i64>0)))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 1
            return 0
        l_d = s.k_duration_mth_init
        if (((<i64>0) < (l_d)) and ((l_d) <= (<i64>60))):
            if ((s.k_review_prem_factor_init) != (1.0)):
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 1
                return 0
            if ((s.k_ci_sel_latched_init) != (<i64>0)):
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 1
                return 0
            if ((s.k_review_prem_shock_init) != (0.0)):
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 1
                return 0
        if (((<i64>60) < (l_d)) and ((l_d) <= (<i64>120))):
            l_once = ((1.0) + (s.k_review_prem_shock_init))
            if (not (((fabs(((s.k_review_prem_factor_init) - (l_once)))) <= (((1e-12) * (fabs(l_once))))))):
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

cdef inline bint constant_children_cover(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_children_cover[nd]) != (<i64>0))

cdef inline double constant_child_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.k_children_cover)):
        return 0.0
    return 3.3333333333333335e-05

cdef inline bint constant_is_accelerated(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_accelerated[nd]) != (<i64>0))

cdef inline double constant_premium_mth_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_premium_mth[nd]

cdef inline double constant_idx_prem_factor_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_idx_prem_factor_init[nd]

cdef inline bint constant_indexation(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_indexation[nd]) != (<i64>0))

cdef inline double constant_ci_sel_factor_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_ci_sel_factor_init[nd]

cdef inline double constant_idx_increase(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return min_d(max_d(0.03, 0.0), 0.1)

cdef inline double constant_sum_assured(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_sum_assured[nd]

cdef inline i64 phase_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline bint phase_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (s.v_duration_mth)) and ((s.v_duration_mth) < (s.k_expiry_mth)))

cdef inline double phase_pols_if_at_BEF_NB(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return s.k_pols_if_init
    return ((((((h_pols_if_at_BEF_NB(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (h_pols_new_biz(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))) * (((1.0) - (call_pure_claim_rate_mth(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))) * (((1.0) - (h_lapse_rate_mth(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))))))

cdef inline double phase_pols_new_biz(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.v_duration_mth) == (<i64>0)) else 0.0)

cdef inline double phase_pols_if_at_BEF_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_pols_if_at_BEF_NB) + (s.v_pols_new_biz))

cdef inline double phase_pols_if(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return s.v_pols_if_at_BEF_DECR

cdef inline double phase_claims_MAIN(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return ((((cached_benefit_pp_MAIN(b, nd, s, t)) * (cached_claim_rate_paid_mth(b, nd, s, t)))) * (s.v_pols_if))

cdef inline double phase_claims_CHILD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return ((((cached_benefit_pp_CHILD(b, nd, s, t)) * (s.k_child_rate_mth))) * (s.v_pols_if))

cdef inline double phase_premiums(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((cached_premium_pp(b, nd, s, t)) * (s.v_pols_if))

cdef inline double phase_claims_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return 0.0

cdef inline double phase_claims_AP(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return ((((cached_benefit_pp_AP(b, nd, s, t)) * (cached_ap_rate_mth(b, nd, s, t)))) * (s.v_pols_if))

cdef inline double phase_claims_ALL(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_c = 0
    cdef double l_f = 0
    cdef double l_s = 0
    cdef double l_x = 0
    l_f = ((0.0) + (s.v_claims_MAIN))
    l_c = 0.0
    l_x = s.v_claims_AP
    l_s = ((l_f) + (l_x))
    if ((fabs(l_f)) >= (fabs(l_x))):
        l_c = ((l_c) + (((((l_f) - (l_s))) + (l_x))))
    else:
        l_c = ((l_c) + (((((l_x) - (l_s))) + (l_f))))
    l_f = l_s
    l_x = s.v_claims_CHILD
    l_s = ((l_f) + (l_x))
    if ((fabs(l_f)) >= (fabs(l_x))):
        l_c = ((l_c) + (((((l_f) - (l_s))) + (l_x))))
    else:
        l_c = ((l_c) + (((((l_x) - (l_s))) + (l_f))))
    l_f = l_s
    l_x = s.v_claims_LAPSE
    l_s = ((l_f) + (l_x))
    if ((fabs(l_f)) >= (fabs(l_x))):
        l_c = ((l_c) + (((((l_f) - (l_s))) + (l_x))))
    else:
        l_c = ((l_c) + (((((l_x) - (l_s))) + (l_f))))
    l_f = l_s
    if (((l_c) != (0.0)) and ((fabs(l_c)) <= (1.7976931348623157e+308))):
        l_f = ((l_f) + (l_c))
    return l_f

cdef inline double phase_claim_expenses(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return ((((250.0) * (cached_claim_rate_mth(b, nd, s, t)))) * (s.v_pols_if))

cdef inline double phase_expenses(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((200.0) * (s.v_pols_new_biz))) + (((((2.5) * (cached_inflation_factor(b, nd, s, t)))) * (s.v_pols_if))))

cdef inline double phase_net_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((((s.v_premiums) - (s.v_claims_ALL))) - (s.v_claim_expenses))) - (s.v_expenses))

cdef inline i64 phase_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, s.v_duration_mth, <i64>12)

cdef inline i64 phase_reviews_passed(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return <i64>0
    if (not (s.k_is_reviewable)):
        return <i64>0
    return floordiv_i_(&s.err, s.v_duration_mth, <i64>60)

cdef inline double phase_review_prem_change(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_made = 0
    if ((not (s.v_is_active)) or ((s.v_reviews_passed) < (<i64>1))):
        return 0.0
    l_made = floordiv_i_(&s.err, max_i((<i64>(<u64>(s.k_duration_mth_init) - <u64>(<i64>1))), <i64>0), <i64>60)
    if ((s.v_reviews_passed) == (l_made)):
        return s.k_review_prem_shock_init
    return 0.0

cdef inline bint phase_review_shock_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.v_is_active)) or ((s.v_reviews_passed) < (<i64>1))):
        return False
    if ((mod_i_(&s.err, s.v_duration_mth, <i64>60)) >= (<i64>12)):
        return False
    if ((s.v_review_prem_change) <= (0.05)):
        return False
    return True

cdef inline i64 phase_policy_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.v_duration) + <u64>(<i64>1)))

cdef inline double phase_lapse_rate_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_y = 0
    if (not (s.v_is_active)):
        return 0.0
    l_y = min_i(s.v_policy_year, b.v_lapse_last_year)
    return b.v_lapse_table_array[1 * ix_(&s.err, l_y, 7)]

cdef inline double phase_lapse_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_shock = 0
    cdef double l_w = 0
    l_w = s.v_lapse_rate_base
    if (not (s.v_review_shock_active)):
        return l_w
    l_shock = ((l_w) + (((2.0) * (max_d(0.0, ((s.v_review_prem_change) - (0.05)))))))
    return min_d(0.3, l_shock)

cdef inline double phase_lapse_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (s.v_lapse_rate)), 0.08333333333333333)))

cdef inline double call_pure_claim_rate_life_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return min_d(((cached_ci_rate_2(b, nd, s, t)) + (((cached_mort_rate_2(b, nd, s, t)) * (0.9)))), 1.0)

cdef inline double cached_claim_rate_life_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_claim_rate_life_2 != t:
        s.value_claim_rate_life_2 = call_pure_claim_rate_life_2(b, nd, s, t)
        s.time_claim_rate_life_2 = t
    return s.value_claim_rate_life_2

cdef inline i64 call_pure_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline bint call_pure_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (call_pure_duration_mth(b, nd, s, t))) and ((call_pure_duration_mth(b, nd, s, t)) < (s.k_expiry_mth)))

cdef inline double call_pure_ci_rate_base_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_a = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    l_a = cached_age_1(b, nd, s, t)
    if (((l_a) < (b.v_rate_age_first)) or ((l_a) > (b.v_rate_age_last))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 2
        return 0
    return b.v_i_ci_array[1 * ix_(&s.err, call_keyed_rate_group(b, nd, s, t, <i64>1), 4) + 1 * 4 * ix_(&s.err, l_a, 75)]

cdef inline double cached_ci_rate_base_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_ci_rate_base_1 != t:
        s.value_ci_rate_base_1 = call_pure_ci_rate_base_1(b, nd, s, t)
        s.time_ci_rate_base_1 = t
    return s.value_ci_rate_base_1

cdef inline i64 call_pure_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, call_pure_duration_mth(b, nd, s, t), <i64>12)

cdef inline double call_pure_idx_prem_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_factor = 0
    cdef i64 l_n = 0
    cdef double l_step = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    if (not (s.k_indexation)):
        return 1.0
    l_step = min_d(((1.5) * (s.k_idx_increase)), 0.15)
    l_base = ((1.0) + (l_step))
    l_n = (<i64>(<u64>(call_pure_duration(b, nd, s, t)) - <u64>(floordiv_i_(&s.err, max_i((<i64>(<u64>(s.k_duration_mth_init) - <u64>(<i64>1))), <i64>0), <i64>12))))
    l_factor = pow_d_(&s.err, l_base, (<double>(l_n)))
    if (((((l_factor) - (l_factor))) != (0.0)) and ((((l_base) - (l_base))) == (0.0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 3
        return 0
    return ((s.k_idx_prem_factor_init) * (l_factor))

cdef inline double cached_idx_prem_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_idx_prem_factor != t:
        s.value_idx_prem_factor = call_pure_idx_prem_factor(b, nd, s, t)
        s.time_idx_prem_factor = t
    return s.value_idx_prem_factor

cdef inline i64 call_pure_reviews_passed(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (call_pure_is_active(b, nd, s, t))):
        return <i64>0
    if (not (s.k_is_reviewable)):
        return <i64>0
    return floordiv_i_(&s.err, call_pure_duration_mth(b, nd, s, t), <i64>60)

cdef inline double call_pure_ci_sel_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_made = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    if (not (s.k_is_reviewable)):
        return 1.0
    if ((s.k_ci_sel_latched_init) == (<i64>1)):
        return s.k_ci_sel_factor_init
    l_made = floordiv_i_(&s.err, max_i((<i64>(<u64>(s.k_duration_mth_init) - <u64>(<i64>1))), <i64>0), <i64>60)
    if ((call_pure_reviews_passed(b, nd, s, t)) <= (l_made)):
        return 1.0
    return 1.0

cdef inline double call_pure_ci_rate_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return min_d(((((cached_ci_rate_base_1(b, nd, s, t)) * (cached_ci_trend_factor(b, nd, s, t)))) * (call_pure_ci_sel_factor(b, nd, s, t))), 1.0)

cdef inline double cached_ci_rate_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_ci_rate_1 != t:
        s.value_ci_rate_1 = call_pure_ci_rate_1(b, nd, s, t)
        s.time_ci_rate_1 = t
    return s.value_ci_rate_1

cdef inline double call_pure_ci_rate_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return min_d(((((cached_ci_rate_base_2(b, nd, s, t)) * (cached_ci_trend_factor(b, nd, s, t)))) * (call_pure_ci_sel_factor(b, nd, s, t))), 1.0)

cdef inline double cached_ci_rate_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_ci_rate_2 != t:
        s.value_ci_rate_2 = call_pure_ci_rate_2(b, nd, s, t)
        s.time_ci_rate_2 = t
    return s.value_ci_rate_2

cdef inline double call_pure_review_prem_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_factor = 0
    cdef i64 l_made = 0
    cdef i64 l_n = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    if (not (s.k_is_reviewable)):
        return 1.0
    l_base = 1.0
    l_made = floordiv_i_(&s.err, max_i((<i64>(<u64>(s.k_duration_mth_init) - <u64>(<i64>1))), <i64>0), <i64>60)
    l_n = (<i64>(<u64>(call_pure_reviews_passed(b, nd, s, t)) - <u64>(l_made)))
    l_factor = pow_d_(&s.err, l_base, (<double>(l_n)))
    if (((((l_factor) - (l_factor))) != (0.0)) and ((((l_base) - (l_base))) == (0.0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 4
        return 0
    return ((s.k_review_prem_factor_init) * (l_factor))

cdef inline double cached_review_prem_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_review_prem_factor != t:
        s.value_review_prem_factor = call_pure_review_prem_factor(b, nd, s, t)
        s.time_review_prem_factor = t
    return s.value_review_prem_factor

cdef inline double call_pure_idx_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_factor = 0
    cdef i64 l_n = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    if (not (s.k_indexation)):
        return 1.0
    l_base = ((1.0) + (s.k_idx_increase))
    l_n = (<i64>(<u64>(call_pure_duration(b, nd, s, t)) - <u64>(floordiv_i_(&s.err, max_i((<i64>(<u64>(s.k_duration_mth_init) - <u64>(<i64>1))), <i64>0), <i64>12))))
    l_factor = pow_d_(&s.err, l_base, (<double>(l_n)))
    if (((((l_factor) - (l_factor))) != (0.0)) and ((((l_base) - (l_base))) == (0.0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 5
        return 0
    return ((s.k_idx_factor_init) * (l_factor))

cdef inline double cached_idx_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_idx_factor != t:
        s.value_idx_factor = call_pure_idx_factor(b, nd, s, t)
        s.time_idx_factor = t
    return s.value_idx_factor

cdef inline i64 call_pure_age_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(call_keyed_age_at_entry(b, nd, s, t, <i64>2)) + <u64>(call_pure_duration(b, nd, s, t))))

cdef inline i64 cached_age_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_age_2 != t:
        s.value_age_2 = call_pure_age_2(b, nd, s, t)
        s.time_age_2 = t
    return s.value_age_2

cdef inline i64 call_pure_age_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(call_keyed_age_at_entry(b, nd, s, t, <i64>1)) + <u64>(call_pure_duration(b, nd, s, t))))

cdef inline i64 cached_age_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_age_1 != t:
        s.value_age_1 = call_pure_age_1(b, nd, s, t)
        s.time_age_1 = t
    return s.value_age_1

cdef inline double call_pure_mort_rate_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_a = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    l_a = cached_age_2(b, nd, s, t)
    if (((l_a) < (b.v_rate_age_first)) or ((l_a) > (b.v_rate_age_last))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 6
        return 0
    return b.v_q_d_array[1 * ix_(&s.err, call_keyed_rate_group(b, nd, s, t, <i64>2), 4) + 1 * 4 * ix_(&s.err, l_a, 75)]

cdef inline double cached_mort_rate_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_2 != t:
        s.value_mort_rate_2 = call_pure_mort_rate_2(b, nd, s, t)
        s.time_mort_rate_2 = t
    return s.value_mort_rate_2

cdef inline double call_pure_benefit_pp_CHILD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((not (s.k_children_cover)) or (not (call_pure_is_active(b, nd, s, t)))):
        return 0.0
    return min_d(((0.5) * (cached_benefit_pp_MAIN(b, nd, s, t))), 25000.0)

cdef inline double cached_benefit_pp_CHILD(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_benefit_pp_CHILD != t:
        s.value_benefit_pp_CHILD = call_pure_benefit_pp_CHILD(b, nd, s, t)
        s.time_benefit_pp_CHILD = t
    return s.value_benefit_pp_CHILD

cdef inline double call_pure_benefit_pp_MAIN(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((s.k_sum_assured) * (cached_idx_factor(b, nd, s, t))) if call_pure_is_active(b, nd, s, t) else 0.0)

cdef inline double cached_benefit_pp_MAIN(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_benefit_pp_MAIN != t:
        s.value_benefit_pp_MAIN = call_pure_benefit_pp_MAIN(b, nd, s, t)
        s.time_benefit_pp_MAIN = t
    return s.value_benefit_pp_MAIN

cdef inline double call_pure_benefit_pp_AP(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    return min_d(((0.25) * (cached_benefit_pp_MAIN(b, nd, s, t))), 25000.0)

cdef inline double cached_benefit_pp_AP(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_benefit_pp_AP != t:
        s.value_benefit_pp_AP = call_pure_benefit_pp_AP(b, nd, s, t)
        s.time_benefit_pp_AP = t
    return s.value_benefit_pp_AP

cdef inline double call_pure_ci_rate_base_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_a = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    l_a = cached_age_2(b, nd, s, t)
    if (((l_a) < (b.v_rate_age_first)) or ((l_a) > (b.v_rate_age_last))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 7
        return 0
    return b.v_i_ci_array[1 * ix_(&s.err, call_keyed_rate_group(b, nd, s, t, <i64>2), 4) + 1 * 4 * ix_(&s.err, l_a, 75)]

cdef inline double cached_ci_rate_base_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_ci_rate_base_2 != t:
        s.value_ci_rate_base_2 = call_pure_ci_rate_base_2(b, nd, s, t)
        s.time_ci_rate_base_2 = t
    return s.value_ci_rate_base_2

cdef inline double call_pure_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_p = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    l_p = ((s.k_premium_mth_pp) * (cached_idx_prem_factor(b, nd, s, t)))
    return ((l_p) * (cached_review_prem_factor(b, nd, s, t)))

cdef inline double cached_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_premium_pp != t:
        s.value_premium_pp = call_pure_premium_pp(b, nd, s, t)
        s.time_premium_pp = t
    return s.value_premium_pp

cdef inline double call_pure_mort_rate_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_a = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    l_a = cached_age_1(b, nd, s, t)
    if (((l_a) < (b.v_rate_age_first)) or ((l_a) > (b.v_rate_age_last))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 8
        return 0
    return b.v_q_d_array[1 * ix_(&s.err, call_keyed_rate_group(b, nd, s, t, <i64>1), 4) + 1 * 4 * ix_(&s.err, l_a, 75)]

cdef inline double cached_mort_rate_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_1 != t:
        s.value_mort_rate_1 = call_pure_mort_rate_1(b, nd, s, t)
        s.time_mort_rate_1 = t
    return s.value_mort_rate_1

cdef inline double call_pure_ci_trend_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_factor = 0
    cdef i64 l_n = 0
    l_base = 1.0
    l_n = floordiv_i_(&s.err, t, <i64>12)
    l_factor = pow_d_(&s.err, l_base, (<double>(l_n)))
    if (((((l_factor) - (l_factor))) != (0.0)) and ((((l_base) - (l_base))) == (0.0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 9
        return 0
    return l_factor

cdef inline double cached_ci_trend_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_ci_trend_factor != t:
        s.value_ci_trend_factor = call_pure_ci_trend_factor(b, nd, s, t)
        s.time_ci_trend_factor = t
    return s.value_ci_trend_factor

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
            s.cell_error = 10
        return 0
    return l_factor

cdef inline double cached_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_inflation_factor != t:
        s.value_inflation_factor = call_pure_inflation_factor(b, nd, s, t)
        s.time_inflation_factor = t
    return s.value_inflation_factor

cdef inline double call_pure_claim_rate_paid_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (cached_claim_rate_paid(b, nd, s, t))), 0.08333333333333333)))

cdef inline double cached_claim_rate_paid_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_claim_rate_paid_mth != t:
        s.value_claim_rate_paid_mth = call_pure_claim_rate_paid_mth(b, nd, s, t)
        s.time_claim_rate_paid_mth = t
    return s.value_claim_rate_paid_mth

cdef inline double call_pure_claim_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_q1 = 0
    cdef double l_q2 = 0
    l_q1 = cached_claim_rate_life_1(b, nd, s, t)
    if (not (s.k_is_joint)):
        return min_d(l_q1, 1.0)
    l_q2 = cached_claim_rate_life_2(b, nd, s, t)
    return min_d(((1.0) - (((((1.0) - (l_q1))) * (((1.0) - (l_q2)))))), 1.0)

cdef inline double cached_claim_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_claim_rate != t:
        s.value_claim_rate = call_pure_claim_rate(b, nd, s, t)
        s.time_claim_rate = t
    return s.value_claim_rate

cdef inline double call_pure_claim_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (cached_claim_rate(b, nd, s, t))), 0.08333333333333333)))

cdef inline double cached_claim_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_claim_rate_mth != t:
        s.value_claim_rate_mth = call_pure_claim_rate_mth(b, nd, s, t)
        s.time_claim_rate_mth = t
    return s.value_claim_rate_mth

cdef inline double call_pure_claim_rate_paid(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.k_is_accelerated:
        return cached_claim_rate(b, nd, s, t)
    return min_d(((cached_ci_rate_1(b, nd, s, t)) * (0.97)), 1.0)

cdef inline double cached_claim_rate_paid(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_claim_rate_paid != t:
        s.value_claim_rate_paid = call_pure_claim_rate_paid(b, nd, s, t)
        s.time_claim_rate_paid = t
    return s.value_claim_rate_paid

cdef inline double call_pure_claim_rate_life_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return min_d(((cached_ci_rate_1(b, nd, s, t)) + (((cached_mort_rate_1(b, nd, s, t)) * (0.9)))), 1.0)

cdef inline double cached_claim_rate_life_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_claim_rate_life_1 != t:
        s.value_claim_rate_life_1 = call_pure_claim_rate_life_1(b, nd, s, t)
        s.time_claim_rate_life_1 = t
    return s.value_claim_rate_life_1

cdef inline double call_pure_ap_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((0.15) * (cached_ci_rate_1(b, nd, s, t)))

cdef inline double cached_ap_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_ap_rate != t:
        s.value_ap_rate = call_pure_ap_rate(b, nd, s, t)
        s.time_ap_rate = t
    return s.value_ap_rate

cdef inline double call_pure_ap_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((cached_ap_rate(b, nd, s, t)) / (12.0))

cdef inline double cached_ap_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_ap_rate_mth != t:
        s.value_ap_rate_mth = call_pure_ap_rate_mth(b, nd, s, t)
        s.time_ap_rate_mth = t
    return s.value_ap_rate_mth

cdef inline i64 call_keyed_age_at_entry(Book *b, i64 nd, State *s, i64 t, i64 p_life) noexcept nogil:
    if ((p_life) == (<i64>1)):
        return b.v_age_at_entry[nd]
    if (((p_life) == (<i64>2)) and s.k_is_joint):
        return b.v_joint_age[nd]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 11
    return 0

cdef inline i64 call_keyed_rate_group(Book *b, i64 nd, State *s, i64 t, i64 p_life) noexcept nogil:
    if ((p_life) == (<i64>1)):
        return b.v_rate_group[nd]
    if (((p_life) == (<i64>2)) and s.k_is_joint):
        return b.v_joint_rate_group[nd]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 12
    return 0

cdef inline void initialize(Book *b, i64 nd, State *s, i64 horizon) noexcept nogil:
    s.err = 0
    s.cell_error = 0
    s.time_claim_rate_life_2 = -1
    s.time_ci_rate_base_1 = -1
    s.time_idx_prem_factor = -1
    s.time_ci_rate_1 = -1
    s.time_ci_rate_2 = -1
    s.time_review_prem_factor = -1
    s.time_idx_factor = -1
    s.time_age_2 = -1
    s.time_age_1 = -1
    s.time_mort_rate_2 = -1
    s.time_benefit_pp_CHILD = -1
    s.time_benefit_pp_MAIN = -1
    s.time_benefit_pp_AP = -1
    s.time_ci_rate_base_2 = -1
    s.time_premium_pp = -1
    s.time_mort_rate_1 = -1
    s.time_ci_trend_factor = -1
    s.time_inflation_factor = -1
    s.time_claim_rate_paid_mth = -1
    s.time_claim_rate = -1
    s.time_claim_rate_mth = -1
    s.time_claim_rate_paid = -1
    s.time_claim_rate_life_1 = -1
    s.time_ap_rate = -1
    s.time_ap_rate_mth = -1
    s.ready_proj_len = False
    s.k_idx_factor_init = constant_idx_factor_init(b, nd, s, 0)
    s.k_duration_mth_init = constant_duration_mth_init(b, nd, s, 0)
    s.k_t_entry = constant_t_entry(b, nd, s, 0)
    s.k_policy_count = constant_policy_count(b, nd, s, 0)
    s.k_pols_if_init = constant_pols_if_init(b, nd, s, 0)
    s.k_review_prem_shock_init = constant_review_prem_shock_init(b, nd, s, 0)
    s.k_policy_term = constant_policy_term(b, nd, s, 0)
    s.k_expiry_mth = constant_expiry_mth(b, nd, s, 0)
    s.k_is_reviewable = constant_is_reviewable(b, nd, s, 0)
    s.k_ci_sel_latched_init = constant_ci_sel_latched_init(b, nd, s, 0)
    s.k_review_prem_factor_init = constant_review_prem_factor_init(b, nd, s, 0)
    s.k_is_joint = constant_is_joint(b, nd, s, 0)
    s.k_children_cover = constant_children_cover(b, nd, s, 0)
    s.k_child_rate_mth = constant_child_rate_mth(b, nd, s, 0)
    s.k_is_accelerated = constant_is_accelerated(b, nd, s, 0)
    s.k_premium_mth_pp = constant_premium_mth_pp(b, nd, s, 0)
    s.k_idx_prem_factor_init = constant_idx_prem_factor_init(b, nd, s, 0)
    s.k_indexation = constant_indexation(b, nd, s, 0)
    s.k_ci_sel_factor_init = constant_ci_sel_factor_init(b, nd, s, 0)
    s.k_idx_increase = constant_idx_increase(b, nd, s, 0)
    s.k_sum_assured = constant_sum_assured(b, nd, s, 0)
    s.length = lazy_constant_proj_len(b, nd, s, 0)
    if not 0 <= s.length <= horizon:
        s.err |= 32


cdef inline void report_boundary(State *s, i64 tick, i64 horizon, double *out) noexcept nogil:
    if 0 <= tick - 0 < s.length:
        out[0 * horizon + tick - 0] += s.v_pols_if
    if 0 <= tick - 0 < s.length:
        out[1 * horizon + tick - 0] += s.v_premiums
    if 0 <= tick - 0 < s.length:
        out[2 * horizon + tick - 0] += s.v_claims_MAIN
    if 0 <= tick - 0 < s.length:
        out[3 * horizon + tick - 0] += s.v_claims_AP
    if 0 <= tick - 0 < s.length:
        out[4 * horizon + tick - 0] += s.v_claims_CHILD
    if 0 <= tick - 0 < s.length:
        out[5 * horizon + tick - 0] += s.v_claims_LAPSE
    if 0 <= tick - 0 < s.length:
        out[6 * horizon + tick - 0] += s.v_claim_expenses
    if 0 <= tick - 0 < s.length:
        out[7 * horizon + tick - 0] += s.v_expenses
    if 0 <= tick - 0 < s.length:
        out[8 * horizon + tick - 0] += s.v_net_cf

cdef inline void decisions_boundary(State *s, i64 tick, i64 horizon, i64 *out) noexcept nogil:
    if 0 <= tick - 0 < s.length:
        out[0 * horizon + tick - 0] = s.v_duration_mth
    if 0 <= tick - 0 < s.length:
        out[1 * horizon + tick - 0] = s.v_is_active
    if 0 <= tick - 0 < s.length:
        out[2 * horizon + tick - 0] = s.v_duration
    if 0 <= tick - 0 < s.length:
        out[3 * horizon + tick - 0] = s.v_reviews_passed
    if 0 <= tick - 0 < s.length:
        out[4 * horizon + tick - 0] = s.v_review_shock_active
    if 0 <= tick - 0 < s.length:
        out[5 * horizon + tick - 0] = s.v_policy_year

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
        s.v_pols_if = phase_pols_if(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_MAIN = phase_claims_MAIN(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_CHILD = phase_claims_CHILD(b, nd, s, t)
        t = _mx_loop_c0
        s.v_premiums = phase_premiums(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_LAPSE = phase_claims_LAPSE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_AP = phase_claims_AP(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_ALL = phase_claims_ALL(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claim_expenses = phase_claim_expenses(b, nd, s, t)
        t = _mx_loop_c0
        s.v_expenses = phase_expenses(b, nd, s, t)
        t = _mx_loop_c0
        s.v_net_cf = phase_net_cf(b, nd, s, t)
        t = _mx_loop_c0
        s.v_duration = phase_duration(b, nd, s, t)
        t = _mx_loop_c0
        s.v_reviews_passed = phase_reviews_passed(b, nd, s, t)
        t = _mx_loop_c0
        s.v_review_prem_change = phase_review_prem_change(b, nd, s, t)
        t = _mx_loop_c0
        s.v_review_shock_active = phase_review_shock_active(b, nd, s, t)
        t = _mx_loop_c0
        s.v_policy_year = phase_policy_year(b, nd, s, t)
        t = _mx_loop_c0
        s.v_lapse_rate_base = phase_lapse_rate_base(b, nd, s, t)
        t = _mx_loop_c0
        s.v_lapse_rate = phase_lapse_rate(b, nd, s, t)
        t = _mx_loop_c0
        s.v_lapse_rate_mth = phase_lapse_rate_mth(b, nd, s, t)
        s.r_lapse_rate_mth[t & 1] = s.v_lapse_rate_mth
        report_boundary(s, _mx_loop_c0, horizon, out)
        if decisions != NULL:
            decisions_boundary(s, _mx_loop_c0, horizon, decisions)

ctypedef void (*ProjectionFn)(Book *, State *, i64, i64, double *, i64 *) noexcept nogil
cdef volatile ProjectionFn run_projection = project

QUANTITIES = ('pols_if', 'premiums', 'claims_main', 'claims_ap', 'claims_child', 'claims_lapse', 'claim_expenses', 'expenses', 'net_cf')
DECISIONS = ('duration_mth', 'is_active', 'duration', 'reviews_passed', 'review_shock_active', 'policy_year')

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
        if self.space.BEF_LAPSE != 2:
            raise ValueError("Scheduled reference BEF_LAPSE has changed")
        if self.space.AFT_DECR != 3:
            raise ValueError("Scheduled reference AFT_DECR has changed")
        if self.space.MAIN != 0:
            raise ValueError("Scheduled reference MAIN has changed")
        if self.space.AP != 1:
            raise ValueError("Scheduled reference AP has changed")
        if self.space.CHILD != 2:
            raise ValueError("Scheduled reference CHILD has changed")
        if self.space.LAPSE != 3:
            raise ValueError("Scheduled reference LAPSE has changed")
        if self.space.ALL != 4:
            raise ValueError("Scheduled reference ALL has changed")
        if self.space.issue_age_min != 18:
            raise ValueError("Scheduled reference issue_age_min has changed")
        if self.space.issue_age_max != 64:
            raise ValueError("Scheduled reference issue_age_max has changed")
        if self.space.policy_term_min != 5:
            raise ValueError("Scheduled reference policy_term_min has changed")
        if self.space.policy_term_max != 50:
            raise ValueError("Scheduled reference policy_term_max has changed")
        if self.space.expiry_age_max != 75:
            raise ValueError("Scheduled reference expiry_age_max has changed")
        if float(self.space.overlap_k).hex() != '0x1.999999999999ap-4':
            raise ValueError("Scheduled reference overlap_k has changed")
        if float(self.space.survival_slip).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference survival_slip has changed")
        if float(self.space.ci_trend).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference ci_trend has changed")
        if float(self.space.ap_freq_factor).hex() != '0x1.3333333333333p-3':
            raise ValueError("Scheduled reference ap_freq_factor has changed")
        if float(self.space.ap_share).hex() != '0x1.0000000000000p-2':
            raise ValueError("Scheduled reference ap_share has changed")
        if float(self.space.ap_cap).hex() != '0x1.86a0000000000p+14':
            raise ValueError("Scheduled reference ap_cap has changed")
        if float(self.space.child_freq).hex() != '0x1.a36e2eb1c432dp-12':
            raise ValueError("Scheduled reference child_freq has changed")
        if float(self.space.child_share).hex() != '0x1.0000000000000p-1':
            raise ValueError("Scheduled reference child_share has changed")
        if float(self.space.child_cap).hex() != '0x1.86a0000000000p+14':
            raise ValueError("Scheduled reference child_cap has changed")
        if float(self.space.expense_acq).hex() != '0x1.9000000000000p+7':
            raise ValueError("Scheduled reference expense_acq has changed")
        if float(self.space.expense_maint).hex() != '0x1.e000000000000p+4':
            raise ValueError("Scheduled reference expense_maint has changed")
        if float(self.space.expense_claim).hex() != '0x1.f400000000000p+7':
            raise ValueError("Scheduled reference expense_claim has changed")
        if float(self.space.inflation_rate).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference inflation_rate has changed")
        if float(self.space.rpi_rate).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference rpi_rate has changed")
        if float(self.space.idx_cover_cap).hex() != '0x1.999999999999ap-4':
            raise ValueError("Scheduled reference idx_cover_cap has changed")
        if float(self.space.idx_prem_mult).hex() != '0x1.8000000000000p+0':
            raise ValueError("Scheduled reference idx_prem_mult has changed")
        if float(self.space.idx_prem_cap).hex() != '0x1.3333333333333p-3':
            raise ValueError("Scheduled reference idx_prem_cap has changed")
        if self.space.review_period_mths != 60:
            raise ValueError("Scheduled reference review_period_mths has changed")
        if float(self.space.review_prem_shock).hex() != '0x0.0p+0':
            raise ValueError("Scheduled reference review_prem_shock has changed")
        if float(self.space.review_lapse_slope).hex() != '0x1.0000000000000p+1':
            raise ValueError("Scheduled reference review_lapse_slope has changed")
        if float(self.space.review_lapse_threshold).hex() != '0x1.999999999999ap-5':
            raise ValueError("Scheduled reference review_lapse_threshold has changed")
        if float(self.space.review_lapse_cap).hex() != '0x1.3333333333333p-2':
            raise ValueError("Scheduled reference review_lapse_cap has changed")
        if float(self.space.sel_lapse_ci_loading).hex() != '0x1.999999999999ap-4':
            raise ValueError("Scheduled reference sel_lapse_ci_loading has changed")
        if float(self.space.claim_split_tol).hex() != '0x1.a36e2eb1c432dp-14':
            raise ValueError("Scheduled reference claim_split_tol has changed")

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
        array = np.require(self.data.children_cover(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for children_cover")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_children_cover = <const i64 *>&storage[0]
        array = np.require(self.data.ci_sel_factor_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for ci_sel_factor_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_ci_sel_factor_init = <const double *>&storage[0]
        array = np.require(self.data.ci_sel_latched_init(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for ci_sel_latched_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_ci_sel_latched_init = <const i64 *>&storage[0]
        array = np.require(self.data.duration_mth(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for duration_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_duration_mth = <const i64 *>&storage[0]
        array = np.require(self.data.i_ci_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (4, 75):
            raise ValueError("Invalid table shape for i_ci_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_i_ci_array = <const double *>&storage[0]
        array = np.require(self.data.idx_factor_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for idx_factor_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_idx_factor_init = <const double *>&storage[0]
        array = np.require(self.data.idx_prem_factor_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for idx_prem_factor_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_idx_prem_factor_init = <const double *>&storage[0]
        array = np.require(self.data.indexation(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for indexation")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_indexation = <const i64 *>&storage[0]
        array = np.require(self.data.is_accelerated(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_accelerated")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_accelerated = <const i64 *>&storage[0]
        array = np.require(self.data.is_joint(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_joint")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_joint = <const i64 *>&storage[0]
        array = np.require(self.data.is_reviewable(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_reviewable")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_reviewable = <const i64 *>&storage[0]
        array = np.require(self.data.joint_age(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for joint_age")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_joint_age = <const i64 *>&storage[0]
        array = np.require(self.data.joint_rate_group(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for joint_rate_group")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_joint_rate_group = <const i64 *>&storage[0]
        self.book.v_lapse_last_year = self.data.lapse_last_year()
        array = np.require(self.data.lapse_table_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (7,):
            raise ValueError("Invalid table shape for lapse_table_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_lapse_table_array = <const double *>&storage[0]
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
        array = np.require(self.data.premium_mth(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for premium_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium_mth = <const double *>&storage[0]
        array = np.require(self.data.q_d_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (4, 75):
            raise ValueError("Invalid table shape for q_d_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_q_d_array = <const double *>&storage[0]
        self.book.v_rate_age_first = self.data.rate_age_first()
        self.book.v_rate_age_last = self.data.rate_age_last()
        array = np.require(self.data.rate_group(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for rate_group")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_rate_group = <const i64 *>&storage[0]
        array = np.require(self.data.review_prem_factor_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for review_prem_factor_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_review_prem_factor_init = <const double *>&storage[0]
        array = np.require(self.data.review_prem_shock_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for review_prem_shock_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_review_prem_shock_init = <const double *>&storage[0]
        array = np.require(self.data.sum_assured(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for sum_assured")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_sum_assured = <const double *>&storage[0]
        self.ready = True

    def totals(self, i64 count):
        cdef State state
        cdef i64 item
        self.check_ready()
        if count < 0:
            raise ValueError("Negative policy count")
        out = np.zeros((9, 313), dtype=np.float64)
        cdef double[:, ::1] view = out
        for item in range(count):
            run_projection(&self.book, &state, item % self.book.nrows, 313, &view[0, 0], NULL)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        return out

    def shipped(self, bint include_decisions=False):
        cdef State state
        cdef i64 item
        cdef i64 *trace = NULL
        cdef i64[:, :, ::1] discrete
        self.check_ready()
        out = np.zeros((self.book.nrows, 9, 313), dtype=np.float64)
        cdef double[:, :, ::1] view = out
        if include_decisions:
            decisions = np.zeros((self.book.nrows, 6, 313), dtype=np.int64)
            discrete = decisions
        for item in range(self.book.nrows):
            if include_decisions and 6:
                trace = &discrete[item, 0, 0]
            run_projection(&self.book, &state, item, 313, &view[item, 0, 0], trace)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        if include_decisions:
            return out, decisions
        return out
