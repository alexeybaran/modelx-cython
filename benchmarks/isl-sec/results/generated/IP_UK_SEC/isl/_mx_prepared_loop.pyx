# cython: language_level=3, cdivision=True, boundscheck=False, wraparound=False
# distutils: language = c++
import numpy as np
from IP_UK_SEC_nomx_cy._mx_classes cimport _c_Projection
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
    const double * v_benefit_mth
    const double * v_benefit_pp_init
    const double * v_cohort_share
    i64 v_cohort_z_last
    const i64 * v_cohort_z_max
    const i64 * v_duration_mth
    const i64 * v_entry_age
    const i64 * v_escalation_rpi
    const i64 * v_expiry_age
    const double * v_inception_array
    const i64 * v_inception_schedule
    i64 v_lapse_last_year
    const double * v_lapse_rate_array
    i64 v_mort_age_first
    i64 v_mort_age_last
    const double * v_mort_rate_sick_array
    const i64 * v_mort_schedule
    const double * v_mort_table_array
    const i64 * v_point_id
    const double * v_policy_count
    const double * v_pols_active_init
    const double * v_premium_mth
    const double * v_premium_pp_init
    i64 v_rate_age_first
    i64 v_rate_age_last
    const i64 * v_recovery_code
    const double * v_recovery_rate_array
    i64 v_termination_last_year
    double *assumption_claim_surv_step
    double *assumption_rec_rate_mth
    double *assumption_mort_rate_sick_mth

from libc.math cimport erf, exp, log, sqrt
from libc.string cimport memset
from libc.string cimport memcpy

cdef struct State:
    i64 length, err, cell_error
    double k_policy_count
    double k_benefit_pp_init
    i64 k_duration_mth_init
    i64 k_duration_init
    i64 k_age_at_entry
    i64 k_expiry_age
    i64 k_expiry_mth
    double k_premium_mth
    double k_premium_pp_init
    double k_benefit_mth
    i64 k_proj_len
    bint ready_proj_len
    i64 k_max_dur
    double k_pols_if_init
    i64 k_t_entry
    double k_pols_active_init
    bint k_is_escalating
    double k_esc_rate
    i64 k_mort_schedule
    i64 k_inception_schedule
    i64 k_recovery_code
    i64 k_claim_dur_init
    i64 v_duration_mth
    bint v_is_active
    i64 v_claim_dur_live
    double r_pols_sick_dur_dense[2][626]
    double v_pols_sick_surv
    bint done_pols_sick_surv
    double v_claims_BENEFIT
    double v_pols_new_biz
    double v_pols_active
    double r_pols_active[2]
    double v_claims_DEATH
    double v_pols_sick
    double v_pols_if
    double v_expenses
    double v_premiums
    double v_claims_LAPSE
    double v_claims_ALL
    bint done_claims_ALL
    double v_net_cf
    double v_pols_inception
    double r_pols_inception[2]
    double v_pols_recovery
    double r_pols_recovery[2]
    i64 time_amount_payable_pp
    double value_amount_payable_pp
    i64 time_premium_pp
    double value_premium_pp
    i64 time_lapse_rate
    double value_lapse_rate
    i64 time_esc_lapse_factor
    double value_esc_lapse_factor
    i64 time_inception_rate
    double value_inception_rate
    i64 time_mort_rate
    double value_mort_rate
    i64 time_benefit_pp
    double value_benefit_pp
    i64 time_inflation_factor
    double value_inflation_factor
    i64 time_lapse_rate_mth
    double value_lapse_rate_mth
    i64 time_inception_rate_mth
    double value_inception_rate_mth
    i64 time_mort_rate_mth
    double value_mort_rate_mth

cdef inline i64 dense_key(State *s, i64 key, i64 width) noexcept nogil:
    if not 0 <= key < width:
        s.err |= 1
        return 0
    return key


cdef inline double h_pols_sick_dur_dense(State *s, i64 month, i64 latest, i64 key) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_pols_sick_dur_dense[month & 1][dense_key(s, key, 626)]

cdef inline double h_pols_active(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_pols_active[month & 1]

cdef inline double h_pols_inception(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_pols_inception[month & 1]

cdef inline double h_pols_recovery(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_pols_recovery[month & 1]
cdef inline double constant_policy_count(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_count[nd]

cdef inline double constant_benefit_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_benefit_pp_init[nd]

cdef inline i64 constant_duration_mth_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_duration_mth[nd]

cdef inline i64 constant_duration_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, (<i64>(<u64>(max_i(s.k_duration_mth_init, <i64>1)) - <u64>(<i64>1))), <i64>12)

cdef inline i64 constant_age_at_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_entry_age[nd]

cdef inline i64 constant_expiry_age(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_expiry_age[nd]

cdef inline i64 constant_expiry_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(s.k_expiry_age) - <u64>(s.k_age_at_entry))))))

cdef inline double constant_premium_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_premium_mth[nd]

cdef inline double constant_premium_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_premium_pp_init[nd]

cdef inline double constant_benefit_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_benefit_mth[nd]

cdef inline i64 constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l__ = 0
    cdef double l_b = 0
    cdef double l_b0 = 0
    cdef double l_base = 0
    cdef i64 l_d = 0
    cdef i64 l_e = 0
    cdef double l_even = 0
    cdef double l_high = 0
    cdef i64 l_k = 0
    cdef double l_left = 0
    cdef double l_low = 0
    cdef i64 l_n = 0
    cdef double l_p = 0
    cdef double l_p0 = 0
    cdef double l_r = 0
    cdef double l_rise_b = 0
    cdef double l_rise_p = 0
    cdef double l_steep = 0
    cdef double l_top_b = 0
    cdef double l_top_p = 0
    cdef i64 l_x = 0
    if (not (((18.0) == (floordiv_d_(&s.err, 18.0, (<double>(<i64>1))))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if (not (((59.0) == (floordiv_d_(&s.err, 59.0, (<double>(<i64>1))))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    l_x = s.k_age_at_entry
    if (((<double>(l_x))) < (18.0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if (((<double>(l_x))) > (59.0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if (not (((50.0) == (floordiv_d_(&s.err, 50.0, (<double>(<i64>1))))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if (not (((70.0) == (floordiv_d_(&s.err, 70.0, (<double>(<i64>1))))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if (not (((70.0) <= ((<double>((<i64>(<u64>(b.v_mort_age_last) + <u64>(<i64>1))))))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    l_e = s.k_expiry_age
    if (((<double>(l_e))) < (50.0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if (((<double>(l_e))) > (70.0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if ((s.k_expiry_mth) <= (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    l_d = s.k_duration_mth_init
    if ((l_d) >= (s.k_expiry_mth)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if ((s.k_expiry_mth) > (<i64>624)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    if (((<i64>(<u64>(s.k_expiry_mth) - <u64>(l_d)))) > (<i64>744)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    l_n = s.k_duration_init
    if ((l_n) > (<i64>0)):
        l_b0 = s.k_benefit_mth
        l_p0 = s.k_premium_mth
        l_b = s.k_benefit_pp_init
        l_p = s.k_premium_pp_init
        l_rise_b = 1.1
        l_rise_p = 1.15
        l_top_b = l_b0
        l_top_p = l_p0
        for l__ in range(<i64>0, l_n, 1):
            l_top_b = ((l_top_b) * (l_rise_b))
            l_top_p = ((l_top_p) * (l_rise_p))
        if (not (((l_b) <= (((l_top_b) + (0.005)))))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 1
            return 0
        if (not (((l_p) <= (((l_top_p) + (0.005)))))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 1
            return 0
        if (((l_b0) > (0.0)) and ((l_p0) > (0.0))):
            l_r = divc_d_(&s.err, max_d(((l_b) - (0.005)), l_b0), l_b0)
            l_base = ((1.0) + (((1.5) * (((pow_d_(&s.err, l_r, divc_d_(&s.err, 1.0, (<double>(l_n))))) - (1.0))))))
            l_even = pow_d_(&s.err, l_base, (<double>(l_n)))
            if (((((l_even) - (l_even))) != (0.0)) and ((((l_base) - (l_base))) == (0.0))):
                l_even = divc_d_(&s.err, l_top_p, l_p0)
            l_left = l_r
            l_steep = 1.0
            l_k = <i64>0
            while (((l_k) < (l_n)) and ((l_left) > (l_rise_b))):
                l_left = divc_d_(&s.err, l_left, l_rise_b)
                l_steep = ((l_steep) * (l_rise_p))
                l_k = (<i64>(<u64>(l_k) + <u64>(<i64>1)))
            l_steep = ((l_steep) * (((1.0) + (((1.5) * (((l_left) - (1.0))))))))
            l_low = ((l_p0) * (min_d(l_even, l_steep)))
            if ((((l_b) + (0.005))) >= (l_top_b)):
                l_high = l_top_p
            else:
                l_r = divc_d_(&s.err, ((l_b) + (0.005)), l_b0)
                l_base = ((1.0) + (((1.5) * (((pow_d_(&s.err, l_r, divc_d_(&s.err, 1.0, (<double>(l_n))))) - (1.0))))))
                l_even = pow_d_(&s.err, l_base, (<double>(l_n)))
                if (((((l_even) - (l_even))) != (0.0)) and ((((l_base) - (l_base))) == (0.0))):
                    l_even = divc_d_(&s.err, l_top_p, l_p0)
                l_left = l_r
                l_steep = 1.0
                l_k = <i64>0
                while (((l_k) < (l_n)) and ((l_left) > (l_rise_b))):
                    l_left = divc_d_(&s.err, l_left, l_rise_b)
                    l_steep = ((l_steep) * (l_rise_p))
                    l_k = (<i64>(<u64>(l_k) + <u64>(<i64>1)))
                l_steep = ((l_steep) * (((1.0) + (((1.5) * (((l_left) - (1.0))))))))
                l_high = ((l_p0) * (max_d(l_even, l_steep)))
            if (not ((((l_p) >= (((l_low) - (0.005)))) and ((l_p) <= (((l_high) + (0.005))))))):
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 1
                return 0
    return (<i64>(<u64>(s.k_expiry_mth) - <u64>(l_d)))

cdef inline i64 lazy_constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_proj_len:
        s.k_proj_len = constant_proj_len(b, nd, s, 0)
        s.ready_proj_len = True
    return s.k_proj_len

cdef inline i64 constant_max_dur(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_expiry_mth) + <u64>(<i64>1)))

cdef inline double constant_pols_if_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.k_duration_mth_init) > (<i64>0)) else 0.0)

cdef inline i64 constant_t_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_i(<i64>0, (<i64>(0 - <u64>(s.k_duration_mth_init))))

cdef inline double constant_pols_active_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_pols_active_init[nd]

cdef inline bint constant_is_escalating(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_escalation_rpi[nd]) != (<i64>0))

cdef inline double constant_esc_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.k_is_escalating)):
        return 0.0
    return min_d(max_d(0.03, 0.0), 0.1)

cdef inline i64 constant_mort_schedule(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_mort_schedule[nd]

cdef inline i64 constant_inception_schedule(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_inception_schedule[nd]

cdef inline i64 constant_recovery_code(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_recovery_code[nd]

cdef inline i64 constant_claim_dur_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_cohort_z_max[nd]

cdef inline i64 phase_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline bint phase_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (s.v_duration_mth)) and ((s.v_duration_mth) < (s.k_expiry_mth)))

cdef inline i64 phase_claim_dur_live(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return <i64>0
    return min_i(s.k_max_dur, (<i64>(<u64>((<i64>(<u64>(s.k_claim_dur_init) + <u64>(t)))) - <u64>(s.k_t_entry))))

cdef inline double phase_pols_sick_dur_dense(Book *b, i64 nd, State *s, i64 t, i64 p_z) noexcept nogil:
    if (((p_z) < (<i64>1)) or ((p_z) > (s.v_claim_dur_live))):
        return 0.0
    if ((t) == (s.k_t_entry)):
        if ((s.k_duration_mth_init) <= (<i64>0)):
            return 0.0
        return ((s.k_pols_if_init) * (call_keyed_pols_sick_dur_init(b, nd, s, t, p_z)))
    if ((p_z) == (<i64>1)):
        return h_pols_inception(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    return ((h_pols_sick_dur_dense(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0), (<i64>(<u64>(p_z) - <u64>(<i64>1))))) * (bound_input_claim_surv_step(b, nd, s, t, (<i64>(<u64>(p_z) - <u64>(<i64>1))))))

cdef inline double phase_pols_sick_surv(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_a = 0
    cdef double l_c = 0
    cdef double l_f = 0
    cdef double l_s = 0
    cdef double l_x = 0
    cdef i64 l_z = 0
    if (not (s.v_is_active)):
        return 0.0
    l_f = 0.0
    l_c = 0.0
    for l_z in range(<i64>1, (<i64>(<u64>(s.v_claim_dur_live) + <u64>(<i64>1))), 1):
        l_a = s.r_pols_sick_dur_dense[t & 1][dense_key(s, l_z, 626)]
        if ((l_a) != (0.0)):
            l_x = ((l_a) * (bound_input_claim_surv_step(b, nd, s, t, l_z)))
            l_s = ((l_f) + (l_x))
            if ((fabs(l_f)) >= (fabs(l_x))):
                l_c = ((l_c) + (((((l_f) - (l_s))) + (l_x))))
            else:
                l_c = ((l_c) + (((((l_x) - (l_s))) + (l_f))))
            l_f = l_s
    if (((l_c) != (0.0)) and ((fabs(l_c)) <= (1.7976931348623157e+308))):
        l_f = ((l_f) + (l_c))
    return l_f

cdef inline double conditional_pols_sick_surv(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_pols_sick_surv:
        s.v_pols_sick_surv = phase_pols_sick_surv(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_pols_sick_surv = True
    return s.v_pols_sick_surv

cdef inline double phase_claims_BENEFIT(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    if (not (s.v_is_active)):
        return 0.0
    l_v = ((((1.0) * (cached_amount_payable_pp(b, nd, s, t)))) * (conditional_pols_sick_surv(b, nd, s, t + (0))))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 2
        return 0
    return l_v

cdef inline double phase_pols_new_biz(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.v_duration_mth) == (<i64>0)) else 0.0)

cdef inline double phase_pols_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_back = 0
    cdef double l_prev = 0
    cdef double l_stay = 0
    if (not (s.v_is_active)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return ((((s.k_pols_if_init) * (s.k_pols_active_init))) + (s.v_pols_new_biz))
    l_prev = h_pols_active(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))
    l_stay = ((((((l_prev) * (((1.0) - (call_pure_mort_rate_mth(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))) * (((1.0) - (call_pure_lapse_rate_mth(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))) * (((1.0) - (call_pure_inception_rate_mth(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))
    l_back = (0.0 if ((s.k_recovery_code) == (<i64>1)) else h_pols_recovery(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0)))
    return ((l_stay) + (l_back))

cdef inline double phase_claims_DEATH(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return 0.0

cdef inline double phase_pols_sick(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_c = 0
    cdef double l_f = 0
    cdef double l_s = 0
    cdef double l_x = 0
    cdef i64 l_z = 0
    if (not (s.v_is_active)):
        return 0.0
    l_f = 0.0
    l_c = 0.0
    for l_z in range(<i64>1, (<i64>(<u64>(s.v_claim_dur_live) + <u64>(<i64>1))), 1):
        l_x = s.r_pols_sick_dur_dense[t & 1][dense_key(s, l_z, 626)]
        l_s = ((l_f) + (l_x))
        if ((fabs(l_f)) >= (fabs(l_x))):
            l_c = ((l_c) + (((((l_f) - (l_s))) + (l_x))))
        else:
            l_c = ((l_c) + (((((l_x) - (l_s))) + (l_f))))
        l_f = l_s
    if (((l_c) != (0.0)) and ((fabs(l_c)) <= (1.7976931348623157e+308))):
        l_f = ((l_f) + (l_c))
    return l_f

cdef inline double phase_pols_if(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((s.v_pols_active) + (s.v_pols_sick))

cdef inline double phase_expenses(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_claim_mgmt = 0
    cdef double l_maint = 0
    cdef double l_v = 0
    l_maint = ((((5.0) * (cached_inflation_factor(b, nd, s, t)))) * (s.v_pols_if))
    l_claim_mgmt = ((((25.0) * (cached_inflation_factor(b, nd, s, t)))) * (s.v_pols_sick))
    l_v = ((l_maint) + (l_claim_mgmt))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 3
        return 0
    return l_v

cdef inline double phase_premiums(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    l_v = ((cached_premium_pp(b, nd, s, t)) * (s.v_pols_active))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 4
        return 0
    return l_v

cdef inline double phase_claims_LAPSE(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return 0.0

cdef inline double phase_claims_ALL(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    l_v = ((((((0.0) + (s.v_claims_BENEFIT))) + (s.v_claims_DEATH))) + (s.v_claims_LAPSE))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 5
        return 0
    return l_v

cdef inline double conditional_claims_ALL(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_claims_ALL:
        s.v_claims_ALL = phase_claims_ALL(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_claims_ALL = True
    return s.v_claims_ALL

cdef inline double phase_net_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    l_v = ((((s.v_premiums) - (conditional_claims_ALL(b, nd, s, t + (0))))) - (s.v_expenses))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 6
        return 0
    return l_v

cdef inline double phase_pols_inception(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.v_is_active)):
        return 0.0
    return ((((((s.v_pols_active) * (((1.0) - (cached_mort_rate_mth(b, nd, s, t)))))) * (((1.0) - (cached_lapse_rate_mth(b, nd, s, t)))))) * (cached_inception_rate_mth(b, nd, s, t)))

cdef inline double phase_pols_recovery(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_a = 0
    cdef double l_c = 0
    cdef double l_f = 0
    cdef double l_s = 0
    cdef double l_x = 0
    cdef i64 l_z = 0
    if (not (s.v_is_active)):
        return 0.0
    l_f = 0.0
    l_c = 0.0
    for l_z in range(<i64>1, (<i64>(<u64>(s.v_claim_dur_live) + <u64>(<i64>1))), 1):
        l_a = s.r_pols_sick_dur_dense[t & 1][dense_key(s, l_z, 626)]
        if ((l_a) != (0.0)):
            l_x = ((l_a) * (bound_input_rec_rate_mth(b, nd, s, t, l_z)))
            l_s = ((l_f) + (l_x))
            if ((fabs(l_f)) >= (fabs(l_x))):
                l_c = ((l_c) + (((((l_f) - (l_s))) + (l_x))))
            else:
                l_c = ((l_c) + (((((l_x) - (l_s))) + (l_f))))
            l_f = l_s
    if (((l_c) != (0.0)) and ((fabs(l_c)) <= (1.7976931348623157e+308))):
        l_f = ((l_f) + (l_c))
    return l_f

cdef inline double call_pure_amount_payable_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) * (cached_benefit_pp(b, nd, s, t)))

cdef inline double cached_amount_payable_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_amount_payable_pp != t:
        s.value_amount_payable_pp = call_pure_amount_payable_pp(b, nd, s, t)
        s.time_amount_payable_pp = t
    return s.value_amount_payable_pp

cdef inline i64 call_pure_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline bint call_pure_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (call_pure_duration_mth(b, nd, s, t))) and ((call_pure_duration_mth(b, nd, s, t)) < (s.k_expiry_mth)))

cdef inline i64 call_pure_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, call_pure_duration_mth(b, nd, s, t), <i64>12)

cdef inline double call_pure_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_factor = 0
    cdef i64 l_n = 0
    cdef double l_p = 0
    cdef double l_rise = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    l_rise = ((1.5) * (s.k_esc_rate))
    l_base = ((1.0) + (l_rise))
    l_n = (<i64>(<u64>(call_pure_duration(b, nd, s, t)) - <u64>(s.k_duration_init)))
    l_factor = pow_d_(&s.err, l_base, (<double>(l_n)))
    if (((((l_factor) - (l_factor))) != (0.0)) and ((((l_base) - (l_base))) == (0.0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 7
        return 0
    l_p = ((s.k_premium_pp_init) * (l_factor))
    if (not (((((l_p) - (l_p))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 7
        return 0
    return l_p

cdef inline double cached_premium_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_premium_pp != t:
        s.value_premium_pp = call_pure_premium_pp(b, nd, s, t)
        s.time_premium_pp = t
    return s.value_premium_pp

cdef inline i64 call_pure_policy_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(call_pure_duration(b, nd, s, t)) + <u64>(<i64>1)))

cdef inline double call_pure_lapse_rate_base(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_y = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    l_y = min_i(call_pure_policy_year(b, nd, s, t), b.v_lapse_last_year)
    return b.v_lapse_rate_array[1 * ix_(&s.err, l_y, 7)]

cdef inline double call_pure_lapse_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    return min_d(1.0, ((call_pure_lapse_rate_base(b, nd, s, t)) * (cached_esc_lapse_factor(b, nd, s, t))))

cdef inline double cached_lapse_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_lapse_rate != t:
        s.value_lapse_rate = call_pure_lapse_rate(b, nd, s, t)
        s.time_lapse_rate = t
    return s.value_lapse_rate

cdef inline double call_pure_esc_lapse_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    if ((not (s.k_is_escalating)) or ((call_pure_policy_year(b, nd, s, t)) < (<i64>2))):
        return 1.0
    l_v = ((1.0) + (((2.0) * (max_d(0.0, ((((1.5) * (s.k_esc_rate))) - (0.05)))))))
    if (not (((((l_v) - (l_v))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 8
        return 0
    return l_v

cdef inline double cached_esc_lapse_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_esc_lapse_factor != t:
        s.value_esc_lapse_factor = call_pure_esc_lapse_factor(b, nd, s, t)
        s.time_esc_lapse_factor = t
    return s.value_esc_lapse_factor

cdef inline i64 call_pure_age(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_age_at_entry) + <u64>(call_pure_duration(b, nd, s, t))))

cdef inline double call_pure_inception_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_r = 0
    cdef i64 l_x = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    l_x = call_pure_age(b, nd, s, t)
    if (((l_x) < (b.v_rate_age_first)) or ((l_x) > (b.v_rate_age_last))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 9
        return 0
    l_r = b.v_inception_array[1 * ix_(&s.err, s.k_inception_schedule, 40) + 1 * 40 * ix_(&s.err, l_x, 70)]
    return min_d(((l_r) * (1.0)), 1.0)

cdef inline double cached_inception_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_inception_rate != t:
        s.value_inception_rate = call_pure_inception_rate(b, nd, s, t)
        s.time_inception_rate = t
    return s.value_inception_rate

cdef inline double call_pure_mort_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_q = 0
    cdef i64 l_x = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    l_x = call_pure_age(b, nd, s, t)
    if (((l_x) < (b.v_mort_age_first)) or ((l_x) > (b.v_mort_age_last))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 10
        return 0
    l_q = b.v_mort_table_array[1 * ix_(&s.err, s.k_mort_schedule, 2) + 1 * 2 * ix_(&s.err, l_x, 76)]
    return min_d(((l_q) * (1.0)), 1.0)

cdef inline double cached_mort_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate != t:
        s.value_mort_rate = call_pure_mort_rate(b, nd, s, t)
        s.time_mort_rate = t
    return s.value_mort_rate

cdef inline double call_pure_benefit_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_b = 0
    cdef double l_base = 0
    cdef i64 l_n = 0
    cdef double l_step = 0
    if (not (call_pure_is_active(b, nd, s, t))):
        return 0.0
    l_base = ((1.0) + (s.k_esc_rate))
    l_n = (<i64>(<u64>(call_pure_duration(b, nd, s, t)) - <u64>(s.k_duration_init)))
    l_step = pow_d_(&s.err, l_base, (<double>(l_n)))
    if (((((l_step) - (l_step))) != (0.0)) and ((((l_base) - (l_base))) == (0.0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 11
        return 0
    l_b = ((s.k_benefit_pp_init) * (l_step))
    if (not (((((l_b) - (l_b))) == (0.0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 11
        return 0
    return l_b

cdef inline double cached_benefit_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_benefit_pp != t:
        s.value_benefit_pp = call_pure_benefit_pp(b, nd, s, t)
        s.time_benefit_pp = t
    return s.value_benefit_pp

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
            s.cell_error = 12
        return 0
    return l_factor

cdef inline double cached_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_inflation_factor != t:
        s.value_inflation_factor = call_pure_inflation_factor(b, nd, s, t)
        s.time_inflation_factor = t
    return s.value_inflation_factor

cdef inline double call_pure_lapse_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (cached_lapse_rate(b, nd, s, t))), 0.08333333333333333)))

cdef inline double cached_lapse_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_lapse_rate_mth != t:
        s.value_lapse_rate_mth = call_pure_lapse_rate_mth(b, nd, s, t)
        s.time_lapse_rate_mth = t
    return s.value_lapse_rate_mth

cdef inline double call_pure_inception_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (cached_inception_rate(b, nd, s, t))), 0.08333333333333333)))

cdef inline double cached_inception_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_inception_rate_mth != t:
        s.value_inception_rate_mth = call_pure_inception_rate_mth(b, nd, s, t)
        s.time_inception_rate_mth = t
    return s.value_inception_rate_mth

cdef inline double call_pure_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (cached_mort_rate(b, nd, s, t))), 0.08333333333333333)))

cdef inline double cached_mort_rate_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_mth != t:
        s.value_mort_rate_mth = call_pure_mort_rate_mth(b, nd, s, t)
        s.time_mort_rate_mth = t
    return s.value_mort_rate_mth

cdef inline double call_keyed_claim_surv_step(Book *b, i64 nd, State *s, i64 t, i64 p_z) noexcept nogil:
    return ((((1.0) - (bound_input_rec_rate_mth(b, nd, s, t, p_z)))) * (((1.0) - (bound_input_mort_rate_sick_mth(b, nd, s, t, p_z)))))

cdef inline double bound_input_claim_surv_step(Book *b, i64 nd, State *s, i64 t, i64 p_z) noexcept nogil:
    cdef double value
    if b.assumption_claim_surv_step != NULL and 0 <= p_z < 626:
        value = b.assumption_claim_surv_step[nd * 626 + p_z]
        if value == value:
            return value
    return call_keyed_claim_surv_step(b, nd, s, t, p_z)

cdef inline double call_keyed_rec_rate_mth(Book *b, i64 nd, State *s, i64 t, i64 p_z) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (call_keyed_rec_rate(b, nd, s, t, p_z))), 0.08333333333333333)))

cdef inline double bound_input_rec_rate_mth(Book *b, i64 nd, State *s, i64 t, i64 p_z) noexcept nogil:
    cdef double value
    if b.assumption_rec_rate_mth != NULL and 0 <= p_z < 626:
        value = b.assumption_rec_rate_mth[nd * 626 + p_z]
        if value == value:
            return value
    return call_keyed_rec_rate_mth(b, nd, s, t, p_z)

cdef inline double call_keyed_mort_rate_sick_mth(Book *b, i64 nd, State *s, i64 t, i64 p_z) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (call_keyed_mort_rate_sick(b, nd, s, t, p_z))), 0.08333333333333333)))

cdef inline double bound_input_mort_rate_sick_mth(Book *b, i64 nd, State *s, i64 t, i64 p_z) noexcept nogil:
    cdef double value
    if b.assumption_mort_rate_sick_mth != NULL and 0 <= p_z < 626:
        value = b.assumption_mort_rate_sick_mth[nd * 626 + p_z]
        if value == value:
            return value
    return call_keyed_mort_rate_sick_mth(b, nd, s, t, p_z)

cdef inline double call_keyed_mort_rate_sick(Book *b, i64 nd, State *s, i64 t, i64 p_z) noexcept nogil:
    cdef i64 l_y = 0
    l_y = min_i(call_keyed_claim_dur_year(b, nd, s, t, p_z), b.v_termination_last_year)
    if ((l_y) < (<i64>1)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 13
        return 0
    return min_d(b.v_mort_rate_sick_array[1 * ix_(&s.err, l_y, 6)], 1.0)

cdef inline i64 call_keyed_claim_dur_year(Book *b, i64 nd, State *s, i64 t, i64 p_z) noexcept nogil:
    return (<i64>(<u64>(floordiv_i_(&s.err, (<i64>(<u64>(p_z) - <u64>(<i64>1))), <i64>12)) + <u64>(<i64>1)))

cdef inline double call_keyed_rec_rate(Book *b, i64 nd, State *s, i64 t, i64 p_z) noexcept nogil:
    cdef i64 l_y = 0
    l_y = min_i(call_keyed_claim_dur_year(b, nd, s, t, p_z), b.v_termination_last_year)
    if ((l_y) < (<i64>1)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 14
        return 0
    return min_d(1.0, ((b.v_recovery_rate_array[1 * ix_(&s.err, l_y, 6)]) / (1.0)))

cdef inline double call_keyed_pols_sick_dur_init(Book *b, i64 nd, State *s, i64 t, i64 p_z) noexcept nogil:
    lazy_constant_proj_len(b, nd, s, 0)
    if (((p_z) < (<i64>1)) or ((p_z) > (b.v_cohort_z_last))):
        return 0.0
    return b.v_cohort_share[nd + b.nrows * ix_(&s.err, p_z, 360)]

cdef inline void initialize(Book *b, i64 nd, State *s, i64 horizon) noexcept nogil:
    s.err = 0
    s.cell_error = 0
    s.time_amount_payable_pp = -1
    s.time_premium_pp = -1
    s.time_lapse_rate = -1
    s.time_esc_lapse_factor = -1
    s.time_inception_rate = -1
    s.time_mort_rate = -1
    s.time_benefit_pp = -1
    s.time_inflation_factor = -1
    s.time_lapse_rate_mth = -1
    s.time_inception_rate_mth = -1
    s.time_mort_rate_mth = -1
    s.ready_proj_len = False
    s.k_policy_count = constant_policy_count(b, nd, s, 0)
    s.k_benefit_pp_init = constant_benefit_pp_init(b, nd, s, 0)
    s.k_duration_mth_init = constant_duration_mth_init(b, nd, s, 0)
    s.k_duration_init = constant_duration_init(b, nd, s, 0)
    s.k_age_at_entry = constant_age_at_entry(b, nd, s, 0)
    s.k_expiry_age = constant_expiry_age(b, nd, s, 0)
    s.k_expiry_mth = constant_expiry_mth(b, nd, s, 0)
    s.k_premium_mth = constant_premium_mth(b, nd, s, 0)
    s.k_premium_pp_init = constant_premium_pp_init(b, nd, s, 0)
    s.k_benefit_mth = constant_benefit_mth(b, nd, s, 0)
    s.k_max_dur = constant_max_dur(b, nd, s, 0)
    s.k_pols_if_init = constant_pols_if_init(b, nd, s, 0)
    s.k_t_entry = constant_t_entry(b, nd, s, 0)
    s.k_pols_active_init = constant_pols_active_init(b, nd, s, 0)
    s.k_is_escalating = constant_is_escalating(b, nd, s, 0)
    s.k_esc_rate = constant_esc_rate(b, nd, s, 0)
    s.k_mort_schedule = constant_mort_schedule(b, nd, s, 0)
    s.k_inception_schedule = constant_inception_schedule(b, nd, s, 0)
    s.k_recovery_code = constant_recovery_code(b, nd, s, 0)
    s.k_claim_dur_init = constant_claim_dur_init(b, nd, s, 0)
    s.length = lazy_constant_proj_len(b, nd, s, 0)
    if not 0 <= s.length <= horizon:
        s.err |= 32

cdef void bind_input_claim_surv_step(Book *b, i64 row, State *s, double *out) noexcept nogil:
    cdef i64 t, when, written = 0
    cdef double value
    if s.err:
        for t in range(626):
            out[t] = NAN
        return
    for t in range(626):
        value = call_keyed_claim_surv_step(b, row, s, 0, t)
        if s.err:
            initialize(b, row, s, 360)
            if not s.err:
                out[t] = NAN
                written = t + 1
                continue
            break
        out[t] = value
        written = t + 1
    for t in range(written, 626):
        out[t] = NAN

cdef void bind_input_rec_rate_mth(Book *b, i64 row, State *s, double *out) noexcept nogil:
    cdef i64 t, when, written = 0
    cdef double value
    if s.err:
        for t in range(626):
            out[t] = NAN
        return
    for t in range(626):
        value = call_keyed_rec_rate_mth(b, row, s, 0, t)
        if s.err:
            initialize(b, row, s, 360)
            if not s.err:
                out[t] = NAN
                written = t + 1
                continue
            break
        out[t] = value
        written = t + 1
    for t in range(written, 626):
        out[t] = NAN

cdef void bind_input_mort_rate_sick_mth(Book *b, i64 row, State *s, double *out) noexcept nogil:
    cdef i64 t, when, written = 0
    cdef double value
    if s.err:
        for t in range(626):
            out[t] = NAN
        return
    for t in range(626):
        value = call_keyed_mort_rate_sick_mth(b, row, s, 0, t)
        if s.err:
            initialize(b, row, s, 360)
            if not s.err:
                out[t] = NAN
                written = t + 1
                continue
            break
        out[t] = value
        written = t + 1
    for t in range(written, 626):
        out[t] = NAN

cdef void bind_inputs(Book *b) noexcept nogil:
    cdef Book available = b[0]
    cdef State initial, state
    cdef i64 row
    for row in range(b.nrows):
        available.assumption_claim_surv_step = NULL
        available.assumption_rec_rate_mth = NULL
        available.assumption_mort_rate_sick_mth = NULL
        initialize(&available, row, &initial, 360)
        memcpy(&state, &initial, sizeof(State))
        bind_input_claim_surv_step(&available, row, &state, b.assumption_claim_surv_step + row * 626)
        available.assumption_claim_surv_step = b.assumption_claim_surv_step
        memcpy(&state, &initial, sizeof(State))
        bind_input_rec_rate_mth(&available, row, &state, b.assumption_rec_rate_mth + row * 626)
        available.assumption_rec_rate_mth = b.assumption_rec_rate_mth
        memcpy(&state, &initial, sizeof(State))
        bind_input_mort_rate_sick_mth(&available, row, &state, b.assumption_mort_rate_sick_mth + row * 626)
        available.assumption_mort_rate_sick_mth = b.assumption_mort_rate_sick_mth


cdef inline void report_boundary(State *s, i64 tick, i64 horizon, double *out) noexcept nogil:
    if 0 <= tick - 0 < s.length:
        out[0 * horizon + tick - 0] += s.v_pols_if
    if 0 <= tick - 0 < s.length:
        out[1 * horizon + tick - 0] += s.v_pols_active
    if 0 <= tick - 0 < s.length:
        out[2 * horizon + tick - 0] += s.v_pols_sick
    if 0 <= tick - 0 < s.length:
        out[3 * horizon + tick - 0] += s.v_premiums
    if 0 <= tick - 0 < s.length:
        out[4 * horizon + tick - 0] += s.v_claims_BENEFIT
    if 0 <= tick - 0 < s.length:
        out[5 * horizon + tick - 0] += s.v_claims_DEATH
    if 0 <= tick - 0 < s.length:
        out[6 * horizon + tick - 0] += s.v_claims_LAPSE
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
        out[2 * horizon + tick - 0] = s.v_claim_dur_live

cdef void project(Book *b, State *s, i64 nd, i64 horizon, double *out,
                  i64 *decisions) noexcept nogil:
    cdef i64 t, _mx_loop_N, _mx_loop_c0, _mx_loop_c2
    initialize(b, nd, s, horizon)
    if s.err:
        return
    _mx_loop_N = s.length
    for _mx_loop_c0 in range(0, _mx_loop_N, 1):
        s.done_claims_ALL = False
        s.done_pols_sick_surv = False
        t = _mx_loop_c0
        s.v_duration_mth = phase_duration_mth(b, nd, s, t)
        t = _mx_loop_c0
        s.v_is_active = phase_is_active(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claim_dur_live = phase_claim_dur_live(b, nd, s, t)
        for _mx_loop_c2 in range(0, 625 + 1, 1):
            t = _mx_loop_c0
            s.r_pols_sick_dur_dense[t & 1][_mx_loop_c2] = phase_pols_sick_dur_dense(b, nd, s, t, _mx_loop_c2)
        t = _mx_loop_c0
        s.v_claims_BENEFIT = phase_claims_BENEFIT(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_new_biz = phase_pols_new_biz(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_active = phase_pols_active(b, nd, s, t)
        s.r_pols_active[t & 1] = s.v_pols_active
        t = _mx_loop_c0
        s.v_claims_DEATH = phase_claims_DEATH(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_sick = phase_pols_sick(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_if = phase_pols_if(b, nd, s, t)
        t = _mx_loop_c0
        s.v_expenses = phase_expenses(b, nd, s, t)
        t = _mx_loop_c0
        s.v_premiums = phase_premiums(b, nd, s, t)
        t = _mx_loop_c0
        s.v_claims_LAPSE = phase_claims_LAPSE(b, nd, s, t)
        t = _mx_loop_c0
        s.v_net_cf = phase_net_cf(b, nd, s, t)
        t = _mx_loop_c0
        s.v_pols_inception = phase_pols_inception(b, nd, s, t)
        s.r_pols_inception[t & 1] = s.v_pols_inception
        t = _mx_loop_c0
        s.v_pols_recovery = phase_pols_recovery(b, nd, s, t)
        s.r_pols_recovery[t & 1] = s.v_pols_recovery
        report_boundary(s, _mx_loop_c0, horizon, out)
        if decisions != NULL:
            decisions_boundary(s, _mx_loop_c0, horizon, decisions)

ctypedef void (*ProjectionFn)(Book *, State *, i64, i64, double *, i64 *) noexcept nogil
cdef volatile ProjectionFn run_projection = project

QUANTITIES = ('pols_if', 'pols_active', 'pols_sick', 'premiums', 'claims_benefit', 'claims_death', 'claims_lapse', 'expenses', 'net_cf')
DECISIONS = ('duration_mth', 'is_active', 'claim_dur_live')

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
        if self.space.AFT_DECR != 2:
            raise ValueError("Scheduled reference AFT_DECR has changed")
        if self.space.BENEFIT != 0:
            raise ValueError("Scheduled reference BENEFIT has changed")
        if self.space.DEATH != 1:
            raise ValueError("Scheduled reference DEATH has changed")
        if self.space.LAPSE != 2:
            raise ValueError("Scheduled reference LAPSE has changed")
        if self.space.ALL != 3:
            raise ValueError("Scheduled reference ALL has changed")
        if self.space.RETURN_TO_H != 0:
            raise ValueError("Scheduled reference RETURN_TO_H has changed")
        if self.space.EXIT != 1:
            raise ValueError("Scheduled reference EXIT has changed")
        if float(self.space.issue_age_min).hex() != '0x1.2000000000000p+4':
            raise ValueError("Scheduled reference issue_age_min has changed")
        if float(self.space.issue_age_max).hex() != '0x1.d800000000000p+5':
            raise ValueError("Scheduled reference issue_age_max has changed")
        if float(self.space.expiry_age_min).hex() != '0x1.9000000000000p+5':
            raise ValueError("Scheduled reference expiry_age_min has changed")
        if float(self.space.expiry_age_max).hex() != '0x1.1800000000000p+6':
            raise ValueError("Scheduled reference expiry_age_max has changed")
        if float(self.space.cycle_factor).hex() != '0x1.0000000000000p+0':
            raise ValueError("Scheduled reference cycle_factor has changed")
        if float(self.space.mort_active_factor).hex() != '0x1.0000000000000p+0':
            raise ValueError("Scheduled reference mort_active_factor has changed")
        if float(self.space.ap_ratio).hex() != '0x1.0000000000000p+0':
            raise ValueError("Scheduled reference ap_ratio has changed")
        if float(self.space.claim_severity).hex() != '0x1.0000000000000p+0':
            raise ValueError("Scheduled reference claim_severity has changed")
        if float(self.space.rpi_rate).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference rpi_rate has changed")
        if float(self.space.esc_cap).hex() != '0x1.999999999999ap-4':
            raise ValueError("Scheduled reference esc_cap has changed")
        if float(self.space.esc_prem_mult).hex() != '0x1.8000000000000p+0':
            raise ValueError("Scheduled reference esc_prem_mult has changed")
        if float(self.space.esc_lapse_slope).hex() != '0x1.0000000000000p+1':
            raise ValueError("Scheduled reference esc_lapse_slope has changed")
        if float(self.space.esc_lapse_threshold).hex() != '0x1.999999999999ap-5':
            raise ValueError("Scheduled reference esc_lapse_threshold has changed")
        if float(self.space.ben_band1_rate).hex() != '0x1.4cccccccccccdp-1':
            raise ValueError("Scheduled reference ben_band1_rate has changed")
        if float(self.space.ben_band2_rate).hex() != '0x1.0000000000000p-1':
            raise ValueError("Scheduled reference ben_band2_rate has changed")
        if float(self.space.ben_breakpoint).hex() != '0x1.d4c0000000000p+15':
            raise ValueError("Scheduled reference ben_breakpoint has changed")
        if float(self.space.ben_cap_mth).hex() != '0x1.3880000000000p+14':
            raise ValueError("Scheduled reference ben_cap_mth has changed")
        if float(self.space.ben_guarantee_mth).hex() != '0x1.7700000000000p+10':
            raise ValueError("Scheduled reference ben_guarantee_mth has changed")
        if float(self.space.ben_tolerance).hex() != '0x1.ccccccccccccdp-1':
            raise ValueError("Scheduled reference ben_tolerance has changed")
        if float(self.space.expense_maint).hex() != '0x1.e000000000000p+5':
            raise ValueError("Scheduled reference expense_maint has changed")
        if float(self.space.expense_claim).hex() != '0x1.2c00000000000p+8':
            raise ValueError("Scheduled reference expense_claim has changed")
        if float(self.space.inflation_rate).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference inflation_rate has changed")
        if float(self.space.disc_rate).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference disc_rate has changed")

    cdef void check_ready(self) except *:
        if not self.ready:
            raise ValueError("Incomplete report binding")
        self.check_binding()

    def __init__(self, _c_Projection space not None):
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
        array = np.require(self.data.benefit_mth(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for benefit_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_benefit_mth = <const double *>&storage[0]
        array = np.require(self.data.benefit_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for benefit_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_benefit_pp_init = <const double *>&storage[0]
        array = np.require(self.data.cohort_share(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, 360, ):
            raise ValueError("Invalid table shape for cohort_share")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cohort_share = <const double *>&storage[0]
        self.book.v_cohort_z_last = self.data.cohort_z_last()
        array = np.require(self.data.cohort_z_max(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for cohort_z_max")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cohort_z_max = <const i64 *>&storage[0]
        array = np.require(self.data.duration_mth(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for duration_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_duration_mth = <const i64 *>&storage[0]
        array = np.require(self.data.entry_age(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for entry_age")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_entry_age = <const i64 *>&storage[0]
        array = np.require(self.data.escalation_rpi(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for escalation_rpi")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_escalation_rpi = <const i64 *>&storage[0]
        array = np.require(self.data.expiry_age(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for expiry_age")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_expiry_age = <const i64 *>&storage[0]
        array = np.require(self.data.inception_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (40, 70):
            raise ValueError("Invalid table shape for inception_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_inception_array = <const double *>&storage[0]
        array = np.require(self.data.inception_schedule(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for inception_schedule")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_inception_schedule = <const i64 *>&storage[0]
        self.book.v_lapse_last_year = self.data.lapse_last_year()
        array = np.require(self.data.lapse_rate_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (7,):
            raise ValueError("Invalid table shape for lapse_rate_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_lapse_rate_array = <const double *>&storage[0]
        self.book.v_mort_age_first = self.data.mort_age_first()
        self.book.v_mort_age_last = self.data.mort_age_last()
        array = np.require(self.data.mort_rate_sick_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (6,):
            raise ValueError("Invalid table shape for mort_rate_sick_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_rate_sick_array = <const double *>&storage[0]
        array = np.require(self.data.mort_schedule(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for mort_schedule")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_schedule = <const i64 *>&storage[0]
        array = np.require(self.data.mort_table_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (2, 76):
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
        array = np.require(self.data.pols_active_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for pols_active_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_pols_active_init = <const double *>&storage[0]
        array = np.require(self.data.premium_mth(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for premium_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium_mth = <const double *>&storage[0]
        array = np.require(self.data.premium_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for premium_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_premium_pp_init = <const double *>&storage[0]
        self.book.v_rate_age_first = self.data.rate_age_first()
        self.book.v_rate_age_last = self.data.rate_age_last()
        array = np.require(self.data.recovery_code(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for recovery_code")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_recovery_code = <const i64 *>&storage[0]
        array = np.require(self.data.recovery_rate_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (6,):
            raise ValueError("Invalid table shape for recovery_rate_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_recovery_rate_array = <const double *>&storage[0]
        self.book.v_termination_last_year = self.data.termination_last_year()
        array = np.empty((self.book.nrows, 626), dtype=np.float64)
        assumption = array
        self.owners.append(array)
        self.book.assumption_claim_surv_step = &assumption[0, 0]
        array = np.empty((self.book.nrows, 626), dtype=np.float64)
        assumption = array
        self.owners.append(array)
        self.book.assumption_rec_rate_mth = &assumption[0, 0]
        array = np.empty((self.book.nrows, 626), dtype=np.float64)
        assumption = array
        self.owners.append(array)
        self.book.assumption_mort_rate_sick_mth = &assumption[0, 0]
        bind_inputs(&self.book)
        self.ready = True

    def totals(self, i64 count):
        cdef State state
        cdef i64 item
        self.check_ready()
        if count < 0:
            raise ValueError("Negative policy count")
        out = np.zeros((9, 360), dtype=np.float64)
        cdef double[:, ::1] view = out
        for item in range(count):
            run_projection(&self.book, &state, item % self.book.nrows, 360, &view[0, 0], NULL)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        return out

    def shipped(self, bint include_decisions=False):
        cdef State state
        cdef i64 item
        cdef i64 *trace = NULL
        cdef i64[:, :, ::1] discrete
        self.check_ready()
        out = np.zeros((self.book.nrows, 9, 360), dtype=np.float64)
        cdef double[:, :, ::1] view = out
        if include_decisions:
            decisions = np.zeros((self.book.nrows, 3, 360), dtype=np.int64)
            discrete = decisions
        for item in range(self.book.nrows):
            if include_decisions and 3:
                trace = &discrete[item, 0, 0]
            run_projection(&self.book, &state, item, 360, &view[item, 0, 0], trace)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        if include_decisions:
            return out, decisions
        return out
