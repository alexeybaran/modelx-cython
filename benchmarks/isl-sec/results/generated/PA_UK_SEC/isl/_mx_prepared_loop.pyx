# cython: language_level=3, cdivision=True, boundscheck=False, wraparound=False
# distutils: language = c++
import numpy as np
from PA_UK_SEC_nomx_cy._mx_classes cimport _c_Projection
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
    const double * v_annual_income
    const double * v_annual_income_init
    const i64 * v_annuitant_age
    const double * v_cum_annuity_all_init
    const double * v_cum_annuity_pp_init
    const i64 * v_cum_annuity_pp_init_ok
    const i64 * v_death_mth_1
    const i64 * v_death_mth_1_ok
    const i64 * v_death_mth_2
    const i64 * v_death_mth_2_ok
    const i64 * v_dependant_age
    const double * v_dependant_pct
    const double * v_dependant_rating
    const i64 * v_dependant_rating_ok
    const i64 * v_duration_mth
    const double * v_escalation_rate
    const i64 * v_escalation_rate_ok
    const i64 * v_frequency
    const i64 * v_guarantee_months
    const i64 * v_has_escalation_type
    const i64 * v_has_mort_basis
    const i64 * v_has_timing
    const i64 * v_has_vp_basis
    const i64 * v_is_arrears
    const i64 * v_is_first_death
    const i64 * v_is_fixed
    const i64 * v_is_joint
    const i64 * v_is_level
    const i64 * v_is_lpi5
    const i64 * v_is_rpi_catchup
    const i64 * v_is_scenario
    const double * v_lives_if_init_1
    const double * v_lives_if_init_2
    const i64 * v_mort_age_first
    const i64 * v_mort_age_last
    const i64 * v_mort_schedule_1
    const i64 * v_mort_schedule_2
    const double * v_mort_table_array
    const i64 * v_overlap
    const i64 * v_overlap_ok
    const i64 * v_point_id
    const double * v_policy_count
    const i64 * v_proportion
    const double * v_purchase_price
    const i64 * v_purchase_price_ok
    const double * v_rating_multiplier
    const i64 * v_rating_multiplier_ok
    const double * v_rpi_peak_init
    const i64 * v_rpi_peak_init_ok
    const i64 * v_start_year
    const i64 * v_start_year_ok
    const double * v_vp_pct

from libc.math cimport erf, exp, log, sqrt
from libc.string cimport memset

cdef struct State:
    i64 length, err, cell_error
    i64 k_start_year
    bint ready_start_year
    bint k_is_scenario
    bint ready_is_scenario
    i64 k_duration_mth_init
    double k_policy_count
    double k_pols_if_init
    i64 k_guarantee_mths
    bint k_is_joint
    i64 k_horizon_mths
    i64 k_stop_mth
    bint k_is_rpi_catchup
    bint ready_is_rpi_catchup
    bint k_is_fixed
    bint ready_is_fixed
    bint k_is_lpi5
    bint ready_is_lpi5
    i64 k_proj_len
    bint ready_proj_len
    i64 k_policy_year_init
    double k_annual_income_first
    double k_cum_annuity_pp_init
    bint ready_cum_annuity_pp_init
    i64 k_payment_freq
    bint ready_payment_freq
    double k_escalation_rate
    bint ready_escalation_rate
    double k_annual_income_init
    bint ready_annual_income_init
    bint k_is_level
    bint ready_is_level
    double k_rpi_peak_init
    bint ready_rpi_peak_init
    bint k_is_arrears
    bint ready_is_arrears
    double k_annuitant_paid_open
    bint ready_annuitant_paid_open
    bint k_proportion
    bint ready_proportion
    i64 k_t_entry
    double k_dependant_pct
    double k_cum_annuity_all_init
    double k_vp_pct
    bint k_is_first_death
    bint ready_is_first_death
    bint k_overlap
    bint ready_overlap
    double k_purchase_price
    bint ready_purchase_price
    i64 v_duration_mth
    i64 v_duration
    i64 v_policy_year
    i64 r_policy_year[2]
    double v_lives_if_1
    double r_lives_if_1[16]
    double v_lives_if_2
    double r_lives_if_2[16]
    double v_pols_if
    double v_expenses
    double v_payment_factor_life
    bint done_payment_factor_life
    double v_payment_factor
    double r_payment_factor[1]
    double v_dependant_factor
    double r_dependant_factor[1]
    double v_annuity_payments
    double v_annuitant_paid
    double r_annuitant_paid[2]
    double v_cum_annuity_all
    double r_cum_annuity_all[16]
    double v_vp_balance
    double r_vp_balance[2]
    double v_lives_if_last
    double r_lives_if_last[2]
    double v_lives_death_last
    bint done_lives_death_last
    double v_lives_death_1
    bint done_lives_death_1
    double v_claims_VP
    double v_claims_PROP
    double v_claims_ALL
    double v_liability_cf
    double v_net_cf
    i64 time_pols_if_at_BEF_DECR
    double value_pols_if_at_BEF_DECR
    i64 time_age_2
    i64 value_age_2
    i64 time_age_1
    i64 value_age_1
    i64 time_calendar_year
    i64 value_calendar_year
    i64 time_overlap_gate
    double value_overlap_gate
    i64 time_is_payment_mth
    bint value_is_payment_mth
    i64 time_is_active
    bint value_is_active
    i64 time_mths_since_payment
    i64 value_mths_since_payment
    i64 time_annuity_pp
    double value_annuity_pp
    i64 time_next_payment_mth
    i64 value_next_payment_mth
    i64 time_certain_floor
    double value_certain_floor
    i64 time_improve_factor_2
    double value_improve_factor_2
    i64 time_mort_rate_2
    double value_mort_rate_2
    i64 time_mort_rate_1
    double value_mort_rate_1
    i64 time_inflation_factor
    double value_inflation_factor
    i64 time_improve_rate_2
    double value_improve_rate_2
    i64 time_mort_rate_base_2
    double value_mort_rate_base_2
    i64 time_improve_rate_1
    double value_improve_rate_1
    i64 time_mort_rate_base_1
    double value_mort_rate_base_1
    i64 time_improve_factor_1
    double value_improve_factor_1
    i64 time_mort_rate_mth_1
    double value_mort_rate_mth_1
    i64 time_payment_surv_mth
    i64 value_payment_surv_mth
    i64 time_mort_rate_mth_2
    double value_mort_rate_mth_2
    i64 time_pols_if_at_BEF_NB
    double value_pols_if_at_BEF_NB
    bint memo_valid_annual_income[118]
    double memo_value_annual_income[118]
    bint memo_valid_mort_rate_base_at[468]
    double memo_value_mort_rate_base_at[468]
    bint memo_valid_rpi_peak[117]
    double memo_value_rpi_peak[117]
    bint memo_valid_annuity_pp_pm[1394]
    double memo_value_annuity_pp_pm[1394]

cdef inline i64 h_policy_year(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_policy_year[month & 1]

cdef inline double h_lives_if_1(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_lives_if_1[month & 15]

cdef inline double h_lives_if_2(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_lives_if_2[month & 15]

cdef inline double h_payment_factor(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 0:
        s.err |= 16
        return 0
    return s.r_payment_factor[month & 0]

cdef inline double h_dependant_factor(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 0:
        s.err |= 16
        return 0
    return s.r_dependant_factor[month & 0]

cdef inline double h_annuitant_paid(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_annuitant_paid[month & 1]

cdef inline double h_cum_annuity_all(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 12:
        s.err |= 16
        return 0
    return s.r_cum_annuity_all[month & 15]

cdef inline double h_vp_balance(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_vp_balance[month & 1]

cdef inline double h_lives_if_last(State *s, i64 month, i64 latest) noexcept nogil:
    if month < 0 or month > latest or latest - month > 1:
        s.err |= 16
        return 0
    return s.r_lives_if_last[month & 1]
cdef inline i64 constant_start_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_start_year_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 1
        return 0
    return b.v_start_year[nd]

cdef inline i64 lazy_constant_start_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_start_year:
        s.k_start_year = constant_start_year(b, nd, s, 0)
        s.ready_start_year = True
    return s.k_start_year

cdef inline bint constant_is_scenario(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_mort_basis[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 2
        return 0
    return ((b.v_is_scenario[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_scenario(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_scenario:
        s.k_is_scenario = constant_is_scenario(b, nd, s, 0)
        s.ready_is_scenario = True
    return s.k_is_scenario

cdef inline i64 constant_duration_mth_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_duration_mth[nd]

cdef inline double constant_policy_count(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_policy_count[nd]

cdef inline double constant_pols_if_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((s.k_duration_mth_init) > (<i64>0)) else 0.0)

cdef inline i64 constant_guarantee_mths(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_guarantee_months[nd]

cdef inline bint constant_is_joint(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((b.v_is_joint[nd]) != (<i64>0))

cdef inline i64 constant_horizon_mths(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_youngest = 0
    l_youngest = call_keyed_age_at_entry(b, nd, s, t, <i64>1)
    if (s.k_is_joint and ((call_keyed_age_at_entry(b, nd, s, t, <i64>2)) < (l_youngest))):
        l_youngest = call_keyed_age_at_entry(b, nd, s, t, <i64>2)
    return (<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(<i64>115) - <u64>(l_youngest))))))

cdef inline i64 constant_stop_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_i(s.k_horizon_mths, s.k_guarantee_mths)

cdef inline bint constant_is_rpi_catchup(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_escalation_type[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 3
        return 0
    return ((b.v_is_rpi_catchup[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_rpi_catchup(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_rpi_catchup:
        s.k_is_rpi_catchup = constant_is_rpi_catchup(b, nd, s, 0)
        s.ready_is_rpi_catchup = True
    return s.k_is_rpi_catchup

cdef inline bint constant_is_fixed(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_escalation_type[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 4
        return 0
    return ((b.v_is_fixed[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_fixed(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_fixed:
        s.k_is_fixed = constant_is_fixed(b, nd, s, 0)
        s.ready_is_fixed = True
    return s.k_is_fixed

cdef inline bint constant_is_lpi5(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_escalation_type[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 5
        return 0
    return ((b.v_is_lpi5[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_lpi5(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_lpi5:
        s.k_is_lpi5 = constant_is_lpi5(b, nd, s, 0)
        s.ready_is_lpi5 = True
    return s.k_is_lpi5

cdef inline i64 constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_held = 0
    cdef i64 l_last = 0
    cdef i64 l_life = 0
    cdef i64 l_longest = 0
    cdef i64 l_n = 0
    if (not (((<i64>0) == (floordiv_i_(&s.err, <i64>0, <i64>1))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 6
        return 0
    for l_life in range(<i64>1, (<i64>3 if s.k_is_joint else <i64>2), 1):
        if ((call_keyed_age_at_entry(b, nd, s, t, l_life)) < (<i64>0)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 6
            return 0
    if (not (((<i64>115) == (floordiv_i_(&s.err, <i64>115, <i64>1))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 6
        return 0
    if (not (((<i64>116) == (floordiv_i_(&s.err, <i64>116, <i64>1))))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 6
        return 0
    if (not (lazy_constant_is_scenario(b, nd, s, 0))):
        for l_life in range(<i64>1, (<i64>3 if s.k_is_joint else <i64>2), 1):
            l_last = b.v_mort_age_last[1 * ix_(&s.err, call_keyed_mort_schedule(b, nd, s, t, l_life), 3)]
            if ((<i64>115) > ((<i64>(<u64>(l_last) + <u64>(<i64>1))))):
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 6
                return 0
    l_longest = <i64>1380
    if ((s.k_guarantee_mths) > (l_longest)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 6
        return 0
    l_held = <i64>1392
    if ((s.k_stop_mth) > (l_held)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 6
        return 0
    l_d = s.k_duration_mth_init
    l_n = (<i64>(<u64>(s.k_stop_mth) - <u64>(l_d)))
    if ((l_n) <= (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 6
        return 0
    if (((l_d) > (<i64>0)) and ((l_d) >= (s.k_guarantee_mths)) and (not (((call_keyed_lives_if_init(b, nd, s, t, <i64>1)) > (0.0)))) and (not ((s.k_is_joint and ((call_keyed_lives_if_init(b, nd, s, t, <i64>2)) > (0.0)))))):
        if ((s.k_guarantee_mths) > (<i64>0)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 6
            return 0
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 6
        return 0
    if (not (lazy_constant_is_scenario(b, nd, s, 0))):
        if (not (((<i64>2023) == (floordiv_i_(&s.err, <i64>2023, <i64>1))))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 6
            return 0
    if lazy_constant_is_fixed(b, nd, s, 0):
        pass
    if (lazy_constant_is_lpi5(b, nd, s, 0) or lazy_constant_is_rpi_catchup(b, nd, s, 0)):
        pass
    if lazy_constant_is_lpi5(b, nd, s, 0):
        pass
    return l_n

cdef inline i64 lazy_constant_proj_len(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_proj_len:
        s.k_proj_len = constant_proj_len(b, nd, s, 0)
        s.ready_proj_len = True
    return s.k_proj_len

cdef inline i64 constant_policy_year_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    l_d = s.k_duration_mth_init
    if ((l_d) > (<i64>0)):
        return (<i64>(<u64>(floordiv_i_(&s.err, (<i64>(<u64>(l_d) - <u64>(<i64>1))), <i64>12)) + <u64>(<i64>1)))
    return <i64>1

cdef inline double constant_annual_income_first(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_annual_income[nd]

cdef inline double constant_cum_annuity_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_cum_annuity_pp_init_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 7
        return 0
    return b.v_cum_annuity_pp_init[nd]

cdef inline double lazy_constant_cum_annuity_pp_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_cum_annuity_pp_init:
        s.k_cum_annuity_pp_init = constant_cum_annuity_pp_init(b, nd, s, 0)
        s.ready_cum_annuity_pp_init = True
    return s.k_cum_annuity_pp_init

cdef inline i64 constant_payment_freq(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (((b.v_frequency[nd]) == (<i64>12)) or ((b.v_frequency[nd]) == (<i64>4)) or ((b.v_frequency[nd]) == (<i64>2)) or ((b.v_frequency[nd]) == (<i64>1))):
        return b.v_frequency[nd]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 8
    return 0

cdef inline i64 lazy_constant_payment_freq(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_payment_freq:
        s.k_payment_freq = constant_payment_freq(b, nd, s, 0)
        s.ready_payment_freq = True
    return s.k_payment_freq

cdef inline double constant_escalation_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_v = 0
    if ((b.v_escalation_rate_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 9
        return 0
    l_v = b.v_escalation_rate[nd]
    if ((l_v) > (0.1)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 9
        return 0
    return l_v

cdef inline double lazy_constant_escalation_rate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_escalation_rate:
        s.k_escalation_rate = constant_escalation_rate(b, nd, s, 0)
        s.ready_escalation_rate = True
    return s.k_escalation_rate

cdef inline double constant_annual_income_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_income = 0
    cdef i64 l_y = 0
    if (lazy_constant_is_lpi5(b, nd, s, 0) or lazy_constant_is_rpi_catchup(b, nd, s, 0)):
        return b.v_annual_income_init[nd]
    l_income = s.k_annual_income_first
    if lazy_constant_is_fixed(b, nd, s, 0):
        for l_y in range(<i64>2, (<i64>(<u64>(s.k_policy_year_init) + <u64>(<i64>1))), 1):
            l_income = ((l_income) * (((1.0) + (lazy_constant_escalation_rate(b, nd, s, 0)))))
            if (not (((l_income) <= (1.7976931348623157e+308)))):
                s.err |= 8
                if not s.cell_error:
                    s.cell_error = 10
                return 0
    return l_income

cdef inline double lazy_constant_annual_income_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_annual_income_init:
        s.k_annual_income_init = constant_annual_income_init(b, nd, s, 0)
        s.ready_annual_income_init = True
    return s.k_annual_income_init

cdef inline bint constant_is_level(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_escalation_type[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 11
        return 0
    return ((b.v_is_level[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_level(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_level:
        s.k_is_level = constant_is_level(b, nd, s, 0)
        s.ready_is_level = True
    return s.k_is_level

cdef inline double constant_rpi_peak_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_rpi_peak_init_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 12
        return 0
    return b.v_rpi_peak_init[nd]

cdef inline double lazy_constant_rpi_peak_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_rpi_peak_init:
        s.k_rpi_peak_init = constant_rpi_peak_init(b, nd, s, 0)
        s.ready_rpi_peak_init = True
    return s.k_rpi_peak_init

cdef inline bint constant_is_arrears(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_timing[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 13
        return 0
    return ((b.v_is_arrears[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_arrears(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_arrears:
        s.k_is_arrears = constant_is_arrears(b, nd, s, 0)
        s.ready_is_arrears = True
    return s.k_is_arrears

cdef inline double constant_annuitant_paid_open(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_k = 0
    cdef i64 l_months = 0
    cdef double l_total = 0
    l_months = max_i(s.k_duration_mth_init, <i64>0)
    if ((l_months) == (<i64>0)):
        return 0.0
    if (lazy_constant_is_lpi5(b, nd, s, 0) or lazy_constant_is_rpi_catchup(b, nd, s, 0)):
        return lazy_constant_cum_annuity_pp_init(b, nd, s, 0)
    l_total = 0.0
    for l_k in range(<i64>0, l_months, 1):
        l_total = ((l_total) + (memo_call_keyed_annuity_pp_pm(b, nd, s, t, l_k)))
    return l_total

cdef inline double lazy_constant_annuitant_paid_open(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_annuitant_paid_open:
        s.k_annuitant_paid_open = constant_annuitant_paid_open(b, nd, s, 0)
        s.ready_annuitant_paid_open = True
    return s.k_annuitant_paid_open

cdef inline bint constant_proportion(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef bint l_v = 0
    l_v = ((b.v_proportion[nd]) != (<i64>0))
    if (l_v and (not (lazy_constant_is_arrears(b, nd, s, 0)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 14
        return 0
    return l_v

cdef inline bint lazy_constant_proportion(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_proportion:
        s.k_proportion = constant_proportion(b, nd, s, 0)
        s.ready_proportion = True
    return s.k_proportion

cdef inline i64 constant_t_entry(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_i(<i64>0, (<i64>(0 - <u64>(s.k_duration_mth_init))))

cdef inline double constant_dependant_pct(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (s.k_is_joint)):
        return 0.0
    return b.v_dependant_pct[nd]

cdef inline double constant_cum_annuity_all_init(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_cum_annuity_all_init[nd]

cdef inline double constant_vp_pct(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return b.v_vp_pct[nd]

cdef inline bint constant_is_first_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_has_vp_basis[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 15
        return 0
    return ((b.v_is_first_death[nd]) != (<i64>0))

cdef inline bint lazy_constant_is_first_death(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_is_first_death:
        s.k_is_first_death = constant_is_first_death(b, nd, s, 0)
        s.ready_is_first_death = True
    return s.k_is_first_death

cdef inline bint constant_overlap(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_overlap_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 16
        return 0
    return ((b.v_overlap[nd]) != (<i64>0))

cdef inline bint lazy_constant_overlap(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_overlap:
        s.k_overlap = constant_overlap(b, nd, s, 0)
        s.ready_overlap = True
    return s.k_overlap

cdef inline double constant_purchase_price(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if ((b.v_purchase_price_ok[nd]) == (<i64>0)):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 17
        return 0
    return b.v_purchase_price[nd]

cdef inline double lazy_constant_purchase_price(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.ready_purchase_price:
        s.k_purchase_price = constant_purchase_price(b, nd, s, 0)
        s.ready_purchase_price = True
    return s.k_purchase_price

cdef inline i64 phase_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline i64 phase_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, s.v_duration_mth, <i64>12)

cdef inline i64 phase_policy_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.v_duration) + <u64>(<i64>1)))

cdef inline double phase_lives_if_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    if ((t) < (s.k_t_entry)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return call_keyed_lives_if_init(b, nd, s, t, <i64>1)
    if lazy_constant_is_scenario(b, nd, s, 0):
        l_d = call_keyed_death_mth(b, nd, s, t, <i64>1)
        return (0.0 if (((l_d) >= (<i64>0)) and ((s.v_duration_mth) > (l_d))) else 1.0)
    if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
        return call_keyed_lives_if_py_1(b, nd, s, t, s.v_policy_year, <i64>1)
    return ((h_lives_if_1(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) * (((1.0) - (call_pure_mort_rate_mth_1(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))

cdef inline double phase_lives_if_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_d = 0
    if (not (s.k_is_joint)):
        return 0.0
    if ((t) < (s.k_t_entry)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return call_keyed_lives_if_init(b, nd, s, t, <i64>2)
    if lazy_constant_is_scenario(b, nd, s, 0):
        l_d = call_keyed_death_mth(b, nd, s, t, <i64>2)
        return (0.0 if (((l_d) >= (<i64>0)) and ((s.v_duration_mth) > (l_d))) else 1.0)
    if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
        return call_keyed_lives_if_py_2(b, nd, s, t, s.v_policy_year, <i64>2)
    return ((h_lives_if_2(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) * (((1.0) - (call_pure_mort_rate_mth_2(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))))))

cdef inline double phase_pols_if(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_la = 0
    cdef double l_obligation = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_la = s.v_lives_if_1
    l_obligation = max_d(cached_certain_floor(b, nd, s, t), l_la)
    if ((s.k_dependant_pct) > (0.0)):
        l_obligation = ((l_obligation) + (((((1.0) - (l_la))) * (s.v_lives_if_2))))
    return ((cached_pols_if_at_BEF_DECR(b, nd, s, t)) * (min_d(1.0, l_obligation)))

cdef inline double phase_expenses(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_cost = 0
    l_cost = ((((2.5) * (cached_inflation_factor(b, nd, s, t)))) * (s.v_pols_if))
    if (not (((l_cost) <= (1.7976931348623157e+308)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 18
        return 0
    return l_cost

cdef inline double phase_payment_factor_life(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return h_lives_if_1(s, cached_payment_surv_mth(b, nd, s, t), t + (1))

cdef inline double conditional_payment_factor_life(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_payment_factor_life:
        s.v_payment_factor_life = phase_payment_factor_life(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_payment_factor_life = True
    return s.v_payment_factor_life

cdef inline double phase_payment_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return max_d(cached_certain_floor(b, nd, s, t), conditional_payment_factor_life(b, nd, s, t + (0)))

cdef inline double phase_dependant_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_s = 0
    if ((not (s.k_is_joint)) or (not (cached_is_active(b, nd, s, t)))):
        return 0.0
    l_s = cached_payment_surv_mth(b, nd, s, t)
    return ((((((s.k_dependant_pct) * (((1.0) - (h_lives_if_1(s, l_s, t + (1))))))) * (h_lives_if_2(s, l_s, t + (1))))) * (cached_overlap_gate(b, nd, s, t)))

cdef inline double phase_annuity_payments(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((cached_pols_if_at_BEF_DECR(b, nd, s, t)) * (cached_annuity_pp(b, nd, s, t)))) * (((s.v_payment_factor) + (s.v_dependant_factor))))

cdef inline double phase_annuitant_paid(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_total = 0
    if ((t) < (s.k_t_entry)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        l_total = lazy_constant_annuitant_paid_open(b, nd, s, 0)
    else:
        l_total = ((h_annuitant_paid(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (memo_call_keyed_annuity_pp_pm(b, nd, s, t, (<i64>(<u64>(s.v_duration_mth) - <u64>(<i64>1))))))
    if (not (((l_total) <= (1.7976931348623157e+308)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 19
        return 0
    return l_total

cdef inline double phase_cum_annuity_all(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_paid = 0
    cdef double l_total = 0
    if ((t) < (s.k_t_entry)):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return s.k_cum_annuity_all_init
    if ((mod_i_(&s.err, s.v_duration_mth, <i64>12)) == (<i64>0)):
        l_total = call_keyed_cum_annuity_all_py(b, nd, s, t, s.v_policy_year)
    else:
        l_paid = ((call_pure_annuity_pp(b, nd, s, (<i64>(<u64>(t) - <u64>(<i64>1))))) * (((s.v_payment_factor) + (s.v_dependant_factor))))
        l_total = ((h_cum_annuity_all(s, (<i64>(<u64>(t) - <u64>(<i64>1))), t + (0))) + (l_paid))
    if (not (((l_total) <= (1.7976931348623157e+308)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 20
        return 0
    return l_total

cdef inline double phase_vp_balance(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_paid = 0
    if (((s.k_vp_pct) <= (0.0)) or ((t) < (s.k_t_entry))):
        return 0.0
    if lazy_constant_is_first_death(b, nd, s, 0):
        l_paid = s.v_annuitant_paid
    else:
        l_paid = s.v_cum_annuity_all
    return max_d(0.0, ((((s.k_vp_pct) * (lazy_constant_purchase_price(b, nd, s, 0)))) - (l_paid)))

cdef inline double phase_lives_if_last(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_la = 0
    cdef double l_ld = 0
    l_la = s.v_lives_if_1
    if (not (s.k_is_joint)):
        return l_la
    l_ld = s.v_lives_if_2
    return ((((l_la) + (l_ld))) - (((l_la) * (l_ld))))

cdef inline double phase_lives_death_last(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return ((h_lives_if_last(s, t, t + (1))) - (s.v_lives_if_last))

cdef inline double conditional_lives_death_last(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_lives_death_last:
        s.v_lives_death_last = phase_lives_death_last(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_lives_death_last = True
    return s.v_lives_death_last

cdef inline double phase_lives_death_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return ((h_lives_if_1(s, t, t + (1))) - (s.v_lives_if_1))

cdef inline double conditional_lives_death_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if not s.done_lives_death_1:
        s.v_lives_death_1 = phase_lives_death_1(b, nd, s, t) if 0 <= t < s.length else 0
        s.done_lives_death_1 = True
    return s.v_lives_death_1

cdef inline double phase_claims_VP(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_density = 0
    cdef i64 l_measured_at = 0
    if ((not (cached_is_active(b, nd, s, t))) or ((s.k_vp_pct) <= (0.0))):
        return 0.0
    l_density = (conditional_lives_death_1(b, nd, s, t + (0)) if lazy_constant_is_first_death(b, nd, s, 0) else conditional_lives_death_last(b, nd, s, t + (0)))
    l_measured_at = ((<i64>(<u64>(t) + <u64>(<i64>1))) if ((not (lazy_constant_is_arrears(b, nd, s, 0))) and cached_is_payment_mth(b, nd, s, t)) else t)
    return ((((cached_pols_if_at_BEF_DECR(b, nd, s, t)) * (l_density))) * (h_vp_balance(s, l_measured_at, t + (1))))

cdef inline double phase_claims_PROP(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_accrual = 0
    cdef double l_instalment = 0
    if ((not (cached_is_active(b, nd, s, t))) or (not (lazy_constant_proportion(b, nd, s, 0)))):
        return 0.0
    if ((cached_next_payment_mth(b, nd, s, t)) < (<i64>0)):
        return 0.0
    l_accrual = divc_d_(&s.err, (((<double>(cached_mths_since_payment(b, nd, s, t)))) + (0.5)), divc_d_(&s.err, 12.0, (<double>(lazy_constant_payment_freq(b, nd, s, 0)))))
    l_instalment = divc_d_(&s.err, memo_call_keyed_annual_income(b, nd, s, t, h_policy_year(s, t, t + (1))), (<double>(lazy_constant_payment_freq(b, nd, s, 0))))
    return ((((((cached_pols_if_at_BEF_DECR(b, nd, s, t)) * (conditional_lives_death_1(b, nd, s, t + (0))))) * (l_accrual))) * (l_instalment))

cdef inline double phase_claims_ALL(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((0.0) + (s.v_claims_VP))) + (s.v_claims_PROP))

cdef inline double phase_liability_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((((s.v_annuity_payments) + (s.v_claims_ALL))) + (s.v_expenses))

cdef inline double phase_net_cf(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (-(s.v_liability_cf))

cdef inline i64 call_pure_duration_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(s.k_duration_mth_init) + <u64>(t)))

cdef inline double call_pure_pols_new_biz(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (s.k_policy_count if ((call_pure_duration_mth(b, nd, s, t)) == (<i64>0)) else 0.0)

cdef inline double call_pure_pols_if_at_BEF_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((cached_pols_if_at_BEF_NB(b, nd, s, t)) + (call_pure_pols_new_biz(b, nd, s, t)))

cdef inline double cached_pols_if_at_BEF_DECR(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_pols_if_at_BEF_DECR != t:
        s.value_pols_if_at_BEF_DECR = call_pure_pols_if_at_BEF_DECR(b, nd, s, t)
        s.time_pols_if_at_BEF_DECR = t
    return s.value_pols_if_at_BEF_DECR

cdef inline i64 call_pure_duration(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return floordiv_i_(&s.err, call_pure_duration_mth(b, nd, s, t), <i64>12)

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

cdef inline i64 call_pure_calendar_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (<i64>(<u64>(lazy_constant_start_year(b, nd, s, 0)) + <u64>(call_pure_duration(b, nd, s, t))))

cdef inline i64 cached_calendar_year(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_calendar_year != t:
        s.value_calendar_year = call_pure_calendar_year(b, nd, s, t)
        s.time_calendar_year = t
    return s.value_calendar_year

cdef inline double call_pure_overlap_gate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    if (lazy_constant_overlap(b, nd, s, 0) or ((call_pure_duration_mth(b, nd, s, t)) >= (s.k_guarantee_mths))):
        return 1.0
    return 0.0

cdef inline double cached_overlap_gate(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_overlap_gate != t:
        s.value_overlap_gate = call_pure_overlap_gate(b, nd, s, t)
        s.time_overlap_gate = t
    return s.value_overlap_gate

cdef inline bint call_pure_is_payment_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (cached_is_active(b, nd, s, t) and call_keyed_is_payment_pm(b, nd, s, t, call_pure_duration_mth(b, nd, s, t)))

cdef inline bint cached_is_payment_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_is_payment_mth != t:
        s.value_is_payment_mth = call_pure_is_payment_mth(b, nd, s, t)
        s.time_is_payment_mth = t
    return s.value_is_payment_mth

cdef inline bint call_pure_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return (((<i64>0) <= (call_pure_duration_mth(b, nd, s, t))) and ((call_pure_duration_mth(b, nd, s, t)) < (s.k_stop_mth)))

cdef inline bint cached_is_active(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_is_active != t:
        s.value_is_active = call_pure_is_active(b, nd, s, t)
        s.time_is_active = t
    return s.value_is_active

cdef inline i64 call_pure_mths_since_payment(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_k = 0
    cdef i64 l_last = 0
    cdef i64 l_step = 0
    if (not (cached_is_active(b, nd, s, t))):
        return <i64>0
    l_k = call_pure_duration_mth(b, nd, s, t)
    l_step = floordiv_i_(&s.err, <i64>12, lazy_constant_payment_freq(b, nd, s, 0))
    if ((l_k) <= (<i64>0)):
        return <i64>0
    l_last = (<i64>(<u64>(floordiv_i_(&s.err, l_k, l_step)) * <u64>(l_step)))
    return max_i(<i64>0, (<i64>(<u64>(l_k) - <u64>(l_last))))

cdef inline i64 cached_mths_since_payment(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mths_since_payment != t:
        s.value_mths_since_payment = call_pure_mths_since_payment(b, nd, s, t)
        s.time_mths_since_payment = t
    return s.value_mths_since_payment

cdef inline double call_pure_annuity_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return memo_call_keyed_annuity_pp_pm(b, nd, s, t, call_pure_duration_mth(b, nd, s, t))

cdef inline double cached_annuity_pp(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_annuity_pp != t:
        s.value_annuity_pp = call_pure_annuity_pp(b, nd, s, t)
        s.time_annuity_pp = t
    return s.value_annuity_pp

cdef inline i64 call_pure_next_payment_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_k = 0
    cdef i64 l_nxt = 0
    cdef i64 l_step = 0
    if (not (cached_is_active(b, nd, s, t))):
        return <i64>-1
    l_k = call_pure_duration_mth(b, nd, s, t)
    l_step = floordiv_i_(&s.err, <i64>12, lazy_constant_payment_freq(b, nd, s, 0))
    if lazy_constant_is_arrears(b, nd, s, 0):
        l_nxt = (<i64>(<u64>(l_k) + <u64>((<i64>(<u64>((<i64>(<u64>(l_step) - <u64>(<i64>1)))) - <u64>(mod_i_(&s.err, l_k, l_step)))))))
    else:
        l_nxt = (<i64>(<u64>(l_k) + <u64>(mod_i_(&s.err, (<i64>(<u64>(l_step) - <u64>(mod_i_(&s.err, l_k, l_step)))), l_step))))
    if ((l_nxt) >= (s.k_stop_mth)):
        return <i64>-1
    return l_nxt

cdef inline i64 cached_next_payment_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_next_payment_mth != t:
        s.value_next_payment_mth = call_pure_next_payment_mth(b, nd, s, t)
        s.time_next_payment_mth = t
    return s.value_next_payment_mth

cdef inline double call_pure_certain_floor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    return (1.0 if ((call_pure_duration_mth(b, nd, s, t)) < (s.k_guarantee_mths)) else 0.0)

cdef inline double cached_certain_floor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_certain_floor != t:
        s.value_certain_floor = call_pure_certain_floor(b, nd, s, t)
        s.time_certain_floor = t
    return s.value_certain_floor

cdef inline double call_pure_improve_factor_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_factor = 0
    cdef i64 l_k = 0
    cdef double l_rate = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_k = (<i64>(<u64>(cached_calendar_year(b, nd, s, t)) - <u64>(<i64>2023)))
    l_rate = cached_improve_rate_2(b, nd, s, t)
    l_base = ((1.0) - (l_rate))
    l_factor = pow_d_(&s.err, l_base, (<double>(l_k)))
    if (((((l_factor) - (l_factor))) != (0.0)) and ((((l_base) - (l_base))) == (0.0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 21
        return 0
    if (not (((l_factor) <= (1.7976931348623157e+308)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 21
        return 0
    return l_factor

cdef inline double cached_improve_factor_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_improve_factor_2 != t:
        s.value_improve_factor_2 = call_pure_improve_factor_2(b, nd, s, t)
        s.time_improve_factor_2 = t
    return s.value_improve_factor_2

cdef inline double call_pure_mort_rate_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_q = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_q = ((cached_mort_rate_base_2(b, nd, s, t)) * (cached_improve_factor_2(b, nd, s, t)))
    return min_d(((call_keyed_rating_factor(b, nd, s, t, <i64>2)) * (l_q)), 1.0)

cdef inline double cached_mort_rate_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_2 != t:
        s.value_mort_rate_2 = call_pure_mort_rate_2(b, nd, s, t)
        s.time_mort_rate_2 = t
    return s.value_mort_rate_2

cdef inline double call_pure_mort_rate_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_q = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_q = ((cached_mort_rate_base_1(b, nd, s, t)) * (cached_improve_factor_1(b, nd, s, t)))
    return min_d(((call_keyed_rating_factor(b, nd, s, t, <i64>1)) * (l_q)), 1.0)

cdef inline double cached_mort_rate_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_1 != t:
        s.value_mort_rate_1 = call_pure_mort_rate_1(b, nd, s, t)
        s.time_mort_rate_1 = t
    return s.value_mort_rate_1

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
            s.cell_error = 22
        return 0
    if (not (((l_factor) <= (1.7976931348623157e+308)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 22
        return 0
    return l_factor

cdef inline double cached_inflation_factor(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_inflation_factor != t:
        s.value_inflation_factor = call_pure_inflation_factor(b, nd, s, t)
        s.time_inflation_factor = t
    return s.value_inflation_factor

cdef inline double call_pure_improve_rate_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_span = 0
    cdef i64 l_x = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_x = cached_age_2(b, nd, s, t)
    if (((<double>(l_x))) <= (90.0)):
        return 0.0125
    if (((<double>(l_x))) >= (110.0)):
        return 0.0
    l_span = 20.0
    return divc_d_(&s.err, ((0.0125) * (((110.0) - ((<double>(l_x)))))), l_span)

cdef inline double cached_improve_rate_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_improve_rate_2 != t:
        s.value_improve_rate_2 = call_pure_improve_rate_2(b, nd, s, t)
        s.time_improve_rate_2 = t
    return s.value_improve_rate_2

cdef inline double call_pure_mort_rate_base_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_x = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_x = cached_age_2(b, nd, s, t)
    if ((l_x) >= (<i64>115)):
        return 1.0
    return ((memo_call_keyed_mort_rate_base_at(b, nd, s, t, l_x, <i64>2)) * (0.8))

cdef inline double cached_mort_rate_base_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_base_2 != t:
        s.value_mort_rate_base_2 = call_pure_mort_rate_base_2(b, nd, s, t)
        s.time_mort_rate_base_2 = t
    return s.value_mort_rate_base_2

cdef inline double call_pure_improve_rate_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_span = 0
    cdef i64 l_x = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_x = cached_age_1(b, nd, s, t)
    if (((<double>(l_x))) <= (90.0)):
        return 0.0125
    if (((<double>(l_x))) >= (110.0)):
        return 0.0
    l_span = 20.0
    return divc_d_(&s.err, ((0.0125) * (((110.0) - ((<double>(l_x)))))), l_span)

cdef inline double cached_improve_rate_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_improve_rate_1 != t:
        s.value_improve_rate_1 = call_pure_improve_rate_1(b, nd, s, t)
        s.time_improve_rate_1 = t
    return s.value_improve_rate_1

cdef inline double call_pure_mort_rate_base_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef i64 l_x = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_x = cached_age_1(b, nd, s, t)
    if ((l_x) >= (<i64>115)):
        return 1.0
    return ((memo_call_keyed_mort_rate_base_at(b, nd, s, t, l_x, <i64>1)) * (0.8))

cdef inline double cached_mort_rate_base_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_base_1 != t:
        s.value_mort_rate_base_1 = call_pure_mort_rate_base_1(b, nd, s, t)
        s.time_mort_rate_base_1 = t
    return s.value_mort_rate_base_1

cdef inline double call_pure_improve_factor_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    cdef double l_base = 0
    cdef double l_factor = 0
    cdef i64 l_k = 0
    cdef double l_rate = 0
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    l_k = (<i64>(<u64>(cached_calendar_year(b, nd, s, t)) - <u64>(<i64>2023)))
    l_rate = cached_improve_rate_1(b, nd, s, t)
    l_base = ((1.0) - (l_rate))
    l_factor = pow_d_(&s.err, l_base, (<double>(l_k)))
    if (((((l_factor) - (l_factor))) != (0.0)) and ((((l_base) - (l_base))) == (0.0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 23
        return 0
    if (not (((l_factor) <= (1.7976931348623157e+308)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 23
        return 0
    return l_factor

cdef inline double cached_improve_factor_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_improve_factor_1 != t:
        s.value_improve_factor_1 = call_pure_improve_factor_1(b, nd, s, t)
        s.time_improve_factor_1 = t
    return s.value_improve_factor_1

cdef inline double call_pure_mort_rate_mth_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (cached_mort_rate_1(b, nd, s, t))), 0.08333333333333333)))

cdef inline double cached_mort_rate_mth_1(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_mth_1 != t:
        s.value_mort_rate_mth_1 = call_pure_mort_rate_mth_1(b, nd, s, t)
        s.time_mort_rate_mth_1 = t
    return s.value_mort_rate_mth_1

cdef inline i64 call_pure_payment_surv_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((<i64>(<u64>(t) + <u64>(<i64>1))) if lazy_constant_is_arrears(b, nd, s, 0) else t)

cdef inline i64 cached_payment_surv_mth(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_payment_surv_mth != t:
        s.value_payment_surv_mth = call_pure_payment_surv_mth(b, nd, s, t)
        s.time_payment_surv_mth = t
    return s.value_payment_surv_mth

cdef inline double call_pure_mort_rate_mth_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    return ((1.0) - (pow_d_(&s.err, ((1.0) - (cached_mort_rate_2(b, nd, s, t))), 0.08333333333333333)))

cdef inline double cached_mort_rate_mth_2(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_mort_rate_mth_2 != t:
        s.value_mort_rate_mth_2 = call_pure_mort_rate_mth_2(b, nd, s, t)
        s.time_mort_rate_mth_2 = t
    return s.value_mort_rate_mth_2

cdef inline double call_pure_pols_if_at_BEF_NB(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if (not (cached_is_active(b, nd, s, t))):
        return 0.0
    if ((t) == (s.k_t_entry)):
        return s.k_pols_if_init
    return s.k_policy_count

cdef inline double cached_pols_if_at_BEF_NB(Book *b, i64 nd, State *s, i64 t) noexcept nogil:
    if s.time_pols_if_at_BEF_NB != t:
        s.value_pols_if_at_BEF_NB = call_pure_pols_if_at_BEF_NB(b, nd, s, t)
        s.time_pols_if_at_BEF_NB = t
    return s.value_pols_if_at_BEF_NB

cdef inline i64 call_keyed_age_at_entry(Book *b, i64 nd, State *s, i64 t, i64 p_life) noexcept nogil:
    if ((p_life) == (<i64>1)):
        return b.v_annuitant_age[nd]
    if (((p_life) == (<i64>2)) and s.k_is_joint):
        return b.v_dependant_age[nd]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 24
    return 0

cdef inline i64 call_keyed_mort_schedule(Book *b, i64 nd, State *s, i64 t, i64 p_life) noexcept nogil:
    if ((p_life) == (<i64>1)):
        if ((b.v_mort_schedule_1[nd]) == (<i64>0)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 25
            return 0
        return b.v_mort_schedule_1[nd]
    if (((p_life) == (<i64>2)) and s.k_is_joint):
        if ((b.v_mort_schedule_2[nd]) == (<i64>0)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 25
            return 0
        return b.v_mort_schedule_2[nd]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 25
    return 0

cdef inline double call_keyed_lives_if_init(Book *b, i64 nd, State *s, i64 t, i64 p_life) noexcept nogil:
    if ((p_life) == (<i64>1)):
        return b.v_lives_if_init_1[nd]
    if ((p_life) == (<i64>2)):
        return b.v_lives_if_init_2[nd]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 26
    return 0

cdef inline double call_keyed_annual_income(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_isl_i = 0
    cdef i64 l_isl_base = 0
    cdef double l_isl_prior = 0
    l_isl_base = p_y
    l_isl_prior = 0.0
    while call_keyed_isl_need_annual_income(b, nd, s, t, l_isl_base):
        if (0 <= (<i64>(<u64>(l_isl_base) - <u64>(<i64>1))) < 118 and s.memo_valid_annual_income[(<i64>(<u64>(l_isl_base) - <u64>(<i64>1)))]):
            l_isl_prior = s.memo_value_annual_income[(<i64>(<u64>(l_isl_base) - <u64>(<i64>1)))]
            break
        l_isl_base = (<i64>(<u64>(l_isl_base) - <u64>(<i64>1)))
    for l_isl_i in range(l_isl_base, p_y, 1):
        l_isl_prior = call_keyed_isl_step_annual_income(b, nd, s, t, l_isl_i, l_isl_prior)
        if 0 <= l_isl_i < 118:
            s.memo_value_annual_income[l_isl_i] = l_isl_prior
            s.memo_valid_annual_income[l_isl_i] = True
    return call_keyed_isl_step_annual_income(b, nd, s, t, p_y, l_isl_prior)

cdef inline double memo_call_keyed_annual_income(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 offset
    if not (0 <= p_y < 118):
        return call_keyed_annual_income(b, nd, s, t, p_y)
    offset = p_y * 1
    if not s.memo_valid_annual_income[offset]:
        s.memo_value_annual_income[offset] = call_keyed_annual_income(b, nd, s, t, p_y)
        s.memo_valid_annual_income[offset] = True
    return s.memo_value_annual_income[offset]

cdef inline i64 call_keyed_death_mth(Book *b, i64 nd, State *s, i64 t, i64 p_life) noexcept nogil:
    if ((p_life) == (<i64>1)):
        if ((b.v_death_mth_1_ok[nd]) == (<i64>0)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 27
            return 0
        return b.v_death_mth_1[nd]
    if ((p_life) == (<i64>2)):
        if ((b.v_death_mth_2_ok[nd]) == (<i64>0)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 27
            return 0
        return b.v_death_mth_2[nd]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 27
    return 0

cdef inline double call_keyed_lives_if_py_1(Book *b, i64 nd, State *s, i64 t, i64 p_y, i64 p_life) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_first = 0
    cdef i64 l_last = 0
    cdef i64 l_s = 0
    l_d = s.k_duration_mth_init
    l_first = max_i(s.k_t_entry, (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>2))))))) - <u64>(l_d))))
    l_last = (<i64>(<u64>((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>1))))))) - <u64>(<i64>1)))) - <u64>(l_d)))
    for l_s in range(l_first, l_last, 1):
        h_lives_if_1(s, l_s, t + (0))
    return ((h_lives_if_1(s, l_last, t + (0))) * (((1.0) - (call_pure_mort_rate_mth_1(b, nd, s, l_last)))))

cdef inline double call_keyed_rating_factor(Book *b, i64 nd, State *s, i64 t, i64 p_life) noexcept nogil:
    if ((p_life) == (<i64>1)):
        if ((b.v_rating_multiplier_ok[nd]) == (<i64>0)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 28
            return 0
        return b.v_rating_multiplier[nd]
    if (((p_life) == (<i64>2)) and s.k_is_joint):
        if ((b.v_dependant_rating_ok[nd]) == (<i64>0)):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 28
            return 0
        return b.v_dependant_rating[nd]
    s.err |= 8
    if not s.cell_error:
        s.cell_error = 28
    return 0

cdef inline double call_keyed_mort_rate_base_at(Book *b, i64 nd, State *s, i64 t, i64 p_x, i64 p_life) noexcept nogil:
    cdef i64 l_s = 0
    l_s = call_keyed_mort_schedule(b, nd, s, t, p_life)
    if (((p_x) < (b.v_mort_age_first[1 * ix_(&s.err, l_s, 3)])) or ((p_x) > (b.v_mort_age_last[1 * ix_(&s.err, l_s, 3)]))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 29
        return 0
    return b.v_mort_table_array[1 * ix_(&s.err, l_s, 3) + 1 * 3 * ix_(&s.err, p_x, 116)]

cdef inline double memo_call_keyed_mort_rate_base_at(Book *b, i64 nd, State *s, i64 t, i64 p_x, i64 p_life) noexcept nogil:
    cdef i64 offset
    if not (0 <= p_x < 117 and 0 <= p_life < 4):
        return call_keyed_mort_rate_base_at(b, nd, s, t, p_x, p_life)
    offset = p_x * 4 + p_life * 1
    if not s.memo_valid_mort_rate_base_at[offset]:
        s.memo_value_mort_rate_base_at[offset] = call_keyed_mort_rate_base_at(b, nd, s, t, p_x, p_life)
        s.memo_valid_mort_rate_base_at[offset] = True
    return s.memo_value_mort_rate_base_at[offset]

cdef inline double call_keyed_annual_income_refusal(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef double l_income = 0
    cdef double l_step = 0
    if ((p_y) <= (<i64>1)):
        return s.k_annual_income_first
    if lazy_constant_is_level(b, nd, s, 0):
        return s.k_annual_income_first
    if ((p_y) == (s.k_policy_year_init)):
        return lazy_constant_annual_income_init(b, nd, s, 0)
    if lazy_constant_is_fixed(b, nd, s, 0):
        l_income = ((memo_call_keyed_annual_income(b, nd, s, t, (<i64>(<u64>(p_y) - <u64>(<i64>1))))) * (((1.0) + (lazy_constant_escalation_rate(b, nd, s, 0)))))
        if (not (((l_income) <= (1.7976931348623157e+308)))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 30
            return 0
        return l_income
    if lazy_constant_is_lpi5(b, nd, s, 0):
        l_step = min_d(0.05, max_d(0.0, 0.03))
        l_income = ((memo_call_keyed_annual_income(b, nd, s, t, (<i64>(<u64>(p_y) - <u64>(<i64>1))))) * (((1.0) + (l_step))))
        if (not (((l_income) <= (1.7976931348623157e+308)))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 30
            return 0
        return l_income
    l_income = divc_d_(&s.err, ((lazy_constant_annual_income_init(b, nd, s, 0)) * (memo_call_keyed_rpi_peak(b, nd, s, t, (<i64>(<u64>(p_y) - <u64>(<i64>1)))))), lazy_constant_rpi_peak_init(b, nd, s, 0))
    if (not (((l_income) <= (1.7976931348623157e+308)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 30
        return 0
    return l_income

cdef inline double call_keyed_rpi_peak(Book *b, i64 nd, State *s, i64 t, i64 p_a) noexcept nogil:
    cdef i64 l_isl_i = 0
    cdef i64 l_isl_base = 0
    cdef double l_isl_prior = 0
    l_isl_base = p_a
    l_isl_prior = 0.0
    while call_keyed_isl_need_rpi_peak(b, nd, s, t, l_isl_base):
        if (0 <= (<i64>(<u64>(l_isl_base) - <u64>(<i64>1))) < 117 and s.memo_valid_rpi_peak[(<i64>(<u64>(l_isl_base) - <u64>(<i64>1)))]):
            l_isl_prior = s.memo_value_rpi_peak[(<i64>(<u64>(l_isl_base) - <u64>(<i64>1)))]
            break
        l_isl_base = (<i64>(<u64>(l_isl_base) - <u64>(<i64>1)))
    for l_isl_i in range(l_isl_base, p_a, 1):
        l_isl_prior = call_keyed_isl_step_rpi_peak(b, nd, s, t, l_isl_i, l_isl_prior)
        if 0 <= l_isl_i < 117:
            s.memo_value_rpi_peak[l_isl_i] = l_isl_prior
            s.memo_valid_rpi_peak[l_isl_i] = True
    return call_keyed_isl_step_rpi_peak(b, nd, s, t, p_a, l_isl_prior)

cdef inline double memo_call_keyed_rpi_peak(Book *b, i64 nd, State *s, i64 t, i64 p_a) noexcept nogil:
    cdef i64 offset
    if not (0 <= p_a < 117):
        return call_keyed_rpi_peak(b, nd, s, t, p_a)
    offset = p_a * 1
    if not s.memo_valid_rpi_peak[offset]:
        s.memo_value_rpi_peak[offset] = call_keyed_rpi_peak(b, nd, s, t, p_a)
        s.memo_valid_rpi_peak[offset] = True
    return s.memo_value_rpi_peak[offset]

cdef inline double call_keyed_rpi_index(Book *b, i64 nd, State *s, i64 t, i64 p_a) noexcept nogil:
    cdef double l_base = 0
    cdef double l_index = 0
    cdef i64 l_n = 0
    l_base = 1.03
    l_n = (<i64>(<u64>(p_a) - <u64>((<i64>(<u64>(s.k_policy_year_init) - <u64>(<i64>1))))))
    l_index = pow_d_(&s.err, l_base, (<double>(l_n)))
    if (((((l_index) - (l_index))) != (0.0)) and ((((l_base) - (l_base))) == (0.0))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 31
        return 0
    if (not (((l_index) <= (1.7976931348623157e+308)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 31
        return 0
    return l_index

cdef inline bint call_keyed_is_payment_pm(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef i64 l_step = 0
    if ((p_k) < (<i64>0)):
        return False
    l_step = floordiv_i_(&s.err, <i64>12, lazy_constant_payment_freq(b, nd, s, 0))
    if lazy_constant_is_arrears(b, nd, s, 0):
        return ((mod_i_(&s.err, (<i64>(<u64>(p_k) + <u64>(<i64>1))), l_step)) == (<i64>0))
    return ((mod_i_(&s.err, p_k, l_step)) == (<i64>0))

cdef inline double call_keyed_cum_annuity_all_py(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_first = 0
    cdef i64 l_last = 0
    cdef double l_paid = 0
    cdef i64 l_s = 0
    l_d = s.k_duration_mth_init
    l_first = max_i(s.k_t_entry, (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>2))))))) - <u64>(l_d))))
    l_last = (<i64>(<u64>((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>1))))))) - <u64>(<i64>1)))) - <u64>(l_d)))
    for l_s in range(l_first, l_last, 1):
        h_cum_annuity_all(s, l_s, t + (0))
    l_paid = ((call_pure_annuity_pp(b, nd, s, l_last)) * (((h_payment_factor(s, l_last, t + (-1))) + (h_dependant_factor(s, l_last, t + (-1))))))
    return ((h_cum_annuity_all(s, l_last, t + (0))) + (l_paid))

cdef inline double call_keyed_lives_if_py_2(Book *b, i64 nd, State *s, i64 t, i64 p_y, i64 p_life) noexcept nogil:
    cdef i64 l_d = 0
    cdef i64 l_first = 0
    cdef i64 l_last = 0
    cdef i64 l_s = 0
    l_d = s.k_duration_mth_init
    l_first = max_i(s.k_t_entry, (<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>2))))))) - <u64>(l_d))))
    l_last = (<i64>(<u64>((<i64>(<u64>((<i64>(<u64>(<i64>12) * <u64>((<i64>(<u64>(p_y) - <u64>(<i64>1))))))) - <u64>(<i64>1)))) - <u64>(l_d)))
    for l_s in range(l_first, l_last, 1):
        h_lives_if_2(s, l_s, t + (0))
    return ((h_lives_if_2(s, l_last, t + (0))) * (((1.0) - (call_pure_mort_rate_mth_2(b, nd, s, l_last)))))

cdef inline double call_keyed_annuity_pp_pm(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    if (not (call_keyed_is_payment_pm(b, nd, s, t, p_k))):
        return 0.0
    return divc_d_(&s.err, memo_call_keyed_annual_income(b, nd, s, t, (<i64>(<u64>(floordiv_i_(&s.err, p_k, <i64>12)) + <u64>(<i64>1)))), (<double>(lazy_constant_payment_freq(b, nd, s, 0))))

cdef inline double memo_call_keyed_annuity_pp_pm(Book *b, i64 nd, State *s, i64 t, i64 p_k) noexcept nogil:
    cdef i64 offset
    if not (0 <= p_k < 1394):
        return call_keyed_annuity_pp_pm(b, nd, s, t, p_k)
    offset = p_k * 1
    if not s.memo_valid_annuity_pp_pm[offset]:
        s.memo_value_annuity_pp_pm[offset] = call_keyed_annuity_pp_pm(b, nd, s, t, p_k)
        s.memo_valid_annuity_pp_pm[offset] = True
    return s.memo_value_annuity_pp_pm[offset]

cdef inline double call_keyed_isl_step_rpi_peak(Book *b, i64 nd, State *s, i64 t, i64 p_a, double p_isl_prior) noexcept nogil:
    if ((p_a) <= ((<i64>(<u64>(s.k_policy_year_init) - <u64>(<i64>1))))):
        return lazy_constant_rpi_peak_init(b, nd, s, 0)
    return max_d(p_isl_prior, call_keyed_rpi_index(b, nd, s, t, p_a))

cdef inline bint call_keyed_isl_need_rpi_peak(Book *b, i64 nd, State *s, i64 t, i64 p_a) noexcept nogil:
    if ((p_a) <= ((<i64>(<u64>(s.k_policy_year_init) - <u64>(<i64>1))))):
        return False
    return True

cdef inline double call_keyed_isl_step_annual_income(Book *b, i64 nd, State *s, i64 t, i64 p_y, double p_isl_prior) noexcept nogil:
    cdef double l_income = 0
    cdef double l_step = 0
    if ((p_y) <= (<i64>1)):
        return s.k_annual_income_first
    if lazy_constant_is_level(b, nd, s, 0):
        return s.k_annual_income_first
    if ((p_y) == (s.k_policy_year_init)):
        return lazy_constant_annual_income_init(b, nd, s, 0)
    if lazy_constant_is_fixed(b, nd, s, 0):
        l_income = ((p_isl_prior) * (((1.0) + (lazy_constant_escalation_rate(b, nd, s, 0)))))
    else:
        if lazy_constant_is_lpi5(b, nd, s, 0):
            l_step = min_d(0.05, max_d(0.0, 0.03))
            l_income = ((p_isl_prior) * (((1.0) + (l_step))))
        else:
            l_income = divc_d_(&s.err, ((lazy_constant_annual_income_init(b, nd, s, 0)) * (memo_call_keyed_rpi_peak(b, nd, s, t, (<i64>(<u64>(p_y) - <u64>(<i64>1)))))), lazy_constant_rpi_peak_init(b, nd, s, 0))
    if (not (((l_income) <= (1.7976931348623157e+308)))):
        return call_keyed_isl_step_annual_income_refusal(b, nd, s, t, p_y, p_isl_prior)
    return l_income

cdef inline bint call_keyed_isl_need_annual_income(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef double l_income = 0
    cdef double l_step = 0
    if ((p_y) <= (<i64>1)):
        return False
    if lazy_constant_is_level(b, nd, s, 0):
        return False
    if ((p_y) == (s.k_policy_year_init)):
        return False
    if lazy_constant_is_fixed(b, nd, s, 0):
        return True
    else:
        if lazy_constant_is_lpi5(b, nd, s, 0):
            l_step = min_d(0.05, max_d(0.0, 0.03))
            return True
        else:
            l_income = divc_d_(&s.err, ((lazy_constant_annual_income_init(b, nd, s, 0)) * (memo_call_keyed_rpi_peak(b, nd, s, t, (<i64>(<u64>(p_y) - <u64>(<i64>1)))))), lazy_constant_rpi_peak_init(b, nd, s, 0))
    if (not (((l_income) <= (1.7976931348623157e+308)))):
        return call_keyed_isl_need_annual_income_refusal(b, nd, s, t, p_y)
    return False

cdef inline double call_keyed_isl_step_annual_income_refusal(Book *b, i64 nd, State *s, i64 t, i64 p_y, double p_isl_prior) noexcept nogil:
    cdef double l_income = 0
    cdef double l_step = 0
    if ((p_y) <= (<i64>1)):
        return s.k_annual_income_first
    if lazy_constant_is_level(b, nd, s, 0):
        return s.k_annual_income_first
    if ((p_y) == (s.k_policy_year_init)):
        return lazy_constant_annual_income_init(b, nd, s, 0)
    if lazy_constant_is_fixed(b, nd, s, 0):
        l_income = ((p_isl_prior) * (((1.0) + (lazy_constant_escalation_rate(b, nd, s, 0)))))
        if (not (((l_income) <= (1.7976931348623157e+308)))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 30
            return 0
        return l_income
    if lazy_constant_is_lpi5(b, nd, s, 0):
        l_step = min_d(0.05, max_d(0.0, 0.03))
        l_income = ((p_isl_prior) * (((1.0) + (l_step))))
        if (not (((l_income) <= (1.7976931348623157e+308)))):
            s.err |= 8
            if not s.cell_error:
                s.cell_error = 30
            return 0
        return l_income
    l_income = divc_d_(&s.err, ((lazy_constant_annual_income_init(b, nd, s, 0)) * (memo_call_keyed_rpi_peak(b, nd, s, t, (<i64>(<u64>(p_y) - <u64>(<i64>1)))))), lazy_constant_rpi_peak_init(b, nd, s, 0))
    if (not (((l_income) <= (1.7976931348623157e+308)))):
        s.err |= 8
        if not s.cell_error:
            s.cell_error = 30
        return 0
    return l_income

cdef inline bint call_keyed_isl_need_annual_income_refusal(Book *b, i64 nd, State *s, i64 t, i64 p_y) noexcept nogil:
    cdef double l_income = 0
    cdef double l_step = 0
    if ((p_y) <= (<i64>1)):
        return False
    if lazy_constant_is_level(b, nd, s, 0):
        return False
    if ((p_y) == (s.k_policy_year_init)):
        return False
    if lazy_constant_is_fixed(b, nd, s, 0):
        return True
    if lazy_constant_is_lpi5(b, nd, s, 0):
        l_step = min_d(0.05, max_d(0.0, 0.03))
        return True
    l_income = divc_d_(&s.err, ((lazy_constant_annual_income_init(b, nd, s, 0)) * (memo_call_keyed_rpi_peak(b, nd, s, t, (<i64>(<u64>(p_y) - <u64>(<i64>1)))))), lazy_constant_rpi_peak_init(b, nd, s, 0))
    if (not (((l_income) <= (1.7976931348623157e+308)))):
        return False
    return False

cdef inline void initialize(Book *b, i64 nd, State *s, i64 horizon) noexcept nogil:
    s.err = 0
    s.cell_error = 0
    s.time_pols_if_at_BEF_DECR = -1
    s.time_age_2 = -1
    s.time_age_1 = -1
    s.time_calendar_year = -1
    s.time_overlap_gate = -1
    s.time_is_payment_mth = -1
    s.time_is_active = -1
    s.time_mths_since_payment = -1
    s.time_annuity_pp = -1
    s.time_next_payment_mth = -1
    s.time_certain_floor = -1
    s.time_improve_factor_2 = -1
    s.time_mort_rate_2 = -1
    s.time_mort_rate_1 = -1
    s.time_inflation_factor = -1
    s.time_improve_rate_2 = -1
    s.time_mort_rate_base_2 = -1
    s.time_improve_rate_1 = -1
    s.time_mort_rate_base_1 = -1
    s.time_improve_factor_1 = -1
    s.time_mort_rate_mth_1 = -1
    s.time_payment_surv_mth = -1
    s.time_mort_rate_mth_2 = -1
    s.time_pols_if_at_BEF_NB = -1
    memset(&s.memo_valid_annual_income[0], 0, sizeof(s.memo_valid_annual_income))
    memset(&s.memo_valid_mort_rate_base_at[0], 0, sizeof(s.memo_valid_mort_rate_base_at))
    memset(&s.memo_valid_rpi_peak[0], 0, sizeof(s.memo_valid_rpi_peak))
    memset(&s.memo_valid_annuity_pp_pm[0], 0, sizeof(s.memo_valid_annuity_pp_pm))
    s.ready_start_year = False
    s.ready_is_scenario = False
    s.ready_is_rpi_catchup = False
    s.ready_is_fixed = False
    s.ready_is_lpi5 = False
    s.ready_proj_len = False
    s.ready_cum_annuity_pp_init = False
    s.ready_payment_freq = False
    s.ready_escalation_rate = False
    s.ready_annual_income_init = False
    s.ready_is_level = False
    s.ready_rpi_peak_init = False
    s.ready_is_arrears = False
    s.ready_annuitant_paid_open = False
    s.ready_proportion = False
    s.ready_is_first_death = False
    s.ready_overlap = False
    s.ready_purchase_price = False
    s.k_duration_mth_init = constant_duration_mth_init(b, nd, s, 0)
    s.k_policy_count = constant_policy_count(b, nd, s, 0)
    s.k_pols_if_init = constant_pols_if_init(b, nd, s, 0)
    s.k_guarantee_mths = constant_guarantee_mths(b, nd, s, 0)
    s.k_is_joint = constant_is_joint(b, nd, s, 0)
    s.k_horizon_mths = constant_horizon_mths(b, nd, s, 0)
    s.k_stop_mth = constant_stop_mth(b, nd, s, 0)
    s.k_policy_year_init = constant_policy_year_init(b, nd, s, 0)
    s.k_annual_income_first = constant_annual_income_first(b, nd, s, 0)
    s.k_t_entry = constant_t_entry(b, nd, s, 0)
    s.k_dependant_pct = constant_dependant_pct(b, nd, s, 0)
    s.k_cum_annuity_all_init = constant_cum_annuity_all_init(b, nd, s, 0)
    s.k_vp_pct = constant_vp_pct(b, nd, s, 0)
    s.length = lazy_constant_proj_len(b, nd, s, 0)
    if not 0 <= s.length <= horizon:
        s.err |= 32


cdef inline void report_boundary(State *s, i64 tick, i64 horizon, double *out) noexcept nogil:
    if 0 <= tick - 1 < s.length:
        out[0 * horizon + tick - 1] += s.v_pols_if
    if 0 <= tick - 1 < s.length:
        out[1 * horizon + tick - 1] += s.v_annuity_payments
    if 0 <= tick - 1 < s.length:
        out[2 * horizon + tick - 1] += s.v_claims_VP
    if 0 <= tick - 1 < s.length:
        out[3 * horizon + tick - 1] += s.v_claims_PROP
    if 0 <= tick - 1 < s.length:
        out[4 * horizon + tick - 1] += s.v_expenses
    if 0 <= tick - 1 < s.length:
        out[5 * horizon + tick - 1] += s.v_liability_cf
    if 0 <= tick - 1 < s.length:
        out[6 * horizon + tick - 1] += s.v_net_cf

cdef inline void decisions_boundary(State *s, i64 tick, i64 horizon, i64 *out) noexcept nogil:
    if 0 <= tick - 0 < s.length:
        out[0 * horizon + tick - 0] = s.v_duration_mth
    if 0 <= tick - 0 < s.length:
        out[1 * horizon + tick - 0] = s.v_duration
    if 0 <= tick - 0 < s.length:
        out[2 * horizon + tick - 0] = s.v_policy_year

cdef void project(Book *b, State *s, i64 nd, i64 horizon, double *out,
                  i64 *decisions) noexcept nogil:
    cdef i64 t, _mx_loop_N, _mx_loop_c0
    initialize(b, nd, s, horizon)
    if s.err:
        return
    _mx_loop_N = s.length
    for _mx_loop_c0 in range(0, _mx_loop_N + 1, 1):
        s.done_lives_death_1 = False
        s.done_lives_death_last = False
        s.done_payment_factor_life = False
        t = _mx_loop_c0
        s.v_duration_mth = phase_duration_mth(b, nd, s, t)
        t = _mx_loop_c0
        s.v_duration = phase_duration(b, nd, s, t)
        t = _mx_loop_c0
        s.v_policy_year = phase_policy_year(b, nd, s, t)
        s.r_policy_year[t & 1] = s.v_policy_year
        t = _mx_loop_c0
        s.v_lives_if_1 = phase_lives_if_1(b, nd, s, t)
        s.r_lives_if_1[t & 15] = s.v_lives_if_1
        t = _mx_loop_c0
        s.v_lives_if_2 = phase_lives_if_2(b, nd, s, t)
        s.r_lives_if_2[t & 15] = s.v_lives_if_2
        if (_mx_loop_c0 >= 1):
            t = (_mx_loop_c0 - 1)
            s.v_pols_if = phase_pols_if(b, nd, s, t)
            t = (_mx_loop_c0 - 1)
            s.v_expenses = phase_expenses(b, nd, s, t)
            t = (_mx_loop_c0 - 1)
            s.v_payment_factor = phase_payment_factor(b, nd, s, t)
            s.r_payment_factor[t & 0] = s.v_payment_factor
            t = (_mx_loop_c0 - 1)
            s.v_dependant_factor = phase_dependant_factor(b, nd, s, t)
            s.r_dependant_factor[t & 0] = s.v_dependant_factor
            t = (_mx_loop_c0 - 1)
            s.v_annuity_payments = phase_annuity_payments(b, nd, s, t)
        else:
            s.v_pols_if = 0
            s.v_expenses = 0
            s.v_payment_factor = 0
            s.v_dependant_factor = 0
            s.v_annuity_payments = 0
        t = _mx_loop_c0
        s.v_annuitant_paid = phase_annuitant_paid(b, nd, s, t)
        s.r_annuitant_paid[t & 1] = s.v_annuitant_paid
        t = _mx_loop_c0
        s.v_cum_annuity_all = phase_cum_annuity_all(b, nd, s, t)
        s.r_cum_annuity_all[t & 15] = s.v_cum_annuity_all
        t = _mx_loop_c0
        s.v_vp_balance = phase_vp_balance(b, nd, s, t)
        s.r_vp_balance[t & 1] = s.v_vp_balance
        t = _mx_loop_c0
        s.v_lives_if_last = phase_lives_if_last(b, nd, s, t)
        s.r_lives_if_last[t & 1] = s.v_lives_if_last
        if (_mx_loop_c0 >= 1):
            t = (_mx_loop_c0 - 1)
            s.v_claims_VP = phase_claims_VP(b, nd, s, t)
            t = (_mx_loop_c0 - 1)
            s.v_claims_PROP = phase_claims_PROP(b, nd, s, t)
            t = (_mx_loop_c0 - 1)
            s.v_claims_ALL = phase_claims_ALL(b, nd, s, t)
            t = (_mx_loop_c0 - 1)
            s.v_liability_cf = phase_liability_cf(b, nd, s, t)
            t = (_mx_loop_c0 - 1)
            s.v_net_cf = phase_net_cf(b, nd, s, t)
        else:
            s.v_claims_VP = 0
            s.v_claims_PROP = 0
            s.v_claims_ALL = 0
            s.v_liability_cf = 0
            s.v_net_cf = 0
        report_boundary(s, _mx_loop_c0, horizon, out)
        if decisions != NULL:
            decisions_boundary(s, _mx_loop_c0, horizon, decisions)

ctypedef void (*ProjectionFn)(Book *, State *, i64, i64, double *, i64 *) noexcept nogil
cdef volatile ProjectionFn run_projection = project

QUANTITIES = ('pols_if', 'annuity_payments', 'claims_vp', 'claims_prop', 'expenses', 'liability_cf', 'net_cf')
DECISIONS = ('duration_mth', 'duration', 'policy_year')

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
        if self.space.VP != 0:
            raise ValueError("Scheduled reference VP has changed")
        if self.space.PROP != 1:
            raise ValueError("Scheduled reference PROP has changed")
        if self.space.ANNUITANT != 2:
            raise ValueError("Scheduled reference ANNUITANT has changed")
        if self.space.ALL != 3:
            raise ValueError("Scheduled reference ALL has changed")
        if self.space.issue_age_min != 0:
            raise ValueError("Scheduled reference issue_age_min has changed")
        if self.space.omega_age != 115:
            raise ValueError("Scheduled reference omega_age has changed")
        if self.space.omega_age_max != 116:
            raise ValueError("Scheduled reference omega_age_max has changed")
        if self.space.mort_table_year != 2023:
            raise ValueError("Scheduled reference mort_table_year has changed")
        if float(self.space.annuitant_adj).hex() != '0x1.999999999999ap-1':
            raise ValueError("Scheduled reference annuitant_adj has changed")
        if float(self.space.improve_rate_base).hex() != '0x1.999999999999ap-7':
            raise ValueError("Scheduled reference improve_rate_base has changed")
        if float(self.space.improve_flat_age).hex() != '0x1.6800000000000p+6':
            raise ValueError("Scheduled reference improve_flat_age has changed")
        if float(self.space.improve_taper_age).hex() != '0x1.b800000000000p+6':
            raise ValueError("Scheduled reference improve_taper_age has changed")
        if float(self.space.rpi_rate).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference rpi_rate has changed")
        if float(self.space.esc_fixed_cap).hex() != '0x1.999999999999ap-4':
            raise ValueError("Scheduled reference esc_fixed_cap has changed")
        if float(self.space.esc_lpi_cap).hex() != '0x1.999999999999ap-5':
            raise ValueError("Scheduled reference esc_lpi_cap has changed")
        if float(self.space.expense_maint).hex() != '0x1.e000000000000p+4':
            raise ValueError("Scheduled reference expense_maint has changed")
        if float(self.space.inflation_rate).hex() != '0x1.eb851eb851eb8p-6':
            raise ValueError("Scheduled reference inflation_rate has changed")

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
        array = np.require(self.data.annual_income(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for annual_income")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_annual_income = <const double *>&storage[0]
        array = np.require(self.data.annual_income_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for annual_income_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_annual_income_init = <const double *>&storage[0]
        array = np.require(self.data.annuitant_age(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for annuitant_age")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_annuitant_age = <const i64 *>&storage[0]
        array = np.require(self.data.cum_annuity_all_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for cum_annuity_all_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cum_annuity_all_init = <const double *>&storage[0]
        array = np.require(self.data.cum_annuity_pp_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for cum_annuity_pp_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cum_annuity_pp_init = <const double *>&storage[0]
        array = np.require(self.data.cum_annuity_pp_init_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for cum_annuity_pp_init_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_cum_annuity_pp_init_ok = <const i64 *>&storage[0]
        array = np.require(self.data.death_mth_1(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for death_mth_1")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_death_mth_1 = <const i64 *>&storage[0]
        array = np.require(self.data.death_mth_1_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for death_mth_1_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_death_mth_1_ok = <const i64 *>&storage[0]
        array = np.require(self.data.death_mth_2(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for death_mth_2")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_death_mth_2 = <const i64 *>&storage[0]
        array = np.require(self.data.death_mth_2_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for death_mth_2_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_death_mth_2_ok = <const i64 *>&storage[0]
        array = np.require(self.data.dependant_age(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for dependant_age")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_dependant_age = <const i64 *>&storage[0]
        array = np.require(self.data.dependant_pct(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for dependant_pct")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_dependant_pct = <const double *>&storage[0]
        array = np.require(self.data.dependant_rating(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for dependant_rating")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_dependant_rating = <const double *>&storage[0]
        array = np.require(self.data.dependant_rating_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for dependant_rating_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_dependant_rating_ok = <const i64 *>&storage[0]
        array = np.require(self.data.duration_mth(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for duration_mth")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_duration_mth = <const i64 *>&storage[0]
        array = np.require(self.data.escalation_rate(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for escalation_rate")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_escalation_rate = <const double *>&storage[0]
        array = np.require(self.data.escalation_rate_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for escalation_rate_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_escalation_rate_ok = <const i64 *>&storage[0]
        array = np.require(self.data.frequency(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for frequency")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_frequency = <const i64 *>&storage[0]
        array = np.require(self.data.guarantee_months(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for guarantee_months")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_guarantee_months = <const i64 *>&storage[0]
        array = np.require(self.data.has_escalation_type(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for has_escalation_type")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_has_escalation_type = <const i64 *>&storage[0]
        array = np.require(self.data.has_mort_basis(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for has_mort_basis")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_has_mort_basis = <const i64 *>&storage[0]
        array = np.require(self.data.has_timing(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for has_timing")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_has_timing = <const i64 *>&storage[0]
        array = np.require(self.data.has_vp_basis(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for has_vp_basis")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_has_vp_basis = <const i64 *>&storage[0]
        array = np.require(self.data.is_arrears(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_arrears")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_arrears = <const i64 *>&storage[0]
        array = np.require(self.data.is_first_death(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_first_death")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_first_death = <const i64 *>&storage[0]
        array = np.require(self.data.is_fixed(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_fixed")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_fixed = <const i64 *>&storage[0]
        array = np.require(self.data.is_joint(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_joint")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_joint = <const i64 *>&storage[0]
        array = np.require(self.data.is_level(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_level")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_level = <const i64 *>&storage[0]
        array = np.require(self.data.is_lpi5(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_lpi5")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_lpi5 = <const i64 *>&storage[0]
        array = np.require(self.data.is_rpi_catchup(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_rpi_catchup")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_rpi_catchup = <const i64 *>&storage[0]
        array = np.require(self.data.is_scenario(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for is_scenario")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_is_scenario = <const i64 *>&storage[0]
        array = np.require(self.data.lives_if_init_1(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for lives_if_init_1")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_lives_if_init_1 = <const double *>&storage[0]
        array = np.require(self.data.lives_if_init_2(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for lives_if_init_2")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_lives_if_init_2 = <const double *>&storage[0]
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
        array = np.require(self.data.mort_schedule_1(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for mort_schedule_1")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_schedule_1 = <const i64 *>&storage[0]
        array = np.require(self.data.mort_schedule_2(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for mort_schedule_2")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_schedule_2 = <const i64 *>&storage[0]
        array = np.require(self.data.mort_table_array(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (3, 116):
            raise ValueError("Invalid table shape for mort_table_array")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_mort_table_array = <const double *>&storage[0]
        array = np.require(self.data.overlap(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for overlap")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_overlap = <const i64 *>&storage[0]
        array = np.require(self.data.overlap_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for overlap_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_overlap_ok = <const i64 *>&storage[0]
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
        array = np.require(self.data.proportion(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for proportion")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_proportion = <const i64 *>&storage[0]
        array = np.require(self.data.purchase_price(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for purchase_price")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_purchase_price = <const double *>&storage[0]
        array = np.require(self.data.purchase_price_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for purchase_price_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_purchase_price_ok = <const i64 *>&storage[0]
        array = np.require(self.data.rating_multiplier(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for rating_multiplier")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_rating_multiplier = <const double *>&storage[0]
        array = np.require(self.data.rating_multiplier_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for rating_multiplier_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_rating_multiplier_ok = <const i64 *>&storage[0]
        array = np.require(self.data.rpi_peak_init(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for rpi_peak_init")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_rpi_peak_init = <const double *>&storage[0]
        array = np.require(self.data.rpi_peak_init_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for rpi_peak_init_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_rpi_peak_init_ok = <const i64 *>&storage[0]
        array = np.require(self.data.start_year(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for start_year")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_start_year = <const i64 *>&storage[0]
        array = np.require(self.data.start_year_ok(), dtype='int64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for start_year_ok")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_start_year_ok = <const i64 *>&storage[0]
        array = np.require(self.data.vp_pct(), dtype='float64', requirements=("F", "A"))
        if tuple(np.shape(array)) != (self.book.nrows, ):
            raise ValueError("Invalid table shape for vp_pct")
        storage = array.ravel(order="F").view(np.uint8)
        self.owners.append(storage)
        self.book.v_vp_pct = <const double *>&storage[0]
        self.ready = True

    def totals(self, i64 count):
        cdef State state
        cdef i64 item
        self.check_ready()
        if count < 0:
            raise ValueError("Negative policy count")
        out = np.zeros((7, 649), dtype=np.float64)
        cdef double[:, ::1] view = out
        for item in range(count):
            run_projection(&self.book, &state, item % self.book.nrows, 649, &view[0, 0], NULL)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        return out

    def shipped(self, bint include_decisions=False):
        cdef State state
        cdef i64 item
        cdef i64 *trace = NULL
        cdef i64[:, :, ::1] discrete
        self.check_ready()
        out = np.zeros((self.book.nrows, 7, 649), dtype=np.float64)
        cdef double[:, :, ::1] view = out
        if include_decisions:
            decisions = np.zeros((self.book.nrows, 3, 649), dtype=np.int64)
            discrete = decisions
        for item in range(self.book.nrows):
            if include_decisions and 3:
                trace = &discrete[item, 0, 0]
            run_projection(&self.book, &state, item, 649, &view[item, 0, 0], trace)
            if state.err:
                raise ValueError((item, state.err, state.cell_error))
        if include_decisions:
            return out, decisions
        return out
