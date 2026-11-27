//! Proportional-fair (PF) single-user MIMO scheduler reference implementation.
//!
//! Follows `PFSchedulerSUMIMO` in `python/sionna_rs/sys/scheduling.py` and
//! Sionna 2.2.1's `sionna/sys/scheduling.py` (Jalali et al., 2000):
//! - Exponentially discounted average throughput:
//!   `T_t(u) = beta * T_{t-1}(u) + (1 - beta) * R_t(u)`
//! - PF metric per resource element and user:
//!   `M_t(re, u) = R_tilde_t(re, u) / max(T_t(u), 1e-12)`
//! - Each resource element is assigned to `argmax_u M_t(re, u)` (first index on
//!   ties), broadcast across all `num_streams_per_ut` spatial streams.

/// Floor applied to the denominator `T_t(u)` to prevent division by zero.
pub const EPS: f64 = 1e-12;

/// Computes one batch element's proportional-fair scheduling decision.
///
/// Layouts (row-major):
/// - `rate_last_slot`: `[num_ut]`;
/// - `rate_achievable_curr_slot`: `[num_ofdm_sym, num_subcarriers, num_ut]`;
/// - `rate_achieved_past_in`: `[num_ut]`;
/// - `is_scheduled`: `[num_ofdm_sym, num_subcarriers, num_ut, num_streams_per_ut]`
///   (`0` or `1`);
/// - `rate_achieved_past_out`: `[num_ut]`;
/// - `pf_metric`: `[num_ofdm_sym, num_subcarriers, num_ut]`.
#[allow(clippy::too_many_arguments)]
pub fn pf_schedule_sumimo_sample(
    rate_last_slot: &[f64],
    rate_achievable_curr_slot: &[f64],
    rate_achieved_past_in: &[f64],
    beta: f64,
    num_ofdm_sym: usize,
    num_subcarriers: usize,
    num_ut: usize,
    num_streams_per_ut: usize,
    is_scheduled: &mut [u8],
    rate_achieved_past_out: &mut [f64],
    pf_metric: &mut [f64],
) {
    let num_re = num_ofdm_sym * num_subcarriers;
    assert_eq!(rate_last_slot.len(), num_ut);
    assert_eq!(rate_achieved_past_in.len(), num_ut);
    assert_eq!(rate_achieved_past_out.len(), num_ut);
    assert_eq!(rate_achievable_curr_slot.len(), num_re * num_ut);
    assert_eq!(pf_metric.len(), num_re * num_ut);
    assert_eq!(is_scheduled.len(), num_re * num_ut * num_streams_per_ut);

    // 1. Update discounted average achieved rate per user.
    let one_minus_beta = 1.0 - beta;
    for u in 0..num_ut {
        rate_achieved_past_out[u] =
            beta * rate_achieved_past_in[u] + one_minus_beta * rate_last_slot[u];
    }

    if num_ut == 0 {
        return;
    }

    // 2. Compute PF metric and select the winning user per resource element.
    for re in 0..num_re {
        let re_off = re * num_ut;
        let mut best_u = 0usize;
        let mut best_val = f64::NEG_INFINITY;

        for u in 0..num_ut {
            let denom = rate_achieved_past_out[u].max(EPS);
            let m = rate_achievable_curr_slot[re_off + u] / denom;
            pf_metric[re_off + u] = m;
            if u == 0 || m > best_val {
                best_val = m;
                best_u = u;
            }
        }

        // 3. Broadcast one-hot scheduling mask across spatial streams.
        let sched_base = re_off * num_streams_per_ut;
        for u in 0..num_ut {
            let v = u8::from(u == best_u);
            let start = sched_base + u * num_streams_per_ut;
            is_scheduled[start..start + num_streams_per_ut].fill(v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_ema_metric_and_stream_broadcast() {
        let rate_last = [2.0, 0.0, 4.0];
        let past_in = [1.0, 1.0, 1.0];
        let beta = 0.8;
        // past_out = [0.8 + 0.4, 0.8 + 0.0, 0.8 + 0.8] = [1.2, 0.8, 1.6]
        // 2 REs (1 OFDM sym x 2 subcarriers), 3 UTs, 2 streams per UT:
        let rate_curr = [
            1.2, 1.6, 1.6, // RE 0 -> metrics [1.0, 2.0, 1.0] -> UT 1 wins
            3.6, 0.8, 3.2, // RE 1 -> metrics [3.0, 1.0, 2.0] -> UT 0 wins
        ];
        let mut is_sched = vec![0u8; 2 * 3 * 2];
        let mut past_out = vec![0.0; 3];
        let mut pf_metric = vec![0.0; 2 * 3];

        pf_schedule_sumimo_sample(
            &rate_last,
            &rate_curr,
            &past_in,
            beta,
            1,
            2,
            3,
            2,
            &mut is_sched,
            &mut past_out,
            &mut pf_metric,
        );

        let expected_past = [1.2, 0.8, 1.6];
        for (a, b) in past_out.iter().zip(expected_past) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }

        let expected_metric = [1.0, 2.0, 1.0, 3.0, 1.0, 2.0];
        for (a, b) in pf_metric.iter().zip(expected_metric) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }

        #[rustfmt::skip]
        let expected_sched = vec![
            0, 0,  1, 1,  0, 0, // RE 0: UT 1 scheduled on both streams
            1, 1,  0, 0,  0, 0, // RE 1: UT 0 scheduled on both streams
        ];
        assert_eq!(is_sched, expected_sched);
    }

    #[test]
    fn ties_pick_first_user_like_argmax() {
        let rate_last = [1.0, 1.0, 1.0];
        let past_in = [1.0, 1.0, 1.0];
        let rate_curr = [5.0, 5.0, 5.0];
        let mut is_sched = vec![0u8; 3];
        let mut past_out = vec![0.0; 3];
        let mut pf_metric = vec![0.0; 3];

        pf_schedule_sumimo_sample(
            &rate_last,
            &rate_curr,
            &past_in,
            0.5,
            1,
            1,
            3,
            1,
            &mut is_sched,
            &mut past_out,
            &mut pf_metric,
        );

        assert_eq!(is_sched, vec![1, 0, 0]);
    }

    #[test]
    fn zero_past_rate_uses_epsilon_floor() {
        let rate_last = [0.0, 0.0];
        let past_in = [0.0, 0.0];
        let rate_curr = [0.0, 1.0];
        let mut is_sched = vec![0u8; 2];
        let mut past_out = vec![0.0; 2];
        let mut pf_metric = vec![0.0; 2];

        pf_schedule_sumimo_sample(
            &rate_last,
            &rate_curr,
            &past_in,
            0.9,
            1,
            1,
            2,
            1,
            &mut is_sched,
            &mut past_out,
            &mut pf_metric,
        );

        assert!(pf_metric.iter().all(|v| v.is_finite()));
        assert_eq!(pf_metric[0], 0.0);
        assert!((pf_metric[1] - 1.0 / EPS).abs() < 1e-3);
        assert_eq!(is_sched, vec![0, 1]);
    }
}
