//! Alpha-fair downlink transmit power control via fused KKT nested bisection.
//!
//! Follows `downlink_fair_power_control` in Sionna 2.2.1's
//! `sionna/sys/power_control.py` and `python/sionna_rs/sys/power_control.py`
//! (Mo & Walrand, 2000).
//!
//! For a single base station serving `U` users with allocated resource elements
//! `r_u`, linear pathloss `PL_u`, interference-plus-noise `I_u` [W], maximum BS
//! power `P_max` [W], guaranteed power ratio `rho` in `[0, 1]`, and fairness
//! parameter `f >= 0`:
//!
//!   max_p  sum_u g^(f)(r_u * ln(1 + p_u * q_u))
//!   s.t.   sum_u r_u * p_u = P_max
//!          r_u * p_u >= rho * P_max / U_sched
//!
//! where `q_u = 1 / (PL_u * I_u)` is the effective channel quality.
//!
//! - When `f == 0`, the inner KKT solution is closed-form waterfilling:
//!   `p_u*(mu_inv) = max(mu_inv - 1 / q_u, p_left_u)`.
//! - When `f > 0`, the inner KKT equation
//!   `q_u * mu_inv - (r_u * ln(1 + p * q_u))^f * (1 + p * q_u) = 0`
//!   is decreasing in `p` on `[p_left_u, p_right_u]` and solved by bisection.
//! - The outer constraint slackness `P_max - sum_u r_u * p_u*(mu_inv)` is
//!   decreasing in `mu_inv` and solved by bisection with rightward expansion.

/// Stopping criteria for the nested KKT bisection.
#[derive(Clone, Copy, Debug)]
pub struct FairPowerConfig {
    pub eps_x: f64,
    pub eps_y: f64,
    pub max_n_iter: usize,
}

impl Default for FairPowerConfig {
    fn default() -> Self {
        Self {
            eps_x: 1e-5,
            eps_y: 1e-4,
            max_n_iter: 100,
        }
    }
}

/// Evaluates the inner KKT residual for user `u` at per-RE power `p`:
/// `q * mu_inv - (r * ln(1 + p * q))^f * (1 + p * q)`.
#[inline]
fn kkt_residual(p: f64, cq: f64, num_re: f64, mu_inv: f64, fairness: f64) -> f64 {
    let snr_plus_one = 1.0 + p * cq;
    let rate = num_re * snr_plus_one.ln();
    let log_pow = if rate <= 0.0 {
        0.0
    } else if fairness == 1.0 {
        rate
    } else {
        rate.powf(fairness)
    };
    cq * mu_inv - log_pow * snr_plus_one
}

/// Optimal per-RE power `p_u*(mu_inv)` for a single scheduled user (`num_re > 0`).
#[inline]
fn solve_user_power(
    cq: f64,
    num_re: f64,
    p_left: f64,
    p_right: f64,
    mu_inv: f64,
    fairness: f64,
    cfg: FairPowerConfig,
) -> f64 {
    if fairness == 0.0 {
        return (mu_inv - 1.0 / cq).max(p_left);
    }

    let mut lo = p_left;
    let mut hi = p_right;
    // Matches `bisection_method(..., expand_to_left=False, expand_to_right=False)`.
    if kkt_residual(hi, cq, num_re, mu_inv, fairness) > 0.0 {
        lo = hi;
    }
    if kkt_residual(lo, cq, num_re, mu_inv, fairness) < 0.0 {
        hi = lo;
    }

    for _ in 0..cfg.max_n_iter {
        let x = 0.5 * (lo + hi);
        let fx = kkt_residual(x, cq, num_re, mu_inv, fairness);
        if fx >= 0.0 {
            lo = x;
        }
        if fx <= 0.0 {
            hi = x;
        }
        if (hi - lo).abs() < cfg.eps_x {
            break;
        }
    }
    0.5 * (lo + hi)
}

/// Solves alpha-fair downlink power control for a single BS batch element.
///
/// Writes `tx_power` `[num_ut]` [W] and `utility` `[num_ut]` (`r_u * ln(1 + p_u q_u)`)
/// in place, and returns the optimal inverse Lagrangian `mu_inv_star`.
#[allow(clippy::too_many_arguments)]
pub fn downlink_fair_power_control_sample(
    pathloss: &[f64],
    interference_plus_noise: &[f64],
    num_allocated_re: &[f64],
    bs_max_power_dbm: f64,
    guaranteed_power_ratio: f64,
    fairness: f64,
    cfg: FairPowerConfig,
    tx_power: &mut [f64],
    utility: &mut [f64],
) -> f64 {
    let num_ut = pathloss.len();
    assert_eq!(interference_plus_noise.len(), num_ut);
    assert_eq!(num_allocated_re.len(), num_ut);
    assert_eq!(tx_power.len(), num_ut);
    assert_eq!(utility.len(), num_ut);
    assert!(fairness >= 0.0, "fairness must be non-negative");
    assert!(
        (0.0..=1.0).contains(&guaranteed_power_ratio),
        "guaranteed_power_ratio must be in [0, 1]"
    );

    let total_re: f64 = num_allocated_re.iter().copied().sum();
    let max_power_bs = if total_re > 0.0 {
        10.0_f64.powf((bs_max_power_dbm - 30.0) / 10.0)
    } else {
        0.0
    };

    let num_scheduled: f64 = num_allocated_re.iter().filter(|&&r| r > 0.0).count() as f64;

    let mut cq = vec![0.0; num_ut];
    let mut p_left = vec![0.0; num_ut];
    let mut p_right = vec![0.0; num_ut];

    for u in 0..num_ut {
        cq[u] = 1.0 / (pathloss[u] * interference_plus_noise[u]);
        let r = num_allocated_re[u];
        if r > 0.0 {
            p_left[u] = (guaranteed_power_ratio * max_power_bs / num_scheduled) / r;
            p_right[u] = max_power_bs / r;
        }
    }

    let constraint_slackness = |mu_inv: f64| -> f64 {
        let mut total_p = 0.0;
        for u in 0..num_ut {
            let r = num_allocated_re[u];
            if r > 0.0 {
                let p_u = solve_user_power(cq[u], r, p_left[u], p_right[u], mu_inv, fairness, cfg);
                total_p += r * p_u;
            }
        }
        max_power_bs - total_p
    };

    // Outer bisection on `mu_inv` with `expand_to_left=false, expand_to_right=true`.
    let mut mu_left = 0.0_f64;
    let mut mu_right = 1000.0_f64;

    if constraint_slackness(mu_right) > 0.0 {
        mu_left = mu_right;
    }

    let mut step = 1.0_f64;
    for _ in 0..cfg.max_n_iter {
        if constraint_slackness(mu_right) <= 0.0 {
            break;
        }
        mu_right += step;
        step *= 2.0;
    }

    for _ in 0..cfg.max_n_iter {
        let mid = 0.5 * (mu_left + mu_right);
        let f_mu = constraint_slackness(mid);
        if f_mu >= 0.0 {
            mu_left = mid;
        }
        if f_mu <= 0.0 {
            mu_right = mid;
        }
        if (mu_right - mu_left).abs() < cfg.eps_x {
            break;
        }
    }
    let mu_star = 0.5 * (mu_left + mu_right);

    for u in 0..num_ut {
        let r = num_allocated_re[u];
        if r > 0.0 {
            let p_per_re =
                solve_user_power(cq[u], r, p_left[u], p_right[u], mu_star, fairness, cfg);
            tx_power[u] = p_per_re * r;
            utility[u] = r * (1.0 + p_per_re * cq[u]).ln();
        } else {
            tx_power[u] = 0.0;
            utility[u] = 0.0;
        }
    }

    mu_star
}

/// Convenience wrapper returning `(tx_power, utility, mu_inv_star)`.
pub fn downlink_fair_power_control(
    pathloss: &[f64],
    interference_plus_noise: &[f64],
    num_allocated_re: &[f64],
    bs_max_power_dbm: f64,
    guaranteed_power_ratio: f64,
    fairness: f64,
    cfg: FairPowerConfig,
) -> (Vec<f64>, Vec<f64>, f64) {
    let n = pathloss.len();
    let mut tx_power = vec![0.0; n];
    let mut utility = vec![0.0; n];
    let mu = downlink_fair_power_control_sample(
        pathloss,
        interference_plus_noise,
        num_allocated_re,
        bs_max_power_dbm,
        guaranteed_power_ratio,
        fairness,
        cfg,
        &mut tx_power,
        &mut utility,
    );
    (tx_power, utility, mu)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn db_to_lin(db: f64) -> f64 {
        10.0_f64.powf(db / 10.0)
    }

    fn dbm_to_watt(dbm: f64) -> f64 {
        10.0_f64.powf((dbm - 30.0) / 10.0)
    }

    #[test]
    fn satisfies_power_budget_and_fairness_ordering() {
        let pl = [db_to_lin(90.0), db_to_lin(105.0), db_to_lin(120.0)];
        let ipn = [1e-12, 1e-12, 1e-12];
        let re = [100.0, 100.0, 100.0];
        let p_max_dbm = 43.0;
        let p_max_w = dbm_to_watt(p_max_dbm);
        let cfg = FairPowerConfig::default();

        for fairness in [0.0, 1.0, 2.5] {
            for guar in [0.0, 0.3, 1.0] {
                let (tx_p, util, mu_inv) =
                    downlink_fair_power_control(&pl, &ipn, &re, p_max_dbm, guar, fairness, cfg);
                assert!(mu_inv >= 0.0, "fairness={fairness} guar={guar}");
                let sum_p: f64 = tx_p.iter().sum();
                assert!(
                    (sum_p - p_max_w).abs() / p_max_w < 1e-4,
                    "budget mismatch for fairness={fairness} guar={guar}: sum={sum_p}, max={p_max_w}"
                );
                let min_guar = guar * p_max_w / 3.0;
                for u in 0..3 {
                    assert!(
                        tx_p[u] >= min_guar - 1e-4,
                        "ut {u} below guaranteed power: {} < {min_guar}",
                        tx_p[u]
                    );
                    assert!(util[u] >= 0.0);
                }
                if guar == 1.0 {
                    // Uniform power allocation when guaranteed_power_ratio == 1.0
                    for &p in &tx_p {
                        assert!((p - p_max_w / 3.0).abs() < 1e-4);
                    }
                }
            }
        }
    }

    #[test]
    fn waterfilling_gives_more_power_to_stronger_user_and_higher_fairness_gives_more_to_weaker() {
        let pl = [db_to_lin(90.0), db_to_lin(115.0)];
        let ipn = [1e-12, 1e-12];
        let re = [100.0, 100.0];
        let p_max_dbm = 40.0;
        let cfg = FairPowerConfig::default();

        let (p_wf, _, _) = downlink_fair_power_control(&pl, &ipn, &re, p_max_dbm, 0.0, 0.0, cfg);
        let (p_pf, _, _) = downlink_fair_power_control(&pl, &ipn, &re, p_max_dbm, 0.0, 1.0, cfg);
        let (p_hi, _, _) = downlink_fair_power_control(&pl, &ipn, &re, p_max_dbm, 0.0, 2.5, cfg);

        // Waterfilling favors the stronger user (ut 0).
        assert!(p_wf[0] > p_wf[1]);
        // Increasing fairness shifts power toward the weaker user (ut 1).
        assert!(p_pf[1] > p_wf[1]);
        assert!(p_hi[1] > p_pf[1]);
    }

    #[test]
    fn unscheduled_users_get_zero_power_and_utility() {
        let pl = [db_to_lin(95.0), db_to_lin(100.0), db_to_lin(105.0)];
        let ipn = [1e-12, 1e-12, 1e-12];
        let re = [120.0, 0.0, 80.0];
        let p_max_dbm = 43.0;
        let p_max_w = dbm_to_watt(p_max_dbm);

        let (tx_p, util, _) = downlink_fair_power_control(
            &pl,
            &ipn,
            &re,
            p_max_dbm,
            0.3,
            1.0,
            FairPowerConfig::default(),
        );
        assert_eq!(tx_p[1], 0.0);
        assert_eq!(util[1], 0.0);
        assert!((tx_p[0] + tx_p[2] - p_max_w).abs() < 1e-3);

        // All unscheduled -> all zeros.
        let (tx_z, util_z, _) = downlink_fair_power_control(
            &pl,
            &ipn,
            &[0.0, 0.0, 0.0],
            p_max_dbm,
            0.5,
            1.0,
            FairPowerConfig::default(),
        );
        assert_eq!(tx_z, vec![0.0, 0.0, 0.0]);
        assert_eq!(util_z, vec![0.0, 0.0, 0.0]);
    }
}
