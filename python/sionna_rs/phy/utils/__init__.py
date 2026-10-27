"""Metrics, unit conversions, linear algebra and the BER sweep, mirroring `sionna.phy.utils`."""

from sionna_rs.phy.utils.linalg import inv_cholesky, matrix_pinv
from sionna_rs.phy.utils.metrics import (
    compute_ber,
    compute_bler,
    compute_ser,
    count_block_errors,
    count_errors,
)
from sionna_rs.phy.utils.misc import (
    db_to_lin,
    dbm_to_watt,
    ebnodb2no,
    hard_decisions,
    lin_to_db,
    sample_bernoulli,
    watt_to_dbm,
)
from sionna_rs.phy.utils.numerics import bisection_method, expand_bound
from sionna_rs.phy.utils.sim_ber import SimStatus, sim_ber

__all__ = [
    "SimStatus",
    "bisection_method",
    "compute_ber",
    "compute_bler",
    "compute_ser",
    "count_block_errors",
    "count_errors",
    "db_to_lin",
    "dbm_to_watt",
    "ebnodb2no",
    "expand_bound",
    "hard_decisions",
    "inv_cholesky",
    "lin_to_db",
    "matrix_pinv",
    "sample_bernoulli",
    "sim_ber",
    "watt_to_dbm",
]
