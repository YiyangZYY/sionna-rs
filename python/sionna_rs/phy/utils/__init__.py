"""Metrics, unit conversions, linear algebra, tensor helpers and the BER sweep, mirroring
`sionna.phy.utils`."""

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
from sionna_rs.phy.utils.plotting import PlotBER, plot_ber
from sionna_rs.phy.utils.sim_ber import SimStatus, sim_ber
from sionna_rs.phy.utils.tensors import (
    diag_part_axis,
    enumerate_indices,
    expand_to_rank,
    find_true_position,
    flatten_dims,
    flatten_last_dims,
    flatten_multi_index,
    gather_from_batched_indices,
    insert_dims,
    random_tensor_from_values,
    split_dim,
    tensor_values_are_in_set,
)

__all__ = [
    "PlotBER",
    "SimStatus",
    "bisection_method",
    "compute_ber",
    "compute_bler",
    "compute_ser",
    "count_block_errors",
    "count_errors",
    "db_to_lin",
    "dbm_to_watt",
    "diag_part_axis",
    "ebnodb2no",
    "enumerate_indices",
    "expand_bound",
    "expand_to_rank",
    "find_true_position",
    "flatten_dims",
    "flatten_last_dims",
    "flatten_multi_index",
    "gather_from_batched_indices",
    "hard_decisions",
    "insert_dims",
    "inv_cholesky",
    "lin_to_db",
    "plot_ber",
    "matrix_pinv",
    "random_tensor_from_values",
    "sample_bernoulli",
    "sim_ber",
    "split_dim",
    "tensor_values_are_in_set",
    "watt_to_dbm",
]
