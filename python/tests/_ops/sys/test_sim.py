"""Validate slot buffer sizes before the native SYS call."""

import pytest
import torch

from sionna_rs._ops.sys.sim import simulate_slots


@pytest.mark.parametrize("name,shape", [
    ("interference_plus_noise", (1, 2, 1)),
    ("interference_plus_noise", (1, 3, 2)),
    ("rate_achievable", (1, 2, 0, 4, 3)),
    ("bler_table", (1, 1, 1, 1, 0)),
])
def test_slot_inputs_require_matching_nonempty_buffers(name, shape):
    inputs = dict(pathloss=torch.ones(1, 2, 3), interference_plus_noise=torch.ones(1, 2, 3),
                  rate_achievable=torch.ones(1, 2, 1, 4, 3), bler_table=torch.ones(1, 1, 1, 1, 1))
    inputs[name] = torch.ones(shape)
    with pytest.raises(ValueError, match="same shape|non-empty"):
        simulate_slots(**inputs, snr_db_min=0., snr_db_delta=1., cbs_min=1., cbs_delta=1.)
