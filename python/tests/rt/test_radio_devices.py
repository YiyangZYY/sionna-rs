"""Tests for sionna_rs.rt radio devices verified against native sionna.rt 2.2.1."""

from __future__ import annotations

import numpy as np
import pytest
import torch

srt = pytest.importorskip("sionna.rt")

from sionna_rs.rt.radio_devices import RadioDevice, Receiver, Transmitter

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_transmitter_and_receiver_parity(device):
    tx_rs = Transmitter(
        name="tx0",
        position=[1.0, 2.0, 10.0],
        orientation=[0.2, -0.1, 0.3],
        velocity=[1.0, 0.0, -0.5],
        power_dbm=33.0,
        device=device,
    )
    tx_mi = srt.Transmitter(
        name="tx0",
        position=[1.0, 2.0, 10.0],
        orientation=[0.2, -0.1, 0.3],
        velocity=[1.0, 0.0, -0.5],
        power_dbm=33.0,
    )

    assert tx_rs.name == tx_mi.name == "tx0"
    assert tx_rs.role == "tx"
    assert tx_rs.position.device.type == device
    np.testing.assert_allclose(
        tx_rs.position.cpu().numpy(), tx_mi.position.numpy().reshape(3), atol=1e-6
    )
    np.testing.assert_allclose(
        tx_rs.orientation.cpu().numpy(), tx_mi.orientation.numpy().reshape(3), atol=1e-6
    )
    np.testing.assert_allclose(
        tx_rs.velocity.cpu().numpy(), tx_mi.velocity.numpy().reshape(3), atol=1e-6
    )
    np.testing.assert_allclose(
        float(tx_rs.power_dbm.item()), float(tx_mi.power_dbm.numpy()[0]), rtol=1e-6
    )
    np.testing.assert_allclose(
        float(tx_rs.power.item()), float(tx_mi.power.numpy()[0]), rtol=1e-5
    )

    rx_rs = Receiver(
        name="rx0",
        position=[15.0, -4.0, 1.5],
        look_at=tx_rs,
        device=device,
    )
    rx_mi = srt.Receiver(
        name="rx0",
        position=[15.0, -4.0, 1.5],
        look_at=tx_mi,
    )

    assert rx_rs.name == rx_mi.name == "rx0"
    assert rx_rs.role == "rx"
    np.testing.assert_allclose(
        rx_rs.orientation.cpu().numpy(), rx_mi.orientation.numpy().reshape(3), atol=1e-5
    )

    # look_at a coordinate target
    tx_rs.look_at([15.0, -4.0, 1.5])
    tx_mi.look_at([15.0, -4.0, 1.5])
    np.testing.assert_allclose(
        tx_rs.orientation.cpu().numpy(), tx_mi.orientation.numpy().reshape(3), atol=1e-5
    )


def test_radio_device_validation():
    with pytest.raises(ValueError, match="Only one"):
        RadioDevice("d", [0, 0, 0], orientation=[0, 0, 0], look_at=[1, 0, 0])

    with pytest.raises(ValueError, match="coincides"):
        RadioDevice("d", [1, 2, 3], look_at=[1, 2, 3])

    with pytest.raises(ValueError, match="Color"):
        RadioDevice("d", [0, 0, 0], color=(1.5, 0.0, 0.0))

    with pytest.raises(ValueError, match="display radius"):
        RadioDevice("d", [0, 0, 0], display_radius=-1.0)
