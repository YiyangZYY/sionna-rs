"""Tests for `sionna_rs.sys.scheduling`, verified directly against `sionna.sys`."""

import pytest
import torch

sionna_sys = pytest.importorskip("sionna.sys")

from sionna_rs.sys.scheduling import PFSchedulerSUMIMO

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    ),
]
DTYPES = [
    (torch.float32, "single"),
    (torch.float64, "double"),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,precision", DTYPES)
@pytest.mark.parametrize("batch_size", [None, 4, [2, 3]])
@pytest.mark.parametrize("num_streams", [1, 3])
def test_pf_scheduler_multi_slot_matches_sionna(
    device, dtype, precision, batch_size, num_streams
):
    num_ut, num_freq_res, num_ofdm_sym = 5, 12, 7
    beta = 0.9

    sched = PFSchedulerSUMIMO(
        num_ut=num_ut,
        num_freq_res=num_freq_res,
        num_ofdm_sym=num_ofdm_sym,
        batch_size=batch_size,
        num_streams_per_ut=num_streams,
        beta=beta,
        dtype=dtype,
        device=device,
    )
    ref_device = "cuda:0" if device == "cuda" else device
    ref_sched = sionna_sys.PFSchedulerSUMIMO(
        num_ut=num_ut,
        num_freq_res=num_freq_res,
        num_ofdm_sym=num_ofdm_sym,
        batch_size=batch_size,
        num_streams_per_ut=num_streams,
        beta=beta,
        precision=precision,
        device=ref_device,
    )

    batch_shape = (
        []
        if batch_size is None
        else ([batch_size] if isinstance(batch_size, int) else list(batch_size))
    )
    g = torch.Generator(device="cpu").manual_seed(42)
    rtol = 1e-6 if dtype == torch.float32 else 1e-12

    for _ in range(8):
        rate_last = (torch.rand(*batch_shape, num_ut, dtype=dtype, generator=g) * 50.0 + 1.0).to(
            device
        )
        rate_curr = (
            torch.rand(
                *batch_shape, num_ofdm_sym, num_freq_res, num_ut, dtype=dtype, generator=g
            )
            * 100.0
        ).to(device)

        got = sched(rate_last, rate_curr)
        ref = ref_sched(rate_last, rate_curr)

        assert got.dtype == torch.bool
        assert got.device.type == device
        assert list(got.shape) == batch_shape + [
            num_ofdm_sym,
            num_freq_res,
            num_ut,
            num_streams,
        ]
        # Exactly one user scheduled per resource element on every stream.
        assert (got.sum(dim=-2) == 1).all()
        assert torch.equal(got, ref)
        torch.testing.assert_close(
            sched.rate_achieved_past, ref_sched.rate_achieved_past, rtol=rtol, atol=0.0
        )
        torch.testing.assert_close(
            sched.pf_metric, ref_sched.pf_metric, rtol=rtol, atol=0.0
        )


@pytest.mark.parametrize("device", DEVICES)
def test_pf_scheduler_reset_restores_initial_state(device):
    num_ut, num_freq_res, num_ofdm_sym, batch_size = 4, 8, 6, 3
    sched = PFSchedulerSUMIMO(
        num_ut=num_ut,
        num_freq_res=num_freq_res,
        num_ofdm_sym=num_ofdm_sym,
        batch_size=batch_size,
        num_streams_per_ut=2,
        beta=0.85,
        device=device,
    )

    g = torch.Generator(device="cpu").manual_seed(7)
    slots = [
        (
            (torch.rand(batch_size, num_ut, generator=g) * 40.0 + 1.0).to(device),
            (torch.rand(batch_size, num_ofdm_sym, num_freq_res, num_ut, generator=g) * 80.0).to(
                device
            ),
        )
        for _ in range(5)
    ]

    first_run = [sched(r_last, r_curr).clone() for r_last, r_curr in slots]
    first_past = sched.rate_achieved_past.clone()
    first_metric = sched.pf_metric.clone()

    # Reset must restore buffers in place on the same device and dtype.
    sched.reset()
    assert sched.rate_achieved_past.device.type == device
    assert torch.equal(
        sched.rate_achieved_past, torch.ones(batch_size, num_ut, device=device)
    )
    assert torch.equal(
        sched.pf_metric,
        torch.zeros(batch_size, num_ofdm_sym, num_freq_res, num_ut, device=device),
    )

    second_run = [sched(r_last, r_curr).clone() for r_last, r_curr in slots]
    for a, b in zip(first_run, second_run):
        assert torch.equal(a, b)
    assert torch.equal(sched.rate_achieved_past, first_past)
    assert torch.equal(sched.pf_metric, first_metric)


def test_pf_scheduler_module_to_and_beta_property():
    sched = PFSchedulerSUMIMO(num_ut=3, num_freq_res=4, num_ofdm_sym=2, batch_size=(2,))
    assert sched.dtype == torch.float32
    assert sched.beta == 0.98

    sched.beta = 0.75
    assert sched.beta == 0.75

    sched.to(dtype=torch.float64)
    assert sched.dtype == torch.float64
    assert sched.rate_achieved_past.dtype == torch.float64
    assert sched.pf_metric.dtype == torch.float64

    if torch.cuda.is_available():
        sched.to(device="cuda")
        assert sched.device.type == "cuda"
        out = sched(torch.ones(2, 3), torch.rand(2, 2, 4, 3))
        assert out.device.type == "cuda"


def test_pf_scheduler_validation_errors():
    with pytest.raises(ValueError, match="within"):
        PFSchedulerSUMIMO(2, 1, 1, beta=0.0)
    with pytest.raises(ValueError, match="within"):
        PFSchedulerSUMIMO(2, 1, 1, beta=1.0)

    sched = PFSchedulerSUMIMO(2, 3, 4, batch_size=2)
    with pytest.raises(ValueError, match="within"):
        sched.beta = 1.2

    with pytest.raises(ValueError, match="rate_last_slot"):
        sched(torch.ones(2), torch.ones(2, 4, 3, 2))
    with pytest.raises(ValueError, match="rate_achievable_curr_slot"):
        sched(torch.ones(2, 2), torch.ones(2, 4, 5, 2))
