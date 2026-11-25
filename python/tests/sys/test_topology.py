"""Tests for `sionna_rs.sys.topology` against native Sionna 2.2.1."""

import math
import pickle
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest
import torch

from sionna_rs.phy.channel import utils as ch_utils
from sionna_rs.phy.channel.tr38901 import InF, PanelArray
from sionna_rs.sys.topology import (
    HexGrid,
    Hexagon,
    IndoorFactoryTopology,
    convert_hex_coord,
    gen_hexgrid_topology,
    gen_tr38901_indoor_factory_topology,
    gen_tr38901_indoor_office_topology,
    gen_tr38901_multicell_topology,
    get_num_hex_in_grid,
)

sionna_topo = pytest.importorskip("sionna.sys.topology")

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _precision(dtype: torch.dtype) -> str:
    return "double" if dtype == torch.float64 else "single"


def _make_gen(device: str, seed: int = 1234) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


# ------------------------------------------------------------------------------
# phy.channel.utils re-exports


def test_phy_channel_utils_exports():
    assert "random_ut_properties" in ch_utils.__all__
    assert "set_3gpp_scenario_parameters" in ch_utils.__all__
    assert callable(ch_utils.random_ut_properties)
    assert callable(ch_utils.set_3gpp_scenario_parameters)


# ------------------------------------------------------------------------------
# get_num_hex_in_grid & convert_hex_coord


@pytest.mark.parametrize("num_rings", [0, 1, 2, 3, 4, 5])
def test_get_num_hex_in_grid_matches_sionna(num_rings: int):
    assert get_num_hex_in_grid(num_rings) == sionna_topo.get_num_hex_in_grid(num_rings)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "conversion_type",
    [
        "offset2euclid",
        "euclid2offset",
        "euclid2axial",
        "offset2axial",
        "axial2offset",
        "axial2euclid",
    ],
)
def test_convert_hex_coord_matches_sionna(device: str, dtype: torch.dtype, conversion_type: str):
    prec = _precision(dtype)
    radius = 12.5
    offset_coords = torch.tensor(
        [[0, 0], [1, 0], [-1, 0], [2, -3], [-3, 2], [3, 4], [-2, -2]],
        dtype=torch.int32,
        device=device,
    )

    if conversion_type.startswith("euclid"):
        coord = sionna_topo.convert_hex_coord(
            offset_coords, "offset2euclid", hex_radius=radius, precision=prec, device=device
        )
    elif conversion_type.startswith("axial"):
        coord = sionna_topo.convert_hex_coord(
            offset_coords, "offset2axial", precision=prec, device=device
        )
    else:
        coord = offset_coords

    hex_radius = radius if "euclid" in conversion_type else None
    got = convert_hex_coord(coord, conversion_type, hex_radius=hex_radius, dtype=dtype, device=device)
    ref = sionna_topo.convert_hex_coord(
        coord, conversion_type, hex_radius=hex_radius, precision=prec, device=device
    )

    assert got.dtype == ref.dtype
    assert got.device == ref.device
    if got.is_floating_point():
        torch.testing.assert_close(got, ref)
    else:
        assert torch.equal(got, ref)


def test_convert_hex_coord_errors():
    with pytest.raises(ValueError, match="Invalid conversion_type"):
        convert_hex_coord(torch.tensor([0, 0]), "bogus")
    for conv in ("offset2euclid", "euclid2offset", "euclid2axial"):
        with pytest.raises(ValueError, match="hex_radius"):
            convert_hex_coord(torch.tensor([0, 0]), conv)


# ------------------------------------------------------------------------------
# Hexagon


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("coord_type", ["offset", "axial", "euclid"])
def test_hexagon_matches_sionna(device: str, dtype: torch.dtype, coord_type: str):
    prec = _precision(dtype)
    radius = 5.0
    if coord_type == "euclid":
        coord = [15.0, 2.0 * math.sqrt(3.0) * radius]
    else:
        coord = [2, -1]

    h_got = Hexagon(radius, coord, coord_type=coord_type, dtype=dtype, device=device)
    h_ref = sionna_topo.Hexagon(radius, coord, coord_type=coord_type, precision=prec, device=device)

    assert torch.equal(h_got.coord_offset, h_ref.coord_offset)
    assert torch.equal(h_got.coord_axial, h_ref.coord_axial)
    torch.testing.assert_close(h_got.coord_euclid, h_ref.coord_euclid)
    torch.testing.assert_close(h_got.corners(), h_ref.corners())

    for d_idx in range(6):
        n_got = h_got.neighbor(d_idx)
        n_ref = h_ref.neighbor(d_idx)
        assert torch.equal(n_got.coord_offset, n_ref.coord_offset)
        assert torch.equal(n_got.coord_axial, n_ref.coord_axial)
        torch.testing.assert_close(n_got.coord_euclid, n_ref.coord_euclid)

    # Mutating radius updates Euclidean coordinates identically.
    h_got.radius = 10.0
    h_ref.radius = 10.0
    torch.testing.assert_close(h_got.coord_euclid, h_ref.coord_euclid)
    assert set(h_got.coord_dict().keys()) == {"euclid", "offset", "axial"}


# ------------------------------------------------------------------------------
# HexGrid


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("num_rings", [1, 2])
@pytest.mark.parametrize("center_loc,center_loc_type", [((0, 0), "offset"), ((1, -1), "axial")])
def test_hexgrid_geometry_matches_sionna(
    device: str, num_rings: int, center_loc: tuple[int, int], center_loc_type: str
):
    g_got = HexGrid(
        num_rings=num_rings,
        isd=200.0,
        cell_height=10.0,
        center_loc=center_loc,
        center_loc_type=center_loc_type,
        dtype=torch.float32,
        device=device,
    )
    g_ref = sionna_topo.HexGrid(
        num_rings=num_rings,
        isd=200.0,
        cell_height=10.0,
        center_loc=center_loc,
        center_loc_type=center_loc_type,
        precision="single",
        device=device,
    )

    assert g_got.num_cells == g_ref.num_cells == get_num_hex_in_grid(num_rings)
    torch.testing.assert_close(g_got.cell_radius, g_ref.cell_radius)
    torch.testing.assert_close(g_got.isd, g_ref.isd)
    torch.testing.assert_close(g_got.cell_loc, g_ref.cell_loc)
    torch.testing.assert_close(g_got.mirror_cell_loc, g_ref.mirror_cell_loc)

    # Property setters stay in sync.
    g_got.cell_radius = 50.0
    g_ref.cell_radius = 50.0
    torch.testing.assert_close(g_got.cell_loc, g_ref.cell_loc)
    torch.testing.assert_close(g_got.mirror_cell_loc, g_ref.mirror_cell_loc)


@pytest.mark.parametrize("device", DEVICES)
def test_hexgrid_ut_drop_and_wraparound(device: str):
    grid = HexGrid(
        num_rings=1,
        isd=200.0,
        cell_height=10.0,
        dtype=torch.float32,
        device=device,
    )
    batch_size, num_ut_per_sector = 3, 5
    min_d, max_d = 15.0, 90.0
    min_h, max_h = 1.5, 4.5

    ut_loc, mirror_per_ut, wrap_dist = grid(
        batch_size=batch_size,
        num_ut_per_sector=num_ut_per_sector,
        min_bs_ut_dist=min_d,
        max_bs_ut_dist=max_d,
        min_ut_height=min_h,
        max_ut_height=max_h,
        generator=_make_gen(device, 42),
    )

    num_cells = grid.num_cells
    assert ut_loc.shape == (batch_size, num_cells, 3, num_ut_per_sector, 3)
    assert mirror_per_ut.shape == (batch_size, num_cells, 3, num_ut_per_sector, num_cells, 3)
    assert wrap_dist.shape == (batch_size, num_cells, 3, num_ut_per_sector, num_cells)
    assert ut_loc.device == torch.device(device)

    # Heights within bounds.
    assert bool((ut_loc[..., 2] >= min_h - 1e-5).all())
    assert bool((ut_loc[..., 2] <= max_h + 1e-5).all())

    # 3D distances from serving BS within [min_d, max_d].
    serving_bs = grid.cell_loc.reshape(1, num_cells, 1, 1, 3)
    dist_3d = torch.linalg.norm(ut_loc - serving_bs, dim=-1)
    assert bool((dist_3d >= min_d - 1e-4).all())
    assert bool((dist_3d <= max_d + 1e-4).all())

    # Wraparound distance equals Euclidean distance to selected mirror cell,
    # and is <= direct distance to every base cell.
    dist_to_selected = torch.linalg.norm(ut_loc.unsqueeze(4) - mirror_per_ut, dim=-1)
    torch.testing.assert_close(wrap_dist, dist_to_selected, atol=1e-4, rtol=1e-4)
    direct_dist = torch.linalg.norm(
        ut_loc.unsqueeze(4) - grid.cell_loc.reshape(1, 1, 1, 1, num_cells, 3), dim=-1
    )
    assert bool((wrap_dist <= direct_dist + 1e-4).all())

    # Reproducibility with generator.
    ut_loc_2, _, _ = grid(
        batch_size=batch_size,
        num_ut_per_sector=num_ut_per_sector,
        min_bs_ut_dist=min_d,
        max_bs_ut_dist=max_d,
        min_ut_height=min_h,
        max_ut_height=max_h,
        generator=_make_gen(device, 42),
    )
    assert torch.equal(ut_loc, ut_loc_2)


def test_hexgrid_show_plotting():
    grid = HexGrid(num_rings=1, cell_radius=1.0)
    fig = grid.show(show_mirrors=True, show_sectors=True, show_coord=True, show_coord_type="offset")
    assert isinstance(fig, plt.Figure)
    plt.close(fig)

    fig2 = grid.show(show_coord=True, show_coord_type="euclid")
    assert isinstance(fig2, plt.Figure)
    plt.close(fig2)

    fig3 = grid.show(show_coord=False)
    assert isinstance(fig3, plt.Figure)
    plt.close(fig3)


def test_hexgrid_validation_errors():
    with pytest.raises(ValueError, match="Exactly one"):
        HexGrid(num_rings=1)
    with pytest.raises(ValueError, match="Exactly one"):
        HexGrid(num_rings=1, cell_radius=1.0, isd=1.0)
    grid = HexGrid(num_rings=1, isd=100.0)
    with pytest.raises(ValueError, match="max_ut_height"):
        grid(1, 2, min_bs_ut_dist=10.0, min_ut_height=5.0, max_ut_height=2.0)
    with pytest.raises(ValueError, match="min_bs_ut_dist"):
        grid(1, 2, min_bs_ut_dist=30.0, max_bs_ut_dist=20.0)


# ------------------------------------------------------------------------------
# gen_hexgrid_topology


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scenario", ["umi", "uma", "rma"])
@pytest.mark.parametrize("downtilt", [True, False])
def test_gen_hexgrid_topology(device: str, scenario: str, downtilt: bool):
    batch_size, num_rings, num_ut_per_sector = 2, 1, 3
    got = gen_hexgrid_topology(
        batch_size=batch_size,
        num_rings=num_rings,
        num_ut_per_sector=num_ut_per_sector,
        scenario=scenario,
        downtilt_to_sector_center=downtilt,
        return_grid=True,
        dtype=torch.float32,
        device=device,
        generator=_make_gen(device, 7),
    )
    ref = sionna_topo.gen_hexgrid_topology(
        batch_size=batch_size,
        num_rings=num_rings,
        num_ut_per_sector=num_ut_per_sector,
        scenario=scenario,
        downtilt_to_sector_center=downtilt,
        return_grid=False,
        precision="single",
        device=device,
    )

    (
        ut_loc,
        bs_loc,
        ut_ori,
        bs_ori,
        ut_vel,
        in_state,
        los,
        bs_vloc,
        grid,
    ) = got
    _, ref_bs_loc, _, ref_bs_ori, _, _, _, _ = ref

    num_cells = get_num_hex_in_grid(num_rings)
    num_bs = num_cells * 3
    num_ut = num_bs * num_ut_per_sector

    assert isinstance(grid, HexGrid)
    assert ut_loc.shape == (batch_size, num_ut, 3)
    assert bs_loc.shape == (batch_size, num_bs, 3)
    assert ut_ori.shape == (batch_size, num_ut, 3)
    assert bs_ori.shape == (batch_size, num_bs, 3)
    assert ut_vel.shape == (batch_size, num_ut, 3)
    assert in_state.shape == (batch_size, num_ut) and in_state.dtype == torch.bool
    assert los is None
    assert bs_vloc.shape == (batch_size, num_bs, num_ut, 3)

    # Deterministic BS positions and sector orientations match Sionna exactly.
    torch.testing.assert_close(bs_loc, ref_bs_loc)
    torch.testing.assert_close(bs_ori, ref_bs_ori)


# ------------------------------------------------------------------------------
# gen_tr38901_multicell_topology


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "scenario,fc,num_rings",
    [
        ("umi", 3.5e9, 1),
        ("uma", 28e9, 2),
        ("rma", 700e6, 0),
    ],
)
def test_gen_tr38901_multicell_topology(device: str, scenario: str, fc: float, num_rings: int):
    batch_size, num_ut_per_sector = 2, 3
    got_topo, got_sites = gen_tr38901_multicell_topology(
        scenario=scenario,
        batch_size=batch_size,
        num_ut_per_sector=num_ut_per_sector,
        carrier_frequency=fc,
        num_rings=num_rings,
        return_site_positions=True,
        dtype=torch.float32,
        device=device,
        generator=_make_gen(device, 99),
    )
    ref_topo, ref_sites = sionna_topo.gen_tr38901_multicell_topology(
        scenario=scenario,
        batch_size=batch_size,
        num_ut_per_sector=num_ut_per_sector,
        carrier_frequency=fc,
        num_rings=num_rings,
        return_site_positions=True,
        precision="single",
        device=device,
    )

    (
        ut_loc,
        bs_loc,
        ut_ori,
        bs_ori,
        ut_vel,
        in_state,
        los,
        bs_vloc,
        bs_site_ids,
        sc_tracks,
        d2d_in,
    ) = got_topo

    num_sites = get_num_hex_in_grid(num_rings)
    num_bs = num_sites * 3
    num_ut = num_bs * num_ut_per_sector

    # Deterministic geometry matches Sionna exactly.
    torch.testing.assert_close(got_sites, ref_sites)
    torch.testing.assert_close(bs_loc, ref_topo[1])
    torch.testing.assert_close(bs_ori, ref_topo[3])
    assert torch.equal(bs_site_ids, ref_topo[8])

    # Shapes & placeholders.
    assert ut_loc.shape == (batch_size, num_ut, 3)
    assert ut_ori.shape == (batch_size, num_ut, 3) and bool((ut_ori == 0).all())
    assert ut_vel.shape == (batch_size, num_ut, 3) and bool((ut_vel == 0).all())
    assert in_state.shape == (batch_size, num_ut) and in_state.dtype == torch.bool
    assert los is None
    assert sc_tracks is None
    assert bs_vloc.shape == (batch_size, num_bs, num_ut, 3)

    # Indoor distance shape & outdoor == 0.
    legacy = scenario in ("umi", "uma") and fc < 6e9
    if legacy:
        assert d2d_in.shape == (batch_size, num_bs, num_ut)
        outdoor_vals = d2d_in.permute(0, 2, 1)[~in_state]
        assert bool((outdoor_vals == 0).all())
    else:
        assert d2d_in.shape == (batch_size, num_ut)
        assert bool((d2d_in[~in_state] == 0).all())

    # RMa heights fixed to 1.5 m; UMi/UMa heights >= 1.5 m.
    if scenario == "rma":
        torch.testing.assert_close(ut_loc[..., 2], torch.full_like(ut_loc[..., 2], 1.5))
    else:
        assert bool((ut_loc[..., 2] >= 1.5).all())
        assert bool((ut_loc[..., 2] <= 3.0 * 7 + 1.5).all())


# ------------------------------------------------------------------------------
# gen_tr38901_indoor_office_topology


@pytest.mark.parametrize("device", DEVICES)
def test_gen_tr38901_indoor_office_topology(device: str):
    batch_size, num_ut_per_sector = 2, 2
    min_d = 1.5
    got_topo, got_sites = gen_tr38901_indoor_office_topology(
        batch_size=batch_size,
        num_ut_per_sector=num_ut_per_sector,
        min_bs_ut_dist=min_d,
        return_site_positions=True,
        dtype=torch.float32,
        device=device,
        generator=_make_gen(device, 11),
    )
    ref_topo, ref_sites = sionna_topo.gen_tr38901_indoor_office_topology(
        batch_size=batch_size,
        num_ut_per_sector=num_ut_per_sector,
        min_bs_ut_dist=min_d,
        return_site_positions=True,
        precision="single",
        device=device,
    )

    ut_loc, bs_loc, ut_ori, bs_ori, ut_vel, in_state, los, bs_vloc, bs_site_ids = got_topo

    torch.testing.assert_close(got_sites, ref_sites)
    torch.testing.assert_close(bs_loc, ref_topo[1])
    torch.testing.assert_close(bs_ori, ref_topo[3])
    assert torch.equal(bs_site_ids, ref_topo[8])

    assert got_sites.shape == (12, 2)
    assert ut_loc.shape == (batch_size, 36 * num_ut_per_sector, 3)
    assert bool((ut_loc[..., 0] >= 0.0).all() and (ut_loc[..., 0] <= 120.0).all())
    assert bool((ut_loc[..., 1] >= 0.0).all() and (ut_loc[..., 1] <= 50.0).all())
    torch.testing.assert_close(ut_loc[..., 2], torch.full_like(ut_loc[..., 2], 1.0))
    assert bool(in_state.all())
    assert los is None
    # Unwrapped virtual BS locations match bs_loc.
    torch.testing.assert_close(bs_vloc, bs_loc.unsqueeze(2).expand_as(bs_vloc))

    # Minimum 2D distance to every site satisfied.
    d2d = torch.linalg.norm(ut_loc[:, :, None, :2] - got_sites[None, None, :, :], dim=-1)
    assert bool((d2d.min(dim=-1).values >= min_d - 1e-4).all())


# ------------------------------------------------------------------------------
# gen_tr38901_indoor_factory_topology & IndoorFactoryTopology


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("factory_scenario", ["SL", "DL", "SH", "DH"])
def test_gen_tr38901_indoor_factory_topology(device: str, factory_scenario: str):
    batch_size, num_ut = 2, 16
    got_topo, got_sites = gen_tr38901_indoor_factory_topology(
        factory_scenario=factory_scenario,
        batch_size=batch_size,
        num_ut=num_ut,
        return_site_positions=True,
        dtype=torch.float32,
        device=device,
        generator=_make_gen(device, 23),
    )
    ref_topo, ref_sites = sionna_topo.gen_tr38901_indoor_factory_topology(
        factory_scenario=factory_scenario,
        batch_size=batch_size,
        num_ut=num_ut,
        return_site_positions=True,
        precision="single",
        device=device,
    )

    assert isinstance(got_topo, IndoorFactoryTopology)
    assert got_topo.factory_scenario == ref_topo.factory_scenario == factory_scenario
    assert got_topo.hall_dimensions == ref_topo.hall_dimensions

    ut_loc, bs_loc, ut_ori, bs_ori, ut_vel, in_state, los, bs_vloc, bs_site_ids = got_topo
    torch.testing.assert_close(got_sites, ref_sites)
    torch.testing.assert_close(bs_loc, ref_topo[1])
    torch.testing.assert_close(bs_ori, ref_topo[3])
    assert torch.equal(bs_site_ids, ref_topo[8])

    length, width, _ = got_topo.hall_dimensions
    assert got_sites.shape == (18, 2)
    assert ut_loc.shape == (batch_size, num_ut, 3)
    assert bool((ut_loc[..., 0] >= 0.0).all() and (ut_loc[..., 0] <= length).all())
    assert bool((ut_loc[..., 1] >= 0.0).all() and (ut_loc[..., 1] <= width).all())
    assert bool(in_state.all())
    assert los is None
    torch.testing.assert_close(bs_vloc, bs_loc.unsqueeze(2).expand_as(bs_vloc))


def test_indoor_factory_topology_validation_and_pickle():
    # HH is rejected for calibration topology.
    with pytest.raises(ValueError, match="InF-HH"):
        gen_tr38901_indoor_factory_topology("HH", 1, 4)

    # Custom hall dimensions warn on direct unpacking.
    custom = gen_tr38901_indoor_factory_topology(
        "SH", 1, 6, hall_length=200.0, hall_width=100.0, generator=_make_gen("cpu", 5)
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ = tuple(custom)
    assert any(issubclass(w.category, UserWarning) for w in caught)

    # Pickle round-trip preserves metadata.
    unpickled = pickle.loads(pickle.dumps(custom))
    assert isinstance(unpickled, IndoorFactoryTopology)
    assert unpickled.factory_scenario == "SH"
    assert unpickled.hall_dimensions == (200.0, 100.0, 10.0)

    # Validate set_topology against a real sionna_rs InF channel model.
    arr = PanelArray(
        num_rows_per_panel=1,
        num_cols_per_panel=1,
        polarization="single",
        polarization_type="V",
        antenna_pattern="omni",
        carrier_frequency=3.5e9,
    )
    inf_ok = InF(
        3.5e9, arr, arr, "downlink", factory_scenario="SH", hall_dimensions=custom.hall_dimensions
    )
    custom.set_topology(inf_ok)
    assert inf_ok.scenario.ut_loc.shape == (1, 6, 3)

    inf_wrong_scen = InF(
        3.5e9, arr, arr, "downlink", factory_scenario="DH", hall_dimensions=custom.hall_dimensions
    )
    with pytest.raises(ValueError, match="factory scenario"):
        custom.set_topology(inf_wrong_scen)

    inf_wrong_hall = InF(3.5e9, arr, arr, "downlink", factory_scenario="SH")
    with pytest.raises(ValueError, match="hall_dimensions"):
        custom.set_topology(inf_wrong_hall)

    with pytest.raises(TypeError, match="InF channel model"):
        custom.set_topology(object())
