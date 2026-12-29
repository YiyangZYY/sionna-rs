"""Compare adaptive TX budgets with a fixed lattice on the same street."""

import torch

import sionna_rs.rt as rt


def relative_change(actual, reference):
    return float((actual - reference).abs().sum() / reference.sum())


@torch.no_grad()
def run():
    net = rt.Network.from_scene(rt.scenes.simple_street_canyon)
    net.scene.tx_array = rt.PlanarArray(1, 2, pattern="tr38901", polarization="VH")
    net.add_sites([[x, 0., 8.] for x in range(-42, 43, 12)], power_dbm=30.)
    grid = dict(center=[0., 0., 1.5], size=[96., 40.], cell_size=[8., 8.], max_depth=1,
                refraction=False, reflection_model="jones")
    maximum = 65536
    ref = net.coverage(samples_per_tx=maximum, **grid)
    print(f"Fixed reference: {maximum * len(net.sectors)} primary rays, {ref.rss.numel()} cells")
    print("rtol,converged,launched,rss_relative_l1,interference_relative_l1,changed_servers")
    for tolerance in (.2, .1, .05):
        result = net.adaptive_coverage(initial_samples=1024, max_samples=maximum, rtol=tolerance, **grid)
        coverage = result.coverage
        print(tolerance, sum(result.converged.values()), sum(result.launched.values()),
              relative_change(coverage.rss, ref.rss),
              relative_change(coverage.interference, ref.interference),
              int((coverage.cell_ind != ref.cell_ind).sum()), sep=",")


if __name__ == "__main__":
    run()
