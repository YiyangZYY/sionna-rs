//! Lambertian scattering after the slab solve, following Sionna RT 2.2.1
//! `radio_materials/radio_material.py`. Each TX polarization has its own
//! incident and reflected field magnitude. Both share one real rotation.

use std::f32::consts::PI;

/// Change from the implicit basis to theta. Away from the poles the
/// bases coincide. Near a pole the implicit axis is projected negative X.
/// For unit k, its projections onto theta and minus phi give (c, s).
fn rotation([x, y, z]: [f32; 3]) -> (f32, f32) {
    if z.abs() <= 1. - 5e-7 {
        return (1., 0.);
    }
    let rho = (x * x + y * y).sqrt();
    if rho < 100. * f32::EPSILON {
        return (-z.signum(), 0.);
    }
    let norm = rho * (1. - x * x).sqrt();
    (-z * x / norm, -y / norm)
}

pub(super) fn scatter(
    incident: [f32; 3],
    outgoing: [f32; 3],
    normal: [f32; 3],
    field: [f32; 4],
    reflected: [f32; 4],
    xpd: [f32; 4],
    scattering_sqrt_angle: f32,
) -> [f32; 4] {
    let magnitude = |v: [f32; 4]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let input = magnitude(field);
    if input == 0. {
        return [0.; 4];
    }
    let cosine = normal.iter().zip(outgoing).map(|(a, b)| a * b).sum::<f32>();
    let gain = scattering_sqrt_angle * (cosine.abs() / PI).sqrt() * (magnitude(reflected) / input);
    let (ci, si) = rotation(incident);
    let (co, so) = rotation(outgoing);
    let mut result = [0.; 4];
    for j in [0, 2] {
        let u = ci * field[j] + si * field[j + 1];
        let v = ci * field[j + 1] - si * field[j];
        let a = xpd[0] * u + xpd[1] * v;
        let b = xpd[2] * u + xpd[3] * v;
        result[j] = gain * (co * a - so * b);
        result[j + 1] = gain * (so * a + co * b);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_incidence_swaps_polarizations() {
        let field = [1., 2., 3., 4.];
        let normal = [0., 0., 1.];
        let out = scatter(
            [0., 0., -1.],
            normal,
            normal,
            field,
            field,
            [0., -1., 1., 0.],
            PI.sqrt(),
        );
        for (actual, expected) in out.into_iter().zip([2., -1., 4., -3.]) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }
}
