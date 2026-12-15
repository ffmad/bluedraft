//! Estimate exposure only between cameras seeing the same surface.
//! A strong change must persist over matched, unsaturated samples in
//! several views. Movement between a dark object and a bright wall
//! alone is not evidence of camera gain.
use super::{visibility::Sample, *};
const HALF_STOP: f64 = std::f64::consts::SQRT_2;

fn supported_jump(mut ratios: Vec<f64>) -> bool {
    if ratios.len() < 32 {
        return false;
    }
    let med = ratios.len() / 2;
    let mid = *ratios.select_nth_unstable_by(med, f64::total_cmp).1;
    if (1. / HALF_STOP..=HALF_STOP).contains(&mid) {
        return false;
    }
    let good = ratios
        .iter()
        .filter(|&&r| (0.8..=1.25).contains(&(r / mid)))
        .count();
    good * 3 >= ratios.len() * 2
}

pub(super) fn needs_adjustment(keys: &[Key], k: &Lens) -> bool {
    let w = k.width as usize;
    let mut supported = 0;
    for (i, a) in keys.iter().enumerate() {
        for b in &keys[i + 1..] {
            let mut ratios = vec![];
            for y in 1..23 {
                for x in 1..31 {
                    let p = (y * k.height as usize / 24) * w + x * w / 32;
                    let z = a.depth[p] as f64;
                    if z <= 0. {
                        continue;
                    }
                    let xyz = a.raw.camera.unproject(k, center(p, w), z);
                    let Some((q, d)) = b.raw.camera.project(k, xyz) else {
                        continue;
                    };
                    let zb = b.at(q, 0.08);
                    if zb <= 0. || (zb - d).abs() > 0.12 * d.min(zb) {
                        continue;
                    }
                    let (a, b) = (luminance(a.raw.color(p)), luminance(b.raw.color_at(q)));
                    if (20.0..=235.0).contains(&a) && (20.0..=235.0).contains(&b) {
                        ratios.push((a + 8.) / (b + 8.));
                    }
                }
            }
            if supported_jump(ratios) {
                supported += 1;
            }
            if supported >= 2 {
                return true;
            }
        }
    }
    false
}

// Estimate shared texture gains from the overlap graph. Only a supported
// exposure jump enables per-channel matching. For stable indoor lighting,
// use midtones with similar chromaticity and favor the original exposure.
pub(super) fn balance(
    keys: &mut [Key],
    layers: &[Vec<Sample>],
    k: &Lens,
    nx: usize,
    changes: bool,
) -> Vec<DVec3> {
    let y = |c: DVec3| c.dot(DVec3::new(0.2126, 0.7152, 0.0722));
    let n = keys.len();
    let mut pair_gain = vec![DVec3::ONE; n * n];
    let mut has_pair = vec![false; n * n];
    let mut edges = vec![];
    for (i, a) in keys.iter().enumerate() {
        for (j, b) in keys.iter().enumerate().skip(i + 1) {
            let tol = (1.1 * a.sigma.hypot(b.sigma)).clamp(0.05, 0.10);
            let mut ratios: [Vec<f64>; 3] = [vec![], vec![], vec![]];
            let mut delta = vec![];
            for gy in (0..layers[i].len() / nx).step_by(3) {
                for gx in (0..nx).step_by(3) {
                    let s = layers[i][gy * nx + gx];
                    if s.z <= 0. {
                        continue;
                    }
                    let Some((p, z)) = b.raw.camera.project(k, s.pos.as_dvec3()) else {
                        continue;
                    };
                    let other = b.at(p, 0.08);
                    if other <= 0. || (other - z).abs() > tol * other.min(z) {
                        continue;
                    }
                    if !changes {
                        let ca = a.raw.color(STEP * (gy * k.width as usize + gx));
                        let cb = b.raw.color_at(p);
                        let (u, v) = (y(ca), y(cb));
                        if (35.0..=205.).contains(&u)
                            && (35.0..=205.).contains(&v)
                            && (ca / u - cb / v).abs().element_sum() < 0.16
                        {
                            delta.push((u / v).ln());
                        }
                        continue;
                    }
                    let ca = a.raw.color(STEP * (gy * k.width as usize + gx)).to_array();
                    let cb = b.raw.color_at(p).to_array();
                    for ch in 0..3 {
                        if (18.0..=242.).contains(&ca[ch]) && (18.0..=242.).contains(&cb[ch]) {
                            ratios[ch].push((ca[ch] + 8.) / (cb[ch] + 8.));
                        }
                    }
                }
            }
            if !changes {
                if delta.len() >= 30 {
                    edges.push((i, j, (delta.len() as f64 / 250.).min(1.), median(delta)));
                }
                continue;
            }
            let min_ch = ratios[0].len().min(ratios[1].len()).min(ratios[2].len());
            if min_ch >= 30 {
                let [r0, r1, r2] = ratios;
                let g = DVec3::new(median(r0), median(r1), median(r2))
                    .clamp(DVec3::splat(0.35), DVec3::splat(2.85));
                pair_gain[i * n + j] = g;
                pair_gain[j * n + i] = DVec3::ONE / g;
                has_pair[i * n + j] = true;
                has_pair[j * n + i] = true;
                let lum_ratio = 0.2126 * g.x + 0.7152 * g.y + 0.0722 * g.z;
                edges.push((i, j, (min_ch as f64 / 250.).min(1.), lum_ratio.ln()));
            }
        }
    }
    if !edges.is_empty() {
        let mut gains = vec![0.; n];
        let (steps, penalty, low, high) = if changes {
            (40, 0.12, 0.82, 1.48)
        } else {
            (30, 0.65, 0.9, 1.12)
        };
        for _ in 0..steps {
            let mut weight = vec![0.; n];
            let mut sum = vec![0.; n];
            for &(i, j, w, d) in &edges {
                sum[i] += w * (gains[j] + d);
                weight[i] += w;
                sum[j] += w * (gains[i] - d);
                weight[j] += w;
            }
            for i in 0..n {
                gains[i] = (gains[i] + sum[i] / (weight[i] + penalty)) * 0.5;
            }
            let active: Vec<f64> = gains
                .iter()
                .zip(&weight)
                .filter_map(|(&g, &w)| (w > 0.).then_some(g))
                .collect();
            if !active.is_empty() {
                let center = if changes {
                    median(active)
                } else {
                    gains.iter().sum::<f64>() / active.len() as f64
                };
                for i in 0..n {
                    if weight[i] > 0. {
                        gains[i] -= center;
                    }
                }
            }
        }
        for (v, g) in keys.iter_mut().zip(gains) {
            v.gain = (-g).exp().clamp(low, high);
        }
    }
    for i in 0..n {
        for j in 0..n {
            if i != j && !has_pair[i * n + j] {
                pair_gain[i * n + j] = DVec3::splat(keys[j].gain / keys[i].gain);
            }
        }
    }
    pair_gain
}

// Symmetric exposure-normalized photometric check in geometric-mean exposure space
// with strict 8-bit sensor ceiling handling (dark reflections never match clipped white).
pub(super) fn color_matches(ca: DVec3, cb: DVec3, g_ab: DVec3) -> bool {
    let [ar, ag, ab] = ca.to_array();
    let [br, bg, bb] = cb.to_array();
    let [gr, gg, gb] = g_ab.to_array();
    let chan = |a: f64, b: f64, g: f64| -> f64 {
        if (a >= 246. && b * g >= 246.) || (b >= 246. && a / g >= 246.) {
            0.
        } else {
            let s = g.sqrt();
            (a / s - b * s).abs()
        }
    };
    chan(ar, br, gr).max(chan(ag, bg, gg)).max(chan(ab, bb, gb)) <= 48.
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn change_requires_a_consistent_jump() {
        assert!(supported_jump(vec![0.55; 50]));
        assert!(supported_jump(vec![1.9; 50]));
        assert!(!supported_jump(vec![1.15; 50]));
        assert!(!supported_jump(vec![2.; 7]));
        let mixed = (0..40).map(|i| if i % 2 == 0 { 0.6 } else { 2. }).collect();
        assert!(!supported_jump(mixed));
    }

    #[test]
    fn verify_color_in_both_directions_including_sensor_clipping() {
        let a = DVec3::new(255., 160., 72.);
        let gain = DVec3::new(2.5, 2., 1.2);
        for (b, ok) in [
            (DVec3::new(175., 80., 60.), true),
            (DVec3::new(16., 80., 60.), false),
            (DVec3::new(170., 140., 200.), false),
        ] {
            assert_eq!(color_matches(a, b, gain), ok);
            assert_eq!(color_matches(b, a, DVec3::ONE / gain), ok);
        }
    }
}
