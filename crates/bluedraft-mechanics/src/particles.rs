//! Compact, fixed-step XPBD for cords, cloth and solids. The liquid mode
//! projects local density constraints and applies neighbour viscosity.
use glam::DVec3 as V;

fn exact_usize(v: f64, code: &str) -> Result<usize, String> {
    if !v.is_finite() || v < 0.0 || v.fract() != 0.0 || v > (usize::MAX as f64) {
        return Err(code.to_string());
    }
    Ok(v as usize)
}

/// [count,links,boxes,dt,radius,floor,tension,liquid,wind],
/// N * [xyz,prevXyz,inverse mass], E * [i,j,length], B * [low,high].
pub fn advance(d: &mut [f64]) -> Result<(), String> {
    if d.len() < 9 {
        return Err("invalid_buffer_length".into());
    }
    if !d.iter().all(|n| n.is_finite()) {
        return Err("non_finite_input".into());
    }
    let n = exact_usize(d[0], "invalid_particle_count")?;
    let e = exact_usize(d[1], "invalid_edge_count")?;
    let b = exact_usize(d[2], "invalid_obstacle_count")?;
    if n == 0 || n > 2048 {
        return Err("particle_count_out_of_range".into());
    }
    if e > 16000 {
        return Err("edge_count_out_of_range".into());
    }
    if b > 128 {
        return Err("obstacle_count_out_of_range".into());
    }
    if d[7] != 0.0 && d[7] != 1.0 {
        return Err("invalid_fluid_flag".into());
    }
    let fluid = d[7] == 1.0;
    if fluid && n > 512 {
        return Err("fluid_particle_limit_exceeded".into());
    }
    let expected_len = 9usize
        .checked_add(7 * n)
        .and_then(|v| v.checked_add(3 * e))
        .and_then(|v| v.checked_add(6 * b))
        .ok_or_else(|| "invalid_buffer_length".to_string())?;
    if d.len() != expected_len {
        return Err("invalid_buffer_length".into());
    }
    if d[3] <= 0.0 {
        return Err("invalid_dt".into());
    }
    if d[4] <= 0.0 {
        return Err("invalid_radius".into());
    }
    if d[6] < 0.0 {
        return Err("invalid_tension".into());
    }

    // Validate edge indices/lengths and obstacle bounds before mutating buffer.
    let edges_slice = &d[9 + 7 * n..9 + 7 * n + 3 * e];
    let mut parsed_edges = Vec::with_capacity(e);
    for edge in edges_slice.chunks_exact(3) {
        let i = exact_usize(edge[0], "invalid_edge_index")?;
        let j = exact_usize(edge[1], "invalid_edge_index")?;
        if i >= n || j >= n {
            return Err("invalid_edge_index".into());
        }
        if edge[2] < 0.0 {
            return Err("invalid_edge_length".into());
        }
        parsed_edges.push((i, j, edge[2]));
    }
    for bb in d[9 + 7 * n + 3 * e..].chunks_exact(6) {
        if bb[0] > bb[3] || bb[1] > bb[4] || bb[2] > bb[5] {
            return Err("invalid_obstacle_bounds".into());
        }
    }

    let dt = d[3].clamp(0.001, 0.033);
    let r = d[4].max(1e-5);
    let floor = d[5] + r;
    let alpha = d[6].max(0.) / (dt * dt);
    let wind = d[8];
    let mut p = Vec::with_capacity(n);
    let mut prev = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    for point in d[9..].chunks_exact(7).take(n) {
        let a = V::from_slice(point);
        let old = V::from_slice(&point[3..]);
        let mass = point[6].clamp(0., 1.);
        let v = (a - old).clamp_length_max(dt * 12.) * (if fluid { 0.999 } else { 0.992 });
        p.push(if mass == 0. {
            a
        } else {
            a + v + V::new(wind, -9.81, 0.) * dt * dt
        });
        prev.push(a);
        w.push(mass)
    }
    let mut lambda = vec![0.; e];
    let mut neighbours = vec![];
    if fluid {
        for i in 0..n {
            for j in i + 1..n {
                if p[i].distance_squared(p[j]) < 36. * r * r {
                    neighbours.push((i, j))
                }
            }
        }
    }
    for _ in 0..7 {
        for (k, &(i, j, rest_len)) in parsed_edges.iter().enumerate() {
            if w[i] + w[j] == 0. {
                continue;
            }
            let v = p[j] - p[i];
            let len = v.length().max(1e-10);
            let dl = (rest_len - len - alpha * lambda[k]) / (w[i] + w[j] + alpha);
            lambda[k] += dl;
            let step = v * (dl / len);
            p[i] -= step * w[i];
            p[j] += step * w[j]
        }
        if fluid {
            let mut rho = vec![0.; n];
            for &(i, j) in &neighbours {
                let q = (1. - p[i].distance(p[j]) / (4. * r)).max(0.);
                rho[i] += q * q;
                rho[j] += q * q;
            }
            for &(i, j) in &neighbours {
                let v = p[j] - p[i];
                let len = v.length().max(1e-9);
                let q = (1. - len / (4. * r)).max(0.);
                let pressure = (rho[i] + rho[j] - 4.1).clamp(-0.15, 1.) * q * 0.09 * r;
                let diff = (2. * r - len).max(0.) * 0.45 + pressure;
                let delta = v * (diff / len);
                p[i] -= delta * w[i];
                p[j] += delta * w[j]
            }
        }
        for i in 0..n {
            if w[i] == 0. {
                continue;
            }
            for bb in d[9 + 7 * n + 3 * e..].chunks_exact(6) {
                let lo = V::from_slice(bb) - V::splat(r);
                let hi = V::from_slice(&bb[3..]) + V::splat(r);
                if p[i].cmpgt(lo).all() && p[i].cmplt(hi).all() {
                    let a = p[i] - lo;
                    let c = hi - p[i];
                    let m = a.min(c);
                    let k = if m.x <= m.y.min(m.z) {
                        0
                    } else if m.y <= m.z {
                        1
                    } else {
                        2
                    };
                    p[i][k] = if a[k] < c[k] { lo[k] } else { hi[k] };
                    prev[i][k] = p[i][k];
                }
            }
            if p[i].y < floor {
                p[i].y = floor;
                prev[i].y = floor;
                prev[i] = prev[i].lerp(p[i], if fluid { 0.04 } else { 0.25 })
            }
        }
    }
    if fluid {
        for (i, j) in neighbours {
            if p[i].distance_squared(p[j]) < 12. * r * r {
                let v = ((p[i] - prev[i]) - (p[j] - prev[j])) * 0.022;
                prev[i] += v;
                prev[j] -= v;
            }
        }
    }
    for i in 0..n {
        p[i].write_to_slice(&mut d[9 + 7 * i..]);
        prev[i].write_to_slice(&mut d[12 + 7 * i..]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn falls_and_honours_anchor() {
        let mut a = [
            2., 1., 0., 0.016, 0.02, 0., 0., 0., 0., 0., 1., 0., 0., 1., 0., 0., 0.3, 1., 0., 0.3,
            1., 0., 1., 0., 1., 0.3,
        ];
        for _ in 0..100 {
            advance(&mut a).unwrap();
        }
        assert_eq!(a[10], 1.);
        assert!(a[17] < 0.98);
        assert!((V::from_slice(&a[9..]).distance(V::from_slice(&a[16..])) - 0.3).abs() < 0.0001)
    }

    #[test]
    fn liquid_separates() {
        let mut a = [
            2., 0., 0., 0.016, 0.02, 0., 0., 1., 0., 0., 1., 0., 0., 1., 0., 1., 0.01, 1., 0.,
            0.01, 1., 0., 1.,
        ];
        for _ in 0..100 {
            advance(&mut a).unwrap();
        }
        assert!(a[16] - a[9] > 0.02);
        assert!(a[10] >= 0.02);
    }

    #[test]
    fn rejects_invalid_and_silent_hazard_inputs() {
        // Short buffer
        assert_eq!(advance(&mut [1.0, 0.0]).unwrap_err(), "invalid_buffer_length");

        // Fractional particle count
        let mut frac = [
            2.5, 0., 0., 0.016, 0.02, 0., 0., 0., 0., 0., 1., 0., 0., 1., 0., 1., 0., 1., 0., 0.,
            1., 0., 1.,
        ];
        assert_eq!(advance(&mut frac).unwrap_err(), "invalid_particle_count");

        // Fluid > 512 particles (former silent early-return hazard!)
        let n = 513usize;
        let mut fluid_over = vec![0.0; 9 + 7 * n];
        fluid_over[0] = n as f64;
        fluid_over[3] = 0.016;
        fluid_over[4] = 0.02;
        fluid_over[7] = 1.0;
        assert_eq!(
            advance(&mut fluid_over).unwrap_err(),
            "fluid_particle_limit_exceeded"
        );

        // Fractional edge index
        let mut bad_edge = [
            2., 1., 0., 0.016, 0.02, 0., 0., 0., 0., 0., 1., 0., 0., 1., 0., 0., 0.3, 1., 0., 0.3,
            1., 0., 1., 0.5, 1., 0.3,
        ];
        assert_eq!(advance(&mut bad_edge).unwrap_err(), "invalid_edge_index");

        // Non-finite input
        let mut nan_buf = [
            2., 0., 0., 0.016, 0.02, 0., 0., 0., f64::NAN, 0., 1., 0., 0., 1., 0., 1., 0.1, 1., 0.,
            0.1, 1., 0., 1.,
        ];
        assert_eq!(advance(&mut nan_buf).unwrap_err(), "non_finite_input");

        // Trailing extra f64 element (exact length enforced!)
        let mut extra = vec![
            2., 0., 0., 0.016, 0.02, 0., 0., 0., 0., 0., 1., 0., 0., 1., 0., 1., 0.1, 1., 0., 0.1,
            1., 0., 1., 0.,
        ];
        assert_eq!(advance(&mut extra).unwrap_err(), "invalid_buffer_length");
    }
}
