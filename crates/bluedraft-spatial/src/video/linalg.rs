//! Self-contained pure-Rust double-precision linear algebra for SfM, PnP, SVD, and Schur-complement BA.

use glam::{DMat3, DVec3};

/// Symmetric Jacobi eigendecomposition of an `n x n` symmetric matrix `a` (row-major).
/// Returns `(eigenvalues, eigenvectors_col_major)` sorted in **ascending** eigenvalue order,
/// where column `k` (`v[r * n + k]`) is the unit eigenvector for `eigenvalues[k]`.
pub fn jacobi_eigen_sym(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    debug_assert_eq!(a_in.len(), n * n);
    let mut a = a_in.to_vec();
    let mut v = vec![0.0; n * n];
    jacobi_rotations(&mut a, &mut v, n);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[i * n + i].total_cmp(&a[j * n + j]));
    let mut vals = Vec::with_capacity(n);
    let mut vecs = vec![0.0; n * n];
    for (dst_col, &src_col) in order.iter().enumerate() {
        vals.push(a[src_col * n + src_col]);
        for r in 0..n {
            vecs[r * n + dst_col] = v[r * n + src_col];
        }
    }
    (vals, vecs)
}

// Inline the common rotation loop so the compiler can specialize the small
// fixed dimensions of the camera and triangulation solvers. Preserve the
// pivot order and convergence test of the full eigendecomposition.
#[inline(always)]
fn jacobi_rotations(a: &mut [f64], v: &mut [f64], n: usize) {
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let max_sweeps = 64 * n * n;
    for _ in 0..max_sweeps {
        let mut p = 0;
        let mut q = 1.min(n.saturating_sub(1));
        let mut max_off = 0.0;
        for i in 0..n {
            for j in (i + 1)..n {
                let val = a[i * n + j].abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off <= 1e-14 {
            break;
        }
        let app = a[p * n + p];
        let aqq = a[q * n + q];
        let apq = a[p * n + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p * n + p] = app - t * apq;
        a[q * n + q] = aqq + t * apq;
        a[p * n + q] = 0.0;
        a[q * n + p] = 0.0;
        for r in 0..n {
            if r != p && r != q {
                let arp = a[r * n + p];
                let arq = a[r * n + q];
                let nrp = c * arp - s * arq;
                let nrq = s * arp + c * arq;
                a[r * n + p] = nrp;
                a[p * n + r] = nrp;
                a[r * n + q] = nrq;
                a[q * n + r] = nrq;
            }
        }
        for r in 0..n {
            let vrp = v[r * n + p];
            let vrq = v[r * n + q];
            v[r * n + p] = c * vrp - s * vrq;
            v[r * n + q] = s * vrp + c * vrq;
        }
    }
}

// RANSAC needs just the lowest column. Avoid allocating and sorting an
// entire eigensystem for every hypothesis.
fn null_column<const SIZE: usize>(ata: &[f64; SIZE], n: usize) -> Vec<f64> {
    let mut a = *ata;
    let mut v = [0.; SIZE];
    jacobi_rotations(&mut a, &mut v, n);
    let mut k = 0;
    for i in 1..n {
        if a[i * n + i].total_cmp(&a[k * n + k]).is_lt() {
            k = i;
        }
    }
    (0..n).map(|r| v[r * n + k]).collect()
}

/// Smallest right singular vector of an `m x n` matrix given as `ata = A^T A` (`n x n` row-major).
pub fn smallest_eigenvector_sym(ata: &[f64], n: usize) -> Vec<f64> {
    match (n, ata.len()) {
        (4, 16) => return null_column::<16>(ata.try_into().unwrap(), 4),
        (9, 81) => return null_column::<81>(ata.try_into().unwrap(), 9),
        (12, 144) => return null_column::<144>(ata.try_into().unwrap(), 12),
        _ => {}
    }
    let (_vals, vecs) = jacobi_eigen_sym(ata, n);
    (0..n).map(|r| vecs[r * n]).collect()
}

/// Exact 3x3 SVD: `M = U * diag(s0, s1, s2) * V^T` with `s0 >= s1 >= s2 >= 0`
/// and `U`, `V` orthogonal (not necessarily proper; callers can adjust determinant if needed).
pub fn svd_3x3(m: DMat3) -> (DMat3, [f64; 3], DMat3) {
    let mtm = m.transpose() * m;
    let mut ata = [0.0; 9];
    for r in 0..3 {
        for c in 0..3 {
            ata[r * 3 + c] = mtm.col(c)[r];
        }
    }
    let (vals, vecs) = jacobi_eigen_sym(&ata, 3);
    // Reverse order so s0 >= s1 >= s2.
    let v_cols = [
        DVec3::new(vecs[2], vecs[5], vecs[8]).normalize(),
        DVec3::new(vecs[1], vecs[4], vecs[7]).normalize(),
        DVec3::new(vecs[0], vecs[3], vecs[6]).normalize(),
    ];
    let s = [
        vals[2].max(0.0).sqrt(),
        vals[1].max(0.0).sqrt(),
        vals[0].max(0.0).sqrt(),
    ];
    let v = DMat3::from_cols(v_cols[0], v_cols[1], v_cols[2]);

    let mut u_cols = [DVec3::ZERO; 3];
    let mut valid = 0usize;
    for k in 0..3 {
        let mv = m * v_cols[k];
        let len = mv.length();
        if len > 1e-12 {
            u_cols[k] = mv / len;
            valid += 1;
        }
    }
    if valid == 2 {
        // Gram-Schmidt orthogonalize u1 against u0, then cross for u2.
        u_cols[1] = (u_cols[1] - u_cols[0] * u_cols[0].dot(u_cols[1])).normalize_or_zero();
        u_cols[2] = u_cols[0].cross(u_cols[1]).normalize_or_zero();
    } else if valid == 1 {
        let ref_v = if u_cols[0].x.abs() < 0.9 {
            DVec3::X
        } else {
            DVec3::Y
        };
        u_cols[1] = u_cols[0].cross(ref_v).normalize();
        u_cols[2] = u_cols[0].cross(u_cols[1]).normalize();
    } else if valid == 0 {
        u_cols = [DVec3::X, DVec3::Y, DVec3::Z];
    } else {
        // Re-orthonormalize mildly for numerical tightness.
        u_cols[1] = (u_cols[1] - u_cols[0] * u_cols[0].dot(u_cols[1])).normalize();
        let u2_raw = u_cols[0].cross(u_cols[1]).normalize();
        u_cols[2] = if u2_raw.dot(u_cols[2]) < 0.0 {
            -u2_raw
        } else {
            u2_raw
        };
    }
    let u = DMat3::from_cols(u_cols[0], u_cols[1], u_cols[2]);
    (u, s, v)
}

/// Project a near-rotation 3x3 matrix onto SO(3).
pub fn project_so3(m: DMat3) -> DMat3 {
    let (u, _s, v) = svd_3x3(m);
    let mut r = u * v.transpose();
    if r.determinant() < 0.0 {
        let u_fix = DMat3::from_cols(u.x_axis, u.y_axis, -u.z_axis);
        r = u_fix * v.transpose();
    }
    r
}

/// Skew-symmetric cross-product matrix `[v]x`.
#[inline]
pub fn skew(v: DVec3) -> DMat3 {
    DMat3::from_cols(
        DVec3::new(0.0, v.z, -v.y),
        DVec3::new(-v.z, 0.0, v.x),
        DVec3::new(v.y, -v.x, 0.0),
    )
}

/// Rodrigues exponential map `exp([w]x)` in SO(3).
pub fn so3_exp(w: DVec3) -> DMat3 {
    let theta2 = w.length_squared();
    let k = skew(w);
    if theta2 < 1e-12 {
        DMat3::IDENTITY + k + (k * k) * 0.5
    } else {
        let theta = theta2.sqrt();
        DMat3::IDENTITY + k * (theta.sin() / theta) + (k * k) * ((1.0 - theta.cos()) / theta2)
    }
}

/// Solve a dense `n x n` linear system `A x = b` via partial-pivoting Gaussian elimination.
/// Returns `None` if singular or non-finite.
pub fn solve_linear(a_in: &[f64], b_in: &[f64], n: usize) -> Option<Vec<f64>> {
    debug_assert_eq!(a_in.len(), n * n);
    debug_assert_eq!(b_in.len(), n);
    if n == 0 {
        return Some(Vec::new());
    }
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for k in 0..n {
        let mut piv = k;
        let mut max_val = a[k * n + k].abs();
        for i in (k + 1)..n {
            let v = a[i * n + k].abs();
            if v > max_val {
                max_val = v;
                piv = i;
            }
        }
        if !max_val.is_finite() || max_val < 1e-15 {
            return None;
        }
        if piv != k {
            for j in k..n {
                a.swap(k * n + j, piv * n + j);
            }
            b.swap(k, piv);
        }
        let diag = a[k * n + k];
        for i in (k + 1)..n {
            let f = a[i * n + k] / diag;
            if f == 0.0 {
                continue;
            }
            a[i * n + k] = 0.0;
            for j in (k + 1)..n {
                a[i * n + j] -= f * a[k * n + j];
            }
            b[i] -= f * b[k];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i * n + j] * x[j];
        }
        let val = sum / a[i * n + i];
        if !val.is_finite() {
            return None;
        }
        x[i] = val;
    }
    Some(x)
}

/// Solve an SPD `n x n` linear system `A x = b` via Cholesky `L L^T`. Falls back to `solve_linear`.
pub fn solve_spd(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    if n == 0 {
        return Some(Vec::new());
    }
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            let lhs = &l[i * n..i * n + j];
            let rhs = &l[j * n..j * n + j];
            for (&x, &y) in lhs.iter().zip(rhs) {
                sum -= x * y;
            }
            if i == j {
                if sum <= 1e-15 || !sum.is_finite() {
                    return solve_linear(a, b, n);
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * x[k];
        }
        let val = sum / l[i * n + i];
        if !val.is_finite() {
            return solve_linear(a, b, n);
        }
        x[i] = val;
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimal_column_matches_sorted_eigensystem() {
        for n in [4, 9, 12] {
            let a = (0..n * n)
                .map(|i| ((i / n + 1) * (i % n + 1) % 13) as f64)
                .collect::<Vec<_>>();
            for m in [&a[..], &vec![0.; n * n]] {
                let (_, v) = jacobi_eigen_sym(m, n);
                assert_eq!(
                    smallest_eigenvector_sym(m, n),
                    v.iter().step_by(n).copied().collect::<Vec<_>>()
                );
            }
        }
    }
    #[test]
    fn svd_3x3_reconstructs_arbitrary_matrix() {
        let m = DMat3::from_cols(
            DVec3::new(3.0, 1.0, -2.0),
            DVec3::new(-1.0, 4.0, 0.5),
            DVec3::new(2.0, -0.5, 1.5),
        );
        let (u, s, v) = svd_3x3(m);
        let recon = u * DMat3::from_diagonal(DVec3::from_array(s)) * v.transpose();
        for c in 0..3 {
            assert!((m.col(c) - recon.col(c)).length() < 1e-10);
        }
        assert!(s[0] >= s[1] && s[1] >= s[2]);
    }

    #[test]
    fn so3_exp_is_proper_rotation() {
        let r = so3_exp(DVec3::new(0.3, -0.7, 0.25));
        assert!((r.determinant() - 1.0).abs() < 1e-12);
        let id = r.transpose() * r;
        for c in 0..3 {
            assert!((id.col(c) - DMat3::IDENTITY.col(c)).length() < 1e-12);
        }
    }

    #[test]
    fn spd_and_linear_solvers_agree() {
        let a = [4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.5];
        let b = [1.0, 2.0, -1.0];
        let x1 = solve_spd(&a, &b, 3).unwrap();
        let x2 = solve_linear(&a, &b, 3).unwrap();
        for i in 0..3 {
            assert!((x1[i] - x2[i]).abs() < 1e-12);
        }
    }
}
