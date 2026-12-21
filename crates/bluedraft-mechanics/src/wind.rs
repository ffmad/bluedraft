//! Pure-Rust deterministic aerodynamic wind solver (`bluedraft.wind-solve.v1`)
//! for `anchored_stem` (1D cantilevered flexible rod) and `anchored_banner`
//! (2D triangulated flexible cloth/banner with winding-invariant aerodynamics).
//!
//! Units & Axes:
//!   - Internal integration runs strictly in SI metres (`m`), seconds (`s`),
//!     kilograms (`kg`), Newtons (`N`), right-handed `+Y`-up.
//!   - Caller `units` (`"m"` | `"mm"`) scales POSITIONS ONLY.
//!   - `_mps` / `_mps2` vectors are ALWAYS SI; direction vectors are unitless.
//!   - Exact `+Z` -> `+Y` conversion: `[x, y, z] -> [x, z, -y]`; inverse `[X, Y, Z] -> [X, -Z, Y]`.
//!   - Aerodynamics strictly separates normal pressure drag, along-flow tangential skin drag,
//!     and orthogonal aerodynamic lift.

use glam::DVec3 as V;
use serde_json::{json, Value};
use std::f64::consts::PI;

pub const WIND_REQUEST_SCHEMA: &str = "bluedraft.wind-request.v1";
pub const WIND_SOLVE_SCHEMA: &str = "bluedraft.wind-solve.v1";
pub const MAX_SUBJECTS: usize = 32;
pub const MAX_TOTAL_VERTICES: usize = 4096;
pub const MAX_FRAME_COUNT: usize = 2881;
pub const MAX_AGGREGATE_WORK: usize = 25_000_000;
pub const MAX_OUTPUT_BYTES: usize = 16 * 1024 * 1024;
const G_STD: f64 = 9.80665;
/// O(dt^2)-vanishing Energy-Decaying Momentum-Conserving (EDMC) stabilization rate (1/s):
/// damps Nyquist axial/stretch ringing identically across step sizes (beta = gamma = rate * dt)
/// while keeping global 2nd-order O(dt^2) accuracy and strictly non-positive energy residual (<= 0).
const EDMC_STAB_HZ: f64 = 4.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Units {
    Meters,
    Millimeters,
}

impl Units {
    fn to_meters(self) -> f64 {
        match self {
            Units::Meters => 1.0,
            Units::Millimeters => 0.001,
        }
    }
    fn as_str(self) -> &'static str {
        match self {
            Units::Meters => "m",
            Units::Millimeters => "mm",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UpAxis {
    PlusY,
    PlusZ,
}

impl UpAxis {
    fn as_str(self) -> &'static str {
        match self {
            UpAxis::PlusY => "+Y",
            UpAxis::PlusZ => "+Z",
        }
    }
    /// Exact right-handed conversion to canonical `+Y`-up:
    /// `+Z` -> `+Y` maps `[x, y, z]` to `[x, z, -y]`.
    fn to_internal_vec(self, v: V) -> V {
        match self {
            UpAxis::PlusY => v,
            UpAxis::PlusZ => V::new(v.x, v.z, -v.y),
        }
    }
    /// Exact inverse from canonical `+Y`-up back to caller axis:
    /// `+Y` -> `+Z` maps `[X, Y, Z]` to `[X, -Z, Y]`.
    fn from_internal_vec(self, v: V) -> V {
        match self {
            UpAxis::PlusY => v,
            UpAxis::PlusZ => V::new(v.x, -v.z, v.y),
        }
    }
    fn to_internal_pos(self, v: V, units: Units) -> V {
        self.to_internal_vec(v) * units.to_meters()
    }
    fn from_internal_pos(self, v: V, units: Units) -> V {
        self.from_internal_vec(v) / units.to_meters()
    }
}

#[derive(Clone)]
struct WindField {
    mean_mps: V,
    air_density: f64,
    seed: u64,
    gusts_enabled: bool,
    gust_amplitude: f64,
    gust_freq_hz: f64,
    spatial_scale_m: f64,
    turbulence_intensity: f64,
    aero_feedback_enabled: bool,
    forcing_stop_s: Option<f64>,
    flow_dir: V,
    perp1: V,
    perp2: V,
    phases: [f64; 6],
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn seed_phase(seed: u64, salt: u64) -> f64 {
    let h = splitmix64(seed ^ salt.wrapping_mul(0x517cc1b727220a95));
    ((h >> 11) as f64) * (2.0 * PI / ((1u64 << 53) as f64))
}

fn orthonormal_basis(dir: V) -> (V, V, V) {
    let d = if dir.length_squared() > 1e-12 {
        dir.normalize()
    } else {
        V::X
    };
    let ref_axis = if d.y.abs() < 0.9 { V::Y } else { V::X };
    let p1 = d.cross(ref_axis).normalize();
    let p2 = d.cross(p1).normalize();
    (d, p1, p2)
}

impl WindField {
    fn new(
        mean_mps: V,
        air_density: f64,
        seed: u64,
        gusts_enabled: bool,
        gust_amplitude: f64,
        gust_freq_hz: f64,
        spatial_scale_m: f64,
        turbulence_intensity: f64,
        aero_feedback_enabled: bool,
        forcing_stop_s: Option<f64>,
    ) -> Self {
        let (flow_dir, perp1, perp2) = orthonormal_basis(mean_mps);
        let phases = [
            seed_phase(seed, 1),
            seed_phase(seed, 2),
            seed_phase(seed, 3),
            seed_phase(seed, 4),
            seed_phase(seed, 5),
            seed_phase(seed, 6),
        ];
        Self {
            mean_mps,
            air_density,
            seed,
            gusts_enabled,
            gust_amplitude,
            gust_freq_hz,
            spatial_scale_m,
            turbulence_intensity,
            aero_feedback_enabled,
            forcing_stop_s,
            flow_dir,
            perp1,
            perp2,
            phases,
        }
    }

    fn envelope(&self, t: f64) -> f64 {
        // Smooth 0.08 s onset avoids discontinuous t=0 shock and keeps dt/2 convergence tight.
        let onset = if t <= 0.0 {
            0.0
        } else if t < 0.08 {
            0.5 * (1.0 - (PI * t / 0.08).cos())
        } else {
            1.0
        };
        let stop = match self.forcing_stop_s {
            None => 1.0,
            Some(t_stop) => {
                if t <= t_stop {
                    1.0
                } else if t < t_stop + 0.05 {
                    0.5 * (1.0 + (PI * (t - t_stop) / 0.05).cos())
                } else {
                    0.0
                }
            }
        };
        onset * stop
    }

    fn velocity(&self, pos: V, t: f64) -> V {
        let env = self.envelope(t);
        if env <= 0.0 {
            return V::ZERO;
        }
        let mut v = self.mean_mps;
        if self.gusts_enabled && self.gust_amplitude > 0.0 {
            let omega = 2.0 * PI * self.gust_freq_hz;
            let ks = 2.0 * PI / self.spatial_scale_m.max(0.25);
            let s_along = pos.dot(self.flow_dir);
            let s_p1 = pos.dot(self.perp1);
            let s_p2 = pos.dot(self.perp2);

            let phi1 = omega * t - 0.35 * ks * s_along + self.phases[0];
            let phi2 = 1.6180339887 * omega * t - 0.55 * ks * s_along + 0.2 * ks * s_p1 + self.phases[1];
            let gust_long = self.gust_amplitude * (0.65 * phi1.sin() + 0.35 * phi2.sin());
            v += self.flow_dir * gust_long;

            if self.turbulence_intensity > 0.0 {
                let amp_t = self.gust_amplitude * self.turbulence_intensity;
                let t1 = (1.31 * omega * t - 0.45 * ks * s_along + 0.35 * ks * s_p2 + self.phases[2]).sin()
                    + 0.45 * (2.17 * omega * t + 0.5 * ks * s_p1 + self.phases[3]).sin();
                let t2 = (1.47 * omega * t - 0.40 * ks * s_along - 0.35 * ks * s_p1 + self.phases[4]).sin()
                    + 0.45 * (2.41 * omega * t + 0.5 * ks * s_p2 + self.phases[5]).sin();
                v += self.perp1 * (amp_t * 0.7 * t1) + self.perp2 * (amp_t * 0.7 * t2);
            }
        }
        v * env
    }
}

struct StemSpec {
    id: String,
    root_pos: V,
    axis_dir: V,
    across_dir: V,
    length_m: f64,
    segments: usize,
    radius_base_m: f64,
    radius_tip_m: f64,
    mass_kg: f64,
    bending_stiffness_nm2: f64,
    damping_ratio: f64,
    drag_coeff: f64,
    skin_drag_coeff: f64,
    lift_coeff: f64,
}

#[derive(Clone, Copy)]
enum Winding {
    Ccw,
    Cw,
}

struct BannerSpec {
    id: String,
    origin: V,
    u_dir: V,
    v_dir: V,
    width_m: f64,
    height_m: f64,
    cols: usize,
    rows: usize,
    areal_density_kg_m2: f64,
    stretch_compliance: f64,
    shear_compliance: f64,
    bend_compliance: f64,
    damping_ratio: f64,
    drag_coeff: f64,
    skin_drag_coeff: f64,
    lift_coeff: f64,
    normal_viscous_speed_mps: f64,
    pinned_indices: Vec<usize>,
    winding: Winding,
}

#[derive(Clone, Default)]
struct EnergyBudgetAcc {
    initial_ke: f64,
    initial_u_grav: f64,
    initial_u_elastic: f64,
    final_ke: f64,
    final_u_grav: f64,
    final_u_elastic: f64,
    net_aero_body_work: f64,
    positive_aero_body_work: f64,
    negative_aero_body_work: f64,
    relative_air_dissipation: f64,
    total_internal_dissipation: f64,
    projection_energy_delta: f64,
    substep_peak_ke: f64,
    fade_end_time_s: Option<f64>,
    fade_end_mech_energy: Option<f64>,
    unforced_net_aero_body_work: f64,
    unforced_internal_dissipation: f64,
    unforced_projection_delta: f64,
}

enum SubjectSpec {
    Stem(StemSpec),
    Banner(BannerSpec),
}

struct WindError {
    code: &'static str,
    message: String,
}

impl WindError {
    fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
    #[cfg(any(target_arch = "wasm32", test))]
    fn to_json(&self) -> Value {
        json!({
            "schema": WIND_SOLVE_SCHEMA,
            "status": "error",
            "code": self.code,
            "message": self.message,
        })
    }
}

fn req_obj<'a>(v: &'a Value, code: &'static str, msg: &str) -> Result<&'a serde_json::Map<String, Value>, WindError> {
    v.as_object().ok_or_else(|| WindError::new(code, msg))
}

fn req_f64(map: &serde_json::Map<String, Value>, key: &str, code: &'static str) -> Result<f64, WindError> {
    let v = map
        .get(key)
        .and_then(|x| x.as_f64())
        .ok_or_else(|| WindError::new(code, format!("Missing or non-numeric field '{key}'")))?;
    if !v.is_finite() {
        return Err(WindError::new("non_finite_input", format!("Non-finite value for '{key}'")));
    }
    Ok(v)
}

fn opt_f64(map: &serde_json::Map<String, Value>, key: &str, default: f64) -> Result<f64, WindError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            let n = v
                .as_f64()
                .ok_or_else(|| WindError::new("invalid_number", format!("Expected finite number for '{key}'")))?;
            if !n.is_finite() {
                return Err(WindError::new("non_finite_input", format!("Non-finite value for '{key}'")));
            }
            Ok(n)
        }
    }
}

fn opt_bool(map: &serde_json::Map<String, Value>, key: &str, default: bool) -> Result<bool, WindError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| WindError::new("invalid_boolean", format!("Expected boolean for '{key}'"))),
    }
}

fn req_usize_range(
    map: &serde_json::Map<String, Value>,
    key: &str,
    lo: usize,
    hi: usize,
    code: &'static str,
) -> Result<usize, WindError> {
    let raw = req_f64(map, key, code)?;
    if raw < 0.0 || raw.fract() != 0.0 || raw > (usize::MAX as f64) {
        return Err(WindError::new(code, format!("Expected integer for '{key}'")));
    }
    let val = raw as usize;
    if val < lo || val > hi {
        return Err(WindError::new(
            code,
            format!("Field '{key}'={val} out of range [{lo}, {hi}]"),
        ));
    }
    Ok(val)
}

fn req_vec3(map: &serde_json::Map<String, Value>, key: &str, code: &'static str) -> Result<V, WindError> {
    let arr = map
        .get(key)
        .and_then(|v| v.as_array())
        .ok_or_else(|| WindError::new(code, format!("Missing 3-vector '{key}'")))?;
    if arr.len() != 3 {
        return Err(WindError::new(code, format!("Expected 3 elements in '{key}'")));
    }
    let mut vals = [0.0f64; 3];
    for (i, item) in arr.iter().enumerate() {
        let n = item
            .as_f64()
            .ok_or_else(|| WindError::new(code, format!("Non-numeric element in '{key}'")))?;
        if !n.is_finite() {
            return Err(WindError::new("non_finite_input", format!("Non-finite element in '{key}'")));
        }
        vals[i] = n;
    }
    Ok(V::from_array(vals))
}

fn opt_vec3(map: &serde_json::Map<String, Value>, key: &str, default: V) -> Result<V, WindError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(_) => req_vec3(map, key, "invalid_vector"),
    }
}

fn req_id(map: &serde_json::Map<String, Value>, key: &str) -> Result<String, WindError> {
    let s = map
        .get(key)
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.len() <= 128)
        .ok_or_else(|| WindError::new("invalid_subject_id", format!("Missing valid '{key}'")))?;
    Ok(s.to_string())
}

fn round_vec3(v: V) -> [f64; 3] {
    let clean = |x: f64| if x == 0.0 { 0.0 } else { x };
    [clean(v.x), clean(v.y), clean(v.z)]
}

fn sort3(a: usize, b: usize, c: usize) -> [usize; 3] {
    let mut s = [a, b, c];
    if s[0] > s[1] {
        s.swap(0, 1);
    }
    if s[1] > s[2] {
        s.swap(1, 2);
    }
    if s[0] > s[1] {
        s.swap(0, 1);
    }
    s
}

/// Compact row-major banded LU factorization with partial pivoting for a general (possibly
/// non-symmetric) `n x n` banded matrix with lower & upper half-bandwidth `bw`.
/// Row `i` stores columns `j in [i - bw ..= i + 2*bw]` at offset `j + bw - i` (width `3*bw + 1`),
/// with the diagonal `j == i` at offset `bw` and `2*bw` superdiagonals reserved for pivot fill-in.
fn banded_lu_factor_in_place(
    lu: &mut [f64],
    l_mult: &mut [f64],
    piv_idx: &mut [usize],
    n: usize,
    bw: usize,
) -> Result<(), WindError> {
    let row_w = 3 * bw + 1;
    for k in 0..n {
        let i_end = (k + bw).min(n - 1);
        let j_end = (k + 2 * bw).min(n - 1);

        let mut piv = k;
        let mut max_abs = lu[k * row_w + bw].abs();
        for i in (k + 1)..=i_end {
            let v = lu[i * row_w + (k + bw - i)].abs();
            if v > max_abs {
                max_abs = v;
                piv = i;
            }
        }
        if !max_abs.is_finite() || max_abs <= 1e-18 {
            return Err(WindError::new(
                "singular_bending_system",
                "Singular banded wind Jacobian matrix",
            ));
        }
        piv_idx[k] = piv;
        if piv != k {
            let off_k = k * row_w + bw;
            let off_p = piv * row_w + (k + bw - piv);
            let span = j_end - k + 1;
            for m in 0..span {
                lu.swap(off_k + m, off_p + m);
            }
        }
        let diag = lu[k * row_w + bw];
        let len = j_end - k;
        let off_k = k * row_w + bw + 1;
        for i in (k + 1)..=i_end {
            let idx_ik = i * row_w + (k + bw - i);
            let mult = lu[idx_ik] / diag;
            l_mult[k * bw + (i - k - 1)] = mult;
            lu[idx_ik] = 0.0;
            if mult != 0.0 && len > 0 {
                let off_i = idx_ik + 1;
                let (head, tail) = lu.split_at_mut(off_i);
                let src = &head[off_k..off_k + len];
                let dst = &mut tail[..len];
                for m in 0..len {
                    dst[m] -= mult * src[m];
                }
            }
        }
    }
    Ok(())
}

fn banded_lu_solve(
    lu: &[f64],
    l_mult: &[f64],
    piv_idx: &[usize],
    n: usize,
    bw: usize,
    rhs: &[f64],
    out: &mut [f64],
) {
    let row_w = 3 * bw + 1;
    out.copy_from_slice(rhs);
    for k in 0..n {
        let piv = piv_idx[k];
        if piv != k {
            out.swap(k, piv);
        }
        let xk = out[k];
        let i_end = (k + bw).min(n - 1);
        let l_base = k * bw;
        for i in (k + 1)..=i_end {
            out[i] -= l_mult[l_base + (i - k - 1)] * xk;
        }
    }
    for k in (0..n).rev() {
        let j_end = (k + 2 * bw).min(n - 1);
        let len = j_end - k;
        let mut s = out[k];
        if len > 0 {
            let src = &lu[k * row_w + bw + 1..k * row_w + bw + 1 + len];
            let xo = &out[k + 1..k + 1 + len];
            for m in 0..len {
                s -= src[m] * xo[m];
            }
        }
        out[k] = s / lu[k * row_w + bw];
    }
}

#[inline]
fn add_mat3_band(lu: &mut [f64], row_w: usize, bw: usize, ord_r: usize, ord_c: usize, m: [[f64; 3]; 3]) {
    let r0 = 3 * ord_r;
    let c0 = 3 * ord_c;
    for a in 0..3 {
        let row = r0 + a;
        let base = row * row_w + c0 + bw - row;
        lu[base] += m[a][0];
        lu[base + 1] += m[a][1];
        lu[base + 2] += m[a][2];
    }
}

#[inline]
fn add_sym3_band(lu: &mut [f64], row_w: usize, bw: usize, ord: usize, b: [f64; 6]) {
    add_mat3_band(
        lu,
        row_w,
        bw,
        ord,
        ord,
        [[b[0], b[1], b[2]], [b[1], b[3], b[4]], [b[2], b[4], b[5]]],
    );
}

#[inline]
fn add_iso3_band(lu: &mut [f64], row_w: usize, bw: usize, ord_r: usize, ord_c: usize, s: f64) {
    let r0 = 3 * ord_r;
    let c0 = 3 * ord_c;
    for a in 0..3 {
        let row = r0 + a;
        lu[row * row_w + (c0 + a) + bw - row] += s;
    }
}

fn solve_stem(
    spec: &StemSpec,
    wind: &WindField,
    gravity: V,
    dt: f64,
    sample_hz: f64,
    frame_count: usize,
    substeps_per_sample: usize,
    units: Units,
    up_axis: UpAxis,
) -> Result<Value, WindError> {
    let n_seg = spec.segments;
    let n_nodes = n_seg + 1;
    let ds = spec.length_m / (n_seg as f64);

    // Rest geometry & continuum mass lumping (sum of segment masses == spec.mass_kg)
    let mut p0 = Vec::with_capacity(n_nodes);
    for i in 0..n_nodes {
        p0.push(spec.root_pos + spec.axis_dir * (i as f64 * ds));
    }

    let mut r_mid = Vec::with_capacity(n_seg);
    let mut seg_w = Vec::with_capacity(n_seg);
    let mut seg_w_sum = 0.0;
    for k in 0..n_seg {
        let s = (k as f64 + 0.5) / (n_seg as f64);
        let r = spec.radius_base_m * (1.0 - s) + spec.radius_tip_m * s;
        r_mid.push(r);
        let w = (r * r).max(1e-10);
        seg_w.push(w);
        seg_w_sum += w;
    }

    let mut mass = vec![0.0; n_nodes];
    for k in 0..n_seg {
        let m_seg = spec.mass_kg * (seg_w[k] / seg_w_sum);
        mass[k] += 0.5 * m_seg;
        mass[k + 1] += 0.5 * m_seg;
    }

    // Discrete Euler-Bernoulli curvature stiffness constant and root clamp target
    let c_bend = spec.bending_stiffness_nm2 / (ds * ds * ds);
    let q0 = spec.root_pos + spec.axis_dir * ds;

    // Exact fundamental cantilever natural frequency via Rayleigh quotient of the actual
    // tapered mass distribution and discrete bending operator on the 1st cantilever mode shape
    // phi(s) = s^2 * (6 - 4*s + s^2) / 3 (matches 3.516/L^2*sqrt(EI*L/m) for uniform rods
    // and accounts accurately for mass concentration near the root on tapered reeds/masts).
    let omega_1 = {
        let mut phi = vec![0.0f64; n_nodes];
        for i in 0..n_nodes {
            let s = (i as f64) / (n_seg as f64);
            phi[i] = s * s * (6.0 - 4.0 * s + s * s) / 3.0;
        }
        let mut num = c_bend * phi[1] * phi[1];
        for k in 1..n_seg {
            let rk = phi[k + 1] - 2.0 * phi[k] + phi[k - 1];
            num += c_bend * rk * rk;
        }
        let mut den = 0.0f64;
        for i in 1..n_nodes {
            den += mass[i] * phi[i] * phi[i];
        }
        (num / den.max(1e-12)).sqrt().max(0.5)
    };
    let c_mass_damp = 2.0 * spec.damping_ratio * omega_1;
    let c_stiff_damp = (0.15 * spec.damping_ratio / omega_1.max(0.5)).min(0.02);

    // Compliant axial inextensibility stiffness (keeps strain << 0.02 while well-conditioned in f64)
    let k_stretch_stem = 1e6f64;

    // Pre-assemble constant scalar bending stiffness pairs for banded 3D Newton (bw_s = 8)
    let n_dof = 3 * n_nodes;
    let bw_s = 8usize.min(n_dof.saturating_sub(1));
    let row_w = 3 * bw_s + 1;
    let mut bend_pairs: Vec<(usize, usize, f64)> = Vec::new();
    {
        let mut map = std::collections::BTreeMap::<(usize, usize), f64>::new();
        // Clamp at node 1: 0.5 * c_bend * ||p[1] - q0||^2
        *map.entry((1, 1)).or_insert(0.0) += c_bend;
        // Curvature triples k = 1..n_seg: 0.5 * c_bend * ||p[k-1] - 2*p[k] + p[k+1]||^2
        for k in 1..n_seg {
            let stencil = [(k - 1, 1.0), (k, -2.0), (k + 1, 1.0)];
            for &(ni, wi) in &stencil {
                if ni == 0 {
                    continue;
                }
                for &(nj, wj) in &stencil {
                    if nj == 0 || nj > ni {
                        continue;
                    }
                    *map.entry((ni, nj)).or_insert(0.0) += c_bend * wi * wj;
                }
            }
        }
        bend_pairs.extend(map.into_iter().map(|((oi, oj), val)| (oi, oj, val)));
    }

    // Ensure across_dir is orthogonal to axis_dir
    let across_base = {
        let rej = spec.across_dir - spec.axis_dir * spec.across_dir.dot(spec.axis_dir);
        if rej.length_squared() > 1e-8 {
            rej.normalize()
        } else {
            orthonormal_basis(spec.axis_dir).1
        }
    };

    let mut lu_band = vec![0.0; n_dof * row_w];
    let mut l_mult = vec![0.0; n_dof * bw_s.max(1)];
    let mut piv_idx = vec![0usize; n_dof];
    let mut rhs_dof = vec![0.0; n_dof];
    let mut delta_dof = vec![0.0; n_dof];

    let mut p = p0.clone();
    let mut v = vec![V::ZERO; n_nodes];
    let mut f_aero = vec![V::ZERO; n_nodes];
    let mut d_aero = vec![[0.0f64; 6]; n_nodes];
    let mut f_ext = vec![V::ZERO; n_nodes];
    let mut grad = vec![V::ZERO; n_nodes];
    let mut p_trial = vec![V::ZERO; n_nodes];

    let mut band_frames = Vec::with_capacity(frame_count);
    let mut tip_positions = Vec::with_capacity(frame_count);
    let mut tip_internal_history = Vec::with_capacity(frame_count);
    let mut ke_history = Vec::with_capacity(frame_count);

    let mut root_max_drift_m = 0.0f64;
    let mut max_strain = 0.0f64;
    let mut max_accel_g = 0.0f64;
    let mut total_aero_impulse = V::ZERO;
    let mut total_gravity_impulse = V::ZERO;
    let mut total_damp_impulse = V::ZERO;
    let mut ke_at_stop: Option<f64> = None;
    let mut ke_release_peak: Option<f64> = None;
    let mut budget = EnergyBudgetAcc::default();

    let substeps_hz = sample_hz * (substeps_per_sample as f64);
    let duration_s = ((frame_count - 1) as f64) / sample_hz;
    let fade_end_target_s: Option<f64> = wind.forcing_stop_s.and_then(|t_stop| {
        let t_fade = t_stop + 0.05;
        let step_f = t_fade * substeps_hz;
        if t_fade < duration_s - 1e-9 && (step_f - step_f.round()).abs() <= 1e-6 {
            Some(t_fade)
        } else {
            None
        }
    });
    budget.fade_end_time_s = fade_end_target_s;

    let eval_stem_potentials = |p_cur: &[V]| -> (f64, f64) {
        let mut u_grav = 0.0f64;
        for i in 1..n_nodes {
            u_grav -= mass[i] * (p_cur[i] - p0[i]).dot(gravity);
        }
        let mut u_elastic = 0.5 * c_bend * (p_cur[1] - q0).length_squared();
        for k in 1..n_seg {
            let rk = p_cur[k + 1] - p_cur[k] * 2.0 + p_cur[k - 1];
            u_elastic += 0.5 * c_bend * rk.length_squared();
        }
        for k in 0..n_seg {
            let diff = (p_cur[k + 1] - p_cur[k]).length() - ds;
            u_elastic += 0.5 * k_stretch_stem * diff * diff;
        }
        (u_grav, u_elastic)
    };

    let vortex_seed_phase = seed_phase(wind.seed, 97);

    let eval_stem_aero_with_damp =
        |p_cur: &[V], v_cur: &[V], t_eval: f64, out_f: &mut [V], out_d: &mut [[f64; 6]]| -> (V, f64) {
            for fi in out_f.iter_mut() {
                *fi = V::ZERO;
            }
            for di in out_d.iter_mut() {
                *di = [0.0; 6];
            }
            let mut net_f = V::ZERO;
            let mut rel_air_power = 0.0f64;
            for k in 0..n_seg {
                let e = p_cur[k + 1] - p_cur[k];
                let len = e.length().max(1e-9);
                let t_hat = e / len;
                let x_mid = 0.5 * (p_cur[k] + p_cur[k + 1]);
                let v_mid = 0.5 * (v_cur[k] + v_cur[k + 1]);
                let v_wind = wind.velocity(x_mid, t_eval);
                let v_rel = if wind.aero_feedback_enabled {
                    v_wind - v_mid
                } else {
                    v_wind
                };

                let v_a = t_hat * v_rel.dot(t_hat);
                let v_n = v_rel - v_a;
                let vn_mag = v_n.length();
                let va_mag = v_a.length();

                let a_proj = 2.0 * r_mid[k] * ds;
                let a_wet = 2.0 * PI * r_mid[k] * ds;
                let q = 0.5 * wind.air_density;

                let f_drag_n = v_n * (q * a_proj * spec.drag_coeff * vn_mag);
                let f_skin = v_a * (q * a_wet * spec.skin_drag_coeff * va_mag);

                // Transverse vortex-shedding lift orthogonal to both segment tangent and normal flow
                let f_lift = if wind.aero_feedback_enabled && spec.lift_coeff > 0.0 && vn_mag > 1e-6 {
                    let l_vec = t_hat.cross(v_n);
                    let l_len = l_vec.length();
                    if l_len > 1e-9 {
                        let l_hat = l_vec / l_len;
                        let st_freq = (0.2 * vn_mag / (2.0 * r_mid[k]).max(1e-3)).clamp(0.5, 12.0);
                        let ph = 2.0 * PI * st_freq * t_eval
                            + vortex_seed_phase
                            + 0.35 * (k as f64 / n_seg as f64);
                        l_hat * (q * a_proj * spec.lift_coeff * vn_mag * vn_mag * ph.sin())
                    } else {
                        V::ZERO
                    }
                } else {
                    V::ZERO
                };

                rel_air_power += (f_drag_n + f_skin).dot(v_rel).max(0.0);
                let f_seg = f_drag_n + f_skin + f_lift;
                net_f += f_seg;
                out_f[k] += f_seg * 0.5;
                out_f[k + 1] += f_seg * 0.5;

                if wind.aero_feedback_enabled {
                    let cn = q * a_proj * spec.drag_coeff * (2.0 * vn_mag);
                    let ca = q * a_wet * spec.skin_drag_coeff * (2.0 * va_mag);
                    let diff = ca - cn;
                    let d_seg = [
                        cn + diff * t_hat.x * t_hat.x,
                        diff * t_hat.x * t_hat.y,
                        diff * t_hat.x * t_hat.z,
                        cn + diff * t_hat.y * t_hat.y,
                        diff * t_hat.y * t_hat.z,
                        cn + diff * t_hat.z * t_hat.z,
                    ];
                    for &sv in &[k, k + 1] {
                        for m in 0..6 {
                            out_d[sv][m] += d_seg[m] * 0.5;
                        }
                    }
                }
            }
            (net_f, rel_air_power)
        };

    let mut record_frame = |t_s: f64, p_cur: &[V], v_cur: &[V]| {
        let mut spine_out = Vec::with_capacity(n_nodes);
        let mut across_out = Vec::with_capacity(n_nodes);
        for i in 0..n_nodes {
            spine_out.push(round_vec3(up_axis.from_internal_pos(p_cur[i], units)));
            let tang = if i == 0 {
                (p_cur[1] - p_cur[0]).normalize_or(spec.axis_dir)
            } else if i == n_nodes - 1 {
                (p_cur[i] - p_cur[i - 1]).normalize_or(spec.axis_dir)
            } else {
                (p_cur[i + 1] - p_cur[i - 1]).normalize_or(spec.axis_dir)
            };
            let acr = (across_base - tang * across_base.dot(tang)).normalize_or(across_base);
            across_out.push(round_vec3(up_axis.from_internal_vec(acr)));
        }
        let tip_int = p_cur[n_nodes - 1];
        tip_positions.push(round_vec3(up_axis.from_internal_pos(tip_int, units)));
        tip_internal_history.push(tip_int);
        let ke: f64 = (1..n_nodes).map(|i| 0.5 * mass[i] * v_cur[i].length_squared()).sum();
        ke_history.push(ke);
        band_frames.push(json!({
            "t_s": t_s,
            "spine": spine_out,
            "across": across_out,
        }));
    };

    record_frame(0.0, &p, &v);

    let mut p_ref = vec![V::ZERO; n_nodes];
    let mut p_eval = vec![V::ZERO; n_nodes];
    let mut v_ref = vec![V::ZERO; n_nodes];
    let mut r_trial = vec![V::ZERO; n_nodes];

    let mut step_idx = 0usize;

    for frame in 1..frame_count {
        for _ in 0..substeps_per_sample {
            let p_old = p.clone();
            let v_old = v.clone();
            let is_step0 = step_idx == 0;
            let t_next = ((step_idx + 1) as f64) / substeps_hz;
            let t_eval = if is_step0 {
                t_next
            } else {
                (step_idx as f64 + 0.5) / substeps_hz
            };

            // Step 0: Implicit Euler (theta_v = theta_x = 1) from rest (v_0 = 0).
            // Steps >= 1: 2nd-order Simo-Tarnow Energy-Momentum Midpoint with O(dt^2) EDMC stabilization.
            let inv_dt = 1.0 / dt;
            let stab = if is_step0 {
                1.0
            } else {
                (EDMC_STAB_HZ * dt).min(0.25)
            };
            let theta_v = 0.5 * (1.0 + stab);
            let theta_x = 0.5 * (1.0 + stab);
            let one_m_tv = 1.0 - theta_v;
            let one_m_tx = 1.0 - theta_x;
            let m_inv_coeff = 1.0 / (theta_v * dt * dt);
            let kv_scale = c_stiff_damp * inv_dt;
            let bend_h_scale = theta_x + kv_scale;

            for i in 0..n_nodes {
                total_gravity_impulse += gravity * mass[i] * dt;
                if i == 0 {
                    p[0] = spec.root_pos;
                    p_ref[0] = spec.root_pos;
                    p_eval[0] = spec.root_pos;
                    v_ref[0] = V::ZERO;
                } else {
                    let p_pred = p_old[i] + v_old[i] * dt;
                    p[i] = p_pred;
                    p_ref[i] = p_pred;
                    p_eval[i] = if is_step0 { p_pred } else { 0.5 * (p_pred + p_old[i]) };
                    v_ref[i] = (p_pred - p_old[i]) * inv_dt;
                }
            }

            let mut has_factor = false;
            for outer in 0..12usize {
                if outer > 0 {
                    for i in 1..n_nodes {
                        p_ref[i] = p[i];
                        p_eval[i] = if is_step0 { p[i] } else { 0.5 * (p[i] + p_old[i]) };
                        v_ref[i] = (p[i] - p_old[i]) * inv_dt;
                    }
                }
                let _ = eval_stem_aero_with_damp(&p_eval, &v_ref, t_eval, &mut f_aero, &mut d_aero);
                let mut f_scale = 0.0f64;
                for i in 0..n_nodes {
                    f_ext[i] = gravity * mass[i] + f_aero[i];
                    if i > 0 {
                        f_scale = f_scale.max(f_ext[i].length());
                    }
                }
                let res_tol = 1e-11 * f_scale.max(1.0);

                let eval_residual = |p_cur: &[V], out_r: &mut [V]| -> (f64, f64) {
                    out_r.fill(V::ZERO);
                    for i in 1..n_nodes {
                        let v_kin = (p_cur[i] - p_old[i]) * inv_dt;
                        let mut ri = (p_cur[i] - p_old[i] - v_old[i] * dt) * (mass[i] * m_inv_coeff)
                            + v_kin * (mass[i] * c_mass_damp)
                            - f_ext[i];
                        if wind.aero_feedback_enabled {
                            let dr = p_cur[i] - p_ref[i];
                            let d = d_aero[i];
                            let d_dr = V::new(
                                d[0] * dr.x + d[1] * dr.y + d[2] * dr.z,
                                d[1] * dr.x + d[3] * dr.y + d[4] * dr.z,
                                d[2] * dr.x + d[4] * dr.y + d[5] * dr.z,
                            ) * inv_dt;
                            ri += d_dr;
                        }
                        out_r[i] += ri;
                    }
                    // Cantilever root clamp + Rayleigh stiffness damping
                    let rc_th = (p_cur[1] - q0) * theta_x + (p_old[1] - q0) * one_m_tx;
                    let drc = p_cur[1] - p_old[1];
                    out_r[1] += rc_th * c_bend + drc * (c_bend * kv_scale);

                    // Euler-Bernoulli curvature bending + Rayleigh stiffness damping
                    for k in 1..n_seg {
                        let rk_new = p_cur[k + 1] - p_cur[k] * 2.0 + p_cur[k - 1];
                        let rk_old = p_old[k + 1] - p_old[k] * 2.0 + p_old[k - 1];
                        let rk_th = rk_new * theta_x + rk_old * one_m_tx;
                        let drk = rk_new - rk_old;
                        let fq = rk_th * c_bend + drk * (c_bend * kv_scale);
                        if k > 1 {
                            out_r[k - 1] += fq;
                        }
                        out_r[k] -= fq * 2.0;
                        out_r[k + 1] += fq;
                    }
                    // Exact Simo-Tarnow discrete-gradient axial springs
                    for k in 0..n_seg {
                        let d_new = p_cur[k + 1] - p_cur[k];
                        let d_old = p_old[k + 1] - p_old[k];
                        let len_new = d_new.length().max(1e-12);
                        let len_old = d_old.length().max(1e-12);
                        let len_sum = (len_new + len_old).max(1e-12);
                        let len_th = theta_x * len_new + one_m_tx * len_old;
                        let sigma = k_stretch_stem * (len_th - ds) / len_sum;
                        let fg = (d_new + d_old) * sigma;
                        if k > 0 {
                            out_r[k] -= fg;
                        }
                        out_r[k + 1] += fg;
                    }
                    let mut r_max = 0.0f64;
                    let mut r_l2_sq = 0.0f64;
                    for ri in &out_r[1..n_nodes] {
                        let m2 = ri.length_squared();
                        r_l2_sq += m2;
                        r_max = r_max.max(m2.sqrt());
                    }
                    (r_max, r_l2_sq.sqrt())
                };

                let (mut r_max, mut r_l2) = eval_residual(&p, &mut grad);
                let mut need_refactor = !has_factor;

                for _iter in 0..32usize {
                    if r_max <= res_tol {
                        break;
                    }
                    let mut refactored_this = false;
                    if need_refactor {
                        lu_band.fill(0.0);
                        add_iso3_band(&mut lu_band, row_w, bw_s, 0, 0, 1.0);
                        for i in 1..n_nodes {
                            let m_diag = mass[i] * m_inv_coeff + mass[i] * c_mass_damp * inv_dt;
                            let d = if wind.aero_feedback_enabled { d_aero[i] } else { [0.0; 6] };
                            add_sym3_band(
                                &mut lu_band,
                                row_w,
                                bw_s,
                                i,
                                [
                                    m_diag + d[0] * inv_dt,
                                    d[1] * inv_dt,
                                    d[2] * inv_dt,
                                    m_diag + d[3] * inv_dt,
                                    d[4] * inv_dt,
                                    m_diag + d[5] * inv_dt,
                                ],
                            );
                        }
                        for &(oi, oj, val) in &bend_pairs {
                            let s = val * bend_h_scale;
                            add_iso3_band(&mut lu_band, row_w, bw_s, oi, oj, s);
                            if oi != oj {
                                add_iso3_band(&mut lu_band, row_w, bw_s, oj, oi, s);
                            }
                        }
                        for k in 0..n_seg {
                            let d_new = p[k + 1] - p[k];
                            let d_old = p_old[k + 1] - p_old[k];
                            let len_new = d_new.length().max(1e-12);
                            let len_old = d_old.length().max(1e-12);
                            let len_sum = (len_new + len_old).max(1e-12);
                            let len_th = theta_x * len_new + one_m_tx * len_old;
                            let sigma = k_stretch_stem * (len_th - ds) / len_sum;
                            let d_sum = d_new + d_old;
                            let u_new = d_new / len_new;
                            let ds_dl = (k_stretch_stem * theta_x - sigma) / len_sum;
                            let blk = [
                                [sigma + ds_dl * d_sum.x * u_new.x, ds_dl * d_sum.x * u_new.y, ds_dl * d_sum.x * u_new.z],
                                [ds_dl * d_sum.y * u_new.x, sigma + ds_dl * d_sum.y * u_new.y, ds_dl * d_sum.y * u_new.z],
                                [ds_dl * d_sum.z * u_new.x, ds_dl * d_sum.z * u_new.y, sigma + ds_dl * d_sum.z * u_new.z],
                            ];
                            if k > 0 {
                                add_mat3_band(&mut lu_band, row_w, bw_s, k, k, blk);
                            }
                            add_mat3_band(&mut lu_band, row_w, bw_s, k + 1, k + 1, blk);
                            if k > 0 {
                                let neg = [
                                    [-blk[0][0], -blk[0][1], -blk[0][2]],
                                    [-blk[1][0], -blk[1][1], -blk[1][2]],
                                    [-blk[2][0], -blk[2][1], -blk[2][2]],
                                ];
                                add_mat3_band(&mut lu_band, row_w, bw_s, k + 1, k, neg);
                                add_mat3_band(&mut lu_band, row_w, bw_s, k, k + 1, neg);
                            }
                        }
                        banded_lu_factor_in_place(&mut lu_band, &mut l_mult, &mut piv_idx, n_dof, bw_s)?;
                        has_factor = true;
                        refactored_this = true;
                    }

                    rhs_dof[0] = 0.0;
                    rhs_dof[1] = 0.0;
                    rhs_dof[2] = 0.0;
                    for i in 1..n_nodes {
                        let base = 3 * i;
                        rhs_dof[base] = -grad[i].x;
                        rhs_dof[base + 1] = -grad[i].y;
                        rhs_dof[base + 2] = -grad[i].z;
                    }
                    banded_lu_solve(&lu_band, &l_mult, &piv_idx, n_dof, bw_s, &rhs_dof, &mut delta_dof);

                    let mut raw_step_max = 0.0f64;
                    for i in 1..n_nodes {
                        let base = 3 * i;
                        let dv = V::new(delta_dof[base], delta_dof[base + 1], delta_dof[base + 2]);
                        raw_step_max = raw_step_max.max(dv.length());
                    }

                    let mut alpha = 1.0f64;
                    let mut accepted = false;
                    let mut next_r_max = r_max;
                    let mut next_r_l2 = r_l2;
                    for _ls in 0..14usize {
                        p_trial[0] = spec.root_pos;
                        for i in 1..n_nodes {
                            let base = 3 * i;
                            p_trial[i] =
                                p[i] + V::new(delta_dof[base], delta_dof[base + 1], delta_dof[base + 2]) * alpha;
                        }
                        let (tm, tl) = eval_residual(&p_trial, &mut r_trial);
                        if tl <= r_l2 * (1.0 - 1e-4 * alpha) || tm <= res_tol {
                            next_r_max = tm;
                            next_r_l2 = tl;
                            accepted = true;
                            break;
                        }
                        if !refactored_this {
                            break;
                        }
                        alpha *= 0.5;
                    }
                    if !accepted {
                        if !refactored_this {
                            need_refactor = true;
                            continue;
                        }
                        // Accept minimal damped step if already at machine precision floor
                        next_r_max = r_trial.iter().skip(1).map(|r| r.length()).fold(0.0f64, f64::max);
                        next_r_l2 = r_trial.iter().skip(1).map(|r| r.length_squared()).sum::<f64>().sqrt();
                    }

                    p.copy_from_slice(&p_trial);
                    grad.copy_from_slice(&r_trial);
                    let prev_l2 = r_l2;
                    r_max = next_r_max;
                    r_l2 = next_r_l2;
                    if alpha * raw_step_max <= 1e-13 || r_max <= res_tol {
                        break;
                    }
                    need_refactor = alpha < 0.5 || r_l2 > prev_l2 * 0.25;
                }

                let mut outer_shift = 0.0f64;
                for i in 1..n_nodes {
                    outer_shift = outer_shift.max(p[i].distance(p_ref[i]));
                }
                if outer_shift * inv_dt <= 1e-9 {
                    break;
                }
            }

            // Exact Energy-Momentum velocity update & diagnostics
            let drift = p[0].distance(spec.root_pos);
            if drift > root_max_drift_m {
                root_max_drift_m = drift;
            }
            p[0] = spec.root_pos;
            v[0] = V::ZERO;
            p_eval[0] = spec.root_pos;
            v_ref[0] = V::ZERO;
            let mut ke_now = 0.0f64;
            let mut p_modal_now = 0.0f64;
            for i in 1..n_nodes {
                let v_kin = (p[i] - p_old[i]) * inv_dt;
                v[i] = (v_kin - v_old[i] * one_m_tv) / theta_v;
                p_eval[i] = if is_step0 { p[i] } else { 0.5 * (p[i] + p_old[i]) };
                v_ref[i] = v_kin;
                ke_now += 0.5 * mass[i] * v[i].length_squared();
                p_modal_now += c_mass_damp * mass[i] * v_kin.length_squared();
                total_damp_impulse -= v_kin * (mass[i] * c_mass_damp * dt);
                if step_idx > 0 {
                    let acc_g = ((v[i] - v_old[i]) * inv_dt).length() / G_STD;
                    if acc_g > max_accel_g {
                        max_accel_g = acc_g;
                    }
                }
            }
            let (net_aero_exact, rel_air_pow_now) =
                eval_stem_aero_with_damp(&p_eval, &v_ref, t_eval, &mut f_aero, &mut d_aero);
            total_aero_impulse += net_aero_exact * dt;

            let mut dw_aero_step = 0.0f64;
            for i in 1..n_nodes {
                dw_aero_step += f_aero[i].dot(p[i] - p_old[i]);
            }
            let mut p_stiff_now = c_stiff_damp * c_bend * ((p[1] - p_old[1]) * inv_dt).length_squared();
            for k in 1..n_seg {
                let rk_new = p[k + 1] - p[k] * 2.0 + p[k - 1];
                let rk_old = p_old[k + 1] - p_old[k] * 2.0 + p_old[k - 1];
                p_stiff_now += c_stiff_damp * c_bend * ((rk_new - rk_old) * inv_dt).length_squared();
            }
            let d_int_step = (p_modal_now + p_stiff_now) * dt;
            let d_rel_air_step = rel_air_pow_now * dt;

            for k in 0..n_seg {
                let strain = ((p[k + 1] - p[k]).length() - ds).abs() / ds;
                if strain > max_strain {
                    max_strain = strain;
                }
            }

            let (u_grav_now, u_elastic_now) = eval_stem_potentials(&p);
            let e_mech_now = ke_now + u_grav_now + u_elastic_now;

            budget.substep_peak_ke = budget.substep_peak_ke.max(ke_now);
            budget.net_aero_body_work += dw_aero_step;
            if dw_aero_step >= 0.0 {
                budget.positive_aero_body_work += dw_aero_step;
            } else {
                budget.negative_aero_body_work -= dw_aero_step;
            }
            budget.relative_air_dissipation += d_rel_air_step;
            budget.total_internal_dissipation += d_int_step;

            if budget.fade_end_mech_energy.is_some() {
                budget.unforced_net_aero_body_work += dw_aero_step;
                budget.unforced_internal_dissipation += d_int_step;
            } else if let Some(t_fade) = fade_end_target_s {
                if (t_next - t_fade).abs() <= 1e-9 {
                    budget.fade_end_mech_energy = Some(e_mech_now);
                }
            }

            step_idx += 1;

            if let Some(t_stop) = wind.forcing_stop_s {
                if ke_at_stop.is_none() && t_next + 1e-9 >= t_stop {
                    ke_at_stop = Some(ke_now);
                }
                if t_next + 1e-9 >= t_stop && t_next <= t_stop + 0.5 + 1e-9 {
                    ke_release_peak = Some(ke_release_peak.map_or(ke_now, |prev| prev.max(ke_now)));
                }
            }
        }

        let t_s = (frame as f64) / sample_hz;
        record_frame(t_s, &p, &v);
    }

    let (final_u_grav, final_u_elastic) = eval_stem_potentials(&p);
    budget.final_ke = *ke_history.last().unwrap_or(&0.0);
    budget.final_u_grav = final_u_grav;
    budget.final_u_elastic = final_u_elastic;

    // Momentum balance for exact root reaction impulse
    let p_final: V = (1..n_nodes).map(|i| v[i] * mass[i]).sum();
    let total_pin_reaction = p_final - total_aero_impulse - total_gravity_impulse - total_damp_impulse;

    let diagnostics = build_diagnostics(
        &tip_internal_history,
        &ke_history,
        gravity,
        up_axis,
        root_max_drift_m,
        max_strain,
        max_accel_g,
        total_aero_impulse,
        V::ZERO,
        total_pin_reaction,
        ke_at_stop,
        ke_release_peak,
        &budget,
        wind.forcing_stop_s,
        sample_hz,
        duration_s,
    );

    Ok(json!({
        "id": spec.id,
        "kind": "anchored_stem",
        "node_count": n_nodes,
        "pinned_indices": [0],
        "band_frames": band_frames,
        "tip_positions": tip_positions,
        "diagnostics": diagnostics,
    }))
}

/// Strictly winding-invariant surface aerodynamics for a single triangle `(p0, p1, p2)`
/// with vertices in canonical sorted order.
/// Separates:
///   1. Exact §3.4 item 2 face-normal quadratic pressure drag: `n_eff * (0.5 * rho * A * C_d * vn^2)`
///   2. Separate opt-in linear normal viscous drag (zero when `normal_viscous_speed_mps == 0.0`):
///      `n_eff * (0.5 * rho * A * C_d * normal_viscous_speed_mps * vn)`
///   3. Along-flow tangential skin drag: `v_t * (0.5 * rho * A * C_f * |v_t|)`
///   4. Orthogonal aerodynamic lift: `l_hat * (0.5 * rho * A * C_l * |v_rel|^2 * sin(2*alpha))` (`F_lift · v_rel == 0`)
/// Returns `(f_total, f_visc, rel_air_dissipation_power, damp_3x3)` where `f_total` includes `f_visc` once,
/// `rel_air_dissipation_power = (f_drag_n + f_visc + f_skin) · v_rel >= 0`, and `damp_3x3` is the symmetric
/// positive semi-definite velocity-damping tangent tensor (`-d(f_drag_n + f_visc + f_skin)/dv_c >= 0`) when
/// `aero_feedback_enabled` is true.
#[allow(clippy::too_many_arguments)]
fn eval_triangle_aero_with_damp(
    pa: V,
    pb: V,
    pc: V,
    va: V,
    vb: V,
    vc: V,
    v_wind: V,
    air_density: f64,
    drag_coeff: f64,
    skin_drag_coeff: f64,
    lift_coeff: f64,
    normal_viscous_speed_mps: f64,
    aero_feedback_enabled: bool,
) -> (V, V, f64, [f64; 6]) {
    let e1 = pb - pa;
    let e2 = pc - pa;
    let cross = e1.cross(e2);
    let area2 = cross.length();
    if area2 < 1e-12 {
        return (V::ZERO, V::ZERO, 0.0, [0.0; 6]);
    }
    let area = 0.5 * area2;
    let n_raw = cross / area2;
    let v_c = (va + vb + vc) / 3.0;
    let v_rel = if aero_feedback_enabled {
        v_wind - v_c
    } else {
        v_wind
    };
    let speed = v_rel.length();
    let q_dyn = 0.5 * air_density * area;

    if speed < 1e-12 {
        let damp = if aero_feedback_enabled && normal_viscous_speed_mps > 0.0 {
            let cn_visc = q_dyn * drag_coeff * normal_viscous_speed_mps;
            [
                cn_visc * n_raw.x * n_raw.x,
                cn_visc * n_raw.x * n_raw.y,
                cn_visc * n_raw.x * n_raw.z,
                cn_visc * n_raw.y * n_raw.y,
                cn_visc * n_raw.y * n_raw.z,
                cn_visc * n_raw.z * n_raw.z,
            ]
        } else {
            [0.0; 6]
        };
        return (V::ZERO, V::ZERO, 0.0, damp);
    }

    let dot_raw = v_rel.dot(n_raw);
    let (n_eff, vn_mag) = if dot_raw >= 0.0 {
        (n_raw, dot_raw)
    } else {
        (-n_raw, -dot_raw)
    };

    let v_n_vec = n_eff * vn_mag;
    let v_t_vec = v_rel - v_n_vec;
    let vt_mag = v_t_vec.length();
    let u_hat = v_rel / speed;
    let sin_alpha = (vn_mag / speed).clamp(0.0, 1.0);
    let cos_alpha = (vt_mag / speed).clamp(0.0, 1.0);

    let f_drag_n = n_eff * (q_dyn * drag_coeff * vn_mag * vn_mag);
    let f_visc = if normal_viscous_speed_mps > 0.0 {
        n_eff * (q_dyn * drag_coeff * normal_viscous_speed_mps * vn_mag)
    } else {
        V::ZERO
    };
    let f_skin = v_t_vec * (q_dyn * skin_drag_coeff * vt_mag);
    let l_raw = n_eff - u_hat * n_eff.dot(u_hat);
    let l_len = l_raw.length();
    let sin_2alpha = 2.0 * sin_alpha * cos_alpha;
    let f_lift = if lift_coeff > 0.0 && l_len > 1e-12 && sin_2alpha > 1e-12 {
        (l_raw / l_len) * (q_dyn * lift_coeff * speed * speed * sin_2alpha)
    } else {
        V::ZERO
    };

    let rel_air_power = (f_drag_n + f_visc + f_skin).dot(v_rel).max(0.0);

    let damp = if aero_feedback_enabled {
        let cn_quad = q_dyn * drag_coeff * (2.0 * vn_mag);
        let cn_visc = if normal_viscous_speed_mps > 0.0 {
            q_dyn * drag_coeff * normal_viscous_speed_mps
        } else {
            0.0
        };
        let cn = cn_quad + cn_visc;
        let ct = q_dyn * skin_drag_coeff * vt_mag;
        let diff = cn - ct;
        [
            ct + diff * n_eff.x * n_eff.x,
            diff * n_eff.x * n_eff.y,
            diff * n_eff.x * n_eff.z,
            ct + diff * n_eff.y * n_eff.y,
            diff * n_eff.y * n_eff.z,
            ct + diff * n_eff.z * n_eff.z,
        ]
    } else {
        [0.0; 6]
    };

    (f_drag_n + f_visc + f_skin + f_lift, f_visc, rel_air_power, damp)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn eval_triangle_aero(
    pa: V,
    pb: V,
    pc: V,
    va: V,
    vb: V,
    vc: V,
    v_wind: V,
    air_density: f64,
    drag_coeff: f64,
    skin_drag_coeff: f64,
    lift_coeff: f64,
    aero_feedback_enabled: bool,
) -> V {
    eval_triangle_aero_with_damp(
        pa,
        pb,
        pc,
        va,
        vb,
        vc,
        v_wind,
        air_density,
        drag_coeff,
        skin_drag_coeff,
        lift_coeff,
        0.0,
        aero_feedback_enabled,
    )
    .0
}

fn solve_banner(
    spec: &BannerSpec,
    wind: &WindField,
    gravity: V,
    dt: f64,
    sample_hz: f64,
    frame_count: usize,
    substeps_per_sample: usize,
    units: Units,
    up_axis: UpAxis,
) -> Result<Value, WindError> {
    let nx = spec.cols + 1;
    let ny = spec.rows + 1;
    let n_verts = nx * ny;
    let du = spec.width_m / (spec.cols as f64);
    let dv = spec.height_m / (spec.rows as f64);
    let idx = |r: usize, c: usize| -> usize { r * nx + c };

    // Rest positions (row-major: row * (cols + 1) + col)
    let mut p0 = Vec::with_capacity(n_verts);
    for r in 0..ny {
        for c in 0..nx {
            p0.push(spec.origin + spec.u_dir * (c as f64 * du) + spec.v_dir * (r as f64 * dv));
        }
    }

    // Triangulation with explicit CCW vs CW winding (checkerboard diagonals for isotropic shear)
    let mut triangles: Vec<[usize; 3]> = Vec::with_capacity(2 * spec.cols * spec.rows);
    for r in 0..spec.rows {
        for c in 0..spec.cols {
            let i00 = idx(r, c);
            let i10 = idx(r, c + 1);
            let i01 = idx(r + 1, c);
            let i11 = idx(r + 1, c + 1);
            let (t1, t2) = if (r + c) % 2 == 0 {
                match spec.winding {
                    Winding::Ccw => ([i00, i10, i11], [i00, i11, i01]),
                    Winding::Cw => ([i00, i11, i10], [i00, i01, i11]),
                }
            } else {
                match spec.winding {
                    Winding::Ccw => ([i00, i10, i01], [i10, i11, i01]),
                    Winding::Cw => ([i00, i01, i10], [i10, i01, i11]),
                }
            };
            triangles.push(t1);
            triangles.push(t2);
        }
    }

    // Exact dual-cell (Voronoi) mass lumping: total mass == areal_density * width * height,
    // strictly invariant under triangulation diagonal choice and winding.
    let mut mass = vec![0.0; n_verts];
    for r in 0..ny {
        let wr = if r == 0 || r == spec.rows { 0.5 } else { 1.0 };
        for c in 0..nx {
            let wc = if c == 0 || c == spec.cols { 0.5 } else { 1.0 };
            mass[idx(r, c)] = spec.areal_density_kg_m2 * du * dv * wr * wc;
        }
    }

    let mut is_pinned = vec![false; n_verts];
    for &pi in &spec.pinned_indices {
        is_pinned[pi] = true;
    }

    // Build structural edges, shear edges, and continuum 3-point bending triples
    // Boundary strips (r = 0/rows, c = 0/cols) carry half dual-cell width (0.5) so total sheet
    // stiffness matches exact continuum width/height identically at every mesh resolution.
    let mut struct_edges: Vec<(usize, usize, f64, f64)> = Vec::new();
    let mut shear_edges: Vec<(usize, usize, f64)> = Vec::new();
    for r in 0..ny {
        let wr = if r == 0 || r == spec.rows { 0.5 } else { 1.0 };
        for c in 0..nx {
            let wc = if c == 0 || c == spec.cols { 0.5 } else { 1.0 };
            let i = idx(r, c);
            if c + 1 < nx {
                let j = idx(r, c + 1);
                struct_edges.push((i, j, p0[i].distance(p0[j]), spec.stretch_compliance * (du / (wr * dv))));
            }
            if r + 1 < ny {
                let j = idx(r + 1, c);
                struct_edges.push((i, j, p0[i].distance(p0[j]), spec.stretch_compliance * (dv / (wc * du))));
            }
            if r + 1 < ny && c + 1 < nx {
                let j0 = idx(r + 1, c + 1);
                let i1 = idx(r, c + 1);
                let j1 = idx(r + 1, c);
                shear_edges.push((i, j0, p0[i].distance(p0[j0])));
                shear_edges.push((i1, j1, p0[i1].distance(p0[j1])));
            }
        }
    }

    // Continuum textile shear compliance (woven cloth resists bias tension softly and buckles in compression)
    let shear_geom = (du * dv) / (du * du + dv * dv).max(1e-12);
    let alpha_shear_cont = spec.shear_compliance * 2500.0 * shear_geom;

    // Continuum Kirchhoff plate bending stiffness D_b from bend_compliance (exact boundary half-strip weights).
    let d_bend = 1e-4 / spec.bend_compliance.max(1e-8);
    let alpha_bend_u = (du * du * du) / (4.0 * d_bend * dv).max(1e-12);
    let alpha_bend_v = (dv * dv * dv) / (4.0 * d_bend * du).max(1e-12);
    let mut bend_triples: Vec<(usize, usize, usize, f64)> = Vec::new();
    for r in 0..ny {
        let wr = if r == 0 || r == spec.rows { 0.5 } else { 1.0 };
        for c in 1..spec.cols {
            bend_triples.push((idx(r, c - 1), idx(r, c), idx(r, c + 1), alpha_bend_u / wr));
        }
    }
    for r in 1..spec.rows {
        for c in 0..nx {
            let wc = if c == 0 || c == spec.cols { 0.5 } else { 1.0 };
            bend_triples.push((idx(r - 1, c), idx(r, c), idx(r + 1, c), alpha_bend_v / wc));
        }
    }

    // Representative tip vertices and cantilevered free span from pinned set
    let mut tip_indices: Vec<usize> = Vec::new();
    let mut max_pin_dist = 0.0f64;
    for i in 0..n_verts {
        if is_pinned[i] {
            continue;
        }
        let mut d_min = f64::INFINITY;
        for &pi in &spec.pinned_indices {
            let d = p0[i].distance(p0[pi]);
            if d < d_min {
                d_min = d;
            }
        }
        if d_min > max_pin_dist + 1e-6 {
            max_pin_dist = d_min;
            tip_indices.clear();
            tip_indices.push(i);
        } else if (d_min - max_pin_dist).abs() <= 1e-6 {
            tip_indices.push(i);
        }
    }
    if tip_indices.is_empty() {
        tip_indices.push(n_verts - 1);
    }

    // Step-size-invariant modal damping rate from actual cantilevered free span (uniform plate pendulum sqrt(3g/2L))
    let l_char = max_pin_dist.max(0.1);
    let omega_0 = (1.5 * G_STD / l_char).sqrt().max(2.5);
    let damp_rate = 2.0 * spec.damping_ratio * omega_0;
    // Continuum Kelvin-Voigt flexural relaxation time (SI seconds, solved EXACTLY with K_bend + stretch/shear)
    let tau_kv_bend = (0.35 * spec.damping_ratio).clamp(0.0, 0.25);

    // Spring stiffnesses (clamped for f64 conditioning when caller passes 0 compliance)
    let struct_springs: Vec<(usize, usize, f64, f64)> = struct_edges
        .iter()
        .map(|&(i, j, rest_len, comp)| (i, j, rest_len, 1.0 / comp.max(1e-7)))
        .collect();
    let k_shear = 1.0 / alpha_shear_cont.max(1e-6);
    let bend_springs: Vec<(usize, usize, usize, f64)> = bend_triples
        .iter()
        .filter(|&&(_, _, _, alpha_raw)| alpha_raw > 0.0)
        .map(|&(a, b, c, alpha_raw)| (a, b, c, 1.0 / alpha_raw))
        .collect();

    // Bandwidth-minimizing vertex ordering along shorter grid dimension:
    // max vertex index span across struct (<= min_dim), shear (<= min_dim + 1), bend (<= 2 * min_dim)
    let mut perm = vec![0usize; n_verts];
    if ny < nx {
        for r in 0..ny {
            for c in 0..nx {
                perm[idx(r, c)] = c * ny + r;
            }
        }
    } else {
        for i in 0..n_verts {
            perm[i] = i;
        }
    }
    let n_dof = 3 * n_verts;
    let min_dim = nx.min(ny);
    let bw_s = (6 * min_dim + 2).min(n_dof.saturating_sub(1));
    let row_w = 3 * bw_s + 1;

    // Pre-assemble constant scalar bending entries (vertex-pair contributions scaled by (theta_x + tau_kv/dt) * I_3)
    let mut bend_pairs: Vec<(usize, usize, f64)> = Vec::new();
    {
        let mut map = std::collections::BTreeMap::<(usize, usize), f64>::new();
        for &(a, b, c, k_b) in &bend_springs {
            let stencil = [(a, 0.5), (b, -1.0), (c, 0.5)];
            for &(ni, wi) in &stencil {
                if is_pinned[ni] {
                    continue;
                }
                let oi = perm[ni];
                for &(nj, wj) in &stencil {
                    if is_pinned[nj] {
                        continue;
                    }
                    let oj = perm[nj];
                    if oj <= oi {
                        *map.entry((oi, oj)).or_insert(0.0) += k_b * wi * wj;
                    }
                }
            }
        }
        bend_pairs.extend(map.into_iter().map(|((oi, oj), val)| (oi, oj, val)));
    }

    let mut lu_band = vec![0.0; n_dof * row_w];
    let mut l_mult = vec![0.0; n_dof * bw_s.max(1)];
    let mut piv_idx = vec![0usize; n_dof];
    let mut rhs_dof = vec![0.0; n_dof];
    let mut delta_dof = vec![0.0; n_dof];

    let mut p = p0.clone();
    let mut v = vec![V::ZERO; n_verts];
    let mut f_aero = vec![V::ZERO; n_verts];
    let mut d_aero = vec![[0.0f64; 6]; n_verts];
    let mut f_ext = vec![V::ZERO; n_verts];
    let mut grad = vec![V::ZERO; n_verts];
    let mut p_trial = vec![V::ZERO; n_verts];

    let mut vertex_frames = Vec::with_capacity(frame_count);
    let mut band_frames = Vec::with_capacity(frame_count);
    let mut tip_internal_history = Vec::with_capacity(frame_count);
    let mut ke_history = Vec::with_capacity(frame_count);

    let mut root_max_drift_m = 0.0f64;
    let mut max_strain = 0.0f64;
    let mut max_accel_g = 0.0f64;
    let mut total_aero_impulse = V::ZERO;
    let mut total_viscous_impulse = V::ZERO;
    let mut total_gravity_impulse = V::ZERO;
    let mut total_damp_impulse = V::ZERO;
    let mut ke_at_stop: Option<f64> = None;
    let mut ke_release_peak: Option<f64> = None;
    let mut budget = EnergyBudgetAcc::default();

    let substeps_hz = sample_hz * (substeps_per_sample as f64);
    let duration_s = ((frame_count - 1) as f64) / sample_hz;
    let fade_end_target_s: Option<f64> = wind.forcing_stop_s.and_then(|t_stop| {
        let t_fade = t_stop + 0.05;
        let step_f = t_fade * substeps_hz;
        if t_fade < duration_s - 1e-9 && (step_f - step_f.round()).abs() <= 1e-6 {
            Some(t_fade)
        } else {
            None
        }
    });
    budget.fade_end_time_s = fade_end_target_s;

    let eval_banner_potentials = |p_cur: &[V]| -> (f64, f64) {
        let mut u_grav = 0.0f64;
        for i in 0..n_verts {
            if !is_pinned[i] {
                u_grav -= mass[i] * (p_cur[i] - p0[i]).dot(gravity);
            }
        }
        let mut u_elastic = 0.0f64;
        for &(a, b, c, k_b) in &bend_springs {
            let q = p_cur[a] * 0.5 - p_cur[b] + p_cur[c] * 0.5;
            u_elastic += 0.5 * k_b * q.length_squared();
        }
        for &(i, j, rest_len, k_e) in &struct_springs {
            let diff = (p_cur[j] - p_cur[i]).length() - rest_len;
            u_elastic += 0.5 * k_e * diff * diff;
        }
        for &(i, j, rest_len) in &shear_edges {
            let len = (p_cur[j] - p_cur[i]).length();
            if len > rest_len {
                let diff = len - rest_len;
                u_elastic += 0.5 * k_shear * diff * diff;
            }
        }
        (u_grav, u_elastic)
    };

    let mut record_frame = |t_s: f64, p_cur: &[V], v_cur: &[V]| {
        let positions_out: Vec<[f64; 3]> = p_cur
            .iter()
            .map(|&pt| round_vec3(up_axis.from_internal_pos(pt, units)))
            .collect();

        // Convenience centerline band (length cols + 1)
        let mut spine_out = Vec::with_capacity(nx);
        let mut across_out = Vec::with_capacity(nx);
        for c in 0..nx {
            let mut mean_col = V::ZERO;
            for r in 0..ny {
                mean_col += p_cur[idx(r, c)];
            }
            mean_col /= ny as f64;
            spine_out.push(round_vec3(up_axis.from_internal_pos(mean_col, units)));
            let acr = (p_cur[idx(spec.rows, c)] - p_cur[idx(0, c)]).normalize_or(spec.v_dir);
            across_out.push(round_vec3(up_axis.from_internal_vec(acr)));
        }

        let tip_int = tip_indices.iter().map(|&i| p_cur[i]).sum::<V>() / (tip_indices.len() as f64);
        tip_internal_history.push(tip_int);
        let ke: f64 = (0..n_verts)
            .filter(|&i| !is_pinned[i])
            .map(|i| 0.5 * mass[i] * v_cur[i].length_squared())
            .sum();
        ke_history.push(ke);

        vertex_frames.push(json!({
            "t_s": t_s,
            "positions": positions_out,
        }));
        band_frames.push(json!({
            "t_s": t_s,
            "spine": spine_out,
            "across": across_out,
        }));
    };

    record_frame(0.0, &p, &v);

    // Helper: strictly winding-invariant surface aerodynamics + SPD velocity damping tensor over every triangle
    let eval_banner_aero_with_damp =
        |p_cur: &[V], v_cur: &[V], t_eval: f64, out_f: &mut [V], out_d: &mut [[f64; 6]]| -> (V, V, f64) {
            for fi in out_f.iter_mut() {
                *fi = V::ZERO;
            }
            for di in out_d.iter_mut() {
                *di = [0.0; 6];
            }
            let mut net_f = V::ZERO;
            let mut net_visc = V::ZERO;
            let mut rel_air_power = 0.0f64;
            for &[a, b, c] in &triangles {
                // Canonical sorted vertex indices guarantee bit-for-bit CCW/CW parity
                let [s0, s1, s2] = sort3(a, b, c);
                let x_c = (p_cur[s0] + p_cur[s1] + p_cur[s2]) / 3.0;
                let v_wind = wind.velocity(x_c, t_eval);
                let (f_tri, f_visc_tri, air_pow, d_tri) = eval_triangle_aero_with_damp(
                    p_cur[s0],
                    p_cur[s1],
                    p_cur[s2],
                    v_cur[s0],
                    v_cur[s1],
                    v_cur[s2],
                    v_wind,
                    wind.air_density,
                    spec.drag_coeff,
                    spec.skin_drag_coeff,
                    spec.lift_coeff,
                    spec.normal_viscous_speed_mps,
                    wind.aero_feedback_enabled,
                );
                net_f += f_tri;
                net_visc += f_visc_tri;
                rel_air_power += air_pow;
                let f_vert = f_tri / 3.0;
                out_f[s0] += f_vert;
                out_f[s1] += f_vert;
                out_f[s2] += f_vert;
                if wind.aero_feedback_enabled {
                    for &sv in &[s0, s1, s2] {
                        for m in 0..6 {
                            out_d[sv][m] += d_tri[m] / 3.0;
                        }
                    }
                }
            }
            (net_f, net_visc, rel_air_power)
        };

    let mut p_ref = vec![V::ZERO; n_verts];
    let mut p_eval = vec![V::ZERO; n_verts];
    let mut v_ref = vec![V::ZERO; n_verts];
    let mut r_trial = vec![V::ZERO; n_verts];

    let mut step_idx = 0usize;

    for frame in 1..frame_count {
        for _ in 0..substeps_per_sample {
            let p_old = p.clone();
            let v_old = v.clone();
            let is_step0 = step_idx == 0;
            let t_next = ((step_idx + 1) as f64) / substeps_hz;
            let t_eval = if is_step0 {
                t_next
            } else {
                (step_idx as f64 + 0.5) / substeps_hz
            };

            // Step 0: Implicit Euler (theta_v = theta_x = 1) from rest (v_0 = 0), preserving exact
            // 1-step quadratic/viscous pressure parity.
            // Steps >= 1: 2nd-order Simo-Tarnow / Gonzalez Energy-Momentum Midpoint with O(dt^2) EDMC stabilization.
            let inv_dt = 1.0 / dt;
            let stab = if is_step0 {
                1.0
            } else {
                (EDMC_STAB_HZ * dt).min(0.25)
            };
            let theta_v = 0.5 * (1.0 + stab);
            let theta_x = 0.5 * (1.0 + stab);
            let one_m_tv = 1.0 - theta_v;
            let one_m_tx = 1.0 - theta_x;
            let m_inv_coeff = 1.0 / (theta_v * dt * dt);
            let kv_scale = tau_kv_bend * inv_dt;
            let bend_h_scale = theta_x + kv_scale;

            for i in 0..n_verts {
                total_gravity_impulse += gravity * mass[i] * dt;
                if is_pinned[i] {
                    p[i] = p0[i];
                    p_ref[i] = p0[i];
                    p_eval[i] = p0[i];
                    v_ref[i] = V::ZERO;
                } else {
                    let p_pred = p_old[i] + v_old[i] * dt;
                    p[i] = p_pred;
                    p_ref[i] = p_pred;
                    p_eval[i] = if is_step0 { p_pred } else { 0.5 * (p_pred + p_old[i]) };
                    v_ref[i] = (p_pred - p_old[i]) * inv_dt;
                }
            }

            // Coupled implicit Energy-Momentum Midpoint: outer fixed-point on nonlinear aerodynamics
            // (with exact SPD linearized aero damping), inner SPD-tangent Newton on exact discrete-gradient
            // momentum residual (inertia + modal damping + Kirchhoff bending + KV flexural damping +
            // Simo-Tarnow structural springs + Gonzalez unilateral bias shear).
            let mut has_factor = false;

            for outer in 0..12usize {
                if outer > 0 {
                    for i in 0..n_verts {
                        if is_pinned[i] {
                            p_ref[i] = p0[i];
                            p_eval[i] = p0[i];
                            v_ref[i] = V::ZERO;
                        } else {
                            p_ref[i] = p[i];
                            p_eval[i] = if is_step0 { p[i] } else { 0.5 * (p[i] + p_old[i]) };
                            v_ref[i] = (p[i] - p_old[i]) * inv_dt;
                        }
                    }
                }

                let _ = eval_banner_aero_with_damp(&p_eval, &v_ref, t_eval, &mut f_aero, &mut d_aero);
                let mut f_scale = 0.0f64;
                for i in 0..n_verts {
                    f_ext[i] = gravity * mass[i] + f_aero[i];
                    if !is_pinned[i] {
                        f_scale = f_scale.max(f_ext[i].length());
                    }
                }
                let res_tol = 1e-11 * f_scale.max(1.0);

                let eval_residual = |p_cur: &[V], out_r: &mut [V]| -> (f64, f64) {
                    out_r.fill(V::ZERO);

                    // 1. Inertia + modal damping + linearized SPD aero damping - external force
                    for i in 0..n_verts {
                        if is_pinned[i] {
                            continue;
                        }
                        let v_kin = (p_cur[i] - p_old[i]) * inv_dt;
                        let mut ri = (p_cur[i] - p_old[i] - v_old[i] * dt) * (mass[i] * m_inv_coeff)
                            + v_kin * (mass[i] * damp_rate)
                            - f_ext[i];
                        if wind.aero_feedback_enabled {
                            let dr = p_cur[i] - p_ref[i];
                            let d = d_aero[i];
                            let d_dr = V::new(
                                d[0] * dr.x + d[1] * dr.y + d[2] * dr.z,
                                d[1] * dr.x + d[3] * dr.y + d[4] * dr.z,
                                d[2] * dr.x + d[4] * dr.y + d[5] * dr.z,
                            ) * inv_dt;
                            ri += d_dr;
                        }
                        out_r[i] += ri;
                    }

                    // 2. Continuum Kirchhoff bending + Kelvin-Voigt flexural viscosity
                    for &(a, b, c, k_b) in &bend_springs {
                        let q_new = p_cur[a] * 0.5 - p_cur[b] + p_cur[c] * 0.5;
                        let q_old = p_old[a] * 0.5 - p_old[b] + p_old[c] * 0.5;
                        let q_th = q_new * theta_x + q_old * one_m_tx;
                        let dq = q_new - q_old;
                        let fq = q_th * k_b + dq * (k_b * kv_scale);
                        if !is_pinned[a] {
                            out_r[a] += fq * 0.5;
                        }
                        if !is_pinned[b] {
                            out_r[b] -= fq;
                        }
                        if !is_pinned[c] {
                            out_r[c] += fq * 0.5;
                        }
                    }

                    // 3. Exact Simo-Tarnow discrete-gradient structural membrane springs
                    for &(i, j, rest_len, k_e) in &struct_springs {
                        let d_new = p_cur[j] - p_cur[i];
                        let d_old = p_old[j] - p_old[i];
                        let len_new = d_new.length().max(1e-12);
                        let len_old = d_old.length().max(1e-12);
                        let len_sum = (len_new + len_old).max(1e-12);
                        let len_th = theta_x * len_new + one_m_tx * len_old;
                        let sigma = k_e * (len_th - rest_len) / len_sum;
                        let fg = (d_new + d_old) * sigma;
                        if !is_pinned[i] {
                            out_r[i] -= fg;
                        }
                        if !is_pinned[j] {
                            out_r[j] += fg;
                        }
                    }

                    // 4. Exact Gonzalez discrete-gradient unilateral woven bias shear
                    for &(i, j, rest_len) in &shear_edges {
                        let d_new = p_cur[j] - p_cur[i];
                        let d_old = p_old[j] - p_old[i];
                        let len_new = d_new.length().max(1e-12);
                        let len_old = d_old.length().max(1e-12);
                        let u_new = (len_new - rest_len).max(0.0);
                        let u_old = (len_old - rest_len).max(0.0);
                        if u_new > 0.0 || u_old > 0.0 {
                            let len_sum = (len_new + len_old).max(1e-12);
                            let d_len = len_new - len_old;
                            let sigma_cons = if d_len.abs() > 1e-10 * rest_len {
                                0.5 * k_shear * (u_new * u_new - u_old * u_old) / (len_sum * d_len)
                            } else {
                                k_shear * (0.5 * (len_new + len_old) - rest_len).max(0.0) / len_sum
                            };
                            let sigma_diss = 0.5 * stab * k_shear * (u_new - u_old) / len_sum;
                            let fg = (d_new + d_old) * (sigma_cons + sigma_diss);
                            if !is_pinned[i] {
                                out_r[i] -= fg;
                            }
                            if !is_pinned[j] {
                                out_r[j] += fg;
                            }
                        }
                    }

                    let mut r_max = 0.0f64;
                    let mut r_l2_sq = 0.0f64;
                    for i in 0..n_verts {
                        if !is_pinned[i] {
                            let m2 = out_r[i].length_squared();
                            r_l2_sq += m2;
                            r_max = r_max.max(m2.sqrt());
                        }
                    }
                    (r_max, r_l2_sq.sqrt())
                };

                let (mut r_max, mut r_l2) = eval_residual(&p, &mut grad);
                let mut need_refactor = !has_factor;

                for _iter in 0..32usize {
                    if r_max <= res_tol {
                        break;
                    }
                    let mut refactored_this = false;
                    if need_refactor {
                        lu_band.fill(0.0);
                        // 1. Diagonal inertia + modal damping + aero damping (pinned = I_3)
                        for i in 0..n_verts {
                            let oi = perm[i];
                            if is_pinned[i] {
                                add_iso3_band(&mut lu_band, row_w, bw_s, oi, oi, 1.0);
                            } else {
                                let m_diag = mass[i] * m_inv_coeff + mass[i] * damp_rate * inv_dt;
                                let d = if wind.aero_feedback_enabled { d_aero[i] } else { [0.0; 6] };
                                add_sym3_band(
                                    &mut lu_band,
                                    row_w,
                                    bw_s,
                                    oi,
                                    [
                                        m_diag + d[0] * inv_dt,
                                        d[1] * inv_dt,
                                        d[2] * inv_dt,
                                        m_diag + d[3] * inv_dt,
                                        d[4] * inv_dt,
                                        m_diag + d[5] * inv_dt,
                                    ],
                                );
                            }
                        }
                        // 2. Bending + Kelvin-Voigt isotropic 3x3 blocks
                        for &(oi, oj, val) in &bend_pairs {
                            let s = val * bend_h_scale;
                            add_iso3_band(&mut lu_band, row_w, bw_s, oi, oj, s);
                            if oi != oj {
                                add_iso3_band(&mut lu_band, row_w, bw_s, oj, oi, s);
                            }
                        }
                        // 3. Exact analytical Jacobian for Simo-Tarnow structural springs
                        for &(i, j, rest_len, k_e) in &struct_springs {
                            let d_new = p[j] - p[i];
                            let d_old = p_old[j] - p_old[i];
                            let len_new = d_new.length().max(1e-12);
                            let len_old = d_old.length().max(1e-12);
                            let len_sum = (len_new + len_old).max(1e-12);
                            let len_th = theta_x * len_new + one_m_tx * len_old;
                            let sigma = k_e * (len_th - rest_len) / len_sum;
                            let d_sum = d_new + d_old;
                            let u_new = d_new / len_new;
                            let ds_dl = (k_e * theta_x - sigma) / len_sum;
                            let blk = [
                                [sigma + ds_dl * d_sum.x * u_new.x, ds_dl * d_sum.x * u_new.y, ds_dl * d_sum.x * u_new.z],
                                [ds_dl * d_sum.y * u_new.x, sigma + ds_dl * d_sum.y * u_new.y, ds_dl * d_sum.y * u_new.z],
                                [ds_dl * d_sum.z * u_new.x, ds_dl * d_sum.z * u_new.y, sigma + ds_dl * d_sum.z * u_new.z],
                            ];
                            let oi = perm[i];
                            let oj = perm[j];
                            if !is_pinned[i] {
                                add_mat3_band(&mut lu_band, row_w, bw_s, oi, oi, blk);
                            }
                            if !is_pinned[j] {
                                add_mat3_band(&mut lu_band, row_w, bw_s, oj, oj, blk);
                            }
                            if !is_pinned[i] && !is_pinned[j] {
                                let neg = [
                                    [-blk[0][0], -blk[0][1], -blk[0][2]],
                                    [-blk[1][0], -blk[1][1], -blk[1][2]],
                                    [-blk[2][0], -blk[2][1], -blk[2][2]],
                                ];
                                add_mat3_band(&mut lu_band, row_w, bw_s, oi, oj, neg);
                                add_mat3_band(&mut lu_band, row_w, bw_s, oj, oi, neg);
                            }
                        }
                        // 4. Exact analytical Jacobian for Gonzalez unilateral shear springs
                        for &(i, j, rest_len) in &shear_edges {
                            let d_new = p[j] - p[i];
                            let d_old = p_old[j] - p_old[i];
                            let len_new = d_new.length().max(1e-12);
                            let len_old = d_old.length().max(1e-12);
                            let u_new = (len_new - rest_len).max(0.0);
                            let u_old = (len_old - rest_len).max(0.0);
                            if u_new <= 0.0 && u_old <= 0.0 {
                                continue;
                            }
                            let len_sum = (len_new + len_old).max(1e-12);
                            let d_len = len_new - len_old;
                            let sigma_cons = if d_len.abs() > 1e-10 * rest_len {
                                0.5 * k_shear * (u_new * u_new - u_old * u_old) / (len_sum * d_len)
                            } else {
                                k_shear * (0.5 * (len_new + len_old) - rest_len).max(0.0) / len_sum
                            };
                            let sigma_diss = 0.5 * stab * k_shear * (u_new - u_old) / len_sum;
                            let sigma_tot = sigma_cons + sigma_diss;
                            let ds_dl = if u_new > 0.0 && u_old > 0.0 {
                                (k_shear * theta_x - sigma_tot) / len_sum
                            } else if u_new > 0.0 {
                                let dsc = if d_len.abs() > 1e-10 * rest_len {
                                    0.5 * k_shear * u_new * (2.0 * d_len - u_new) / (len_sum * d_len * d_len)
                                        - sigma_cons / len_sum
                                } else {
                                    (0.5 * k_shear - sigma_cons) / len_sum
                                };
                                let dsd = (0.5 * stab * k_shear - sigma_diss) / len_sum;
                                dsc + dsd
                            } else {
                                // u_new == 0 && u_old > 0 (deactivating, d_len <= -u_old < 0)
                                let dsc = if d_len.abs() > 1e-10 * rest_len {
                                    -sigma_cons * (1.0 / d_len + 1.0 / len_sum)
                                } else {
                                    0.0
                                };
                                let dsd = -sigma_diss / len_sum;
                                dsc + dsd
                            };
                            let d_sum = d_new + d_old;
                            let u_new_dir = d_new / len_new;
                            let blk = [
                                [sigma_tot + ds_dl * d_sum.x * u_new_dir.x, ds_dl * d_sum.x * u_new_dir.y, ds_dl * d_sum.x * u_new_dir.z],
                                [ds_dl * d_sum.y * u_new_dir.x, sigma_tot + ds_dl * d_sum.y * u_new_dir.y, ds_dl * d_sum.y * u_new_dir.z],
                                [ds_dl * d_sum.z * u_new_dir.x, ds_dl * d_sum.z * u_new_dir.y, sigma_tot + ds_dl * d_sum.z * u_new_dir.z],
                            ];
                            let oi = perm[i];
                            let oj = perm[j];
                            if !is_pinned[i] {
                                add_mat3_band(&mut lu_band, row_w, bw_s, oi, oi, blk);
                            }
                            if !is_pinned[j] {
                                add_mat3_band(&mut lu_band, row_w, bw_s, oj, oj, blk);
                            }
                            if !is_pinned[i] && !is_pinned[j] {
                                let neg = [
                                    [-blk[0][0], -blk[0][1], -blk[0][2]],
                                    [-blk[1][0], -blk[1][1], -blk[1][2]],
                                    [-blk[2][0], -blk[2][1], -blk[2][2]],
                                ];
                                add_mat3_band(&mut lu_band, row_w, bw_s, oi, oj, neg);
                                add_mat3_band(&mut lu_band, row_w, bw_s, oj, oi, neg);
                            }
                        }
                        banded_lu_factor_in_place(&mut lu_band, &mut l_mult, &mut piv_idx, n_dof, bw_s)?;
                        has_factor = true;
                        refactored_this = true;
                    }

                    // Assemble RHS = -R in permuted DOF order
                    for i in 0..n_verts {
                        let base = 3 * perm[i];
                        if is_pinned[i] {
                            rhs_dof[base] = 0.0;
                            rhs_dof[base + 1] = 0.0;
                            rhs_dof[base + 2] = 0.0;
                        } else {
                            rhs_dof[base] = -grad[i].x;
                            rhs_dof[base + 1] = -grad[i].y;
                            rhs_dof[base + 2] = -grad[i].z;
                        }
                    }

                    banded_lu_solve(&lu_band, &l_mult, &piv_idx, n_dof, bw_s, &rhs_dof, &mut delta_dof);

                    let mut raw_step_max = 0.0f64;
                    for i in 0..n_verts {
                        if is_pinned[i] {
                            continue;
                        }
                        let base = 3 * perm[i];
                        let dv = V::new(delta_dof[base], delta_dof[base + 1], delta_dof[base + 2]);
                        raw_step_max = raw_step_max.max(dv.length());
                    }

                    // Residual-norm backtracking line search (with chord refactor fallback)
                    let mut alpha = 1.0f64;
                    let mut accepted = false;
                    let mut next_r_max = r_max;
                    let mut next_r_l2 = r_l2;
                    for _ls in 0..14usize {
                        for i in 0..n_verts {
                            if is_pinned[i] {
                                p_trial[i] = p0[i];
                            } else {
                                let base = 3 * perm[i];
                                p_trial[i] = p[i]
                                    + V::new(delta_dof[base], delta_dof[base + 1], delta_dof[base + 2]) * alpha;
                            }
                        }
                        let (tm, tl) = eval_residual(&p_trial, &mut r_trial);
                        if tl <= r_l2 * (1.0 - 1e-4 * alpha) || tm <= res_tol {
                            next_r_max = tm;
                            next_r_l2 = tl;
                            accepted = true;
                            break;
                        }
                        if !refactored_this {
                            break;
                        }
                        alpha *= 0.5;
                    }
                    if !accepted {
                        if !refactored_this {
                            need_refactor = true;
                            continue;
                        }
                        next_r_max = (0..n_verts)
                            .filter(|&i| !is_pinned[i])
                            .map(|i| r_trial[i].length())
                            .fold(0.0f64, f64::max);
                        next_r_l2 = (0..n_verts)
                            .filter(|&i| !is_pinned[i])
                            .map(|i| r_trial[i].length_squared())
                            .sum::<f64>()
                            .sqrt();
                    }

                    p.copy_from_slice(&p_trial);
                    grad.copy_from_slice(&r_trial);
                    let prev_l2 = r_l2;
                    r_max = next_r_max;
                    r_l2 = next_r_l2;
                    if alpha * raw_step_max <= 1e-13 || r_max <= res_tol {
                        break;
                    }
                    need_refactor = alpha < 0.5 || r_l2 > prev_l2 * 0.25;
                }

                // Check outer aerodynamic fixed-point convergence in velocity space (dt-invariant!)
                let mut outer_shift = 0.0f64;
                for i in 0..n_verts {
                    if !is_pinned[i] {
                        outer_shift = outer_shift.max(p[i].distance(p_ref[i]));
                    }
                }
                if outer_shift * inv_dt <= 1e-9 {
                    break;
                }
            }

            // Exact Energy-Momentum velocity update & diagnostics
            let mut ke_now = 0.0f64;
            let mut p_modal_now = 0.0f64;
            for i in 0..n_verts {
                if is_pinned[i] {
                    let drift = p[i].distance(p0[i]);
                    if drift > root_max_drift_m {
                        root_max_drift_m = drift;
                    }
                    p[i] = p0[i];
                    v[i] = V::ZERO;
                    p_eval[i] = p0[i];
                    v_ref[i] = V::ZERO;
                } else {
                    let v_kin = (p[i] - p_old[i]) * inv_dt;
                    v[i] = (v_kin - v_old[i] * one_m_tv) / theta_v;
                    p_eval[i] = if is_step0 { p[i] } else { 0.5 * (p[i] + p_old[i]) };
                    v_ref[i] = v_kin;
                    ke_now += 0.5 * mass[i] * v[i].length_squared();
                    p_modal_now += damp_rate * mass[i] * v_kin.length_squared();
                    total_damp_impulse -= v_kin * (mass[i] * damp_rate * dt);
                }
            }
            let (net_aero_exact, net_visc_exact, rel_air_pow_now) =
                eval_banner_aero_with_damp(&p_eval, &v_ref, t_eval, &mut f_aero, &mut d_aero);
            total_aero_impulse += net_aero_exact * dt;
            total_viscous_impulse += net_visc_exact * dt;

            // Exact discrete-gradient midpoint applied work & physical internal dissipation
            let mut dw_aero_step = 0.0f64;
            for i in 0..n_verts {
                if !is_pinned[i] {
                    dw_aero_step += f_aero[i].dot(p[i] - p_old[i]);
                }
            }
            let mut p_kv_now = 0.0f64;
            if tau_kv_bend > 0.0 {
                for &(a, b, c, k_b) in &bend_springs {
                    let q_new = p[a] * 0.5 - p[b] + p[c] * 0.5;
                    let q_old = p_old[a] * 0.5 - p_old[b] + p_old[c] * 0.5;
                    let q_dot = (q_new - q_old) * inv_dt;
                    p_kv_now += tau_kv_bend * k_b * q_dot.length_squared();
                }
            }
            let d_int_step = (p_modal_now + p_kv_now) * dt;
            let d_rel_air_step = rel_air_pow_now * dt;

            let (u_grav_now, u_elastic_now) = eval_banner_potentials(&p);
            let e_mech_now = ke_now + u_grav_now + u_elastic_now;

            budget.substep_peak_ke = budget.substep_peak_ke.max(ke_now);
            budget.net_aero_body_work += dw_aero_step;
            if dw_aero_step >= 0.0 {
                budget.positive_aero_body_work += dw_aero_step;
            } else {
                budget.negative_aero_body_work -= dw_aero_step;
            }
            budget.relative_air_dissipation += d_rel_air_step;
            budget.total_internal_dissipation += d_int_step;

            if budget.fade_end_mech_energy.is_some() {
                budget.unforced_net_aero_body_work += dw_aero_step;
                budget.unforced_internal_dissipation += d_int_step;
            } else if let Some(t_fade) = fade_end_target_s {
                if (t_next - t_fade).abs() <= 1e-9 {
                    budget.fade_end_mech_energy = Some(e_mech_now);
                }
            }

            if step_idx > 0 {
                for i in 0..n_verts {
                    if !is_pinned[i] {
                        let acc_g = ((v[i] - v_old[i]) * inv_dt).length() / G_STD;
                        if acc_g > max_accel_g {
                            max_accel_g = acc_g;
                        }
                    }
                }
            }
            for &(i, j, rest_len, _) in &struct_edges {
                let strain = ((p[j] - p[i]).length() - rest_len).abs() / rest_len.max(1e-9);
                if strain > max_strain {
                    max_strain = strain;
                }
            }

            step_idx += 1;

            if let Some(t_stop) = wind.forcing_stop_s {
                if ke_at_stop.is_none() && t_next + 1e-9 >= t_stop {
                    ke_at_stop = Some(ke_now);
                }
                if t_next + 1e-9 >= t_stop && t_next <= t_stop + 0.5 + 1e-9 {
                    ke_release_peak = Some(ke_release_peak.map_or(ke_now, |prev| prev.max(ke_now)));
                }
            }
        }

        let t_s = (frame as f64) / sample_hz;
        record_frame(t_s, &p, &v);
    }

    let (final_u_grav, final_u_elastic) = eval_banner_potentials(&p);
    budget.final_ke = *ke_history.last().unwrap_or(&0.0);
    budget.final_u_grav = final_u_grav;
    budget.final_u_elastic = final_u_elastic;

    let p_final: V = (0..n_verts)
        .filter(|&i| !is_pinned[i])
        .map(|i| v[i] * mass[i])
        .sum();
    let total_pin_reaction = p_final - total_aero_impulse - total_gravity_impulse - total_damp_impulse;

    let diagnostics = build_diagnostics(
        &tip_internal_history,
        &ke_history,
        gravity,
        up_axis,
        root_max_drift_m,
        max_strain,
        max_accel_g,
        total_aero_impulse,
        total_viscous_impulse,
        total_pin_reaction,
        ke_at_stop,
        ke_release_peak,
        &budget,
        wind.forcing_stop_s,
        sample_hz,
        duration_s,
    );

    Ok(json!({
        "id": spec.id,
        "kind": "anchored_banner",
        "cols": spec.cols,
        "rows": spec.rows,
        "node_count": n_verts,
        "pinned_indices": spec.pinned_indices,
        "topology": {
            "cols": spec.cols,
            "rows": spec.rows,
            "triangles": triangles,
        },
        "vertex_frames": vertex_frames,
        "band_frames": band_frames,
        "diagnostics": diagnostics,
    }))
}

fn build_unforced_decay(
    ke_history: &[f64],
    budget: &EnergyBudgetAcc,
    forcing_stop_s: Option<f64>,
    sample_hz: f64,
    duration_s: f64,
) -> Value {
    let Some(t_stop) = forcing_stop_s else {
        return json!({
            "status": "unknown",
            "reason": "no_forcing_stop",
            "window_ke_decay_ratio": Value::Null
        });
    };
    let t_fade_end = t_stop + 0.05;
    let Some(e_fade) = budget.fade_end_mech_energy else {
        return json!({
            "status": "unknown",
            "reason": "fade_end_not_aligned_or_out_of_range",
            "fade_end_time_s": t_fade_end,
            "window_ke_decay_ratio": Value::Null
        });
    };

    let final_mech = budget.final_ke + budget.final_u_grav + budget.final_u_elastic;
    let mech_drop = e_fade - final_mech;
    let unforced_residual = (final_mech - e_fade)
        - (budget.unforced_net_aero_body_work - budget.unforced_internal_dissipation);

    let win_dur = 0.5f64;
    let expected_f = win_dur * sample_hz;
    if (expected_f - expected_f.round()).abs() > 1e-6 || expected_f < 1.0 {
        return json!({
            "status": "unknown",
            "reason": "nonaligned_window_clock",
            "fade_end_time_s": t_fade_end,
            "fade_end_mechanical_energy_j": e_fade,
            "final_mechanical_energy_j": final_mech,
            "mechanical_energy_drop_j": mech_drop,
            "window_ke_decay_ratio": Value::Null
        });
    }
    let expected_count = expected_f.round() as usize;

    let mut init_indices = Vec::new();
    let mut final_indices = Vec::new();
    for i in 0..ke_history.len() {
        let t_i = (i as f64) / sample_hz;
        if t_i > t_fade_end + 1e-9 && t_i <= t_fade_end + win_dur + 1e-9 {
            init_indices.push(i);
        }
        if t_i > (duration_s - win_dur) + 1e-9 && t_i <= duration_s + 1e-9 {
            final_indices.push(i);
        }
    }

    if init_indices.len() != expected_count || final_indices.len() != expected_count {
        return json!({
            "status": "unknown",
            "reason": "incomplete_window",
            "fade_end_time_s": t_fade_end,
            "fade_end_mechanical_energy_j": e_fade,
            "final_mechanical_energy_j": final_mech,
            "mechanical_energy_drop_j": mech_drop,
            "window_ke_decay_ratio": Value::Null
        });
    }

    let init_start = *init_indices.first().unwrap();
    let init_end = *init_indices.last().unwrap();
    let final_start = *final_indices.first().unwrap();
    let final_end = *final_indices.last().unwrap();
    if init_end >= final_start {
        return json!({
            "status": "unknown",
            "reason": "overlapping_windows",
            "fade_end_time_s": t_fade_end,
            "fade_end_mechanical_energy_j": e_fade,
            "final_mechanical_energy_j": final_mech,
            "mechanical_energy_drop_j": mech_drop,
            "window_ke_decay_ratio": Value::Null
        });
    }

    let mean_init: f64 = init_indices.iter().map(|&i| ke_history[i]).sum::<f64>() / (expected_count as f64);
    let mean_final: f64 = final_indices.iter().map(|&i| ke_history[i]).sum::<f64>() / (expected_count as f64);

    let (status, reason, ratio) = if !mean_init.is_finite() || !mean_final.is_finite() || mean_init <= 1e-12 {
        ("unknown", Some("degenerate_initial_window_ke"), Value::Null)
    } else {
        ("valid", None, json!(mean_final / mean_init))
    };

    json!({
        "status": status,
        "reason": reason,
        "fade_end_time_s": t_fade_end,
        "fade_end_mechanical_energy_j": e_fade,
        "final_mechanical_energy_j": final_mech,
        "mechanical_energy_drop_j": mech_drop,
        "unforced_net_aero_body_work_j": budget.unforced_net_aero_body_work,
        "unforced_internal_dissipation_j": budget.unforced_internal_dissipation,
        "unforced_projection_energy_delta_j": budget.unforced_projection_delta,
        "unforced_signed_balance_residual_j": unforced_residual,
        "init_window": {
            "start_index": init_start,
            "end_index": init_end,
            "count": expected_count,
            "mean_ke_j": mean_init
        },
        "final_window": {
            "start_index": final_start,
            "end_index": final_end,
            "count": expected_count,
            "mean_ke_j": mean_final
        },
        "window_ke_decay_ratio": ratio
    })
}

#[allow(clippy::too_many_arguments)]
fn build_diagnostics(
    tip_history: &[V],
    ke_history: &[f64],
    gravity: V,
    up_axis: UpAxis,
    root_max_drift_m: f64,
    max_strain: f64,
    max_accel_g: f64,
    total_aero_impulse: V,
    total_viscous_impulse: V,
    total_pin_reaction: V,
    ke_at_stop: Option<f64>,
    ke_release_peak: Option<f64>,
    budget: &EnergyBudgetAcc,
    forcing_stop_s: Option<f64>,
    sample_hz: f64,
    duration_s: f64,
) -> Value {
    let n = tip_history.len().max(1);
    let tip0 = tip_history[0];
    let late_start = n / 2;
    let late_count = (n - late_start).max(1) as f64;

    let mut mean_disp_late = V::ZERO;
    let mut tip_peak_m = 0.0f64;
    for (idx, &pt) in tip_history.iter().enumerate() {
        let disp = pt - tip0;
        let mag = disp.length();
        if mag > tip_peak_m {
            tip_peak_m = mag;
        }
        if idx >= late_start {
            mean_disp_late += disp;
        }
    }
    mean_disp_late /= late_count;

    let g_dir = gravity.normalize_or(V::NEG_Y);
    let mut var_sum = 0.0;
    let mut lat_sum = 0.0;
    for &pt in &tip_history[late_start..] {
        let disp = pt - tip0;
        let diff = disp - mean_disp_late;
        var_sum += diff.length_squared();
        let lat = disp - g_dir * disp.dot(g_dir);
        lat_sum += lat.length_squared();
    }
    let tip_rms_m = (var_sum / late_count).sqrt();
    let tip_lateral_rms_m = (lat_sum / late_count).sqrt();
    let tip_mean_deflection_m = mean_disp_late.length();
    let mean_deflection_dir = if tip_mean_deflection_m > 1e-12 {
        up_axis.from_internal_vec(mean_disp_late / tip_mean_deflection_m)
    } else {
        V::ZERO
    };

    let peak_ke = ke_history.iter().copied().fold(0.0f64, f64::max);
    let final_ke = *ke_history.last().unwrap_or(&0.0);

    // Compare mean kinetic energy in final third vs middle third (bounded ~1.0 under stable wind)
    let t1 = n / 3;
    let t2 = (2 * n) / 3;
    let mid_ke = if t2 > t1 {
        ke_history[t1..t2].iter().sum::<f64>() / ((t2 - t1) as f64)
    } else {
        peak_ke
    };
    let end_ke = if n > t2 {
        ke_history[t2..].iter().sum::<f64>() / ((n - t2) as f64)
    } else {
        final_ke
    };
    let energy_growth_ratio = if mid_ke < 1e-9 && end_ke < 1e-9 {
        1.0
    } else {
        end_ke / mid_ke.max(1e-9)
    };

    let decay_ratio_after_stop = ke_at_stop.map(|k0| {
        if k0 < 1e-12 && final_ke < 1e-12 {
            0.0
        } else {
            final_ke / k0.max(1e-12)
        }
    });
    let decay_ratio_vs_release_peak = ke_release_peak.map(|k0| {
        if k0 < 1e-12 && final_ke < 1e-12 {
            0.0
        } else {
            final_ke / k0.max(1e-12)
        }
    });

    let init_mech = budget.initial_ke + budget.initial_u_grav + budget.initial_u_elastic;
    let final_mech = budget.final_ke + budget.final_u_grav + budget.final_u_elastic;
    let signed_balance_residual =
        (final_mech - init_mech) - (budget.net_aero_body_work - budget.total_internal_dissipation);

    let energy_budget = json!({
        "work_quadrature": "midpoint_energy_momentum_applied_power",
        "initial_kinetic_energy_j": budget.initial_ke,
        "initial_gravity_potential_j": budget.initial_u_grav,
        "initial_elastic_potential_j": budget.initial_u_elastic,
        "initial_mechanical_energy_j": init_mech,
        "final_kinetic_energy_j": budget.final_ke,
        "final_gravity_potential_j": budget.final_u_grav,
        "final_elastic_potential_j": budget.final_u_elastic,
        "final_mechanical_energy_j": final_mech,
        "net_aero_body_work_j": budget.net_aero_body_work,
        "positive_aero_body_work_j": budget.positive_aero_body_work,
        "negative_aero_body_work_j": budget.negative_aero_body_work,
        "relative_air_dissipation_j": budget.relative_air_dissipation,
        "total_internal_dissipation_j": budget.total_internal_dissipation,
        "projection_energy_delta_j": budget.projection_energy_delta,
        "signed_balance_residual_j": signed_balance_residual,
    });

    let unforced_decay = build_unforced_decay(ke_history, budget, forcing_stop_s, sample_hz, duration_s);

    json!({
        "root_max_drift_m": root_max_drift_m,
        "max_strain": max_strain,
        "tip_rms_m": tip_rms_m,
        "tip_lateral_rms_m": tip_lateral_rms_m,
        "tip_mean_deflection_m": tip_mean_deflection_m,
        "tip_peak_m": tip_peak_m,
        "mean_deflection_dir": round_vec3(mean_deflection_dir),
        "peak_kinetic_energy_j": peak_ke,
        "substep_peak_kinetic_energy_j": budget.substep_peak_ke,
        "final_kinetic_energy_j": final_ke,
        "sampled_kinetic_energy_j": ke_history,
        "energy_growth_ratio": energy_growth_ratio,
        "decay_ratio_after_stop": decay_ratio_after_stop,
        "decay_ratio_vs_release_peak": decay_ratio_vs_release_peak,
        "max_accel_g": max_accel_g,
        "total_aero_impulse_ns": round_vec3(up_axis.from_internal_vec(total_aero_impulse)),
        "total_viscous_impulse_ns": round_vec3(up_axis.from_internal_vec(total_viscous_impulse)),
        "total_pin_reaction_ns": round_vec3(up_axis.from_internal_vec(total_pin_reaction)),
        "energy_budget": energy_budget,
        "unforced_decay": unforced_decay,
    })
}

fn solve_wind_inner(data: &[u8]) -> Result<Value, WindError> {
    let raw: Value = serde_json::from_slice(data)
        .map_err(|e| WindError::new("invalid_json", format!("Failed to parse wind request JSON: {e}")))?;
    let root = req_obj(&raw, "invalid_request", "Wind request must be a JSON object")?;

    if let Some(schema) = root.get("schema") {
        if schema.as_str() != Some(WIND_REQUEST_SCHEMA) {
            return Err(WindError::new(
                "unsupported_schema",
                format!("Expected schema '{WIND_REQUEST_SCHEMA}'"),
            ));
        }
    }

    let units = match root.get("units").and_then(|v| v.as_str()).unwrap_or("m") {
        "m" => Units::Meters,
        "mm" => Units::Millimeters,
        other => {
            return Err(WindError::new(
                "unsupported_units",
                format!("Unsupported units '{other}'; use 'm' or 'mm'"),
            ))
        }
    };

    let up_axis = match root.get("up_axis").and_then(|v| v.as_str()).unwrap_or("+Y") {
        "+Y" => UpAxis::PlusY,
        "+Z" => UpAxis::PlusZ,
        other => {
            return Err(WindError::new(
                "unsupported_up_axis",
                format!("Unsupported up_axis '{other}'; use '+Y' or '+Z'"),
            ))
        }
    };

    let duration_s = req_f64(root, "duration_s", "invalid_duration_s")?;
    if duration_s <= 0.0 || duration_s > 60.0 {
        return Err(WindError::new(
            "invalid_duration_s",
            "duration_s must be in (0, 60]",
        ));
    }

    let sample_hz = opt_f64(root, "sample_hz", 48.0)?;
    if !(1.0..=240.0).contains(&sample_hz) {
        return Err(WindError::new(
            "invalid_sample_hz",
            "sample_hz must be in [1, 240]",
        ));
    }

    let dt_s = opt_f64(root, "dt_s", 1.0 / 240.0)?;
    if !(1e-4..=0.02).contains(&dt_s) {
        return Err(WindError::new(
            "invalid_dt_s",
            "dt_s must be in [1e-4, 0.02]",
        ));
    }

    // Inclusive sampling: t_i = i / sample_hz for i = 0..=N
    let exact_intervals = duration_s * sample_hz;
    let rounded_intervals = exact_intervals.round();
    if (exact_intervals - rounded_intervals).abs() > 1e-6 || rounded_intervals < 1.0 {
        return Err(WindError::new(
            "incompatible_clock_rate",
            "duration_s * sample_hz must be a positive integer",
        ));
    }
    let sample_intervals = rounded_intervals as usize;
    let frame_count = sample_intervals + 1;
    if frame_count > MAX_FRAME_COUNT {
        return Err(WindError::new(
            "frame_limit_exceeded",
            format!("frame_count {frame_count} exceeds max {MAX_FRAME_COUNT}"),
        ));
    }

    // Exact integer substepping per sample frame
    let substeps_f = (1.0 / sample_hz) / dt_s;
    let substeps_round = substeps_f.round();
    if substeps_round < 1.0 || (substeps_f - substeps_round).abs() > 1e-6 {
        return Err(WindError::new(
            "incompatible_clock_rate",
            "(1 / sample_hz) / dt_s must be a positive integer",
        ));
    }
    let substeps_per_sample = substeps_round as usize;
    let substeps_total = sample_intervals
        .checked_mul(substeps_per_sample)
        .ok_or_else(|| WindError::new("work_budget_exceeded", "substep count overflow"))?;

    let default_grav = match up_axis {
        UpAxis::PlusY => V::new(0.0, -G_STD, 0.0),
        UpAxis::PlusZ => V::new(0.0, 0.0, -G_STD),
    };
    let gravity = up_axis.to_internal_vec(opt_vec3(root, "gravity_mps2", default_grav)?);

    // Wind field
    let wind_obj = req_obj(
        root.get("wind").unwrap_or(&Value::Null),
        "missing_wind",
        "Missing 'wind' configuration object",
    )?;
    let mean_mps = up_axis.to_internal_vec(req_vec3(wind_obj, "mean_mps", "invalid_wind_mean")?);
    let air_density = opt_f64(wind_obj, "air_density_kg_m3", 1.225)?;
    if air_density <= 0.0 || air_density > 20.0 {
        return Err(WindError::new(
            "invalid_air_density",
            "air_density_kg_m3 must be in (0, 20]",
        ));
    }
    let seed = match wind_obj.get("seed") {
        None | Some(Value::Null) => 42u64,
        Some(v) => v
            .as_u64()
            .ok_or_else(|| WindError::new("invalid_seed", "seed must be a non-negative integer"))?,
    };
    let gusts_enabled = opt_bool(wind_obj, "gusts_enabled", true)?;
    let gust_amplitude = opt_f64(wind_obj, "gust_amplitude_mps", 1.5)?;
    if gust_amplitude < 0.0 {
        return Err(WindError::new("invalid_gust_amplitude", "gust_amplitude_mps must be >= 0"));
    }
    let gust_freq_hz = opt_f64(wind_obj, "gust_freq_hz", 0.65)?;
    if gust_freq_hz <= 0.0 || gust_freq_hz > 20.0 {
        return Err(WindError::new("invalid_gust_freq_hz", "gust_freq_hz must be in (0, 20]"));
    }
    let spatial_scale_m = opt_f64(wind_obj, "spatial_scale_m", 2.5)?;
    if spatial_scale_m <= 0.0 {
        return Err(WindError::new("invalid_spatial_scale", "spatial_scale_m must be > 0"));
    }
    let turbulence_intensity = opt_f64(wind_obj, "turbulence_intensity", 0.15)?;
    if !(0.0..=2.0).contains(&turbulence_intensity) {
        return Err(WindError::new(
            "invalid_turbulence_intensity",
            "turbulence_intensity must be in [0, 2]",
        ));
    }
    let aero_feedback_enabled = opt_bool(wind_obj, "aero_feedback_enabled", true)?;
    let forcing_stop_s = match wind_obj.get("forcing_stop_s") {
        None | Some(Value::Null) => None,
        Some(_) => {
            let s = req_f64(wind_obj, "forcing_stop_s", "invalid_forcing_stop_s")?;
            if s < 0.0 || s > duration_s {
                return Err(WindError::new(
                    "invalid_forcing_stop_s",
                    "forcing_stop_s must be in [0, duration_s]",
                ));
            }
            Some(s)
        }
    };

    let wind = WindField::new(
        mean_mps,
        air_density,
        seed,
        gusts_enabled,
        gust_amplitude,
        gust_freq_hz,
        spatial_scale_m,
        turbulence_intensity,
        aero_feedback_enabled,
        forcing_stop_s,
    );

    // Parse subjects and enforce pre-allocation vertex, work, and 16 MiB output caps
    let raw_subjects = root
        .get("subjects")
        .and_then(|v| v.as_array())
        .ok_or_else(|| WindError::new("missing_subjects", "Missing 'subjects' array"))?;
    if raw_subjects.is_empty() || raw_subjects.len() > MAX_SUBJECTS {
        return Err(WindError::new(
            "subject_count_out_of_range",
            format!("subjects.len() must be in [1, {MAX_SUBJECTS}]"),
        ));
    }

    let mut parsed_subjects = Vec::with_capacity(raw_subjects.len());
    let mut seen_ids = std::collections::HashSet::new();
    let mut total_vertices = 0usize;
    let mut estimated_output_bytes = 2048usize;

    for raw_sub in raw_subjects {
        let sub = req_obj(raw_sub, "invalid_subject", "Each subject must be a JSON object")?;
        let id = req_id(sub, "id")?;
        if !seen_ids.insert(id.clone()) {
            return Err(WindError::new(
                "duplicate_subject_id",
                format!("Duplicate subject id '{id}'"),
            ));
        }
        let kind = sub
            .get("kind")
            .and_then(|v| v.as_str())
            .ok_or_else(|| WindError::new("unsupported_subject_kind", "Missing subject 'kind'"))?;

        match kind {
            "anchored_stem" => {
                let preload_mode = sub
                    .get("preload_mode")
                    .and_then(|v| v.as_str())
                    .unwrap_or("natural_rest");
                match preload_mode {
                    "natural_rest" => {}
                    "observed_loaded_pose" => {
                        let has_ref = sub
                            .get("observed_pose_ref")
                            .and_then(|v| v.as_str())
                            .map(|s| !s.trim().is_empty())
                            .unwrap_or(false);
                        let has_doc = sub
                            .get("boundary_doc")
                            .and_then(|v| v.as_str())
                            .map(|s| !s.trim().is_empty())
                            .unwrap_or(false);
                        if !has_ref || !has_doc {
                            return Err(WindError::new(
                                "missing_preload_evidence",
                                "observed_loaded_pose requires non-empty observed_pose_ref and boundary_doc",
                            ));
                        }
                    }
                    other => {
                        return Err(WindError::new(
                            "unsupported_preload_mode",
                            format!("Unsupported preload_mode '{other}'"),
                        ))
                    }
                }

                let root_pos = up_axis.to_internal_pos(req_vec3(sub, "root_pos", "invalid_root_pos")?, units);
                let axis_raw = up_axis.to_internal_vec(req_vec3(sub, "axis_dir", "invalid_axis_dir")?);
                if axis_raw.length_squared() < 1e-8 {
                    return Err(WindError::new("invalid_axis_dir", "axis_dir must be non-zero"));
                }
                let axis_dir = axis_raw.normalize();
                let default_across = match up_axis {
                    UpAxis::PlusY => V::Z,
                    UpAxis::PlusZ => V::Y,
                };
                let across_raw = up_axis.to_internal_vec(opt_vec3(sub, "across_dir", default_across)?);
                let across_dir = if across_raw.length_squared() > 1e-8 {
                    across_raw.normalize()
                } else {
                    orthonormal_basis(axis_dir).1
                };

                let length_m = req_f64(sub, "length_m", "invalid_length_m")?;
                if length_m <= 0.0 || length_m > 50.0 {
                    return Err(WindError::new("invalid_length_m", "length_m must be in (0, 50]"));
                }
                let segments = req_usize_range(sub, "segments", 4, 64, "invalid_segments")?;
                let radius_base_m = opt_f64(sub, "radius_base_m", 0.015)?;
                let radius_tip_m = opt_f64(sub, "radius_tip_m", radius_base_m * 0.4)?;
                if radius_base_m <= 0.0 || radius_tip_m <= 0.0 {
                    return Err(WindError::new("invalid_radius", "stem radii must be > 0"));
                }
                let mass_kg = req_f64(sub, "mass_kg", "invalid_mass_kg")?;
                if mass_kg <= 0.0 || mass_kg > 1e4 {
                    return Err(WindError::new("invalid_mass_kg", "mass_kg must be in (0, 1e4]"));
                }
                let bending_stiffness_nm2 = req_f64(sub, "bending_stiffness_nm2", "invalid_bending_stiffness")?;
                if bending_stiffness_nm2 <= 0.0 {
                    return Err(WindError::new("invalid_bending_stiffness", "bending_stiffness_nm2 must be > 0"));
                }
                let damping_ratio = opt_f64(sub, "damping_ratio", 0.08)?;
                if !(0.0..=2.0).contains(&damping_ratio) {
                    return Err(WindError::new("invalid_damping_ratio", "damping_ratio must be in [0, 2]"));
                }
                let drag_coeff = opt_f64(sub, "drag_coeff", 1.15)?;
                let skin_drag_coeff = opt_f64(sub, "skin_drag_coeff", 0.04)?;
                let lift_coeff = opt_f64(sub, "lift_coeff", 0.15)?;
                if drag_coeff < 0.0 || skin_drag_coeff < 0.0 || lift_coeff < 0.0 {
                    return Err(WindError::new("invalid_aero_coeff", "aero coefficients must be >= 0"));
                }

                if sub.get("normal_viscous_speed_mps").is_some() {
                    return Err(WindError::new(
                        "unsupported_subject_field",
                        "normal_viscous_speed_mps is only supported on anchored_banner subjects",
                    ));
                }
                let node_count = segments + 1;
                total_vertices = total_vertices
                    .checked_add(node_count)
                    .ok_or_else(|| WindError::new("work_budget_exceeded", "vertex count overflow"))?;
                // Estimate ~110 bytes/node/frame (spine + across JSON) + ~26 bytes/frame (sampled KE) + diagnostics overhead
                estimated_output_bytes = estimated_output_bytes
                    .saturating_add(frame_count.saturating_mul(node_count.saturating_mul(110).saturating_add(122)))
                    .saturating_add(1024);

                parsed_subjects.push(SubjectSpec::Stem(StemSpec {
                    id,
                    root_pos,
                    axis_dir,
                    across_dir,
                    length_m,
                    segments,
                    radius_base_m,
                    radius_tip_m,
                    mass_kg,
                    bending_stiffness_nm2,
                    damping_ratio,
                    drag_coeff,
                    skin_drag_coeff,
                    lift_coeff,
                }));
            }
            "anchored_banner" => {
                let origin = up_axis.to_internal_pos(req_vec3(sub, "origin", "invalid_origin")?, units);
                let u_raw = up_axis.to_internal_vec(req_vec3(sub, "u_dir", "invalid_u_dir")?);
                let v_raw = up_axis.to_internal_vec(req_vec3(sub, "v_dir", "invalid_v_dir")?);
                if u_raw.length_squared() < 1e-8 || v_raw.length_squared() < 1e-8 {
                    return Err(WindError::new("invalid_banner_axes", "u_dir and v_dir must be non-zero"));
                }
                let u_dir = u_raw.normalize();
                let v_dir = v_raw.normalize();
                if u_dir.cross(v_dir).length() < 0.1 {
                    return Err(WindError::new(
                        "collinear_banner_axes",
                        "u_dir and v_dir must not be collinear",
                    ));
                }

                let width_m = req_f64(sub, "width_m", "invalid_width_m")?;
                let height_m = req_f64(sub, "height_m", "invalid_height_m")?;
                if width_m <= 0.0 || width_m > 50.0 || height_m <= 0.0 || height_m > 50.0 {
                    return Err(WindError::new("invalid_banner_size", "width_m and height_m must be in (0, 50]"));
                }
                let cols = req_usize_range(sub, "cols", 2, 32, "invalid_cols")?;
                let rows = req_usize_range(sub, "rows", 2, 32, "invalid_rows")?;
                let areal_density_kg_m2 = req_f64(sub, "areal_density_kg_m2", "invalid_areal_density")?;
                if areal_density_kg_m2 <= 0.0 || areal_density_kg_m2 > 100.0 {
                    return Err(WindError::new(
                        "invalid_areal_density",
                        "areal_density_kg_m2 must be in (0, 100]",
                    ));
                }

                let stretch_compliance = opt_f64(sub, "stretch_compliance", 1e-6)?;
                let shear_compliance = opt_f64(sub, "shear_compliance", 1e-4)?;
                let bend_compliance = opt_f64(sub, "bend_compliance", 2e-3)?;
                if stretch_compliance < 0.0 || shear_compliance < 0.0 || bend_compliance <= 0.0 {
                    return Err(WindError::new("invalid_compliance", "invalid banner compliance"));
                }
                let damping_ratio = opt_f64(sub, "damping_ratio", 0.06)?;
                if !(0.0..=2.0).contains(&damping_ratio) {
                    return Err(WindError::new("invalid_damping_ratio", "damping_ratio must be in [0, 2]"));
                }
                let drag_coeff = opt_f64(sub, "drag_coeff", 1.25)?;
                let skin_drag_coeff = opt_f64(sub, "skin_drag_coeff", 0.04)?;
                let lift_coeff = opt_f64(sub, "lift_coeff", 0.15)?;
                if drag_coeff < 0.0 || skin_drag_coeff < 0.0 || lift_coeff < 0.0 {
                    return Err(WindError::new("invalid_aero_coeff", "aero coefficients must be >= 0"));
                }
                let normal_viscous_speed_mps = match sub.get("normal_viscous_speed_mps") {
                    None | Some(Value::Null) => 0.0,
                    Some(v) => {
                        let n = v.as_f64().ok_or_else(|| {
                            WindError::new(
                                "invalid_normal_viscous_speed",
                                "normal_viscous_speed_mps must be a finite number in [0, 5]",
                            )
                        })?;
                        if !n.is_finite() || !(0.0..=5.0).contains(&n) {
                            return Err(WindError::new(
                                "invalid_normal_viscous_speed",
                                "normal_viscous_speed_mps must be in [0, 5]",
                            ));
                        }
                        n
                    }
                };

                let winding = match sub.get("winding").and_then(|v| v.as_str()).unwrap_or("ccw") {
                    "ccw" => Winding::Ccw,
                    "cw" => Winding::Cw,
                    other => {
                        return Err(WindError::new(
                            "unsupported_winding",
                            format!("Unsupported winding '{other}'; use 'ccw' or 'cw'"),
                        ))
                    }
                };

                let nx = cols + 1;
                let ny = rows + 1;
                let n_verts = nx * ny;
                let pin_mode = sub.get("pin_mode").and_then(|v| v.as_str()).unwrap_or("hoist_edge");
                let mut pinned_indices: Vec<usize> = match pin_mode {
                    "hoist_edge" => (0..ny).map(|r| r * nx).collect(),
                    "top_edge" => (0..nx).collect(),
                    "hoist_corners" => vec![0, rows * nx],
                    "custom" => {
                        let arr = sub
                            .get("pinned_indices")
                            .and_then(|v| v.as_array())
                            .ok_or_else(|| {
                                WindError::new(
                                    "invalid_pinned_indices",
                                    "custom pin_mode requires pinned_indices array",
                                )
                            })?;
                        let mut out = Vec::with_capacity(arr.len());
                        for item in arr {
                            let f = item.as_f64().ok_or_else(|| {
                                WindError::new("invalid_pinned_indices", "pinned_indices must be integers")
                            })?;
                            if !f.is_finite() || f < 0.0 || f.fract() != 0.0 || (f as usize) >= n_verts {
                                return Err(WindError::new(
                                    "invalid_pinned_indices",
                                    "pinned_indices entry out of range",
                                ));
                            }
                            out.push(f as usize);
                        }
                        out.sort_unstable();
                        out.dedup();
                        out
                    }
                    other => {
                        return Err(WindError::new(
                            "unsupported_pin_mode",
                            format!("Unsupported pin_mode '{other}'"),
                        ))
                    }
                };
                if pinned_indices.is_empty() || pinned_indices.len() >= n_verts {
                    return Err(WindError::new(
                        "invalid_pinned_indices",
                        "Banner must have at least one pinned and one free vertex",
                    ));
                }
                pinned_indices.sort_unstable();
                pinned_indices.dedup();

                total_vertices = total_vertices
                    .checked_add(n_verts)
                    .ok_or_else(|| WindError::new("work_budget_exceeded", "vertex count overflow"))?;
                // Estimate ~48 bytes/vertex/frame + ~110 bytes/col/frame + ~26 bytes/frame (sampled KE) + diagnostics
                estimated_output_bytes = estimated_output_bytes
                    .saturating_add(
                        frame_count.saturating_mul(
                            n_verts
                                .saturating_mul(48)
                                .saturating_add(nx.saturating_mul(110))
                                .saturating_add(154),
                        ),
                    )
                    .saturating_add(1024);

                parsed_subjects.push(SubjectSpec::Banner(BannerSpec {
                    id,
                    origin,
                    u_dir,
                    v_dir,
                    width_m,
                    height_m,
                    cols,
                    rows,
                    areal_density_kg_m2,
                    stretch_compliance,
                    shear_compliance,
                    bend_compliance,
                    damping_ratio,
                    drag_coeff,
                    skin_drag_coeff,
                    lift_coeff,
                    normal_viscous_speed_mps,
                    pinned_indices,
                    winding,
                }));
            }
            other => {
                return Err(WindError::new(
                    "unsupported_subject_kind",
                    format!("Unsupported subject kind '{other}'"),
                ));
            }
        }
    }

    if total_vertices > MAX_TOTAL_VERTICES {
        return Err(WindError::new(
            "vertex_limit_exceeded",
            format!("Total vertices {total_vertices} exceeds max {MAX_TOTAL_VERTICES}"),
        ));
    }
    let aggregate_work = total_vertices.saturating_mul(substeps_total);
    if aggregate_work > MAX_AGGREGATE_WORK {
        return Err(WindError::new(
            "work_budget_exceeded",
            format!("Aggregate work {aggregate_work} exceeds max {MAX_AGGREGATE_WORK}"),
        ));
    }
    if estimated_output_bytes > MAX_OUTPUT_BYTES {
        return Err(WindError::new(
            "output_budget_exceeded",
            format!("Estimated output {estimated_output_bytes} bytes exceeds 16 MiB cap"),
        ));
    }

    let mut subject_outputs = Vec::with_capacity(parsed_subjects.len());
    for sub in &parsed_subjects {
        let out = match sub {
            SubjectSpec::Stem(s) => solve_stem(
                s,
                &wind,
                gravity,
                dt_s,
                sample_hz,
                frame_count,
                substeps_per_sample,
                units,
                up_axis,
            )?,
            SubjectSpec::Banner(b) => solve_banner(
                b,
                &wind,
                gravity,
                dt_s,
                sample_hz,
                frame_count,
                substeps_per_sample,
                units,
                up_axis,
            )?,
        };
        subject_outputs.push(out);
    }

    Ok(json!({
        "schema": WIND_SOLVE_SCHEMA,
        "status": "ok",
        "units": units.as_str(),
        "up_axis": up_axis.as_str(),
        "duration_s": duration_s,
        "dt_s": dt_s,
        "sample_hz": sample_hz,
        "frame_count": frame_count,
        "substeps_total": substeps_total,
        "subjects": subject_outputs,
    }))
}

/// Native Rust API: returns `Ok(json)` (`status == "ok"`) or `Err(message)`.
pub fn solve_wind(data: &[u8]) -> Result<Value, String> {
    solve_wind_inner(data).map_err(|e| format!("{}: {}", e.code, e.message))
}

/// WASM `op = 3` helper: always returns structured JSON (`status: "ok"` or `status: "error"`)
/// alongside an optional error string for `LAST_ERROR`, and enforces the 16 MiB serialized cap.
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn solve_wind_wasm_json(data: &[u8]) -> (String, Option<String>) {
    match solve_wind_inner(data) {
        Ok(val) => {
            let text = val.to_string();
            if text.len() > MAX_OUTPUT_BYTES {
                let err = WindError::new(
                    "output_budget_exceeded",
                    format!("Serialized output {} bytes exceeds 16 MiB cap", text.len()),
                );
                let msg = format!("{}: {}", err.code, err.message);
                (err.to_json().to_string(), Some(msg))
            } else {
                (text, None)
            }
        }
        Err(err) => {
            let msg = format!("{}: {}", err.code, err.message);
            (err.to_json().to_string(), Some(msg))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_json(req: Value) -> Value {
        solve_wind(req.to_string().as_bytes()).expect("wind solve should succeed")
    }

    fn base_stem_subject(segments: usize) -> Value {
        json!({
            "id": "meadow_stem",
            "kind": "anchored_stem",
            "root_pos": [0.0, 0.0, 0.0],
            "axis_dir": [0.0, 0.0, 1.0],
            "across_dir": [0.0, 1.0, 0.0],
            "length_m": 1.2,
            "segments": segments,
            "radius_base_m": 0.018,
            "radius_tip_m": 0.006,
            "mass_kg": 0.18,
            "bending_stiffness_nm2": 1.2,
            "damping_ratio": 0.08,
            "drag_coeff": 1.15,
            "skin_drag_coeff": 0.04,
            "lift_coeff": 0.18,
            "preload_mode": "natural_rest"
        })
    }

    fn base_banner_subject(cols: usize, rows: usize, winding: &str) -> Value {
        json!({
            "id": "field_banner",
            "kind": "anchored_banner",
            "origin": [1200.0, 0.0, 1600.0],
            "u_dir": [1.0, 0.0, 0.0],
            "v_dir": [0.0, 0.0, -1.0],
            "width_m": 1.0,
            "height_m": 0.6,
            "cols": cols,
            "rows": rows,
            "areal_density_kg_m2": 0.22,
            "stretch_compliance": 1e-6,
            "shear_compliance": 1e-4,
            "bend_compliance": 2e-3,
            "damping_ratio": 0.06,
            "drag_coeff": 1.25,
            "skin_drag_coeff": 0.04,
            "lift_coeff": 0.35,
            "pin_mode": "hoist_edge",
            "winding": winding
        })
    }

    fn vec3_of(v: &Value) -> V {
        let a = v.as_array().unwrap();
        V::new(
            a[0].as_f64().unwrap(),
            a[1].as_f64().unwrap(),
            a[2].as_f64().unwrap(),
        )
    }

    #[test]
    fn gate_1_calm_wind_and_natural_gravity_response() {
        let out = run_json(json!({
            "schema": WIND_REQUEST_SCHEMA,
            "units": "mm",
            "up_axis": "+Z",
            "duration_s": 2.0,
            "dt_s": 1.0 / 240.0,
            "sample_hz": 48,
            "wind": {
                "mean_mps": [0.0, 0.0, 0.0],
                "gusts_enabled": false,
                "aero_feedback_enabled": true
            },
            "subjects": [
                base_stem_subject(12),
                base_banner_subject(6, 4, "ccw")
            ]
        }));
        assert_eq!(out["frame_count"], 97); // inclusive t=0..2.0 at 48 Hz

        let stem = &out["subjects"][0];
        assert_eq!(stem["band_frames"][0]["spine"].as_array().unwrap().len(), 13);
        assert!(stem["diagnostics"]["root_max_drift_m"].as_f64().unwrap() <= 1e-12);
        assert!(stem["diagnostics"]["tip_lateral_rms_m"].as_f64().unwrap() <= 1e-6);
        assert!(stem["diagnostics"]["max_strain"].as_f64().unwrap() <= 0.02);

        let banner = &out["subjects"][1];
        assert!(banner["diagnostics"]["root_max_drift_m"].as_f64().unwrap() <= 1e-12);
        let b_strain = banner["diagnostics"]["max_strain"].as_f64().unwrap();
        let first_fly = vec3_of(&banner["vertex_frames"][0]["positions"][6]);
        let last_fly = vec3_of(&banner["vertex_frames"][96]["positions"][6]);
        assert!(b_strain <= 0.02, "Banner max_strain={b_strain:.4} > 0.02");
        assert!(
            last_fly.z < first_fly.z - 50.0,
            "Banner should sag naturally under gravity: first_fly={first_fly:?}, last_fly={last_fly:?}"
        );
    }

    #[test]
    fn gate_2_reversed_wind_symmetry() {
        // Strict equal-and-opposite reversal on unbiased symmetric geometries:
        // 1. Upright vertical stem (zero X bias)
        // 2. Vertical top-edge-pinned banner lying in Y-Z plane (normal ±X, zero X gravity bias)
        let make = |wx: f64| {
            run_json(json!({
                "schema": WIND_REQUEST_SCHEMA,
                "units": "mm",
                "up_axis": "+Z",
                "duration_s": 2.0,
                "dt_s": 1.0 / 240.0,
                "sample_hz": 48,
                "wind": {
                    "mean_mps": [wx, 0.0, 0.0],
                    "gusts_enabled": false,
                    "aero_feedback_enabled": false
                },
                "subjects": [
                    base_stem_subject(12),
                    {
                        "id": "symmetric_banner",
                        "kind": "anchored_banner",
                        "origin": [0.0, -300.0, 1600.0],
                        "u_dir": [0.0, 1.0, 0.0],
                        "v_dir": [0.0, 0.0, -1.0],
                        "width_m": 0.6,
                        "height_m": 0.8,
                        "cols": 4,
                        "rows": 6,
                        "areal_density_kg_m2": 0.22,
                        "pin_mode": "top_edge",
                        "winding": "ccw"
                    }
                ]
            }))
        };
        let pos = make(4.5);
        let neg = make(-4.5);

        // Stem strict reversal across all frames
        let s_pos = pos["subjects"][0]["tip_positions"].as_array().unwrap();
        let s_neg = neg["subjects"][0]["tip_positions"].as_array().unwrap();
        assert!(pos["subjects"][0]["diagnostics"]["tip_mean_deflection_m"].as_f64().unwrap() > 0.01);
        for (pa, pb) in s_pos.iter().zip(s_neg.iter()) {
            let va = vec3_of(pa);
            let vb = vec3_of(pb);
            assert!((va.x + vb.x).abs() <= 1e-8, "Stem X not equal-and-opposite: {} vs {}", va.x, vb.x);
            assert!((va.y - vb.y).abs() <= 1e-8, "Stem Y asymmetric: {} vs {}", va.y, vb.y);
            assert!((va.z - vb.z).abs() <= 1e-8, "Stem Z asymmetric: {} vs {}", va.z, vb.z);
        }

        // Unbiased vertical banner strict reversal across all frames (bottom-center vertex row=6, col=2 -> 32)
        let b_pos = pos["subjects"][1]["vertex_frames"].as_array().unwrap();
        let b_neg = neg["subjects"][1]["vertex_frames"].as_array().unwrap();
        assert!(pos["subjects"][1]["diagnostics"]["tip_mean_deflection_m"].as_f64().unwrap() > 0.05);
        for (fa, fb) in b_pos.iter().zip(b_neg.iter()) {
            let va = vec3_of(&fa["positions"][32]);
            let vb = vec3_of(&fb["positions"][32]);
            assert!((va.x + vb.x).abs() <= 1e-8, "Banner X not equal-and-opposite: {} vs {}", va.x, vb.x);
            assert!((va.z - vb.z).abs() <= 1e-8, "Banner Z asymmetric: {} vs {}", va.z, vb.z);
        }
    }

    #[test]
    fn gate_3_separated_constant_vs_gusts_vs_aero_feedback() {
        let run_cfg = |gusts: bool, feedback: bool| {
            run_json(json!({
                "schema": WIND_REQUEST_SCHEMA,
                "units": "mm",
                "up_axis": "+Z",
                "duration_s": 4.0,
                "dt_s": 1.0 / 240.0,
                "sample_hz": 48,
                "wind": {
                    "mean_mps": [4.5, 0.0, 0.0],
                    "seed": 42,
                    "gusts_enabled": gusts,
                    "gust_amplitude_mps": 2.2,
                    "gust_freq_hz": 0.65,
                    "turbulence_intensity": 0.25,
                    "aero_feedback_enabled": feedback
                },
                "subjects": [base_stem_subject(12), base_banner_subject(8, 5, "ccw")]
            }))
        };
        let steady = run_cfg(false, false);
        let forced = run_cfg(true, false);
        let coupled = run_cfg(true, true);

        let stem_steady_rms = steady["subjects"][0]["diagnostics"]["tip_rms_m"].as_f64().unwrap();
        let stem_forced_rms = forced["subjects"][0]["diagnostics"]["tip_rms_m"].as_f64().unwrap();
        assert!(
            stem_steady_rms < 0.01,
            "Constant-flow stem should settle cleanly: rms={stem_steady_rms}"
        );
        assert!(
            stem_forced_rms >= stem_steady_rms * 2.0 && stem_forced_rms > 0.005,
            "Forced gusts must increase unsteady RMS >= 2x: forced={stem_forced_rms}, steady={stem_steady_rms}"
        );

        let forced_ke = forced["subjects"][0]["diagnostics"]["peak_kinetic_energy_j"].as_f64().unwrap();
        let coupled_ke = coupled["subjects"][0]["diagnostics"]["peak_kinetic_energy_j"].as_f64().unwrap();
        let forced_tip = vec3_of(forced["subjects"][0]["tip_positions"].as_array().unwrap().last().unwrap());
        let coupled_tip = vec3_of(coupled["subjects"][0]["tip_positions"].as_array().unwrap().last().unwrap());
        let tip_diff_m = (forced_tip - coupled_tip).length() * 0.001;
        let ke_rel = (forced_ke - coupled_ke).abs() / forced_ke.max(1e-9);
        assert!(
            tip_diff_m > 1e-4 || ke_rel > 0.01,
            "Aero feedback must produce measurable distinct dynamics: tip_diff_m={tip_diff_m}, ke_rel={ke_rel}"
        );
    }

    #[test]
    fn gate_4_banner_winding_invariance() {
        let run_w = |w: &str| {
            run_json(json!({
                "schema": WIND_REQUEST_SCHEMA,
                "units": "m",
                "up_axis": "+Y",
                "duration_s": 2.0,
                "dt_s": 1.0 / 240.0,
                "sample_hz": 48,
                "wind": {
                    "mean_mps": [4.5, 0.2, 1.5],
                    "seed": 77,
                    "gusts_enabled": true,
                    "gust_amplitude_mps": 1.8,
                    "aero_feedback_enabled": true
                },
                "subjects": [{
                    "id": "flag",
                    "kind": "anchored_banner",
                    "origin": [0.0, 2.0, 0.0],
                    "u_dir": [1.0, 0.0, 0.0],
                    "v_dir": [0.0, -1.0, 0.0],
                    "width_m": 1.0,
                    "height_m": 0.6,
                    "cols": 8,
                    "rows": 5,
                    "areal_density_kg_m2": 0.22,
                    "pin_mode": "hoist_edge",
                    "winding": w
                }]
            }))
        };
        let ccw = run_w("ccw");
        let cw = run_w("cw");

        let f_ccw = ccw["subjects"][0]["vertex_frames"].as_array().unwrap();
        let f_cw = cw["subjects"][0]["vertex_frames"].as_array().unwrap();
        assert_eq!(f_ccw.len(), f_cw.len());
        let mut max_diff = 0.0f64;
        for (a, b) in f_ccw.iter().zip(f_cw.iter()) {
            let pa = a["positions"].as_array().unwrap();
            let pb = b["positions"].as_array().unwrap();
            for (va, vb) in pa.iter().zip(pb.iter()) {
                let d = vec3_of(va).distance(vec3_of(vb));
                if d > max_diff {
                    max_diff = d;
                }
            }
        }
        assert!(max_diff <= 1e-12, "Winding swapped vertex diff {max_diff} > 1e-12");

        let imp_ccw = vec3_of(&ccw["subjects"][0]["diagnostics"]["total_aero_impulse_ns"]);
        let imp_cw = vec3_of(&cw["subjects"][0]["diagnostics"]["total_aero_impulse_ns"]);
        assert!(
            imp_ccw.distance(imp_cw) <= 1e-12,
            "Winding swapped aero impulse diff {}",
            imp_ccw.distance(imp_cw)
        );
    }

    #[test]
    fn gate_5_doubled_resolution_convergence_stem_and_banner() {
        let run_res = |segs: usize, cols: usize, rows: usize| {
            run_json(json!({
                "schema": WIND_REQUEST_SCHEMA,
                "units": "m",
                "up_axis": "+Y",
                "duration_s": 2.5,
                "dt_s": 1.0 / 240.0,
                "sample_hz": 48,
                "wind": {
                    "mean_mps": [4.2, 0.0, 0.8],
                    "seed": 42,
                    "gusts_enabled": false,
                    "aero_feedback_enabled": true
                },
                "subjects": [
                    {
                        "id": "stem",
                        "kind": "anchored_stem",
                        "root_pos": [0.0, 0.0, 0.0],
                        "axis_dir": [0.0, 1.0, 0.0],
                        "across_dir": [0.0, 0.0, 1.0],
                        "length_m": 1.2,
                        "segments": segs,
                        "radius_base_m": 0.018,
                        "radius_tip_m": 0.006,
                        "mass_kg": 0.18,
                        "bending_stiffness_nm2": 1.2,
                        "damping_ratio": 0.08
                    },
                    {
                        "id": "banner",
                        "kind": "anchored_banner",
                        "origin": [1.0, 1.6, 0.0],
                        "u_dir": [1.0, 0.0, 0.0],
                        "v_dir": [0.0, -1.0, 0.0],
                        "width_m": 1.0,
                        "height_m": 0.6,
                        "cols": cols,
                        "rows": rows,
                        "areal_density_kg_m2": 0.22,
                        "pin_mode": "hoist_edge",
                        "winding": "ccw"
                    }
                ]
            }))
        };
        let coarse = run_res(10, 6, 4);
        let fine = run_res(20, 12, 8);

        for idx in 0..2 {
            let name = coarse["subjects"][idx]["id"].as_str().unwrap();
            let imp_c = vec3_of(&coarse["subjects"][idx]["diagnostics"]["total_aero_impulse_ns"]);
            let imp_f = vec3_of(&fine["subjects"][idx]["diagnostics"]["total_aero_impulse_ns"]);
            let imp_rel = imp_c.distance(imp_f) / imp_c.length().max(1e-9);
            let pin_c = vec3_of(&coarse["subjects"][idx]["diagnostics"]["total_pin_reaction_ns"]);
            let pin_f = vec3_of(&fine["subjects"][idx]["diagnostics"]["total_pin_reaction_ns"]);
            let pin_rel = pin_c.distance(pin_f) / pin_c.length().max(1e-9);
            let def_c = coarse["subjects"][idx]["diagnostics"]["tip_mean_deflection_m"].as_f64().unwrap();
            let def_f = fine["subjects"][idx]["diagnostics"]["tip_mean_deflection_m"].as_f64().unwrap();
            assert!(
                imp_rel <= 0.15,
                "{name} doubled-resolution aero impulse delta {imp_rel:.4} > 0.15 (imp_c={imp_c:?}, imp_f={imp_f:?}, def_c={def_c:.4}, def_f={def_f:.4})"
            );
            assert!(
                pin_rel <= 0.15,
                "{name} doubled-resolution net pin reaction delta {pin_rel:.4} > 0.15 (pin_c={pin_c:?}, pin_f={pin_f:?})"
            );

            let def_rel = (def_c - def_f).abs() / def_c.max(1e-9);
            assert!(
                def_rel <= 0.15,
                "{name} doubled-resolution tip deflection delta {def_rel:.4} > 0.15 (coarse={def_c}, fine={def_f})"
            );
            assert!(fine["subjects"][idx]["diagnostics"]["max_strain"].as_f64().unwrap() <= 0.02);
        }
    }

    #[test]
    fn gate_6_7_8_half_step_decay_and_long_window_stability() {
        let run_dt = |dt_s: f64, duration_s: f64, forcing_stop_s: Value| {
            run_json(json!({
                "schema": WIND_REQUEST_SCHEMA,
                "units": "mm",
                "up_axis": "+Z",
                "duration_s": duration_s,
                "dt_s": dt_s,
                "sample_hz": 48,
                "wind": {
                    "mean_mps": [4.5, 0.5, 0.0],
                    "seed": 42,
                    "gusts_enabled": true,
                    "gust_amplitude_mps": 1.8,
                    "gust_freq_hz": 0.65,
                    "aero_feedback_enabled": true,
                    "forcing_stop_s": forcing_stop_s
                },
                "subjects": [base_stem_subject(12), base_banner_subject(8, 5, "ccw")]
            }))
        };

        // Half-step convergence
        let dt1 = run_dt(1.0 / 240.0, 2.5, Value::Null);
        let dt2 = run_dt(1.0 / 480.0, 2.5, Value::Null);
        for (idx, field) in [(0usize, "tip_positions"), (1usize, "vertex_frames")] {
            let a1 = dt1["subjects"][idx]["diagnostics"]["max_accel_g"].as_f64().unwrap();
            let a2 = dt2["subjects"][idx]["diagnostics"]["max_accel_g"].as_f64().unwrap();
            assert!(a1 <= 25.0, "Subject {idx} dt1 max_accel_g={a1:.2} > 25.0");
            assert!(a2 <= 25.0, "Subject {idx} dt2 max_accel_g={a2:.2} > 25.0");
            if field == "tip_positions" {
                let a = dt1["subjects"][idx]["tip_positions"].as_array().unwrap();
                let b = dt2["subjects"][idx]["tip_positions"].as_array().unwrap();
                let base0 = vec3_of(&a[0]);
                let mut diff_sq = 0.0;
                let mut ref_sq = 0.0;
                let mut sa = Vec::with_capacity(a.len());
                let mut sb = Vec::with_capacity(b.len());
                for (pa, pb) in a.iter().zip(b.iter()) {
                    let va = vec3_of(pa);
                    let vb = vec3_of(pb);
                    diff_sq += va.distance_squared(vb);
                    ref_sq += va.distance_squared(base0);
                    sa.push((va - base0).x);
                    sb.push((vb - base0).x);
                }
                let rel = (diff_sq / ref_sq.max(1e-9)).sqrt();
                assert!(rel <= 0.05, "Stem half-step relative L2 error {rel:.4} > 0.05");
                let corr = pearson_corr(&sa, &sb);
                let lag_s = peak_time_lag_s(&sa, &sb, 48.0);
                assert!(corr >= 0.99, "Stem half-step phase correlation {corr:.4} < 0.99");
                assert!(lag_s <= 0.025, "Stem half-step peak phase lag {lag_s:.4}s > 0.025s");
            } else {
                let a = dt1["subjects"][idx]["vertex_frames"].as_array().unwrap();
                let b = dt2["subjects"][idx]["vertex_frames"].as_array().unwrap();
                let base_v = vec3_of(&a[0]["positions"][8]);
                let mut diff_sq = 0.0;
                let mut ref_sq = 0.0;
                let mut sa = Vec::with_capacity(a.len());
                let mut sb = Vec::with_capacity(b.len());
                for (fa, fb) in a.iter().zip(b.iter()) {
                    let pa = vec3_of(&fa["positions"][8]);
                    let pb = vec3_of(&fb["positions"][8]);
                    diff_sq += pa.distance_squared(pb);
                    ref_sq += pa.distance_squared(base_v);
                    sa.push((pa - base_v).length());
                    sb.push((pb - base_v).length());
                }
                let rel = (diff_sq / ref_sq.max(1e-9)).sqrt();
                assert!(rel <= 0.05, "Banner half-step relative L2 error {rel:.4} > 0.05");
                // Also verify lower free corner (row=5, col=8 -> 5*9 + 8 = 53) independently
                let base_lo = vec3_of(&a[0]["positions"][53]);
                let (lo_diff, lo_ref) = a.iter().zip(b.iter()).fold((0.0, 0.0), |(d, r), (fa, fb)| {
                    let pa = vec3_of(&fa["positions"][53]);
                    let pb = vec3_of(&fb["positions"][53]);
                    (d + pa.distance_squared(pb), r + pa.distance_squared(base_lo))
                });
                let rel_lo = (lo_diff / lo_ref.max(1e-9)).sqrt();
                assert!(rel_lo <= 0.05, "Banner lower-corner half-step relative L2 error {rel_lo:.4} > 0.05");
                let corr = pearson_corr(&sa, &sb);
                let lag_s = peak_time_lag_s(&sa, &sb, 48.0);
                assert!(corr >= 0.98, "Banner half-step phase correlation {corr:.4} < 0.98");
                assert!(lag_s <= 0.045, "Banner half-step peak phase lag {lag_s:.4}s > 0.045s");
            }
        }

        // Forcing stop decay
        let stopped = run_dt(1.0 / 240.0, 4.0, json!(1.5));
        for idx in 0..2 {
            let decay = stopped["subjects"][idx]["diagnostics"]["decay_ratio_after_stop"]
                .as_f64()
                .unwrap();
            assert!(decay <= 0.15, "Subject {idx} decay_ratio_after_stop={decay:.4} > 0.15");
        }

        // Long-window energy stability (6.0 s)
        let long = run_dt(1.0 / 240.0, 6.0, Value::Null);
        for idx in 0..2 {
            let growth = long["subjects"][idx]["diagnostics"]["energy_growth_ratio"]
                .as_f64()
                .unwrap();
            assert!(growth <= 1.25, "Subject {idx} energy_growth_ratio={growth:.4} > 1.25");
            assert!(long["subjects"][idx]["diagnostics"]["root_max_drift_m"].as_f64().unwrap() <= 1e-12);
            assert!(long["subjects"][idx]["diagnostics"]["max_strain"].as_f64().unwrap() <= 0.02);
        }
    }

    #[test]
    fn gate_9_frozen_unseen_construction() {
        let make_unseen = |dt_s: f64, winding: &str, duration_s: f64, forcing_stop_s: Value| {
            run_json(json!({
                "schema": WIND_REQUEST_SCHEMA,
                "units": "mm",
                "up_axis": "+Z",
                "duration_s": duration_s,
                "dt_s": dt_s,
                "sample_hz": 48,
                "wind": {
                    "mean_mps": [3.2, 2.4, 0.0],
                    "seed": 1337,
                    "gusts_enabled": true,
                    "gust_amplitude_mps": 1.6,
                    "gust_freq_hz": 0.72,
                    "turbulence_intensity": 0.18,
                    "aero_feedback_enabled": true,
                    "forcing_stop_s": forcing_stop_s
                },
                "subjects": [
                    {
                        "id": "unseen_pennant_stem",
                        "kind": "anchored_stem",
                        "root_pos": [350.0, -180.0, 0.0],
                        "axis_dir": [0.258819, 0.0, 0.965926],
                        "across_dir": [0.0, 1.0, 0.0],
                        "length_m": 0.85,
                        "segments": 14,
                        "radius_base_m": 0.012,
                        "radius_tip_m": 0.004,
                        "mass_kg": 0.095,
                        "bending_stiffness_nm2": 0.55,
                        "damping_ratio": 0.08,
                        "drag_coeff": 1.1,
                        "skin_drag_coeff": 0.04,
                        "lift_coeff": 0.15
                    },
                    {
                        "id": "unseen_valance_banner",
                        "kind": "anchored_banner",
                        "origin": [-450.0, 220.0, 2100.0],
                        "u_dir": [0.8, 0.6, 0.0],
                        "v_dir": [0.0, 0.0, -1.0],
                        "width_m": 1.35,
                        "height_m": 0.45,
                        "cols": 9,
                        "rows": 4,
                        "areal_density_kg_m2": 0.18,
                        "pin_mode": "top_edge",
                        "winding": winding
                    }
                ]
            }))
        };

        let ccw = make_unseen(1.0 / 240.0, "ccw", 4.0, Value::Null);
        let cw = make_unseen(1.0 / 240.0, "cw", 4.0, Value::Null);
        let half = make_unseen(1.0 / 480.0, "ccw", 4.0, Value::Null);
        let stopped = make_unseen(1.0 / 240.0, "ccw", 4.0, json!(1.5));

        // Calm gravity baseline for the leaned holdout (verify wind increment relative to calm baseline!)
        let calm_baseline = run_json(json!({
            "schema": WIND_REQUEST_SCHEMA,
            "units": "mm",
            "up_axis": "+Z",
            "duration_s": 4.0,
            "dt_s": 1.0 / 240.0,
            "sample_hz": 48,
            "wind": {
                "mean_mps": [0.0, 0.0, 0.0],
                "gusts_enabled": false,
                "aero_feedback_enabled": true
            },
            "subjects": [
                {
                    "id": "unseen_pennant_stem",
                    "kind": "anchored_stem",
                    "root_pos": [350.0, -180.0, 0.0],
                    "axis_dir": [0.258819, 0.0, 0.965926],
                    "across_dir": [0.0, 1.0, 0.0],
                    "length_m": 0.85,
                    "segments": 14,
                    "radius_base_m": 0.012,
                    "radius_tip_m": 0.004,
                    "mass_kg": 0.095,
                    "bending_stiffness_nm2": 0.55,
                    "damping_ratio": 0.08,
                    "drag_coeff": 1.1,
                    "skin_drag_coeff": 0.04,
                    "lift_coeff": 0.15
                },
                {
                    "id": "unseen_valance_banner",
                    "kind": "anchored_banner",
                    "origin": [-450.0, 220.0, 2100.0],
                    "u_dir": [0.8, 0.6, 0.0],
                    "v_dir": [0.0, 0.0, -1.0],
                    "width_m": 1.35,
                    "height_m": 0.45,
                    "cols": 9,
                    "rows": 4,
                    "areal_density_kg_m2": 0.18,
                    "pin_mode": "top_edge",
                    "winding": "ccw"
                }
            ]
        }));
        let calm_stem_tip = vec3_of(calm_baseline["subjects"][0]["tip_positions"].as_array().unwrap().last().unwrap());
        let wind_stem_tip = vec3_of(ccw["subjects"][0]["tip_positions"].as_array().unwrap().last().unwrap());
        let stem_wind_increment_m = calm_stem_tip.distance(wind_stem_tip) * 0.001;
        assert!(stem_wind_increment_m > 0.02, "Leaned stem must show wind increment over calm gravity baseline: {stem_wind_increment_m:.4}m");

        let calm_b44 = vec3_of(&calm_baseline["subjects"][1]["vertex_frames"][192]["positions"][44]);
        let wind_b44 = vec3_of(&ccw["subjects"][1]["vertex_frames"][192]["positions"][44]);
        let banner_wind_increment_m = calm_b44.distance(wind_b44) * 0.001;
        assert!(banner_wind_increment_m > 0.05, "Valance banner must show wind increment over calm gravity baseline: {banner_wind_increment_m:.4}m");

        for idx in 0..2 {
            let d0 = ccw["subjects"][idx]["diagnostics"]["root_max_drift_m"].as_f64().unwrap();
            let st0 = ccw["subjects"][idx]["diagnostics"]["max_strain"].as_f64().unwrap();
            let ac0 = ccw["subjects"][idx]["diagnostics"]["max_accel_g"].as_f64().unwrap();
            let eg0 = ccw["subjects"][idx]["diagnostics"]["energy_growth_ratio"].as_f64().unwrap();
            let ud = &stopped["subjects"][idx]["diagnostics"]["unforced_decay"];
            let win_dec = ud["window_ke_decay_ratio"].as_f64().unwrap();
            let mech_drop = ud["mechanical_energy_drop_j"].as_f64().unwrap();
            assert!(d0 <= 1e-12, "Unseen {idx} drift={d0}");
            assert!(st0 <= 0.02, "Unseen {idx} max_strain={st0:.4}");
            assert!(ac0 <= 25.0, "Unseen {idx} max_accel_g={ac0:.2}");
            assert!(eg0 <= 1.25, "Unseen {idx} energy_growth_ratio={eg0:.4}");
            assert_eq!(ud["status"].as_str(), Some("valid"), "Unseen {idx} unforced_decay={ud}");
            assert!(mech_drop >= 0.0, "Unseen {idx} mechanical_energy_drop_j={mech_drop}");
            assert!(win_dec <= 0.15, "Unseen {idx} window_ke_decay_ratio={win_dec:.4}");
        }

        // Unseen banner winding invariance
        let v_ccw = ccw["subjects"][1]["vertex_frames"].as_array().unwrap();
        let v_cw = cw["subjects"][1]["vertex_frames"].as_array().unwrap();
        let mut max_w_diff = 0.0f64;
        for (fa, fb) in v_ccw.iter().zip(v_cw.iter()) {
            for (pa, pb) in fa["positions"].as_array().unwrap().iter().zip(fb["positions"].as_array().unwrap().iter()) {
                max_w_diff = max_w_diff.max(vec3_of(pa).distance(vec3_of(pb)) * 0.001);
            }
        }
        assert!(max_w_diff <= 1e-12, "Unseen banner winding diff {max_w_diff}");

        // Unseen half-step convergence (both subjects)
        let s1 = ccw["subjects"][0]["tip_positions"].as_array().unwrap();
        let s2 = half["subjects"][0]["tip_positions"].as_array().unwrap();
        let s0 = vec3_of(&s1[0]);
        let (dsq, rsq) = s1.iter().zip(s2.iter()).fold((0.0, 0.0), |(d, r), (a, b)| {
            (d + vec3_of(a).distance_squared(vec3_of(b)), r + vec3_of(a).distance_squared(s0))
        });
        assert!((dsq / rsq.max(1e-9)).sqrt() <= 0.05, "Unseen stem half-step err > 5%");

        // Bottom-center free vertex on top_edge-pinned 9x4 valance: row=4, col=4 -> 4*10 + 4 = 44
        let b1 = ccw["subjects"][1]["vertex_frames"].as_array().unwrap();
        let b2 = half["subjects"][1]["vertex_frames"].as_array().unwrap();
        let b0 = vec3_of(&b1[0]["positions"][44]);
        let (bdsq, brsq) = b1.iter().zip(b2.iter()).fold((0.0, 0.0), |(d, r), (a, b)| {
            let pa = vec3_of(&a["positions"][44]);
            let pb = vec3_of(&b["positions"][44]);
            (d + pa.distance_squared(pb), r + pa.distance_squared(b0))
        });
        assert!((bdsq / brsq.max(1e-9)).sqrt() <= 0.05, "Unseen banner half-step err > 5%");
    }

    #[test]
    fn rejects_invalid_clocks_preloads_and_budget_overflows() {
        // Incompatible clock rate (1/48 not an integer multiple of 1/200)
        let bad_clock = solve_wind(
            json!({
                "schema": WIND_REQUEST_SCHEMA,
                "duration_s": 1.0,
                "dt_s": 1.0 / 200.0,
                "sample_hz": 48,
                "wind": { "mean_mps": [2.0, 0.0, 0.0] },
                "subjects": [base_stem_subject(8)]
            })
            .to_string()
            .as_bytes(),
        );
        assert!(bad_clock.unwrap_err().contains("incompatible_clock_rate"));

        // Undocumented preload_mode = observed_loaded_pose
        let mut stem = base_stem_subject(8);
        stem["preload_mode"] = json!("observed_loaded_pose");
        let bad_preload = solve_wind(
            json!({
                "schema": WIND_REQUEST_SCHEMA,
                "duration_s": 1.0,
                "dt_s": 1.0 / 240.0,
                "sample_hz": 48,
                "wind": { "mean_mps": [2.0, 0.0, 0.0] },
                "subjects": [stem]
            })
            .to_string()
            .as_bytes(),
        );
        assert!(bad_preload.unwrap_err().contains("missing_preload_evidence"));

        // Output budget > 16 MiB rejected BEFORE allocation
        let mut huge_subjects = Vec::new();
        for i in 0..8 {
            let mut b = base_banner_subject(32, 32, "ccw");
            b["id"] = json!(format!("huge_{i}"));
            huge_subjects.push(b);
        }
        let over_budget = solve_wind(
            json!({
                "schema": WIND_REQUEST_SCHEMA,
                "duration_s": 10.0,
                "dt_s": 1.0 / 240.0,
                "sample_hz": 48,
                "wind": { "mean_mps": [2.0, 0.0, 0.0] },
                "subjects": huge_subjects
            })
            .to_string()
            .as_bytes(),
        );
        let err = over_budget.unwrap_err();
        assert!(
            err.contains("vertex_limit_exceeded")
                || err.contains("work_budget_exceeded")
                || err.contains("output_budget_exceeded"),
            "Unexpected budget error: {err}"
        );
    }

    #[test]
    fn units_axis_parity_and_skin_drag_vs_lift_separation() {
        // Exact +Z (mm) <-> +Y (m) coordinate parity: [x, y, z]_Z -> [x, z, -y]_Y
        let z_mm = run_json(json!({
            "schema": WIND_REQUEST_SCHEMA,
            "units": "mm",
            "up_axis": "+Z",
            "duration_s": 1.0,
            "dt_s": 1.0 / 240.0,
            "sample_hz": 48,
            "wind": { "mean_mps": [3.5, 1.2, 0.0], "seed": 99, "gusts_enabled": true },
            "subjects": [base_stem_subject(10), base_banner_subject(6, 4, "ccw")]
        }));
        let y_m = run_json(json!({
            "schema": WIND_REQUEST_SCHEMA,
            "units": "m",
            "up_axis": "+Y",
            "duration_s": 1.0,
            "dt_s": 1.0 / 240.0,
            "sample_hz": 48,
            "wind": { "mean_mps": [3.5, 0.0, -1.2], "seed": 99, "gusts_enabled": true },
            "subjects": [
                {
                    "id": "meadow_stem",
                    "kind": "anchored_stem",
                    "root_pos": [0.0, 0.0, 0.0],
                    "axis_dir": [0.0, 1.0, 0.0],
                    "across_dir": [0.0, 0.0, -1.0],
                    "length_m": 1.2,
                    "segments": 10,
                    "radius_base_m": 0.018,
                    "radius_tip_m": 0.006,
                    "mass_kg": 0.18,
                    "bending_stiffness_nm2": 1.2,
                    "damping_ratio": 0.08,
                    "drag_coeff": 1.15,
                    "skin_drag_coeff": 0.04,
                    "lift_coeff": 0.18
                },
                {
                    "id": "field_banner",
                    "kind": "anchored_banner",
                    "origin": [1.2, 1.6, 0.0],
                    "u_dir": [1.0, 0.0, 0.0],
                    "v_dir": [0.0, -1.0, 0.0],
                    "width_m": 1.0,
                    "height_m": 0.6,
                    "cols": 6,
                    "rows": 4,
                    "areal_density_kg_m2": 0.22,
                    "stretch_compliance": 1e-6,
                    "shear_compliance": 1e-4,
                    "bend_compliance": 2e-3,
                    "damping_ratio": 0.06,
                    "drag_coeff": 1.25,
                    "skin_drag_coeff": 0.04,
                    "lift_coeff": 0.35,
                    "pin_mode": "hoist_edge",
                    "winding": "ccw"
                }
            ]
        }));
        let z_tip = vec3_of(z_mm["subjects"][0]["tip_positions"].as_array().unwrap().last().unwrap());
        let z_tip_as_y_m = V::new(z_tip.x * 0.001, z_tip.z * 0.001, -z_tip.y * 0.001);
        let y_tip = vec3_of(y_m["subjects"][0]["tip_positions"].as_array().unwrap().last().unwrap());
        assert!(z_tip_as_y_m.distance(y_tip) <= 1e-11, "Stem +Z(mm)/+Y(m) parity diff: {}", z_tip_as_y_m.distance(y_tip));

        let zb_v = vec3_of(&z_mm["subjects"][1]["vertex_frames"][48]["positions"][6]);
        let zb_as_y_m = V::new(zb_v.x * 0.001, zb_v.z * 0.001, -zb_v.y * 0.001);
        let yb_v = vec3_of(&y_m["subjects"][1]["vertex_frames"][48]["positions"][6]);
        assert!(zb_as_y_m.distance(yb_v) <= 1e-11, "Banner +Z(mm)/+Y(m) parity diff: {}", zb_as_y_m.distance(yb_v));

        // Verify along-flow skin drag and orthogonal lift are genuinely distinct physical forces
        let run_aero = |drag: f64, skin: f64, lift: f64| {
            run_json(json!({
                "schema": WIND_REQUEST_SCHEMA,
                "units": "m",
                "up_axis": "+Y",
                "duration_s": 0.25,
                "dt_s": 1.0 / 240.0,
                "sample_hz": 48,
                "gravity_mps2": [0.0, 0.0, 0.0],
                "wind": { "mean_mps": [4.0, 0.0, 0.0], "gusts_enabled": false, "aero_feedback_enabled": false },
                "subjects": [{
                    "id": "panel",
                    "kind": "anchored_banner",
                    "origin": [0.0, 0.0, 0.0],
                    "u_dir": [0.8660254037844386, 0.5, 0.0],
                    "v_dir": [0.0, 0.0, 1.0],
                    "width_m": 1.0,
                    "height_m": 0.5,
                    "cols": 4,
                    "rows": 2,
                    "areal_density_kg_m2": 0.25,
                    "drag_coeff": drag,
                    "skin_drag_coeff": skin,
                    "lift_coeff": lift,
                    "pin_mode": "hoist_edge",
                    "winding": "ccw"
                }]
            }))
        };
        let skin_only = vec3_of(&run_aero(0.0, 0.2, 0.0)["subjects"][0]["diagnostics"]["total_aero_impulse_ns"]);
        let lift_only = vec3_of(&run_aero(0.0, 0.0, 0.5)["subjects"][0]["diagnostics"]["total_aero_impulse_ns"]);
        // Skin drag must have positive +X along-flow impulse; pure lift must be predominantly orthogonal (Y) with near-zero X!
        assert!(skin_only.x > 0.01, "Skin drag must push along flow: {skin_only:?}");
        assert!(lift_only.y.abs() > 0.01, "Lift must act perpendicular to flow: {lift_only:?}");
        // Pure lift must remain orthogonal to flow
        assert!(
            lift_only.x.abs() < lift_only.y.abs() * 0.05,
            "Pure lift must remain orthogonal to flow: {lift_only:?}"
        );
    }

    fn pearson_corr(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len()) as f64;
        let ma = a.iter().sum::<f64>() / n;
        let mb = b.iter().sum::<f64>() / n;
        let mut cov = 0.0;
        let mut va = 0.0;
        let mut vb = 0.0;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let dx = x - ma;
            let dy = y - mb;
            cov += dx * dy;
            va += dx * dx;
            vb += dy * dy;
        }
        if va <= 1e-18 || vb <= 1e-18 {
            return 1.0;
        }
        cov / (va * vb).sqrt()
    }

    fn peak_time_lag_s(a: &[f64], b: &[f64], hz: f64) -> f64 {
        let idx_a = a
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0);
        let idx_b = b
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0);
        ((idx_a as isize - idx_b as isize).abs() as f64) / hz
    }

    #[test]
    fn inclined_flat_triangle_face_normal_drag_skin_and_lift_exact() {
        // Verify exact §3.4.2 aerodynamics on an inclined flat sheet (30 deg pitch in X-Y plane,
        // tangent u = [cos 30, sin 30, 0], normal n_eff = [sin 30, -cos 30, 0] for +X inflow).
        // Heavy areal density keeps deformation < 1e-6 m over a single 1/48 s interval so impulses match exact analytical values.
        let cos30 = (30.0f64.to_radians()).cos();
        let sin30 = (30.0f64.to_radians()).sin();
        let u_dir = V::new(cos30, sin30, 0.0);
        let n_eff = V::new(sin30, -cos30, 0.0); // dot([4,0,0], n_eff) = +2.0 > 0
        let area = 1.0 * 0.5;
        let rho = 1.225;
        let dur = 0.25; // past 0.08 s onset ramp; integrate exact wind envelope!

        let eval_panel = |wind_vec: [f64; 3], drag: f64, skin: f64, lift: f64| -> V {
            let out = run_json(json!({
                "schema": WIND_REQUEST_SCHEMA,
                "units": "m",
                "up_axis": "+Y",
                "duration_s": dur,
                "dt_s": 1.0 / 240.0,
                "sample_hz": 48,
                "gravity_mps2": [0.0, 0.0, 0.0],
                "wind": {
                    "mean_mps": wind_vec,
                    "air_density_kg_m3": rho,
                    "gusts_enabled": false,
                    "aero_feedback_enabled": false
                },
                "subjects": [{
                    "id": "inclined_plate",
                    "kind": "anchored_banner",
                    "origin": [0.0, 0.0, 0.0],
                    "u_dir": [cos30, sin30, 0.0],
                    "v_dir": [0.0, 0.0, 1.0],
                    "width_m": 1.0,
                    "height_m": 0.5,
                    "cols": 2,
                    "rows": 2,
                    "areal_density_kg_m2": 95.0,
                    "drag_coeff": drag,
                    "skin_drag_coeff": skin,
                    "lift_coeff": lift,
                    "pin_mode": "hoist_edge",
                    "winding": "ccw"
                }]
            }));
            vec3_of(&out["subjects"][0]["diagnostics"]["total_aero_impulse_ns"])
        };

        // 0. Exact analytical single-triangle verification (machine precision < 1e-13, zero deformation)
        let tri_a = V::ZERO;
        let tri_b = u_dir; // length 1.0 along 30 deg slope
        let tri_c = V::new(0.0, 0.0, 1.0); // area = 0.5
        let tri_area = 0.5;
        let wind_oblique = V::new(4.0, 0.0, 0.0); // vn = 2.0, vt = 4*cos30
        let t_drag = eval_triangle_aero(tri_a, tri_b, tri_c, V::ZERO, V::ZERO, V::ZERO, wind_oblique, rho, 1.2, 0.0, 0.0, false);
        let t_drag_cw = eval_triangle_aero(tri_a, tri_c, tri_b, V::ZERO, V::ZERO, V::ZERO, wind_oblique, rho, 1.2, 0.0, 0.0, false);
        assert!(t_drag.distance(t_drag_cw) <= 1e-14, "Single triangle winding mismatch");
        let expected_drag = n_eff * (0.5 * rho * tri_area * 1.2 * 2.0 * 2.0);
        assert!(t_drag.distance(expected_drag) <= 1e-13, "Exact face-normal drag mismatch: {t_drag:?} vs {expected_drag:?}");
        assert!(t_drag.dot(u_dir).abs() <= 1e-14, "Exact face-normal drag must have ZERO tangential component");

        let t_skin = eval_triangle_aero(tri_a, tri_b, tri_c, V::ZERO, V::ZERO, V::ZERO, wind_oblique, rho, 0.0, 0.2, 0.0, false);
        let vt = 4.0 * cos30;
        let expected_skin = u_dir * (0.5 * rho * tri_area * 0.2 * vt * vt);
        assert!(t_skin.distance(expected_skin) <= 1e-13, "Exact skin drag mismatch: {t_skin:?} vs {expected_skin:?}");
        assert!(t_skin.dot(n_eff).abs() <= 1e-14, "Exact skin drag must have ZERO normal component");

        let t_lift = eval_triangle_aero(tri_a, tri_b, tri_c, V::ZERO, V::ZERO, V::ZERO, wind_oblique, rho, 0.0, 0.0, 0.4, false);
        let expected_lift = V::new(0.0, -1.0, 0.0) * (0.5 * rho * tri_area * 0.4 * 16.0 * (2.0 * sin30 * cos30));
        assert!(t_lift.distance(expected_lift) <= 1e-13, "Exact orthogonal lift mismatch: {t_lift:?} vs {expected_lift:?}");
        assert!(t_lift.dot(wind_oblique).abs() <= 1e-14, "Exact lift must be strictly orthogonal to flow");

        // Pure tangential & pure normal single-triangle checks
        let t_pure_tang = V::new(4.0 * cos30, 4.0 * sin30, 0.0);
        assert!(eval_triangle_aero(tri_a, tri_b, tri_c, V::ZERO, V::ZERO, V::ZERO, t_pure_tang, rho, 1.2, 0.0, 0.4, false).length() <= 1e-14);
        let t_pure_norm = n_eff * 4.0;
        assert!(eval_triangle_aero(tri_a, tri_b, tri_c, V::ZERO, V::ZERO, V::ZERO, t_pure_norm, rho, 0.0, 0.2, 0.4, false).length() <= 1e-14);

        // 1. Integrated solve_wind oblique inflow [4,0,0] with ONLY drag_coeff=1.2 -> strictly face-normal
        let f_drag = eval_panel([4.0, 0.0, 0.0], 1.2, 0.0, 0.0);
        assert!(f_drag.length() > 0.1, "Face-normal pressure drag must be non-zero: {f_drag:?}");
        let drag_tang_frac = f_drag.dot(u_dir).abs() / f_drag.length();
        let drag_norm_align = f_drag.normalize().dot(n_eff);
        assert!(
            drag_tang_frac < 5e-4,
            "Oblique pressure drag must NOT inject tangential momentum: tang_frac={drag_tang_frac:.6}, F={f_drag:?}"
        );
        assert!(
            drag_norm_align > 0.99999,
            "Pressure drag must align strictly with face normal n_eff: align={drag_norm_align:.6}"
        );

        // 2. Oblique inflow [4,0,0] with ONLY skin_drag_coeff=0.2 -> strictly along surface tangent u_dir, ZERO normal!
        let f_skin = eval_panel([4.0, 0.0, 0.0], 0.0, 0.2, 0.0);
        assert!(f_skin.length() > 0.01, "Tangential skin drag must be non-zero: {f_skin:?}");
        let skin_norm_frac = f_skin.dot(n_eff).abs() / f_skin.length();
        let skin_tang_align = f_skin.normalize().dot(u_dir);
        assert!(skin_norm_frac < 1e-4, "Skin drag must have zero face-normal component: {skin_norm_frac:.6}");
        assert!(skin_tang_align > 0.99999, "Skin drag must align along tangential flow: {skin_tang_align:.6}");

        // 3. Oblique inflow [4,0,0] with ONLY lift_coeff=0.4 -> strictly orthogonal to flow [1,0,0]!
        let f_lift = eval_panel([4.0, 0.0, 0.0], 0.0, 0.0, 0.4);
        assert!(f_lift.length() > 0.1, "Oblique lift must be non-zero: {f_lift:?}");
        let lift_flow_frac = f_lift.dot(V::X).abs() / f_lift.length();
        assert!(lift_flow_frac < 1e-4, "Lift must be strictly orthogonal to flow: {lift_flow_frac:.6}, F={f_lift:?}");

        // 4. Pure tangential inflow along u_dir (vn == 0): pressure drag and lift vanish identically, skin drag > 0
        let tang_wind = [4.0 * cos30, 4.0 * sin30, 0.0];
        assert!(eval_panel(tang_wind, 1.2, 0.0, 0.0).length() < 1e-5, "Pure tangential flow must produce ~0 normal drag");
        assert!(eval_panel(tang_wind, 0.0, 0.0, 0.4).length() < 1e-5, "Pure tangential flow must produce ~0 lift");
        assert!(eval_panel(tang_wind, 0.0, 0.2, 0.0).length() > 0.05, "Pure tangential flow must produce skin drag");

        // 5. Pure normal inflow along n_eff (vt == 0): skin drag and lift vanish identically, normal drag > 0
        let norm_wind = [4.0 * sin30, -4.0 * cos30, 0.0];
        let f_norm = eval_panel(norm_wind, 1.2, 0.0, 0.0);
        assert!(f_norm.length() > 0.5, "Pure normal inflow must produce strong normal drag");
        assert!(eval_panel(norm_wind, 0.0, 0.2, 0.0).length() < 1e-5, "Pure normal inflow must produce ~0 skin drag");
        assert!(eval_panel(norm_wind, 0.0, 0.0, 0.4).length() < 1e-5, "Pure normal inflow must produce ~0 lift");
        let _ = (area, rho);
    }

    #[test]
    fn gate_10_fresh_untouched_holdout() {
        // Fresh second holdout added AFTER solver code was finalized (never used to tune any parameter):
        // 1. Tall 10-deg Y-leaned reed (1.65 m, 16 segs)
        // 2. Narrow hoist-corners-pinned rotated streamer (1.20 x 0.35 m, 10x3)
        let make_fresh = |dt_s: f64, winding: &str, wind_mps: [f64; 3], gusts: bool, forcing_stop_s: Value| {
            run_json(json!({
                "schema": WIND_REQUEST_SCHEMA,
                "units": "mm",
                "up_axis": "+Z",
                "duration_s": 4.0,
                "dt_s": dt_s,
                "sample_hz": 48,
                "wind": {
                    "mean_mps": wind_mps,
                    "seed": 2026,
                    "gusts_enabled": gusts,
                    "gust_amplitude_mps": 1.4,
                    "gust_freq_hz": 0.58,
                    "turbulence_intensity": 0.16,
                    "aero_feedback_enabled": true,
                    "forcing_stop_s": forcing_stop_s
                },
                "subjects": [
                    {
                        "id": "fresh_tall_reed",
                        "kind": "anchored_stem",
                        "root_pos": [-600.0, 400.0, 0.0],
                        "axis_dir": [0.0, 0.173648, 0.984808],
                        "across_dir": [1.0, 0.0, 0.0],
                        "length_m": 1.65,
                        "segments": 16,
                        "radius_base_m": 0.022,
                        "radius_tip_m": 0.007,
                        "mass_kg": 0.31,
                        "bending_stiffness_nm2": 2.8,
                        "damping_ratio": 0.08,
                        "drag_coeff": 1.15,
                        "skin_drag_coeff": 0.04,
                        "lift_coeff": 0.15
                    },
                    {
                        "id": "fresh_corner_streamer",
                        "kind": "anchored_banner",
                        "origin": [500.0, -300.0, 1800.0],
                        "u_dir": [0.6, -0.8, 0.0],
                        "v_dir": [0.0, 0.0, -1.0],
                        "width_m": 1.20,
                        "height_m": 0.35,
                        "cols": 10,
                        "rows": 3,
                        "areal_density_kg_m2": 0.16,
                        "pin_mode": "hoist_corners",
                        "winding": winding
                    }
                ]
            }))
        };

        let calm = make_fresh(1.0 / 240.0, "ccw", [0.0, 0.0, 0.0], false, Value::Null);
        let ccw = make_fresh(1.0 / 240.0, "ccw", [2.8, -3.1, 0.0], true, Value::Null);
        let cw = make_fresh(1.0 / 240.0, "cw", [2.8, -3.1, 0.0], true, Value::Null);
        let half = make_fresh(1.0 / 480.0, "ccw", [2.8, -3.1, 0.0], true, Value::Null);
        let stopped = make_fresh(1.0 / 240.0, "ccw", [2.8, -3.1, 0.0], true, json!(1.5));

        for idx in 0..2 {
            assert!(ccw["subjects"][idx]["diagnostics"]["root_max_drift_m"].as_f64().unwrap() <= 1e-12);
            assert!(ccw["subjects"][idx]["diagnostics"]["max_strain"].as_f64().unwrap() <= 0.02);
            assert!(ccw["subjects"][idx]["diagnostics"]["max_accel_g"].as_f64().unwrap() <= 25.0);
            assert!(ccw["subjects"][idx]["diagnostics"]["energy_growth_ratio"].as_f64().unwrap() <= 1.25);
            assert!(stopped["subjects"][idx]["diagnostics"]["decay_ratio_after_stop"].as_f64().unwrap() <= 0.15);
        }

        // Calm baseline wind increments
        let s_calm = vec3_of(calm["subjects"][0]["tip_positions"].as_array().unwrap().last().unwrap());
        let s_wind = vec3_of(ccw["subjects"][0]["tip_positions"].as_array().unwrap().last().unwrap());
        assert!(s_calm.distance(s_wind) * 0.001 > 0.03, "Fresh reed wind increment too small");

        // Mid-fly vertex on 10x3 streamer: row=1, col=10 -> 1*11 + 10 = 21
        let b_calm = vec3_of(&calm["subjects"][1]["vertex_frames"][192]["positions"][21]);
        let b_wind = vec3_of(&ccw["subjects"][1]["vertex_frames"][192]["positions"][21]);
        assert!(b_calm.distance(b_wind) * 0.001 > 0.10, "Fresh streamer wind increment too small");

        // Swapped winding parity
        let vc = ccw["subjects"][1]["vertex_frames"].as_array().unwrap();
        let vw = cw["subjects"][1]["vertex_frames"].as_array().unwrap();
        let mut max_w = 0.0f64;
        for (a, b) in vc.iter().zip(vw.iter()) {
            for (pa, pb) in a["positions"].as_array().unwrap().iter().zip(b["positions"].as_array().unwrap().iter()) {
                max_w = max_w.max(vec3_of(pa).distance(vec3_of(pb)) * 0.001);
            }
        }
        assert!(max_w <= 1e-12, "Fresh streamer winding diff {max_w}");

        // Half-step L2 & phase convergence (stem + streamer mid-fly AND both free corners 10 & 43!)
        let s1 = ccw["subjects"][0]["tip_positions"].as_array().unwrap();
        let s2 = half["subjects"][0]["tip_positions"].as_array().unwrap();
        let s0 = vec3_of(&s1[0]);
        let (dsq, rsq) = s1.iter().zip(s2.iter()).fold((0.0, 0.0), |(d, r), (a, b)| {
            (d + vec3_of(a).distance_squared(vec3_of(b)), r + vec3_of(a).distance_squared(s0))
        });
        assert!((dsq / rsq.max(1e-9)).sqrt() <= 0.05, "Fresh reed half-step L2 > 5%");

        let b1 = ccw["subjects"][1]["vertex_frames"].as_array().unwrap();
        let b2 = half["subjects"][1]["vertex_frames"].as_array().unwrap();
        for &(v_idx, v_label) in &[(10usize, "top_corner"), (21usize, "mid_fly"), (43usize, "bottom_corner")] {
            let b0 = vec3_of(&b1[0]["positions"][v_idx]);
            let (bdsq, brsq) = b1.iter().zip(b2.iter()).fold((0.0, 0.0), |(d, r), (a, b)| {
                let pa = vec3_of(&a["positions"][v_idx]);
                let pb = vec3_of(&b["positions"][v_idx]);
                (d + pa.distance_squared(pb), r + pa.distance_squared(b0))
            });
            let b_rel = (bdsq / brsq.max(1e-9)).sqrt();
            let sa: Vec<f64> = b1.iter().map(|f| (vec3_of(&f["positions"][v_idx]) - b0).length()).collect();
            let sb: Vec<f64> = b2.iter().map(|f| (vec3_of(&f["positions"][v_idx]) - b0).length()).collect();
            let b_corr = pearson_corr(&sa, &sb);
            assert!(
                b_rel <= 0.05,
                "Fresh streamer {v_label} (v{v_idx}) half-step L2 {b_rel:.4} > 0.05"
            );
            assert!(
                b_corr >= 0.99,
                "Fresh streamer {v_label} (v{v_idx}) half-step phase correlation {b_corr:.4} < 0.99"
            );
        }
    }

    #[test]
    fn strict_multi_frequency_stop_consistency_and_mesh_wind_increment() {
        // Exact Rust mirror of strict-wind.mjs + step-resolution.json checks across
        // standard, valance, and streamer at 240/480/960/1920 Hz and exact stop-time ratio.
        let rel_l2_banner = |a: &Value, b: &Value, sub_idx: usize, v_idx: usize| -> f64 {
            let fa = a["subjects"][sub_idx]["vertex_frames"].as_array().unwrap();
            let fb = b["subjects"][sub_idx]["vertex_frames"].as_array().unwrap();
            let p0 = vec3_of(&fa[0]["positions"][v_idx]);
            let (ds, rs) = fa.iter().zip(fb.iter()).fold((0.0, 0.0), |(d, r), (x, y)| {
                let px = vec3_of(&x["positions"][v_idx]);
                let py = vec3_of(&y["positions"][v_idx]);
                (d + px.distance_squared(py), r + px.distance_squared(p0))
            });
            (ds / rs.max(1e-9)).sqrt()
        };
        let rel_l2_stem = |a: &Value, b: &Value, sub_idx: usize| -> f64 {
            let fa = a["subjects"][sub_idx]["tip_positions"].as_array().unwrap();
            let fb = b["subjects"][sub_idx]["tip_positions"].as_array().unwrap();
            let p0 = vec3_of(&fa[0]);
            let (ds, rs) = fa.iter().zip(fb.iter()).fold((0.0, 0.0), |(d, r), (x, y)| {
                let px = vec3_of(x);
                let py = vec3_of(y);
                (d + px.distance_squared(py), r + px.distance_squared(p0))
            });
            (ds / rs.max(1e-9)).sqrt()
        };

        let cases: Vec<(&str, f64, Value, Vec<(usize, &str)>)> = vec![
            (
                "standard",
                2.5,
                json!({
                    "wind": { "mean_mps": [4.5, 0.5, 0.0], "seed": 42, "gusts_enabled": true, "gust_amplitude_mps": 1.8, "gust_freq_hz": 0.65, "turbulence_intensity": 0.15, "aero_feedback_enabled": true },
                    "subjects": [base_stem_subject(12), base_banner_subject(8, 5, "ccw")]
                }),
                vec![(8, "upper_corner"), (53, "lower_corner")],
            ),
            (
                "valance",
                4.0,
                json!({
                    "wind": { "mean_mps": [3.2, 2.4, 0.0], "seed": 1337, "gusts_enabled": true, "gust_amplitude_mps": 1.6, "gust_freq_hz": 0.72, "turbulence_intensity": 0.18, "aero_feedback_enabled": true },
                    "subjects": [
                        { "id": "unseen_pennant_stem", "kind": "anchored_stem", "root_pos": [350.0, -180.0, 0.0], "axis_dir": [0.258819, 0.0, 0.965926], "across_dir": [0.0, 1.0, 0.0], "length_m": 0.85, "segments": 14, "radius_base_m": 0.012, "radius_tip_m": 0.004, "mass_kg": 0.095, "bending_stiffness_nm2": 0.55, "damping_ratio": 0.08, "drag_coeff": 1.1, "skin_drag_coeff": 0.04, "lift_coeff": 0.15 },
                        { "id": "unseen_valance_banner", "kind": "anchored_banner", "origin": [-450.0, 220.0, 2100.0], "u_dir": [0.8, 0.6, 0.0], "v_dir": [0.0, 0.0, -1.0], "width_m": 1.35, "height_m": 0.45, "cols": 9, "rows": 4, "areal_density_kg_m2": 0.18, "pin_mode": "top_edge", "winding": "ccw" }
                    ]
                }),
                vec![(40, "left_corner"), (44, "bottom_mid"), (49, "right_corner")],
            ),
            (
                "streamer",
                4.0,
                json!({
                    "wind": { "mean_mps": [2.8, -3.1, 0.0], "seed": 2026, "gusts_enabled": true, "gust_amplitude_mps": 1.4, "gust_freq_hz": 0.58, "turbulence_intensity": 0.16, "aero_feedback_enabled": true },
                    "subjects": [
                        { "id": "fresh_tall_reed", "kind": "anchored_stem", "root_pos": [-600.0, 400.0, 0.0], "axis_dir": [0.0, 0.173648, 0.984808], "across_dir": [1.0, 0.0, 0.0], "length_m": 1.65, "segments": 16, "radius_base_m": 0.022, "radius_tip_m": 0.007, "mass_kg": 0.31, "bending_stiffness_nm2": 2.8, "damping_ratio": 0.08, "drag_coeff": 1.15, "skin_drag_coeff": 0.04, "lift_coeff": 0.15 },
                        { "id": "fresh_corner_streamer", "kind": "anchored_banner", "origin": [500.0, -300.0, 1800.0], "u_dir": [0.6, -0.8, 0.0], "v_dir": [0.0, 0.0, -1.0], "width_m": 1.20, "height_m": 0.35, "cols": 10, "rows": 3, "areal_density_kg_m2": 0.16, "pin_mode": "hoist_corners", "winding": "ccw" }
                    ]
                }),
                vec![(10, "top_corner"), (21, "mid_fly"), (43, "bottom_corner")],
            ),
        ];

        for (name, conv_dur, spec, verts) in cases {
            let run_case = |dur: f64, stop_s: Value, hz: f64| {
                let mut w = spec["wind"].clone();
                w["forcing_stop_s"] = stop_s;
                run_json(json!({
                    "schema": WIND_REQUEST_SCHEMA,
                    "units": "mm",
                    "up_axis": "+Z",
                    "duration_s": dur,
                    "dt_s": 1.0 / hz,
                    "sample_hz": 48,
                    "wind": w,
                    "subjects": spec["subjects"]
                }))
            };

            // 1. Exact stop-time consistency: run(4.0, 1.5) vs run(1.5, 1.5)
            let end_run = run_case(4.0, json!(1.5), 240.0);
            let stop_run = run_case(1.5, json!(1.5), 240.0);
            for sub_idx in 0..2 {
                let sid = end_run["subjects"][sub_idx]["id"].as_str().unwrap();
                if sub_idx == 0 {
                    let a = stop_run["subjects"][0]["tip_positions"].as_array().unwrap();
                    let b = end_run["subjects"][0]["tip_positions"].as_array().unwrap();
                    assert_eq!(&a[..], &b[..73], "{name}/{sid} prefix mismatch through 1.5s");
                } else {
                    let a = stop_run["subjects"][1]["vertex_frames"].as_array().unwrap();
                    let b = end_run["subjects"][1]["vertex_frames"].as_array().unwrap();
                    assert_eq!(&a[..], &b[..73], "{name}/{sid} prefix mismatch through 1.5s");
                }
                let exact_decay = end_run["subjects"][sub_idx]["diagnostics"]["final_kinetic_energy_j"].as_f64().unwrap()
                    / stop_run["subjects"][sub_idx]["diagnostics"]["final_kinetic_energy_j"].as_f64().unwrap();
                let solver_decay = end_run["subjects"][sub_idx]["diagnostics"]["decay_ratio_after_stop"].as_f64().unwrap();
                assert!(
                    (exact_decay - solver_decay).abs() < 1e-8,
                    "{name}/{sid} exactDecay={exact_decay} vs solverDecay={solver_decay}"
                );
                // Rev 3 uniform post-fade unforced decay check (indices 75..=98 vs 169..=192 at 1.5/4.0s, 48Hz)
                let ud = &end_run["subjects"][sub_idx]["diagnostics"]["unforced_decay"];
                assert_eq!(ud["status"].as_str(), Some("valid"), "{name}/{sid} unforced_decay={ud}");
                assert_eq!(ud["init_window"]["start_index"].as_u64(), Some(75));
                assert_eq!(ud["init_window"]["end_index"].as_u64(), Some(98));
                assert_eq!(ud["init_window"]["count"].as_u64(), Some(24));
                assert_eq!(ud["final_window"]["start_index"].as_u64(), Some(169));
                assert_eq!(ud["final_window"]["end_index"].as_u64(), Some(192));
                assert_eq!(ud["final_window"]["count"].as_u64(), Some(24));
                // Independently verify window means from sampled_kinetic_energy_j
                let ske = end_run["subjects"][sub_idx]["diagnostics"]["sampled_kinetic_energy_j"]
                    .as_array()
                    .unwrap();
                assert_eq!(ske.len(), 193);
                let ind_init: f64 = ske[75..=98].iter().map(|v| v.as_f64().unwrap()).sum::<f64>() / 24.0;
                let ind_final: f64 = ske[169..=192].iter().map(|v| v.as_f64().unwrap()).sum::<f64>() / 24.0;
                let win_ratio = ud["window_ke_decay_ratio"].as_f64().unwrap();
                assert!((ind_init - ud["init_window"]["mean_ke_j"].as_f64().unwrap()).abs() < 1e-12);
                assert!((ind_final - ud["final_window"]["mean_ke_j"].as_f64().unwrap()).abs() < 1e-12);
                assert!((ind_final / ind_init - win_ratio).abs() < 1e-12);
                let mech_drop = ud["mechanical_energy_drop_j"].as_f64().unwrap();
                let unforced_res = ud["unforced_signed_balance_residual_j"].as_f64().unwrap();
                let unforced_upper = 2.5e-3 * mech_drop.abs().max(1e-3);
                assert!(mech_drop >= 0.0, "{name}/{sid} mech_drop={mech_drop} < 0");
                assert!(win_ratio <= 0.15, "{name}/{sid} window_ke_decay_ratio={win_ratio:.5} > 0.15");
                assert!(
                    unforced_res <= unforced_upper,
                    "{name}/{sid} unforced_res={unforced_res:.4e} > {unforced_upper:.4e}"
                );
                // Full-run First-Law passivity on the stop run (starts from rest => strictly <= 1e-4 * max(pos_w, 1e-3))
                audit_first_law_passivity(&end_run["subjects"][sub_idx]["diagnostics"]["energy_budget"])
                    .unwrap_or_else(|e| panic!("{name}/{sid} stop run passivity: {e}"));
                eprintln!(
                    "STRICT_DECAY {name}/{sid}: win_ratio={win_ratio:.6} mech_drop={mech_drop:.5e} unforced_res={unforced_res:.3e} | legacy_exact={exact_decay:.6} legacy_solver={solver_decay:.6}"
                );
            }

            // 2. Multi-frequency convergence ladder: 240/480 -> 480/960 -> 960/1920 Hz
            let r240 = run_case(conv_dur, Value::Null, 240.0);
            let r480 = run_case(conv_dur, Value::Null, 480.0);
            let r960 = run_case(conv_dur, Value::Null, 960.0);
            let r1920 = run_case(conv_dur, Value::Null, 1920.0);
            for (hz_lbl, r) in [("240", &r240), ("480", &r480), ("960", &r960), ("1920", &r1920)] {
                for sub_idx in 0..2 {
                    let d = &r["subjects"][sub_idx]["diagnostics"];
                    let sid = r["subjects"][sub_idx]["id"].as_str().unwrap();
                    let acc = d["max_accel_g"].as_f64().unwrap();
                    let strain = d["max_strain"].as_f64().unwrap();
                    let res = d["energy_budget"]["signed_balance_residual_j"].as_f64().unwrap();
                    assert!(acc <= 25.0, "{name}/{sid} {hz_lbl}Hz max_accel_g={acc:.2} > 25.0");
                    assert!(strain <= 0.02, "{name}/{sid} {hz_lbl}Hz max_strain={strain:.5} > 0.02");
                    audit_first_law_passivity(&d["energy_budget"])
                        .unwrap_or_else(|e| panic!("{name}/{sid} {hz_lbl}Hz: {e}"));
                    if hz_lbl == "1920" {
                        eprintln!("STRICT_1920 {name}/{sid}: acc={acc:.2} strain={strain:.5} res={res:.3e}");
                    }
                }
            }

            let s_l2 = [
                rel_l2_stem(&r240, &r480, 0),
                rel_l2_stem(&r480, &r960, 0),
                rel_l2_stem(&r960, &r1920, 0),
            ];
            eprintln!("STRICT_L2 {name}/stem: 240/480={:.5} 480/960={:.5} 960/1920={:.5}", s_l2[0], s_l2[1], s_l2[2]);
            assert!(s_l2[0] <= 0.05 && s_l2[1] < s_l2[0] && s_l2[2] < s_l2[1]);

            for (v_idx, v_lbl) in verts {
                let b_l2 = [
                    rel_l2_banner(&r240, &r480, 1, v_idx),
                    rel_l2_banner(&r480, &r960, 1, v_idx),
                    rel_l2_banner(&r960, &r1920, 1, v_idx),
                ];
                eprintln!(
                    "STRICT_L2 {name}/banner_{v_lbl}(v{v_idx}): 240/480={:.5} 480/960={:.5} 960/1920={:.5}",
                    b_l2[0], b_l2[1], b_l2[2]
                );
                assert!(
                    b_l2[0] <= 0.05 && b_l2[1] < b_l2[0] && b_l2[2] < b_l2[1],
                    "{name}/banner_{v_lbl} failed monotonic convergence: {b_l2:?}"
                );
            }
        }

        // 3. Supplemental mesh refinement check: calm-subtracted wind-only free-edge increment (6x4 vs 12x8)
        let run_mesh = |cols: usize, rows: usize, wind_mps: [f64; 3], gusts: bool| {
            run_json(json!({
                "schema": WIND_REQUEST_SCHEMA,
                "units": "mm",
                "up_axis": "+Z",
                "duration_s": 2.5,
                "dt_s": 1.0 / 240.0,
                "sample_hz": 48,
                "wind": { "mean_mps": wind_mps, "seed": 42, "gusts_enabled": gusts, "gust_amplitude_mps": 1.8, "gust_freq_hz": 0.65, "aero_feedback_enabled": true },
                "subjects": [base_banner_subject(cols, rows, "ccw")]
            }))
        };
        let free_edge_mean_wind_inc = |wind_r: &Value, calm_r: &Value, cols: usize, rows: usize| -> f64 {
            let nx = cols + 1;
            let fw = wind_r["subjects"][0]["vertex_frames"].as_array().unwrap();
            let fc = calm_r["subjects"][0]["vertex_frames"].as_array().unwrap();
            let half = fw.len() / 2;
            let mut sum = 0.0;
            let mut cnt = 0.0;
            for (a, b) in fw[half..].iter().zip(fc[half..].iter()) {
                let mut edge_w = V::ZERO;
                let mut edge_c = V::ZERO;
                for r in 0..=rows {
                    let vi = r * nx + cols;
                    edge_w += vec3_of(&a["positions"][vi]);
                    edge_c += vec3_of(&b["positions"][vi]);
                }
                edge_w /= (rows + 1) as f64;
                edge_c /= (rows + 1) as f64;
                sum += edge_w.distance(edge_c);
                cnt += 1.0;
            }
            sum / cnt
        };
        let c_wind = run_mesh(6, 4, [4.5, 0.5, 0.0], true);
        let c_calm = run_mesh(6, 4, [0.0, 0.0, 0.0], false);
        let f_wind = run_mesh(12, 8, [4.5, 0.5, 0.0], true);
        let f_calm = run_mesh(12, 8, [0.0, 0.0, 0.0], false);
        let inc_c = free_edge_mean_wind_inc(&c_wind, &c_calm, 6, 4);
        let inc_f = free_edge_mean_wind_inc(&f_wind, &f_calm, 12, 8);
        let inc_rel = (inc_c - inc_f).abs() / inc_c.max(1e-9);
        let imp_c = vec3_of(&c_wind["subjects"][0]["diagnostics"]["total_aero_impulse_ns"]);
        let imp_f = vec3_of(&f_wind["subjects"][0]["diagnostics"]["total_aero_impulse_ns"]);
        let imp_rel = imp_c.distance(imp_f) / imp_c.length().max(1e-9);
        let pin_c = vec3_of(&c_wind["subjects"][0]["diagnostics"]["total_pin_reaction_ns"]);
        let pin_f = vec3_of(&f_wind["subjects"][0]["diagnostics"]["total_pin_reaction_ns"]);
        let pin_rel = pin_c.distance(pin_f) / pin_c.length().max(1e-9);
        eprintln!("MESH_REFINE 6x4 vs 12x8: aero_rel={imp_rel:.5} pin_rel={pin_rel:.5} wind_inc_rel={inc_rel:.5} (coarse={inc_c:.2}mm fine={inc_f:.2}mm)");
        assert!(imp_rel <= 0.15 && pin_rel <= 0.15 && inc_rel <= 0.15, "Mesh refinement failed: aero={imp_rel:.4} pin={pin_rel:.4} inc={inc_rel:.4}");
    }

    #[test]
    fn gate_11_independent_new_holdout() {
        // Materially different construction authored AFTER the coupled BDF2 Newton cloth solver
        // was completely frozen (never tuned against):
        //   - +Y-up in metres (not +Z/mm)
        //   - 3D tilted tapered mast + tilted asymmetric 3-point custom-pinned sail (7x4, pins [0, 3, 32])
        //   - Oblique diagonal wind with vertical shear component and higher gust frequency
        let make_holdout = |dur: f64, dt_s: f64, winding: &str, wind_mps: [f64; 3], gusts: bool, stop_s: Value| {
            run_json(json!({
                "schema": WIND_REQUEST_SCHEMA,
                "units": "m",
                "up_axis": "+Y",
                "duration_s": dur,
                "dt_s": dt_s,
                "sample_hz": 48,
                "wind": {
                    "mean_mps": wind_mps,
                    "air_density_kg_m3": 1.18,
                    "seed": 7919,
                    "gusts_enabled": gusts,
                    "gust_amplitude_mps": 1.9,
                    "gust_freq_hz": 0.81,
                    "spatial_scale_m": 2.1,
                    "turbulence_intensity": 0.20,
                    "aero_feedback_enabled": true,
                    "forcing_stop_s": stop_s
                },
                "subjects": [
                    {
                        "id": "holdout_tilted_mast",
                        "kind": "anchored_stem",
                        "root_pos": [-0.8, 0.25, 0.6],
                        "axis_dir": [-0.20, 0.95, 0.24],
                        "across_dir": [0.0, 0.0, 1.0],
                        "length_m": 1.35,
                        "segments": 15,
                        "radius_base_m": 0.016,
                        "radius_tip_m": 0.005,
                        "mass_kg": 0.22,
                        "bending_stiffness_nm2": 1.65,
                        "damping_ratio": 0.07,
                        "drag_coeff": 1.20,
                        "skin_drag_coeff": 0.045,
                        "lift_coeff": 0.20
                    },
                    {
                        "id": "holdout_custom_sail",
                        "kind": "anchored_banner",
                        "origin": [0.45, 2.10, -0.35],
                        "u_dir": [0.7071067811865475, 0.0, 0.7071067811865475],
                        "v_dir": [0.1830127018922193, -0.9659258262890683, -0.1830127018922193],
                        "width_m": 0.95,
                        "height_m": 0.70,
                        "cols": 7,
                        "rows": 4,
                        "areal_density_kg_m2": 0.24,
                        "stretch_compliance": 2e-6,
                        "shear_compliance": 8e-5,
                        "bend_compliance": 1.5e-3,
                        "damping_ratio": 0.065,
                        "drag_coeff": 1.30,
                        "skin_drag_coeff": 0.05,
                        "lift_coeff": 0.28,
                        "pin_mode": "custom",
                        "pinned_indices": [0, 3, 32],
                        "winding": winding
                    }
                ]
            }))
        };

        let wind_vec = [-3.6, 0.35, 2.9];
        let calm = make_holdout(4.0, 1.0 / 240.0, "ccw", [0.0, 0.0, 0.0], false, Value::Null);
        let r240 = make_holdout(4.0, 1.0 / 240.0, "ccw", wind_vec, true, Value::Null);
        let r240_cw = make_holdout(4.0, 1.0 / 240.0, "cw", wind_vec, true, Value::Null);
        let r480 = make_holdout(4.0, 1.0 / 480.0, "ccw", wind_vec, true, Value::Null);
        let r960 = make_holdout(4.0, 1.0 / 960.0, "ccw", wind_vec, true, Value::Null);
        let r1920 = make_holdout(4.0, 1.0 / 1920.0, "ccw", wind_vec, true, Value::Null);
        let end_stop = make_holdout(4.0, 1.0 / 240.0, "ccw", wind_vec, true, json!(1.5));
        let at_stop = make_holdout(1.5, 1.0 / 240.0, "ccw", wind_vec, true, json!(1.5));
        let long6 = make_holdout(6.0, 1.0 / 240.0, "ccw", wind_vec, true, Value::Null);
        let long12 = make_holdout(12.0, 1.0 / 240.0, "ccw", wind_vec, true, Value::Null);

        // 1. Core invariants + exact stop-time consistency (long-window stability tested on 6.0 s per §4)
        for idx in 0..2 {
            let sid = r240["subjects"][idx]["id"].as_str().unwrap();
            let d = &r240["subjects"][idx]["diagnostics"];
            let drift = d["root_max_drift_m"].as_f64().unwrap();
            let strain = d["max_strain"].as_f64().unwrap();
            let acc = d["max_accel_g"].as_f64().unwrap();
            let eg4 = d["energy_growth_ratio"].as_f64().unwrap();
            let eg6 = long6["subjects"][idx]["diagnostics"]["energy_growth_ratio"].as_f64().unwrap();
            let eg12 = long12["subjects"][idx]["diagnostics"]["energy_growth_ratio"].as_f64().unwrap();
            let pk6 = long6["subjects"][idx]["diagnostics"]["peak_kinetic_energy_j"].as_f64().unwrap();
            let pk12 = long12["subjects"][idx]["diagnostics"]["peak_kinetic_energy_j"].as_f64().unwrap();
            let exact_decay = end_stop["subjects"][idx]["diagnostics"]["final_kinetic_energy_j"].as_f64().unwrap()
                / at_stop["subjects"][idx]["diagnostics"]["final_kinetic_energy_j"].as_f64().unwrap();
            let solver_decay = end_stop["subjects"][idx]["diagnostics"]["decay_ratio_after_stop"].as_f64().unwrap();
            let ud = &end_stop["subjects"][idx]["diagnostics"]["unforced_decay"];
            let win_ratio = ud["window_ke_decay_ratio"].as_f64().unwrap();
            let mech_drop = ud["mechanical_energy_drop_j"].as_f64().unwrap();
            let unforced_res = ud["unforced_signed_balance_residual_j"].as_f64().unwrap();
            eprintln!("GATE11_STATS {sid}: drift={drift} strain={strain:.5} acc={acc:.2} eg4={eg4:.4} eg6={eg6:.4} eg12={eg12:.4} pk6={pk6:.4} pk12={pk12:.4} winDecay={win_ratio:.6} mechDrop={mech_drop:.4e} unforcedRes={unforced_res:.3e} | legacyExact={exact_decay:.6} legacySolver={solver_decay:.6}");
            assert!(drift <= 1e-12, "{sid} drift={drift}");
            assert!(strain <= 0.02, "{sid} strain={strain:.5}");
            assert!(acc <= 25.0, "{sid} acc={acc:.2}");
            for (hz_lbl, rr) in [("480", &r480), ("960", &r960), ("1920", &r1920)] {
                let d_hz = &rr["subjects"][idx]["diagnostics"];
                let acc_hz = d_hz["max_accel_g"].as_f64().unwrap();
                let strain_hz = d_hz["max_strain"].as_f64().unwrap();
                assert!(acc_hz <= 25.0, "{sid} {hz_lbl}Hz acc={acc_hz:.2} > 25.0");
                assert!(strain_hz <= 0.02, "{sid} {hz_lbl}Hz strain={strain_hz:.5} > 0.02");
                audit_first_law_passivity(&d_hz["energy_budget"])
                    .unwrap_or_else(|e| panic!("{sid} {hz_lbl}Hz: {e}"));
                if hz_lbl == "1920" {
                    eprintln!("GATE11_1920 {sid}: acc={acc_hz:.2} strain={strain_hz:.5}");
                }
            }
            assert!(
                eg12 <= 1.25 && pk12 <= pk6 * 1.05,
                "{sid} long-window energy growth: eg6={eg6:.4} eg12={eg12:.4} pk6={pk6:.4} pk12={pk12:.4}"
            );

            if idx == 0 {
                let a = at_stop["subjects"][0]["tip_positions"].as_array().unwrap();
                let b = end_stop["subjects"][0]["tip_positions"].as_array().unwrap();
                assert_eq!(&a[..], &b[..73], "{sid} prefix mismatch through 1.5s");
            } else {
                let a = at_stop["subjects"][1]["vertex_frames"].as_array().unwrap();
                let b = end_stop["subjects"][1]["vertex_frames"].as_array().unwrap();
                assert_eq!(&a[..], &b[..73], "{sid} prefix mismatch through 1.5s");
            }
            assert!((exact_decay - solver_decay).abs() < 1e-8, "{sid} exact={exact_decay} solver={solver_decay}");
            assert_eq!(ud["status"].as_str(), Some("valid"), "{sid} unforced_decay={ud}");
            assert!(mech_drop >= 0.0, "{sid} mech_drop={mech_drop} < 0");
            assert!(win_ratio <= 0.15, "{sid} win_ratio={win_ratio:.5} > 0.15");
            assert!(
                unforced_res <= 2.5e-3 * mech_drop.abs().max(1e-3),
                "{sid} unforced_res={unforced_res:.4e}"
            );
            audit_first_law_passivity(&end_stop["subjects"][idx]["diagnostics"]["energy_budget"])
                .unwrap_or_else(|e| panic!("{sid} stop run passivity: {e}"));
        }

        // 2. Calm baseline wind increment (in metres!)
        let s_calm = vec3_of(calm["subjects"][0]["tip_positions"].as_array().unwrap().last().unwrap());
        let s_wind = vec3_of(r240["subjects"][0]["tip_positions"].as_array().unwrap().last().unwrap());
        assert!(s_calm.distance(s_wind) > 0.03, "Holdout mast wind increment too small: {}", s_calm.distance(s_wind));

        // Free lower-fly corner of 7x4 (nx=8, ny=5): row=4, col=7 -> 4*8 + 7 = 39
        let b_calm = vec3_of(&calm["subjects"][1]["vertex_frames"][192]["positions"][39]);
        let b_wind = vec3_of(&r240["subjects"][1]["vertex_frames"][192]["positions"][39]);
        assert!(b_calm.distance(b_wind) > 0.08, "Holdout sail wind increment too small: {}", b_calm.distance(b_wind));

        // 3. Exact CCW/CW winding parity across all frames & vertices
        let vc = r240["subjects"][1]["vertex_frames"].as_array().unwrap();
        let vw = r240_cw["subjects"][1]["vertex_frames"].as_array().unwrap();
        let mut max_w = 0.0f64;
        for (fa, fb) in vc.iter().zip(vw.iter()) {
            for (pa, pb) in fa["positions"].as_array().unwrap().iter().zip(fb["positions"].as_array().unwrap().iter()) {
                max_w = max_w.max(vec3_of(pa).distance(vec3_of(pb)));
            }
        }
        assert!(max_w <= 1e-12, "Holdout sail winding diff {max_w}");

        // 4. Multi-frequency monotonic convergence on stem + ALL free corners of custom-pinned sail
        let rel_stem = |a: &Value, b: &Value| -> f64 {
            let fa = a["subjects"][0]["tip_positions"].as_array().unwrap();
            let fb = b["subjects"][0]["tip_positions"].as_array().unwrap();
            let p0 = vec3_of(&fa[0]);
            let (ds, rs) = fa.iter().zip(fb.iter()).fold((0.0, 0.0), |(d, r), (x, y)| {
                (d + vec3_of(x).distance_squared(vec3_of(y)), r + vec3_of(x).distance_squared(p0))
            });
            (ds / rs.max(1e-9)).sqrt()
        };
        let rel_sail = |a: &Value, b: &Value, v_idx: usize| -> f64 {
            let fa = a["subjects"][1]["vertex_frames"].as_array().unwrap();
            let fb = b["subjects"][1]["vertex_frames"].as_array().unwrap();
            let p0 = vec3_of(&fa[0]["positions"][v_idx]);
            let (ds, rs) = fa.iter().zip(fb.iter()).fold((0.0, 0.0), |(d, r), (x, y)| {
                let px = vec3_of(&x["positions"][v_idx]);
                let py = vec3_of(&y["positions"][v_idx]);
                (d + px.distance_squared(py), r + px.distance_squared(p0))
            });
            (ds / rs.max(1e-9)).sqrt()
        };

        let s_l2 = [rel_stem(&r240, &r480), rel_stem(&r480, &r960), rel_stem(&r960, &r1920)];
        eprintln!("GATE11_L2 holdout_tilted_mast: 240/480={:.5} 480/960={:.5} 960/1920={:.5}", s_l2[0], s_l2[1], s_l2[2]);
        assert!(s_l2[0] <= 0.05 && s_l2[1] < s_l2[0] && s_l2[2] < s_l2[1]);

        for &(v_idx, v_lbl) in &[(7usize, "top_fly_corner"), (23usize, "mid_fly_edge"), (36usize, "bottom_mid"), (39usize, "bottom_fly_corner")] {
            let b_l2 = [
                rel_sail(&r240, &r480, v_idx),
                rel_sail(&r480, &r960, v_idx),
                rel_sail(&r960, &r1920, v_idx),
            ];
            eprintln!("GATE11_L2 holdout_custom_sail_{v_lbl}(v{v_idx}): 240/480={:.5} 480/960={:.5} 960/1920={:.5}", b_l2[0], b_l2[1], b_l2[2]);
            assert!(
                b_l2[0] <= 0.05 && b_l2[1] < b_l2[0] && b_l2[2] < b_l2[1],
                "Holdout sail {v_lbl} failed monotonic convergence: {b_l2:?}"
            );
        }
    }

    fn audit_first_law_passivity(budget: &Value) -> Result<(), String> {
        let fields = [
            "initial_kinetic_energy_j",
            "initial_gravity_potential_j",
            "initial_elastic_potential_j",
            "initial_mechanical_energy_j",
            "final_kinetic_energy_j",
            "final_gravity_potential_j",
            "final_elastic_potential_j",
            "final_mechanical_energy_j",
            "net_aero_body_work_j",
            "positive_aero_body_work_j",
            "negative_aero_body_work_j",
            "relative_air_dissipation_j",
            "total_internal_dissipation_j",
            "projection_energy_delta_j",
            "signed_balance_residual_j",
        ];
        for f in fields {
            let v = budget[f]
                .as_f64()
                .ok_or_else(|| format!("missing or non-numeric budget field '{f}'"))?;
            if !v.is_finite() {
                return Err(format!("non-finite budget field '{f}'={v}"));
            }
        }
        let init_m = budget["initial_mechanical_energy_j"].as_f64().unwrap();
        let init_sum = budget["initial_kinetic_energy_j"].as_f64().unwrap()
            + budget["initial_gravity_potential_j"].as_f64().unwrap()
            + budget["initial_elastic_potential_j"].as_f64().unwrap();
        if (init_m - init_sum).abs() > 1e-11 {
            return Err(format!("initial mechanical energy sum mismatch: {init_m} vs {init_sum}"));
        }
        let fin_ke = budget["final_kinetic_energy_j"].as_f64().unwrap();
        let fin_ug = budget["final_gravity_potential_j"].as_f64().unwrap();
        let fin_ue = budget["final_elastic_potential_j"].as_f64().unwrap();
        let fin_m = budget["final_mechanical_energy_j"].as_f64().unwrap();
        if fin_ke < -1e-12 || fin_ue < -1e-12 {
            return Err(format!("negative non-negative energy: ke={fin_ke}, ue={fin_ue}"));
        }
        if (fin_m - (fin_ke + fin_ug + fin_ue)).abs() > 1e-11 {
            return Err(format!("final mechanical energy sum mismatch: {fin_m} vs {}", fin_ke + fin_ug + fin_ue));
        }
        let net_w = budget["net_aero_body_work_j"].as_f64().unwrap();
        let pos_w = budget["positive_aero_body_work_j"].as_f64().unwrap();
        let neg_w = budget["negative_aero_body_work_j"].as_f64().unwrap();
        let rel_air = budget["relative_air_dissipation_j"].as_f64().unwrap();
        let d_int = budget["total_internal_dissipation_j"].as_f64().unwrap();
        if pos_w < -1e-12 || neg_w < -1e-12 || rel_air < -1e-12 || d_int < -1e-12 {
            return Err(format!("negative dissipation/work split: pos={pos_w} neg={neg_w} rel={rel_air} dint={d_int}"));
        }
        if (net_w - (pos_w - neg_w)).abs() > 1e-10 {
            return Err(format!("body work split mismatch: net={net_w} vs pos-neg={}", pos_w - neg_w));
        }
        let res = budget["signed_balance_residual_j"].as_f64().unwrap();
        let expected_res = (fin_m - init_m) - (net_w - d_int);
        if (res - expected_res).abs() > 1e-10 {
            return Err(format!("balance residual mismatch: reported={res} vs expected={expected_res}"));
        }
        let upper = 1e-4 * pos_w.max(1e-3);
        if res > upper {
            return Err(format!(
                "First-Law passivity breach: residual={res:.6e} > upper={upper:.6e} | budget={budget}"
            ));
        }
        Ok(())
    }

    #[test]
    fn rev3_quadratic_pressure_and_opt_in_viscous_separation() {
        // Exact Rust mirror of Codex rev2/pressure.mjs: one 1/240s step, gravity=0, skin=0, lift=0,
        // 5 m/s startup ramp (air_speed = 0.03339 m/s) for BOTH feedback=false and feedback=true.
        let h = 1.0 / 240.0;
        let rho = 1.225;
        let cd = 1.25;
        let env = 0.5 * (1.0 - (PI * h / 0.08).cos());

        let run_one_step = |feedback: bool, visc: Option<f64>, winding: &str| {
            let mut banner = json!({
                "id": "panel",
                "kind": "anchored_banner",
                "origin": [0.0, 0.0, 1.0],
                "u_dir": [1.0, 0.0, 0.0],
                "v_dir": [0.0, 0.0, -1.0],
                "width_m": 1.0,
                "height_m": 0.5,
                "cols": 4,
                "rows": 3,
                "pin_mode": "top_edge",
                "areal_density_kg_m2": 0.22,
                "drag_coeff": cd,
                "skin_drag_coeff": 0.0,
                "lift_coeff": 0.0,
                "winding": winding
            });
            if let Some(v) = visc {
                banner["normal_viscous_speed_mps"] = json!(v);
            }
            run_json(json!({
                "schema": WIND_REQUEST_SCHEMA,
                "units": "m",
                "up_axis": "+Z",
                "duration_s": h,
                "dt_s": h,
                "sample_hz": 240,
                "gravity_mps2": [0.0, 0.0, 0.0],
                "wind": {
                    "mean_mps": [0.0, 5.0, 0.0],
                    "air_density_kg_m3": rho,
                    "seed": 9,
                    "gusts_enabled": false,
                    "aero_feedback_enabled": feedback
                },
                "subjects": [banner]
            }))
        };

        for feedback in [false, true] {
            let omitted = run_one_step(feedback, None, "ccw");
            let explicit_zero = run_one_step(feedback, Some(0.0), "ccw");
            assert_eq!(omitted, explicit_zero, "Omitted normal_viscous_speed_mps must equal explicit 0.0");

            let sub = &omitted["subjects"][0];
            let p0_arr = sub["vertex_frames"][0]["positions"].as_array().unwrap();
            let p1_arr = sub["vertex_frames"][1]["positions"].as_array().unwrap();
            let tris = sub["topology"]["triangles"].as_array().unwrap();
            let mut expected_quad_y = 0.0f64;
            for tri in tris {
                let ids: Vec<usize> = tri.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
                let pa = vec3_of(&p1_arr[ids[0]]);
                let pb = vec3_of(&p1_arr[ids[1]]);
                let pc = vec3_of(&p1_arr[ids[2]]);
                let cr = (pb - pa).cross(pc - pa);
                let l = cr.length();
                let n = cr / l;
                let vc = if feedback {
                    ((pa - vec3_of(&p0_arr[ids[0]]))
                        + (pb - vec3_of(&p0_arr[ids[1]]))
                        + (pc - vec3_of(&p0_arr[ids[2]])))
                        / (3.0 * h)
                } else {
                    V::ZERO
                };
                let vn = (V::new(0.0, 5.0 * env, 0.0) - vc).dot(n);
                expected_quad_y += h * 0.5 * rho * (0.5 * l) * cd * n.y * vn * vn.abs();
            }
            let measured_aero = vec3_of(&sub["diagnostics"]["total_aero_impulse_ns"]);
            let measured_visc = vec3_of(&sub["diagnostics"]["total_viscous_impulse_ns"]);
            assert!(
                (measured_aero.y - expected_quad_y).abs() < 1e-10,
                "feedback={feedback}: default normal pressure must match exact quadratic: got {} vs {}",
                measured_aero.y,
                expected_quad_y
            );
            assert_eq!(measured_visc, V::ZERO, "feedback={feedback}: default viscous impulse must be zero");

            // Opt-in viscous speed = 0.35 m/s: separated, reported in output axes, included ONCE in total_aero_impulse_ns
            let opt_in = run_one_step(feedback, Some(0.35), "ccw");
            let opt_in_cw = run_one_step(feedback, Some(0.35), "cw");
            let s_opt = &opt_in["subjects"][0];
            let s_opt_cw = &opt_in_cw["subjects"][0];
            assert_eq!(
                s_opt["diagnostics"]["total_viscous_impulse_ns"],
                s_opt_cw["diagnostics"]["total_viscous_impulse_ns"],
                "Opt-in viscous impulse must be winding invariant"
            );
            let op0 = s_opt["vertex_frames"][0]["positions"].as_array().unwrap();
            let op1 = s_opt["vertex_frames"][1]["positions"].as_array().unwrap();
            let mut exp_q = 0.0f64;
            let mut exp_v = 0.0f64;
            for tri in s_opt["topology"]["triangles"].as_array().unwrap() {
                let ids: Vec<usize> = tri.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
                let pa = vec3_of(&op1[ids[0]]);
                let pb = vec3_of(&op1[ids[1]]);
                let pc = vec3_of(&op1[ids[2]]);
                let cr = (pb - pa).cross(pc - pa);
                let l = cr.length();
                let n = cr / l;
                let vc = if feedback {
                    ((pa - vec3_of(&op0[ids[0]]))
                        + (pb - vec3_of(&op0[ids[1]]))
                        + (pc - vec3_of(&op0[ids[2]])))
                        / (3.0 * h)
                } else {
                    V::ZERO
                };
                let vn = (V::new(0.0, 5.0 * env, 0.0) - vc).dot(n);
                let w = h * 0.5 * rho * (0.5 * l) * cd * n.y * vn;
                exp_q += w * vn.abs();
                exp_v += w * 0.35;
            }
            let opt_aero = vec3_of(&s_opt["diagnostics"]["total_aero_impulse_ns"]);
            let opt_visc = vec3_of(&s_opt["diagnostics"]["total_viscous_impulse_ns"]);
            assert!((opt_visc.y - exp_v).abs() < 1e-10, "opt-in viscous mismatch: {} vs {exp_v}", opt_visc.y);
            assert!(
                (opt_aero.y - (exp_q + exp_v)).abs() < 1e-10,
                "opt-in total aero must include viscous ONCE: {} vs {}",
                opt_aero.y,
                exp_q + exp_v
            );
            assert!(opt_visc.y > 0.0, "opt-in viscous impulse must be positive along +Y flow");
        }

        // Validation rejections: negative, >5, non-numeric on banner; any presence on stem
        for bad_val in [json!(-0.01), json!(5.01), json!("fast")] {
            let mut b = base_banner_subject(4, 3, "ccw");
            b["normal_viscous_speed_mps"] = bad_val;
            let res = solve_wind(
                json!({
                    "schema": WIND_REQUEST_SCHEMA,
                    "duration_s": 0.25,
                    "dt_s": 1.0 / 240.0,
                    "sample_hz": 48,
                    "wind": { "mean_mps": [2.0, 0.0, 0.0] },
                    "subjects": [b]
                })
                .to_string()
                .as_bytes(),
            );
            assert!(res.unwrap_err().contains("invalid_normal_viscous_speed"));
        }
        let mut s = base_stem_subject(8);
        s["normal_viscous_speed_mps"] = json!(0.2);
        let stem_res = solve_wind(
            json!({
                "schema": WIND_REQUEST_SCHEMA,
                "duration_s": 0.25,
                "dt_s": 1.0 / 240.0,
                "sample_hz": 48,
                "wind": { "mean_mps": [2.0, 0.0, 0.0] },
                "subjects": [s]
            })
            .to_string()
            .as_bytes(),
        );
        assert!(stem_res.unwrap_err().contains("unsupported_subject_field"));
    }

    #[test]
    fn rev3_first_law_energy_budget_controls_and_negative_audit() {
        // 1. Zero-input control (wind = 0, gravity = 0): exact zero energies, work, dissipation, residual;
        //    and degenerate initial window KE keeps unforced_decay = "unknown".
        let zero_in = run_json(json!({
            "schema": WIND_REQUEST_SCHEMA,
            "units": "mm",
            "up_axis": "+Z",
            "duration_s": 4.0,
            "dt_s": 1.0 / 240.0,
            "sample_hz": 48,
            "gravity_mps2": [0.0, 0.0, 0.0],
            "wind": { "mean_mps": [0.0, 0.0, 0.0], "gusts_enabled": false, "forcing_stop_s": 1.5 },
            "subjects": [base_stem_subject(10), base_banner_subject(6, 4, "ccw")]
        }));
        for idx in 0..2 {
            let b = &zero_in["subjects"][idx]["diagnostics"]["energy_budget"];
            audit_first_law_passivity(b).unwrap();
            assert!(b["final_mechanical_energy_j"].as_f64().unwrap().abs() <= 1e-24);
            assert!(b["net_aero_body_work_j"].as_f64().unwrap().abs() <= 1e-24);
            assert!(b["total_internal_dissipation_j"].as_f64().unwrap().abs() <= 1e-24);
            assert!(b["signed_balance_residual_j"].as_f64().unwrap().abs() <= 1e-24);
            let ud = &zero_in["subjects"][idx]["diagnostics"]["unforced_decay"];
            assert_eq!(ud["status"].as_str(), Some("unknown"));
            assert_eq!(ud["reason"].as_str(), Some("degenerate_initial_window_ke"));
        }

        // 2. Gravity relaxation control (wind = 0, gravity != 0): negative U_grav, positive U_elastic & D_int, passive residual
        let grav_relax = run_json(json!({
            "schema": WIND_REQUEST_SCHEMA,
            "units": "mm",
            "up_axis": "+Z",
            "duration_s": 4.0,
            "dt_s": 1.0 / 240.0,
            "sample_hz": 48,
            "wind": { "mean_mps": [0.0, 0.0, 0.0], "gusts_enabled": false, "aero_feedback_enabled": true },
            "subjects": [
                {
                    "id": "leaned_stem_grav",
                    "kind": "anchored_stem",
                    "root_pos": [0.0, 0.0, 0.0],
                    "axis_dir": [0.5, 0.0, 0.8660254037844386],
                    "across_dir": [0.0, 1.0, 0.0],
                    "length_m": 1.0,
                    "segments": 12,
                    "radius_base_m": 0.014,
                    "radius_tip_m": 0.005,
                    "mass_kg": 0.16,
                    "bending_stiffness_nm2": 0.6,
                    "damping_ratio": 0.08
                },
                base_banner_subject(6, 4, "ccw")
            ]
        }));
        for idx in 0..2 {
            let b = &grav_relax["subjects"][idx]["diagnostics"]["energy_budget"];
            audit_first_law_passivity(b).unwrap();
            assert!(
                b["final_gravity_potential_j"].as_f64().unwrap() < -1e-4,
                "Gravity relaxation {idx} must show negative gravity potential relative to rest: {b}"
            );
            assert!(
                b["final_elastic_potential_j"].as_f64().unwrap() > 1e-6,
                "Gravity relaxation {idx} must store positive elastic potential: {b}"
            );
            assert!(
                b["total_internal_dissipation_j"].as_f64().unwrap() > 1e-5,
                "Gravity relaxation {idx} must dissipate positive internal energy: {b}"
            );
            assert!(
                b["positive_aero_body_work_j"].as_f64().unwrap() <= 1e-12,
                "Still-air gravity relaxation {idx} must not receive positive wind work: {b}"
            );
        }

        // 3. Negative audit checks: injecting energy OR omitting an energy term MUST fail audit_first_law_passivity
        let valid_banner_budget = grav_relax["subjects"][1]["diagnostics"]["energy_budget"].clone();
        audit_first_law_passivity(&valid_banner_budget).unwrap();

        let mut injected = valid_banner_budget.clone();
        injected["final_kinetic_energy_j"] = json!(injected["final_kinetic_energy_j"].as_f64().unwrap() + 0.05);
        injected["final_mechanical_energy_j"] = json!(injected["final_mechanical_energy_j"].as_f64().unwrap() + 0.05);
        injected["signed_balance_residual_j"] = json!(injected["signed_balance_residual_j"].as_f64().unwrap() + 0.05);
        assert!(audit_first_law_passivity(&injected).is_err(), "Injected energy MUST fail First-Law audit");

        let mut omitted_elastic = valid_banner_budget.clone();
        let ue = omitted_elastic["final_elastic_potential_j"].as_f64().unwrap();
        omitted_elastic["final_mechanical_energy_j"] =
            json!(omitted_elastic["final_mechanical_energy_j"].as_f64().unwrap() - ue);
        assert!(
            audit_first_law_passivity(&omitted_elastic).is_err(),
            "Omitting elastic potential from mechanical energy MUST fail First-Law audit"
        );

        let mut omitted_grav = valid_banner_budget.clone();
        let ug = omitted_grav["final_gravity_potential_j"].as_f64().unwrap();
        omitted_grav["final_gravity_potential_j"] = json!(0.0);
        omitted_grav["final_mechanical_energy_j"] =
            json!(omitted_grav["final_mechanical_energy_j"].as_f64().unwrap() - ug);
        omitted_grav["signed_balance_residual_j"] =
            json!(omitted_grav["signed_balance_residual_j"].as_f64().unwrap() - ug);
        assert!(
            audit_first_law_passivity(&omitted_grav).is_err(),
            "Omitting negative gravity potential MUST fail First-Law passivity audit"
        );

        // 4. Off-clock & overlapping unforced_decay windows MUST remain "unknown" (never green)
        let overlap = run_json(json!({
            "schema": WIND_REQUEST_SCHEMA,
            "units": "mm",
            "up_axis": "+Z",
            "duration_s": 2.0,
            "dt_s": 1.0 / 240.0,
            "sample_hz": 48,
            "wind": { "mean_mps": [4.0, 0.0, 0.0], "forcing_stop_s": 1.5 },
            "subjects": [base_banner_subject(4, 3, "ccw")]
        }));
        assert_eq!(
            overlap["subjects"][0]["diagnostics"]["unforced_decay"]["status"].as_str(),
            Some("unknown")
        );
        let unaligned_fade = run_json(json!({
            "schema": WIND_REQUEST_SCHEMA,
            "units": "mm",
            "up_axis": "+Z",
            "duration_s": 4.0,
            "dt_s": 1.0 / 240.0,
            "sample_hz": 48,
            "wind": { "mean_mps": [4.0, 0.0, 0.0], "forcing_stop_s": 1.501 },
            "subjects": [base_banner_subject(4, 3, "ccw")]
        }));
        assert_eq!(
            unaligned_fade["subjects"][0]["diagnostics"]["unforced_decay"]["status"].as_str(),
            Some("unknown")
        );
    }

    #[test]
    fn rev3_long_window_6s_12s_passivity_and_boundedness() {
        // Verify Rev 3 §4 criteria on standard, valance, streamer, and gate_11 while retaining
        // explicit 6 s forced-gust visibility (including fresh_tall_reed & holdout_custom_sail).
        let cases: Vec<(&str, &str, &str, Value, Value)> = vec![
            (
                "standard",
                "mm",
                "+Z",
                json!({ "mean_mps": [4.5, 0.5, 0.0], "seed": 42, "gust_amplitude_mps": 1.8, "gust_freq_hz": 0.65, "turbulence_intensity": 0.15, "aero_feedback_enabled": true }),
                json!([base_stem_subject(12), base_banner_subject(8, 5, "ccw")]),
            ),
            (
                "valance",
                "mm",
                "+Z",
                json!({ "mean_mps": [3.2, 2.4, 0.0], "seed": 1337, "gust_amplitude_mps": 1.6, "gust_freq_hz": 0.72, "turbulence_intensity": 0.18, "aero_feedback_enabled": true }),
                json!([
                    { "id": "unseen_pennant_stem", "kind": "anchored_stem", "root_pos": [350.0, -180.0, 0.0], "axis_dir": [0.258819, 0.0, 0.965926], "across_dir": [0.0, 1.0, 0.0], "length_m": 0.85, "segments": 14, "radius_base_m": 0.012, "radius_tip_m": 0.004, "mass_kg": 0.095, "bending_stiffness_nm2": 0.55, "damping_ratio": 0.08, "drag_coeff": 1.1, "skin_drag_coeff": 0.04, "lift_coeff": 0.15 },
                    { "id": "unseen_valance_banner", "kind": "anchored_banner", "origin": [-450.0, 220.0, 2100.0], "u_dir": [0.8, 0.6, 0.0], "v_dir": [0.0, 0.0, -1.0], "width_m": 1.35, "height_m": 0.45, "cols": 9, "rows": 4, "areal_density_kg_m2": 0.18, "pin_mode": "top_edge", "winding": "ccw" }
                ]),
            ),
            (
                "streamer",
                "mm",
                "+Z",
                json!({ "mean_mps": [2.8, -3.1, 0.0], "seed": 2026, "gust_amplitude_mps": 1.4, "gust_freq_hz": 0.58, "turbulence_intensity": 0.16, "aero_feedback_enabled": true }),
                json!([
                    { "id": "fresh_tall_reed", "kind": "anchored_stem", "root_pos": [-600.0, 400.0, 0.0], "axis_dir": [0.0, 0.173648, 0.984808], "across_dir": [1.0, 0.0, 0.0], "length_m": 1.65, "segments": 16, "radius_base_m": 0.022, "radius_tip_m": 0.007, "mass_kg": 0.31, "bending_stiffness_nm2": 2.8, "damping_ratio": 0.08, "drag_coeff": 1.15, "skin_drag_coeff": 0.04, "lift_coeff": 0.15 },
                    { "id": "fresh_corner_streamer", "kind": "anchored_banner", "origin": [500.0, -300.0, 1800.0], "u_dir": [0.6, -0.8, 0.0], "v_dir": [0.0, 0.0, -1.0], "width_m": 1.20, "height_m": 0.35, "cols": 10, "rows": 3, "areal_density_kg_m2": 0.16, "pin_mode": "hoist_corners", "winding": "ccw" }
                ]),
            ),
            (
                "custom_gate11",
                "m",
                "+Y",
                json!({ "mean_mps": [-3.6, 0.35, 2.9], "air_density_kg_m3": 1.18, "seed": 7919, "gust_amplitude_mps": 1.9, "gust_freq_hz": 0.81, "spatial_scale_m": 2.1, "turbulence_intensity": 0.20, "aero_feedback_enabled": true }),
                json!([
                    { "id": "holdout_tilted_mast", "kind": "anchored_stem", "root_pos": [-0.8, 0.25, 0.6], "axis_dir": [-0.20, 0.95, 0.24], "across_dir": [0.0, 0.0, 1.0], "length_m": 1.35, "segments": 15, "radius_base_m": 0.016, "radius_tip_m": 0.005, "mass_kg": 0.22, "bending_stiffness_nm2": 1.65, "damping_ratio": 0.07, "drag_coeff": 1.20, "skin_drag_coeff": 0.045, "lift_coeff": 0.20 },
                    { "id": "holdout_custom_sail", "kind": "anchored_banner", "origin": [0.45, 2.10, -0.35], "u_dir": [0.7071067811865475, 0.0, 0.7071067811865475], "v_dir": [0.1830127018922193, -0.9659258262890683, -0.1830127018922193], "width_m": 0.95, "height_m": 0.70, "cols": 7, "rows": 4, "areal_density_kg_m2": 0.24, "stretch_compliance": 2e-6, "shear_compliance": 8e-5, "bend_compliance": 1.5e-3, "damping_ratio": 0.065, "drag_coeff": 1.30, "skin_drag_coeff": 0.05, "lift_coeff": 0.28, "pin_mode": "custom", "pinned_indices": [0, 3, 32], "winding": "ccw" }
                ]),
            ),
        ];

        for (name, units, up_axis, wind_base, subjects) in cases {
            let run_case = |dur: f64, hz: f64, gusts: bool| {
                let mut w = wind_base.clone();
                w["gusts_enabled"] = json!(gusts);
                run_json(json!({
                    "schema": WIND_REQUEST_SCHEMA,
                    "units": units,
                    "up_axis": up_axis,
                    "duration_s": dur,
                    "dt_s": 1.0 / hz,
                    "sample_hz": 48,
                    "wind": w,
                    "subjects": subjects
                }))
            };
            let f6_240 = run_case(6.0, 240.0, true);
            let f6_480 = run_case(6.0, 480.0, true);
            let s6_240 = run_case(6.0, 240.0, false);
            let s6_480 = run_case(6.0, 480.0, false);
            let f12_240 = run_case(12.0, 240.0, true);
            let f12_480 = run_case(12.0, 480.0, true);

            for idx in 0..2 {
                let sid = f6_240["subjects"][idx]["id"].as_str().unwrap();
                // Exact identical 6 s pose prefix inside 12 s run (frames 0..=288)
                if idx == 0 {
                    let a = f6_240["subjects"][0]["tip_positions"].as_array().unwrap();
                    let b = f12_240["subjects"][0]["tip_positions"].as_array().unwrap();
                    assert_eq!(&a[..], &b[..289], "{name}/{sid} 6s prefix mismatch inside 12s run");
                } else {
                    let a = f6_240["subjects"][1]["vertex_frames"].as_array().unwrap();
                    let b = f12_240["subjects"][1]["vertex_frames"].as_array().unwrap();
                    assert_eq!(&a[..], &b[..289], "{name}/{sid} 6s prefix mismatch inside 12s run");
                }

                // First-Law passivity & bounds on forced 6s, steady 6s, and forced 12s (both 240 & 480 Hz)
                for (lbl, r) in [
                    ("f6_240", &f6_240),
                    ("f6_480", &f6_480),
                    ("s6_240", &s6_240),
                    ("s6_480", &s6_480),
                    ("f12_240", &f12_240),
                    ("f12_480", &f12_480),
                ] {
                    let d = &r["subjects"][idx]["diagnostics"];
                    let acc = d["max_accel_g"].as_f64().unwrap();
                    let strain = d["max_strain"].as_f64().unwrap();
                    assert!(acc <= 25.0, "{name}/{sid} {lbl} max_accel_g={acc:.2} > 25.0");
                    assert!(strain <= 0.02, "{name}/{sid} {lbl} max_strain={strain:.5} > 0.02");
                    audit_first_law_passivity(&d["energy_budget"])
                        .unwrap_or_else(|e| panic!("{name}/{sid} {lbl}: {e}"));
                }

                let d6 = &f6_240["subjects"][idx]["diagnostics"];
                let ds6 = &s6_240["subjects"][idx]["diagnostics"];
                let d12 = &f12_240["subjects"][idx]["diagnostics"];
                let eg6_forced = d6["energy_growth_ratio"].as_f64().unwrap();
                let eg6_steady = ds6["energy_growth_ratio"].as_f64().unwrap();
                let eg12_forced = d12["energy_growth_ratio"].as_f64().unwrap();
                let pk6 = d6["peak_kinetic_energy_j"].as_f64().unwrap();
                let pk12 = d12["peak_kinetic_energy_j"].as_f64().unwrap();
                let spk6 = d6["substep_peak_kinetic_energy_j"].as_f64().unwrap();
                let spk12 = d12["substep_peak_kinetic_energy_j"].as_f64().unwrap();
                let res6 = d6["energy_budget"]["signed_balance_residual_j"].as_f64().unwrap();
                let res12 = d12["energy_budget"]["signed_balance_residual_j"].as_f64().unwrap();
                eprintln!(
                    "LONG_BUDGET {name}/{sid}: eg6_forced={eg6_forced:.5} eg6_steady={eg6_steady:.5} eg12={eg12_forced:.5} pk6/12={pk6:.5}/{pk12:.5} spk6/12={spk6:.5}/{spk12:.5} res6={res6:.3e} res12={res12:.3e}"
                );
                assert!(eg6_steady <= 1.25, "{name}/{sid} steady 6s eg={eg6_steady:.5} > 1.25");
                assert!(eg12_forced <= 1.25, "{name}/{sid} forced 12s eg={eg12_forced:.5} > 1.25");
                assert!(pk12 <= 1.25 * pk6.max(1e-12), "{name}/{sid} sampled peak KE grew: {pk6} -> {pk12}");
                assert!(
                    spk12 <= 1.25 * spk6.max(1e-12),
                    "{name}/{sid} substep peak KE grew: {spk6} -> {spk12}"
                );
            }
        }
    }

    #[test]
    fn gate_12_frozen_unseen_squall_profile() {
        // Brand-new unseen forcing profile & H>W tall banner + whippy angled stem frozen in
        // /private/tmp/bd-wave1-1219/rev3/squall-fixtures/unseen_squall_requests.json (fa7741ab...)
        // BEFORE any Rev 3 solver code was written, executed strictly AFTER solver freeze.
        let make_squall = |dur: f64, dt_s: f64, winding: &str, gusts: bool, mean_mps: [f64; 3], stop_s: Value| {
            run_json(json!({
                "schema": WIND_REQUEST_SCHEMA,
                "units": "mm",
                "up_axis": "+Z",
                "gravity_mps2": [0.0, 0.0, -9.80665],
                "duration_s": dur,
                "dt_s": dt_s,
                "sample_hz": 48,
                "wind": {
                    "mean_mps": mean_mps,
                    "air_density_kg_m3": 1.25,
                    "seed": 9001,
                    "gusts_enabled": gusts,
                    "gust_amplitude_mps": 2.1,
                    "gust_freq_hz": 0.93,
                    "spatial_scale_m": 1.8,
                    "turbulence_intensity": 0.22,
                    "aero_feedback_enabled": true,
                    "forcing_stop_s": stop_s
                },
                "subjects": [
                    {
                        "id": "unseen_squall_whip_stem",
                        "kind": "anchored_stem",
                        "preload_mode": "natural_rest",
                        "root_pos": [200.0, 350.0, 0.0],
                        "axis_dir": [-0.1500357128, 0.2000476171, 0.9682304668],
                        "across_dir": [1.0, 0.0, 0.0],
                        "length_m": 1.05,
                        "segments": 12,
                        "radius_base_m": 0.015,
                        "radius_tip_m": 0.005,
                        "mass_kg": 0.14,
                        "bending_stiffness_nm2": 0.75,
                        "damping_ratio": 0.08,
                        "drag_coeff": 1.15,
                        "skin_drag_coeff": 0.04,
                        "lift_coeff": 0.15
                    },
                    {
                        "id": "unseen_squall_tall_banner",
                        "kind": "anchored_banner",
                        "origin": [-300.0, -250.0, 1900.0],
                        "u_dir": [-0.5, 0.8660254037844386, 0.0],
                        "v_dir": [0.0, 0.0, -1.0],
                        "width_m": 0.55,
                        "height_m": 1.10,
                        "cols": 5,
                        "rows": 8,
                        "areal_density_kg_m2": 0.20,
                        "stretch_compliance": 1e-6,
                        "shear_compliance": 1e-4,
                        "bend_compliance": 2e-3,
                        "damping_ratio": 0.06,
                        "drag_coeff": 1.25,
                        "skin_drag_coeff": 0.04,
                        "lift_coeff": 0.15,
                        "normal_viscous_speed_mps": 0.0,
                        "pin_mode": "hoist_edge",
                        "winding": winding
                    }
                ]
            }))
        };

        let w_mean = [-2.4, 4.1, 0.25];
        let calm = make_squall(4.0, 1.0 / 240.0, "ccw", false, [0.0, 0.0, 0.0], Value::Null);
        let r240 = make_squall(4.0, 1.0 / 240.0, "ccw", true, w_mean, Value::Null);
        let r240_cw = make_squall(4.0, 1.0 / 240.0, "cw", true, w_mean, Value::Null);
        let r480 = make_squall(4.0, 1.0 / 480.0, "ccw", true, w_mean, Value::Null);
        let r960 = make_squall(4.0, 1.0 / 960.0, "ccw", true, w_mean, Value::Null);
        let r1920 = make_squall(4.0, 1.0 / 1920.0, "ccw", true, w_mean, Value::Null);
        let s6 = make_squall(6.0, 1.0 / 240.0, "ccw", false, w_mean, Value::Null);
        let f6_240 = make_squall(6.0, 1.0 / 240.0, "ccw", true, w_mean, Value::Null);
        let f6_480 = make_squall(6.0, 1.0 / 480.0, "ccw", true, w_mean, Value::Null);
        let f12 = make_squall(12.0, 1.0 / 240.0, "ccw", true, w_mean, Value::Null);
        let stop4_240 = make_squall(4.0, 1.0 / 240.0, "ccw", true, w_mean, json!(1.5));
        let stop4_480 = make_squall(4.0, 1.0 / 480.0, "ccw", true, w_mean, json!(1.5));
        let cut1p5 = make_squall(1.5, 1.0 / 240.0, "ccw", true, w_mean, json!(1.5));

        // 1. Winding parity <= 1e-12 m across all vertices & frames
        let vc = r240["subjects"][1]["vertex_frames"].as_array().unwrap();
        let vw = r240_cw["subjects"][1]["vertex_frames"].as_array().unwrap();
        let mut max_w = 0.0f64;
        for (a, b) in vc.iter().zip(vw.iter()) {
            for (pa, pb) in a["positions"].as_array().unwrap().iter().zip(b["positions"].as_array().unwrap().iter()) {
                max_w = max_w.max(vec3_of(pa).distance(vec3_of(pb)) * 0.001);
            }
        }
        assert!(max_w <= 1e-12, "Squall tall banner winding diff {max_w}");

        // 2. Calm-baseline wind increments (mean over late window so single-frame oscillation zero-crossing doesn't mask response)
        let s_calm_fs = calm["subjects"][0]["tip_positions"].as_array().unwrap();
        let s_wind_fs = r240["subjects"][0]["tip_positions"].as_array().unwrap();
        let s_inc_mean: f64 = s_calm_fs[96..]
            .iter()
            .zip(s_wind_fs[96..].iter())
            .map(|(a, b)| vec3_of(a).distance(vec3_of(b)) * 0.001)
            .sum::<f64>()
            / ((s_calm_fs.len() - 96) as f64);
        let b_calm_fs = calm["subjects"][1]["vertex_frames"].as_array().unwrap();
        let b_wind_fs = r240["subjects"][1]["vertex_frames"].as_array().unwrap();
        let b_inc_mean: f64 = b_calm_fs[96..]
            .iter()
            .zip(b_wind_fs[96..].iter())
            .map(|(a, b)| vec3_of(&a["positions"][29]).distance(vec3_of(&b["positions"][29])) * 0.001)
            .sum::<f64>()
            / ((b_calm_fs.len() - 96) as f64);
        eprintln!("SQUALL_WIND_INC: stem_mean={s_inc_mean:.4}m banner_mid_mean={b_inc_mean:.4}m");
        assert!(s_inc_mean > 0.03, "Squall stem wind increment too small: {s_inc_mean:.4}m");
        assert!(b_inc_mean > 0.03, "Squall tall banner wind increment too small: {b_inc_mean:.4}m");

        // 3. Multi-frequency monotonic convergence (stem + all 3 free-edge points: top=5, mid=29, bot=53)
        let rel_stem = |a: &Value, b: &Value| -> f64 {
            let fa = a["subjects"][0]["tip_positions"].as_array().unwrap();
            let fb = b["subjects"][0]["tip_positions"].as_array().unwrap();
            let p0 = vec3_of(&fa[0]);
            let (ds, rs) = fa.iter().zip(fb.iter()).fold((0.0, 0.0), |(d, r), (x, y)| {
                (d + vec3_of(x).distance_squared(vec3_of(y)), r + vec3_of(x).distance_squared(p0))
            });
            (ds / rs.max(1e-9)).sqrt()
        };
        let rel_banner = |a: &Value, b: &Value, v_idx: usize| -> f64 {
            let fa = a["subjects"][1]["vertex_frames"].as_array().unwrap();
            let fb = b["subjects"][1]["vertex_frames"].as_array().unwrap();
            let p0 = vec3_of(&fa[0]["positions"][v_idx]);
            let (ds, rs) = fa.iter().zip(fb.iter()).fold((0.0, 0.0), |(d, r), (x, y)| {
                let px = vec3_of(&x["positions"][v_idx]);
                let py = vec3_of(&y["positions"][v_idx]);
                (d + px.distance_squared(py), r + px.distance_squared(p0))
            });
            (ds / rs.max(1e-9)).sqrt()
        };

        let s_l2 = [rel_stem(&r240, &r480), rel_stem(&r480, &r960), rel_stem(&r960, &r1920)];
        eprintln!("SQUALL_L2 unseen_squall_whip_stem: 240/480={:.5} 480/960={:.5} 960/1920={:.5}", s_l2[0], s_l2[1], s_l2[2]);
        assert!(s_l2[0] <= 0.05 && s_l2[1] < s_l2[0] && s_l2[2] < s_l2[1]);

        for &(v_idx, v_lbl) in &[(5usize, "top_fly_corner"), (29usize, "mid_fly_edge"), (53usize, "bottom_fly_corner")] {
            let b_l2 = [rel_banner(&r240, &r480, v_idx), rel_banner(&r480, &r960, v_idx), rel_banner(&r960, &r1920, v_idx)];
            eprintln!("SQUALL_L2 unseen_squall_tall_banner_{v_lbl}(v{v_idx}): 240/480={:.5} 480/960={:.5} 960/1920={:.5}", b_l2[0], b_l2[1], b_l2[2]);
            assert!(
                b_l2[0] <= 0.05 && b_l2[1] < b_l2[0] && b_l2[2] < b_l2[1],
                "Squall banner {v_lbl} failed monotonic convergence: {b_l2:?}"
            );
        }

        // 4. Core invariants, Rev 3 passivity, 6s/12s boundedness, prefix checks, and uniform unforced decay
        for idx in 0..2 {
            let sid = r240["subjects"][idx]["id"].as_str().unwrap();
            let d4 = &r240["subjects"][idx]["diagnostics"];
            let drift = d4["root_max_drift_m"].as_f64().unwrap();
            let strain = d4["max_strain"].as_f64().unwrap();
            let acc = d4["max_accel_g"].as_f64().unwrap();
            assert!(drift <= 1e-12, "{sid} drift={drift}");
            assert!(strain <= 0.02, "{sid} strain={strain:.5}");
            assert!(acc <= 25.0, "{sid} acc={acc:.2}");
            for (hz_lbl, rr) in [("480", &r480), ("960", &r960), ("1920", &r1920)] {
                let d_hz = &rr["subjects"][idx]["diagnostics"];
                let acc_hz = d_hz["max_accel_g"].as_f64().unwrap();
                let strain_hz = d_hz["max_strain"].as_f64().unwrap();
                assert!(acc_hz <= 25.0, "squall/{sid} {hz_lbl}Hz acc={acc_hz:.2} > 25.0");
                assert!(strain_hz <= 0.02, "squall/{sid} {hz_lbl}Hz strain={strain_hz:.5} > 0.02");
                audit_first_law_passivity(&d_hz["energy_budget"])
                    .unwrap_or_else(|e| panic!("squall/{sid} {hz_lbl}Hz: {e}"));
            }
            assert_eq!(vec3_of(&d4["total_viscous_impulse_ns"]), V::ZERO, "{sid} viscous impulse must be zero");

            // Exact 1.5 s and 6.0 s prefixes
            if idx == 0 {
                assert_eq!(
                    &cut1p5["subjects"][0]["tip_positions"].as_array().unwrap()[..],
                    &stop4_240["subjects"][0]["tip_positions"].as_array().unwrap()[..73]
                );
                assert_eq!(
                    &f6_240["subjects"][0]["tip_positions"].as_array().unwrap()[..],
                    &f12["subjects"][0]["tip_positions"].as_array().unwrap()[..289]
                );
            } else {
                assert_eq!(
                    &cut1p5["subjects"][1]["vertex_frames"].as_array().unwrap()[..],
                    &stop4_240["subjects"][1]["vertex_frames"].as_array().unwrap()[..73]
                );
                assert_eq!(
                    &f6_240["subjects"][1]["vertex_frames"].as_array().unwrap()[..],
                    &f12["subjects"][1]["vertex_frames"].as_array().unwrap()[..289]
                );
            }

            // First-Law passivity across all runs
            for (lbl, r) in [
                ("f6_240", &f6_240),
                ("f6_480", &f6_480),
                ("s6_240", &s6),
                ("f12_240", &f12),
                ("stop4_240", &stop4_240),
                ("stop4_480", &stop4_480),
            ] {
                audit_first_law_passivity(&r["subjects"][idx]["diagnostics"]["energy_budget"])
                    .unwrap_or_else(|e| panic!("squall/{sid} {lbl}: {e}"));
            }

            let d6 = &f6_240["subjects"][idx]["diagnostics"];
            let ds6 = &s6["subjects"][idx]["diagnostics"];
            let d12 = &f12["subjects"][idx]["diagnostics"];
            let dstop = &stop4_240["subjects"][idx]["diagnostics"];
            let ud = &dstop["unforced_decay"];
            let ud480 = &stop4_480["subjects"][idx]["diagnostics"]["unforced_decay"];

            let eg6_f = d6["energy_growth_ratio"].as_f64().unwrap();
            let eg6_s = ds6["energy_growth_ratio"].as_f64().unwrap();
            let eg12 = d12["energy_growth_ratio"].as_f64().unwrap();
            let pk6 = d6["peak_kinetic_energy_j"].as_f64().unwrap();
            let pk12 = d12["peak_kinetic_energy_j"].as_f64().unwrap();
            let spk6 = d6["substep_peak_kinetic_energy_j"].as_f64().unwrap();
            let spk12 = d12["substep_peak_kinetic_energy_j"].as_f64().unwrap();
            let res6 = d6["energy_budget"]["signed_balance_residual_j"].as_f64().unwrap();
            let res12 = d12["energy_budget"]["signed_balance_residual_j"].as_f64().unwrap();
            let win_dec = ud["window_ke_decay_ratio"].as_f64().unwrap();
            let win_dec480 = ud480["window_ke_decay_ratio"].as_f64().unwrap();
            let mech_drop = ud["mechanical_energy_drop_j"].as_f64().unwrap();
            let unforced_res = ud["unforced_signed_balance_residual_j"].as_f64().unwrap();
            let legacy_exact = dstop["final_kinetic_energy_j"].as_f64().unwrap()
                / cut1p5["subjects"][idx]["diagnostics"]["final_kinetic_energy_j"].as_f64().unwrap();
            let legacy_solver = dstop["decay_ratio_after_stop"].as_f64().unwrap();

            eprintln!(
                "SQUALL_STATS {sid}: drift={drift} strain={strain:.5} acc={acc:.2} eg6_forced={eg6_f:.5} eg6_steady={eg6_s:.5} eg12={eg12:.5} pk6/12={pk6:.5}/{pk12:.5} spk6/12={spk6:.5}/{spk12:.5} res6={res6:.3e} res12={res12:.3e} winDecay240/480={win_dec:.5}/{win_dec480:.5} mechDrop={mech_drop:.4e} unforcedRes={unforced_res:.3e} | legacyExact={legacy_exact:.5}"
            );

            assert!((legacy_exact - legacy_solver).abs() < 1e-8);
            assert_eq!(ud["status"].as_str(), Some("valid"));
            assert_eq!(ud["init_window"]["start_index"].as_u64(), Some(75));
            assert_eq!(ud["init_window"]["end_index"].as_u64(), Some(98));
            assert_eq!(ud["final_window"]["start_index"].as_u64(), Some(169));
            assert_eq!(ud["final_window"]["end_index"].as_u64(), Some(192));
            assert!(mech_drop >= 0.0, "squall/{sid} mech_drop={mech_drop} < 0");
            assert!(win_dec <= 0.15, "squall/{sid} win_dec={win_dec:.5} > 0.15");
            assert!(win_dec480 <= 0.15, "squall/{sid} win_dec480={win_dec480:.5} > 0.15");
            assert!(
                unforced_res <= 2.5e-3 * mech_drop.abs().max(1e-3),
                "squall/{sid} unforced_res={unforced_res:.4e}"
            );
            assert!(eg6_s <= 1.25, "squall/{sid} steady 6s eg={eg6_s:.5} > 1.25");
            assert!(eg12 <= 1.25, "squall/{sid} forced 12s eg={eg12:.5} > 1.25");
            assert!(pk12 <= 1.25 * pk6.max(1e-12), "squall/{sid} pk12 grew: {pk6}->{pk12}");
            assert!(spk12 <= 1.25 * spk6.max(1e-12), "squall/{sid} spk12 grew: {spk6}->{spk12}");
        }
    }

    #[test]
    fn rev4_calm_gravity_relaxation_all_constructions() {
        // Exact Rust mirror of Codex rev3/codex/relaxation.mjs + isolate-calm.mjs:
        // mandatory §2 Control 2 gravity-only 4 s relaxation across all existing Rev 1–3
        // constructions (including fresh_corner_streamer with air ON and air OFF at 240/480/960/1920 Hz).
        // Exact unchanged limit: signed_balance_residual_j <= +1e-7 J (1e-4 * max(0, 1e-3)).
        let cases: Vec<(&str, &str, &str, [f64; 3], f64, Value)> = vec![
            (
                "standard",
                "mm",
                "+Z",
                [0.0, 0.0, -9.80665],
                1.225,
                json!([base_stem_subject(12), base_banner_subject(8, 5, "ccw")]),
            ),
            (
                "valance",
                "mm",
                "+Z",
                [0.0, 0.0, -9.80665],
                1.225,
                json!([
                    { "id": "unseen_pennant_stem", "kind": "anchored_stem", "root_pos": [350.0, -180.0, 0.0], "axis_dir": [0.258819, 0.0, 0.965926], "across_dir": [0.0, 1.0, 0.0], "length_m": 0.85, "segments": 14, "radius_base_m": 0.012, "radius_tip_m": 0.004, "mass_kg": 0.095, "bending_stiffness_nm2": 0.55, "damping_ratio": 0.08, "drag_coeff": 1.1, "skin_drag_coeff": 0.04, "lift_coeff": 0.15 },
                    { "id": "unseen_valance_banner", "kind": "anchored_banner", "origin": [-450.0, 220.0, 2100.0], "u_dir": [0.8, 0.6, 0.0], "v_dir": [0.0, 0.0, -1.0], "width_m": 1.35, "height_m": 0.45, "cols": 9, "rows": 4, "areal_density_kg_m2": 0.18, "pin_mode": "top_edge", "winding": "ccw" }
                ]),
            ),
            (
                "streamer",
                "mm",
                "+Z",
                [0.0, 0.0, -9.80665],
                1.225,
                json!([
                    { "id": "fresh_tall_reed", "kind": "anchored_stem", "root_pos": [-600.0, 400.0, 0.0], "axis_dir": [0.0, 0.173648, 0.984808], "across_dir": [1.0, 0.0, 0.0], "length_m": 1.65, "segments": 16, "radius_base_m": 0.022, "radius_tip_m": 0.007, "mass_kg": 0.31, "bending_stiffness_nm2": 2.8, "damping_ratio": 0.08, "drag_coeff": 1.15, "skin_drag_coeff": 0.04, "lift_coeff": 0.15 },
                    { "id": "fresh_corner_streamer", "kind": "anchored_banner", "origin": [500.0, -300.0, 1800.0], "u_dir": [0.6, -0.8, 0.0], "v_dir": [0.0, 0.0, -1.0], "width_m": 1.20, "height_m": 0.35, "cols": 10, "rows": 3, "areal_density_kg_m2": 0.16, "pin_mode": "hoist_corners", "winding": "ccw" }
                ]),
            ),
            (
                "custom_gate11",
                "m",
                "+Y",
                [0.0, -9.80665, 0.0],
                1.18,
                json!([
                    { "id": "holdout_tilted_mast", "kind": "anchored_stem", "root_pos": [-0.8, 0.25, 0.6], "axis_dir": [-0.20, 0.95, 0.24], "across_dir": [0.0, 0.0, 1.0], "length_m": 1.35, "segments": 15, "radius_base_m": 0.016, "radius_tip_m": 0.005, "mass_kg": 0.22, "bending_stiffness_nm2": 1.65, "damping_ratio": 0.07, "drag_coeff": 1.20, "skin_drag_coeff": 0.045, "lift_coeff": 0.20 },
                    { "id": "holdout_custom_sail", "kind": "anchored_banner", "origin": [0.45, 2.10, -0.35], "u_dir": [0.7071067811865475, 0.0, 0.7071067811865475], "v_dir": [0.1830127018922193, -0.9659258262890683, -0.1830127018922193], "width_m": 0.95, "height_m": 0.70, "cols": 7, "rows": 4, "areal_density_kg_m2": 0.24, "stretch_compliance": 2e-6, "shear_compliance": 8e-5, "bend_compliance": 1.5e-3, "damping_ratio": 0.065, "drag_coeff": 1.30, "skin_drag_coeff": 0.05, "lift_coeff": 0.28, "pin_mode": "custom", "pinned_indices": [0, 3, 32], "winding": "ccw" }
                ]),
            ),
            (
                "squall",
                "mm",
                "+Z",
                [0.0, 0.0, -9.80665],
                1.25,
                json!([
                    { "id": "unseen_squall_whip_stem", "kind": "anchored_stem", "preload_mode": "natural_rest", "root_pos": [200.0, 350.0, 0.0], "axis_dir": [-0.1500357128, 0.2000476171, 0.9682304668], "across_dir": [1.0, 0.0, 0.0], "length_m": 1.05, "segments": 12, "radius_base_m": 0.015, "radius_tip_m": 0.005, "mass_kg": 0.14, "bending_stiffness_nm2": 0.75, "damping_ratio": 0.08, "drag_coeff": 1.15, "skin_drag_coeff": 0.04, "lift_coeff": 0.15 },
                    { "id": "unseen_squall_tall_banner", "kind": "anchored_banner", "origin": [-300.0, -250.0, 1900.0], "u_dir": [-0.5, 0.8660254037844386, 0.0], "v_dir": [0.0, 0.0, -1.0], "width_m": 0.55, "height_m": 1.10, "cols": 5, "rows": 8, "areal_density_kg_m2": 0.20, "stretch_compliance": 1e-6, "shear_compliance": 1e-4, "bend_compliance": 2e-3, "damping_ratio": 0.06, "drag_coeff": 1.25, "skin_drag_coeff": 0.04, "lift_coeff": 0.15, "normal_viscous_speed_mps": 0.0, "pin_mode": "hoist_edge", "winding": "ccw" }
                ]),
            ),
        ];

        for (name, units, up_axis, grav, rho, subjects) in cases {
            let rates: &[f64] = if name == "streamer" {
                &[240.0, 480.0, 960.0, 1920.0]
            } else {
                &[240.0, 480.0]
            };
            let feedbacks: &[bool] = if name == "streamer" { &[true, false] } else { &[true] };
            for &fb in feedbacks {
                for &hz in rates {
                    if !fb && hz > 480.0 {
                        continue;
                    }
                    let res = run_json(json!({
                        "schema": WIND_REQUEST_SCHEMA,
                        "units": units,
                        "up_axis": up_axis,
                        "gravity_mps2": grav,
                        "duration_s": 4.0,
                        "dt_s": 1.0 / hz,
                        "sample_hz": 48,
                        "wind": {
                            "mean_mps": [0.0, 0.0, 0.0],
                            "air_density_kg_m3": rho,
                            "seed": 2026,
                            "gusts_enabled": false,
                            "gust_amplitude_mps": 0.0,
                            "gust_freq_hz": 0.58,
                            "turbulence_intensity": 0.0,
                            "aero_feedback_enabled": fb,
                            "forcing_stop_s": null
                        },
                        "subjects": subjects
                    }));
                    for idx in 0..2 {
                        let sid = res["subjects"][idx]["id"].as_str().unwrap();
                        let d = &res["subjects"][idx]["diagnostics"];
                        let b = &d["energy_budget"];
                        assert_eq!(
                            b["work_quadrature"].as_str(),
                            Some("midpoint_energy_momentum_applied_power")
                        );
                        audit_first_law_passivity(b)
                            .unwrap_or_else(|e| panic!("calm {name}/{sid} fb={fb} hz={hz}: {e}"));
                        let signed_res = b["signed_balance_residual_j"].as_f64().unwrap();
                        let fin_mech = b["final_mechanical_energy_j"].as_f64().unwrap();
                        let pos_w = b["positive_aero_body_work_j"].as_f64().unwrap();
                        let net_w = b["net_aero_body_work_j"].as_f64().unwrap();
                        let d_int = b["total_internal_dissipation_j"].as_f64().unwrap();
                        let acc = d["max_accel_g"].as_f64().unwrap();
                        let strain = d["max_strain"].as_f64().unwrap();
                        eprintln!(
                            "CALM_RELAX {name}/{sid} fb={fb} hz={hz}: res={signed_res:.6e} fin_mech={fin_mech:.6} net_w={net_w:.6} d_int={d_int:.6} acc={acc:.2} strain={strain:.5}"
                        );
                        assert!(
                            signed_res <= 1e-7,
                            "calm {name}/{sid} fb={fb} hz={hz} breached +1e-7 J: {signed_res:.6e}"
                        );
                        assert!(pos_w <= 1e-12, "calm {name}/{sid} received positive air work {pos_w:.6e}");
                        if !fb {
                            assert!(net_w.abs() <= 1e-15, "air-off {name}/{sid} had non-zero air work {net_w:.6e}");
                        }
                        assert!(acc <= 25.0, "calm {name}/{sid} fb={fb} hz={hz} max_accel_g={acc:.2} > 25");
                        assert!(strain <= 0.02, "calm {name}/{sid} fb={fb} hz={hz} max_strain={strain:.5} > 0.02");
                    }
                }
            }
        }
    }

    #[test]
    fn gate_13_rev4_frozen_gravity_and_wind_holdout() {
        // Fresh unseen gravity-relaxation + full-wind holdout frozen BEFORE any Rev 4 solver edit in
        // /private/tmp/bd-wave1-1219/rev4/fresh-gravity-wind-holdout.json (b0b7b406511e...)
        // Executed strictly AFTER Rev 4 solver code was frozen.
        let make_rev4 = |dur: f64,
                         dt_s: f64,
                         winding: &str,
                         gusts: bool,
                         mean_mps: [f64; 3],
                         aero_fb: bool,
                         stop_s: Value| {
            run_json(json!({
                "schema": WIND_REQUEST_SCHEMA,
                "units": "mm",
                "up_axis": "+Y",
                "gravity_mps2": [0.0, -9.80665, 0.0],
                "duration_s": dur,
                "dt_s": dt_s,
                "sample_hz": 48,
                "wind": {
                    "mean_mps": mean_mps,
                    "air_density_kg_m3": 1.21,
                    "seed": 4242,
                    "gusts_enabled": gusts,
                    "gust_amplitude_mps": 1.7,
                    "gust_freq_hz": 0.77,
                    "spatial_scale_m": 2.2,
                    "turbulence_intensity": 0.19,
                    "aero_feedback_enabled": aero_fb,
                    "forcing_stop_s": stop_s
                },
                "subjects": [
                    {
                        "id": "rev4_whip_mast",
                        "kind": "anchored_stem",
                        "preload_mode": "natural_rest",
                        "root_pos": [400.0, 150.0, -250.0],
                        "axis_dir": [0.2500820697, 0.9203020164, -0.3000984836],
                        "across_dir": [0.0, 0.0, 1.0],
                        "length_m": 1.40,
                        "segments": 14,
                        "radius_base_m": 0.017,
                        "radius_tip_m": 0.0055,
                        "mass_kg": 0.25,
                        "bending_stiffness_nm2": 1.90,
                        "damping_ratio": 0.075,
                        "drag_coeff": 1.18,
                        "skin_drag_coeff": 0.04,
                        "lift_coeff": 0.16
                    },
                    {
                        "id": "rev4_corner_pennant",
                        "kind": "anchored_banner",
                        "origin": [-350.0, 1950.0, 300.0],
                        "u_dir": [0.8191520443, 0.0, 0.5735764364],
                        "v_dir": [0.0, -1.0, 0.0],
                        "width_m": 0.90,
                        "height_m": 0.55,
                        "cols": 5,
                        "rows": 5,
                        "areal_density_kg_m2": 0.19,
                        "stretch_compliance": 1e-6,
                        "shear_compliance": 1e-4,
                        "bend_compliance": 2e-3,
                        "damping_ratio": 0.06,
                        "drag_coeff": 1.25,
                        "skin_drag_coeff": 0.04,
                        "lift_coeff": 0.22,
                        "normal_viscous_speed_mps": 0.0,
                        "pin_mode": "custom",
                        "pinned_indices": [0, 30],
                        "winding": winding
                    }
                ]
            }))
        };

        let w_mean = [3.1, -0.2, 2.8];
        let g240_on = make_rev4(4.0, 1.0 / 240.0, "ccw", false, [0.0, 0.0, 0.0], true, Value::Null);
        let g240_off = make_rev4(4.0, 1.0 / 240.0, "ccw", false, [0.0, 0.0, 0.0], false, Value::Null);
        let g480_on = make_rev4(4.0, 1.0 / 480.0, "ccw", false, [0.0, 0.0, 0.0], true, Value::Null);
        let r240 = make_rev4(4.0, 1.0 / 240.0, "ccw", true, w_mean, true, Value::Null);
        let r240_cw = make_rev4(4.0, 1.0 / 240.0, "cw", true, w_mean, true, Value::Null);
        let r480 = make_rev4(4.0, 1.0 / 480.0, "ccw", true, w_mean, true, Value::Null);
        let r960 = make_rev4(4.0, 1.0 / 960.0, "ccw", true, w_mean, true, Value::Null);
        let r1920 = make_rev4(4.0, 1.0 / 1920.0, "ccw", true, w_mean, true, Value::Null);
        let s6 = make_rev4(6.0, 1.0 / 240.0, "ccw", false, w_mean, true, Value::Null);
        let f6_240 = make_rev4(6.0, 1.0 / 240.0, "ccw", true, w_mean, true, Value::Null);
        let f6_480 = make_rev4(6.0, 1.0 / 480.0, "ccw", true, w_mean, true, Value::Null);
        let f12 = make_rev4(12.0, 1.0 / 240.0, "ccw", true, w_mean, true, Value::Null);
        let stop4_240 = make_rev4(4.0, 1.0 / 240.0, "ccw", true, w_mean, true, json!(1.5));
        let stop4_480 = make_rev4(4.0, 1.0 / 480.0, "ccw", true, w_mean, true, json!(1.5));
        let cut1p5 = make_rev4(1.5, 1.0 / 240.0, "ccw", true, w_mean, true, json!(1.5));

        // 1. Gravity-only relaxation controls (air ON 240/480 Hz + air OFF 240 Hz, exact <= +1e-7 J)
        for (lbl, r, fb) in [
            ("g240_on", &g240_on, true),
            ("g240_off", &g240_off, false),
            ("g480_on", &g480_on, true),
        ] {
            for idx in 0..2 {
                let sid = r["subjects"][idx]["id"].as_str().unwrap();
                let d = &r["subjects"][idx]["diagnostics"];
                let b = &d["energy_budget"];
                audit_first_law_passivity(b).unwrap_or_else(|e| panic!("rev4/{sid} {lbl}: {e}"));
                let signed_res = b["signed_balance_residual_j"].as_f64().unwrap();
                let fin_mech = b["final_mechanical_energy_j"].as_f64().unwrap();
                let net_w = b["net_aero_body_work_j"].as_f64().unwrap();
                let d_int = b["total_internal_dissipation_j"].as_f64().unwrap();
                let acc = d["max_accel_g"].as_f64().unwrap();
                let strain = d["max_strain"].as_f64().unwrap();
                eprintln!(
                    "REV4_CALM {sid} {lbl}: res={signed_res:.6e} fin_mech={fin_mech:.6} net_w={net_w:.6} d_int={d_int:.6} acc={acc:.2} strain={strain:.5}"
                );
                assert!(signed_res <= 1e-7, "rev4/{sid} {lbl} breached +1e-7 J: {signed_res:.6e}");
                assert!(b["positive_aero_body_work_j"].as_f64().unwrap() <= 1e-12);
                if !fb {
                    assert!(net_w.abs() <= 1e-15);
                }
                assert!(acc <= 25.0, "rev4/{sid} {lbl} acc={acc:.2}");
                assert!(strain <= 0.02, "rev4/{sid} {lbl} strain={strain:.5}");
            }
        }

        // 2. Winding parity <= 1e-12 m across all vertices & frames
        let vc = r240["subjects"][1]["vertex_frames"].as_array().unwrap();
        let vw = r240_cw["subjects"][1]["vertex_frames"].as_array().unwrap();
        let mut max_w = 0.0f64;
        for (a, b) in vc.iter().zip(vw.iter()) {
            for (pa, pb) in a["positions"].as_array().unwrap().iter().zip(b["positions"].as_array().unwrap().iter()) {
                max_w = max_w.max(vec3_of(pa).distance(vec3_of(pb)) * 0.001);
            }
        }
        assert!(max_w <= 1e-12, "Rev 4 pennant winding diff {max_w}");

        // 3. Calm-baseline wind increments
        let s_calm_fs = g240_on["subjects"][0]["tip_positions"].as_array().unwrap();
        let s_wind_fs = r240["subjects"][0]["tip_positions"].as_array().unwrap();
        let s_inc_mean: f64 = s_calm_fs[96..]
            .iter()
            .zip(s_wind_fs[96..].iter())
            .map(|(a, b)| vec3_of(a).distance(vec3_of(b)) * 0.001)
            .sum::<f64>()
            / ((s_calm_fs.len() - 96) as f64);
        let b_calm_fs = g240_on["subjects"][1]["vertex_frames"].as_array().unwrap();
        let b_wind_fs = r240["subjects"][1]["vertex_frames"].as_array().unwrap();
        let b_inc_mean: f64 = b_calm_fs[96..]
            .iter()
            .zip(b_wind_fs[96..].iter())
            .map(|(a, b)| vec3_of(&a["positions"][17]).distance(vec3_of(&b["positions"][17])) * 0.001)
            .sum::<f64>()
            / ((b_calm_fs.len() - 96) as f64);
        eprintln!("REV4_WIND_INC: stem_mean={s_inc_mean:.4}m pennant_mid_mean={b_inc_mean:.4}m");
        assert!(s_inc_mean > 0.03 && b_inc_mean > 0.03);

        // 4. Multi-frequency monotonic convergence (240/480 -> 480/960 -> 960/1920 Hz)
        let rel_stem = |a: &Value, b: &Value| -> f64 {
            let fa = a["subjects"][0]["tip_positions"].as_array().unwrap();
            let fb = b["subjects"][0]["tip_positions"].as_array().unwrap();
            let p0 = vec3_of(&fa[0]);
            let (ds, rs) = fa.iter().zip(fb.iter()).fold((0.0, 0.0), |(d, r), (x, y)| {
                (d + vec3_of(x).distance_squared(vec3_of(y)), r + vec3_of(x).distance_squared(p0))
            });
            (ds / rs.max(1e-9)).sqrt()
        };
        let rel_banner = |a: &Value, b: &Value, v_idx: usize| -> f64 {
            let fa = a["subjects"][1]["vertex_frames"].as_array().unwrap();
            let fb = b["subjects"][1]["vertex_frames"].as_array().unwrap();
            let p0 = vec3_of(&fa[0]["positions"][v_idx]);
            let (ds, rs) = fa.iter().zip(fb.iter()).fold((0.0, 0.0), |(d, r), (x, y)| {
                let px = vec3_of(&x["positions"][v_idx]);
                let py = vec3_of(&y["positions"][v_idx]);
                (d + px.distance_squared(py), r + px.distance_squared(p0))
            });
            (ds / rs.max(1e-9)).sqrt()
        };

        let s_l2 = [rel_stem(&r240, &r480), rel_stem(&r480, &r960), rel_stem(&r960, &r1920)];
        eprintln!("REV4_L2 rev4_whip_mast: 240/480={:.5} 480/960={:.5} 960/1920={:.5}", s_l2[0], s_l2[1], s_l2[2]);
        assert!(s_l2[0] <= 0.05 && s_l2[1] < s_l2[0] && s_l2[2] < s_l2[1]);

        for &(v_idx, v_lbl) in &[(5usize, "top_fly_corner"), (17usize, "mid_fly_edge"), (35usize, "bottom_fly_corner")] {
            let b_l2 = [rel_banner(&r240, &r480, v_idx), rel_banner(&r480, &r960, v_idx), rel_banner(&r960, &r1920, v_idx)];
            eprintln!("REV4_L2 rev4_corner_pennant_{v_lbl}(v{v_idx}): 240/480={:.5} 480/960={:.5} 960/1920={:.5}", b_l2[0], b_l2[1], b_l2[2]);
            assert!(
                b_l2[0] <= 0.05 && b_l2[1] < b_l2[0] && b_l2[2] < b_l2[1],
                "Rev 4 pennant {v_lbl} failed monotonic convergence: {b_l2:?}"
            );
        }

        // 5. Core invariants, passivity, 6s/12s boundedness, prefix checks, and uniform unforced decay
        for idx in 0..2 {
            let sid = r240["subjects"][idx]["id"].as_str().unwrap();
            for (lbl, r) in [
                ("r240", &r240),
                ("r480", &r480),
                ("r960", &r960),
                ("r1920", &r1920),
                ("s6", &s6),
                ("f6_240", &f6_240),
                ("f6_480", &f6_480),
                ("f12", &f12),
                ("stop4_240", &stop4_240),
                ("stop4_480", &stop4_480),
            ] {
                let d = &r["subjects"][idx]["diagnostics"];
                assert!(d["root_max_drift_m"].as_f64().unwrap() <= 1e-12);
                assert!(d["max_strain"].as_f64().unwrap() <= 0.02);
                assert!(d["max_accel_g"].as_f64().unwrap() <= 25.0, "rev4/{sid} {lbl} acc={}", d["max_accel_g"]);
                assert_eq!(vec3_of(&d["total_viscous_impulse_ns"]), V::ZERO);
                audit_first_law_passivity(&d["energy_budget"])
                    .unwrap_or_else(|e| panic!("rev4/{sid} {lbl}: {e}"));
            }

            if idx == 0 {
                assert_eq!(
                    &cut1p5["subjects"][0]["tip_positions"].as_array().unwrap()[..],
                    &stop4_240["subjects"][0]["tip_positions"].as_array().unwrap()[..73]
                );
                assert_eq!(
                    &f6_240["subjects"][0]["tip_positions"].as_array().unwrap()[..],
                    &f12["subjects"][0]["tip_positions"].as_array().unwrap()[..289]
                );
            } else {
                assert_eq!(
                    &cut1p5["subjects"][1]["vertex_frames"].as_array().unwrap()[..],
                    &stop4_240["subjects"][1]["vertex_frames"].as_array().unwrap()[..73]
                );
                assert_eq!(
                    &f6_240["subjects"][1]["vertex_frames"].as_array().unwrap()[..],
                    &f12["subjects"][1]["vertex_frames"].as_array().unwrap()[..289]
                );
            }

            let d6 = &f6_240["subjects"][idx]["diagnostics"];
            let ds6 = &s6["subjects"][idx]["diagnostics"];
            let d12 = &f12["subjects"][idx]["diagnostics"];
            let dstop = &stop4_240["subjects"][idx]["diagnostics"];
            let ud = &dstop["unforced_decay"];
            let ud480 = &stop4_480["subjects"][idx]["diagnostics"]["unforced_decay"];

            let eg6_f = d6["energy_growth_ratio"].as_f64().unwrap();
            let eg6_s = ds6["energy_growth_ratio"].as_f64().unwrap();
            let eg12 = d12["energy_growth_ratio"].as_f64().unwrap();
            let pk6 = d6["peak_kinetic_energy_j"].as_f64().unwrap();
            let pk12 = d12["peak_kinetic_energy_j"].as_f64().unwrap();
            let spk6 = d6["substep_peak_kinetic_energy_j"].as_f64().unwrap();
            let spk12 = d12["substep_peak_kinetic_energy_j"].as_f64().unwrap();
            let res6 = d6["energy_budget"]["signed_balance_residual_j"].as_f64().unwrap();
            let res12 = d12["energy_budget"]["signed_balance_residual_j"].as_f64().unwrap();
            let win_dec = ud["window_ke_decay_ratio"].as_f64().unwrap();
            let win_dec480 = ud480["window_ke_decay_ratio"].as_f64().unwrap();
            let mech_drop = ud["mechanical_energy_drop_j"].as_f64().unwrap();
            let unforced_res = ud["unforced_signed_balance_residual_j"].as_f64().unwrap();
            let unforced_res480 = ud480["unforced_signed_balance_residual_j"].as_f64().unwrap();
            let acc240 = r240["subjects"][idx]["diagnostics"]["max_accel_g"].as_f64().unwrap();
            let acc1920 = r1920["subjects"][idx]["diagnostics"]["max_accel_g"].as_f64().unwrap();
            let legacy_exact = dstop["final_kinetic_energy_j"].as_f64().unwrap()
                / cut1p5["subjects"][idx]["diagnostics"]["final_kinetic_energy_j"].as_f64().unwrap();

            eprintln!(
                "REV4_STATS {sid}: acc240/1920={acc240:.2}/{acc1920:.2} eg6_forced={eg6_f:.5} eg6_steady={eg6_s:.5} eg12={eg12:.5} pk6/12={pk6:.5}/{pk12:.5} spk6/12={spk6:.5}/{spk12:.5} res6={res6:.3e} res12={res12:.3e} winDecay240/480={win_dec:.5}/{win_dec480:.5} mechDrop={mech_drop:.4e} unforcedRes240/480={unforced_res:.3e}/{unforced_res480:.3e} | legacyExact={legacy_exact:.5}"
            );

            assert_eq!(ud["status"].as_str(), Some("valid"));
            assert!(mech_drop >= 0.0);
            assert!(win_dec <= 0.15 && win_dec480 <= 0.15);
            assert!(unforced_res <= 1e-7 && unforced_res480 <= 1e-7);
            assert!(eg6_s <= 1.25 && eg12 <= 1.25);
            assert!(pk12 <= 1.25 * pk6.max(1e-12) && spk12 <= 1.25 * spk6.max(1e-12));
        }
    }
}
