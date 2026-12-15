// Integer lattice hash and quintic interpolation. All coordinates are in
// metres before frequency scaling, independent of mesh resolution.
#[inline(always)]
pub(crate) fn hash(mut v: u32) -> u32 {
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846ca68b);
    v ^ (v >> 16)
}
#[inline(always)]
pub(crate) fn random(i: u32) -> f32 {
    (hash(i) >> 8) as f32 * (1.0 / 16777216.)
}
#[inline(always)]
fn cell(x: i32, z: i32, seed: u32) -> f32 {
    random((x as u32).wrapping_mul(0x9e3779b9) ^ (z as u32).wrapping_mul(0x6d2b79f5) ^ seed)
}
#[inline(always)]
pub(crate) fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
#[inline(always)]
pub(crate) fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}
#[inline(always)]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6. - 15.) + 10.)
}
#[inline(always)]
pub(crate) fn noise(x: f32, z: f32, seed: u32) -> f32 {
    let a = x.floor() as i32;
    let b = z.floor() as i32;
    let u = fade(x - a as f32);
    let v = fade(z - b as f32);
    let p = mix(cell(a, b, seed), cell(a + 1, b, seed), u);
    let q = mix(cell(a, b + 1, seed), cell(a + 1, b + 1, seed), u);
    mix(p, q, v)
}
pub(crate) fn relief(x: f32, z: f32, seed: u32, detail: f32) -> f32 {
    let mut u = x + 0.48 * (noise(x * 1.28, z * 1.28, seed ^ 36) - 0.5);
    let mut v = z + 0.48 * (noise(x * 1.28, z * 1.28, seed ^ 65) - 0.5);
    let mut w = 1.0;
    let mut sum = 0.;
    let mut ridge = 1.;
    for j in 0..7 {
        let n = 2. * noise(u, v, seed ^ j) - 1.;
        let h = 1. - n.abs();
        sum += w * ridge * (h * h - 0.34 + 0.22 * n);
        w *= 0.24 + detail * 0.49;
        ridge = 0.42 + 0.58 * h;
        (u, v) = (1.64 * u + 1.25 * v + 31., -1.25 * u + 1.64 * v + 17.);
    }
    sum
}
