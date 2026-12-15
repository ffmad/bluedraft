//! Registered axial depth (u16 millimetres). +X right, +Y down, +Z forward.
//! A surface return near a region and a ray crossing it are distinct facts.
use super::round;
use crate::validate_id;
use anyhow::{ensure, Result};
use glam::{DMat3, DVec3 as V};
use image::{ImageBuffer, Luma, RgbImage};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

type Depth = ImageBuffer<Luma<u16>, Vec<u16>>;
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Region {
    pub id: String,
    pub min_m: [f64; 3],
    pub max_m: [f64; 3],
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Visibility {
    pub region: Region,
    pub rays: usize,
    pub hits: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Plane {
    pub normal: [f64; 3],
    pub offset_m: f64,
    pub inliers: usize,
    pub mae_m: f64,
}

// A rectangle in the camera bundle's world coordinates. The two extent
// vectors are u * size_m[0] and v * size_m[1]. No thickness is measured.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Patch {
    pub plane: usize,
    pub center_m: [f64; 3],
    pub u: [f64; 3],
    pub v: [f64; 3],
    pub size_m: [f64; 2],
    pub rays: usize,
    /// Distinct camera centres, rounded to centimetres. Turning in place
    /// does not establish a second spatial baseline.
    pub views: usize,
    /// Normal toward the cameras when every contributing view is on
    /// the same side. A two-sided sheet has no preferred extrusion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub toward_camera: Option<[f64; 3]>,
    /// Shadow/highlight-rejected median sRGB sampled from contributing capture frames.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_rgb: Option<[u8; 3]>,
}

/// Bounded spatial proxy volume clustered from residual non-planar depth returns
/// (furniture, columns, fixtures). Explicitly a proxy — never claimed as detailed geometry.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ObjectProxy {
    pub id: String,
    pub min_m: [f64; 3],
    pub max_m: [f64; 3],
    pub rays: usize,
    pub views: usize,
    pub cylindrical_score: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_rgb: Option<[u8; 3]>,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DepthReport {
    pub planes: Vec<Plane>,
    pub regions: Vec<Visibility>,
    pub frame_count: usize,
    pub valid_rays: usize,
    pub compared: usize,
    pub conflicts: usize,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub unique_frames: usize,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub viewpoints: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conflict_regions: Vec<Region>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub patches: Vec<Patch>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub openings: Vec<Patch>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unknown: Vec<Patch>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub objects: Vec<ObjectProxy>,
}

impl DepthReport {
    /// Calibrated units alone cannot establish measurable surface support.
    pub fn supported(&self) -> bool {
        self.valid_rays >= 32
            && self.patches.iter().any(|p| {
                p.rays >= 32 && p.views > 0 && p.size_m.iter().all(|s| s.is_finite() && *s > 0.)
            })
    }
}
mod bounds;
mod planes;

// Reproject a deterministic sample drawn from all previous observations.
// The larger retained sample preserves local shape for surface bounds.
const MAX_HISTORY: usize = 524_288;
const MAX_COMPARISONS: usize = 24_576;

#[derive(Clone, Copy)]
struct Ray {
    origin: V,
    point: V,
    view: u16,
    epoch: u16,
    rgb: Option<[u8; 3]>,
}

// Equality on all sampled returns, calibration, resolution and pose.
// The intake caps at 1,200 frames with <=144² u16 samples per key.
type FrameKey = ([u32; 2], Vec<u64>, Vec<u16>);
#[derive(Default)]
pub(crate) struct Survey {
    regions: Vec<Visibility>,
    history: Vec<Ray>,
    centres: BTreeMap<[i64; 3], u16>,
    frames: usize,
    seen: BTreeMap<FrameKey, u16>,
    rays: usize,
    compared: usize,
    conflicts: usize,
    contradicted: Vec<V>,
}

impl Survey {
    pub(crate) fn new(regions: Vec<Region>) -> Result<Self> {
        ensure!(regions.len() <= 128, "too many regions");
        let mut ids = BTreeSet::new();
        for r in &regions {
            validate_id(&r.id)?;
            ensure!(
                ids.insert(&r.id) && V::from(r.min_m).cmplt(V::from(r.max_m)).all(),
                "invalid region {}",
                r.id
            );
        }
        Ok(Self {
            regions: regions
                .into_iter()
                .map(|region| Visibility {
                    region,
                    rays: 0,
                    hits: 0,
                })
                .collect(),
            ..Default::default()
        })
    }
    pub(crate) fn integrate(&mut self, im: &Depth, k: [f64; 4], pose: [[f64; 4]; 4]) -> Result<()> {
        self.integrate_with_rgb(im, None, k, pose)
    }

    pub(crate) fn integrate_with_rgb(
        &mut self,
        im: &Depth,
        rgb: Option<&RgbImage>,
        k: [f64; 4],
        pose: [[f64; 4]; 4],
    ) -> Result<()> {
        let [fx, fy, cx, cy] = k;
        let (w, h) = im.dimensions();
        ensure!(
            fx > 0. && fy > 0. && (0.0..=w as f64).contains(&cx) && (0.0..=h as f64).contains(&cy),
            "invalid depth intrinsics"
        );
        let col = |i| V::new(pose[0][i], pose[1][i], pose[2][i]);
        let rot = DMat3::from_cols(col(0), col(1), col(2));
        let o = col(3);
        ensure!(
            pose[3] == [0., 0., 0., 1.]
                && (rot.transpose() * rot).abs_diff_eq(DMat3::IDENTITY, 0.001)
                && rot.determinant() > 0.,
            "expected rigid camera_to_world"
        );
        self.frames += 1;
        let stride = w.max(h).div_ceil(144).max(1) as usize;
        let mut key = (
            [w, h],
            k.into_iter()
                .chain(pose.into_iter().flatten())
                .map(|x| if x == 0. { 0 } else { x.to_bits() })
                .collect(),
            vec![],
        );
        for v in (0..h).step_by(stride) {
            for u in (0..w).step_by(stride) {
                key.2.push(im[(u, v)][0]);
            }
        }
        // An exact duplicate contributes no new support. It can still
        // contradict a nearer return acquired since the last visit.
        let epoch = u16::try_from(self.seen.len() + 1)?;
        let since = if let Some(last) = self.seen.get_mut(&key) {
            if *last == epoch - 1 {
                return Ok(());
            }
            std::mem::replace(last, epoch - 1)
        } else {
            self.seen.insert(key, epoch);
            0
        };
        let count = self.centres.len() as u16;
        let view = *self
            .centres
            .entry(o.to_array().map(|x| (x * 100.).round() as i64))
            .or_insert(count);
        let step = self.history.len().div_ceil(MAX_COMPARISONS).max(1);
        let inv = rot.transpose();
        for ray in self.history.iter().step_by(step) {
            if ray.epoch <= since {
                continue;
            }
            let p = inv * (ray.point - o);
            if p.z <= 0. {
                continue;
            }
            let (u, v) = (fx * p.x / p.z + cx, fy * p.y / p.z + cy);
            if !(0.0..w as f64).contains(&u) || !(0.0..h as f64).contains(&v) {
                continue;
            }
            // A foreground occluder or a missing neighbour cannot prove a
            // contradiction. Require the whole interpolation footprint free.
            let x = u.floor() as u32;
            let y = v.floor() as u32;
            let xx = (u.ceil() as u32).min(w - 1);
            let yy = (v.ceil() as u32).min(h - 1);
            let z = im[(x, y)][0]
                .min(im[(xx, y)][0])
                .min(im[(x, yy)][0])
                .min(im[(xx, yy)][0]);
            if z == 0 {
                continue;
            }
            self.compared += 1;
            if z as f64 * 0.001 - p.z > 0.05 + 0.02 * p.z {
                // Grazing rays and depth discontinuities can produce large
                // pixel-quantization error even for a static surface.
                let margin = 0.05 + 0.02 * p.z;
                let ambiguous = (y.saturating_sub(1)..=(yy + 1).min(h - 1)).any(|v| {
                    (x.saturating_sub(1)..=(xx + 1).min(w - 1)).any(|u| {
                        let local = im[(u, v)][0] as f64 * 0.001;
                        local <= p.z + margin || (local - z as f64 * 0.001).abs() > margin
                    })
                });
                if ambiguous {
                    continue;
                }
                self.conflicts += 1;
                retain(&mut self.contradicted, ray.point, self.conflicts, 16_384);
            }
        }
        if since > 0 {
            return Ok(());
        }
        for v in (0..h).step_by(stride) {
            for u in (0..w).step_by(stride) {
                let z = im[(u, v)][0] as f64 * 0.001;
                if z == 0. {
                    continue;
                }
                let d = rot * V::new((u as f64 - cx) / fx, (v as f64 - cy) / fy, 1.) * z;
                let p = o + d;
                ensure!(
                    p.is_finite() && p.abs().max_element() < 1e8,
                    "depth projects outside local coordinates"
                );
                self.rays += 1;
                let sample_rgb = rgb.map(|c| {
                    let (rw, rh) = c.dimensions();
                    let ru = ((u as u64 * rw as u64) / (w as u64).max(1)).min(rw.saturating_sub(1) as u64) as u32;
                    let rv = ((v as u64 * rh as u64) / (h as u64).max(1)).min(rh.saturating_sub(1) as u64) as u32;
                    c[(ru, rv)].0
                });
                retain(
                    &mut self.history,
                    Ray {
                        origin: o,
                        point: p,
                        view,
                        epoch,
                        rgb: sample_rgb,
                    },
                    self.rays,
                    MAX_HISTORY,
                );
                for r in &mut self.regions {
                    let lo = V::from(r.region.min_m);
                    let hi = V::from(r.region.max_m);
                    if p.cmpge(lo).all() && p.cmple(hi).all() {
                        r.hits += 1;
                    }
                    if intersects(o, d, lo, hi) {
                        r.rays += 1;
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn integrate_point_cloud(&mut self, points: &[(V, Option<[u8; 3]>)]) -> Result<()> {
        ensure!(points.len() >= 32, "scan requires at least 32 valid points");
        self.frames += 1;
        let epoch = (self.seen.len() + 1) as u16;
        self.seen.insert(([1, 1], vec![self.frames as u64], vec![]), epoch);
        let view = *self.centres.entry([0, 0, 0]).or_insert(0);
        for &(p, rgb) in points {
            if !p.is_finite() || p.abs().max_element() >= 1e8 {
                continue;
            }
            self.rays += 1;
            // Epistemic rule: mesh/point-cloud scans carry no camera ray-origin traversal
            // history, so `origin == point` prevents fabricating `Through` openings or
            // one-sided `toward_camera` extrusion bias.
            retain(
                &mut self.history,
                Ray {
                    origin: p,
                    point: p,
                    view,
                    epoch,
                    rgb,
                },
                self.rays,
                MAX_HISTORY,
            );
        }
        Ok(())
    }

    pub(crate) fn report(self) -> Option<DepthReport> {
        if self.frames == 0 && self.regions.is_empty() {
            return None;
        }
        let planes = planes::fit(&self.history);
        let mut report = DepthReport {
            planes,
            regions: self.regions,
            frame_count: self.frames,
            unique_frames: self.seen.len(),
            viewpoints: self.centres.len(),
            valid_rays: self.rays,
            compared: self.compared,
            conflicts: self.conflicts,
            conflict_regions: cluster(self.contradicted),
            patches: vec![],
            openings: vec![],
            unknown: vec![],
            objects: vec![],
        };
        bounds::extract(&mut report, &self.history);
        Some(report)
    }
}

fn retain<T>(values: &mut Vec<T>, value: T, total: usize, max: usize) {
    if values.len() < max {
        values.push(value)
    } else {
        let at = mix(total as u64) as usize % total;
        if at < max {
            values[at] = value;
        }
    }
}

fn cluster(points: Vec<V>) -> Vec<Region> {
    // Link adjacent 20 cm buckets, report the measured extent, not voxel centres.
    let mut grid = BTreeMap::new();
    for p in points {
        let key = (p * 5.).floor().to_array().map(|x| x as i32);
        let cell = grid.entry(key).or_insert((p, p, 0usize));
        cell.0 = cell.0.min(p);
        cell.1 = cell.1.max(p);
        cell.2 += 1;
    }
    let mut groups = vec![];
    while let Some(([x, y, z], (mut lo, mut hi, mut n))) = grid.pop_first() {
        let mut todo = vec![[x, y, z]];
        while let Some([a, b, c]) = todo.pop() {
            for x in a - 1..=a + 1 {
                for y in b - 1..=b + 1 {
                    for z in c - 1..=c + 1 {
                        if let Some((l, h, m)) = grid.remove(&[x, y, z]) {
                            lo = lo.min(l);
                            hi = hi.max(h);
                            n += m;
                            todo.push([x, y, z]);
                        }
                    }
                }
            }
        }
        if n >= 4 {
            groups.push((lo, hi, n));
        }
    }
    groups.sort_by_key(|(_, _, n)| std::cmp::Reverse(*n));
    groups
        .into_iter()
        .take(32)
        .enumerate()
        .map(|(i, (lo, hi, _))| Region {
            id: format!("conflict_{}", i + 1),
            min_m: (lo - V::splat(0.001)).to_array().map(round),
            max_m: (hi + V::splat(0.001)).to_array().map(round),
        })
        .collect()
}
fn intersects(o: V, d: V, lo: V, hi: V) -> bool {
    let (mut t0, mut t1) = (0f64, 1f64);
    for i in 0..3 {
        if d[i].abs() < 1e-10 {
            if o[i] < lo[i] || o[i] > hi[i] {
                return false;
            }
        } else {
            let a = (lo[i] - o[i]) / d[i];
            let b = (hi[i] - o[i]) / d[i];
            t0 = t0.max(a.min(b));
            t1 = t1.min(a.max(b));
        }
    }
    t0 <= t1
}

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests;
