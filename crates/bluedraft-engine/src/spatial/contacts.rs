//! Sparse, local registration for changing perspective. This does not infer a
//! camera trajectory, full-frame silhouette or metric speed from RGB images.
use super::audit::Audit;
use crate::{
    digest::sha256_hex,
    mesh::{load_glb_meshes, TriMesh},
    sample::AnimatedGlb,
};
use anyhow::{ensure, Context, Result};
use bluedraft_spatial::{
    intake,
    rolling::{islands, Assembly, Disc, Patch, Track},
    Observations,
};
use glam::DVec3 as V;
use serde_json::{json, Value};
use std::path::Path;

struct Projection<'a> {
    model: &'a Assembly,
    unit: f64,
    meshes: &'a [TriMesh],
}
impl<'a> Projection<'a> {
    fn new(a: &'a Assembly, span: f64, meshes: &'a [TriMesh]) -> Result<Self> {
        a.validate()?;
        ensure!(span > 0. && span.is_finite(), "invalid span");
        Ok(Self {
            model: a,
            unit: span / a.span,
            meshes,
        })
    }
    fn distance(&self, x: f64, y: f64, z: f64, d: V) -> f64 {
        let start = V::new(x - self.model.span * 0.5, y, z) * self.unit;
        self.meshes
            .iter()
            .filter_map(|m| m.raycast(start, d, f64::INFINITY).map(|v| v.0 / self.unit))
            .fold(f64::INFINITY, f64::min)
    }
    fn footprint(&self, x: f64, s: f64) -> f64 {
        let t = (self.model.depth * 0.19).min(0.94);
        self.distance(x, -1., s * 0.5 * (self.model.depth - t), V::Y) - 1.
    }
    fn inspect(&self, out: &mut Audit) {
        let a = self.model;
        let mut test = |ok: bool| {
            out.expected_samples += 1;
            out.missing_samples += usize::from(!ok);
        };
        for &x in &a.stations {
            for side in [-1., 1.] {
                for i in -4..=4 {
                    let dx = i as f64 * 0.2;
                    let y = self.footprint(x + dx, side);
                    test((y - 1. + (1. - dx * dx).sqrt()).abs() < 0.13);
                }
                for y in [0.39, 0.91, 1.49] {
                    test(self.distance(x, y, side * a.depth, -V::Z * side) < a.depth * 0.65);
                }
            }
        }
        let [p, q] = a.breaks;
        for ((l, r), h) in [(0., p), (p, q), (q, a.span)].into_iter().zip(a.levels) {
            for k in 1..=3 {
                let x = l + (r - l) * k as f64 * 0.25;
                let top = 30. - self.distance(x, 30., 0., -V::Y);
                test((h - top).abs() < 0.17);
            }
        }
        for pair in a.stations.windows(2) {
            for f in [0.45, 0.5, 0.55] {
                let x = (1. - f) * pair[0] + f * pair[1];
                out.open_checks += 1;
                out.blocked += usize::from(self.distance(x, 0.17, a.depth, -V::Z).is_finite());
            }
        }
    }
}
pub(super) fn structural(
    a: &Assembly,
    glb: &Path,
    rest: &[TriMesh],
    span: f64,
    out: &mut Audit,
) -> Result<()> {
    let projection = Projection::new(a, span, rest)?;
    projection.inspect(out);
    if a.animate {
        let bytes = std::fs::read(glb)?;
        let scene = AnimatedGlb::parse(&bytes)?;
        let clip = scene
            .clips()
            .into_iter()
            .find(|v| v.name.as_deref() == Some("seq_roll"))
            .context("rotation clip missing")?;
        ensure!(
            clip.channels >= a.stations.len() && clip.duration_s >= 1.99,
            "incomplete inferred rotation"
        );
        let mut player = scene.into_sampler(clip.index)?;
        let posed = super::film::pose(&mut player, 375)?;
        Projection::new(a, span, &posed)?.inspect(out);
        // A static clip, duplicated channel, wrong pivot or moving carrier
        // must not pass solely because the contact envelope stayed constant.
        let angle = std::f64::consts::TAU * 0.375 / 2.;
        let expected = glam::DQuat::from_rotation_z(angle);
        let mut changed = vec![false; a.stations.len()];
        ensure!(rest.len() == posed.len(), "mesh correspondence lost");
        for (m, p) in rest.iter().zip(&posed) {
            ensure!(m.verts.len() == p.verts.len(), "mesh topology changed");
            let Some((v, w)) = m
                .verts
                .iter()
                .zip(&p.verts)
                .find(|(v, w)| v.distance(**w) > 0.2 * projection.unit)
            else {
                continue;
            };
            let Some(i) = a.stations.iter().position(|&x| {
                let c = V::new(x - a.span * 0.5, 1., 0.) * projection.unit;
                (c + expected * (*v - c)).distance(*w) < 0.003 * projection.unit
            }) else {
                anyhow::bail!("rotation moved outside a recovered axis")
            };
            changed[i] = true;
        }
        ensure!(
            changed.iter().all(|&v| v),
            "stationary support in animated export"
        );
    }
    Ok(())
}

fn disc(t: &Track, n: usize, i: usize) -> Option<Disc> {
    if i == 0 {
        t.isolated
    } else {
        t.repeated.get(n - i - 1).copied()
    }
}
fn lerp(x: f64, y: f64, f: f64) -> f64 {
    x + (y - x) * f
}
fn landmark(l: &Patch, r: &Patch, f: f64, patches: &[Patch]) -> Option<f64> {
    let x = lerp(l.x(), r.x(), f);
    let y = lerp(l.y(), r.y(), f);
    let w = lerp(l.w(), r.w(), f);
    let h = lerp(l.h(), r.h(), f);
    patches
        .iter()
        .filter(|p| {
            p.affinity(l).max(p.affinity(r)) > 0.60
                && (0.38..2.2).contains(&(p.w() / w))
                && (0.38..2.2).contains(&(p.h() / h))
        })
        .map(|p| ((x - p.x()) / w).hypot((y - p.y()) / h))
        .min_by(f64::total_cmp)
}
// Median over three columns rejects isolated noise specks.
fn arc_edge(im: &image::GrayImage, x: f64, y: f64, r: f64) -> bool {
    let (x, y) = (x.round() as i32, y.round() as i32);
    let band = (0.2 * r).round().max(2.) as i32;
    let margin = (r * 0.15).round() as i32;
    if x < 1
        || x + 1 >= im.width() as i32
        || y < band + margin
        || y + band + margin >= im.height() as i32
    {
        return false;
    }
    let sample = |v: i32| {
        let mut row = [-1, 0, 1].map(|dx| im.get_pixel((x + dx) as u32, v as u32)[0] as i32);
        row.sort_unstable();
        row[1]
    };
    (-margin..=margin).any(|k| sample(y + k + band) - sample(y + k - band) >= 6)
}

pub(super) fn compare(
    a: &Assembly,
    obs: &Observations,
    span: f64,
    glb: &Path,
    path: &Path,
) -> Result<Value> {
    let (other, images) = intake::rasters(path, sha256_hex)?;
    let (rgb, _) = intake::color_bundle(path, &other, sha256_hex)?;
    ensure!(
        other.frames.windows(2).all(|p| p[0].time_ms < p[1].time_ms),
        "expected ordered timestamps"
    );
    let meshes = load_glb_meshes(glb, 1.)?;
    let actual = Projection::new(a, span, &meshes)?;
    let mut views = vec![];
    let mut seen = std::collections::BTreeSet::new();
    let mut supported = 0;
    let mut total = 0;
    let mut hits = 0;
    let mut attempts = 0;
    let mut good_views = 0;
    let mut contact_views = 0;
    let mut stations = vec![0usize; a.stations.len()];
    for ((frame, gray), color) in other.frames.iter().zip(images).zip(rgb) {
        let ms = frame.time_ms.context("missing time")?;
        ensure!(frame.size==a.size && seen.insert(frame.digest.clone())&&!obs.frames.iter().any(|v|v.time_ms==Some(ms)||v.digest==frame.digest),"verification view overlaps a fitting sample or repeated exposure, or uses different dimensions");
        let bracket = a
            .tracks
            .windows(2)
            .find(|p| p[0].time_ms < ms && p[1].time_ms > ms)
            .context("expected time strictly between fitting samples")?;
        let (l, r) = (&bracket[0], &bracket[1]);
        let f = (ms - l.time_ms) as f64 / (r.time_ms - l.time_ms) as f64;
        let patches = islands(&color);
        let mut errors = vec![];
        let mut matches = 0;
        for (u, v) in [(l.field, r.field), (l.end, r.end)]
            .into_iter()
            .filter_map(|(a, b)| a.zip(b))
        {
            let error = landmark(&u, &v, f, &patches);
            errors.push(error);
            matches += usize::from(error.is_some_and(|e| e <= 0.6));
        }
        hits += matches;
        attempts += errors.len();
        let (mut count, mut good) = (0, 0);
        for (i, &station) in a.stations.iter().enumerate() {
            let (Some(d), Some(e)) = (disc(l, a.stations.len(), i), disc(r, a.stations.len(), i))
            else {
                continue;
            };
            let radius = lerp(d.radius, e.radius, f);
            for k in -5..=5 {
                let dx = k as f64 * 0.18;
                let y = actual.footprint(station + dx, 1.);
                let col = lerp(d.x, e.x, f) + a.orientation as f64 * dx * radius;
                let row = lerp(d.y, e.y, f) + (1. - y) * radius;
                count += 1;
                let present = y.is_finite() && arc_edge(&gray, col, row, radius);
                good += usize::from(present);
                stations[i] += usize::from(present);
            }
        }
        supported += good;
        total += count;
        contact_views += usize::from(count > 0);
        let accurate = matches > 0 && good * 100 >= count * 55;
        good_views += usize::from(accurate);
        views.push(json!({"time_ms":ms,"normalized_patch_errors":errors,"arc_hits":good,"arc_samples":count,"supported":accurate}));
    }
    let ratio = supported as f64 / total.max(1) as f64;
    let passed = good_views * 3 >= views.len() * 2
        && hits * 3 >= attempts * 2
        && contact_views * 3 >= views.len() * 2
        && ratio >= 0.55
        && stations.iter().all(|&n| n >= 6);
    Ok(
        json!({"method":"held_out_local_rgb_contacts","views":views,"passed":passed,"passing_views":good_views,"arc_views":contact_views,"arc_support":ratio,"arc_hits":supported,"arc_samples":total,"arc_hits_per_station":stations,"patch_hits":hits,"patch_samples":attempts}),
    )
}
