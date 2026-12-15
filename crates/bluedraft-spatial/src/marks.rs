//! Screen-space evidence. These are review decisions, never sensor readings.
//! Positive strokes end where drawn. Negative strokes cut every run, including
//! inferred repetitions. Crossing lines create no kinematic relationship.
use anyhow::{ensure, Result};
use glam::DVec2 as P;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MarkKind {
    Edge,
    KeepOpen,
    Unknown,
    Lattice,
    Plate,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mark {
    pub kind: MarkKind,
    pub points_px: Vec<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius_px: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pitch_px: Option<f64>,
}
impl Mark {
    pub fn points(&self) -> Vec<P> {
        self.points_px.iter().copied().map(P::from).collect()
    }
    pub fn radius(&self) -> f64 {
        self.radius_px
            .unwrap_or(if self.kind == MarkKind::KeepOpen {
                2.
            } else {
                1.
            })
    }
}
fn edges(poly: &[P]) -> impl Iterator<Item = (P, P)> + '_ {
    poly.iter()
        .copied()
        .zip(poly.iter().copied().cycle().skip(1))
}
pub fn validate(marks: &[Mark], size: [u32; 2]) -> Result<()> {
    use MarkKind::*;
    ensure!(marks.len() <= 64, "at most 64 marks");
    for (i, m) in marks.iter().enumerate() {
        let n = m.points_px.len();
        ensure!(
            match m.kind {
                Plate => n == 3,
                Unknown | Lattice => (3..=32).contains(&n),
                _ => (2..=32).contains(&n),
            },
            "wrong point count for mark {}",
            i + 1
        );
        ensure!(
            m.points_px.iter().all(|p| p
                .iter()
                .zip(size)
                .all(|(&x, max)| (0.0..=max as f64).contains(&x))),
            "mark {} outside the working image",
            i + 1
        );
        ensure!(
            m.radius_px
                .is_none_or(|r| matches!(m.kind, Edge | KeepOpen | Plate) && r > 0. && r <= 64.),
            "invalid radius on mark {}",
            i + 1
        );
        ensure!(
            m.pitch_px
                .is_none_or(|r| m.kind == Lattice && (1.0..=256.).contains(&r)),
            "invalid pitch on mark {}",
            i + 1
        );
        let pts = m.points();
        ensure!(
            pts.windows(2).all(|p| p[0].distance(p[1]) > 1e-4),
            "repeated point in mark {}",
            i + 1
        );
        if matches!(m.kind, Lattice | Unknown | Plate) {
            ensure!(
                edges(&pts).map(|(a, b)| a.perp_dot(b)).sum::<f64>().abs() > 1e-4,
                "mark {} needs a nonzero area",
                i + 1
            );
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct Run {
    pub a: P,
    pub b: P,
    pub radius: f64,
    pub layer: usize,
    pub weave: i8,
}
#[derive(Debug, Clone)]
pub struct Panel {
    pub center: P,
    pub size: P,
    pub angle: f64,
    pub depth: f64,
    pub layer: usize,
}
#[derive(Debug, Clone, Default)]
pub struct Profile {
    pub runs: Vec<Run>,
    pub panels: Vec<Panel>,
    pub split_count: usize,
}

// Intersect an infinite line with a simple polygon. Keep ordered parameter
// pairs, including multiple intervals for concave outlines.
fn spans(poly: &[P], p: P, v: P) -> Vec<(f64, f64)> {
    let mut cuts = Vec::new();
    for (a, b) in edges(poly) {
        let u = v.perp_dot(a - p);
        let w = v.perp_dot(b - p);
        if (u > 0.) != (w > 0.) {
            cuts.push((a.lerp(b, u / (u - w)) - p).dot(v));
        }
    }
    cuts.sort_by(f64::total_cmp);
    cuts.chunks_exact(2).map(|s| (s[0], s[1])).collect()
}
fn capsule(cuts: &mut Vec<(f64, f64)>, p: P, v: P, a: P, b: P, r: f64) {
    let side = (b - a).normalize_or_zero().perp() * r;
    cuts.extend(spans(&[a - side, b - side, b + side, a + side], p, v));
    for q in [a, b] {
        let off = q - p;
        let h = r * r - v.perp_dot(off).powi(2);
        if h > 0. {
            let mid = v.dot(off);
            cuts.push((mid - h.sqrt(), mid + h.sqrt()));
        }
    }
}

/// Return run fragments outside every protected capsule and unknown polygon.
/// Inflate the removed interval by the bar radius so a thick bar cannot bridge it.
fn clipped(r: &Run, masks: &[(Vec<P>, Option<f64>)]) -> Vec<Run> {
    let mut cuts = Vec::new();
    let len = r.a.distance(r.b);
    let v = (r.b - r.a).normalize_or_zero();
    for (pts, width) in masks {
        let pad = width.unwrap_or(0.) + r.radius + 0.015;
        let n = if width.is_none() {
            cuts.extend(spans(pts, r.a, v));
            pts.len()
        } else {
            pts.len() - 1
        };
        for (a, b) in edges(pts).take(n) {
            capsule(&mut cuts, r.a, v, a, b, pad);
        }
    }
    cuts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut start: f64 = 0.;
    let mut out = vec![];
    for (lo, hi) in cuts.into_iter().chain([(len, len)]) {
        // A generated strand shorter than its diameter is a cutting
        // sliver. Preserve explicitly observed short edges independently.
        let min_len = if r.weave == 0 { 1e-5 } else { r.radius * 2. };
        if lo.min(len) - start > min_len {
            out.push(Run {
                a: r.a + v * start,
                b: r.a + v * lo.min(len),
                ..r.clone()
            });
        }
        start = start.max(hi);
        if start >= len {
            break;
        }
    }
    out
}

pub fn fit(marks: &[Mark], size: [u32; 2]) -> Result<Profile> {
    use MarkKind::*;
    validate(marks, size)?;
    let masks: Vec<_> = marks
        .iter()
        .filter(|m| matches!(m.kind, KeepOpen | Unknown))
        .map(|m| (m.points(), (m.kind == KeepOpen).then(|| m.radius())))
        .collect();
    let mut raw = vec![];
    let mut out = Profile::default();
    for (layer, m) in marks.iter().enumerate() {
        let pts = m.points();
        match m.kind {
            Edge => {
                for w in pts.windows(2) {
                    raw.push(Run {
                        a: w[0],
                        b: w[1],
                        radius: m.radius(),
                        layer,
                        weave: 0,
                    });
                }
            }
            Lattice => {
                let pitch = m.pitch_px.unwrap_or(6.);
                for weave in [-1, 1] {
                    let v = P::new(1., weave as f64).normalize();
                    let n = v.perp();
                    let (lo, hi) = pts
                        .iter()
                        .map(|p| p.dot(n))
                        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), s| {
                            (l.min(s), h.max(s))
                        });
                    let step = pitch / std::f64::consts::SQRT_2;
                    let count = ((hi - lo) / step).ceil() as usize;
                    ensure!(count <= 1024, "too many repetitions, increase pitch");
                    for i in 0..count {
                        let origin =
                            n * ((lo + hi) * 0.5 + (i as f64 - (count - 1) as f64 * 0.5) * step);
                        for (a, b) in spans(&pts, origin, v) {
                            if b - a > pitch * 0.22 {
                                raw.push(Run {
                                    a: origin + v * a,
                                    b: origin + v * b,
                                    radius: pitch * 0.035,
                                    layer,
                                    weave,
                                });
                            }
                        }
                    }
                }
            }
            Plate => {
                let axis = pts[1] - pts[0];
                let high = axis.normalize().perp();
                let h = high.dot(pts[2] - pts[0]);
                out.panels.push(Panel {
                    center: (pts[0] + pts[1] + high * h) * 0.5,
                    size: P::new(axis.length(), h.abs()),
                    angle: axis.y.atan2(axis.x).to_degrees(),
                    depth: m.radius() * 2.,
                    layer,
                });
            }
            _ => {}
        }
        ensure!(
            raw.len() <= 4096,
            "too many strokes, increase pattern spacing"
        );
    }
    ensure!(
        raw.len() * masks.iter().map(|m| m.0.len()).sum::<usize>() <= 500_000,
        "too many intersections. Split into several drafts"
    );
    for r in raw {
        let survivors = clipped(&r, &masks);
        if survivors.len() != 1
            || survivors[0].a.distance(r.a) > 1e-5
            || survivors[0].b.distance(r.b) > 1e-5
        {
            out.split_count += 1;
        }
        out.runs.extend(survivors);
        ensure!(out.runs.len() <= 4096, "too many fragments");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gap_survives_gauge_and_change_of_direction() {
        let data = r#"[{"kind":"edge","points_px":[[0,10],[80,10]],"radius_px":3},{"kind":"keep_open","points_px":[[40,15],[40,0]],"radius_px":2}]"#;
        let p = fit(&serde_json::from_str::<Vec<_>>(data).unwrap(), [100, 30]).unwrap();
        assert_eq!(p.split_count, 1);
        assert_eq!(p.runs.len(), 2);
        assert!(p.runs[0].b.x < 35. && p.runs[1].a.x > 45.);
    }
    #[test]
    fn unknown_removes_infill_without_adding_a_boundary() {
        let data = r#"[{"kind":"lattice","points_px":[[0,0],[80,0],[80,40],[0,40]]},{"kind":"unknown","points_px":[[20,0],[30,0],[30,40],[20,40]]}]"#;
        let p = fit(&serde_json::from_str::<Vec<_>>(data).unwrap(), [80, 40]).unwrap();
        assert!(p.split_count > 1 && p.runs.len() > 10);
        assert!(p
            .runs
            .iter()
            .all(|r| r.weave != 0 && (r.a.x.min(r.b.x) >= 30. || r.a.x.max(r.b.x) <= 20.)));
    }
}
