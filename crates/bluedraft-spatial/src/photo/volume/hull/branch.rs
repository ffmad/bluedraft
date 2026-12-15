//! Continue persistent walls through an attachment. At a join two separate
//! silhouettes merge in each view. Fitting a new section around both makes a
//! false shelf. Require a stable main interval and a much smaller return on
//! the same side over many rows, independently in both cameras.
use super::{Support, Vec2};
#[derive(Clone, Copy)]
struct Wall {
    middle: f32,
    radius: f32,
    sign: f32,
    gauge: f32,
}
fn spans(row: &[Support]) -> impl Iterator<Item = (f32, f32)> + '_ {
    row.iter()
        .enumerate()
        .filter(|(_, s)| s.radius > 0. && s.offset == 0.5 - s.radius)
        .map(|(i, s)| (i as f32 + s.radius - 0.5, s.radius))
}
fn median(v: &mut [f32]) -> f32 {
    v.sort_unstable_by(f32::total_cmp);
    v[v.len() / 2]
}
impl Wall {
    fn detect(grid: &[Support], n: usize) -> Option<Self> {
        let h = grid.len() / n;
        let mut main = Vec::new();
        let mut gauge = Vec::new();
        let mut direction = 0.;
        for row in grid.chunks_exact(n) {
            let mut intervals = spans(row);
            let Some(a) = intervals.next() else { continue };
            if a.1 < 1. {
                continue;
            }
            let Some(b) = intervals.next() else {
                main.push(a);
                continue;
            };
            if intervals.next().is_some() {
                continue;
            }
            let (a, b) = if a.1 > b.1 { (a, b) } else { (b, a) };
            if a.1 > 0.20 * n as f32 && b.1 * 2.9 < a.1 {
                main.push(a);
                direction += (b.0 - a.0).signum();
                gauge.push(b.1);
            }
        }
        if main.len() * 4 < h * 3
            || gauge.len() * 7 < h
            || direction.abs() < 0.9 * gauge.len() as f32
        {
            return None;
        }
        let mut radii: Vec<_> = main.iter().map(|a| a.1).collect();
        let mut centres: Vec<_> = main.iter().map(|a| a.0).collect();
        // Slightly prefer the interrupted wall to a row spanning both parts.
        let radius = median(&mut radii);
        let middle = median(&mut centres);
        if main
            .iter()
            .filter(|a| (a.1 - radius).abs() + (a.0 - middle).abs() < radius * 0.15)
            .count()
            * 2
            < h
        {
            return None;
        }
        Some(Self {
            middle,
            radius,
            sign: direction.signum(),
            gauge: median(&mut gauge),
        })
    }
    fn at(self, row: &[Support]) -> Option<[f32; 4]> {
        let (c, r) = spans(row).max_by(|a, b| a.1.total_cmp(&b.1))?;
        let length = spans(row)
            .map(|(c, r)| self.sign * (c - self.middle) + r)
            .fold(0., f32::max);
        // Preserve end caps and the side opposite the join.
        let back = self.sign * (c - self.middle) - r;
        let end = (self.sign * (c - self.middle) + r).min(self.radius);
        let adjust = |v: f32| {
            if (v.abs() - self.radius).abs() < 0.15 * self.radius {
                0.25 * v + 0.75 * v.signum() * self.radius
            } else {
                v
            }
        };
        let (back, end) = (adjust(back), adjust(end));
        Some([
            self.middle + self.sign * 0.5 * (end + back),
            0.5 * (end - back),
            self.middle + self.sign * length,
            length - self.radius,
        ])
    }
}

pub(super) struct Attachment(Wall, Wall);
impl Attachment {
    pub(super) fn find(a: &[Support], w: usize, b: &[Support], d: usize) -> Option<Self> {
        Some(Self(Wall::detect(a, w)?, Wall::detect(b, d)?))
    }
    pub(super) fn slice(&self, a: &[Support], b: &[Support]) -> Option<Slice> {
        let ([x, r, u, dx], [z, s, v, dz]) = (self.0.at(a)?, self.1.at(b)?);
        if r < 2. || s < 2. || dx.max(dz) < 1. {
            return None;
        }
        let centre = Vec2::new(x, z);
        let radii = Vec2::new(r, s);
        let g = (0.5 * (self.0.gauge + self.1.gauge)).max(1.);
        let tip = Vec2::new(u - self.0.sign * g, v - self.1.sign * g);
        let axis = (tip - centre).normalize_or_zero();
        // Stop inside the supporting wall. Masks still clip every voxel,
        // including the negative space between the return and the wall.
        let separated = spans(a).count() > 1 || spans(b).count() > 1;
        let origin = if separated {
            tip
        } else {
            centre + axis * 0.6 * r.min(s)
        };
        let line = tip - origin;
        Some(Slice {
            centre,
            radii,
            g,
            origin,
            line,
            inv: 1. / line.length_squared().max(0.1),
        })
    }
}
pub(super) struct Slice {
    centre: Vec2,
    radii: Vec2,
    g: f32,
    origin: Vec2,
    line: Vec2,
    inv: f32,
}
impl Slice {
    pub(super) fn distance(&self, p: Vec2) -> f32 {
        let wall = (1. - ((p - self.centre) / self.radii).length()) * self.radii.min_element();
        let t = ((p - self.origin).dot(self.line) * self.inv).clamp(0., 1.);
        let projection = self.origin + self.line * t;
        wall.max(self.g - (p - projection).length())
    }
}

#[test]
fn a_local_join_does_not_widen_the_whole_wall_or_bridge_the_hole() {
    fn image(second: bool) -> Vec<Support> {
        let mut v = vec![Support::default(); 64 * 32];
        for y in 0..32 {
            let runs = if second && (9..22).contains(&y) {
                vec![2..43, 54..61]
            } else if second && (6..25).contains(&y) {
                vec![2..61]
            } else {
                vec![2..43]
            };
            for run in runs {
                let radius = run.len() as f32 * 0.5;
                let start = run.start;
                for x in run {
                    v[x + 64 * y] = Support {
                        radius,
                        offset: (x - start) as f32 + 0.5 - radius,
                        ..Default::default()
                    };
                }
            }
        }
        v
    }
    let a = image(true);
    let b = image(false);
    assert!(Attachment::find(&a, 64, &b, 64).is_none());
    let branch = Attachment::find(&a, 64, &a, 64).unwrap();
    let section = |y: usize| {
        let row = &a[y * 64..(y + 1) * 64];
        branch.slice(row, row).unwrap()
    };
    let join = section(8);
    assert!(join.distance(Vec2::splat(44.)) > 0.);
    assert!(join.distance(Vec2::new(49., 22.)) < 0.);
    let gap = section(14);
    assert!(gap.distance(Vec2::splat(44.)) < 0.);
    assert!(gap.distance(Vec2::splat(57.)) > 0.);
}
