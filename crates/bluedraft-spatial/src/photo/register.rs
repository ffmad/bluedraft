//! Local, upright photo registration. The mask controls where to sample the
//! detail. A small amount of surrounding context helps separate similar regions.
use glam::{UVec3, Vec3};
use image::{GrayImage, RgbImage};

#[derive(Clone, Copy, Debug)]
pub struct Match {
    /// Normalized left, top, right and bottom edges in the scene.
    pub rect: [f32; 4],
    /// Heuristic similarity in [0, 1].
    pub score: f32,
    /// Score gap to the best spatially distinct candidate.
    pub margin: f32,
}

#[derive(Clone, Copy)]
struct Window {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

fn bounds(mask: &GrayImage) -> Option<Window> {
    let (mut x, mut y) = mask.dimensions();
    let (mut r, mut b) = (0, 0);
    let mut count = 0usize;
    for (u, v, p) in mask.enumerate_pixels() {
        if p[0] >= 128 {
            count += 1;
            x = x.min(u);
            y = y.min(v);
            r = r.max(u + 1);
            b = b.max(v + 1);
        }
    }
    (count >= 16 && r - x >= 4 && b - y >= 4).then(|| Window {
        x: x as i32,
        y: y as i32,
        w: (r - x) as i32,
        h: (b - y) as i32,
    })
}

// Brightness and two opponent channels. Separate chromatic detail from
// common changes in illumination.
fn features(rgb: Vec3) -> Vec3 {
    Vec3::new(
        0.25 * (rgb.x + 2.0 * rgb.y + rgb.z),
        0.8 * (rgb.x - rgb.z),
        rgb.y - 0.5 * (rgb.x + rgb.z),
    )
}

struct Scene {
    sum: Vec<UVec3>,
    stride: usize,
    w: i32,
    h: i32,
}

impl Scene {
    // A summed-area table gives an anti-aliased cell average at any scale.
    fn new(im: &RgbImage) -> Self {
        let (w, h) = im.dimensions();
        let stride = w as usize + 1;
        let mut sum = vec![UVec3::ZERO; stride * (h as usize + 1)];
        for (y, row) in im.rows().enumerate() {
            let mut run = UVec3::ZERO;
            for (x, p) in row.enumerate() {
                run += UVec3::from_array(p.0.map(u32::from));
                let i = (y + 1) * stride + x + 1;
                sum[i] = sum[i - stride] + run;
            }
        }
        Self {
            sum,
            stride,
            w: w as i32,
            h: h as i32,
        }
    }
    fn average(&self, x: i32, y: i32, w: i32, h: i32) -> Vec3 {
        let i = y.clamp(0, self.h - h) as usize * self.stride + x.clamp(0, self.w - w) as usize;
        let j = i + self.stride * h as usize;
        let s = &self.sum;
        let bottom = s[j + w as usize] - s[j];
        let top = s[i + w as usize] - s[i];
        features((bottom - top).as_vec3() / (w * h) as f32)
    }
}

struct Cell {
    x: i32,
    y: i32,
    weight: f32,
    centered: Vec3,
}

struct Template {
    n: i32,
    cells: Vec<Cell>,
    mean: Vec3,
    variance: f32,
}

impl Template {
    fn new(detail: &RgbImage, mask: &GrayImage, region: Window, n: i32) -> Option<Self> {
        let mut cells = Vec::new();
        let border = n / 4;
        let mut mass = 0.;
        for y in -border..n + border {
            let top = (region.y + y * region.h / n).max(0);
            let bottom = (region.y + (y + 1) * region.h / n).min(detail.height() as i32);
            for x in -border..n + border {
                let left = (region.x + x * region.w / n).max(0);
                let right = (region.x + (x + 1) * region.w / n).min(detail.width() as i32);
                let mut sum = Vec3::ZERO;
                let (mut count, mut covered) = (0, 0);
                for v in top..bottom {
                    for u in left..right {
                        let p = (u as u32, v as u32);
                        sum += Vec3::from_array(detail[p].0.map(f32::from));
                        count += 1;
                        covered += i32::from(mask[p][0] >= 128);
                    }
                }
                if count == 0 {
                    continue;
                }
                let weight = covered as f32 / count as f32;
                mass += weight;
                cells.push(Cell {
                    x,
                    y,
                    weight,
                    centered: features(sum / count as f32),
                });
            }
        }
        // Cap context in proportion to foreground area, even for thin masks.
        let context = 0.1 * mass / (n * n) as f32;
        let mut mean = Vec3::ZERO;
        let mut total = 0.;
        for c in &mut cells {
            c.weight = c.weight.max(context);
            total += c.weight;
            mean += c.weight * c.centered;
        }
        mean /= total;
        let mut variance = 0.;
        for c in &mut cells {
            c.weight /= total;
            c.centered -= mean;
            variance += c.weight * c.centered.length_squared();
        }
        (variance >= 64.).then_some(Self {
            n,
            cells,
            mean,
            variance,
        })
    }

    fn project(&self, w: i32, h: i32) -> Vec<Window> {
        let edge = |i: i32, len: i32| (i * len + self.n / 2).div_euclid(self.n);
        self.cells
            .iter()
            .map(|c| {
                let x = edge(c.x, w);
                let y = edge(c.y, h);
                Window {
                    x,
                    y,
                    w: (edge(c.x + 1, w) - x).max(1),
                    h: (edge(c.y + 1, h) - y).max(1),
                }
            })
            .collect()
    }

    fn score(&self, scene: &Scene, cells: &[Window], x: i32, y: i32) -> f32 {
        let mut mean = Vec3::ZERO;
        let mut power = 0.;
        let mut covariance = 0.;
        for (c, b) in self.cells.iter().zip(cells) {
            let color = scene.average(x + b.x, y + b.y, b.w, b.h);
            mean += c.weight * color;
            power += c.weight * color.length_squared();
            covariance += c.weight * c.centered.dot(color);
        }
        // Contrast-normalized spatial agreement plus a soft color prior.
        let variance = (power - mean.length_squared()).max(0.);
        let structure = 2. * covariance / (variance + self.variance + 32.);
        let delta = mean - self.mean;
        let color = 1. / (1. + delta.length_squared() / 3600.);
        (0.72 * structure + 0.28 * color).clamp(0., 1.)
    }
}

#[derive(Clone, Copy)]
struct Hit {
    window: Window,
    score: f32,
}
impl Hit {
    fn near(&self, b: Window) -> bool {
        let a = self.window;
        (2 * (a.x - b.x) + a.w - b.w).abs() < a.w.min(b.w)
            && (2 * (a.y - b.y) + a.h - b.h).abs() < a.h.min(b.h)
    }
}

// Keep competing locations during refinement, including equally good copies.
fn search(scene: &Scene, t: &Template, region: Window) -> Vec<Hit> {
    const LIMIT: usize = 64;
    let mut hits: Vec<Hit> = Vec::with_capacity(LIMIT + 1);
    let mut scale = 10. / region.w.min(region.h) as f32;
    let end = (scene.w as f32 / region.w as f32).min(scene.h as f32 / region.h as f32);
    while scale <= end {
        let w = (scale * region.w as f32).round() as i32;
        let h = (scale * region.h as f32).round() as i32;
        let cells = t.project(w, h);
        let offsets = |span: i32, len: i32| {
            let step = ((len + 4) / 8).max(2) as usize;
            (0..span - len).step_by(step).chain([span - len])
        };
        for y in offsets(scene.h, h) {
            for x in offsets(scene.w, w) {
                let score = t.score(scene, &cells, x, y);
                if score < 0.35 || hits.len() == LIMIT && score <= hits[LIMIT - 1].score {
                    continue;
                }
                let window = Window { x, y, w, h };
                // Suppress nearby peaks at adjacent scales. Keep distinct sizes
                // so that a partial match cannot hide the whole silhouette.
                if let Some(i) = hits.iter().position(|other| {
                    let width = other.window.w;
                    other.near(window) && width.max(w) * 4 <= width.min(w) * 5
                }) {
                    if hits[i].score >= score {
                        continue;
                    }
                    hits.remove(i);
                }
                let i = hits.partition_point(|h| h.score > score);
                hits.insert(i, Hit { window, score });
                hits.truncate(LIMIT);
            }
        }
        if scale >= end {
            break;
        }
        scale = (scale * 1.22).min(end);
    }
    hits
}

// Fit width and height independently to absorb modest perspective changes.
fn refine(scene: &Scene, t: &Template, hit: &mut Hit) {
    hit.score = 0.;
    for fraction in [0.1, 0.05, 0.025] {
        let a = hit.window;
        let step = |len: i32| ((fraction * len as f32).round() as i32).max(1);
        let dx = step(a.w);
        let dy = step(a.h);
        for w in [a.w - dx, a.w, a.w + dx] {
            for h in [a.h - dy, a.h, a.h + dy] {
                if w < 6 || h < 6 || w > scene.w || h > scene.h {
                    continue;
                }
                let cells = t.project(w, h);
                for i in -1..=1 {
                    for j in -1..=1 {
                        let x = (a.x + (a.w - w) / 2 + dx * i).clamp(0, scene.w - w);
                        let y = (a.y + (a.h - h) / 2 + dy * j).clamp(0, scene.h - h);
                        let score = t.score(scene, &cells, x, y);
                        if score > hit.score {
                            *hit = Hit {
                                window: Window { x, y, w, h },
                                score,
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Propose a location for a foreground mask (>=128) in another upright photo.
/// Returns None for missing or uninformative evidence. Repeating patterns
/// can score highly, so check both similarity and margin before accepting.
pub fn locate(scene: &RgbImage, detail: &RgbImage, mask: &GrayImage) -> Option<Match> {
    if mask.dimensions() != detail.dimensions() || scene.width().min(scene.height()) < 10 {
        return None;
    }
    let region = bounds(mask)?;
    let coarse = Template::new(detail, mask, region, 5)?;
    let fine = Template::new(detail, mask, region, 12)?;
    // Bound work and the integral-image channel sums for large camera files.
    let reduced;
    let longest = scene.width().max(scene.height());
    let scene = if longest > 1280 {
        let size = |n: u32| (n as f32 * 1280. / longest as f32).round().max(1.) as u32;
        reduced = image::imageops::thumbnail(scene, size(scene.width()), size(scene.height()));
        &reduced
    } else {
        scene
    };
    let scene = Scene::new(scene);
    let mut hits = search(&scene, &coarse, region);
    for hit in &mut hits {
        refine(&scene, &fine, hit);
    }
    hits.sort_by(|a, b| b.score.total_cmp(&a.score));
    let best = hits.first()?;
    let a = best.window;
    let other = hits.iter().find(|h| !h.near(a)).map_or(0., |h| h.score);
    let x = |v: i32| v as f32 / scene.w as f32;
    let y = |v: i32| v as f32 / scene.h as f32;
    Some(Match {
        rect: [x(a.x), y(a.y), x(a.x + a.w), y(a.y + a.h)],
        score: best.score,
        margin: best.score - other,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgb};

    // An asymmetric, three-tone L, inset in a larger detail photo.
    fn detail() -> (RgbImage, GrayImage) {
        let mut mask = GrayImage::new(88, 72);
        let mut image = RgbImage::from_pixel(88, 72, Rgb([115, 132, 146]));
        for y in 0..48 {
            for x in 0..60 {
                if x < 20 || y >= 24 {
                    let p = (x + 9, y + 16);
                    mask[p] = Luma([255]);
                    image[p] = Rgb(if y < 24 {
                        [14, 187, 77]
                    } else if x < 36 {
                        [218, 64, 33]
                    } else {
                        [19, 26, 40]
                    });
                }
            }
        }
        (image, mask)
    }

    fn stamp(scene: &mut RgbImage, x: u32, y: u32) {
        let (image, mask) = detail();
        for v in 0..16 {
            for u in 0..20 {
                let p = (9 + u * 3, 16 + v * 3);
                if mask[p][0] > 0 {
                    scene[(x + u, y + v)] = Rgb(image[p].0.map(|c| c + 26));
                }
            }
        }
    }

    #[test]
    fn locates_mask_at_a_different_scale_and_exposure() {
        let (detail, mask) = detail();
        let mut scene = RgbImage::from_pixel(164, 110, Rgb([90, 88, 107]));
        stamp(&mut scene, 113, 29);
        let best = locate(&scene, &detail, &mask).unwrap();
        let [l, t, r, b] = best.rect;
        for (actual, expected) in [l * 164., t * 110., r * 164., b * 110.]
            .into_iter()
            .zip([113., 29., 133., 45.])
        {
            assert!((actual - expected).abs() <= 2.0, "{best:?}");
        }
        assert!(best.score > 0.72 && best.margin > 0.07);
    }

    #[test]
    fn equally_good_occurrences_are_ambiguous() {
        let (detail, mask) = detail();
        let mut scene = RgbImage::from_pixel(164, 110, Rgb([90, 88, 107]));
        stamp(&mut scene, 113, 29);
        stamp(&mut scene, 27, 77);
        let best = locate(&scene, &detail, &mask).unwrap();
        assert!(best.score > 0.72 && best.margin < 0.05);
    }

    #[test]
    fn detects_detail_against_a_different_background_at_the_frame_edge() {
        let (detail, mask) = detail();
        let mut scene = RgbImage::from_pixel(164, 110, Rgb([226, 227, 234]));
        stamp(&mut scene, 144, 94);
        let best = locate(&scene, &detail, &mask).unwrap();
        assert!(
            best.score > 0.72 && best.rect[2] > 0.98 && best.rect[3] > 0.98,
            "{best:?}"
        );
    }

    #[test]
    fn no_registration_without_evidence() {
        let (detail, mask) = detail();
        let flat = RgbImage::new(88, 72);
        assert!(locate(&flat, &detail, &mask).is_none());
        assert!(locate(&RgbImage::new(0, 0), &detail, &mask).is_none());
        assert!(locate(&detail, &flat, &mask).is_none());
        assert!(locate(&detail, &detail, &GrayImage::new(88, 72)).is_none());
        assert!(locate(&detail, &detail, &GrayImage::new(1, 1)).is_none());
    }
}
