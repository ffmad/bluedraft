//! Optional camera-aligned shape estimate. Never supplies colour, scale or observations.
use super::*;

fn rgb(img: &RgbImage, mask: &GrayImage) -> Result<Vec<u8>> {
    let [l, t, r, b] = volume::bounds(mask)?;
    let (w, h) = (r - l, b - t);
    let pad = ((w.max(h) as f32 / 0.85).round() as u32).max(w.max(h));
    let mut square = RgbImage::from_pixel(pad, pad, image::Rgb([127; 3]));
    for y in t..b {
        for x in l..r {
            if mask[(x, y)][0] >= 128 {
                square.put_pixel(x - l + (pad - w) / 2, y - t + (pad - h) / 2, img[(x, y)]);
            }
        }
    }
    Ok(
        image::imageops::resize(&square, 512, 512, image::imageops::FilterType::CatmullRom)
            .into_raw(),
    )
}

// Preserve a well-supported analytic solution. Even exact frontal agreement
// is weak evidence for the thickness of a dome or a planar surface.
fn supported(fit: &shape::Fit) -> bool {
    fit.registered
        || fit.planar > 0.7
        // Sparse silhouettes with deep cutouts can have rounded local
        // surfaces while the whole object has a very narrow side profile.
        || (fit.roundness > 0.65
            && fit.evidence["rectangularity"].as_f64().unwrap_or(0.) >= 0.5 && fit.evidence["prior_support"].as_f64().unwrap_or(0.) >= 0.5)
}

pub fn shape_input(
    image: &Path,
    focus: Option<[f32; 2]>,
    depth: Option<&Path>,
    out: &Path,
    if_uncertain: bool,
) -> Result<bool> {
    let Subject { image, mask, alpha } = isolate(decode(image)?, focus)?;
    let field = depth.map(|p| Field::read(p, &image)).transpose()?;
    let selected = field
        .as_ref()
        .filter(|_| !alpha)
        .and_then(|d| opening::recover(&image, &mask, d, focus));
    let mask = selected.as_ref().map_or(&mask, |(m, _)| m);
    if if_uncertain && supported(&shape::solve(mask, None, field.as_ref(), 128)?) {
        return Ok(false);
    }
    write_new(out, &rgb(&image, mask)?)?;
    Ok(true)
}

// A small bounded recipe instead of a guessed second image. The silhouette
// comes exclusively from the current subject after mask recovery.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    ratio: f32,
    sections: [f32; 10],
    #[serde(default)]
    space: Option<[f32; 12]>,
    #[serde(default)]
    round: bool,
}

impl Profile {
    fn field(&self, mask: &GrayImage) -> Result<Field3> {
        ensure!(
            (0.06..=2.2).contains(&self.ratio)
                && self.sections.iter().all(|v| (0.0..=1.).contains(v))
                && self
                    .space
                    .iter()
                    .flatten()
                    .all(|v| (0.0..=0.60).contains(v))
                && !(self.round && self.space.is_some()),
            "Invalid section hypothesis"
        );
        let [l, t, r, b] = volume::bounds(mask)?;
        let n = 96usize;
        let scale = (n - 4) as f32 / ((r - l) as f32 * self.ratio.max(1.)).max((b - t) as f32);
        let w = (((r - l) as f32 * scale).round() as usize).clamp(1, n - 4);
        let h = (((b - t) as f32 * scale).round() as usize).clamp(1, n - 4);
        let mut grid = vec![0; n * n * n];
        let mut line = vec![false; w];
        for y in 0..h {
            let v = (y as f32 + 0.5) / h as f32;
            let j = (v * 10. - 0.5).clamp(0., 9.);
            let width = self.sections[j as usize] * (1. - j.fract())
                + self.sections[(j.ceil() as usize).min(9)] * j.fract();
            let gap = self.space.map_or(0., |row| row[(v * 12.) as usize]);
            for (x, active) in line.iter_mut().enumerate() {
                let sx = l + (2 * x + 1) as u32 * (r - l) / (2 * w) as u32;
                let sy = t + (2 * y + 1) as u32 * (b - t) / (2 * h) as u32;
                *active = mask[(sx, sy)][0] >= 128;
            }
            let mut x = 0;
            while x < w {
                if !line[x] {
                    x += 1;
                    continue;
                }
                let start = x;
                while x < w && line[x] {
                    x += 1;
                }
                let radius = w as f32 * self.ratio * width * 0.5;
                for i in start..x {
                    let u = (2 * (i - start) + 1) as f32 / (x - start) as f32 - 1.;
                    let fraction = if self.round {
                        (1. - u * u).sqrt()
                    } else {
                        (1. - u * u).powf(0.28)
                    };
                    let half = ((radius * fraction).round() as usize).clamp(1, n / 2 - 2);
                    let slot = ((radius * gap).round() as usize).min(half - 1);
                    let index = i + 2 + n * (h + 1 - y);
                    for k in slot..half {
                        grid[index + n * n * (n / 2 + k)] = 255;
                        grid[index + n * n * (n / 2 - k - 1)] = 255;
                    }
                }
            }
        }
        Ok(Field3 {
            grid,
            n,
            separated: self.space.is_some(),
            round: self.round,
        })
    }
}

pub(super) struct Field3 {
    round: bool,
    separated: bool,
    n: usize,
    grid: Vec<u8>,
}

impl Field3 {
    // Only an explicitly separated field carries this hypothesis.
    // Keep ordinary BDV1, sparse errors and rejected estimates unchanged.
    pub(super) fn lateral(&self, fit: &shape::Fit) -> Option<GrayImage> {
        let evidence = &fit.evidence["shape_field"];
        if !self.separated
            || fit.registered
            || evidence["status"] != "applied"
            || evidence["front_iou"].as_f64()? < 0.82
        {
            return None;
        }
        let n = self.n;
        let mut mask = GrayImage::new(n as u32, n as u32);
        for (i, row) in self.grid.chunks_exact(n).enumerate() {
            if row.iter().filter(|&&v| v >= 25).count() >= 2 {
                mask.put_pixel(
                    (n - 1 - i / n) as u32,
                    (n - 1 - i % n) as u32,
                    image::Luma([255]),
                );
            }
        }
        Some(mask)
    }

    pub(super) fn read(
        (path, hash): ShapeSource<'_>,
        image: &RgbImage,
        mask: &GrayImage,
        source: Option<&Path>,
    ) -> Result<Self> {
        use std::io::Read;
        let mut blob = Vec::new();
        fs::File::open(path)?
            .take(38 + 128 * 128 * 128)
            .read_to_end(&mut blob)?;
        if blob.starts_with(b"BDP1") {
            ensure!(
                blob.len() > 36 && blob.len() <= 2048,
                "Invalid section size"
            );
            let path = source.context("No photograph for the section")?;
            let mut bytes = Vec::new();
            const MAX: u64 = 32 * 1024 * 1024;
            fs::File::open(path)?
                .take(MAX + 1)
                .read_to_end(&mut bytes)?;
            let digest = blob[4..36]
                .iter()
                .map(|v| format!("{v:02x}"))
                .collect::<String>();
            ensure!(
                bytes.len() as u64 <= MAX && hash(&bytes) == digest,
                "Sections belong to another photograph"
            );
            let profile: Profile = serde_json::from_slice(&blob[36..])?;
            return profile.field(mask);
        }
        ensure!(
            blob.len() >= 37 && &blob[..4] == b"BDV1",
            "Invalid shape estimate"
        );
        let n = blob[4] as usize;
        ensure!(
            (24..=128).contains(&n) && blob.len() == 37 + n * n * n,
            "Unexpected shape grid size"
        );
        let digest = blob[5..37]
            .iter()
            .map(|v| format!("{v:02x}"))
            .collect::<String>();
        ensure!(
            digest == hash(&rgb(image, mask)?),
            "The shape estimate belongs to a different cutout"
        );
        Ok(Self {
            n,
            separated: false,
            round: false,
            grid: blob.split_off(37),
        })
    }

    // Compare the same normalized frontal projection. The model contributes
    // only depth, never a new silhouette, gap, texture sample or physical size.
    pub(super) fn guide(
        &self,
        active: &[bool],
        w: usize,
        h: usize,
        thickness: f32,
        front: &mut [f32],
        rear: &mut [f32],
        fit: &mut shape::Fit,
    ) {
        let n = self.n;
        let mut rays = vec![(n, 0usize, 0usize); n * n];
        let (mut min, mut max) = ([n; 3], [0usize; 3]);
        let mut total = 0;
        for (i, &d) in self.grid.iter().enumerate() {
            if d < 25 {
                continue;
            }
            let p = [i % n, i / n % n, i / (n * n)];
            for j in 0..3 {
                min[j] = min[j].min(p[j]);
                max[j] = max[j].max(p[j] + 1);
            }
            let ray = &mut rays[i % (n * n)];
            ray.0 = ray.0.min(p[2]);
            ray.1 = p[2] + 1;
            ray.2 += 1;
            total += 1;
        }
        let mut log = json!({"status":"abstained","provenance":"inferred","grid":n});
        // A constant-width outline alone can also be a turned part.
        // Only override that heuristic when a separate native depth estimate
        // supports a substantially thicker body. Never override an observed
        // profile, fitted plane, supported axial fit or a rejected prior.
        let rounded = self.round
            && !fit.registered
            && fit.planar > 0.7
            && fit.evidence["predicted_ratio"]
                .as_f64()
                .is_some_and(|v| v > 0.67)
            && fit.evidence["prior_support"]
                .as_f64()
                .is_some_and(|v| v > 0.4);
        let preserve = (!rounded && supported(fit)) || fit.evidence["structural_prior"].is_object();
        let mut reject = |why: &str| {
            log["reason"] = json!(why);
            fit.evidence["shape_field"] = log.clone();
        };
        if preserve {
            reject("preserve_structure");
            return;
        }
        if total < 64 || min.contains(&0) || max.contains(&n) {
            reject("empty_or_clipped");
            return;
        }
        let dx = (max[0] - min[0]) as f32;
        let dy = (max[1] - min[1]) as f32;
        let dz = (max[2] - min[2]) as f32;
        let ratio = dz / dx;
        let aspect = dy / dx * (w - 4) as f32 / (h - 4) as f32;
        if dx.min(dy) < 9.
            || dz < 3.
            || !(0.07..=2.5).contains(&ratio)
            || !(0.76..=1.32).contains(&aspect)
        {
            reject("unsupported_extent");
            return;
        }
        let mut intersection = 0;
        let mut union = 0;
        let uv = |x: usize, y: usize| {
            (
                min[0] as f32 - 0.5 + (x as f32 - 1.5) * dx / (w - 4) as f32,
                max[1] as f32 - 0.5 - (y as f32 - 1.5) * dy / (h - 4) as f32,
            )
        };
        for y in 2..h - 2 {
            for x in 2..w - 2 {
                let (u, v) = uv(x, y);
                let hit = rays[v.round() as usize * n + u.round() as usize].2 > 0;
                let inside = active[y * w + x];
                intersection += usize::from(hit && inside);
                union += usize::from(hit || inside);
            }
        }
        let overlap = intersection as f32 / union.max(1) as f32;
        let original = fit.depth;
        log["front_iou"] = json!(overlap);
        log["estimated_ratio"] = json!(ratio);
        log["original_ratio"] = json!(original);
        if overlap < 0.65 {
            log["reason"] = json!("insufficient_agreement");
            fit.evidence["shape_field"] = log;
            return;
        }
        // Taper local support across missing or split rays.
        let weight = 0.8 * ((overlap - 0.55) / 0.25).clamp(0., 1.);
        let target = original + weight * (ratio.clamp(original * 0.35, original * 2.5) - original);
        let center = (min[2] + max[2]) as f32 * 0.5;
        for y in 2..h - 2 {
            for x in 2..w - 2 {
                let i = y * w + x;
                if !active[i] {
                    continue;
                }
                let (u, v) = uv(x, y);
                let (mut near, mut far, mut area) = (0., 0., 0.);
                for j in v.floor() as usize..=v.ceil() as usize {
                    for k in u.floor() as usize..=u.ceil() as usize {
                        let (a, b, count) = rays[j * n + k];
                        if count == 0 {
                            continue;
                        }
                        let c = (1. - (u - k as f32).abs()) * (1. - (v - j as f32).abs());
                        let c = c * (count as f32 / (b - a) as f32).powi(2);
                        near += c * (b as f32 - center);
                        far += c * (a as f32 - center);
                        area += c;
                    }
                }
                let blend = weight * 0.8;
                let gain = (1. - blend * area) * target / original;
                let factor = blend * target * thickness / dz;
                front[i] = front[i] * gain + near * factor;
                rear[i] = rear[i] * gain + far * factor;
            }
        }
        fit.depth = target;
        log["status"] = json!("applied");
        log["weight"] = json!(weight);
        log["target_ratio"] = json!(target);
        fit.evidence["shape_field"] = log;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_or_unrelated_fields_cannot_be_used() {
        let p = std::env::temp_dir().join(format!("bd-{}-invalid.bdv", std::process::id()));
        let input = RgbImage::new(32, 32);
        let mask = GrayImage::from_pixel(32, 32, image::Luma([255]));
        let mut bytes = b"BDV1".to_vec();
        bytes.push(24);
        bytes.resize(37 + 24 * 24 * 24, 0);
        write_new(&p, &bytes).unwrap();
        let read = || Field3::read((&p, |_| "ff".repeat(32)), &input, &mask, None);
        assert!(read()
            .err()
            .unwrap()
            .to_string()
            .contains("different cutout"));
        fs::write(&p, &bytes[..50]).unwrap();
        assert!(read().err().unwrap().to_string().contains("grid size"));
        fs::remove_file(p).unwrap();
    }

    #[test]
    fn support_is_required_and_analytical_shapes_are_preserved() {
        let mut field = Field3 {
            round: false,
            separated: false,
            n: 24,
            grid: vec![0; 24 * 24 * 24],
        };
        let active = vec![true; 400];
        let mut front = vec![0.1; 400];
        let mut rear = vec![-0.1; 400];
        let mut fit = shape::Fit {
            rows: vec![],
            planar: 0.,
            roundness: 0.1,
            depth: 0.2,
            registered: false,
            evidence: json!({"prior_support":0.8,"rectangularity":0.75}),
        };
        field.guide(&active, 20, 20, 1., &mut front, &mut rear, &mut fit);
        assert_eq!(fit.evidence["shape_field"]["reason"], "empty_or_clipped");
        for z in 8..16 {
            for y in 4..20 {
                for x in 4..20 {
                    field.grid[x + 24 * (y + 24 * z)] = 50;
                }
            }
        }
        fit.roundness = 0.9;
        field.guide(&active, 20, 20, 1., &mut front, &mut rear, &mut fit);
        assert_eq!(fit.evidence["shape_field"]["reason"], "preserve_structure");
        assert_eq!(fit.depth, 0.2);
        fit.evidence["rectangularity"] = json!(0.4);
        assert!(!supported(&fit));
        fit.roundness = 0.1;
        field.guide(&active, 20, 20, 1., &mut front, &mut rear, &mut fit);
        assert_eq!(fit.evidence["shape_field"]["status"], "applied");
        assert!(fit.depth > 0.2 && fit.depth < 0.5);
        assert!(front.iter().zip(&rear).all(|(a, b)| a > b));
    }

    #[test]
    fn compact_sections_are_bound_to_source_and_bounded() {
        let dir = std::env::temp_dir().join(format!("bd-{}-sections", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let src = dir.join("source");
        let p = dir.join("guide");
        fs::write(&src, b"example").unwrap();
        let mask = GrayImage::from_pixel(48, 48, image::Luma([255]));
        let read = || {
            Field3::read(
                (&p, |bytes| {
                    if bytes == b"example" {
                        "ab".repeat(32)
                    } else {
                        "ff".repeat(32)
                    }
                }),
                &RgbImage::new(48, 48),
                &mask,
                Some(&src),
            )
        };
        let save = |profile: Value| {
            let mut bytes = b"BDP1".to_vec();
            bytes.resize(36, 0xab);
            bytes.extend(profile.to_string().as_bytes());
            fs::write(&p, bytes).unwrap();
        };
        let mut section = json!({"ratio":0.52,"sections":vec![1.0;10]});
        save(section.clone());
        assert!(read().is_ok());
        fs::write(&src, b"replacement").unwrap();
        assert!(read()
            .err()
            .unwrap()
            .to_string()
            .contains("another photograph"));
        fs::write(&src, b"example").unwrap();
        section["ratio"] = json!(9);
        save(section.clone());
        assert!(read().is_err());
        section["ratio"] = json!(0.9);
        section["space"] = json!(vec![0.7; 12]);
        save(section.clone());
        assert!(read().is_err());
        section["space"] = json!(vec![0.1; 12]);
        section["round"] = json!(true);
        save(section);
        assert!(read().is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn section_split_requires_both_visible_and_lateral_separation() {
        let profile = Profile {
            ratio: 0.6,
            sections: [1.0; 10],
            round: false,
            space: Some([0., 0., 0., 0., 0., 0., 0., 0.4, 0.4, 0.4, 0.4, 0.4]),
        };
        let input = RgbImage::new(80, 80);
        let mut mask = GrayImage::from_pixel(80, 80, image::Luma([255]));
        let fit = |mask: &GrayImage| {
            let prior = profile.field(mask).unwrap();
            volume::fit_guided(&input, mask, None, None, None, 1., 235, Some(&prior))
                .unwrap()
                .1
        };
        assert_ne!(fit(&mask)["volume_model"], "inferred_sections");
        for y in 40..80 {
            for x in 21..59 {
                mask[(x, y)] = image::Luma([0]);
            }
        }
        let evidence = fit(&mask);
        assert_eq!(evidence["volume_model"], "inferred_sections");
        assert_eq!(evidence["section"]["provenance"], "inferred");
        assert_eq!(evidence["thickness_observed"], false);
    }
}
