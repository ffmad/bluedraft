//! Offline subject extraction. Assumes the object is bounded by visible background.
//! No material palette, training data, or image-specific outlines are required.
use anyhow::{ensure, Result};
use image::{
    imageops::{resize, FilterType},
    GrayImage, RgbImage,
};
use std::{cmp::Reverse, collections::BinaryHeap};

pub(super) fn select_alpha(
    rgb: &RgbImage,
    m: &mut GrayImage,
    seed: Option<[f32; 2]>,
) -> Result<()> {
    let g = Grid::new(rgb);
    let tap = seed.map(|p| g.index(p));
    if let Some(i) = tap {
        ensure!(m.as_raw()[i] != 0, "Tap an opaque part of the cutout");
    }
    g.retain_subject(m.as_mut(), tap)
}

const SEARCH_SIZE: u32 = 512;

/// Return one binary foreground (255), with a top-left-origin normalized focus.
/// A tap constrains the search. Without one, larger central subjects are favored.
pub fn segment(rgb: &RgbImage, seed: Option<[f32; 2]>) -> Result<GrayImage> {
    let (width, height) = rgb.dimensions();
    let long = width.max(height);
    let scale = |v: u32| ((v as f32 * SEARCH_SIZE as f32 / long as f32).round() as u32).min(v);
    let (w, h) = (scale(width), scale(height));
    ensure!(
        w.min(h) >= 8,
        "photo is too small or narrow to isolate a foreground"
    );
    if let Some(point) = seed {
        ensure!(
            point.into_iter().all(|v| (0.0..=1.0).contains(&v)),
            "photo focus must be normalized to [0, 1]"
        );
    }

    // Work at a common scale to suppress sensor noise and bound the contour search.
    let reduced;
    let source = if long > SEARCH_SIZE {
        reduced = resize(rgb, w, h, FilterType::Triangle);
        &reduced
    } else {
        rgb
    };
    let grid = Grid::new(source);
    let tap = seed.map(|p| grid.index(p));
    let subject = grid.subject(tap);
    ensure!(
        !subject.is_empty(),
        "no closed foreground found; tap inside the subject or include more background around it"
    );
    let mut coarse = GrayImage::new(w, h);
    for &i in &subject {
        coarse.as_mut()[i] = 255;
    }
    // Start with nearly flat patches, then allow for JPEG and sensor variation.
    for tolerance in [18, 24] {
        grid.trim_exterior(coarse.as_mut(), tap, tolerance);
    }

    grid.trim_bridges(coarse.as_mut(), tap);

    // Snap the approximate boundary back to real photo edges. Preserve narrow
    // features on small targets by limiting the band relative to subject area.
    let radius = ((long * 2 + SEARCH_SIZE / 2) / SEARCH_SIZE).clamp(1, 6) as usize;
    let radius = radius.min(((subject.len() as f32).sqrt() * 0.12).max(1.) as usize);
    let mut mask = resize(&coarse, width, height, FilterType::Nearest);
    let full = Grid::new(rgb);
    let anchor = seed.map(|p| full.index(p));
    full.refine(mask.as_mut(), radius, anchor);
    full.retain_subject(mask.as_mut(), anchor)?;
    Ok(mask)
}

/// A luminance step plus the largest change in channel differences. This also
/// detects silhouettes with nearly equal brightness on either side.
fn contrast(a: [u8; 3], b: [u8; 3]) -> u8 {
    let [r, g, b] = [0, 1, 2].map(|c| a[c] as i32 - b[c] as i32);
    let luma = (r + 2 * g + b) / 4;
    let chroma = r.max(g).max(b) - r.min(g).min(b);
    (luma.abs() + chroma).min(255) as u8
}

struct Grid<'a> {
    w: usize,
    h: usize,
    pixels: &'a [[u8; 3]],
}

impl<'a> Grid<'a> {
    fn new(rgb: &'a RgbImage) -> Self {
        Self {
            w: rgb.width() as usize,
            h: rgb.height() as usize,
            pixels: &rgb.as_raw().as_chunks::<3>().0
                [..rgb.width() as usize * rgb.height() as usize],
        }
    }

    fn index(&self, [x, y]: [f32; 2]) -> usize {
        (y * (self.h - 1) as f32).round() as usize * self.w
            + (x * (self.w - 1) as f32).round() as usize
    }

    // Repeat the center at borders. Never connect opposite ends of a scanline.
    fn neighbors(&self, i: usize) -> [usize; 4] {
        let w = self.w;
        [
            if i.is_multiple_of(w) { i } else { i - 1 },
            if i % w == w - 1 { i } else { i + 1 },
            i.checked_sub(w).unwrap_or(i),
            if i >= w * (self.h - 1) { i } else { i + w },
        ]
    }

    // Minimum possible maximum edge contrast along any path to the image
    // boundary. A gradual shadow is traversable, a closed contour is a barrier.
    fn background_distance(&self) -> Vec<u8> {
        let mut distance = vec![255; self.pixels.len()];
        let mut buckets = vec![Vec::new(); 256];
        for (i, d) in distance.iter_mut().enumerate() {
            if self.neighbors(i).contains(&i) {
                *d = 0;
                buckets[0].push(i);
            }
        }
        for level in 0..255 {
            while let Some(i) = buckets[level].pop() {
                if distance[i] as usize != level {
                    continue;
                }
                for j in self.neighbors(i) {
                    if distance[j] as usize <= level {
                        continue;
                    }
                    let cost = contrast(self.pixels[i], self.pixels[j]).max(level as u8);
                    if cost < distance[j] {
                        distance[j] = cost;
                        buckets[cost as usize].push(j);
                    }
                }
            }
        }
        distance
    }

    fn subject(&self, tap: Option<usize>) -> Vec<usize> {
        let n = self.pixels.len();
        let distance = self.background_distance();
        let mut seen = vec![0; n];
        let mut region = Vec::new();
        let mut best = Vec::new();
        let (mut best_score, mut best_level) = (0., 0);
        // Sample faint edges densely. At stronger contrasts, small differences
        // in threshold seldom change the connected components.
        for level in (1..=12)
            .chain((14..=28).step_by(2))
            .chain((32..=56).step_by(4))
        {
            for start in tap.map_or(0..n, |p| p..p + 1) {
                if seen[start] == level || distance[start] < level {
                    continue;
                }
                region.clear();
                region.push(start);
                seen[start] = level;
                let (mut perimeter, mut strength, mut sx, mut sy) =
                    (0usize, 0usize, 0usize, 0usize);
                let mut k = 0;
                while k < region.len() {
                    let i = region[k];
                    k += 1;
                    sx += i % self.w;
                    sy += i / self.w;
                    for j in self.neighbors(i) {
                        if distance[j] < level {
                            perimeter += 1;
                            strength += contrast(self.pixels[i], self.pixels[j]).min(48) as usize;
                        } else if seen[j] != level {
                            seen[j] = level;
                            region.push(j);
                        }
                    }
                }
                if k < 20 || k * 10 > n * 9 {
                    continue;
                }
                // Reward coherent, high-contrast edges while penalizing thin
                // tendrils that leak out onto unrelated surfaces.
                let fraction = k as f32 / n as f32;
                let extension = perimeter as f32 / (k as f32).sqrt();
                let edge = strength as f32 / perimeter as f32;
                let preference = if tap.is_some() {
                    fraction.powf(0.15)
                } else {
                    let dx = sx as f32 / k as f32 / self.w as f32 - 0.5;
                    let dy = sy as f32 / k as f32 / self.h as f32 - 0.5;
                    fraction.powf(0.4) * (-10. * (dx * dx + dy * dy)).exp()
                };
                let score = preference * edge.powf(0.8) / extension.powf(1.2);
                if score <= best_score {
                    continue;
                }
                // A small high-contrast mark wholly enclosed by the previous
                // silhouette is detail, even when the tap falls on that mark.
                if tap.is_some()
                    && k * 5 < best.len()
                    && !region.iter().any(|&i| {
                        self.neighbors(i)
                            .into_iter()
                            .any(|j| distance[j] < best_level)
                    })
                {
                    continue;
                }
                best_score = score;
                best_level = level;
                best.clone_from(&region);
            }
        }
        best
    }

    // Discard small edge patches matching common exterior colors. Flood only
    // from the perimeter so enclosed details with those colors are preserved.
    fn trim_exterior(&self, mask: &mut [u8], tap: Option<usize>, tolerance: u8) {
        let bin =
            |[r, g, b]: [u8; 3]| ((r as usize / 32) * 8 + g as usize / 32) * 8 + b as usize / 32;
        let mut histogram = [0usize; 512];
        let mut area = 0;
        for (i, &alpha) in mask.iter().enumerate() {
            if alpha == 0 {
                histogram[bin(self.pixels[i])] += 1;
            } else {
                area += 1;
            }
        }
        let mut seen = vec![false; mask.len()];
        let mut patch = Vec::new();
        for p in 0..mask.len() {
            if mask[p] == 0 || seen[p] || self.neighbors(p).iter().all(|&j| mask[j] > 0) {
                continue;
            }
            patch.clear();
            patch.push(p);
            seen[p] = true;
            let (mut edge, mut common, mut k) = (0usize, 0usize, 0usize);
            while k < patch.len() {
                let i = patch[k];
                k += 1;
                if histogram[bin(self.pixels[i])] * 40 > mask.len() - area {
                    common += 1;
                }
                for j in self.neighbors(i) {
                    if mask[j] == 0 {
                        edge += 1;
                    } else if !seen[j] && contrast(self.pixels[i], self.pixels[j]) <= tolerance {
                        seen[j] = true;
                        patch.push(j);
                    }
                }
            }
            if k * 9 < area
                && k >= 8
                && edge.saturating_mul(edge) > k
                && common * 2 >= k
                && !tap.is_some_and(|t| patch.contains(&t))
            {
                for &i in &patch {
                    mask[i] = 0;
                }
            }
        }
    }

    // A contact shadow can close the last few pixels between two supports.
    // Probe for deep exterior bays only on a consistent chromatic backdrop.
    // Infer the colour independently per row, allowing a shaded base.
    fn trim_bridges(&self, mask: &mut [u8], tap: Option<usize>) {
        if self.w.min(self.h) < 48 {
            return;
        }
        let (w, h) = (self.w, self.h);
        let delta = |a: [u8; 3], b: [u8; 3]| (0..3).map(|k| a[k].abs_diff(b[k])).max().unwrap();
        let chroma = |p: [u8; 3]| *p.iter().max().unwrap() - *p.iter().min().unwrap();
        let mut hit = vec![false; w * h];
        let mut valid = 0;
        for y in 0..h {
            let row = y * w;
            let d = w / 32;
            let left = self.pixels[row + d];
            let right = self.pixels[row + w - 1 - d];
            if chroma(left).min(chroma(right)) < 36
                || delta(left, right) > 48
                || [1, d, 2 * d, w - 2, w - 1 - d, w - 1 - 2 * d]
                    .into_iter()
                    .any(|x| {
                        mask[row + x] != 0
                            || delta(self.pixels[row + x], if x < w / 2 { left } else { right })
                                > 23
                    })
            {
                continue;
            }
            valid += 1;
            for x in 1..w - 1 {
                let i = row + x;
                if mask[i] == 0 {
                    continue;
                }
                let c = self.pixels[i];
                let expected = std::array::from_fn(|j| {
                    ((left[j] as usize * (w - x) + right[j] as usize * x) / w) as u8
                });
                let e = std::array::from_fn::<i16, 3, _>(|k| c[k] as i16 - expected[k] as i16);
                hit[i] = delta(c, expected) <= 48
                    && e.iter().max().unwrap() - e.iter().min().unwrap() <= 23;
            }
        }
        if valid * 3 < h * 2 {
            return;
        }
        let area = mask.iter().filter(|&&v| v != 0).count();
        let mut patch = Vec::new();
        for start in 0..w * h {
            if !hit[start] || self.neighbors(start).iter().all(|&j| mask[j] != 0) {
                continue;
            }
            patch.clear();
            patch.push(start);
            hit[start] = false;
            let (mut k, mut exposure, mut flanked) = (0, 0, 0);
            let (mut xmin, mut xmax, mut ymin, mut ymax) = (w, 0, h, 0);
            while k < patch.len() {
                let i = patch[k];
                k += 1;
                let (x, y) = (i % w, i / w);
                xmin = xmin.min(x);
                xmax = xmax.max(x);
                ymin = ymin.min(y);
                ymax = ymax.max(y);
                for j in self.neighbors(i) {
                    if mask[j] == 0 {
                        exposure += 1;
                    }
                    if hit[j] {
                        hit[j] = false;
                        patch.push(j);
                    }
                }
            }
            let (width, height) = (xmax - xmin + 1, ymax - ymin + 1);
            if k < area / 22
                || k * 5 > area * 2
                || width.min(height) < w.min(h) / 16
                || k * 3 < width * height
                || exposure * exposure < k / 3
                || tap.is_some_and(|t| patch.contains(&t))
            {
                continue;
            }
            // The candidate must extend between intact supports. Removing a
            // similarly coloured outer panel or long stripe would be unsafe.
            for y in ymin..=ymax {
                let row = y * w;
                let support = |x: usize| {
                    mask[row + x] != 0
                        && delta(self.pixels[row + x], self.pixels[row + w / 32]) > 52
                };
                if (0..xmin).any(support) && (xmax + 1..w).any(support) {
                    flanked += 1;
                }
            }
            if flanked * 2 < height {
                continue;
            }
            let mut next = mask.to_vec();
            for &i in &patch {
                next[i] = 0;
            }
            if self.retain_subject(&mut next, tap).is_ok()
                && next.iter().filter(|&&v| v != 0).count() + k + area / 50 >= area
            {
                mask.copy_from_slice(&next);
                return;
            }
        }
    }

    fn refine(&self, mask: &mut [u8], radius: usize, tap: Option<usize>) {
        // Simultaneous inward and outward expansion of the boundary band.
        let mut depth = vec![0u8; mask.len()];
        let mut band = Vec::new();
        for i in 0..mask.len() {
            if self.neighbors(i).iter().any(|&j| mask[i] != mask[j]) {
                depth[i] = 1;
                band.push(i);
            }
        }
        let mut k = 0;
        while k < band.len() {
            let i = band[k];
            k += 1;
            if depth[i] as usize > radius {
                continue;
            }
            for j in self.neighbors(i) {
                if depth[j] == 0 {
                    depth[j] = depth[i] + 1;
                    band.push(j);
                }
            }
        }

        // Compete from known foreground and background. Quadratic contrast
        // makes crossing a strong edge more expensive than following it.
        let mut cost = vec![u32::MAX; mask.len()];
        let mut queue = BinaryHeap::new();
        if let Some(i) = tap {
            mask[i] = 255;
        }
        for i in band {
            if depth[i] as usize > radius || Some(i) == tap {
                cost[i] = 0;
                queue.push(Reverse((0u32, i)));
            }
        }
        while let Some(Reverse((prev, i))) = queue.pop() {
            if prev > cost[i] {
                continue;
            }
            for j in self.neighbors(i) {
                if depth[j] == 0 || cost[j] <= prev {
                    continue;
                }
                let c = contrast(self.pixels[i], self.pixels[j]) as u32;
                let next = prev.saturating_add(16 + c * c);
                if next < cost[j] {
                    cost[j] = next;
                    mask[j] = mask[i];
                    queue.push(Reverse((next, j)));
                }
            }
        }
    }

    // Pruning or edge snapping can disconnect a sliver. Keep exactly one region.
    fn retain_subject(&self, mask: &mut [u8], tap: Option<usize>) -> Result<()> {
        let mut best = Vec::new();
        let mut region = Vec::new();
        for p in tap.map_or(0..mask.len(), |p| p..p + 1) {
            if mask[p] == 0 {
                continue;
            }
            region.clear();
            region.push(p);
            mask[p] = 0;
            let mut k = 0;
            while k < region.len() {
                for j in self.neighbors(region[k]) {
                    if mask[j] != 0 {
                        mask[j] = 0;
                        region.push(j);
                    }
                }
                k += 1;
            }
            if k > best.len() {
                std::mem::swap(&mut region, &mut best);
            }
        }
        ensure!(
            best.len() >= 20,
            "foreground too small; try a closer photo or a focus point inside the object"
        );
        mask.fill(0);
        for i in best {
            mask[i] = 255;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn focus_selects_one_subject_and_keeps_enclosed_contrasting_detail() {
        let photo = RgbImage::from_fn(180, 120, |x, y| {
            let background = Rgb([48, 52, 56]);
            if (85..99).contains(&x) && (49..65).contains(&y) {
                background
            } else if (64..123).contains(&x) && (27..91).contains(&y) {
                Rgb([75, 73, 84])
            } else if (12..37).contains(&x) && (15..41).contains(&y) {
                Rgb([238, 186, 211])
            } else {
                background
            }
        });
        let auto = segment(&photo, None).unwrap();
        let detail = segment(&photo, Some([0.5, 0.5])).unwrap();
        let left = segment(&photo, Some([0.13, 0.21])).unwrap();
        assert_eq!(auto, detail);
        for (x, y, alpha) in auto.enumerate_pixels() {
            let main = (64..123).contains(&x) && (27..91).contains(&y);
            let other = (12..37).contains(&x) && (15..41).contains(&y);
            assert_eq!(alpha.0[0], if main { 255 } else { 0 });
            assert_eq!(left[(x, y)].0[0], if other { 255 } else { 0 });
        }
    }

    #[test]
    fn full_size_mask_follows_chroma_against_a_light_gradient() {
        let shape = |x: i32, y: i32| (x - 309).pow(2) + (y - 157).pow(2) < 100 * 100;
        let photo = RgbImage::from_fn(655, 321, |x, y| {
            let v = (86 + x / 20) as u8;
            if shape(x as i32, y as i32) {
                Rgb([v - 60, v + 30, v])
            } else {
                Rgb([v, v, v])
            }
        });
        let mask = segment(&photo, None).unwrap();
        assert_eq!(mask.dimensions(), photo.dimensions());
        let errors = mask
            .enumerate_pixels()
            .filter(|&(x, y, p)| (p.0[0] > 0) != shape(x as i32, y as i32))
            .count();
        assert!(errors < 100, "{errors} pixels were misclassified");
    }

    #[test]
    fn rejects_missing_subject_and_invalid_focus() {
        let blank = RgbImage::new(128, 96);
        assert!(segment(&blank, None).is_err());
        assert!(segment(&blank, Some([0.5, 0.5])).is_err());
        assert!(segment(&RgbImage::new(0, 0), None).is_err());
        assert!(segment(&blank, Some([f32::NAN, 0.5]))
            .unwrap_err()
            .to_string()
            .contains("focus"));
        assert!(segment(&blank, Some([0.5, 1.1]))
            .unwrap_err()
            .to_string()
            .contains("focus"));
    }

    #[test]
    fn trim_common_edge_color_without_removing_enclosed_mark() {
        let photo = RgbImage::from_fn(140, 112, |x, y| {
            if (42..97).contains(&x) && (26..79).contains(&y) {
                if (55..67).contains(&x) && (40..49).contains(&y) {
                    Rgb([19; 3])
                } else {
                    Rgb([223; 3])
                }
            } else if (35..42).contains(&x) && (47..63).contains(&y) {
                Rgb([if (x + y) % 2 == 0 { 6 } else { 28 }; 3])
            } else {
                Rgb([if x < 66 { 134 } else { 17 }; 3])
            }
        });
        let mask = segment(&photo, None).unwrap();
        assert_eq!(mask[(37, 53)].0[0], 0);
        assert_eq!(mask[(60, 44)].0[0], 255);
        assert_eq!(mask[(43, 53)].0[0], 255);
    }
    #[test]
    fn trim_only_exposed_gaps_and_respect_explicit_selection() {
        let original = |closed: bool| {
            let mut mask = vec![0; 10000];
            let img = RgbImage::from_fn(100, 100, |x, y| {
                if (15..85).contains(&x) && (20..80).contains(&y) {
                    mask[(100 * y + x) as usize] = 255;
                    if !(36..64).contains(&x) || y < 54 || (closed && y > 73) {
                        return Rgb([200, 120, 30]);
                    }
                }
                Rgb([50, 128, 160])
            });
            (img, mask)
        };
        let (img, mut mask) = original(false);
        let grid = Grid::new(&img);
        grid.trim_bridges(&mut mask, Some(7050));
        assert_eq!(mask[7050], 255);
        grid.trim_bridges(&mut mask, None);
        assert_eq!(mask[7050], 0);
        assert_eq!(mask[7025], 255);
        let (img, mut mask) = original(true);
        Grid::new(&img).trim_bridges(&mut mask, None);
        assert_eq!(mask[7050], 255);
    }
}
