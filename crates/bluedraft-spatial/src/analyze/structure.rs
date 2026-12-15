//! Local evidence in the measured frame, before registration or smoothing.
//! These are visible interruptions in an isolated projection. They cannot
//! establish damage, part identity, physical contact or motion.
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GapKind {
    /// Opposite shoulders belong to separate foreground components.
    Split,
    /// One end of the run opens to the outside.
    Notch,
    /// Both ends of the run are capped.
    Slot,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gap {
    pub kind: GapKind,
    /// [left, top, right-exclusive, bottom-exclusive]. The box *locates*
    /// the run. On a sloping cut, the whole box need not be empty.
    pub bbox_px: [u32; 4],
    pub start_px: [u32; 2],
    pub end_px: [u32; 2],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Line {
    pub start_px: [u32; 2],
    pub end_px: [u32; 2],
    pub support: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StructuralEvidence {
    /// None on cluttered backgrounds, even when line hypotheses exist.
    pub components: Option<usize>,
    pub bounds_px: Option<[u32; 4]>,
    pub gaps: Vec<Gap>,
    pub lines: Vec<Line>,
}

/// Caller must establish a reliable background first. Work on native samples
/// so a one-pixel separation survives resampling for display or edge distance.
pub fn mask_structure(mask: &[bool], w: usize, h: usize) -> Option<StructuralEvidence> {
    if w.checked_mul(h)? != mask.len() || !(8..=16_777_216).contains(&mask.len()) {
        return None;
    }
    let count = mask.iter().filter(|&&inside| inside).count();
    if count < 8
        || mask[..w].contains(&true)
        || mask[mask.len() - w..].contains(&true)
        || mask.chunks_exact(w).any(|row| row[0] || row[w - 1])
    {
        return None;
    }
    // Eight-connected labels keep diagonal strokes connected. Isolated
    // speckles are neither new components nor suitable gap shoulders.
    let min_area = (count / 2000).max(4);
    let mut labels = vec![0_u32; mask.len()];
    // Keep only the flood frontier and the first min_area pixels of each
    // region. A large solid image does not need a second full-size queue.
    let mut pending = VecDeque::new();
    let mut speck = Vec::new();
    let mut components = 0;
    let (mut left, mut top, mut right, mut bottom) = (w, h, 0, 0);
    for seed in 0..mask.len() {
        if !mask[seed] || labels[seed] != 0 {
            continue;
        }
        let id = seed as u32 + 1;
        labels[seed] = id;
        pending.push_back(seed);
        speck.clear();
        let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
        while let Some(i) = pending.pop_front() {
            if speck.len() < min_area {
                speck.push(i);
            }
            x0 = x0.min(i % w);
            x1 = x1.max(i % w + 1);
            y0 = y0.min(i / w);
            y1 = y1.max(i / w + 1);
            // Every foreground pixel is strictly interior by construction.
            for j in [
                i - w - 1,
                i - w,
                i - w + 1,
                i - 1,
                i + 1,
                i + w - 1,
                i + w,
                i + w + 1,
            ] {
                if mask[j] && labels[j] == 0 {
                    labels[j] = id;
                    pending.push_back(j);
                }
            }
        }
        if speck.len() >= min_area {
            components += 1;
            left = left.min(x0);
            top = top.min(y0);
            right = right.max(x1);
            bottom = bottom.max(y1);
        } else {
            for &i in &speck {
                labels[i] = u32::MAX;
            }
        }
    }
    if components == 0 {
        return None;
    }
    let mut gaps = vec![];
    for transpose in [false, true] {
        let (cols, rows) = if transpose { (h, w) } else { (w, h) };
        scan(&mut gaps, cols, rows, transpose, |x, y| {
            let id = labels[if transpose { x * w + y } else { y * w + x }];
            if id == u32::MAX {
                0
            } else {
                id
            }
        });
    }
    Some(StructuralEvidence {
        components: Some(components),
        bounds_px: Some([left as u32, top as u32, right as u32, bottom as u32]),
        gaps,
        lines: vec![],
    })
}

struct Run {
    sides: [u32; 2],
    lo: usize,
    hi: usize,
    left: usize,
    right: usize,
    y: usize,
    first_x: usize,
    area: usize,
}

// Follow the empty interval between two foreground shoulders. Track both
// axes so a shallow notch is not discarded merely because it is vertical.
fn scan(
    out: &mut Vec<Gap>,
    cols: usize,
    rows: usize,
    transpose: bool,
    label: impl Fn(usize, usize) -> u32,
) {
    let mut prev = Vec::<Run>::new();
    let mut next = Vec::new();
    let map = |x, y| {
        if transpose {
            [y as u32, x as u32]
        } else {
            [x as u32, y as u32]
        }
    };
    for y in 1..rows {
        let finish = |r: Run, out: &mut Vec<Gap>| {
            let len = y - r.y;
            // Suppress stipple and shallow isolated edge noise.
            if len < 4 {
                return;
            }
            let last_x = (r.lo + r.hi - 1) / 2;
            let kind = if r.sides[0] != r.sides[1] {
                GapKind::Split
            } else if label(r.first_x, r.y - 1) != 0 && label(last_x, y) != 0 {
                GapKind::Slot
            } else {
                GapKind::Notch
            };
            // Closed slots appear in both sweeps. Keep their longer axis.
            // A wide notch, by contrast, may have just one possible sweep.
            let span = len * len;
            if (kind == GapKind::Slot && (span < r.area || (transpose && span == r.area)))
                || (kind == GapKind::Notch && span * 4 < r.area)
            {
                return;
            }
            let [x0, y0] = map(r.left, r.y);
            let [x1, y1] = map(r.right, y);
            let gap = Gap {
                kind,
                bbox_px: [x0, y0, x1, y1],
                start_px: map(r.first_x, r.y),
                end_px: map(last_x, y - 1),
            };
            // Bound report size on lattices. Keep the largest interruptions.
            if out.len() < 64 {
                out.push(gap);
            } else {
                let area = |g: &Gap| (g.bbox_px[2] - g.bbox_px[0]) * (g.bbox_px[3] - g.bbox_px[1]);
                let smallest = out.iter_mut().min_by_key(|g| area(g)).unwrap();
                if area(&gap) > area(smallest) {
                    *smallest = gap;
                }
            }
        };
        let mut prior = prev.drain(..).peekable();
        let mut x = 1;
        while x < cols - 1 {
            if label(x, y) != 0 || label(x - 1, y) == 0 {
                x += 1;
                continue;
            }
            let lo = x;
            while x < cols && label(x, y) == 0 {
                x += 1;
            }
            if x == cols {
                break;
            }
            let hi = x;
            let sides = [label(lo - 1, y), label(hi, y)];
            while prior.peek().is_some_and(|p| p.hi < lo) {
                finish(prior.next().unwrap(), out);
            }
            let mut r = if prior.peek().is_some_and(|p| p.lo <= hi && p.sides == sides) {
                prior.next().unwrap()
            } else {
                Run {
                    sides,
                    lo,
                    hi,
                    left: lo,
                    right: hi,
                    y,
                    first_x: (lo + hi - 1) / 2,
                    area: 0,
                }
            };
            r.lo = lo;
            r.hi = hi;
            r.left = r.left.min(lo);
            r.right = r.right.max(hi);
            r.area += hi - lo;
            next.push(r);
        }
        for r in prior {
            finish(r, out);
        }
        std::mem::swap(&mut prev, &mut next);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample(hole: impl Fn(usize, usize) -> bool) -> StructuralEvidence {
        let m: Vec<_> = (0..96 * 64)
            .map(|i| {
                let (x, y) = (i % 96, i / 96);
                (12..84).contains(&x) && (10..54).contains(&y) && !hole(x, y)
            })
            .collect();
        mask_structure(&m, 96, 64).unwrap()
    }

    #[test]
    fn separates_thin_cuts_from_notches_and_slots() {
        for start in [21, 33, 47, 65] {
            for width in 1..=4 {
                let s = sample(|x, _| (start..start + width).contains(&x));
                assert_eq!(s.components, Some(2));
                assert_eq!(s.gaps.len(), 1);
                assert_eq!(s.gaps[0].kind, GapKind::Split);
                assert_eq!(
                    s.gaps[0].bbox_px,
                    [start as u32, 10, (start + width) as u32, 54]
                );
            }
        }
        let notch = sample(|x, y| (24..28).contains(&x) && y < 19);
        assert_eq!(notch.gaps[0].kind, GapKind::Notch);
        assert_eq!(notch.gaps[0].bbox_px, [24, 10, 28, 19]);
        let slot = sample(|x, y| (24..46).contains(&x) && y == 16);
        assert_eq!(slot.gaps[0].kind, GapKind::Slot);
        assert_eq!(slot.gaps[0].start_px, [24, 16]);
        assert_eq!(slot.gaps[0].end_px, [45, 16]);
    }

    #[test]
    fn localizes_sloped_cuts_and_wide_notches() {
        let cut = sample(|x, y| (20 + y / 3..22 + y / 3).contains(&x));
        assert_eq!(cut.components, Some(2));
        assert!(cut
            .gaps
            .iter()
            .any(|g| g.kind == GapKind::Split && g.bbox_px == [23, 10, 39, 54]));
        let notch = sample(|x, y| (24..42).contains(&x) && y < 16);
        assert_eq!(notch.gaps[0].kind, GapKind::Notch);
        assert_eq!(notch.gaps[0].bbox_px, [24, 10, 42, 16]);
    }

    #[test]
    fn review_flags_only_supported_interruptions_and_preserves_legacy_frames() {
        let inspect = |missing: fn(u32, u32) -> bool| {
            let im = image::GrayImage::from_fn(96, 64, |x, y| {
                let solid = (12..84).contains(&x) && (10..54).contains(&y) && !missing(x, y);
                image::Luma([if solid { 40 } else { 224 }])
            });
            super::super::measure(&im, None, 0, None, String::new()).0
        };
        assert!(inspect(|x, _| x == 45).has_break());
        assert!(inspect(|x, y| x == 45 && y < 23).has_break());
        assert!(!inspect(|x, y| x == 45 && (20..30).contains(&y)).has_break());
        let solid = inspect(|_, _| false);
        assert!(!solid.has_break());
        let mut json = serde_json::to_value(&solid).unwrap();
        json.as_object_mut().unwrap().remove("structural");
        let legacy: super::super::Frame = serde_json::from_value(json.clone()).unwrap();
        assert!(!legacy.has_break());
        assert_eq!(serde_json::to_value(legacy).unwrap(), json);
    }

    #[test]
    fn ignores_single_pixel_dust_and_intact_corners() {
        assert!(sample(|_, _| false).gaps.is_empty());
        assert!(sample(|x, y| x < 33 && y < 24).gaps.is_empty());
        assert!(sample(|x, y| x == 25 && y == 20).gaps.is_empty());
        assert!(mask_structure(&[true; 32], 4, 8).is_none());
    }
}
