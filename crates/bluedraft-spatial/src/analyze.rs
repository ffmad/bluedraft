//! Measurements only. A noisy silhouette is not evidence of damage.
use image::{
    imageops::{resize, FilterType},
    GrayImage,
};
use serde::{Deserialize, Serialize};

mod depth;
pub(crate) mod lines;
mod structure;
pub(crate) use depth::Survey;
pub use depth::{DepthReport, ObjectProxy, Patch, Plane, Region, Visibility};
pub use structure::{mask_structure, Gap, GapKind, Line, StructuralEvidence};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Frame {
    pub index: usize,
    pub time_ms: Option<u64>,
    pub digest: String,
    pub size: [u32; 2],
    pub sharpness: f64,
    pub clipped_fraction: f64,
    pub low_detail: bool,
    pub duplicate: bool,
    pub change: Option<f64>,
    pub mask_reliable: bool,
    pub asymmetric: Option<bool>,
    pub silhouette_residual: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structural: Option<StructuralEvidence>,
}

impl Frame {
    /// Local visual continuity needs review. Closed slots are retained for
    /// verification, with no default damage prompt on a symmetric intact part.
    pub fn has_break(&self) -> bool {
        self.mask_reliable
            && self.structural.as_ref().is_some_and(|e| {
                e.components.is_some_and(|n| n > 1)
                    || e.gaps.iter().any(|g| g.kind != GapKind::Slot)
            })
    }
}
pub(crate) fn round(x: f64) -> f64 {
    (x * 10000.).round() / 10000.
}

pub(crate) fn measure(
    im: &GrayImage,
    prev: Option<&GrayImage>,
    index: usize,
    time_ms: Option<u64>,
    digest: String,
) -> (Frame, GrayImage) {
    let (w, h) = im.dimensions();
    let thumb = resize(im, 32, 24, FilterType::Triangle);
    let change = prev.map(|p| {
        round(
            thumb
                .as_raw()
                .iter()
                .zip(p.as_raw())
                .map(|(&x, &y)| x.abs_diff(y) as u32)
                .sum::<u32>() as f64
                / (255. * 768.),
        )
    });
    let mut lap = 0f64;
    let mut clipped = 0usize;
    let mut edge = Vec::with_capacity(2 * (w + h) as usize);
    for (x, y, p) in im.enumerate_pixels() {
        let v = p[0];
        clipped += usize::from(!(5..=250).contains(&v));
        if x == 0 || y == 0 || x == w - 1 || y == h - 1 {
            edge.push(v);
            continue;
        }
        let d = 4 * v as i32
            - im[(x - 1, y)][0] as i32
            - im[(x + 1, y)][0] as i32
            - im[(x, y - 1)][0] as i32
            - im[(x, y + 1)][0] as i32;
        lap += (d * d) as f64;
    }
    let sharpness = round(lap / ((w - 2) * (h - 2)) as f64);
    edge.sort_unstable();
    let bg = edge[edge.len() / 2];
    let flat = edge[edge.len() * 19 / 20] - edge[edge.len() / 20] <= 24;
    // Only estimate bilateral symmetry of an isolated silhouette on a flat
    // field. Repeated foreground runs and busy borders weaken the mask.
    let fg = |x, y| im[(x, y)][0].abs_diff(bg) > 28;
    let (mut left, mut right, mut top, mut bottom) = (w, 0, h, 0);
    let (mut n, mut runs) = (0, 0);
    for y in 0..h {
        let mut last = false;
        for x in 0..w {
            let pixel = fg(x, y);
            if pixel {
                n += 1;
                if !last {
                    runs += 1;
                }
                left = left.min(x);
                right = right.max(x);
                top = top.min(y);
                bottom = bottom.max(y);
            }
            last = pixel;
        }
    }
    let reliable = flat
        && n > w * h / 100
        && n < w * h * 95 / 100
        && left > 0
        && top > 0
        && right < w - 1
        && bottom < h - 1
        && runs <= h * 4;
    let residual = reliable.then(|| {
        let mut mismatch = 0;
        for y in top..=bottom {
            for x in left..=right {
                mismatch += usize::from(fg(x, y) && !fg(right - (x - left), y));
            }
        }
        round(mismatch as f64 / n as f64)
    });
    let structural = if reliable {
        let mask: Vec<_> = im.as_raw().iter().map(|v| v.abs_diff(bg) > 28).collect();
        mask_structure(&mask, w as usize, h as usize)
    } else if index == 0 && sharpness >= 12. {
        let lines = lines::candidates(im);
        (!lines.is_empty()).then_some(StructuralEvidence {
            lines,
            ..Default::default()
        })
    } else {
        None
    };
    (
        Frame {
            index,
            time_ms,
            digest,
            size: [w, h],
            sharpness,
            clipped_fraction: round(clipped as f64 / (w * h) as f64),
            low_detail: sharpness < 12.,
            duplicate: change.is_some_and(|v| v < 0.012),
            change,
            mask_reliable: reliable,
            asymmetric: residual.map(|v| v > 0.14),
            silhouette_residual: residual,
            structural,
        },
        thumb,
    )
}

// Preserve temporal coverage instead of returning twelve adjacent frames
// from the same sharp moment. Thresholds are acquisition heuristics.
pub fn select_frames(frames: &[Frame]) -> Vec<usize> {
    let mut result = vec![];
    for bin in frames.chunks(frames.len().div_ceil(12).max(1)) {
        if let Some(f) = bin
            .iter()
            .filter(|f| !f.low_detail && !f.duplicate)
            .max_by(|a, b| {
                let score = |f: &Frame| f.sharpness.ln_1p() * (1. - 0.5 * f.clipped_fraction);
                score(a).total_cmp(&score(b))
            })
        {
            result.push(f.index);
        }
    }
    result
}
