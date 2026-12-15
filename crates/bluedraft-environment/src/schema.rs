use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    pub version: u32,
    #[serde(default)]
    pub title: String,
    pub terrain: Terrain,
    #[serde(default)]
    pub paths: Vec<PathSpec>,
    #[serde(default)]
    pub pads: Vec<Pad>,
    #[serde(default)]
    pub strokes: Vec<Stroke>,
    #[serde(default)]
    pub scatter: Scatter,
    // The application retains camera, lighting and project references. The
    // geometry compiler never fetches a URL or opens an asset from a recipe.
    #[serde(default)]
    pub stage: serde_json::Value,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Terrain {
    pub seed: u32,
    pub span: f32,
    pub cells: usize,
    pub relief: f32,
    pub frequency: f32,
    pub roughness: f32,
    pub crags: f32,
    pub erosion: u32,
    pub datum: f32,
    pub peaks: Vec<Peak>,
    pub elevation: Option<Elevation>,
}
impl Default for Terrain {
    fn default() -> Self {
        Self {
            seed: 73,
            span: 240.,
            cells: 384,
            relief: 20.,
            frequency: 2.6,
            roughness: 0.56,
            crags: 0.,
            erosion: 5,
            datum: 0.,
            peaks: vec![],
            elevation: None,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Peak {
    pub at: [f32; 2],
    pub size: [f32; 2],
    pub rise: f32,
    #[serde(default)]
    pub yaw: f32,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Elevation {
    pub width: usize,
    pub depth: usize,
    /// Heights in metres, north-west to south-east in row-major order.
    pub heights: Vec<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PathKind {
    Road,
    Trail,
    Stream,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PathSpec {
    pub id: String,
    pub kind: PathKind,
    /// x, y (elevation), z. The road centre height is explicit at each knot.
    pub points: Vec<[f32; 3]>,
    pub width: f32,
    pub shoulder: f32,
    #[serde(default)]
    pub crown: f32,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pad {
    pub at: [f32; 3],
    pub size: [f32; 2],
    #[serde(default)]
    pub yaw: f32,
    pub feather: f32,
    #[serde(default)]
    pub cut: bool,
    #[serde(default)]
    pub hardscape: bool,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Op {
    Raise,
    Lower,
    Level,
    Smooth,
    Rock,
    Soil,
    Snow,
    Water,
    Clear,
    Exclude,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stroke {
    pub op: Op,
    pub radius: f32,
    pub strength: f32,
    #[serde(default)]
    pub level: f32,
    pub points: Vec<[f32; 2]>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Scatter {
    pub rocks: u32,
    pub trees: u32,
    pub grass: u32,
    pub gap: f32,
}
impl Default for Scatter {
    fn default() -> Self {
        Self {
            rocks: 500,
            trees: 100,
            grass: 900,
            gap: 1.1,
        }
    }
}
fn valid_xy(p: [f32; 2], limit: f32) -> bool {
    p.iter().all(|v| v.abs() <= limit)
}
fn valid_xyz(p: [f32; 3], limit: f32) -> bool {
    valid_xy([p[0], p[2]], limit) && p[1].abs() <= 10000.
}
fn positive(size: [f32; 2]) -> bool {
    size.iter().all(|n| (0.05..=8000.).contains(n))
}
impl Recipe {
    pub fn read(data: &[u8]) -> Result<Self, String> {
        if data.len() > 8 * 1024 * 1024 {
            return Err("Environment file exceeds 8 MiB".into());
        }
        let r: Self = serde_json::from_slice(data)
            .map_err(|e| format!("Invalid environment document. {e}"))?;
        r.validate()?;
        Ok(r)
    }
    pub fn validate(&self) -> Result<(), String> {
        let t = &self.terrain;
        if self.version != 1 {
            return Err("Unsupported environment version".into());
        }
        if !(32..=768).contains(&t.cells)
            || !(8.0..=4096.0).contains(&t.span)
            || !(0.0..=1500.).contains(&t.relief)
            || !(0.25..=32.).contains(&t.frequency)
            || !(0.0..=1.).contains(&t.roughness)
            || !(0.0..=1.).contains(&t.crags)
            || t.erosion > 40
            || t.datum.abs() > 10000.
        {
            return Err("Terrain is outside the supported size, relief or detail range".into());
        }
        if self.paths.len() > 16
            || self.strokes.len() > 512
            || self.pads.len() > 128
            || t.peaks.len() > 64
            || self.title.len() > 256
        {
            return Err("Too many terrain layers or the name is too long".into());
        }
        if let Some(e) = &t.elevation {
            if !(2..=768).contains(&e.width)
                || !(2..=768).contains(&e.depth)
                || e.width * e.depth != e.heights.len()
                || e.heights.iter().any(|x| !x.is_finite() || x.abs() > 10000.)
            {
                return Err("Elevation data does not match the grid".into());
            }
        }
        if t.peaks.iter().any(|p| {
            !valid_xy(p.at, t.span)
                || !positive(p.size)
                || p.rise.abs() > 2000.
                || !p.yaw.is_finite()
        }) {
            return Err("Invalid terrain peak".into());
        }
        if self.pads.iter().any(|p| {
            !valid_xyz(p.at, t.span)
                || !positive(p.size)
                || !(0.0..=t.span).contains(&p.feather)
                || !p.yaw.is_finite()
        }) {
            return Err("Invalid level pad".into());
        }
        let mut count = 0;
        for (i, p) in self.paths.iter().enumerate() {
            if p.id.is_empty() || p.id.len() > 128 || self.paths[..i].iter().any(|o| o.id == p.id) {
                return Err("Every path must have a unique name".into());
            }
            if !(2..=96).contains(&p.points.len())
                || !(0.2..=t.span * 0.5).contains(&p.width)
                || !(0.0..=t.span * 0.5).contains(&p.shoulder)
                || p.crown.abs() > 10.
                || p.points.iter().any(|a| !valid_xyz(*a, t.span * 0.5))
            {
                return Err("Check path points, elevation and width".into());
            }
            for s in p.points.windows(2) {
                let len = (s[1][0] - s[0][0]).hypot(s[1][2] - s[0][2]);
                if len < 0.025 {
                    return Err("Separate adjacent path points".into());
                }
                count += (len / t.span * 256.).ceil() as usize;
            }
        }
        if count > 8192 {
            return Err("Total path length exceeds the interactive budget".into());
        }
        let mut work = 0f64;
        for s in &self.strokes {
            if !(0.01..=t.span).contains(&s.radius)
                || !(0.0..=1000.).contains(&s.strength)
                || s.level.abs() > 10000.
                || s.points.is_empty()
                || s.points.len() > 1024
                || s.points.iter().any(|p| !valid_xy(*p, t.span))
            {
                return Err("Check brush radius, strength or stroke points".into());
            }
            let span = (2. * s.radius / t.span * t.cells as f32 + 4.) as f64;
            work += span * span * s.points.len() as f64;
            for ab in s.points.windows(2) {
                let dx = ((ab[0][0] - ab[1][0]) / t.span * t.cells as f32).abs() as f64;
                let dz = ((ab[0][1] - ab[1][1]) / t.span * t.cells as f32).abs() as f64;
                work += span * (dx + dz) + dx * dz;
            }
        }
        if work > 160_000_000. {
            return Err(
                "Brush footprint budget reached. Reduce the number or size of strokes".into(),
            );
        }
        let d = &self.scatter;
        if d.rocks > 8192 || d.grass > 32768 || d.trees > 8192 || !(0.0..=200.).contains(&d.gap) {
            return Err("Scatter settings exceed the instance budget".into());
        }
        Ok(())
    }
}
