//! Opt-in numerical lighting for film checks. Never execute paths or scene
//! snippets provided by a plan. Keep fast foreground scores alongside PT.
use super::*;
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Studio {
    spp: u32,
    size: f64,
    ground: [f64; 3],
    roughness: f64,
    rotation: f64,
    #[serde(default)]
    bloom: f64,
    lights: Vec<Light>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Light {
    size: [f64; 2],
    power: f64,
    temp: f64,
    pos: [f64; 3],
    az: f64,
    el: f64,
    dist: f64,
}
impl Studio {
    pub(super) fn validate(&self) -> Result<()> {
        ensure!(
            (1..=4096).contains(&self.spp)
                && self.size > 0.
                && (0.0..=1.).contains(&self.bloom)
                && (0.0..=1.).contains(&self.roughness)
                && self.ground.iter().all(|c| (0.0..=1.).contains(c)),
            "invalid studio"
        );
        ensure!(
            self.lights.len() <= 16
                && self.lights.iter().all(|l| l.size.iter().all(|s| *s > 0.)
                    && l.power >= 0.
                    && l.temp > 0.
                    && l.dist > 0.),
            "invalid area light"
        );
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn path_tracing_requires_safe_light_parameters() {
        let mut s: Studio = serde_json::from_value(
            json!({"size":2,"ground":[0,0,0],"rotation":0,"roughness":0.8,"lights":[],"spp":64}),
        )
        .unwrap();
        assert!(s.validate().is_ok());
        s.spp = 0;
        assert!(s.validate().is_err());
    }
}
