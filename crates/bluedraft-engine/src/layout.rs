//! Parametric layout in blueprint coordinates. The same resolved solids drive the
//! solver, portable detail previews and native build. No project code is executed.
mod placement;
mod profile;
mod solid;
use crate::schema::{
    BlueprintSpec, ExprOrNum::Num, MaterialClass, PartRole, PartSpec, Provenance, Units,
};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

type Vars = BTreeMap<String, f64>;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayoutSpec {
    pub palette: BTreeMap<String, String>,
    pub solids: String,
    /// A generated layout carries its review with it. Raw capture media stay local.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spatial_revision: Option<String>,
    #[serde(default)]
    pub lock_faces: bool,
    /// Maximum chord error (in blueprint units) for automatic radial segments
    /// and bevels. Omit to preserve the original fixed segment counts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chord_error: Option<f64>,
    #[serde(default)]
    pub merge_layers: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Placement {
    pub id: String,
    pub layer: String,
    pub finish: String,
    pub center: [f64; 3],
    pub size: [f64; 3],
    pub unit: [f64; 3],
    pub shift: [f64; 3],
    pub count: usize,
    /// Mesh-only relief on the low and high ends of each nominal axis.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relief: Option<[[f64; 2]; 3]>,
    #[serde(skip)]
    flat: Option<solid::Flat>,
    #[serde(skip)]
    contour: Option<profile::Contour>,
    #[serde(skip)]
    fine_bars: bool,
    #[serde(skip)]
    face_span: [f64; 3],
    #[serde(skip)]
    support: Option<String>,
    #[serde(skip)]
    primitive: String,
    #[serde(skip)]
    steps: Vec<(usize, usize, f64)>,
}

#[derive(Debug, Serialize)]
pub struct Assembly {
    pub solids: Vec<Placement>,
    pub bindings: BTreeSet<String>,
    #[serde(skip)]
    pub sculta: String,
    #[serde(skip)]
    pub bake: Value,
    #[serde(skip)]
    anchors: Vars,
    #[serde(skip)]
    finishes: BTreeMap<String, Finish>,
}

#[derive(Debug)]
struct Finish {
    class: MaterialClass,
    color: String,
    rgb: [f64; 3],
    metal: f64,
    rough: f64,
}
impl Finish {
    fn parse(text: &str) -> Result<Self> {
        let (profile, h) = text.split_once(':').unwrap_or(("polymer", text));
        let (class, metal, rough) = match profile {
            "polymer" => (MaterialClass::MattePolymer, 0.025, 0.46),
            "rubber" => (MaterialClass::DarkRubber, 0., 0.67),
            "steel" => (MaterialClass::BrushedSteel, 0.88, 0.31),
            "metal" => (MaterialClass::AnodizedMetal, 0.74, 0.39),
            "gloss" => (MaterialClass::GlossyPolymer, 0., 0.2),
            "brass" => (MaterialClass::CopperGold, 0.91, 0.27),
            _ => bail!(
                "unknown finish {profile}, expected polymer, rubber, steel, metal, gloss or brass"
            ),
        };
        let h = h.trim_start_matches('#');
        ensure!(
            h.len() == 6 && h.bytes().all(|b| b.is_ascii_hexdigit()),
            "expected RRGGBB color"
        );
        let value = u32::from_str_radix(h, 16)?;
        let rgb = [16, 8, 0].map(|n| ((value >> n) & 255u32) as f64 / 255.);
        crate::verify_tex::check_layout_finish(class, rgb, metal, rough)?;
        Ok(Self {
            class,
            color: format!("#{h}"),
            rgb,
            metal,
            rough,
        })
    }
}

fn check_id(s: &str) -> Result<()> {
    ensure!(
        s.len() <= 64
            && s.starts_with(|c: char| c.is_ascii_alphabetic())
            && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'),
        "expected simple identifier, got {s:?}"
    );
    Ok(())
}

impl LayoutSpec {
    /// Bind only variables referenced by this layout. Anchors never persist as user controls.
    pub fn compile(&self, spec: &BlueprintSpec, values: &Vars) -> Result<Assembly> {
        ensure!(
            spec.build
                .as_ref()
                .is_none_or(|b| b.root_sculta.is_none() && b.geometry_libraries.is_empty()),
            "choose [layout] or an explicit Sculta recipe and libraries"
        );
        ensure!(
            self.solids.len() <= 256 * 1024 && self.palette.len() <= 128,
            "layout exceeds source or palette limit"
        );
        if let Some(d) = self.chord_error {
            ensure!(
                d.is_finite() && d > 0.,
                "chord_error must be finite and positive"
            );
        }
        let mut env = values.clone();
        let mut anchors = Vars::new();
        let mut bindings = BTreeSet::new();
        let mut finishes = BTreeMap::new();
        let mut styles = BTreeMap::new();
        for (id, preset) in &self.palette {
            check_id(id)?;
            let f = Finish::parse(preset).with_context(|| format!("layout.palette.{id}"))?;
            let mut style = json!({"metallic":f.metal, "roughness":f.rough, "grain_amp":0.045, "wear":0.0, "grime":0.0});
            if f.metal > 0.5 {
                style["grain"] = json!("brushed");
            }
            styles.insert(id, style);
            finishes.insert(id.clone(), f);
        }
        let mut solids: Vec<Placement> = Vec::new();
        let mut active = vec!["main"];
        let mut layers = BTreeSet::new();
        let mut sculta = format!("units(\"{}\")\n", spec.meta.units.label());
        let mut total = 0;
        for (i, raw) in self.solids.lines().enumerate() {
            let line = raw.split('#').next().unwrap().trim();
            if line.is_empty() {
                continue;
            }
            let at = || format!("layout.solids line {} ({line})", i + 1);
            if let Some(name) = line.strip_prefix(':') {
                active = name.split(',').map(str::trim).collect();
                ensure!(
                    active.len() <= 2 && active.first() != active.get(1),
                    "{}: expected a layer or a pair of distinct layers",
                    at()
                );
                for name in &active {
                    check_id(name).with_context(at)?;
                }
                ensure!(
                    active.len() != 2 || !spec.vars.contains_key("side"),
                    "{}: paired layers reserve side",
                    at()
                );
                continue;
            }
            for (ordinal, &layer) in active.iter().enumerate() {
                if active.len() == 2 {
                    env.insert("side".to_string(), if ordinal == 0 { -1. } else { 1. });
                }
                ensure!(solids.len() < 512, "maximum 512 layout solids");
                let expanded = line.replace('@', &format!("{layer}_"));
                let p = placement::place(
                    &expanded,
                    layer,
                    spec.meta.units,
                    self,
                    &solids,
                    &env,
                    &mut bindings,
                )
                .with_context(at)?;
                ensure!(
                    !solids.iter().any(|s| s.id == p.id)
                        && !spec.parts.iter().any(|s| s.id == p.id),
                    "{}: duplicate id {}",
                    at(),
                    p.id
                );
                total += p.count;
                ensure!(total <= 4096, "{}: more than 4096 instances", at());
                finishes
                    .get(&p.finish)
                    .with_context(|| format!("{}: unknown finish {}", at(), p.finish))?;
                for (label, vals) in [(["x", "y", "z"], p.center), (["w", "h", "d"], p.size)] {
                    for (k, v) in label.into_iter().zip(vals) {
                        let key = format!("{}.{k}", p.id);
                        ensure!(
                            !spec.vars.contains_key(&key),
                            "anchor {key} shadows a variable"
                        );
                        env.insert(key.clone(), v);
                        anchors.insert(key, v);
                    }
                }
                layers.insert(layer);
                solids.push(p);
            }
            if active.len() == 2 {
                env.remove("side");
            }
        }
        ensure!(!solids.is_empty(), "layout.solids is empty");
        ensure!(
            !solids.iter().any(|s| layers.contains(s.id.as_str())),
            "layer and solid names must be distinct"
        );
        if !self.lock_faces {
            solid::relieve_caps(&mut solids, spec.meta.units, self.chord_error)?;
        }
        for p in &solids {
            p.emit(&finishes[&p.finish], &mut sculta);
        }
        let res = self.resolution.unwrap_or(1536);
        ensure!(
            (256..=4096).contains(&res),
            "layout.resolution must be 256..4096"
        );
        // Keep names and per-solid material checks even when surfaces share a single atlas.
        // Do not bake occlusion from the stationary shell into moving surfaces.
        // The baker accepts both individual names and full layer names here.
        let moving: BTreeSet<_> = spec
            .joints
            .iter()
            .flat_map(|j| &j.part_ids)
            .map(|id| id.strip_prefix('@').unwrap_or(id))
            .collect();
        let split = if self.merge_layers { vec![] } else { vec!["*"] };
        let bake = json!({"preset":"industrial_clean","root_name":"assembly_root","material_name":"surface","group_mode":"layers",
            "layers":layers,"split_patterns":split,"preserve_layer_transforms":true,
            "preserve_input_extras":true,"ground_y0":false,"ao_scope":"smart_layers",
            "interior_layers":moving,
            "max_density_ratio":spec.meta.budget.max_texel_density_ratio,
            "ao_dirs":48,"ao_sm_res":512,"atlas_groups":[{"name":"main","patterns":["*"],"res":res}],
            "styles":styles});
        bindings.retain(|key| spec.vars.contains_key(key));
        Ok(Assembly {
            solids,
            bindings,
            sculta,
            bake,
            anchors,
            finishes,
        })
    }

    pub(crate) fn expand(
        &self,
        spec: &BlueprintSpec,
        vars: &mut Vars,
    ) -> Result<(BlueprintSpec, BTreeMap<String, MaterialClass>)> {
        let a = self.compile(spec, vars)?;
        let mut out = spec.clone();
        let mut mesh_material_classes: BTreeMap<String, MaterialClass> = BTreeMap::new();
        vars.extend(a.anchors);
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        let mut seen = BTreeSet::new();
        for s in &a.solids {
            let f = &a.finishes[&s.finish];
            if self.merge_layers {
                mesh_material_classes.insert(s.id.clone(), f.class);
            }
            for i in 0..3 {
                low[i] = low[i].min(s.center[i] - s.size[i] / 2.);
                high[i] = high[i].max(s.center[i] + s.size[i] / 2.);
            }
            let mut pos = s.center;
            let mut size = s.size;
            let mut names = vec![s.id.clone()];
            let id = if self.merge_layers {
                if !seen.insert(&s.layer) {
                    continue;
                }
                ensure!(
                    !spec.parts.iter().any(|p| p.id == s.layer),
                    "duplicate merged id {}",
                    s.layer
                );
                names = vec![s.layer.clone()];
                for member in a.solids.iter().filter(|v| v.layer == s.layer) {
                    names.push(member.id.clone());
                    for i in 0..3 {
                        let left =
                            (pos[i] - size[i] * 0.5).min(member.center[i] - member.size[i] * 0.5);
                        let right =
                            (pos[i] + size[i] * 0.5).max(member.center[i] + member.size[i] * 0.5);
                        pos[i] = (left + right) * 0.5;
                        size[i] = right - left;
                    }
                }
                &s.layer
            } else {
                &s.id
            };
            let mut p: PartSpec = serde_json::from_value(json!({"id":id,"pos":pos,"size":size}))?;
            p.role = PartRole::Structure;
            p.layer = s.layer.clone();
            p.material_class = Some(f.class);
            p.color = Some(f.color.clone());
            p.provenance = Provenance::Solved;
            p.mesh_patterns = names;
            out.parts.push(p);
        }
        let env = &mut out.envelope;
        if env.is_omitted() {
            env.width = Num(0.);
            env.height = Num(0.);
            env.depth = Num(0.);
            env.corner_radius = Num(0.);
            env.wall_thickness = Num(0.);
        }
        if matches!(
            (&env.width, &env.height, &env.depth),
            (Num(0.), Num(0.), Num(0.))
        ) {
            ensure!(
                spec.parts.is_empty(),
                "mixed layouts require explicit envelope dimensions"
            );
            env.width = Num(high[0] - low[0]);
            env.height = Num(high[1] - low[1]);
            env.depth = Num(high[2] - low[2]);
            env.origin = [
                Num((low[0] + high[0]) / 2.),
                Num(low[1]),
                Num((low[2] + high[2]) / 2.),
            ];
        } else {
            ensure!(
                ![&env.width, &env.height, &env.depth]
                    .iter()
                    .any(|v| matches!(v, Num(0.))),
                "declare all three envelope dimensions or omit them for automatic bounds"
            );
        }
        let expand_ids = |names: &mut Vec<String>| -> Result<()> {
            let mut ids = Vec::new();
            for input in names.iter() {
                if let Some(group) = input.strip_prefix('@') {
                    let n = ids.len();
                    ids.extend(
                        out.parts[spec.parts.len()..]
                            .iter()
                            .filter(|s| s.layer == group)
                            .map(|s| s.id.clone()),
                    );
                    ensure!(ids.len() > n, "unknown or empty layout layer {group}");
                } else {
                    ensure!(
                        out.parts.iter().any(|p| p.id == *input),
                        "unknown joint part {input}"
                    );
                    ids.push(input.clone());
                }
            }
            ensure!(
                ids.iter().collect::<BTreeSet<_>>().len() == ids.len(),
                "duplicate joint member"
            );
            *names = ids;
            Ok(())
        };
        for joint in &mut out.joints {
            expand_ids(&mut joint.part_ids)?;
            expand_ids(&mut joint.obstacles)?;
        }
        Ok((out, mesh_material_classes))
    }
}

/// Reuse the exact dimensions selected by the global solver, including bounded parameters.
pub fn resolved(spec: &BlueprintSpec) -> Result<Assembly> {
    let mut values = crate::solve::solve_blueprint(spec)?.vars;
    values.retain(|k, _| spec.vars.contains_key(k));
    spec.layout
        .as_ref()
        .context("expected [layout]")?
        .compile(spec, &values)
}
