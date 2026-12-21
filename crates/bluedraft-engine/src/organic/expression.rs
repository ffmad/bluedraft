//! Facial controls for separated, high-contrast graphic features. We do not
//! infer skin landmarks on continuous faces, or assume a UV island is an eye.
//! The additional joints are children of the head. They never enter body IK.
use super::*;

const COLUMNS: usize = 5;
const CONTROLS: usize = 2 * COLUMNS;

#[derive(Clone, Copy)]
struct Patch {
    slot: usize,
    center: DVec3,
    size: DVec3,
    light: f64,
}
struct Group {
    patches: Vec<usize>,
    center: DVec3,
    size: DVec3,
    slope: DVec3,
}
pub(super) struct Face {
    groups: Vec<Group>,
    right: DVec3,
    up: DVec3,
    front: DVec3,
    head: usize,
    first: usize,
    painted: Vec<Point>,
    facets: Vec<([usize; 3], f64)>,
    total: f64,
}
fn luminance(part: &Part, d: &Value) -> f64 {
    let prim = &d["meshes"][part.mesh]["primitives"][part.prim];
    let pbr = prim["material"]
        .as_u64()
        .map(|m| &d["materials"][m as usize]["pbrMetallicRoughness"]);
    let factor = |i: usize| {
        pbr.and_then(|v| v["baseColorFactor"][i].as_f64())
            .unwrap_or(1.)
    };
    let channel = |i: usize| match &part.colors {
        Some(colors) => colors.iter().map(|c| c[i] as f64).sum::<f64>() / colors.len() as f64,
        None => factor(i),
    };
    0.2126 * channel(0) + 0.7152 * channel(1) + 0.0722 * channel(2)
}

impl Face {
    pub(super) fn detect(parts: &[Part], d: &Value, info: &Value) -> Option<Self> {
        let joints = info["joints"].as_array()?;
        let mut heads = joints
            .iter()
            .enumerate()
            .filter(|(_, v)| v["role"] == "head");
        let (head, h) = heads.next()?;
        if heads.next().is_some()
            || h["role_confidence"].as_f64().unwrap_or(0.) < 0.65
            || info["uncertain_roles"]
                .as_array()
                .is_some_and(|a| a.iter().any(|x| x["joint_id"] == h["id"]))
        {
            return None;
        }
        let rows = info["meshes"].as_array()?;
        let mut patches = Vec::new();
        for (slot, p) in parts.iter().enumerate() {
            let row = rows.iter().find(|m| m["id"] == p.id)?;
            let js = row["joints"].as_array()?;
            let ws = row["weights"].as_array()?;
            if p.verts.len() < 6 || p.verts.len() != js.len() || ws.len() != js.len() {
                continue;
            }
            let on_head = js.iter().zip(ws).all(|(j, w)| {
                (0..4)
                    .filter(|&i| j[i].as_u64() == Some(head as u64))
                    .filter_map(|i| w[i].as_f64())
                    .sum::<f64>()
                    >= 0.999
            });
            if !on_head {
                continue;
            }
            let (lo, hi) = extent(p.verts.iter().copied());
            patches.push(Patch {
                slot,
                center: (lo + hi) * 0.5,
                size: hi - lo,
                light: luminance(p, d),
            });
        }
        let volume = |p: &Patch| p.size.x * p.size.y * p.size.z;
        // For a loose mesh there is no authored gaze axis. Resolve the
        // yaw from the line between matching dark features, choosing its
        // sign on the side of the head where the pair actually sits.
        let mass = *patches
            .iter()
            .max_by(|a, b| volume(a).total_cmp(&volume(b)))?;
        let front = if let Some(axis) = h.get("rest_front") {
            DVec3::from_array(serde_json::from_value::<[f64; 3]>(axis.clone()).ok()?)
                .try_normalize()?
        } else {
            let width = mass.size.x.max(mass.size.z);
            let eyes: Vec<_> = patches
                .iter()
                .filter(|p| {
                    p.light <= 0.1
                        && p.light < mass.light * 0.44
                        && p.size.y > 0.052 * mass.size.y
                        && p.size.y < 0.40 * mass.size.y
                        && p.size.x.max(p.size.z) < width * 0.29
                })
                .collect();
            if eyes.len() > 32 {
                return None;
            }
            let mut orientation: Option<DVec3> = None;
            for (i, a) in eyes.iter().enumerate() {
                for b in &eyes[..i] {
                    let line = a.center - b.center;
                    if line.y.abs() > 0.33 * a.size.y
                        || line.length() < 0.17 * width
                        || (a.size.y - b.size.y).abs() > 0.27 * a.size.y
                        || (a.size.length() - b.size.length()).abs() > 0.23 * a.size.length()
                    {
                        continue;
                    }
                    let mid = (a.center + b.center) * 0.5 - mass.center;
                    let mut axis = line.cross(DVec3::Y).try_normalize()?;
                    if mid.dot(axis) < 0. {
                        axis = -axis
                    }
                    if mid.dot(axis) < 0.115 * width
                        || mid.dot(DVec3::Y.cross(axis)).abs() > 0.09 * width
                    {
                        continue;
                    }
                    if orientation.is_some_and(|v| v.dot(axis) < 0.994) {
                        return None;
                    }
                    orientation = Some(axis);
                }
            }
            orientation?
        };
        let right = DVec3::Y.cross(front).try_normalize()?;
        let up = front.cross(right);
        let project = |v: DVec3| DVec3::new(v.dot(right), v.dot(up), v.dot(front));
        for p in &mut patches {
            let (lo, hi) = extent(parts[p.slot].verts.iter().copied().map(project));
            p.center = (lo + hi) * 0.5;
            p.size = hi - lo;
        }
        let skull = *patches.iter().find(|p| p.slot == mass.slot)?;
        let width = skull.size.x;
        let height = skull.size.y;
        if width.min(height).min(skull.size.z) < 1e-6 {
            return None;
        }
        let place = |p: &Patch| (p.center - skull.center) / skull.size;
        let ink = |p: &Patch| p.light <= 0.10 && p.light < skull.light * 0.44;
        let mut left = None;
        let mut other = None;
        for &p in &patches {
            let rel = place(&p);
            if !ink(&p)
                || !(0.20..=0.69).contains(&rel.z)
                || rel.y.abs() > 0.29
                || !(0.085..=0.405).contains(&rel.x.abs())
                || !(0.047..=0.225).contains(&(p.size.x / width))
                || !(0.064..=0.39).contains(&(p.size.y / height))
                || !(0.45..=2.5).contains(&(p.size.y / p.size.x))
                || p.size.z > p.size.x * 1.32
            {
                continue;
            }
            let hand = if rel.x < 0. { &mut left } else { &mut other };
            if hand.replace(p).is_some() {
                return None;
            }
        }
        let (a, b) = (left?, other?);
        let delta = (a.center - b.center).abs();
        let gap = delta.x;
        if delta.y > 0.33 * a.size.y
            || delta.z > 0.44 * a.size.x
            || ((a.size - b.size).abs() / a.size).max_element() > 0.27
            || ((a.center + b.center) * 0.5 - skull.center).x.abs() > width * 0.055
            || gap < 2.0 * a.size.x
        {
            return None;
        }
        let mut groups = Vec::new();
        let mut gloss = 0;
        let mut make = |p: Patch, eyes: bool| {
            let points = &parts[p.slot].verts;
            // A local tangent plane keeps the moving feature on a slanted brow.
            let mut sq = DVec3::ZERO;
            let mut cross = DVec3::ZERO;
            for &v in points {
                let q = project(v) - p.center;
                sq += q * q;
                cross += q * q.z;
            }
            let slope = (cross / sq.max(DVec3::splat(1e-12)))
                .clamp(DVec3::splat(-0.75), DVec3::splat(0.75));
            let mut slots = vec![p.slot];
            if eyes {
                for g in &patches {
                    let rel = (g.center - p.center) / p.size;
                    if g.light > 0.52
                        && g.size.x < p.size.x * 0.46
                        && g.size.y < p.size.y * 0.46
                        && rel.x.abs() < 0.49
                        && rel.y.abs() < 0.49
                        && (0.02..0.96).contains(&rel.z)
                    {
                        slots.push(g.slot)
                    }
                }
            }
            let bright = slots.len() > 1;
            groups.push(Group {
                patches: slots,
                center: p.center,
                size: p.size,
                slope,
            });
            bright
        };
        for p in [a, b] {
            gloss += usize::from(make(p, true))
        }
        // A mouth needs a curved line, below and between both eyes. A
        // compact nose alone or an arbitrary dark spot is not enough.
        let mut mouths = patches.iter().copied().filter(|p| {
            let rel = place(p);
            let below = (a.center.y - p.center.y) / height;
            if !ink(p)
                || rel.x.abs() > 0.105
                || !(0.075..=0.41).contains(&below)
                || !(0.27..0.72).contains(&rel.z)
                || !(0.20..0.88).contains(&(p.size.x / gap))
                || p.size.x < 1.9 * p.size.y
                || p.size.z > 0.39 * p.size.x
            {
                return false;
            }
            let mut bins = [(0., 0_u32); 3];
            for &v in &parts[p.slot].verts {
                let q = project(v) - p.center;
                let x = q.x / p.size.x;
                let i = if x < -0.32 {
                    0
                } else if x > 0.32 {
                    2
                } else if x.abs() < 0.15 {
                    1
                } else {
                    continue;
                };
                bins[i].0 += q.y;
                bins[i].1 += 1;
            }
            if bins.iter().any(|a| a.1 == 0) {
                return false;
            }
            let y = bins.map(|a| a.0 / f64::from(a.1));
            (0.5 * (y[0] + y[2]) - y[1]).abs() > 0.115 * p.size.y
        });
        if let Some(p) = mouths.next().filter(|_| mouths.next().is_none()) {
            make(p, false);
        }
        if gloss < 2 && groups.len() < 3 {
            return None;
        }
        Some(Self {
            groups,
            right,
            up,
            front,
            head,
            first: joints.len(),
            painted: vec![],
            facets: vec![],
            total: 0.,
        })
    }

    // Five columns and two rows per feature. Each vertex is bilinearly
    // attached to four controls in the same head-local space as its glints.
    pub(super) fn bind(
        &mut self,
        pack: &mut Pack,
        r: &Rig,
        base: usize,
        parts: &[(usize, usize, usize)],
        info: &mut Value,
    ) -> Result<()> {
        let p = r.p[self.head];
        let mut inverse = r.p.clone();
        let mut ranges = Vec::new();
        let mut controls = Vec::new();
        let mut remap = vec![usize::MAX; r.points.len()];
        for (slot, g) in self.groups.iter().enumerate() {
            let start = inverse.len();
            let title = ["eye_left", "eye_right", "mouth"][slot];
            for i in 0..CONTROLS {
                let node=pack.push("nodes",json!({"name":format!("BD_Face_{title}_{i}"),"translation":[0,0,0],"extras":{"bluedraftFace":title,"control":i}}))?;
                let root = &mut pack.d["nodes"][base + self.head];
                if root["children"].is_null() {
                    root["children"] = json!([])
                }
                root["children"]
                    .as_array_mut()
                    .context("invalid head")?
                    .push(json!(node));
                pack.d["skins"][0]["joints"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!(node));
                inverse.push(p);
                controls.push(node);
            }
            for &part in &g.patches {
                let (mesh, prim, lo) = parts[part];
                let end = parts.get(part + 1).map_or(r.points.len(), |p| p.2);
                let mut j = Vec::new();
                let mut w = Vec::new();
                for (i, v) in r.points[lo..end].iter().enumerate() {
                    let x = ((v.p.dot(self.right) - g.center.x) / g.size.x + 0.5).clamp(0., 1.)
                        * (COLUMNS - 1) as f64;
                    let y = ((v.p.dot(self.up) - g.center.y) / g.size.y + 0.5).clamp(0., 1.);
                    let ix = (x.floor() as usize).min(COLUMNS - 2);
                    let l = x - ix as f64;
                    let s = (start + 2 * ix) as u16;
                    let weights = [(1. - l) * (1. - y), (1. - l) * y, l * (1. - y), l * y];
                    for (k, value) in weights.into_iter().enumerate() {
                        let index = if value == 0. { 0 } else { s + k as u16 };
                        j.extend(index.to_le_bytes())
                    }
                    remap[i + lo] = self.painted.len();
                    self.painted.push(Point {
                        p: v.p,
                        j: [s, s + 1, s + 2, s + 3].map(|j| j - self.first as u16),
                        w: weights,
                    });
                    w.push(weights);
                }
                let ji = pack.bytes(j, "VEC4", end - lo, 5123, true)?;
                let wi = pack.floats(w.into_iter(), "VEC4", true)?;
                let attrs = &mut pack.d["meshes"][mesh]["primitives"][prim]["attributes"];
                attrs["JOINTS_0"] = json!(ji);
                attrs["WEIGHTS_0"] = json!(wi);
                ranges
                    .push(json!({"mesh":mesh,"primitive":prim,"feature":title,"vertices":end-lo}));
            }
        }
        for &[a, b, c] in &r.faces {
            let p = r.points[a].p;
            let area = (r.points[b].p - p).cross(r.points[c].p - p).length();
            self.total += area;
            if remap[a] != usize::MAX && area > 0. {
                self.facets.push(([remap[a], remap[b], remap[c]], area))
            }
        }
        let ib = pack.floats(
            inverse
                .into_iter()
                .map(|v| DMat4::from_translation(-v).to_cols_array()),
            "MAT4",
            false,
        )?;
        pack.d["skins"][0]["inverseBindMatrices"] = json!(ib);
        info["joints"][self.head]["rest_front"] = json!(self.front.to_array());
        info["face"] = json!({"schema":"bluedraft.expression.v1","head":self.head,"front":self.front.to_array(),"controls":controls,
            "mouth":self.groups.len()==3,"patches":ranges,"source":"paired_geometry"});
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
struct Acting {
    close: [f64; 2], // positive closes the lids, negative opens them
    glance: f64,
    tilt: f64,
    grin: f64,
    smirk: f64,
    gasp: f64,
}

fn ease(u: f64) -> f64 {
    let x = u.clamp(0., 1.);
    x * x * (3. - 2. * x)
}
fn hold(t: f64, in_start: f64, attack: f64, out_start: f64, release: f64) -> f64 {
    ease((t - in_start) / attack) * (1. - ease((t - out_start) / release))
}
const WORDS: [&str; 7] = ["blink", "wink", "squint", "widen", "smile", "frown", "gasp"];
fn act(beat: &Value, cue: &Value, k: usize, variant: &str) -> Acting {
    let t = k as f64;
    let a = cue["start"].as_f64().unwrap();
    let b = cue["end"].as_f64().unwrap();
    let n = (b - a).max(1.);
    let u = (t - a) / n;
    let mark = cue["frame"]
        .as_f64()
        .filter(|f| *f > a && *f <= b)
        .unwrap_or((a + b) * 0.5);
    let w = hold(u, 0., 0.23, 0.73, 0.27);
    let camera = beat["focus"] == "camera";
    let shy = beat["attitude"] == "embarrassed";
    let smug = beat["attitude"] == "overconfident";
    let eager = variant == "playful";
    let alert = variant == "alert";
    let hand = beat["side"].as_f64().unwrap_or(1.).signum();
    let mut f = Acting::default();
    let blink = |center: f64, span: f64| {
        let rate = (n / 20.).clamp(0.32, 1.);
        hold(
            t,
            center - 3.3 * rate,
            3.2 * rate,
            center + span * rate,
            5. * rate,
        )
    };
    match beat["kind"].as_str().unwrap_or("") {
        "look" if camera => {
            // Resolve the address by looking into the lens. Let a confident
            // wink play *after* eye contact, with a quiet, sustained finish.
            let arrive = ease(u / 0.33);
            f.grin = if shy {
                -0.38 * w
            } else {
                arrive * if eager { 1. } else { 0.61 }
            };
            f.smirk = if shy {
                -0.5 * w
            } else {
                arrive * if smug { 0.85 } else { 0.35 }
            };
            f.close = [blink(a + 0.22 * n, 1.) - 0.12 * w; 2];
            f.glance = if shy { -0.71 * w } else { 0. };
            if eager && !shy && n > 22. {
                f.close[0] += hold(u, 0.56, 0.077, 0.78, 0.11);
            }
        }
        "look" | "reach" => {
            let snap = hold(u, 0., 0.09, 0.34, 0.46);
            f.glance = hand * snap * if alert { 1. } else { 0.75 };
            f.close = [-0.24 * w + blink(a + 0.68 * n, 1.); 2];
            f.close[1] += if alert { 0.45 * snap } else { 0. };
            f.gasp = if alert { 0.91 * w } else { 0.55 * w };
            f.tilt = 0.35 * w;
        }
        "hesitate" => {
            let challenge = if eager {
                0.26
            } else if alert {
                0.72
            } else {
                0.54
            };
            f.close = [challenge * w, (challenge - 0.23) * w];
            f.tilt = if smug { w } else { -0.45 * w };
            f.glance = -hand * hold(u, 0.18, 0.14, 0.51, 0.15);
            f.smirk = w;
            f.grin = if alert { -0.76 * w } else { 0.24 * w };
        }
        "tap" => {
            let expect = hold(t, a, (mark - a) * 0.45, mark - 4., 4.);
            let bounce = hold(t, mark, 5., mark + 9., 12.);
            let reflex = blink(mark + 0.5, 1.);
            f.close = [0.46 * expect + reflex - 0.26 * bounce; 2];
            f.glance = hand * expect;
            f.gasp = bounce;
            f.tilt = expect;
            f.grin = -0.47 * expect;
        }
        "crouch" | "recoil" => {
            f.close = [if beat["kind"] == "recoil" {
                -0.33 * w
            } else {
                0.69 * w
            }; 2];
            f.gasp = if beat["kind"] == "recoil" {
                0.92 * w
            } else {
                0.
            };
            f.grin = -0.64 * w;
        }
        "jump" => {
            let land = hold(t, mark - 5., 4., mark + 2., 7.);
            let air = hold(t, a, (mark - a) * 0.35, mark - 6., 5.);
            f.close = [land - 0.22 * air; 2];
            f.gasp = if eager { 0.31 * air } else { 0.9 * air };
            f.grin = if shy { -0.9 * w } else { 0.55 * air };
        }
        "settle" => {
            f.grin = if shy { -0.95 * w } else { w };
            f.glance = if shy { -hand * w } else { 0. };
            f.close = [if shy { 0.64 * w } else { 0.3 * w }; 2];
            if shy {
                f.close[1] += 0.42 * blink(a + 0.55 * n, 2.);
            }
        }
        _ => {
            f.close = [blink(a + 0.43 * n, 1.); 2];
            f.grin = 0.36 * w;
        }
    }
    if let Some(words) = beat["expression"].as_array() {
        if beat["face_only"] == true {
            f = Acting::default()
        }
        for word in words {
            match word.as_str() {
                Some("blink") => f.close = [blink(a + n * 0.47, 2.); 2],
                Some("wink") => {
                    f.close = [0.; 2];
                    f.close[usize::from(beat["wink_side"] == 1)] = hold(u, 0.31, 0.12, 0.69, 0.14);
                }
                Some("squint") => {
                    f.close = [0.68 * w; 2];
                    f.tilt = w
                }
                Some("widen") => f.close = [-0.34 * w; 2],
                Some("smile") => {
                    f.grin = w;
                    f.gasp = 0.;
                }
                Some("frown") => {
                    f.grin = -w;
                    f.gasp = 0.;
                    f.tilt = -w;
                    f.smirk = 0.;
                }
                Some("gasp") => {
                    f.gasp = w;
                    f.grin = 0.;
                    if words.len() == 1 {
                        f.close = [-0.3 * w; 2];
                    }
                }
                _ => {}
            }
        }
    }
    if beat["still_eyes"] == true {
        f.close = [0.; 2];
        f.tilt = 0.;
        f.glance = 0.
    }
    if beat["still_mouth"] == true {
        f.grin = 0.;
        f.smirk = 0.;
        f.gasp = 0.
    }
    f
}
impl Group {
    fn displacement(&self, g: usize, k: usize, a: Acting) -> DVec3 {
        let x = (k / 2) as f64 * 2. / (COLUMNS - 1) as f64 - 1.;
        let y = (k % 2) as f64 - 0.5;
        let (dx, dy) = if g < 2 {
            let s = if g == 0 { -1. } else { 1. };
            let c = a.close[g].clamp(-0.34, 1.);
            let fold = c.max(0.);
            let bow = (0.092 - 0.255 * x * x) * fold;
            (
                0.13 * a.glance + 0.09 * x * fold,
                -0.878 * c * y + bow + 0.07 * a.tilt * s * x,
            )
        } else {
            // Keep the corners of the mouth attached. Curl them in opposite
            // directions on a smirk. Compress to a rounded intake for a gasp.
            let curl = if a.grin >= 0. { 0.41 } else { 1.09 };
            (
                x * (0.105 * a.grin * (1. - a.gasp) - 0.30 * a.gasp),
                curl * a.grin * (x * x - 0.44)
                    + 0.23 * a.smirk * x
                    + a.gasp * (0.95 * y - 0.92 * x * x + 0.26),
            )
        };
        let u = dx * self.size.x;
        let v = dy * self.size.y;
        DVec3::new(u, v, u * self.slope.x + v * self.slope.y)
    }
}
pub(super) fn validate(req: &Value, face: Option<&Face>) -> Result<()> {
    if let Some(words) = req["beats"].as_array() {
        for b in words {
            let Some(values) = b.get("expression") else {
                continue;
            };
            let list = values.as_array().context("Expressions must be an array")?;
            ensure!(
                list.len() <= 2,
                "Choose one eye and one mouth cue per beat."
            );
            let mut used = [false; 2];
            for value in list {
                let slot = WORDS
                    .iter()
                    .position(|&v| value == v)
                    .context("Unsupported face cue")?;
                let mouth = usize::from(slot >= 4);
                ensure!(!used[mouth], "Choose one eye and one mouth cue per beat.");
                used[mouth] = true;
                let f=face.context("No reliable eye pair on this head. Use separate eye meshes with highlights, or remove the face cue.")?;
                ensure!(
                    mouth == 0 || f.groups.len() > 2,
                    "No curved mouth found. Use a separate smile mesh or remove this cue."
                );
            }
        }
    }
    Ok(())
}
impl Face {
    fn changed_fraction(&self, deformed: &[DVec3]) -> f64 {
        let mut bad = 0.;
        for &([a, b, c], area) in &self.facets {
            let now = (deformed[b] - deformed[a])
                .cross(deformed[c] - deformed[a])
                .length_squared();
            if now > 4. * area * area || now < 0.25 * area * area {
                bad += area
            }
        }
        let cost = bad / self.total.max(1e-16);
        cost
    }
    pub(super) fn animate(
        &self,
        pack: &mut Pack,
        base: usize,
        req: &Value,
        cues: &[Value],
        name: &str,
        clock: &[f64],
        prefix: usize,
        fractions: &mut [f64],
    ) -> Result<Value> {
        let count = self.groups.len() * CONTROLS;
        let mut data = vec![vec![[0.; 3]; clock.len()]; count];
        let mut winks = Vec::new();
        let mut strength = vec![1.0; clock.len()];
        let mut opening = [1.0f64; 2];
        let mut max_width = 0_f64;
        for (bi, cue) in cues.iter().enumerate() {
            let beat = &req["beats"][bi];
            let start = cue["start"].as_u64().context("cue start")? as usize;
            let end = cue["end"].as_u64().context("cue end")? as usize;
            let gain = match beat["acting"].as_str() {
                Some("still") => 0.,
                Some("subtle") => 0.63,
                _ => 1.,
            };
            let mut emphasis = 0.;
            let mut at = 0;
            for k in start.max(prefix)..=end {
                let f = act(beat, cue, k, name);
                strength[k] = gain;
                let effort = (f.close[0] - f.close[1]).abs() * gain;
                if effort > emphasis {
                    at = k;
                    emphasis = effort
                }
                for (j, g) in self.groups.iter().enumerate() {
                    for c in 0..CONTROLS {
                        let d = g.displacement(j, c, f);
                        data[j * CONTROLS + c][k] =
                            (d.x * self.right + d.y * self.up + d.z * self.front).to_array();
                    }
                }
            }
            if emphasis > 0.8 {
                winks.push(json!({"beat":bi,"frame":at}));
            }
        }
        // Two closing lids can distort more surface than a single wink.
        // Fit their travel to this mesh's remaining area budget before
        // applying the user's intensity. Never reduce the body's motion.
        let mut deformed = vec![DVec3::ZERO; self.painted.len()];
        let mut offsets = deformed.clone();
        let mut caps = vec![1.0f64; clock.len()];
        let mut before = 0.0_f64;
        for k in prefix..clock.len() {
            for (d, p) in offsets.iter_mut().zip(&self.painted) {
                *d = DVec3::ZERO;
                for i in 0..4 {
                    *d += DVec3::from_array(data[p.j[i] as usize][k]) * p.w[i]
                }
            }
            let limit = (0.00490 - fractions[k]).max(0.);
            let mut cost = |scale: f64| {
                for ((q, p), delta) in deformed.iter_mut().zip(&self.painted).zip(&offsets) {
                    *q = p.p + scale * *delta
                }
                self.changed_fraction(&deformed)
            };
            let full = cost(1.);
            before = before.max(full);
            if full > limit {
                let (mut lo, mut hi) = (0., 1.);
                for _ in 0..8 {
                    let m = (lo + hi) * 0.5;
                    if cost(m) <= limit {
                        lo = m
                    } else {
                        hi = m
                    }
                }
                caps[k] = lo;
            }
        }
        let min_face_gain = caps.iter().copied().fold(1.0, f64::min);
        for k in prefix..clock.len() {
            // A short lead-in avoids popping into and out of the limit.
            let mut gain = caps[k];
            for j in k.saturating_sub(3).max(prefix)..(k + 4).min(clock.len()) {
                gain = gain.min(caps[j] + 0.115 * k.abs_diff(j) as f64)
            }
            for channel in &mut data {
                channel[k] = channel[k].map(|v| v * gain * strength[k])
            }
        }
        if prefix > 0 {
            let pinned = req["lock"]["face"].as_array().context(
                "The saved take has no matching expression controls. Start a fresh performance.",
            )?;
            ensure!(pinned.len() == count, "Expression rig changed");
            for (j, row) in pinned.iter().enumerate() {
                ensure!(
                    row["node"] == base + self.first + j,
                    "Expression binding changed"
                );
                let keys: Vec<[f64; 3]> = serde_json::from_value(row["keys"].clone())?;
                ensure!(
                    keys.len() == prefix && keys.iter().flatten().all(|v| v.is_finite()),
                    "Expression lock length"
                );
                data[j][..prefix].copy_from_slice(&keys);
                let outgoing = DVec3::from_array(keys[prefix - 1]);
                for (k, d) in data[j][prefix..].iter_mut().take(6).enumerate() {
                    *d = outgoing
                        .lerp(DVec3::from_array(*d), ease((k + 1) as f64 / 6.))
                        .to_array()
                }
            }
        }
        // Recheck the actual eyelid and lip deformation against the same
        // whole-skin area budget as the body. Head motion here is rigid.
        let mut deformed = vec![DVec3::ZERO; self.painted.len()];
        let mut face_fraction = 0_f64;
        for k in 0..clock.len() {
            for (q, p) in deformed.iter_mut().zip(&self.painted) {
                *q = p.p;
                for i in 0..4 {
                    *q += DVec3::from_array(data[p.j[i] as usize][k]) * p.w[i]
                }
            }
            let cost = self.changed_fraction(&deformed);
            face_fraction = face_fraction.max(cost);
            fractions[k] += cost;
            for (g, patch) in self.groups.iter().enumerate() {
                let point = |c: usize| DVec3::from_array(data[g * CONTROLS + c][k]);
                let width = 1. + (point(CONTROLS - 2) - point(0)).dot(self.right) / patch.size.x;
                let height = 1. + (point(1) - point(0)).dot(self.up) / patch.size.y;
                ensure!(
                    height > 0.10 && width > 0.32 && height < 2.1 && width < 1.5,
                    "Facial control folded or stretched outside its range"
                );
                if g < 2 {
                    opening[g] = opening[g].min(height)
                } else {
                    max_width = max_width.max(width)
                }
            }
        }
        for (j, row) in data.into_iter().enumerate() {
            let output = pack.floats(row.into_iter(), "VEC3", false)?;
            let anim = &mut pack.d["animations"][0];
            let input = anim["samplers"][0]["input"].clone();
            let i = anim["samplers"].as_array().unwrap().len();
            anim["samplers"]
                .as_array_mut()
                .unwrap()
                .push(json!({"input":input,"output":output,"interpolation":"LINEAR"}));
            anim["channels"].as_array_mut().unwrap().push(
                json!({"target":{"node":base+self.first+j,"path":"translation"},"sampler":i}),
            );
        }
        Ok(
            json!({"controls":count,"winks":winks,"peak_facial_area_fraction":face_fraction,"before_fit_face_fraction":before,"minimum_fit_gain":min_face_gain,"min_aperture":opening,"max_mouth_width_ratio":max_width,"protected_samples":prefix}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn eye_and_mouth_are_independent_and_recover_at_the_cut() {
        let b = json!({"kind":"look","expression":["wink","smile"],"wink_side":1});
        let c = json!({"start":12,"end":84});
        let peak = act(&b, &c, 48, "measured");
        assert_eq!(peak.close, [0., 1.]);
        assert_eq!(peak.grin, 1.);
        let end = act(&b, &c, 84, "measured");
        assert_eq!(end.close, [0.; 2]);
        assert_eq!(end.grin, 0.);
        let a = act(&json!({"kind":"tap","still_eyes":true}), &c, 48, "playful");
        assert_eq!(a.close, [0.; 2]);
    }
    #[test]
    fn absent_facial_landmarks_never_authorize_a_wink() {
        assert!(validate(&json!({"beats":[{"expression":["wink"]}]}), None).is_err());
        assert!(validate(&json!({"beats":[{"kind":"tap"}]}), None).is_ok());
    }
    #[test]
    fn glints_follow_the_same_lid_patch_as_the_eye() {
        let g = Group {
            center: DVec3::ZERO,
            size: DVec3::ONE,
            slope: DVec3::ZERO,
            patches: vec![0, 1],
        };
        let d = Acting {
            close: [1., 0.],
            ..Default::default()
        };
        let height = 1. + (g.displacement(0, 3, d) - g.displacement(0, 2, d)).y;
        assert!(height > 0.1 && height < 0.18);
        assert_eq!(g.displacement(1, 3, d), DVec3::ZERO);
        assert!(g.displacement(0, 3, d).y > g.displacement(0, 1, d).y);
    }
}
