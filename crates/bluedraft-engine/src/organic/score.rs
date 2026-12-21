//! Compile organic takes against the exact same skin as capture. A protected
//! prefix can have a different sampling clock, including a retimed recording.
use super::*;
#[derive(Deserialize)]
struct Sample {
    #[serde(default)]
    sole_lift_m: f64,
    root: [f64; 3],
    local: Vec<[f64; 4]>,
}
impl Sample {
    fn pose(self, r: &Rig, delta: bool) -> Result<Pose> {
        let root = DVec3::from_array(self.root) + if delta { r.p[0] } else { DVec3::ZERO };
        let local = self
            .local
            .into_iter()
            .map(DQuat::from_array)
            .collect::<Vec<_>>();
        ensure!(
            root.is_finite()
                && local.len() == r.p.len()
                && local.iter().all(|q| (q.length_squared() - 1.).abs() < 1e-5),
            "invalid joint sample"
        );
        Ok(Pose { root, local })
    }
}
// Rotate a free elbow around the shoulder-to-hand line. This changes
// the skin at the elbow without spending any of the reach tolerance or
// moving the hand pivot. Preserve its world orientation as well.
fn swivel(r: &Rig, p: &mut Pose, hand: usize, angle: f64, roll: f64) {
    let elbow = r.parent[hand];
    let shoulder = r.parent[elbow];
    if shoulder == 0 || angle.abs() + roll.abs() < 1e-10 {
        return;
    }
    let w = p.world(r);
    let axis = (w.p[hand] - w.p[shoulder]).normalize_or_zero();
    if axis.length_squared() < 0.5 {
        return;
    }
    let delta = DQuat::from_axis_angle(axis, angle);
    let parent = w.rot[r.parent[shoulder]];
    let axis2 = (w.p[elbow] - w.p[shoulder]).normalize_or_zero();
    if axis2.length_squared() < 0.5 {
        return;
    }
    let twist = DQuat::from_axis_angle(axis2, roll);
    p.local[shoulder] = (parent.inverse() * delta * twist * w.rot[shoulder]).normalize();
    p.local[elbow] =
        ((delta * twist * w.rot[shoulder]).inverse() * delta * w.rot[elbow]).normalize();
    p.local[hand] = ((delta * w.rot[elbow]).inverse() * w.rot[hand]).normalize();
}

// When a rigid turn would crease a continuous neck, solve the swing
// distribution instead of shrinking the gaze cue. Vary the base swing
// and axial twist, then re-aim from the *new* eye pivot. One set of
// parameters is eased over the beat, never a noisy per-frame choice.
struct LookFit {
    head: usize,
    neck: usize,
    front: DVec3,
    goal: DVec3,
    first: usize,
    last: usize,
}
impl LookFit {
    fn apply(&self, r: &Rig, base: &Pose, posed: &Pose, key: usize, x: [f64; 5]) -> Pose {
        let mut p = posed.clone();
        let (n, h) = (self.neck, self.head);
        let w = base.world(r);
        let phase = (key - self.first) as f64 / (self.last - self.first) as f64;
        let ease = |t: f64| {
            let z = t.clamp(0., 1.);
            z * z * (3. - 2. * z)
        };
        let mix = ease(phase / 0.42) * ease((1. - phase) / 0.32);
        let d = (self.goal - w.p[h]).normalize_or_zero();
        if d.length_squared() < 0.5 {
            return p;
        }
        let swing = DQuat::from_rotation_arc(w.rot[h] * self.front, d).to_scaled_axis();
        let delta = (x[0] * swing + DVec3::new(x[1], x[2], x[3])).clamp_length_max(1.12);
        p.local[n] =
            (w.rot[r.parent[n]].inverse() * DQuat::from_scaled_axis(delta * mix) * w.rot[n])
                .normalize();
        p.local[h] = base.local[h];
        let moved = p.world(r);
        let to = (self.goal - moved.p[h]).normalize_or_zero();
        if to.length_squared() < 0.5 {
            return posed.clone();
        }
        let turn = DQuat::from_rotation_arc(moved.rot[h] * self.front, to).to_scaled_axis();
        let turn = DQuat::from_scaled_axis(turn.clamp_length_max(1.44) * mix);
        let twist = DQuat::from_axis_angle(to, x[4] * mix);
        p.local[h] = (moved.rot[n].inverse() * twist * turn * moved.rot[h]).normalize();
        p
    }
    fn solve(
        &self,
        r: &Rig,
        audit: &SkinAudit,
        base: &[Pose],
        poses: &[Pose],
        mid: usize,
    ) -> [f64; 5] {
        // Bounded, deterministic search over evenly spaced triangles.
        // Only the full-resolution, all-key audit can accept a solution.
        let sample = r.faces.len().div_ceil(4500).max(1);
        let cost = |x: [f64; 5]| {
            let p = self.apply(r, &base[mid], &poses[mid], mid, x);
            let w = p.world(r);
            let toward = self.goal - w.p[self.head];
            if toward.length_squared() < 1e-16 {
                return f64::INFINITY;
            }
            let miss = toward.angle_between(w.rot[self.head] * self.front);
            let mut error = 0.;
            for (i, &[a, b, c]) in r.faces.iter().enumerate().step_by(sample) {
                let area = audit.rest[i];
                if area <= 1e-18 {
                    continue;
                }
                let at = |k: usize| w.skin(r, &r.points[k]);
                let v = at(a);
                let ratio = (at(b) - v).cross(at(c) - v).length() / area;
                // Soft barrier starts before the hard area test, allowing
                // the search to leave a poor initial basin.
                let compression = (1. - ratio).max(0.);
                let stretch = (ratio - 1.).max(0.) * 0.5;
                let strain = compression.max(stretch).min(2.);
                error += area * (strain.powi(4) + 4. * (strain - 0.44).max(0.).powi(2));
            }
            error * sample as f64 / audit.total.max(1e-18) + miss * miss + 0.0001 * x[4] * x[4]
        };
        let mut best = [0.4, 0., 0., 0., 0.];
        let mut loss = cost(best);
        for gain in [-0.32, 0., 0.2, 0.63, 0.85, 1.] {
            let x = [gain, 0., 0., 0., 0.];
            let value = cost(x);
            if value < loss {
                best = x;
                loss = value;
            }
        }
        for step in [0.32, 0.18, 0.11, 0.065, 0.035] {
            for j in 0..5 {
                let origin = best;
                for sign in [-1., 1.] {
                    let mut x = origin;
                    x[j] += sign * step;
                    let value = cost(x);
                    if value < loss {
                        best = x;
                        loss = value;
                    }
                }
            }
        }
        best
    }
}

// Assess skin area on every exported pose, including cuts. We can reduce
// rotations on local branches, never root travel or an approved prefix.
struct SkinAudit {
    rest: Vec<f64>,
    total: f64,
}
struct Evaluation {
    worst: f64,
    lo: DVec3,
    hi: DVec3,
    stress: Vec<f64>,
    fractions: Vec<f64>,
}
impl SkinAudit {
    fn new(r: &Rig) -> Self {
        let rest: Vec<_> = r
            .faces
            .iter()
            .map(|&[a, b, c]| {
                (r.points[b].p - r.points[a].p)
                    .cross(r.points[c].p - r.points[a].p)
                    .length()
            })
            .collect();
        let total = rest.iter().sum();
        Self { rest, total }
    }
    fn evaluate(&self, r: &Rig, poses: &[Pose], prefix: usize) -> Evaluation {
        self.corrected(r, poses, prefix, None)
    }
    fn corrected(
        &self,
        r: &Rig,
        poses: &[Pose],
        prefix: usize,
        library: Option<&conditioning::Library>,
    ) -> Evaluation {
        let mut ev = Evaluation {
            worst: 0.,
            lo: r.lo,
            hi: r.hi,
            stress: vec![0.; r.p.len()],
            fractions: Vec::with_capacity(poses.len()),
        };
        let mut pts = vec![DVec3::ZERO; r.points.len()];
        let mut strain = vec![0.; r.points.len()];
        for (t, p) in poses.iter().enumerate() {
            let w = p.world(r);
            let weights = library.map(|l| l.frame(t));
            for (i, (out, v)) in pts.iter_mut().zip(&r.points).enumerate() {
                let mut point = *v;
                if let (Some(l), Some(ref wt)) = (library, weights) {
                    point.p += l.offset(i, wt);
                }
                *out = w.skin(r, &point);
                ev.lo = ev.lo.min(*out);
                ev.hi = ev.hi.max(*out);
            }
            let mut bad = 0.;
            for (&[a, b, c], &area) in r.faces.iter().zip(&self.rest) {
                let now = (pts[b] - pts[a]).cross(pts[c] - pts[a]).length_squared();
                if now > 4. * area * area || now < 0.25 * area * area {
                    bad += area;
                    if t >= prefix {
                        for i in [a, b, c] {
                            strain[i] += area
                        }
                    }
                }
            }
            ev.fractions.push(if self.total > 0. {
                bad / self.total
            } else {
                0.
            });
            if self.total > 0. {
                ev.worst = ev.worst.max(bad / self.total)
            }
        }
        // Look up the influenced hierarchy once per vertex. A distressed seam
        // can be downstream of a joint that has no direct weights of its own.
        for (v, area) in r.points.iter().zip(strain) {
            if area == 0. {
                continue;
            }
            for (&j, &weight) in v.j.iter().zip(&v.w) {
                if weight == 0. {
                    continue;
                }
                let mut k = j as usize;
                while k > 0 {
                    ev.stress[k] += area * weight;
                    k = r.parent[k]
                }
            }
        }
        ev
    }
    fn fit(&self, r: &Rig, poses: &mut [Pose], prefix: usize) -> (Evaluation, f64, Vec<f64>) {
        let mut ev = self.evaluate(r, poses, prefix);
        // The protected prefix may rely on corrective shapes. Its raw LBS
        // error is invariant across candidates and cannot rank suffixes.
        // The final audit still covers the entire clip, including the hold.
        let editable = |row: &Evaluation| {
            row.fractions
                .iter()
                .skip(prefix)
                .copied()
                .fold(0., f64::max)
        };
        let initial = ev.worst;
        let mut gains = vec![1.; r.p.len()];
        if editable(&ev) <= 0.005 || prefix >= poses.len() {
            return (ev, initial, gains);
        }
        let source = poses.to_vec();
        let mut candidate = source.clone();
        let risk = ev.fractions.clone();
        // Only affected joint chains can be attenuated. Allow two more
        // levels of relief for broad membranes with very narrow roots.
        for g in [0.76, 0.56, 0.4, 0.28, 0.19, 0.125, 0.075, 0.04] {
            let peak = ev.stress.iter().copied().fold(0., f64::max);
            if peak <= 0. {
                break;
            }
            let mut gain = gains.clone();
            for (i, &s) in ev.stress.iter().enumerate().skip(1) {
                if s > 0.002 * peak {
                    gain[i] = g
                }
            }
            for (index, (p, start)) in candidate.iter_mut().zip(&source).enumerate().skip(prefix) {
                let u = if prefix == 0 {
                    1.
                } else {
                    ((index - prefix + 1) as f64 / 9.).min(1.)
                };
                let fade = u * u * (3. - 2. * u);
                for (k, q) in p.local.iter_mut().enumerate().skip(1) {
                    *q = if gain[k] == 1. {
                        start.local[k]
                    } else {
                        DQuat::IDENTITY
                            .slerp(start.local[k], 1. - fade * (1. - gain[k]))
                            .normalize()
                    };
                }
            }
            let next = self.evaluate(r, &candidate, prefix);
            if editable(&next) < editable(&ev) {
                ev = next;
                gains = gain;
                poses.clone_from_slice(&candidate);
                if editable(&ev) <= 0.00495 {
                    break;
                }
            }
        }
        // Restore the full stroke outside short strain bursts. Keep the
        // original fit if independent re-evaluation detects any overshoot.
        if editable(&ev) <= 0.005 {
            let mut distance: Vec<usize> = risk
                .iter()
                .map(|&v| if v > 0.0045 { 0 } else { 16 })
                .collect();
            for t in 1..distance.len() {
                distance[t] = distance[t].min(distance[t - 1] + 1);
            }
            for t in (1..distance.len()).rev() {
                distance[t - 1] = distance[t - 1].min(distance[t] + 1);
            }
            candidate.clone_from_slice(poses);
            for t in prefix..poses.len() {
                let u = distance[t].saturating_sub(4) as f64 / 12.;
                let ease = u * u * (3. - 2. * u);
                for (k, &gain) in gains.iter().enumerate().skip(1) {
                    if gain < 1. && u > 0. {
                        candidate[t].local[k] = poses[t].local[k]
                            .slerp(source[t].local[k], ease)
                            .normalize();
                    }
                }
            }
            let restored = self.evaluate(r, &candidate, prefix);
            if editable(&restored) <= 0.005 {
                ev = restored;
                poses.clone_from_slice(&candidate);
            }
        }
        (ev, initial, gains)
    }
}

// Ground a character only if the rest surface reaches the same plane
// below at least two different limb chains. A tail or a suspended pair
// of fins is not reliable evidence for a standing character.
fn stance_chains(r: &Rig, info: &Value) -> usize {
    let limb = |j: usize| {
        let role = info["joints"][j]["role"].as_str().unwrap_or("");
        matches!(
            role.split('_').next().unwrap_or(""),
            "forelimb" | "hindlimb" | "limb" | "foot" | "leg"
        )
    };
    let h = r.hi.y - r.lo.y;
    let mut chains = HashSet::new();
    for v in &r.points {
        if v.p.y > r.lo.y + 0.025 * h {
            continue;
        }
        for (&joint, &weight) in v.j.iter().zip(&v.w) {
            let mut k = joint as usize;
            if weight < 0.4 || !limb(k) || r.p[k].y > r.lo.y + 0.28 * h {
                continue;
            }
            while r.parent[k] != k && limb(r.parent[k]) {
                k = r.parent[k];
            }
            chains.insert(k);
        }
    }
    chains.len()
}

fn ground(r: &Rig, poses: &mut [Pose], prefix: usize, lifts: &[f64]) -> f64 {
    let lowest = |p: &Pose| {
        let w = p.world(r);
        r.points
            .iter()
            .map(|v| w.skin(r, v).y)
            .fold(f64::INFINITY, f64::min)
    };
    let cut_height = prefix
        .checked_sub(1)
        .map(|k| (lowest(&poses[k]) - r.lo.y).max(0.))
        .unwrap_or(0.);
    let mut largest = 0.0_f64;
    for (index, p) in poses.iter_mut().enumerate().skip(prefix) {
        let t = ((index + 1 - prefix) as f64 / 10.).min(1.);
        let lift = lifts[index] + cut_height * (1. - t * t * (3. - 2. * t));
        let dy = r.lo.y + lift - lowest(p);
        p.root.y += dy;
        largest = largest.max(dy.abs());
    }
    largest
}

pub(super) fn direct(
    pack: &mut Pack,
    r: &Rig,
    base: usize,
    req: &Value,
    info: &Value,
    face: Option<&expression::Face>,
    engine: &impl Fn(&Value) -> std::result::Result<Value, String>,
) -> Result<Value> {
    expression::validate(req, face)?;
    let mut names = vec!["measured", "alert", "playful"];
    let k = names.iter().position(|&n| req["variant"] == n).unwrap_or(0);
    names.swap(0, k);
    let mut times: Vec<f64> = vec![];
    let mut prefix = vec![];
    if let Some(lock) = req.get("lock") {
        times = serde_json::from_value(lock["times"].clone())?;
        let keys: Vec<Sample> = serde_json::from_value(lock["poses"].clone())?;
        ensure!(
            keys.len() <= 600
                && keys.len() == times.len()
                && times.first() == Some(&0.)
                && times.last().is_some_and(|t| *t <= 10.),
            "invalid lock"
        );
        for v in keys {
            prefix.push(v.pose(r, false)?)
        }
    }
    let mut anims = vec![];
    let mut checks = vec![];
    let mut lo = r.lo;
    let mut hi = r.hi;
    let audit = SkinAudit::new(r);
    let mut library = conditioning::Library::new(r, &pack.d, info);
    if let (Some(l), Some(keys)) = (&mut library, req.get("corrective_poses")) {
        l.restore(r, keys)?;
    }
    let supports = stance_chains(r, info);
    let mut retained = None::<Value>;
    for (i, name) in names.iter().enumerate() {
        let mut clock = times.clone();
        let mut poses = prefix.clone();
        let mut plan = json!({"op":"organic_perform","bounds":info["bounds"],"joints":info["joints"],"beats":req["beats"],"fps":48,"variant":name});
        for key in [
            "pacing_style",
            "support_height_m",
            "support_velocity_mps",
            "surface_pins",
            "strict_reach",
        ] {
            if let Some(value) = req.get(key) {
                plan[key] = value.clone()
            }
        }
        let mut take = engine(&plan).map_err(anyhow::Error::msg)?;
        ensure!(take["status"] == "ok", "motion refused: {}", take["reason"]);
        // A protected tap has a specific release and impact clock. Reuse
        // the selected reading's contact events in every new interpretation
        // of the ending. The visible poses and contact errors are remeasured.
        let replay = req["replay_beats"] == true && !prefix.is_empty();
        if replay {
            let mut end = 0u64;
            let mut locked_beats = 0;
            for b in req["beats"].as_array().context("replay beats")? {
                end += b["frames"].as_u64().context("beat frames")?;
                if end >= prefix.len() as u64 {
                    break;
                }
                locked_beats += 1;
            }
            if let Some(original) = &retained {
                for path in [
                    "/contacts/released_support_windows",
                    "/diagnostics/target_checks",
                ] {
                    if let (Some(rows), Some(old)) = (
                        take.pointer_mut(path).and_then(Value::as_array_mut),
                        original.pointer(path).and_then(Value::as_array),
                    ) {
                        let protected =
                            |e: &Value| e["beat_index"].as_u64().is_some_and(|k| k < locked_beats);
                        *rows = old
                            .iter()
                            .filter(|v| protected(v))
                            .chain(rows.iter().filter(|v| !protected(v)))
                            .cloned()
                            .collect();
                    }
                }
            } else {
                retained =
                    Some(json!({"contacts":take["contacts"],"diagnostics":take["diagnostics"]}));
            }
        }
        let raw_poses = take["poses"].take();
        let samples: Vec<Sample> = serde_json::from_value(raw_poses.clone())?;
        let full = req["replay_beats"] == true;
        if full {
            ensure!(
                prefix.len() < samples.len()
                    && times
                        .iter()
                        .enumerate()
                        .all(|(i, t)| (*t - i as f64 / 48.).abs() < 1e-5),
                "protected timing changed"
            )
        }
        ensure!((2..=481).contains(&samples.len()), "invalid score length");
        let start = if full {
            0.
        } else {
            clock.last().copied().unwrap_or(0.)
        };
        let mut delta = None;
        let mut lifts = vec![0.; prefix.len()];
        for (j, v) in samples.into_iter().enumerate() {
            if full && j < prefix.len() {
                if library.is_some() {
                    poses[j] = v.pose(r, true)?;
                }
                continue;
            }
            let lift = v.sole_lift_m;
            ensure!(lift.is_finite() && lift >= 0., "invalid airborne clearance");
            let mut p = v.pose(r, true)?;
            if let Some(cut) = prefix.last().filter(|_| !full) {
                if j == 0 {
                    delta = Some(p);
                    continue;
                }
                let first = delta.as_ref().context("missing boundary")?;
                let t = (j as f64 / 10.).min(1.);
                let ease = t * t * (3. - 2. * t);
                p.root += cut.root - first.root;
                for ((q, a), b) in p.local.iter_mut().zip(&cut.local).zip(&first.local) {
                    *q = (*a * b.inverse()).normalize().slerp(DQuat::IDENTITY, ease) * *q;
                }
            }
            lifts.push(lift);
            poses.push(p);
            clock.push(((start * 48.).round() + j as f64) / 48.);
        }
        // Rehearse a complete raw motion when the score is available. A
        // cut supplied as final, skinned poses has already passed through
        // grounding, expression, and corrective-shape fitting once.
        let preview = full && library.is_some();
        let (mut checked, raw, gains) =
            audit.fit(r, &mut poses, if preview { 0 } else { prefix.len() });
        if preview {
            poses[..prefix.len()].clone_from_slice(&prefix);
        }
        let planted = if full || prefix.is_empty() {
            plant::fit(r, &mut poses, prefix.len(), &raw_poses, &mut take, req)?
        } else {
            None
        };
        let strain_before_contact = checked.worst;
        let ground_fit = if planted.is_some() {
            checked = audit.evaluate(r, &poses, 0);
            planted
        } else if supports >= 2
            && take["diagnostics"]["capabilities"]["locomotion_mode"] == "legged"
        {
            let dy = ground(r, &mut poses, prefix.len(), &lifts);
            checked = audit.evaluate(r, &poses, prefix.len());
            Some(json!({"support_chains":supports,"max_correction_m":dy,"plane_y":r.lo.y}))
        } else {
            None
        };
        let strain_before_aim = checked.worst;
        let neutral = poses.clone();
        let mut cues = plant::events(r, &mut poses, req, &take, info, prefix.len(), name)?;
        // When a load-bearing creature has no neck to spare, keep a
        // smaller, honest glance. Sample the exported skin again and report
        // the angular miss rather than forcing the face through the chest.
        if cues.iter().any(|c| c.get("gaze_error_deg").is_some()) {
            checked = audit.evaluate(r, &poses, 0);
            if let Some(l) = library.as_mut() {
                if i == 0 && req.get("corrective_poses").is_none() && checked.worst > 0.0045 {
                    l.learn(r, &poses, &checked.fractions);
                }
            }
            for c in &mut cues {
                if library.is_some() {
                    continue;
                }
                let Some(h) = c["gaze_joint"].as_u64().map(|v| v as usize) else {
                    continue;
                };
                let mid = c["gaze_frame"].as_u64().context("gaze sample")? as usize;
                let a = (c["start"].as_u64().unwrap() as usize + 1).max(prefix.len());
                let b = c["end"].as_u64().unwrap() as usize;
                if a > b {
                    continue;
                }
                let mut peak = (a..=b)
                    .max_by(|&i, &j| checked.fractions[i].total_cmp(&checked.fractions[j]))
                    .unwrap();
                if checked.fractions[peak] <= 0.005 {
                    continue;
                }
                // Only a non-load-bearing forelimb may trade elbow swivel
                // for lower strain. Score both directions on the worst pose
                // and accept a change only if the whole interval improves.
                if let Some(j) = c.get("joint").and_then(Value::as_u64).map(|v| v as usize) {
                    let on_arm = |x: usize| {
                        info["joints"][x]["role"]
                            .as_str()
                            .is_some_and(|name| name.starts_with("forelimb"))
                    };
                    let support =
                        take["contacts"]["support_chains"]
                            .as_array()
                            .is_some_and(|arr| {
                                arr.iter()
                                    .any(|ch| ch["sole_joint_index"].as_u64() == Some(j as u64))
                            });
                    if !support && on_arm(j) && on_arm(r.parent[r.parent[j]]) {
                        let mut best = checked.fractions[peak];
                        let mut chosen = (0.0, 0.0);
                        let window = |k: usize| {
                            let x = (k - a + 1) as f64 / (b - a + 2) as f64;
                            let t = (4. * x.min(1. - x)).min(1.);
                            t * t * (3. - 2. * t)
                        };
                        'search: for angle in [0., 0.2, -0.2, 0.5, -0.5, 0.9, -0.9, 1.3, -1.3] {
                            for roll in [0., 0.3, -0.3, 0.7, -0.7, 1.1, -1.1] {
                                let mut p = poses[peak].clone();
                                swivel(r, &mut p, j, angle * window(peak), roll * window(peak));
                                let cost = audit.evaluate(r, &[p], 0).worst;
                                if cost < best {
                                    best = cost;
                                    chosen = (angle, roll);
                                }
                                if cost < 0.0043 {
                                    break 'search;
                                }
                            }
                        }
                        if chosen != (0., 0.) {
                            let mut trial = poses[a..=b].to_vec();
                            for (i, p) in trial.iter_mut().enumerate() {
                                swivel(r, p, j, chosen.0 * window(i + a), chosen.1 * window(i + a));
                            }
                            let score = audit.evaluate(r, &trial, 0);
                            if score.worst < checked.fractions[peak] {
                                poses[a..=b].clone_from_slice(&trial);
                                checked.fractions[a..=b].copy_from_slice(&score.fractions);
                                c["swivel_rad"] = json!(chosen.0);
                                c["shoulder_roll_rad"] = json!(chosen.1);
                                if score.worst <= 0.005 {
                                    continue;
                                }
                                peak = (a..=b)
                                    .max_by(|&i, &j| {
                                        checked.fractions[i].total_cmp(&checked.fractions[j])
                                    })
                                    .unwrap();
                            }
                        }
                    }
                }
                let neck = r.parent[h];
                if info["joints"][neck]["role"] == "neck"
                    && info["diagnostics"]["binding_method"] != "authored_pivots"
                    && a <= mid
                    && mid <= b
                    && b > a
                {
                    let fit = LookFit {
                        head: h,
                        neck,
                        front: DVec3::from_array(serde_json::from_value(c["front"].clone())?),
                        goal: DVec3::from_array(serde_json::from_value(c["target"].clone())?),
                        first: c["start"].as_u64().unwrap() as usize,
                        last: b,
                    };
                    let x = fit.solve(r, &audit, &neutral, &poses, mid);
                    let trial: Vec<_> = (a..=b)
                        .map(|k| fit.apply(r, &neutral[k], &poses[k], k, x))
                        .collect();
                    let score = audit.evaluate(r, &trial, 0);
                    if score.worst < checked.fractions[peak] {
                        poses[a..=b].clone_from_slice(&trial);
                        checked.fractions[a..=b].copy_from_slice(&score.fractions);
                        peak = (a..=b)
                            .max_by(|&i, &j| checked.fractions[i].total_cmp(&checked.fractions[j]))
                            .unwrap();
                        c["cervical_fit"] = json!({"swing":x,"area":score.worst});
                        let w = poses[mid].world(r);
                        c["gaze_error_deg"] = json!((w.rot[h] * fit.front)
                            .angle_between(fit.goal - w.p[h])
                            .to_degrees());
                        if score.worst <= 0.005 {
                            continue;
                        }
                    }
                }
                let trim = |base: &Pose, acted: &Pose, gain: f64| {
                    let mut trial = acted.clone();
                    let neck = r.parent[h];
                    for j in [h, neck] {
                        if j == h || info["joints"][j]["role"] == "neck" {
                            trial.local[j] = base.local[j].slerp(acted.local[j], gain).normalize();
                        }
                    }
                    trial
                };
                let mut gain = 1.0;
                let mut best = checked.fractions[peak];
                for f in [
                    0.9, 0.81, 0.65, 0.47, 0.32, 0.20, 0.135, 0.1, 0.075, 0.045, 0.0,
                ] {
                    let p = trim(&neutral[peak], &poses[peak], f);
                    let v = audit.evaluate(r, &[p], 0).worst;
                    if v < best {
                        gain = f;
                        best = v
                    }
                    if v <= 0.00485 {
                        break;
                    }
                }
                for k in a..=b {
                    poses[k] = trim(&neutral[k], &poses[k], gain);
                }
                let w = poses[mid].world(r);
                let dir = DVec3::from_array(serde_json::from_value(c["front"].clone())?);
                let goal = DVec3::from_array(serde_json::from_value(c["target"].clone())?);
                c["gaze_gain"] = json!(gain);
                c["gaze_error_deg"] =
                    json!((w.rot[h] * dir).angle_between(goal - w.p[h]).to_degrees());
            }
        }
        // The skin/aim budget can move a hand after the first IK pass. The
        // stage and the receipt must both see the exported contact, never a
        // pre-correction point. Keep the requested world-space goal immutable.
        for c in &mut cues {
            plant::refresh_reach(r, &poses, c)?;
        }
        let mut jumps = 0;
        for j in 1..poses.len() {
            for k in 0..r.p.len() {
                if poses[j].local[k].dot(poses[j - 1].local[k]) < 0. {
                    if j >= prefix.len() {
                        poses[j].local[k] = -poses[j].local[k]
                    } else {
                        jumps += 1
                    }
                }
            }
        }
        take["diagnostics"]["quat_flips"] = json!(jumps);
        if let Some(l) = &mut library {
            l.track(&poses, req, prefix.len())?;
            checked = audit.corrected(r, &poses, 0, Some(l));
            if l.refine(r, &poses, &checked.fractions, prefix.len()) {
                checked = audit.corrected(r, &poses, 0, Some(l));
            }
        } else if cues.iter().any(|c| c.get("gaze_error_deg").is_some()) {
            checked = audit.evaluate(r, &poses, 0);
        }
        if cues.iter().any(|c| c.get("gaze_error_deg").is_some()) {
            take["diagnostics"]["max_gaze_error_deg"] = json!(cues
                .iter()
                .filter_map(|c| c["gaze_error_deg"].as_f64())
                .fold(0f64, f64::max));
        }
        let paint = &info["diagnostics"]["head_face"];
        if let Some(samples) = paint["samples"].as_array().filter(|s| !s.is_empty()) {
            let h = info["joints"]
                .as_array()
                .and_then(|js| js.iter().position(|j| j["id"] == paint["head_joint"]))
                .context("unknown face joint")?;
            let points = samples
                .iter()
                .map(|s| {
                    s["vertex"]
                        .as_u64()
                        .and_then(|i| r.points.get(i as usize))
                        .context("missing face witness")
                })
                .collect::<Result<Vec<_>>>()?;
            let mut max_error = 0_f64;
            for pose in &poses {
                let w = pose.world(r);
                for v in &points {
                    max_error = max_error.max(w.skin(r, v).distance(w.influence(r, h, v.p)));
                }
            }
            take["diagnostics"]["painted_face"] = json!({"joint":h,"witnesses":points.len(),"frames":poses.len(),
                "has_eye_pair":paint["has_eye_pair"],"max_rigid_error_m":max_error,"height_m":r.hi.y-r.lo.y});
        }
        lo = lo.min(checked.lo);
        hi = hi.max(checked.hi);
        if let Some(l) = &library {
            l.bind(pack)?;
        }
        clip(pack, base, &poses, &clock)?;
        if let Some(l) = &library {
            l.export(pack, &poses)?
        }
        let acting = if let Some(f) = face {
            let details = f.animate(
                pack,
                base,
                req,
                &cues,
                name,
                &clock,
                prefix.len(),
                &mut checked.fractions,
            )?;
            checked.worst = checked.fractions.iter().copied().fold(0.0, f64::max);
            details
        } else {
            Value::Null
        };
        let worst = checked.worst;
        if let Some(winks) = acting["winks"].as_array() {
            for wink in winks {
                let beat = wink["beat"].as_u64().unwrap() as usize;
                cues[beat]["wink_frame"] = wink["frame"].clone();
            }
        }
        let mut anim = pack.d["animations"][0].take();
        if i > 0 {
            anim["name"] = json!(format!("actor / take_{name}"))
        }
        anim["extras"]["bluedraft"]["variant"] = json!(name);
        anims.push(anim);
        checks.push(json!({"variant":name,"expression":acting,"worst_stretched_area":worst,"sample_stride":1,"before_fit_stretched_area":raw,"before_contact_stretched_area":strain_before_contact,"before_aim_stretched_area":strain_before_aim,
            "peak_strain_frame":checked.fractions.iter().enumerate().max_by(|(_,a),(_,b)|a.total_cmp(b)).map(|(i,_)|i),"branch_gains":gains,"events":cues,"ground_fit":ground_fit,"protected_samples":prefix.len(),"diagnostics":take["diagnostics"]}));
    }
    pack.d["animations"] = Value::Array(anims);
    Ok(
        json!({"corrective_poses":library.as_ref().map(|l|l.keys()),"variants":names,"checks":checks,"motion_bounds":[lo.to_array(),hi.to_array()]}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shared_swing_reaims_from_the_moved_pivot_and_preserves_support() {
        let rig = Rig {
            p: vec![DVec3::ZERO, DVec3::Y, DVec3::Y * 1.2, DVec3::X],
            parent: vec![0, 0, 1, 0],
            lo: DVec3::ZERO,
            hi: DVec3::Y * 1.3,
            points: vec![],
            faces: vec![],
        };
        let mut p = Pose::rest(&rig);
        p.local[0] = DQuat::from_rotation_y(0.15);
        let look = LookFit {
            head: 2,
            neck: 1,
            first: 2,
            last: 50,
            front: DVec3::Z,
            goal: DVec3::new(-0.45, 0.15, 0.66),
        };
        let params = [0.4, -0.08, 0.06, 0., 0.11];
        let q = look.apply(&rig, &p, &p, 26, params).world(&rig);
        assert!(q.p[2].distance(rig.p[2]) > 0.02);
        assert!((q.rot[2] * look.front).angle_between(look.goal - q.p[2]) < 1e-7);
        assert_eq!(q.p[3], p.world(&rig).p[3]);
        for key in [2, 50] {
            let cut = look.apply(&rig, &p, &p, key, params).world(&rig);
            assert!(cut.p[2].distance(p.world(&rig).p[2]) < 1e-12);
            assert!(cut.rot[2].dot(p.world(&rig).rot[2]) > 1. - 1e-12);
        }
    }
    #[test]
    fn skin_relief_keeps_world_space_reach_and_remeasures_the_exported_point() {
        let r = Rig {
            p: vec![
                DVec3::ZERO,
                DVec3::Y,
                DVec3::X + DVec3::Y,
                DVec3::Z + DVec3::Y,
            ],
            parent: vec![0, 0, 1, 2],
            lo: DVec3::ZERO,
            hi: DVec3::ONE,
            points: vec![Point {
                p: DVec3::Y + DVec3::Z,
                j: [3, 2, 0, 0],
                w: [0.52, 0.48, 0., 0.],
            }],
            faces: vec![],
        };
        let mut p = Pose::rest(&r);
        p.local[0] = DQuat::from_rotation_y(0.27);
        p.local[1] = DQuat::from_rotation_x(-0.4);
        p.local[2] = DQuat::from_rotation_z(-0.16);
        let original = p.world(&r);
        swivel(&r, &mut p, 3, 0.5, -0.38);
        let final_pose = p.world(&r);
        assert!(final_pose.p[2].distance(original.p[2]) > 0.1);
        assert!(final_pose.p[3].distance(original.p[3]) < 1e-12);
        assert!(final_pose.rot[3].dot(original.rot[3]).abs() > 1. - 1e-12);
        // Stale point and zero residual must not survive a changed pose.
        p.root += 0.02 * DVec3::Y;
        let mut event = json!({"frame":0,"vertex":0,"joint":3,"point":[0,0,0],
            "goal":original.p[3].to_array(),"error_m":0.});
        plant::refresh_reach(&r, std::slice::from_ref(&p), &mut event).unwrap();
        let pt = DVec3::from_array(serde_json::from_value(event["point"].clone()).unwrap());
        assert!(pt.distance(p.world(&r).skin(&r, &r.points[0])) < 1e-12);
        assert!((event["error_m"].as_f64().unwrap() - 0.02).abs() < 1e-12);
    }
    #[test]
    fn planted_sole_respects_flight_and_protected_prefix() {
        let mut r = Rig {
            p: vec![DVec3::Y, DVec3::X, -DVec3::X],
            parent: vec![0, 0, 0],
            lo: -DVec3::X,
            hi: DVec3::ONE,
            points: vec![],
            faces: vec![],
        };
        let info =
            json!({"joints":[{"role":"root"},{"role":"hindlimb_tip"},{"role":"hindlimb_tip"}]});
        for k in 1..=2 {
            r.points.push(Point {
                p: r.p[k],
                j: [k as u16, 0, 0, 0],
                w: [1., 0., 0., 0.],
            });
            assert_eq!(stance_chains(&r, &info), k);
        }
        let mut poses = vec![Pose::rest(&r); 13];
        poses[0].root.y = 1.1;
        poses[10].root.y = 0.7;
        poses[11].root.x = 5.;
        let mut flight = vec![0.; 13];
        flight[11] = 0.4;
        ground(&r, &mut poses, 1, &flight);
        assert_eq!(poses[0].root.y, 1.1);
        assert!(poses[1].root.y > 1.08);
        assert_eq!(poses[10].root, DVec3::Y);
        assert_eq!(poses[11].root, DVec3::new(5., 1.4, 0.));
        assert_eq!(poses[12].root, DVec3::Y);
    }
    #[test]
    fn correct_distortion_but_keep_the_cut_and_root() {
        let single = |p, j| Point {
            p,
            j: [j, 0, 0, 0],
            w: [1., 0., 0., 0.],
        };
        let rig = Rig {
            p: vec![DVec3::ZERO, DVec3::X],
            parent: vec![0, 0],
            lo: DVec3::ZERO,
            hi: DVec3::ONE,
            points: vec![
                single(DVec3::ZERO, 0),
                single(DVec3::X, 0),
                single(DVec3::X + DVec3::Y, 1),
            ],
            faces: vec![[0, 1, 2]],
        };
        let rest = Pose::rest(&rig);
        let mut poses = vec![rest.clone(); 32];
        let safe = DQuat::from_rotation_z(0.57);
        poses[31].local[1] = safe;
        poses[10].local[1] = DQuat::from_rotation_z(1.44);
        poses[10].root = DVec3::X * 2.;
        let (audit, initial, gains) = SkinAudit::new(&rig).fit(&rig, &mut poses, 1);
        assert_eq!(initial, 1.);
        assert_eq!(audit.worst, 0.);
        assert!(gains[1] < 1. && gains[1] > 0.);
        assert_eq!(poses[10].root, DVec3::X * 2.);
        assert_eq!(poses[0].local, rest.local);
        assert!(poses[31].local[1].dot(safe) > 0.9999999);

        // The frozen part can depend on a corrective target. Its identical
        // raw peak must not mask a second, repairable fold after the cut.
        poses[0].local[1] = DQuat::from_rotation_z(1.44);
        poses[18].local[1] = poses[0].local[1];
        let locked = poses[0].local.clone();
        let (checked, _, _) = SkinAudit::new(&rig).fit(&rig, &mut poses, 1);
        assert_eq!(poses[0].local, locked);
        assert_eq!(checked.fractions[0], 1.);
        assert_eq!(checked.worst, 1.);
        assert!(checked.fractions[1..].iter().all(|&v| v == 0.));
    }
}
