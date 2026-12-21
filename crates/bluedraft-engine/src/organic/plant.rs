//! Final ground pass on the *bound*, blended mesh. Joint centres are not soles.
//! A plant follows its support in the support frame. An airborne interval
//! carries no contact claim. All distances in metres, glTF +Y up.
use super::*;

#[derive(Deserialize)]
struct Chain {
    sole_joint_index: usize,
    joint_indices: Vec<usize>,
}
#[derive(Deserialize, Clone, Copy)]
struct Step {
    #[serde(default)]
    airborne: bool,
    #[serde(default)]
    support_height_m: Option<f64>,
    #[serde(default)]
    support_velocity_mps: [f64; 3],
}
struct Foot {
    hip: usize,
    knee: usize,
    ankle: usize,
    bottom: usize,
    patch: Vec<usize>,
    active: Vec<bool>,
}
fn planar(v: DVec3) -> DVec3 {
    DVec3::new(v.x, 0., v.z)
}
fn ease(x: f64) -> f64 {
    let t = x.clamp(0., 1.);
    t * t * (3. - 2. * t)
}
fn rotate(p: &mut Pose, r: &Rig, i: usize, q: DQuat) {
    let w = p.world(r);
    p.local[i] = (w.rot[r.parent[i]].inverse() * q).normalize();
}

fn soft_cap(y: f64, cap: f64, band: f64) -> f64 {
    let d = (band - (y - cap).abs()).max(0.);
    y.min(cap) - d * d / (4. * band)
}

fn solve_leg(r: &Rig, p: &mut Pose, f: &Foot, goal: DVec3) {
    // Solve the distal joint, then use the measured skin residual to update
    // its target. A blended paw is not a rigid extension of the last bone.
    let offset = r.points[f.bottom].p - r.p[f.ankle];
    let mut endpoint = goal - offset;
    let mut best = None;
    let mut best_error = f64::INFINITY;
    for _ in 0..8 {
        solve_chain(r, p, f, endpoint);
        let w = p.world(r);
        let v = w.skin(r, &r.points[f.bottom]);
        let y = f
            .patch
            .iter()
            .map(|&i| w.skin(r, &r.points[i]).y)
            .fold(v.y, f64::min);
        let residual = goal - v + DVec3::Y * (v.y - y);
        if residual.length_squared() < 1e-16 {
            return;
        }
        if residual.length_squared() >= best_error {
            break;
        }
        best_error = residual.length_squared();
        best = Some([p.local[f.hip], p.local[f.knee], p.local[f.ankle]]);
        endpoint += residual;
    }
    if let Some([a, b, c]) = best {
        p.local[f.hip] = a;
        p.local[f.knee] = b;
        p.local[f.ankle] = c
    }
}
fn solve_chain(r: &Rig, p: &mut Pose, f: &Foot, target: DVec3) {
    let (a, b, c) = (f.hip, f.knee, f.ankle);
    let w = p.world(r);
    let u = r.p[b] - r.p[a];
    let v = r.p[c] - r.p[b];

    let delta = target - w.p[a];
    let d = delta.length().clamp(1e-8, u.length() + v.length());
    let dir = delta.normalize_or_zero();
    if dir.length_squared() < 0.5 {
        return;
    }
    let along = ((u.length_squared() + d * d - v.length_squared()) / (2. * d))
        .clamp(-u.length(), u.length());
    let rest_axis = (u + v).normalize_or_zero();
    let bend = u - rest_axis * rest_axis.dot(u);
    let mut pole = if bend.length() > u.length() * 0.01 {
        bend.normalize()
    } else {
        DVec3::Z
    };
    pole = (pole - dir * pole.dot(dir)).normalize_or_zero();
    if pole.length_squared() < 0.5 {
        pole = dir.any_orthonormal_vector()
    }
    let k = dir * along + pole * (u.length_squared() - along * along).max(0.).sqrt();
    if k.length_squared() < 1e-12 || (dir * d - k).length_squared() < 1e-12 {
        return;
    }
    rotate(
        p,
        r,
        a,
        DQuat::from_rotation_arc(u.normalize(), k.normalize()),
    );
    rotate(
        p,
        r,
        b,
        DQuat::from_rotation_arc(v.normalize(), (dir * d - k).normalize()),
    );
    rotate(p, r, c, DQuat::IDENTITY);
}
fn foot(r: &Rig, c: Chain, flags: &[Step], contacts: &Value, stationary: bool) -> Option<Foot> {
    let ankle = c.sole_joint_index;
    if ankle == 0 || ankle >= r.p.len() {
        return None;
    }
    let knee = r.parent[ankle];
    let hip = r.parent[knee];
    if hip == 0
        || c.joint_indices.len() < 3
        || r.p[hip].distance(r.p[knee]) < 1e-6
        || r.p[knee].distance(r.p[ankle]) < 1e-6
    {
        return None;
    }
    let h = r.hi.y - r.lo.y;
    let mut patch = vec![];
    for (i, v) in r.points.iter().enumerate() {
        let mut j = v.j[0] as usize;
        while j != 0 && j != knee && j != ankle {
            j = r.parent[j]
        }
        if j > 0 && v.p.y <= r.lo.y + 0.14 * h {
            patch.push(i)
        }
    }
    let bottom = *patch
        .iter()
        .min_by(|&&a, &&b| r.points[a].p.y.total_cmp(&r.points[b].p.y))?;
    if r.points[bottom].p.y - r.lo.y > 0.04 * h {
        return None;
    }
    patch.retain(|&i| r.points[i].p.y - r.points[bottom].p.y < 0.04 * h);
    let active = flags
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let released = contacts["released_support_windows"]
                .as_array()
                .is_some_and(|ws| {
                    ws.iter().any(|w| {
                        w["sole_joint_index"] == ankle
                            && w["start_frame"].as_u64().is_some_and(|a| a <= i as u64)
                            && w["end_frame"].as_u64().is_some_and(|b| b >= i as u64)
                    })
                });
            !s.airborne
                && !released
                && (stationary
                    || contacts["stance_windows"].as_array().is_some_and(|a| {
                        a.iter().any(|w| {
                            w["sole_joint_index"] == ankle
                                && w["start_frame"].as_u64().is_some_and(|k| k <= i as u64)
                                && w["end_frame"].as_u64().is_some_and(|k| k >= i as u64)
                        })
                    }))
        })
        .collect();
    Some(Foot {
        hip,
        knee,
        ankle,
        patch,
        bottom,
        active,
    })
}
pub(super) fn between(a: &Pose, b: &Pose, t: f64) -> Pose {
    Pose {
        root: a.root.lerp(b.root, t),
        local: a
            .local
            .iter()
            .zip(&b.local)
            .map(|(&a, &b)| a.slerp(b, t))
            .collect(),
    }
}
fn clamp_height(r: &Rig, p: &mut Pose, y: f64) {
    let w = p.world(r);
    let min = r
        .points
        .iter()
        .map(|v| w.skin(r, v).y)
        .fold(f64::INFINITY, f64::min);
    p.root.y += y - min;
}
pub(super) fn fit(
    r: &Rig,
    poses: &mut [Pose],
    lock: usize,
    raw: &Value,
    take: &mut Value,
    req: &Value,
) -> Result<Option<Value>> {
    let contacts = &take["contacts"];
    let Some(chains) = contacts.get("support_chains") else {
        return Ok(None);
    };
    let flags: Vec<Step> = serde_json::from_value(raw.clone())?;
    let count = flags.len();
    ensure!(poses.len() == count, "ground clock mismatch");
    let stationary = !req["beats"].as_array().context("beats")?.iter().any(|b| {
        matches!(
            b["kind"].as_str(),
            Some("approach" | "retreat" | "glide" | "turn")
        )
    });
    let feet = serde_json::from_value::<Vec<Chain>>(chains.clone())?
        .into_iter()
        .filter_map(|c| foot(r, c, &flags, contacts, stationary))
        .collect::<Vec<_>>();
    if feet.len() < 2 {
        return Ok(None);
    }
    let mut delta = vec![DVec3::ZERO; count];
    let mut floor = vec![r.lo.y; count];
    let mut targets = vec![vec![None; count]; feet.len()];
    let mut rides = vec![];
    for i in 0..count {
        let s = flags[i];
        floor[i] = s.support_height_m.unwrap_or(r.lo.y);
        let v = DVec3::from_array(s.support_velocity_mps);
        ensure!(floor[i].is_finite() && v.is_finite(), "invalid support");
        if i > 0 {
            delta[i] = delta[i - 1] + planar(v) / 48.;
        }
        if i == 0
            || s.airborne != flags[i - 1].airborne
            || floor[i] != floor[i - 1]
            || s.support_velocity_mps != flags[i - 1].support_velocity_mps
        {
            rides.push(json!({"frame":i,"flying":s.airborne,"plane":floor[i],"velocity":s.support_velocity_mps}));
        }
    }
    // Land on the actual deck centre at contact time. A moving deck has a
    // world-space origin at t=0 and a declared velocity, not a screen offset.
    let mut deck = None;
    let mut previous = 0usize;
    for beat in req["beats"].as_array().unwrap() {
        let end = previous + beat["frames"].as_u64().context("beat frames")? as usize;
        ensure!(end < count, "invalid support clock");
        if beat["kind"] == "jump" && beat["deck_origin"].is_array() {
            let o = DVec3::from_array(serde_json::from_value(beat["deck_origin"].clone())?);
            let v = DVec3::from_array(serde_json::from_value(
                beat["support_velocity_mps"].clone(),
            )?);
            let a = (previous..=end)
                .find(|&i| flags[i].airborne)
                .context("jump lacks flight")?
                .saturating_sub(1);
            let b = (previous..=end).rev().find(|&i| flags[i].airborne).unwrap() + 1;
            ensure!(
                b < count && o.is_finite() && v.is_finite(),
                "invalid landing"
            );
            deck = Some((a, b, o, v));
        }
        previous = end;
    }
    if let Some((a, b, o, v)) = deck {
        let start = planar(poses[a].root);
        for i in a + 1..count {
            let t = ((i - a) as f64 / (b - a) as f64).min(1.);
            let target = planar(o + v * (i as f64 / 48.));
            let xz = start.lerp(target, t);
            if i >= lock {
                poses[i].root = xz + DVec3::Y * poses[i].root.y;
            }
            if i >= b {
                floor[i] = o.y;
                delta[i] = planar(v) * ((i - b) as f64 / 48.);
            }
        }
        take["diagnostics"]["landing_frame"] = json!(b);
        take["diagnostics"]["takeoff_frame"] = json!(a);
    }
    // Create one persistent material-point anchor for each actual stance.
    let mut windows = vec![];
    for (n, f) in feet.iter().enumerate() {
        let mut i = 0;
        while i < count {
            if !f.active[i] {
                i += 1;
                continue;
            }
            let start = i;
            while i + 1 < count && f.active[i + 1] {
                i += 1
            }
            let p = &poses[start];
            let v = &r.points[f.bottom];
            let mut at = if start < lock || !stationary {
                p.world(r).skin(r, v)
            } else {
                v.p + p.root - r.p[0]
            };
            at.y = floor[start];
            for k in start..=i {
                targets[n][k] = Some(planar(at + delta[k] - delta[start]) + DVec3::Y * floor[k])
            }
            windows.push(json!({"joint":f.ankle,"vertex":f.bottom,"start":start,"end":i,"anchor":at.to_array(),"delta_m":(delta[i]-delta[start]).to_array()}));
            i += 1;
        }
    }
    // A stance limb briefly becomes a reaching limb. Preserve the other
    // contact anchors, and put this material point down before the jump.
    let releases = take["contacts"]["released_support_windows"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let mut reaching = vec![vec![None; count]; feet.len()];
    for release in &releases {
        let bi = release["beat_index"].as_u64().context("release beat")? as usize;
        let beat = &req["beats"][bi];
        if !beat["target_world"].is_array()
            || !matches!(beat["kind"].as_str(), Some("tap" | "reach"))
        {
            continue;
        }
        let Some(n) = feet
            .iter()
            .position(|f| release["sole_joint_index"] == f.ankle)
        else {
            continue;
        };
        let f = &feet[n];
        let start = release["start_frame"].as_u64().context("missing lift")? as usize;
        let end = release["end_frame"].as_u64().context("missing return")? as usize;
        ensure!(
            start > 0 && end + 1 < count && start <= end,
            "invalid release"
        );
        let hit = take["diagnostics"]["target_checks"]
            .as_array()
            .and_then(|a| a.iter().find(|v| v["beat_index"] == bi))
            .and_then(|o| o["frame"].as_u64())
            .map_or((start + end) / 2, |k| (k as usize).clamp(start, end));
        let offset = r.p[f.ankle] - r.points[f.bottom].p;
        let target = DVec3::from_array(serde_json::from_value(beat["target_world"].clone())?);
        let Some(a) = targets[n][start - 1] else {
            continue;
        };
        let Some(b) = targets[n][end + 1] else {
            continue;
        };
        for k in start..=end {
            let u = if k <= hit {
                (k - start + 1) as f64 / (hit - start + 1) as f64
            } else {
                (end + 1 - k) as f64 / (end + 1 - hit) as f64
            };
            let rest = if k <= hit { a } else { b };
            let arc = DVec3::Y * (0.022 * (r.hi.y - r.lo.y) * (u * std::f64::consts::PI).sin());
            reaching[n][k] = Some((rest + offset).lerp(target, ease(u)) + arc);
        }
    }
    let continuous = feet.len() >= 2 && r.points.iter().any(|v| v.w[1] > 0.001);
    // On a smooth, uninterrupted sole the final joint may be an
    // unweighted end site. There is no independently rotatable toe.
    let fixed_pad = stationary
        && continuous
        && releases.is_empty()
        && feet.iter().all(|f| {
            !f.patch
                .iter()
                .any(|&i| r.points[i].j[0] as usize == f.ankle)
        });
    let mut max_dy = 0f64;
    for i in lock..count {
        let p = &mut poses[i];
        let old = p.root.y;
        if !feet.iter().any(|f| f.active[i]) {
            let lift = raw[i]["sole_lift_m"].as_f64().unwrap_or(0.);
            let mut y = floor[i] + lift;
            if let Some((a, b, o, _)) = deck {
                if i > a && i < b {
                    let u = (i - a) as f64 / (b - a) as f64;
                    let level = floor[a] + (o.y - floor[a]) * ease(u * 1.7);
                    y = level + lift;
                }
            }
            clamp_height(r, p, y);
            continue;
        }
        // Keep the authored bend plane, take out lateral root creep on
        // stationary beats and clamp excessive squash to the reachable cone.
        if stationary {
            let axis = feet
                .iter()
                .enumerate()
                .filter_map(|(n, f)| targets[n][i].map(|q| q - r.points[f.bottom].p))
                .next()
                .unwrap();
            let neutral = r.p[0] + axis;
            if fixed_pad {
                // The skid and its upstream bones travel rigidly with the
                // support. Continue the compression in the free spine.
                let lift = (p.root.y - neutral.y) / (r.hi.y - r.lo.y).max(1e-6);
                let mut planted = vec![false; r.p.len()];
                for f in &feet {
                    let mut j = f.ankle;
                    loop {
                        planted[j] = true;
                        if j == 0 {
                            break;
                        }
                        j = r.parent[j]
                    }
                }
                let lean = p.local[0];
                p.root = neutral;
                for j in 0..r.p.len() {
                    if planted[j] {
                        p.local[j] = DQuat::IDENTITY;
                    } else if r.parent[j] == 0 {
                        p.local[j] = (lean
                            * DQuat::from_rotation_x((-lift * 1.8).clamp(-0.09, 0.19))
                            * p.local[j])
                            .normalize();
                    }
                }
                clamp_height(r, p, floor[i]);
                max_dy = max_dy.max((p.root.y - old).abs());
                continue;
            }
            let range = feet
                .iter()
                .map(|f| r.p[f.hip].distance(r.p[f.ankle]))
                .fold(f64::INFINITY, f64::min);
            let blended = continuous;
            let squash = if blended { 0.048 } else { 0.38 };
            p.root =
                neutral + DVec3::Y * (p.root.y - neutral.y).clamp(-squash * range, 0.05 * range);
            if blended {
                // Distribute expressive motion above the supporting girdle.
                // A planted trunk can lean but cannot twist its hips arbitrarily.
                let mut trunk = vec![false; r.p.len()];
                for f in &feet {
                    let mut j = r.parent[f.hip];
                    loop {
                        trunk[j] = true;
                        if j == 0 {
                            break;
                        }
                        j = r.parent[j]
                    }
                }
                for (j, &fixed) in trunk.iter().enumerate() {
                    if fixed {
                        p.local[j] = DQuat::IDENTITY.slerp(p.local[j], 0.105);
                    }
                }
            }
        }
        let w = p.world(r);
        for (n, f) in feet.iter().enumerate() {
            if let Some(q) = targets[n][i] {
                let target = q - r.points[f.bottom].p + r.p[f.ankle];
                let max_len = r.p[f.hip].distance(r.p[f.knee]) + r.p[f.knee].distance(r.p[f.ankle]);
                let diff = w.p[f.hip] - target;
                // At full extension the derivative of the knee angle is
                // singular. Even two exact IK keys can then skate in LINEAR
                // glTF playback. Keep some of the rest bend, using a smooth
                // approach to the reach limit for blended, planted limbs.
                let reach = if stationary && continuous {
                    let slack = (max_len - r.p[f.hip].distance(r.p[f.ankle])).max(0.);
                    max_len - (slack * 0.45).clamp(max_len * 0.003, max_len * 0.013)
                } else {
                    max_len
                };
                let limit = (reach * reach - planar(diff).length_squared())
                    .max(0.)
                    .sqrt();
                let cap = target.y + limit - w.p[f.hip].y + w.p[0].y;
                p.root.y = if stationary && continuous {
                    soft_cap(p.root.y, cap, max_len * 0.005)
                } else {
                    p.root.y.min(cap)
                };
            }
        }
        for (n, f) in feet.iter().enumerate() {
            if let Some(q) = targets[n][i] {
                solve_leg(r, p, f, q)
            } else if let Some(target) = reaching[n][i] {
                solve_chain(r, p, f, target);
            }
        }
        clamp_height(r, p, floor[i]);
        max_dy = max_dy.max((p.root.y - old).abs());
    }
    // Linear glTF playback interpolates rotations by shortest arc. Measure
    // each segment at quarter keys, including the interpolated contact patch.
    let (mut drift, mut speed, mut height) = (0f64, 0f64, 0f64);
    let mut fastest = Value::Null;
    let mut intervals = 0;
    for i in 0..count {
        for sub in 0..4 {
            if sub > 0 && i + 1 == count {
                continue;
            }
            let t = sub as f64 / 4.;
            let j = (i + 1).min(count - 1);
            let w = between(&poses[i], &poses[j], t).world(r);
            for (n, f) in feet.iter().enumerate() {
                let Some(a) = targets[n][i] else { continue };
                let b = targets[n][j].unwrap_or(a);
                if sub > 0 && targets[n][j].is_none() {
                    continue;
                }
                let at = w.skin(r, &r.points[f.bottom]);
                let y = f
                    .patch
                    .iter()
                    .map(|&idx| w.skin(r, &r.points[idx]).y)
                    .fold(f64::INFINITY, f64::min);
                let goal = a.lerp(b, t);
                height = height.max((goal.y - y).abs());
                drift = drift.max(planar(goal - at).length());
                if j > i && targets[n][j].is_some() {
                    let wn = between(&poses[i], &poses[j], t + 0.25).world(r);
                    let end = wn.skin(r, &r.points[f.bottom]);
                    let residual = planar(end - at - (b - a) * 0.25);
                    if residual.length() * 192. > speed {
                        speed = residual.length() * 192.;
                        fastest = json!({"joint":f.ankle,"vertex":f.bottom,"frame":i,"quarter":sub,
                            "relative_delta_m":residual.to_array(),"speed_mps":speed});
                    }
                    intervals += 1;
                }
            }
        }
    }
    let d = &mut take["diagnostics"];
    d["max_stance_slip_mps"] = json!(speed);
    d["max_stance_drift_m"] = json!(drift);
    d["max_support_height_err_m"] = json!(height);
    d["contact_window_count"] = json!(windows.len());
    d["unreachable_beat_count"] = json!(d["unreachable_beats"].as_array().map_or(0, Vec::len));
    let coverage = feet.len()
        == take["contacts"]["support_chains"]
            .as_array()
            .map_or(0, Vec::len);
    let scale = (r.hi.y - r.lo.y).min(1.);
    let passed = coverage
        && intervals > 0
        && speed <= 0.015
        && height <= 0.001 * scale
        && drift <= 0.002 * scale;
    Ok(Some(
        json!({"support_chains":feet.len(),"plane_y":r.lo.y,"max_correction_m":max_dy,"windows":windows,
        "peak_slip":fastest,"coverage_complete":coverage,"releases":releases,"segments":rides,"subframes":4,"measured_intervals":intervals,"passed":passed,"measured_on":"skinned_surface"}),
    ))
}

// Re-measure at the acting accent after grounding and attenuation. Store an
// actual skinned material point for the prop and the sound editor.
pub(super) fn refresh_reach(r: &Rig, poses: &[Pose], event: &mut Value) -> Result<()> {
    let Some(j) = event.get("joint").and_then(Value::as_u64) else {
        return Ok(());
    };
    let k = event["frame"].as_u64().context("missing reach frame")? as usize;
    let w = poses.get(k).context("invalid reach frame")?.world(r);
    let goal = DVec3::from_array(serde_json::from_value(event["goal"].clone())?);
    let hand = w.p.get(j as usize).context("invalid reach joint")?;
    event["error_m"] = json!(hand.distance(goal));
    if let Some(idx) = event.get("vertex").and_then(Value::as_u64) {
        let v = r
            .points
            .get(idx as usize)
            .context("invalid contact vertex")?;
        event["point"] = json!(w.skin(r, v).to_array());
    }
    Ok(())
}

pub(super) fn events(
    r: &Rig,
    poses: &mut [Pose],
    req: &Value,
    take: &Value,
    info: &Value,
    lock: usize,
    variant: &str,
) -> Result<Vec<Value>> {
    let role = |k: usize| info["joints"][k]["role"].as_str().unwrap_or("");
    let head = (1..r.p.len()).find(|&i| role(i) == "head");
    let mut out = vec![];
    // Keep accents on independent pivots. A shared skin or an arm which
    // supports the actor must never acquire a decorative counter-swing.
    let mut free = vec![true; r.p.len()];
    for p in &r.points {
        if p.w[0] < 0.999999 {
            for (&joint, &weight) in p.j.iter().zip(&p.w) {
                let mut j = joint as usize;
                if weight > 0. {
                    while j > 0 {
                        free[j] = false;
                        j = r.parent[j]
                    }
                }
            }
        }
    }
    let mut base = if req["replay_beats"] == true {
        0
    } else {
        lock.saturating_sub(1)
    };
    for (index, b) in req["beats"].as_array().context("beats")?.iter().enumerate() {
        let end = base + b["frames"].as_u64().context("frames")? as usize;
        ensure!(end < poses.len(), "beat beyond take");
        let contact = matches!(b["kind"].as_str(), Some("tap" | "reach"));
        let check = take["diagnostics"]["target_checks"]
            .as_array()
            .and_then(|a| a.iter().find(|v| v["beat_index"] == index));
        let mut event = json!({"kind":b["kind"],"start":base,"end":end,"focus":b["focus"]});
        // Vary the intention of a reading without moving a single contact
        // anchor. An inquisitive tilt, a cautious check-back or a lifted
        // chin can be timed separately from the limbs on rigid heads.
        if let Some(h) = head.filter(|&h| free[h] && b["face_only"] != true) {
            let pi = std::f64::consts::PI;
            let kind = b["kind"].as_str().unwrap_or("");
            let shy = b["attitude"] == "embarrassed";
            let side = b["side"].as_f64().unwrap_or(1.).signum();
            for (k, p) in poses
                .iter_mut()
                .enumerate()
                .take(end + 1)
                .skip((base + 1).max(lock))
            {
                let t = (k - base) as f64 / (end - base) as f64;
                let pulse = (pi * t).sin().powi(2);
                let peek = (pi * 2. * t).sin() * pulse;
                // Stage the intention in the silhouette. Only free shoulders
                // and independent ear pivots can carry a secondary accent.
                // Keep the arm stroke out of all target-locked beats.
                if matches!(kind, "hesitate" | "settle" | "recoil" | "look" | "jump") {
                    for j in 1..r.p.len() {
                        let flank = (r.p[j].x - r.p[0].x).signum();
                        let ear = role(j) == "ear" && r.parent[j] == h;
                        let shoulder = role(j) == "forelimb"
                            && role(r.parent[j]) != "forelimb"
                            && r.p[j].y > r.lo.y + 0.32 * (r.hi.y - r.lo.y)
                            && !take["contacts"]["support_chains"]
                                .as_array()
                                .is_some_and(|cs| {
                                    cs.iter().any(|c| {
                                        c["joint_indices"]
                                            .as_array()
                                            .is_some_and(|js| js.iter().any(|id| *id == j))
                                    })
                                });
                        if !free[j] || (!ear && !shoulder) {
                            continue;
                        }
                        let u = if shy {
                            ease(t / 0.23) * ease((1. - t) / 0.28)
                        } else {
                            pulse
                        };
                        let (tilt, spread) =
                            if shy && matches!(kind, "settle" | "look" | "hesitate") {
                                if ear {
                                    (-0.66, 0.89)
                                } else {
                                    (-0.81, 0.045)
                                }
                            } else {
                                match (kind, variant, ear) {
                                    ("hesitate" | "settle", "measured", true) => (-0.39, 0.69),
                                    ("hesitate", "measured", false) => (-0.77, 0.04),
                                    ("hesitate", "alert", true) => (0.39 * flank, 0.3),
                                    ("hesitate", "alert", false) if flank > 0. => (-0.8, 0.29),
                                    ("hesitate" | "settle", "playful", false) => (0.08, 1.03),
                                    ("jump", "playful", false) => (-0.33, 0.88),
                                    ("look", "playful", false) if b["focus"] == "camera" => {
                                        (0.04, 0.75)
                                    }
                                    ("settle", "playful", true) => (-0.30, 0.22),
                                    ("recoil", _, false) => (-0.91, 0.45),
                                    _ => continue,
                                }
                            };
                        // Delay the trailing silhouette and allow the free
                        // side to recover at a different speed to the lead.
                        let u = if ear || shoulder {
                            let lag = if ear { 0.13 } else { 0.065 };
                            let skew = (t - lag * (1. + flank * 0.36) * pulse).clamp(0., 1.);
                            let amplitude =
                                if info["diagnostics"]["binding_method"] == "authored_pivots" {
                                    1.
                                } else {
                                    0.58
                                };
                            amplitude * if shy { u } else { (pi * skew).sin().powi(2) }
                        } else {
                            u
                        };
                        let sign = if ear { -1. } else { 1. };
                        p.local[j] = (DQuat::from_rotation_z(sign * flank * spread * u)
                            * DQuat::from_rotation_x(tilt * u)
                            * p.local[j])
                            .normalize();
                    }
                }
                let (pitch, yaw, roll) = if shy && matches!(kind, "settle" | "hesitate" | "look") {
                    (0.41 * pulse, 0.48 * side * pulse, -0.24 * pulse)
                } else {
                    match (kind, variant) {
                        ("look" | "tap", "alert") => (0., 0., 0.31 * side * pulse),
                        ("look" | "tap", "measured") => (0., 0., -0.11 * side * pulse),
                        ("look" | "tap", "playful") => (0., 0., 0.13 * peek),
                        ("hesitate", "alert") => (0.24 * peek, 0.27 * peek, 0.3 * pulse),
                        ("hesitate", "measured") => {
                            (0.19 * pulse, -0.59 * side * pulse, -0.30 * pulse)
                        }
                        ("hesitate", "playful") => {
                            (-0.24 * pulse, 0.35 * side * peek, -0.16 * pulse)
                        }
                        ("jump", "playful") => (-0.22 * pulse, 0., -0.11 * side * pulse),
                        ("settle", "measured") => (0.31 * pulse, 0.15 * peek, 0.),
                        ("settle", "playful") => (-0.24 * pulse, 0.25 * peek, 0.19 * pulse),
                        _ => continue,
                    }
                };
                p.local[h] = (p.local[h]
                    * DQuat::from_euler(glam::EulerRot::YXZ, yaw, pitch, roll))
                .normalize();
            }
        }
        if let Some(v) = b.get("gaze_world").or_else(|| {
            if b["kind"] == "look" {
                b.get("target_world")
            } else {
                None
            }
        }) {
            let at = DVec3::from_array(serde_json::from_value(v.clone())?);
            if let Some(h) = head {
                let mid = (base + end) / 2;
                let axis = if let Some(v) = info["joints"][h].get("rest_front") {
                    DVec3::from_array(serde_json::from_value(v.clone())?).normalize()
                } else {
                    DVec3::Z
                };
                event["target"] = json!(at.to_array());
                event["front"] = json!(axis.to_array());
                event["gaze_joint"] = json!(h);
                event["gaze_frame"] = json!(mid);
                for (k, p) in poses
                    .iter_mut()
                    .enumerate()
                    .take(end + 1)
                    .skip((base + 1).max(lock))
                {
                    let w = p.world(r);
                    let dir = (at - w.p[h]).normalize_or_zero();
                    if dir.length_squared() < 0.5 {
                        continue;
                    }
                    let front = w.rot[h] * axis;
                    let turn = DQuat::from_rotation_arc(front, dir);
                    let u = (k - base) as f64 / (end - base) as f64;
                    let blend = ease(u / 0.42) * ease((1. - u) / 0.32);
                    // Rotate the cervical chain as a unit on smooth skins. A sharp
                    // jaw hinge on its own can fold triangles across a neck seam.
                    let neck = r.parent[h];
                    let (w, turn) = if role(neck) == "neck"
                        && info["diagnostics"]["binding_method"] != "authored_pivots"
                    {
                        let d = turn.to_scaled_axis().length();
                        rotate(
                            p,
                            r,
                            neck,
                            DQuat::IDENTITY.slerp(turn, blend * 0.46 * (1.15 / d.max(1.15)))
                                * w.rot[neck],
                        );
                        let next = p.world(r);
                        let aimed = (at - next.p[h]).normalize_or_zero();
                        let delta = if aimed.length_squared() > 0.5 {
                            DQuat::from_rotation_arc(next.rot[h] * axis, aimed)
                        } else {
                            turn
                        };
                        (next, delta)
                    } else {
                        (w, turn)
                    };
                    let angle = turn.to_scaled_axis().length();
                    rotate(
                        p,
                        r,
                        h,
                        DQuat::IDENTITY.slerp(turn, blend * (1.32 / angle.max(1.32))) * w.rot[h],
                    );
                }
                let w = poses[mid].world(r);
                event["gaze_error_deg"] =
                    json!((w.rot[h] * axis).angle_between(at - w.p[h]).to_degrees());
                event["frame"] = json!(mid);
            }
        }
        if contact && b["target_world"].is_array() {
            let target = DVec3::from_array(serde_json::from_value(b["target_world"].clone())?);
            let arm = check
                .and_then(|x| x["joint_index"].as_u64())
                .map(|v| v as usize)
                .filter(|&k| k < r.p.len() && k > 0)
                .or_else(|| {
                    (1..r.p.len())
                        .filter(|&k| role(k).starts_with("forelimb") && !r.parent.contains(&k))
                        .min_by(|&a, &b| {
                            r.p[a].distance(target).total_cmp(&r.p[b].distance(target))
                        })
                });
            if let Some(j) = arm {
                // For a free chain, take out any shoulder displacement introduced
                // by grounding and skin strain correction before contact.
                let last = r.parent[j];
                let first = r.parent[last];
                if end > base + 1
                    && first > 0
                    && role(j).starts_with("forelimb")
                    && role(first).starts_with("forelimb")
                    && check.is_some_and(|x| x["released_support_chain"] != true)
                    && !r.points.iter().any(|v| v.j[0] as usize == j)
                {
                    let hit = check
                        .and_then(|v| v["frame"].as_u64())
                        .map_or((base + end) / 2, |x| x as usize)
                        .clamp(base + 1, end - 1);
                    let limb = Foot {
                        hip: first,
                        knee: last,
                        ankle: j,
                        patch: vec![],
                        bottom: 0,
                        active: vec![],
                    };
                    for k in (base + 1).max(lock)..end {
                        let mix = if k <= hit {
                            (k - base) as f64 / (hit - base) as f64
                        } else {
                            (end - k) as f64 / (end - hit) as f64
                        };
                        let p = &mut poses[k];
                        let before = p.clone();
                        solve_chain(r, p, &limb, target);
                        *p = between(&before, p, ease(mix));
                    }
                }
                let k = (base..=end)
                    .min_by(|&a, &b| {
                        poses[a].world(r).p[j]
                            .distance(target)
                            .total_cmp(&poses[b].world(r).p[j].distance(target))
                    })
                    .unwrap();
                // Give a tap a visible wind-up and release while preserving
                // the exact pose at the selected contact sample.
                if b["kind"] == "tap"
                    && info["diagnostics"]["binding_method"] == "authored_pivots"
                    && first > 0
                    && role(first) == "forelimb"
                    && !check.is_some_and(|x| x["released_support_chain"] == true)
                {
                    for i in (base + 1).max(lock)..end {
                        if i == k {
                            continue;
                        }
                        let ahead = i < k;
                        let window = if ahead {
                            (k - base).min(19)
                        } else {
                            (end - k).min(14)
                        };
                        let distance = i.abs_diff(k);
                        if distance >= window {
                            continue;
                        }
                        let u = distance as f64 / window as f64;
                        let pulse = (std::f64::consts::PI * u).sin().powi(2);
                        let angle = if ahead { 0.50 } else { 0.37 };
                        poses[i].local[first] = (DQuat::from_rotation_x(angle * pulse)
                            * poses[i].local[first])
                            .normalize();
                    }
                }
                let w = poses[k].world(r);
                let distal = w.p[j];
                let pitch = if check.is_some_and(|x| x["released_support_chain"] == true) {
                    0.06
                } else {
                    -0.16
                };
                let front =
                    DVec3::new(b["side"].as_f64().unwrap_or(1.) * 0.64, pitch, 1.).normalize();
                // End sites without a dominant vertex use the distal half of
                // the same segment. Never pick an unrelated nearby mesh.
                let end_site = !r.points.iter().any(|v| v.j[0] as usize == j);
                let point = r
                    .points
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| {
                        v.j[0] as usize == j
                            || (end_site
                                && last != 0
                                && v.j[0] as usize == last
                                && v.p.distance_squared(r.p[j]) < v.p.distance_squared(r.p[last]))
                    })
                    .max_by(|(_, a), (_, b)| {
                        w.skin(r, a).dot(front).total_cmp(&w.skin(r, b).dot(front))
                    });
                event["joint"] = json!(j);
                event["frame"] = json!(k);
                event["error_m"] = json!(distal.distance(target));
                event["goal"] = json!(target.to_array());
                if let Some((id, v)) = point {
                    event["point"] = json!(w.skin(r, v).to_array());
                    event["vertex"] = json!(id);
                    event["normal"] = json!(front.to_array());
                }
            }
        }
        if let Some(h) = head.filter(|&j| free[j]) {
            let tap = event["frame"]
                .as_u64()
                .filter(|_| b["kind"] == "tap" && event["point"].is_array());
            let address = b["kind"] == "look" && b["focus"] == "camera" && end + 1 == poses.len();
            let hand = b["side"].as_f64().unwrap_or(1.).signum();
            let energy = match variant {
                "playful" => 1.,
                "alert" => 0.83,
                _ => 0.6,
            };
            for (k, p) in poses
                .iter_mut()
                .enumerate()
                .take(end + 1)
                .skip((base + 1).max(lock))
            {
                let t = (k - base) as f64 / (end - base) as f64;
                let (pitch, roll, twitch) = if let Some(hit) = tap {
                    // A delayed flinch. Preserve the frame of fingertip contact
                    // and the head's measured gaze sample exactly.
                    let dt = k as f64 - hit.max(event["gaze_frame"].as_u64().unwrap_or(hit)) as f64;
                    let start = ease(dt / 5.);
                    let decay = ease((end - k) as f64 / 7.) * (1. - ease((dt - 6.) / 14.));
                    let flick = start * decay;
                    (
                        -0.34 * flick,
                        0.25 * hand * flick,
                        (dt * 0.26).sin() * start * ease((end - k) as f64 / 7.) * 0.61 * decay,
                    )
                } else if address {
                    let settle = ease((t - 0.46) / 0.26);
                    let follow = ease((t - 0.62) / 0.19);
                    let shy = b["attitude"] == "embarrassed";
                    (
                        if shy { 0.14 * settle } else { -0.07 * follow },
                        (if shy { 0.23 } else { -0.23 }) * (1.5 * settle - 0.5 * follow),
                        0.36 * (settle - follow),
                    )
                } else {
                    continue;
                };
                p.local[h] = (p.local[h]
                    * DQuat::from_euler(glam::EulerRot::ZXY, energy * roll, energy * pitch, 0.))
                .normalize();
                for j in 1..r.p.len() {
                    if role(j) == "ear" && r.parent[j] == h && free[j] {
                        let side = (r.p[j].x - r.p[h].x).signum();
                        p.local[j] = (p.local[j]
                            * DQuat::from_rotation_x(energy * twitch * (1. + side * 0.35)))
                        .normalize();
                    }
                }
            }
        }
        if b["kind"] == "jump" {
            event["frame"] = take["diagnostics"]["landing_frame"].clone();
        }
        out.push(event);
        base = end;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reach_limit_preserves_clearance_and_free_motion() {
        for i in -40_i32..40 {
            let y = 0.31 + i as f64 * 0.001;
            let z = soft_cap(y, 0.31, 0.005);
            assert!(z <= y && z <= 0.31);
            if i.abs() > 5 {
                assert_eq!(z, y.min(0.31));
            }
            assert!((soft_cap(y + 0.0001, 0.31, 0.005) - z).abs() < 0.000101);
        }
    }
    #[test]
    fn unweighted_end_site_uses_its_own_distal_surface_or_abstains() {
        let v = |p, j| Point {
            p,
            j: [j, 0, 0, 0],
            w: [1., 0., 0., 0.],
        };
        let mut rig = Rig {
            p: vec![DVec3::Y, DVec3::ZERO, DVec3::Z, DVec3::X],
            parent: vec![0, 0, 1, 0],
            lo: DVec3::ZERO,
            hi: DVec3::ONE,
            points: vec![
                v(DVec3::Z * 1.1, 3),
                v(DVec3::Z * 0.1, 1),
                v(DVec3::Z * 0.86, 1),
            ],
            faces: vec![],
        };
        let req = json!({"beats":[{"kind":"tap","frames":8,"target_world":[0.,0.,1.]}]});
        let take =
            json!({"diagnostics":{"target_checks":[{"beat_index":0,"joint_index":2,"frame":4}]}});
        let info = json!({"joints":[{"role":"root"},{"role":"forelimb_lower"},{"role":"forelimb_tip"},{"role":"tail"}]});
        let check = |rig: &Rig| {
            events(
                rig,
                &mut vec![Pose::rest(rig); 9],
                &req,
                &take,
                &info,
                0,
                "alert",
            )
            .unwrap()
        };
        assert_eq!(check(&rig)[0]["vertex"], 2);
        rig.points.pop();
        assert!(check(&rig)[0].get("point").is_none());
    }
}
