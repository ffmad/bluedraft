//! Offline and interactive mechanics share this implementation. Values in a blueprint
//! retain their original units. Interactive world positions and radii are in metres.
use glam::{DQuat, DVec3 as V};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
mod particles;
mod wind;
pub use particles::advance;
pub use wind::solve_wind;

fn text(v: &Value) -> &str {
    v.as_str().unwrap_or_default()
}
fn vec3(v: &Value) -> Option<V> {
    let q = V::new(v[0].as_f64()?, v[1].as_f64()?, v[2].as_f64()?);
    q.is_finite().then_some(q)
}
fn bounds(p: &Value) -> Option<(V, V)> {
    let b = &p["aabb"];
    if let (Some(l), Some(h)) = (vec3(&b["min"]), vec3(&b["max"])) {
        return Some((l, h));
    }
    let pt = vec3(&p["pos"])?;
    let s = vec3(&p["size"])? * 0.5;
    Some((pt - s, pt + s))
}
fn is_architecture(part: &Value) -> bool {
    let id = text(&part["id"]).to_ascii_lowercase();
    matches!(
        id.as_str(),
        "walls"
            | "wall"
            | "floor"
            | "flooring"
            | "ceiling"
            | "plumbing"
            | "foundation"
            | "room_shell"
    ) || id.starts_with("wall_")
        || id.ends_with("_wall")
}
/// Structural inference produces defaults, never fabricates a new joint in the source.
pub fn infer(data: &[u8]) -> Result<Value, String> {
    if data.len() > 16 * 1024 * 1024 {
        return Err("Blueprint is too large".into());
    }
    let b: Value = serde_json::from_slice(data).map_err(|e| e.to_string())?;
    let parts = b["parts"].as_array().ok_or("Expected blueprint parts")?;
    if parts.is_empty() || parts.len() > 8192 {
        return Err("Expected 1 to 8192 parts".into());
    }
    let mut by_id = BTreeMap::new();
    for p in parts {
        let id = text(&p["id"]);
        if id.is_empty() || by_id.insert(id, p).is_some() {
            return Err("Ambiguous part ids".into());
        }
    }
    let joints = b["joints"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    let parents: BTreeSet<&str> = parts.iter().map(|p| text(&p["parent"])).collect();
    if joints.len() > 2048
        || joints
            .iter()
            .map(|j| j["part_ids"].as_array().map_or(0, Vec::len))
            .sum::<usize>()
            > 65536
    {
        return Err("Too many joint bindings".into());
    }
    let mut grouped = BTreeMap::<&str, Vec<&str>>::new();
    for &id in by_id.keys() {
        let mut root = id;
        let mut visited = BTreeSet::new();
        while let Some(&p) = by_id.get(root) {
            let parent = text(&p["parent"]);
            if parent.is_empty() || !by_id.contains_key(parent) {
                break;
            }
            if !visited.insert(root) || visited.len() > 128 {
                return Err("Invalid part hierarchy".into());
            }
            root = parent;
        }
        grouped.entry(root).or_default().push(id);
    }
    // A flat machine forms one portable body. Keep all internal stops and couplings.
    // In a plain scene, disconnected assemblies can also be described by the author.
    // A mechanism binding several top-level parts joins their nested modules too.
    // Keep a room's independent furniture free when one object has an internal hinge.
    let standalone_joints = joints
        .iter()
        .filter(|j| {
            j["part_ids"].as_array().is_some_and(|owners| {
                owners.iter().any(|p| {
                    by_id
                        .get(text(p))
                        .is_some_and(|owner| text(&owner["parent"]).is_empty())
                })
            })
        })
        .count();
    let machine = standalone_joints > 0 && !parts.iter().any(|p| is_architecture(p));
    let any_parent = grouped.len() < parts.len() && !machine;
    let mut basis = "assembly";
    if !any_parent {
        let mut clusters: Vec<Vec<&str>> = vec![];
        if joints.is_empty() && parts.len() <= 512 && parts.iter().all(|p| bounds(p).is_some()) {
            let tol = match text(&b["units"]) {
                "m" => 0.0005,
                "cm" => 0.05,
                _ => 0.5,
            };
            for &id in by_id.keys() {
                let (lo, hi) = bounds(by_id[id]).unwrap();
                let mut group = vec![id];
                for i in (0..clusters.len()).rev() {
                    if clusters[i].iter().any(|&other| {
                        let (l, h) = bounds(by_id[other]).unwrap();
                        // Disjoint parts and objects resting on a broad, separable top
                        // are candidates for independent motion only with author intent.
                        (lo - h).max_element() <= tol && (l - hi).max_element() <= tol
                    }) {
                        group.extend(clusters.remove(i))
                    }
                }
                clusters.push(group)
            }
            if clusters.len() > 1 && clusters.len() <= 96 {
                basis = "geometry"
            }
        }
        grouped.clear();
        if basis == "geometry" {
            for mut ids in clusters {
                ids.sort();
                grouped.insert(ids[0], ids);
            }
        } else {
            grouped.insert("assembly", by_id.keys().copied().collect());
        }
    } else {
        basis = "hierarchy"
    }
    let architecture = parts.iter().any(|p| is_architecture(p));
    if architecture && !any_parent && parts.len() <= 128 {
        basis = "structure";
        grouped = by_id.keys().map(|&id| (id, vec![id])).collect();
    }
    if !b["mechanics"].is_null()
        && (!b["mechanics"]["bodies"].is_array()
            || b["mechanics"].as_object().is_none_or(|obj| obj.len() != 1))
    {
        return Err("Use [[mechanics.bodies]]".into());
    }
    let mut specs = BTreeMap::new();
    if let Some(list) = b["mechanics"]["bodies"].as_array() {
        if list.is_empty() || list.len() > 256 {
            return Err("Invalid body count".into());
        }
        let mut assigned = BTreeSet::new();
        let mut next = BTreeMap::new();
        for def in list {
            let name = text(&def["id"]);
            if name.is_empty() || name.len() > 128 || specs.insert(name, def).is_some() {
                return Err("Duplicate or missing body id".into());
            }
            let fields = def.as_object().ok_or("Invalid body")?;
            if fields.keys().any(|k| {
                !matches!(
                    k.as_str(),
                    "id" | "parts"
                        | "mode"
                        | "on"
                        | "label"
                        | "mass"
                        | "friction"
                        | "elasticity"
                        | "returns"
                        | "effect"
                )
            }) {
                return Err("Unsupported body field".into());
            }
            if !matches!(
                text(&def["mode"]),
                "" | "surface" | "vehicle" | "ball" | "fixed" | "attached" | "contained"
            ) {
                return Err("Invalid motion mode".into());
            }
            for attr in ["id", "label", "mode", "on", "effect"] {
                if fields.get(attr).is_some_and(|x| {
                    x.as_str().is_none_or(|s| {
                        s.is_empty() || s.len() > 192 || s.chars().any(char::is_control)
                    })
                }) {
                    return Err(format!("Invalid {attr}"));
                }
            }
            if matches!(text(&def["mode"]), "attached" | "contained")
                && matches!(text(&def["on"]), "" | "floor")
            {
                return Err("An attachment needs a parent".into());
            }
            if !matches!(
                text(&def["effect"]),
                "" | "Cord" | "Fabric" | "Cushion" | "Water"
            ) {
                return Err("Invalid material study".into());
            }
            for (key, lo, hi) in [
                ("mass", 0.00001, 1e7),
                ("friction", 0., 3.),
                ("elasticity", 0., 1.),
            ] {
                if fields
                    .get(key)
                    .is_some_and(|x| x.as_f64().is_none_or(|v| v < lo || v > hi))
                {
                    return Err(format!("Invalid {key}"));
                }
            }
            if fields.get("returns").is_some_and(|x| {
                x.as_array()
                    .is_none_or(|v| v.iter().any(|id| !joints.iter().any(|j| j["id"] == *id)))
            }) {
                return Err("Unknown spring joint".into());
            }
            let mut ids = vec![];
            for p in def["parts"].as_array().ok_or("Missing body parts")? {
                let key = text(p);
                if !by_id.contains_key(key) || !assigned.insert(key) {
                    return Err(format!("Ambiguous body part: {key}"));
                }
                ids.push(key);
            }
            if ids.is_empty() {
                return Err(format!("No members for {name}"));
            }
            next.insert(name, ids);
        }
        let extra: Vec<_> = by_id
            .keys()
            .copied()
            .filter(|p| !assigned.contains(p))
            .collect();
        if !extra.is_empty() {
            let mut name = "environment";
            if next.contains_key(name) {
                name = "__remaining"
            }
            if next.insert(name, extra).is_some() {
                return Err("Reserved body id".into());
            }
        }
        for (&name, def) in &specs {
            let mut seen = BTreeSet::from([name]);
            let mut node = *def;
            loop {
                let other = text(&node["on"]);
                if other.is_empty() || other == "floor" {
                    break;
                }
                if !seen.insert(other) {
                    return Err("Cyclic body support".into());
                }
                node = *specs.get(other).ok_or("Unknown support")?;
            }
        }
        grouped = next;
        basis = "declared";
    }
    let mut bodies = Vec::new();
    let mut rectangles = Vec::new();
    let floor = parts
        .iter()
        .filter_map(|p| bounds(p).map(|q| q.0.y))
        .fold(f64::INFINITY, f64::min);
    for (id, ids) in &grouped {
        let mut lo = V::splat(f64::INFINITY);
        let mut hi = -lo;
        for key in ids {
            if let Some((l, h)) = bounds(by_id[key]) {
                lo = lo.min(l);
                hi = hi.max(h)
            }
        }
        let mut demo = vec![];
        let mut mechanisms = vec![];
        for j in joints {
            let owners: Vec<_> = j["part_ids"]
                .as_array()
                .into_iter()
                .flatten()
                .map(text)
                .collect();
            if !owners.iter().any(|n| ids.contains(n)) {
                continue;
            }
            let owns_all = ids
                .iter()
                .filter(|&&p| !parents.contains(p))
                .all(|p| owners.contains(p));
            if text(&j["kind"]) == "slide"
                && text(&j["parent_joint"]).is_empty()
                && j["driven_by"].is_null()
                && (owns_all || owners.contains(id))
                && ids.len() > 1
                && (j["range"][1].as_f64().unwrap_or(0.) - j["range"][0].as_f64().unwrap_or(0.))
                    .abs()
                    > 0.2 * (hi - lo).min_element()
            {
                demo.push(text(&j["id"]));
            } else {
                mechanisms.push(text(&j["id"]))
            }
        }
        let spec = specs.get(id).copied().unwrap_or(&Value::Null);
        let mode = if spec.is_null()
            && (basis == "declared"
                || ids.iter().any(|id| is_architecture(by_id[id]))
                || basis == "structure"
                    && ids.iter().all(|id| text(&by_id[id]["role"]) == "structure"))
        {
            "fixed"
        } else if !text(&spec["mode"]).is_empty() {
            text(&spec["mode"])
        } else if any_parent && !mechanisms.is_empty() && ids.len() == 1 {
            "fixed"
        } else {
            "surface"
        };
        rectangles.push((lo, hi));
        bodies.push(json!({"id":id,"parts":ids,"mode":mode,"demonstrations":demo,"joints":mechanisms,"basis":basis,"properties":spec}));
    }
    for (i, &(l, h)) in rectangles.iter().enumerate() {
        let explicit = text(&bodies[i]["properties"]["on"]).to_string();
        if !explicit.is_empty() {
            if explicit != "floor" {
                bodies[i]["support"] = json!(explicit);
            }
            continue;
        }
        let center = (l + h) * 0.5;
        let tolerance = (h.y - l.y) * 0.23;
        if !l.is_finite() || l.y - floor <= 1e-6 {
            continue;
        }
        if let Some((n, _)) = rectangles
            .iter()
            .enumerate()
            .filter(|(j, (a, b))| {
                *j != i
                    && a.y < l.y
                    && (l.y - b.y).abs() <= tolerance
                    && center.x >= a.x
                    && center.x <= b.x
                    && center.z >= a.z
                    && center.z <= b.z
            })
            .min_by(|(_, x), (_, y)| {
                let score = |a: &(V, V)| (l.y - a.1.y).abs() + 0.02 * (a.1 - a.0).length();
                score(x).total_cmp(&score(y))
            })
        {
            bodies[i]["support"] = bodies[n]["id"].clone();
        }
    }
    Ok(json!({"schema":"bluedraft.mechanics.v1","bodies":bodies,"units":b["units"]}))
}

// Damped bounded Jacobian steps. A row is origin, current world axis, lower,
// upper, value (radians or metres), prismatic flag. Iterate from tip to base.
// Pivots are recomputed after every accepted change in the forward pass.
pub fn reach(data: &mut [f64]) -> Result<(), String> {
    if data.len() < 16 || (data.len() - 6) % 10 != 0 || data.len() > 646 {
        return Err("invalid_buffer_length".into());
    }
    if !data.iter().all(|v| v.is_finite()) {
        return Err("non_finite_input".into());
    }
    for row in data[6..].chunks_exact(10) {
        if row[9] != 0.0 && row[9] != 1.0 {
            return Err("invalid_joint_flag".into());
        }
        if row[6] > row[7] {
            return Err("invalid_joint_limits".into());
        }
    }
    let mut tip = V::from_slice(data);
    let target = V::from_slice(&data[3..]);
    let rows = &mut data[6..];
    let initial = rows.to_vec();
    for _ in 0..18 {
        if tip.distance_squared(target) < 1e-10 {
            break;
        }
        for i in (0..rows.len()).step_by(10).rev() {
            let o = V::from_slice(&rows[i..]);
            let axis = V::from_slice(&rows[i + 3..]).normalize_or_zero();
            if axis.length_squared() < 0.5 || rows[i + 6] > rows[i + 7] {
                continue;
            }
            let slide = rows[i + 9] == 1.0;
            let d = if slide {
                axis.dot(target - tip)
            } else {
                let a = (tip - o).reject_from_normalized(axis);
                let b = (target - o).reject_from_normalized(axis);
                if a.length_squared() * b.length_squared() < 1e-21 {
                    continue;
                }
                (axis.dot(a.cross(b))).atan2(a.dot(b)).clamp(-0.35, 0.35)
            };
            let q = rows[i + 8];
            let next = (q + d * 0.91).clamp(rows[i + 6], rows[i + 7]);
            rows[i + 8] = next;
            let rot = if slide {
                DQuat::IDENTITY
            } else {
                DQuat::from_axis_angle(axis, next - q)
            };
            let shift = if slide { (next - q) * axis } else { V::ZERO };
            let step = |p| o + rot * (p - o) + shift;
            tip = step(tip);
            for j in (i + 10..rows.len()).step_by(10) {
                let pos = step(V::from_slice(&rows[j..]));
                let dir = rot * V::from_slice(&rows[j + 3..]);
                pos.write_to_slice(&mut rows[j..]);
                dir.write_to_slice(&mut rows[j + 3..]);
            }
        }
    }
    for i in (0..rows.len()).step_by(10) {
        rows[i..i + 6].copy_from_slice(&initial[i..i + 6])
    }
    tip.write_to_slice(data);
    Ok(())
}

#[cfg(any(target_arch = "wasm32", test))]
fn copy_bytes_to_f64_buf(buf: &mut Vec<f64>, bytes: &[u8]) -> usize {
    let len = bytes.len();
    buf.resize(len.div_ceil(8).max(1), 0.0);
    if len > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.as_mut_ptr().cast::<u8>(), len);
        }
    }
    len
}

/// Shared WASM operation dispatcher (also exercised directly by native Rust unit tests).
/// - `op = 0`: `infer` (n in bytes -> output bytes, 0 on error)
/// - `op = 1`: `reach` (exact n in f64s -> n on success, 0 on error)
/// - `op = 2`: `advance` (exact n in f64s -> n on success, 0 on error)
/// - `op = 3`: `solve_wind` (n in bytes -> JSON bytes up to 16 MiB; 0 only on transport/UTF-8 error)
/// - `op = 4`: read `LAST_ERROR` UTF-8 bytes into output buffer (`n == 0`, no `reserve` needed)
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) fn dispatch_wasm_op(v: &mut Vec<f64>, last_error: &mut String, op: u32, n: usize) -> usize {
    match op {
        0 => {
            if n > v.len().saturating_mul(8) {
                *last_error = "invalid_buffer_length".into();
                return 0;
            }
            let src = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), n) };
            match infer(src) {
                Ok(result) => {
                    let bytes = result.to_string();
                    if bytes.len() > wind::MAX_OUTPUT_BYTES {
                        *last_error = "output_budget_exceeded".into();
                        return 0;
                    }
                    last_error.clear();
                    copy_bytes_to_f64_buf(v, bytes.as_bytes())
                }
                Err(err) => {
                    *last_error = err;
                    0
                }
            }
        }
        1 => {
            if n == 0 || n > v.len() {
                *last_error = "invalid_buffer_length".into();
                return 0;
            }
            match reach(&mut v[..n]) {
                Ok(()) => {
                    last_error.clear();
                    n
                }
                Err(err) => {
                    *last_error = err;
                    0
                }
            }
        }
        2 => {
            if n == 0 || n > v.len() {
                *last_error = "invalid_buffer_length".into();
                return 0;
            }
            match advance(&mut v[..n]) {
                Ok(()) => {
                    last_error.clear();
                    n
                }
                Err(err) => {
                    *last_error = err;
                    0
                }
            }
        }
        3 => {
            if n > v.len().saturating_mul(8) {
                *last_error = "invalid_buffer_length".into();
                return 0;
            }
            let src = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), n) };
            if std::str::from_utf8(src).is_err() {
                *last_error = "invalid_utf8".into();
                return 0;
            }
            let (json_text, opt_err) = wind::solve_wind_wasm_json(src);
            if let Some(err) = opt_err {
                *last_error = err;
            } else {
                last_error.clear();
            }
            if json_text.len() > wind::MAX_OUTPUT_BYTES {
                *last_error = "output_budget_exceeded".into();
                return 0;
            }
            copy_bytes_to_f64_buf(v, json_text.as_bytes())
        }
        4 => {
            if n != 0 || last_error.is_empty() {
                return 0;
            }
            let bytes = last_error.as_bytes().to_vec();
            copy_bytes_to_f64_buf(v, &bytes)
        }
        _ => {
            *last_error = "unsupported_op".into();
            0
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod web {
    use std::cell::RefCell;
    thread_local! {
        static SPACE: RefCell<Vec<f64>> = RefCell::new(Vec::new());
        static LAST_ERROR: RefCell<String> = RefCell::new(String::new());
    }
    #[no_mangle]
    pub extern "C" fn reserve(n: usize) -> *mut f64 {
        if n > 2097152 {
            return std::ptr::null_mut();
        }
        SPACE.with(|r| {
            let mut v = r.borrow_mut();
            v.resize(n.max(1), 0.);
            v.as_mut_ptr()
        })
    }
    #[no_mangle]
    pub extern "C" fn run(op: u32, n: usize) -> usize {
        SPACE.with(|r| {
            LAST_ERROR.with(|e| {
                let mut v = r.borrow_mut();
                let mut err = e.borrow_mut();
                super::dispatch_wasm_op(&mut v, &mut err, op, n)
            })
        })
    }
    #[no_mangle]
    pub extern "C" fn output() -> *const f64 {
        SPACE.with(|r| r.borrow().as_ptr())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reaches_and_stops() {
        let mut a = [
            1., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 1., -0.8, 0.8, 0., 0.,
        ];
        reach(&mut a).unwrap();
        assert_eq!(a[14], 0.8);
        assert!(a[1] > 0.71);
        let mut chain = [
            2., 0., 0., 1., 1., 0., 0., 0., 0., 0., 0., 1., -2., 2., 0., 0., 1., 0., 0., 0., 0.,
            1., -2., 2., 0., 0.,
        ];
        reach(&mut chain).unwrap();
        assert!(V::from_slice(&chain).distance(V::new(1., 1., 0.)) < 0.001)
    }
    #[test]
    fn reach_rejects_fractional_flags_and_bad_lengths() {
        let mut bad_flag = [
            1., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 1., -0.8, 0.8, 0., 0.5,
        ];
        assert_eq!(reach(&mut bad_flag).unwrap_err(), "invalid_joint_flag");
        let mut bad_len = [0.0; 17];
        assert_eq!(reach(&mut bad_len).unwrap_err(), "invalid_buffer_length");
    }
    #[test]
    fn wasm_dispatch_error_channel_and_clear_semantics() {
        let mut buf: Vec<f64> = Vec::new();
        let mut last_err = String::new();

        // op=2 with empty buffer fails and records error
        assert_eq!(dispatch_wasm_op(&mut buf, &mut last_err, 2, 10), 0);
        // run(4, 0) reads UTF-8 error directly without prior reserve()
        let err_len = dispatch_wasm_op(&mut buf, &mut last_err, 4, 0);
        assert!(err_len > 0);
        let msg = unsafe {
            std::str::from_utf8(std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), err_len))
                .unwrap()
                .to_string()
        };
        assert_eq!(msg, "invalid_buffer_length");

        // Repeated run(4, 0) preserves last_error
        assert_eq!(dispatch_wasm_op(&mut buf, &mut last_err, 4, 0), err_len);

        // Next successful non-4 op clears last_error and returns exact n
        let valid_reach = [
            1., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 1., -0.8, 0.8, 0., 0.,
        ];
        buf = valid_reach.to_vec();
        assert_eq!(dispatch_wasm_op(&mut buf, &mut last_err, 1, 16), 16);
        assert_eq!(dispatch_wasm_op(&mut buf, &mut last_err, 4, 0), 0);

        // op=3 invalid JSON returns structured JSON error + sets last_error
        let bad_req = br#"{"schema":"bluedraft.wind-request.v1","duration_s":-1}"#;
        buf.resize(bad_req.len().div_ceil(8), 0.0);
        unsafe {
            std::ptr::copy_nonoverlapping(bad_req.as_ptr(), buf.as_mut_ptr().cast::<u8>(), bad_req.len());
        }
        let out_len = dispatch_wasm_op(&mut buf, &mut last_err, 3, bad_req.len());
        assert!(out_len > 0);
        let out_json: Value = unsafe {
            serde_json::from_slice(std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), out_len)).unwrap()
        };
        assert_eq!(out_json["status"], "error");
        assert_eq!(out_json["code"], "invalid_duration_s");
        assert!(dispatch_wasm_op(&mut buf, &mut last_err, 4, 0) > 0);

        // op=3 valid solve clears last_error
        let ok_req = json!({
            "schema": "bluedraft.wind-request.v1",
            "duration_s": 0.5,
            "dt_s": 1.0 / 240.0,
            "sample_hz": 48,
            "wind": { "mean_mps": [2.0, 0.0, 0.0], "gusts_enabled": false },
            "subjects": [{
                "id": "s1",
                "kind": "anchored_stem",
                "root_pos": [0.0, 0.0, 0.0],
                "axis_dir": [0.0, 1.0, 0.0],
                "length_m": 1.0,
                "segments": 8,
                "mass_kg": 0.15,
                "bending_stiffness_nm2": 1.0
            }]
        })
        .to_string();
        buf.resize(ok_req.len().div_ceil(8), 0.0);
        unsafe {
            std::ptr::copy_nonoverlapping(ok_req.as_ptr(), buf.as_mut_ptr().cast::<u8>(), ok_req.len());
        }
        let ok_len = dispatch_wasm_op(&mut buf, &mut last_err, 3, ok_req.len());
        assert!(ok_len > 0);
        let ok_json: Value = unsafe {
            serde_json::from_slice(std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), ok_len)).unwrap()
        };
        assert_eq!(ok_json["status"], "ok");
        assert_eq!(ok_json["frame_count"], 25);
        assert_eq!(dispatch_wasm_op(&mut buf, &mut last_err, 4, 0), 0);
    }
    #[test]
    fn rejects_cycles() {
        assert!(infer(br#"{"parts":[{"id":"a","parent":"b"},{"id":"b","parent":"a"}]}"#).is_err())
    }
}
#[cfg(test)]
mod contracts {
    use super::*;
    fn infer_case(input: Value) -> Result<Value, String> {
        infer(input.to_string().as_bytes())
    }
    #[test]
    fn cabinet_does_not_disassemble() {
        let graph=infer_case(json!({"parts":[{"id":"case"},{"id":"tray"},{"id":"knob","parent":"tray"}],"joints":[{"id":"rail","kind":"slide","range":[0,12],"part_ids":["tray","knob"]}]})).unwrap();
        assert_eq!(graph["bodies"].as_array().unwrap().len(), 1);
        assert_eq!(graph["bodies"][0]["joints"], json!(["rail"]));
    }
    #[test]
    fn supports_and_attachments() {
        let mut spec = json!({"parts":[{"id":"shelf"},{"id":"bottle"},{"id":"cap"}],"mechanics":{"bodies":[{"id":"jar","parts":["bottle"],"friction":0.6},{"id":"top","parts":["cap"],"mode":"attached","on":"jar"}]}});
        let a = infer_case(spec.clone()).unwrap();
        assert_eq!(a["bodies"][2]["support"], "jar");
        assert_eq!(a["bodies"][0]["mode"], "fixed");
        spec["mechanics"]["bodies"][0]["on"] = json!("top");
        assert!(infer_case(spec.clone()).is_err());
        spec["mechanics"]["bodies"][0]["on"] = json!("missing");
        assert!(infer_case(spec.clone()).is_err());
        spec["mechanics"]["bodies"][0]["on"] = json!("floor");
        spec["mechanics"]["bodies"][0]["friction"] = json!(-0.5);
        assert!(infer_case(spec).is_err());
    }
}
