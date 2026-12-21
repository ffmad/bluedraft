//! Direct axial or eccentric proof on one planar bond with a fixed upper piece.
//! Animation is derived only after separate rated and overload experiments.
//! No claims about general crack propagation, crushing, bouncing or strength.
use crate::{digest::sha256_hex, precut::precut};
use anyhow::{ensure, Context, Result};
use glam::DVec3;
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Test {
    plane_y_m: f64,
    density_kg_m3: f64,
    tensile_strength_pa: f64,
    rated_force_n: f64,
    overload_n: f64,
    load_start_s: f64,
    duration_s: f64,
    #[serde(default)]
    load_offset_m: Option<[f64; 3]>,
    #[serde(default)]
    max_torque_nm: Option<f64>,
    #[serde(default)]
    max_shear_n: Option<f64>,
    #[serde(default)]
    shear_ratio: Option<f64>,
}

/// Compute a supported pair from a source solid, with no external ids,
/// precomputed outcomes, keyframes or admissible time supplied by the solver.
pub fn axial(input: &Value, solve: impl Fn(&Value) -> Result<Value, String>) -> Result<Value> {
    let t: Test = serde_json::from_value(input["experiment"].clone())?;
    ensure!(
        t.density_kg_m3 > 0.
            && t.tensile_strength_pa > 0.
            && t.rated_force_n > 0.
            && t.overload_n > t.rated_force_n,
        "supply positive density, tensile strength and increasing loads"
    );
    ensure!(
        t.load_start_s >= 0.1 && t.load_start_s < t.duration_s && t.duration_s <= 15.,
        "invalid load timing"
    );
    for x in [t.load_start_s, t.duration_s] {
        ensure!(
            (x * 240. - (x * 240.).round()).abs() < 1e-8,
            "align load and duration to 240 Hz"
        );
    }
    let shape = precut(
        &json!({"positions":input["positions"],"indices":input["indices"],
        "point":[0,t.plane_y_m,0],"normal":[0,-1,0]}),
    )?;
    let interface = &shape["interface"];
    let anchor = DVec3::from_array(serde_json::from_value(interface["anchor_m"].clone())?);
    let capacity = t.tensile_strength_pa * interface["area_m2"].as_f64().context("missing area")?;
    ensure!(capacity.is_finite(), "invalid bond strength");
    let lever = t.load_offset_m.map(DVec3::from_array);
    let eccentric = lever.is_some();
    let shear = t.shear_ratio.unwrap_or(0.);
    if eccentric {
        ensure!(
            t.max_torque_nm.is_some_and(|m| m > 0.)
                && t.max_shear_n.is_some_and(|s| s > 0.)
                && shear.abs() <= 2.,
            "declare positive moment and shear capacities and a bounded horizontal load"
        );
    } else {
        ensure!(
            t.max_torque_nm.is_none() && t.max_shear_n.is_none() && t.shear_ratio.is_none(),
            "eccentric test requires load_offset_m"
        );
    }
    let mut point = DVec3::ZERO;
    let mut bodies = Vec::new();
    let mut floor_gap = 0.;
    let mut mass = 0.;
    for (i, p) in shape["pieces"].as_array().unwrap().iter().enumerate() {
        let points: Vec<[f64; 3]> = serde_json::from_value(p["positions"].clone())?;
        let (lo, hi) = points
            .into_iter()
            .map(DVec3::from_array)
            .fold((DVec3::MAX, DVec3::MIN), |(lo, hi), q| {
                (q.min(lo), q.max(hi))
            });
        let com = DVec3::from_array(serde_json::from_value(p["center_m"].clone())?);
        let m = t.density_kg_m3 * p["volume_m3"].as_f64().context("missing volume")?;
        ensure!((0.001..=1e4).contains(&m), "mass outside supported range");
        if i == 1 {
            point = com + lever.unwrap_or_default();
            if eccentric {
                ensure!(
                    point.cmpge(lo).all() && point.cmple(hi).all(),
                    "load point outside piece bounds"
                );
            } else {
                ensure!(
                    (com.x - anchor.x).hypot(com.z - anchor.z) < 1e-7
                        && (com.y - (lo.y + hi.y) / 2.).abs() < 1e-7,
                    "unsupported eccentric load or tip-over"
                );
            }
            floor_gap = lo.y;
            mass = m;
        }
        bodies.push(json!({"id":(["top","free"][i]),"kind":(["anchor","dynamic"][i]),"mass_kg":m,
            "mass_provenance":"computed_density","com_m":com.to_array(),"bounds_min":lo.to_array(),"bounds_max":hi.to_array()}));
    }
    ensure!(floor_gap > 0., "no free drop to the declared y=0 plane");
    let weight = 9.81 * mass;
    ensure!(
        t.rated_force_n + weight < capacity && (eccentric || t.overload_n + weight > capacity),
        "experiment does not bracket the declared tensile limit"
    );
    let digest = sha256_hex(&serde_json::to_vec(input)?);
    let run = |force: f64| -> Result<Value> {
        let mut data = json!({"op":"evaluate_loads","source_digest":digest,"bodies":bodies,"gravity_mps2":[0,-9.81,0],
            "duration_s":t.duration_s,"dt_s":1./240.,
            "breakable_bonds":[{"id":"plane","a":"top","b":"free","anchor_m":anchor.to_array(),
                "normal":[0,-1,0],"max_tension_n":capacity,"strength_provenance":"authored"}],
            "loads":[{"id":"tension","body":"free","at_m":bodies[1]["com_m"],"force_n":[0,-force,0],
                "start_s":t.load_start_s,"end_s":t.duration_s,"provenance":"authored"}],
            "controls":["support_removed","zero_gravity"]});
        if eccentric {
            let b = &mut data["breakable_bonds"][0];
            b["max_shear_n"] = json!(t.max_shear_n);
            b["max_torque_nm"] = json!(t.max_torque_nm);
            data["loads"][0]["at_m"] = json!(point.to_array());
            data["loads"][0]["force_n"] = json!([shear * force, -force, 0.]);
            data["controls"] = json!(["zero_gravity", "support_removed", "bond_weakened"]);
        }
        let mut report = solve(&data).map_err(anyhow::Error::msg)?;
        ensure!(
            report["convergence"]["verdict_stable"] == true && report["unknowns"] == json!([]),
            "load result unresolved"
        );
        report.as_object_mut().unwrap().remove("checkpoint");
        Ok(report)
    };
    let rated = run(t.rated_force_n)?;
    let over = run(t.overload_n)?;
    ensure!(
        rated["overall_state"] == "intact_held"
            && rated["max_disp_m"].as_f64() == Some(0.)
            && rated["negative_controls"]["support_removed"]["changed_outcome"] == true,
        "loaded hold or control failed"
    );
    ensure!(
        (over["overall_state"] == "overload_failed"
            || (eccentric && over["overall_state"] == "tipped_over"))
            && over["first_failed_bond"] == "plane",
        "expected release not measured"
    );
    let start = over["first_release_time_s"]
        .as_f64()
        .context("missing break time")?;
    ensure!((start - t.load_start_s).abs() < 1e-5, "mis-timed overload");
    if eccentric {
        let com = DVec3::from_array(serde_json::from_value(bodies[1]["com_m"].clone())?);
        let moment = |f: f64| {
            (point - anchor).cross(DVec3::new(shear * f, -f, 0.))
                + (com - anchor).cross(-DVec3::Y * weight)
        };
        for (report, load) in [(&rated, t.rated_force_n), (&over, t.overload_n)] {
            let bond = &report["bond_reports"][0];
            let expected = moment(load).length().max(moment(0.).length());
            ensure!(
                (bond["peak_torque_nm"].as_f64().context("missing moment")? - expected).abs()
                    <= 0.001,
                "independent moment disagrees"
            );
            ensure!(
                (bond["peak_shear_n"].as_f64().context("missing shear")? - (shear * load).abs())
                    .abs()
                    <= 0.001,
                "independent shear disagrees"
            );
        }
        // Off-axis releases change the path of the falling body. Never provide
        // the axial playback proxy as a simulated collision trajectory.
        return Ok(
            json!({"schema":"bluedraft.support-release.v1","request_digest":digest,"shape":shape,
          "claim":"modelled_bond_hold_and_eccentric_release_only","at_m":point.to_array(),"rated":rated,
          "overload":over,"release_time_s":start,"overload_moment_nm":moment(t.overload_n).to_array()}),
        );
    }
    // Exact uniaxial path under the same sustained load, with inelastic
    // arrest at a horizontal floor. Include both event times as keys.
    let acceleration = (weight + t.overload_n) / mass;
    let impact = start + (2. * floor_gap / acceleration).sqrt();
    ensure!(
        impact < t.duration_s && impact - start > 1. / 240.,
        "impact lies outside the supported playback window"
    );
    ensure!(
        (over["final_disp_by_body"]["free"]
            .as_f64()
            .context("missing endpoint")?
            - floor_gap)
            .abs()
            < 1e-5,
        "independent impact position disagrees"
    );
    let mut times: Vec<_> = (0..=(240. * t.duration_s).round() as usize)
        .map(|i| i as f64 / 240.)
        .collect();
    times.extend([start, impact]);
    times.sort_by(f64::total_cmp);
    times.dedup_by(|a, b| (*a as f32) == (*b as f32));
    let offset: Vec<_> = times
        .iter()
        .map(|t| -(0.5 * acceleration * (t - start).max(0.).powi(2)).min(floor_gap))
        .collect();
    Ok(
        json!({"schema":"bluedraft.axial-release.v1","request_digest":digest,"shape":shape,"bodies":bodies,
        "claim":"single_direct_tension_rigid_until_release","capacity_n":capacity,"rated":rated,"overload":over,
        "time_s":times,"offset_y_m":offset,"impact_time_s":impact,"release_time_s":start}),
    )
}
