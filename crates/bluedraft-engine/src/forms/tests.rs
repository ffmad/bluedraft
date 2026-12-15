use super::*;

fn spec() -> BlueprintSpec {
    toml::from_str(
        r#"
[meta]
name = "Rolled panel"
units = "mm"
[envelope]
width = 100
height = 100
depth = 100
[vars.loft]
expr = "2"
provenance = "INFERRED"
[[parts]]
id = "body"
pos = [0,40,0]
size = [60,80,20]
material_class = "matte_polymer"
[[build.forms]]
target="body"
kind="panel"
[build.forms.params]
rails=[[[-30,0,0],[0,0,-3],[30,0,0]],[[-30,80,0],[0,80,-5],[30,80,0]]]
offsets=[[3,3],[3,3]]
roll=[6,6,6]
repeat=30
channels=4
relief=["loft",0,0]
resolution=[48,16]
"#,
    )
    .unwrap()
}

#[test]
fn reapplying_form_is_stable_and_reads_solved_bindings() -> Result<()> {
    let mut spec = spec();
    assert!(preflight(&spec, None)?.contains("loft"));
    let mut doc = writer::blank(forms(&spec));
    let mut bin = vec![];
    let report = apply(&spec, &mut doc, &mut bin)?;
    assert_eq!(report[0]["triangles"], 48 * 16 * 4);
    assert_eq!(doc["meshes"][0]["primitives"][0]["material"], 0);
    assert_eq!(doc["materials"].as_array().unwrap().len(), 1);
    let initial = (doc.clone(), bin.clone());
    apply(&spec, &mut doc, &mut bin)?;
    assert_eq!(doc, initial.0);
    assert!(bin == initial.1);
    spec.build.as_mut().unwrap().forms[0]
        .params
        .insert("relief".into(), json!(["loft * 2", 0, 0]));
    apply(&spec, &mut doc, &mut bin)?;
    assert!(bin != initial.1);
    spec.build.as_mut().unwrap().forms[0]
        .params
        .insert("relief".into(), json!(["unknown", 0, 0]));
    assert!(preflight(&spec, None).is_err());
    Ok(())
}

#[test]
fn transported_section_has_a_wrapped_seam_and_no_cap_uv_collapse() -> Result<()> {
    let m = curves::sweep(serde_json::from_value(json!({
        "path":[[0,0,0,2,1],[12,1,0,1,1],[24,0,1,1,2]],
        "up":[0,0,1], "steps":4,"segments":16,"exponent":2.4
    }))?)?;
    m.check()?;
    assert_eq!(m.positions[0], m.positions[16]);
    assert_eq!(m.uv[0][0], 0.);
    assert_eq!(m.uv[16][0], 1.);
    for tri in &m.triangles {
        let [a, b, c] = tri.map(|i| glam::DVec2::from(m.uv[i as usize]));
        assert!((b - a).perp_dot(c - a).abs() > 1e-9);
    }
    Ok(())
}
#[test]
fn invalid_topology_or_unsupported_template_is_rejected() {
    let mut bp = spec();
    let mut doc = writer::blank(forms(&bp));
    doc["animations"] = json!([{}]);
    assert!(apply(&bp, &mut doc, &mut Vec::new()).is_err());
    bp.build.as_mut().unwrap().forms[0]
        .params
        .insert("roll".into(), json!([0, 2, 2]));
    assert!(preflight(&bp, None).is_err());
}
