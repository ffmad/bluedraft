use bluedraft_engine::{
    emit::emit_interactive_html, schema::BlueprintSpec, solve::solve_blueprint,
};

#[test]
fn interactive_preview_requires_a_real_gpu_device() {
    let spec: BlueprintSpec = toml::from_str(
        r#"
[meta]
name="viewer test"
[layout]
palette={p="415668"}
solids="base p plate 120,20,70 on=ground"
"#,
    )
    .unwrap();
    let solved = solve_blueprint(&spec).unwrap();
    // Only exercise the emitter here. The browser test uses the exported binary model.
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let html = emit_interactive_html(&solved, &fixture, "<svg/>").unwrap();
    for marker in [
        "three.webgpu.js",
        "new THREE.Renderer(new THREE.WebGPUBackend(",
        "getFallback: null",
        "renderer.backend.device",
        "WebGPU is unavailable",
        "await renderer.init()",
        "btn-xray",
        "fitDistance(radius)",
        "await Promise.all(decoded.values())",
        "btn-demo",
        "rng-explode",
    ] {
        assert!(html.contains(marker), "{marker}");
    }
    assert!(!html.contains("WebGLRenderer"));
    assert!(!html.contains("new THREE.WebGPURenderer"));
    assert!(html.find("await renderer.init()").unwrap() < html.find("pmrem.fromScene").unwrap());
}
