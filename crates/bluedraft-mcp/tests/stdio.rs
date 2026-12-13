use serde_json::{json, Value};
use std::io::Write;
use std::process::{Command, Stdio};

#[test]
fn project_and_stateful_query_use_the_same_assembly() {
    let mut server = Command::new(env!("CARGO_BIN_EXE_bluedraft-mcp"))
        .current_dir(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/portable-room"
        ))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = server.stdin.take().unwrap();
    for (id, (method, params)) in [
        ("initialize", json!({"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"1"}})),
        ("notifications/initialized", json!({})),
        ("tools/list", json!({})),
        ("tools/call", json!({"name":"project","arguments":{"action":"inspect","input":"loft.bdproject"}})),
        ("tools/call", json!({"name":"load_solve","arguments":{"spec":"loft.bp.toml","recursive":true}})),
        ("tools/call", json!({"name":"query","arguments":{"request":{"query":"summary"}}})),
        ("tools/call", json!({"name":"preflight","arguments":{"spec":"loft.bp.toml","strict":true}})),
        ("tools/call", json!({"name":"preflight","arguments":{"spec":"missing.bp.toml","native_only":true}})),
    ].into_iter().enumerate() {
        let mut request = json!({"jsonrpc":"2.0","method":method,"params":params});
        if !method.starts_with("notifications/") {
            request["id"] = json!(id);
        }
        writeln!(input, "{request}").unwrap();
    }
    drop(input);
    let output = server.wait_with_output().unwrap();
    assert!(output.status.success());
    let replies: Vec<Value> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(replies.len(), 7);
    assert_eq!(
        replies[0]["result"]["serverInfo"]["version"],
        env!("CARGO_PKG_VERSION")
    );
    let guidance = replies[0]["result"]["instructions"].as_str().unwrap();
    for rule in [
        "supplied geometry",
        "native build",
        "preflight",
        "native_only=true",
        "Do not write custom scripts",
        "Companion",
    ] {
        assert!(guidance.contains(rule), "missing agent guidance: {rule}");
    }
    let tools = replies[1]["result"]["tools"].as_array().unwrap();
    for name in ["project", "load_solve", "query", "preflight"] {
        assert!(tools.iter().any(|tool| tool["name"] == name));
    }
    let result = |i: usize| -> Value {
        let response = &replies[i]["result"];
        assert_ne!(response["isError"], true, "{response}");
        serde_json::from_str(response["content"][0]["text"].as_str().unwrap()).unwrap()
    };
    assert_eq!(result(2)["root"], "loft.bp.toml");
    let report = result(3);
    assert_eq!(report["all_passed"], true);
    let report_inputs = result(5);
    assert_eq!(report_inputs["passed"], true);
    assert_eq!(report_inputs["geometry"].as_array().unwrap().len(), 4);
    assert_eq!(report_inputs["geometry"][3]["bindings"][0], "W");
    assert_eq!(result(6)["passed"], false);
    let state = result(4);
    assert_eq!(state["data"]["name"], "loft");
    assert_eq!(
        state["data"]["mass_balance"]["total_mass_g"],
        report["rolled_up_mass_g"]
    );
}
