use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    process::{Command, Stdio},
};
const PLATES: &str = r#"[meta]
name = "Two plates"
category = "prop"
units = "mm"
[[parts]]
id="base"
label="Base"
role="structure"
layer="frame"
pos=[0,3,0]
size=[30,6,24]
[[parts]]
id="cover"
label="Cover"
role="structure"
layer="frame"
pos=[0,8,0]
size=[20,4,12]
[[constraints]]
kind="grounded"
part="base"
[[constraints]]
kind="seat_face"
part="cover"
support="base"
normal=[0,1,0]
nominal_gap=0
min_gap=0
max_gap=0.1
min_contact_ratio=0.8
steps=8
"#;

#[test]
fn session_refreshes_and_never_reuses_a_failed_switch() {
    let dir = std::env::temp_dir().join(format!("mate-mcp-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let spec = dir.join("plates.bp.toml");
    fs::write(&spec, PLATES).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_bluedraft-mcp"))
        .current_dir(&dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    {
        let mut rpc = |id: u32, name: &str, args: Value| -> Value {
            writeln!(stdin,"{}",json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":name,"arguments":args}})).unwrap();
            stdin.flush().unwrap();
            let resp: Value = serde_json::from_str(&lines.next().unwrap().unwrap()).unwrap();
            assert_eq!(resp["id"], id);
            resp["result"].clone()
        };
        let parsed = |v: Value| -> Value {
            assert_ne!(v["isError"], true, "{v}");
            serde_json::from_str(v["content"][0]["text"].as_str().unwrap()).unwrap()
        };
        let schema = rpc(1, "schema", json!({"search":"seat_face"}));
        assert!(schema["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("min_contact_ratio"));
        let ok = parsed(rpc(
            2,
            "load_solve",
            json!({"spec":"plates.bp.toml","recursive":true}),
        ));
        assert_eq!(ok["mates"][0]["passed"], true);
        fs::write(&spec, PLATES.replace("min_gap=0", "min_gap=0.02")).unwrap();
        let bad = parsed(rpc(3, "load_solve", json!({})));
        assert_eq!(bad["mates"][0]["passed"], false);
        assert_ne!(ok["spec_hash"], bad["spec_hash"]);
        assert_eq!(rpc(4, "verify", json!({"mode":"other"}))["isError"], true);
        fs::write(&spec, "[bad toml").unwrap();
        assert_eq!(
            rpc(5, "verify", json!({"mode":"geo","glb":"body.glb"}))["isError"],
            true
        );
        fs::write(&spec, PLATES).unwrap();
        assert_eq!(rpc(6, "load_solve", json!({}))["isError"], true);
    }
    drop(stdin);
    assert!(child.wait().unwrap().success());
    fs::remove_dir_all(dir).unwrap();
}
