use serde_json::{json, Value};
use std::{
    fs,
    io::Write,
    process::{Command, Stdio},
};
#[test]
fn probe_is_read_only_and_does_not_require_a_loaded_project() {
    let dir = std::env::temp_dir().join(format!("probe-stdio-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("body.obj"),
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n",
    )
    .unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_bluedraft-mcp"))
        .current_dir(&dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc":"2.0","id":1,"method":"tools/list"})
    )
    .unwrap();
    for (i, opts) in [
        json!({}),
        json!({"views":["bottom"],"scale_mode":"relative","resolution":32}),
    ]
    .into_iter()
    .enumerate()
    {
        let request = json!({"jsonrpc":"2.0","id":2+i,"method":"tools/call","params":{"name":"source_probe","arguments":{"reference":"body.obj","candidate":"body.obj","options":opts}}});
        writeln!(stdin, "{}", request).unwrap();
    }
    drop(stdin);
    let out = child.wait_with_output().unwrap();
    let responses: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    let defs = responses[0]["result"]["tools"].as_array().unwrap();
    assert!(defs
        .iter()
        .any(|t| t["name"] == "source_probe" && t["annotations"]["readOnlyHint"] == true));
    assert_eq!(responses[1]["result"]["isError"], true);
    let output: Value = serde_json::from_str(
        responses[2]["result"]["content"][0]["text"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(output["units"], "relative");
    assert_eq!(output["views"][0]["view"], "bottom");
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
    fs::remove_dir_all(dir).unwrap();
}
