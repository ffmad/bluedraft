# BlueDraft

**Design a 3D assembly from the outside in.** Describe the space available, fit parts inside it, then replace each placeholder with a detailed design. BlueDraft solves dimensions and constraints, draws a blueprint and checks the assembled geometry against the design.

A [BlueDraft Project](PROJECTS.md) keeps the blueprint, reusable parts and source files together in one `.bdproject` file. A designer and an agent can work on the same revision through the Rust CLI and the local MCP server.

| [Room · 5 m](examples/portable-room/loft.bp.toml) | [Desk · 150 cm](examples/portable-room/desk.bp.toml) | [Appliance · 240 mm](examples/portable-room/appliance.bp.toml) | [Fastener · 3 mm stem](examples/portable-room/bolt.bp.toml) |
|:---:|:---:|:---:|:---:|
| ![Room with two workstations](docs/room.png) | ![One desk and its appliance](docs/desk.png) | ![Appliance enclosure and front panel](docs/device.png) | ![Socket head fastener in isolation](docs/bolt.png) |

These are Jolteon renders of the [example project](examples/portable-room/loft.bdproject) built with Sculta. The desks share one definition. Each appliance uses two copies of the same fastener. Change one dimension in `bolt.bp.toml` and all four stems change on rebuild.

## Try a project

From a checkout, use a current stable Rust toolchain with Cargo and a platform linker. The first build downloads crates unless they are cached. Inspection and layout previews run locally with the compiled binary alone.

```sh
cargo build --locked --workspace --release
./target/release/bluedraft project inspect examples/portable-room/loft.bdproject
./target/release/bluedraft project preview examples/portable-room/loft.bdproject --out target/loft-layout
```

Open `target/loft-layout/blueprint_2d.svg` in a browser and `model.glb` in a glTF viewer. The preview includes the extracted `source/`, solved `blueprint.json` and a `build.json` report with checksums. Choose a fresh output directory for each preview.

**Layout** uses part envelopes and leaves geometry and textures unchecked. For **detail**, put `sculta` on `PATH` and run the following command on the included project.

```sh
./target/release/bluedraft project preview examples/portable-room/loft.bdproject --detail --out target/loft-detail
```

The example should yield 23 watertight meshes. Inspect `target/loft-detail/verify_geo.json`. The [project walkthrough](PROJECTS.md) shows how to unpack, change the fastener and create a new revision.

## Work with a blueprint

A `.bp.toml` file defines the envelope, variables, parts and optional joints and constraints. A part can point to another blueprint. Set its `detail_level` to `proxy`, `shell` or `expanded` to control how much of the tree is built. Use `--max-depth` to limit a solve without changing the files.

```sh
./target/release/bluedraft tree examples/portable-room/loft.bp.toml
./target/release/bluedraft solve examples/portable-room/loft.bp.toml --recursive --strict --out-svg target/loft.svg
./target/release/bluedraft schema
```

| Task | Commands |
| --- | --- |
| Measure reference images or meshes, find missing information | `trace`, `plan`, `standards` |
| Check fit, test variables and split a part into a child design | `query`, `try`, `spawn-child`, `set-depth` |
| Generate or assemble geometry, export board constraints | `build`, `assemble`, `emit-ecad` |
| Compare silhouettes, audit geometry, fabrication and textures | `diff`, `verify-geo`, `dfm`, `verify-tex` |
| Explore movement or render a pose | `animate`, [`sample`](examples/sample.md), `pose`, `preview` |
| Write local game and manufacturing exports | `publish` |

Use `bluedraft <command> --help` for options. Dimensions and mass are estimates based on the declared parts, materials and fill factors. Review geometry, manufacturing and appearance separately.

## What requires an extra tool?

| Operation | Optional tools |
| --- | --- |
| Compile authored `.sculta` geometry, including detailed project previews | Sculta on `PATH` |
| Bake physically based materials and decals | [BlueDraft Baker](https://github.com/ffmad/bluedraft-baker) with `bake_config.json`. Pass `--skip-bake` to `build` for geometry work. |
| Produce rendered previews | Jolteon for rendered sheets. The optional HTML viewer loads Three.js from a CDN. Project layout previews need neither. |
| Run a PCB workflow beyond constraint export | An ECAD runner such as Companion’s `bluedraft-ecad`. Set `BLUEDRAFT_ECAD_RUNNER` to select it. |
| Validate and package assets | `gltf_validator` for independent validation. For game optimization, run `npm ci --prefix scripts` with Node.js and npm. KTX2 conversion needs `ktx`. STEP export needs Sculta and a matching recipe. |

The Rust baker runs without Python. Discovery checks the project's `[build].baker_script`, `BLUEDRAFT_BAKER_SCRIPT`, `BLUEDRAFT_BAKER`, `bluedraft-baker` on `PATH`, then a sibling Baker checkout's release and debug builds. Explicit legacy Python overrides and project-specific decal or post-bake scripts still need Python.

**Trust boundary.** Start with `project inspect` and a layout preview when reviewing someone else's archive. A digest identifies the source bytes but does not authenticate the author. Detailed previews run native geometry recipes. Only run `build` on trusted workspaces because it can invoke project scripts. The CLI's `publish` command writes local files. Review the export manifest for local paths before sharing.

## Install the commands and connect an MCP client

The binaries under `target/release` work directly. To copy them to Cargo's binary directory, run these commands from the checkout.

```sh
cargo install --locked --path crates/bluedraft-cli
cargo install --locked --path crates/bluedraft-mcp
```

### Working with an AI agent

BlueDraft MCP sends build guidance when a client connects. For a CLI-only agent or a client that omits server instructions, copy this into the project brief.

> Inspect the current BlueDraft project and reuse supplied geometry first. Keep dimensions, placement, constraints and joints in the blueprint. Bind editable geometry to its parameters using [Sculta recipes](PROJECTS.md). Use shared Sculta `def` functions for new geometry. Run `bluedraft build root.bp.toml --preflight --native-only --strict --json` with the project's actual root file. Resolve errors, then repeat without `--preflight` in a trusted workspace and check the resulting model. With MCP use `preflight` then `build` with `native_only: true` on both calls. Do not create custom scripts to generate geometry, assemble meshes or replace native build steps. If BlueDraft cannot express an operation, report the missing capability. When using Companion, verify the model opens in the same project and return its local link.

### Connect a client

For game exports from a standalone installation, point `BLUEDRAFT_OPTIMIZE_GLB` at the absolute path to `scripts/optimize_glb.mjs` in the checkout with its npm dependencies installed.

Configure a local stdio MCP client with the executable on its `PATH` or use an absolute path.

```json
{
  "mcpServers": {
    "bluedraft": { "command": "bluedraft-mcp", "args": [] }
  }
}
```

The server runs with your local file permissions. Start it in a trusted workspace. Use `tools/list` to discover operations. The `project` tool inspects and previews archives. Call `load_solve` with a blueprint path and then `query` with `{"request":{"query":"summary"}}` to reuse the solved assembly in that session.

## Development

```sh
cargo fmt --all -- --check
cargo test --locked --workspace
cargo doc --locked --workspace --no-deps
```

With Sculta available, run `cargo test --locked -p bluedraft-core --test projects -- --ignored` to compile both revisions and measure the four fasteners.

| Workspace crate | Responsibility |
| --- | --- |
| [bluedraft-engine](crates/bluedraft-engine) | Constraint solver, assembly, motion, geometry and texture checks |
| [bluedraft-project](crates/bluedraft-project) | [Archive format](schemas/bdproject-v1.schema.json), source digests, edits and previews |
| [bluedraft-toolchain](crates/bluedraft-toolchain) | Local executable and script discovery |
| [bluedraft-pipeline](crates/bluedraft-pipeline) | Incremental build stages and export profiles |
| [bluedraft-core](crates/bluedraft-core) | Compatibility exports |
| [bluedraft-cli](crates/bluedraft-cli) and [bluedraft-mcp](crates/bluedraft-mcp) | Command line and stateful MCP interface |

BlueDraft Companion provides a local workbench. BlueDraft Studio hosts shared builds. The Rust workspace runs independently of both.

## License

[GNU Affero General Public License v3.0](LICENSE)
