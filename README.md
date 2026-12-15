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

## Build an environment

[Environments](ENVIRONMENTS.md) explains how to grade a road, sculpt a height field and export terrain for Companion or a renderer. Try the [lakeside example](examples/environments/lakeside.bdenv.json) with `bluedraft environment`.

The separate `bluedraft preview` command generates an interactive HTML inspector for a blueprint and its GLB. Use a WebGPU-enabled browser on localhost or HTTPS, or open the file in a browser that supports WebGPU on local files. The inspector embeds the model and loads Three.js r187 modules from jsDelivr. If WebGPU is unavailable, the 2D blueprint and engineering metrics remain visible.

## Work with a blueprint

A `.bp.toml` file defines the envelope, variables, parts and optional joints and constraints. A part can point to another blueprint. Set its `detail_level` to `proxy`, `shell` or `expanded` to control how much of the tree is built. Use `--max-depth` to limit a solve without changing the files.

```sh
./target/release/bluedraft tree examples/portable-room/loft.bp.toml
./target/release/bluedraft solve examples/portable-room/loft.bp.toml --recursive --strict --out-svg target/loft.svg
./target/release/bluedraft schema
```

| Task | Commands |
| --- | --- |
| [Review photos, recordings or depth captures before modeling](SPATIAL.md) | `interpret`, `spatial inspect`, `spatial decide`, `spatial replay` |
| [Fit moving surfaces from a fixed camera](SPATIAL.md#fit-moving-surfaces-from-a-fixed-camera) | `spatial propose --capture`, `spatial verify --held-out` |
| [Fit a repeated surface without manual marks](SPATIAL.md#fit-an-unmarked-still) | `spatial propose`, `spatial choose` |
| [Draft and verify observed geometry](SPATIAL.md#turn-evidence-into-an-editable-layout) | `spatial mark`, `spatial emit-layout`, `spatial verify` |
| Measure reference images or meshes, find missing information | `trace`, `plan`, `standards` |
| Check fit, test variables and split a part into a child design | `query`, `try`, `spawn-child`, `set-depth` |
| Generate or assemble geometry, export board constraints | `build`, `assemble`, `emit-ecad` |
| Compare silhouettes, audit geometry, fabrication and textures | `diff`, `verify-geo`, `dfm`, `verify-tex` |
| Explore movement or render a pose | `animate`, [`sample`](examples/sample.md), `pose`, `preview` |
| Write local game and manufacturing exports | `publish` |

Use `bluedraft <command> --help` for options. Dimensions and mass are estimates based on the declared parts, materials and fill factors. Review geometry, manufacturing and appearance separately.

## Shape a curved part

[Native forms](FORMS.md) generate a panel from rails, a hollow solid from paired profiles or a changing section along a path. Start with the [editable section example](examples/forms/section.bp.toml). Use `bluedraft forms` for a local study or `bluedraft build` to regenerate a complete assembly.

## Make a lighter render copy

Use `bluedraft reduce` after baking and rigid animation, before compression. Start with a new destination. The command refuses to overwrite files and prints JSON counts for each primitive.

```sh
bluedraft reduce model.glb --out outside.glb --cull-buried
bluedraft reduce model.glb --out lighter.glb --tolerance 0.00005
```

- `--cull-buried` tests for complete containment inside a separate opaque closed shell in the same primitive. It never uses a neighbouring rigid node as an occluder. Removing hidden faces can leave open meshes. Keep the original for section cuts, exploded views, physical checks and manufacturing.
- `--tolerance` enables approximate edge collapse. The number limits displacement from the original incident planes in **local mesh units**, before node scaling. It is not a bound on screen error. Zero disables collapse. Combine both flags to simplify first and then remove buried triangles.
- The Rust pass accepts uncompressed, indexed, rigid core GLBs with opaque materials, dedicated dense buffers, float positions and optional float normals, tangents and UV set 0. It preserves node transforms, clip data, material bindings, embedded textures and the surviving vertex attributes. Use the pre-compression asset for input. Skins, morphs, extensions and interleaved attributes are unsupported.

Inspect matching views at rest and in motion, including grazing light on curved surfaces. Run `verify-tex` on the copy and `verify-geo` when closed solids are required. These flags are opt-in and do not change the default build or publish path.

### Set curvature detail at construction

Set `chord_error = 0.0002` in `[layout]` to request a radial approximation tolerance in **blueprint units**. The compiler chooses a segment count from the radius and arc sweep. Full rings use multiples of four between 8 and 128 to retain cardinal extrema. Quarter-circle fillets use 1–16 segments. At the cap the requested error can be exceeded. Explicit `segs=` still controls the main ring. With the setting absent, existing counts stay unchanged. Rebuild and rebake after a change to tessellation.

### Compare render copies with Jolteon

Run `bluedraft optimize model.glb --plan plan.json --out fresh-directory`. Keep the original. The input restrictions of `reduce` apply. The command calls the local Jolteon GPU renderer, writes reference renders, trial folders and `report.json`, and returns an error if no trial meets **both** the image and triangle limits. Output folders must be new. Each trial starts from the input. With no cameras for pruning, the smallest passing exterior variant becomes `selected.glb`.

```json
{
  "limits": { "max_triangles": 40000, "min_iou": 0.9999, "min_ssim": 0.999, "max_over10_pct": 0.05 },
  "variants": [ { "tolerance": 0.00005 }, { "tolerance": 0.0001, "bake": true } ],
  "views": [
    { "id": "main", "eye": [1.5,-2,1], "target": [0,0,0.3], "fov": 35, "size": [1200,800], "ev": 2 },
    { "id": "rear", "eye": [-1.4,2,1], "target": [0,0,0.3], "fov": 35, "size": [1200,800], "ev": 1 }
  ]
}
```

Choose cameras and tolerance for the asset's scale. Plan coordinates are Jolteon's Z-up world. The Rust library accepts glTF coordinates directly. A view's optional `"pose": ["clip name", 0.25]` samples seconds. The default is the rest pose. `"crop": true` permits intentional close-ups, with at least one strict full framing required. Every view must pass. The scores use the union of pixels at alpha ≥ 128, luminance SSIM in foreground-weighted 8×8 tiles, and the percentage with any RGB channel differing by more than 10 on a 0–255 scale. `drawn_triangles` counts instances in the active scene. A reused mesh counts once per draw.

A view can also supply a `studio` object for a path-traced, opaque studio comparison. Keep at least one uncropped fast view to test foreground and silhouette. A studio uses full-frame scores including the background, shadows and sampling noise. Every score must meet the same limits for promotion. The report distinguishes `foreground_fast` from `full_frame_pt`. For example, add this view to the array above.

```json
{
  "id": "studio", "eye": [1.5,-2,1], "target": [0,0,0.3], "fov": 35, "size": [1200,800], "ev": -1.5,
  "studio": {
    "spp": 128, "size": 6, "ground": [0.07,0.08,0.1], "roughness": 0.8, "rotation": 0,
    "lights": [{ "size": [1.5,0.8], "power": 40, "temp": 6100, "pos": [1,-1,1.4], "az": 30, "el": 45, "dist": 1.5 }]
  }
}
```

The studio uses the overcast environment, a cyclorama and up to 16 aimed area lights. Sizes and distances are scene units, angles are degrees, temperature is Kelvin. Optional `bloom` defaults to zero. The sampling range is 1–4096 samples per pixel. The CLI schedules fast views in pairs and renders each path-traced view separately.

- `bake` transfers shading through the original and reduced tangent frames on changed triangles. Supply non-overlapping atlas charts across the whole model, a dedicated embedded PNG normal map of at most 16 megapixels, unit normal scale, UV0, normals and tangents. Ambiguous source texels within a primitive are skipped. This preserves surface detail where charts correspond. Silhouettes and cast shadows still require geometry.
- For one **shot-specific** animated mesh, add a top-level `"probes": [{"eye":[1.5,-2,1],"pose":["roll",0.0],"radius":0.01}]` list covering the camera and motion. Validate separate times and intermediate views in `views`. For **static, per-camera** exports use top-level `"camera_radius": 0.01` instead. The output is then `selected/files.json` and the referenced pose files. These modes require positive, non-mirrored instance transforms. Set the target in `limits.max_triangles` or each variant's `budget`. Visible samples take precedence, so a trial can exceed its target and be rejected. Remaining space retains large shadow casters. Radius adds nearby eye samples without guaranteeing a continuous safe region.
- Optional `samples` (4–512), `resolution` (64–2048) and `min_pixels` (default 1) enable experimental per-primitive spherical visibility filtering. Aggressive values can cut holes. Use many independent inspection views. Omit these fields for conservative exterior reduction.

Camera exports are open render meshes. Use the full model for other views, pose changes, reflections, exploded views and physical verification. Re-evaluate under production lighting, especially with path tracing. The fast image check does not certify watertightness, material calibration or unseen directions. The renderer intermediates include full pose files and can be large.

### View-independent retopology

Use `bluedraft reduce model.glb --triangles 20000 --out trial.glb` for a camera-free triangle budget. The command counts all instances in the active scene and refuses to write an over-budget file. Add `--cull-buried` for an exterior render copy and `--bake` for an eligible packed normal atlas. Keep the full source for closure, collisions, and editing.

To compare candidates, use the same `views` and `limits` as above with variants such as

```json
"variants": [
  {"retopology":{"triangles":20000}},
  {"retopology":{"triangles":40000,"finish":4,"relax":0.6}}
]
```

The Rust pass ranks edge contractions globally by source plane, boundary, UV and normal error. It checks connected vertex fans and rejects flipped triangles. It reuses chart-specific vertex rows, fits positions to the local source planes, and fits normals to the original shading field. It preserves rigid node transforms, material bindings and animation tracks. This is a triangular render mesh, with no quad generation or skin weights.

- `triangles` must be positive. Each instance consumes budget. Repeated draws and closed meshes can force a lower reachable count. Constraints can also prevent reaching the target. In that case `optimize` keeps the trial for inspection with `budget=false`.
- The optional `max_plane_error` limits contraction to the local plane and boundary error in mesh units. It does not bound total surface distance. `shading` (18), `crease` (0.24), `boundary` (1) and `projection` (0.4) tune penalties. `finish` (6, range 0–12) weights glossy surfaces using material factors and embedded UV0 roughness/metallic maps up to 16 megapixels. Zero disables reading these maps.
- `relax` (1) and `refit` (0.55) adjust the position and normal fits from 0 to 1. The optional top-level variant settings `tolerance` and `bake` run before and after retopology respectively.
- For these variants, cameras only score the resulting GLB. Do not combine with `probes`, `camera_radius`, `budget` or spherical visibility filtering. Each trial produces a single model. Changing the comparison views can change which trial passes. Verify both sides, undersides, close-ups and important animation poses. All `optimize` trials allow buried-face removal and can have open boundaries.

## What requires an extra tool?

| Operation | Optional tools |
| --- | --- |
| Sample a local recording for spatial review | FFmpeg on `PATH`. Stills and JSON frame bundles work with the Rust binary alone. |
| Compile authored `.sculta` geometry, including detailed project previews | Sculta on `PATH` |
| Bake physically based materials and decals | [BlueDraft Baker](https://github.com/ffmad/bluedraft-baker) with `bake_config.json`. Pass `--skip-bake` to `build` for geometry work. |
| Compare geometry candidates with `optimize` | Jolteon on `PATH` with a working GPU backend |
| Produce rendered previews | Jolteon for rendered sheets. The optional HTML viewer loads Three.js from a CDN. Project layout previews need neither. |
| Run a PCB workflow beyond constraint export | An ECAD runner such as Companion’s `bluedraft-ecad`. Set `BLUEDRAFT_ECAD_RUNNER` to select it. |
| Validate and package assets | `gltf_validator` for independent validation. For game optimization, run `npm ci --prefix scripts` with Node.js and npm. KTX2 conversion needs `ktx`. STEP export needs Sculta and a matching recipe. |

The Rust baker runs without Python. Discovery checks the project's `[build].baker_script`, `BLUEDRAFT_BAKER_SCRIPT`, `BLUEDRAFT_BAKER`, `bluedraft-baker` on `PATH`, then a sibling Baker checkout's release and debug builds. Explicit legacy Python overrides and project-specific decal or post-bake scripts still need Python.

### Local atlas reuse

For standalone PNG bakes without decals, `bluedraft build` reuses individual atlases when the native Baker supports `--atlas-cache`. Projects have separate directories under `bluedraft/atlases/managed-v1` in the user cache (`XDG_CACHE_HOME`, otherwise the platform cache directory). The cache stays outside project archives.

The automatic cache shares a **1 GiB** budget across projects. Set `BLUEDRAFT_ATLAS_CACHE_MIB=256` for 256 MiB or `0` to disable it. After each eligible bake, BlueDraft removes the oldest generated records first and verifies their identity and checksum before removal. A busy project may defer cleanup to a later bake. A smaller budget than the active material set reduces reuse.

Set `BLUEDRAFT_BAKER_CACHE` to an absolute directory to manage storage yourself, or to an empty string to opt out. Automatic cleanup leaves manual directories, older unmarked caches and unrelated files alone. `--force` bypasses both caches.

**Trust boundary.** Start with `project inspect` and a layout preview when reviewing someone else's archive. A digest identifies the source bytes but does not authenticate the author. Detailed previews run native geometry recipes. Only run `build` on trusted workspaces because it can invoke project scripts. The CLI's `publish` command writes local files. Review the export manifest for local paths before sharing.

## Install the commands and connect an MCP client

The binaries under `target/release` work directly. To copy them to Cargo's binary directory, run these commands from the checkout.

```sh
cargo install --locked --path crates/bluedraft-cli
cargo install --locked --path crates/bluedraft-mcp
```

### Working with an AI agent

BlueDraft MCP sends build guidance when a client connects. For a CLI-only agent or a client that omits server instructions, copy this into the project brief.

> When reconstructing a capture, check for an existing [spatial review](SPATIAL.md). Use `bluedraft interpret <capture> --out spatial` beside the root blueprint for a new capture. On an unmarked still or fixed-camera sequence, try `spatial propose` first. Reserve separate timestamps for verification before fitting a sequence. Answer only the offered IDs using `spatial choose` with yes, no or unknown. Leave fitting and measurements to Rust. Resolve remaining blocking claims with confirmed choices before drafting. Preserve observed condition and label unverified dimensions and mechanisms as inferred. Mark exclusions before drafting. Use `spatial emit-layout` for confirmed strokes, motion tracks or registered depth. Check the final mesh with `spatial verify` and use `--held-out` to check the animation at unused times.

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
