# BlueDraft Projects

A `.bdproject` file holds a root blueprint and the sources needed to reproduce its assembly. Each revision has a digest. Editing a part creates a new revision and leaves the original file intact.

```mermaid
flowchart LR
    F["Blueprints and source files"] -->|pack| A[".bdproject"]
    A -->|inspect| I["File list and checksums"]
    A -->|unpack| F
    A -->|edit| R["New revision"]
    A -->|preview| L["Layout"]
    A -->|"preview --detail"| D["Sculta geometry"]
    L --> B["GLB, drawing and build report"]
    D --> B
    D --> V["Geometry checks"]
```

## Change one dimension in four places

Follow the [build instructions](README.md#try-a-project) first. Run these commands from the workspace root. For an installed CLI you can omit the `export` line. Use a fresh destination for each operation.

```sh
export PATH="$PWD/target/release:$PATH"
cd examples/portable-room
bluedraft project inspect loft.bdproject
bluedraft project preview loft.bdproject --out layout
bluedraft project unpack loft.bdproject --out work
```

Change `W=3.0` to `W=4.0` in `work/bolt.bp.toml` and save it. Leave the original `bolt.bp.toml` untouched. Rebuild with Sculta on `PATH`.

```sh
bluedraft project edit loft.bdproject --file bolt.bp.toml --source work/bolt.bp.toml --out wider.bdproject
bluedraft project preview loft.bdproject --detail --out detailed
bluedraft project preview wider.bdproject --detail --out wider
```

Both models have 23 meshes. Each desk uses one appliance with two fasteners. The four stems change from 3 mm to 4 mm. The authored `bolt.sculta` line `_diameter = 3.0 # @bluedraft W` receives the value of `W` at build time. Bindings substitute numbers in the blueprint's units. Make conversions to recipe units explicit.

Use `instance_path` to locate one occurrence, for example `deskB/appliance/mount_r/stem`. Its mesh name is `deskB__appliance__mount_r__stem`. Editing `bolt.bp.toml` changes the shared definition. The loft uses metres, the desks use centimetres and the appliances and fasteners use millimetres.

## Check the inputs before building

Run this from the checkout with BlueDraft on your path. Use the project's own root file and the same depth and stage flags on both commands.

```sh
bluedraft build examples/shared-geometry/sample.bp.toml --preflight --native-only --strict --json
bluedraft build examples/shared-geometry/sample.bp.toml --native-only --strict --json
```

The first command reads the active blueprint tree without writing files, starting a subprocess or relying on an existing GLB. A blocked check prints the report and exits with code 3. The MCP tool `preflight` accepts the same inputs as `build` for this check. Set `native_only` to true for both calls. Check `passed` and resolve the errors in `diagnostics` before calling `build`. Inspect `geometry` for each source, library, imported mesh and bound parameter. Use `--dry-run` separately to inspect the stage cache.

- Missing active sources and invalid bindings block the build. A variable without a direct binding is advisory because it may control a placement or another variable.
- The check recognizes Sculta Pipe 0.4.6 operation names and local functions. Literal `load("mesh.glb")` paths resolve from the calling blueprint directory. Include imported assets with `project pack --include` when sharing. Preflight checks names and input files. Sculta evaluates expressions and constructs meshes during the real build. Geometry, materials and motion still need their verification stages.
- Active external hooks are listed, including automatically discovered decal and post-bake scripts, ECAD runners and legacy baker overrides. The decal stage can run even with `--skip-bake`. The `--native-only` flag blocks these hooks, unknown build keys, unrecognized operations and unresolved import paths before any writes. Ordinary trusted builds retain support for legacy hooks. Use a trusted toolchain and workspace. This flag cannot sandbox executables on your PATH or discover scripts someone ran outside BlueDraft.

## Native parametric layouts

Use a single `.bp.toml` for an assembly of axis-aligned solids. The Rust solver
places the solids and emits a Sculta scene in memory. Builds, parameter edits
and portable detail previews use the same placement code. Each solid is a
named blueprint part. The mesh and material checks still examine the individual
parts. For sculpted contours, use the existing explicit Sculta recipe path.

```toml
[meta]
name = "Constrained panel"

[vars]
span = 180
pad = 12
travel = 2

[layout]
palette = { paint = "386679", soft = "rubber:393e47", trim = "steel:b2b8bd" }
solids = """
panel paint plate span,18,90 on=ground r=8
stops soft cy 9,5 on=panel.top pitch=x,3,55
seat trim box pad,4,20 on=panel.top inset=6 avoid=x,travel,stops
stud soft cy 4,2 on=seat.top
"""
```

The seat prefers the middle of the panel. Its nearest legal center is 17 mm
to the left. Changing the pad width also moves the stud. With the file saved as
`panel.bp.toml`, inspect, build and test a wider panel with these commands.

```sh
bluedraft layout panel.bp.toml
bluedraft layout panel.bp.toml --sculta
bluedraft layout panel.bp.toml --bake
bluedraft build panel.bp.toml --preflight --native-only --strict --json
bluedraft build panel.bp.toml --native-only --strict --json
bluedraft try panel.bp.toml span=210 pad=16
```

Each line is `name finish primitive dimensions [option=value ...]`. Names start
with an ASCII letter and use letters, digits and underscores. A line starting
with `:groupName` sets the layer for subsequent parts. The default is `main`.
Use `#` for comments inside the solids string. Use millimeters by default or
set `meta.units` to `cm` or `m`. X points right, Y up, Z forward. Write dimension
expressions without spaces. Use earlier anchors such as `panel.x`, `panel.y`,
`panel.z`, `panel.w`, `panel.h` and `panel.d` inside later lines or joint pivots.
Anchors refer to the center and full bounds of the pattern.

| Input | Meaning |
| --- | --- |
| `box w,h,d` | Bevel every edge. Use `r=0` to leave edges sharp. |
| `plate w,h,d`, `panel w,h,d` | Round the XZ or XY outline respectively. Set the corner radius with `r`. |
| `cx radius,length` | Cylinder along X. Use `cy` and `cz` for Y and Z. |
| `rx outer,bore,length` | Hollow ring along X. Both dimensions are radii. Use `ry` and `rz` for Y and Z. |
| `segs=16` | Cylinder or ring facets, from 6 to 128. Default 40. |
| `bar r,x0,y0,x1,y1` | Cylindrical span between two XY points. Set depth with `z`. |
| `frame r,x0,y0,...` | Closed tubular profile through 3–64 strictly convex XY vertices in either order. Omit the repeated endpoint. Optional `r=` sets the corner radius of the path. |
| `grille r,pitch,angle ref=rim` | Clip solid bars to a frame centerline, using horizontal pitch and clockwise degrees from vertical. Use a second run at the opposite angle and a depth offset for crossed mesh. |
| `bands gauge,pitch ref=rim` | Wrap each straight run of a frame with round collars at approximately the given pitch. The rings follow the segment angle and leave the corner arcs clear. |
| `turn=15` | Rotate a basic solid clockwise in front view before placement. Anchors and patterns use its rotated bounds. |
| `decal=mark,w,h` | Anchor a front graphic on a box or panel before rotation. Supply its image in the bake config. |
| `:a,b` | Emit each following statement once per layer. Local `side` is −1 then +1. `@foot` expands to `a_foot` or `b_foot` in names and references. |
| `ref=id` | Start from the previous solid's center, copying its repetitions. |
| `on=ground`, `on=id.top` | Rest on Y=0 or attach to a top, bottom, left, right, front or back face. |
| `x=n y=n z=n` | Absolute center or offsets relative to the parent. A face attachment reserves the normal axis. |
| `gap=n`, `seat=n` | Exact outward separation or inward engagement on the face normal. |
| `row=x,4,60`, `pitch=x,4,20` | Four copies with 60 between end centers, equivalently 20 between neighbors. |
| `fit=z,5,6` | Fit five copies across a parent with six units left at both edges. Stack patterns for grids. |
| `inset=3` | Keep the projected bounds inside the parent with a three-unit margin. |
| `avoid=x,2,first,second` | Move along X by the smallest amount giving two units of clearance from both named obstacles. Lower coordinates win ties. |
| `part_ids=["@moving"]` | Select a layer in a standard joint. Individual part IDs also work. |
| `resolution=1536` | Default layout atlas size, configurable from 256 to 4096. |
| `merge_layers=true` | One solved part per rigid layer with all raw mesh names preserved for geometry checks. The first finish sets its material class. Use material rules for exceptions and address whole layers in joints. |

Without a gap or seat, the solver engages the mating surfaces by up to
0.35 mm. For adjoining rectangular panels on the same face and layer it may
deepen engagement slightly to avoid overlapping coplanar faces. It preserves
explicit seats, gaps and clearances. `bluedraft layout` reports corrections in
`shift`. The placement solver uses axis-aligned bounds, so holes and rounded
corners count as occupied. It solves in declaration order, with one free axis
per avoidance request, and reports infeasible requests with the source line.
Use mesh verification for actual intersections and swept motion. Pattern
members share one blueprint bound. Treat mass and inertia estimates for
perforated or repeated parts as approximations.

For independently positioned boxes, plates or panels on one layer, the compiler
can recess a buried face under a wider, thinner matching cover. It considers
the entire footprint and corner radii. Nominal anchors and outer dimensions stay
fixed. `relief` reports the low and high cuts in each axis. Set
`[layout].lock_faces = true` to disable automatic face adjustments. For
rectangular accessories sharing a `ref`, the solver can also shift an
unspecified coordinate away from flush sibling faces. This includes flat
facets on cylinders. Explicit coordinates stay fixed. Partial covers,
explicit attachments, rotated pieces and arrays still need a deliberate fit.

The generated recipe passes the blueprint density limit to the Rust Baker.
Before rasterization it predicts density from occupied UV area for each output
primitive, and tries a balanced packing if necessary. Custom recipes opt in
with `max_density_ratio`. Final texture verification still runs on the GLB.

```toml
[layout]
merge_layers = true
palette = { alloy = "steel:bcc3cd" }
solids = """
:left,right
@foot alloy cy 12,4 x=side*90 on=ground
@post alloy cy 3,85 on=@foot.top
:screen
rim alloy frame 3,-90,10,90,10,90,82,-90,82 r=10
slats alloy grille 0.5,7,35 ref=rim
"""
```

Omit the envelope to derive it from rest geometry. Provide all three dimensions
for a fixed envelope. The palette accepts `RRGGBB` or `profile:RRGGBB` with
`polymer`, `rubber`, `steel`, `metal`, `brass` and `gloss`. Default finishes use
the clean preset. Moving parts use the baker's interior group to limit shadows
from stationary surfaces. Supply an explicit bake config for art direction.
The compiler rejects conflicting root Sculta inputs and libraries. Save
`--sculta` output outside the project when you need a fixed, inspected snapshot.
For a portable editable project, pack the original blueprint and use a
layout-aware BlueDraft build to open it.

## Reuse geometry functions

The [shared geometry example](examples/shared-geometry/sample.bp.toml) mounts the same child twice. Both blueprint files declare their own dependencies.

```toml
[build]
geometry_libraries = ["shapes.sculta"]
```

Put one named Sculta expression per line in [shapes.sculta](examples/shared-geometry/shapes.sculta). Keep units, scene nodes and parameter bindings in the [calling recipe](examples/shared-geometry/part.sculta). Pass dimensions as function arguments.

```text
def panel(w,d,h) = (box(w,d,h) | bevel(vertical,2,segs=3))
```

Change `D = 8` to `D = 6` in [part.bp.toml](examples/shared-geometry/part.bp.toml) and rebuild. Both inserts change from 8 mm to 6 mm. The center mesh stays cached. A change to the shared function invalidates both geometry recipes. Packing includes the library and detailed preview uses the same bindings.

The installed Rust geometry engine evaluates these expressions. Keep reusable operations in project files. If a mathematical primitive is missing, describe its inputs, units and expected result and add a tested operation to the engine through normal code review. BlueDraft never compiles project-supplied Rust plugins during preflight or recipe loading.

## Package your own design

```sh
bluedraft project pack path/to/root.bp.toml --out design.bdproject
bluedraft project inspect design.bdproject
```

Pack collects child blueprints, declared dependencies, matching Sculta files, local envelope reference images, bake configuration and decal maps. Use a root-level `bake_config.json` with project-relative decal paths. Include additional files such as material maps or notes with repeated `--include relative/path` flags. Keep external tools and credentials outside the project. Inspect the file list before sharing.

### Blueprint ink

See [Blueprint ink](docs/blueprint-ink.md) for pose-driven outlines, editable project settings and native texture export for external renderers.

### Portable presentation settings

Place [`look.bdlook.json`](schemas/bdlook-v1.schema.json) beside the root
blueprint to include it automatically. The optional file is limited to
16,384 bytes. Packing, opening and editing check version 1, the boolean switch
and finite gains from 0 to 1. Unknown fields and effect IDs are rejected.
Inspection exposes `look` only when present. Each edit writes a new revision.
The original settings and engineering GLB remain available.

```json
{"version":1,"enabled":true,"gains":{"glaze":0.17,"foam":0.9,"nap":0}}
```

Omitted gains use Design Brain defaults. Zero disables an effect. Setting
`enabled` to false keeps all overrides and yields a byte-identical GLB copy.
The same `project edit` command can add or replace the file. Use a fresh output
path for each command.

```sh
bluedraft project edit design.bdproject --file look.bdlook.json --source look.bdlook.json --out styled.bdproject
bluedraft project unpack styled.bdproject --out styled
bluedraft apply-look animated.glb --look styled/look.bdlook.json --out preview.glb --json
jolteon render preview.glb --mode fast --res 1024x1024 --out preview.png
```

Use a self-contained, uncompressed GLB with embedded PNG or JPEG maps.
`apply-look` approximates `glaze`, `foam`, `nap`, `metal`, `timber` and
`stone` by changing base color and roughness factors. It preserves texture
bindings, UVs, binary data, nodes, pivots, animation and other material fields.
Always start from the original model to avoid stacking adjustments. The
report lists factor changes and skipped materials. Procedural grain, grazing
highlights, chart-specific `response`, `daylight`, `vapor`, `mist`, `flakes` and
`scatter` need the interactive renderer.

Material names take priority over part names. A high authored metalness
without a metallic texture is a fallback. Set `extras.bluedraftShader` on a
material, node or mesh to select a finish explicitly, or use `"off"` to opt
out. Ambiguous cues and conflicting uses of one shared material are skipped.
Transparent, cutout, transmissive and emissive surfaces need an explicit tag.

### Engine compatibility

`engine` records the release that produced the source. Optional `minEngine` specifies the oldest compatible solver. Both take stable `major.minor.patch` versions. If the minimum is absent, a reader uses the producer’s major and minor with patch zero. For example, `0.10.1` implies `0.10.0`. A newer producer can target an older release explicitly.

```sh
bluedraft project pack path/to/root.bp.toml --min-engine 0.10.1 --out design.bdproject
```

Set a minimum only when needed. The CLI and MCP check it before decoding files or parsing source, and keep it across edits. A minimum higher than the producer is invalid. CLI 0.10.0 predates the optional field and rejects archives containing it, so omit the field for direct exchange with that release. No migration is required for existing v1 projects.

The [v1 envelope](schemas/bdproject-v1.schema.json) is UTF-8 JSON. Each file entry has a path, SHA-256 checksum and base64 data. The revision hashes the root path and the sorted path/checksum pairs. Changing engine version alone does not change a source revision. Build hashes describe actual output bytes and can differ between platforms.

The reader limits an archive to 512 files, 32 MiB decoded and 48 MiB serialized, with 24 blueprint levels and a 4,096-entry expansion budget. Use portable relative paths. Duplicate names, case collisions, directory/file collisions, missing dependencies and recursive cycles are rejected. Packing rejects symlinks.

## Interpret a build

| File | What to check |
| --- | --- |
| `build.json` | Source revision, engine, profile, constraint result and artifact checksums |
| `blueprint.json` | Solved part positions, dimensions, joints and mass estimates |
| `blueprint_2d.svg` | Drawing and assembly summary |
| `model.glb` | Layout envelopes or detailed assembly |
| `verify_geo.json` | Detail only. Review mesh integrity, drift, contacts and applicable joint sweeps. |

Layout previews need only the CLI. Detailed previews run trusted Sculta recipes. Both leave texture verification unchecked. Use separate `build` and verification commands for baking, fabrication checks and exports. Native build hooks may run in a trusted working directory.

The MCP `project` tool supports `inspect`, `pack`, `unpack`, `edit` and layout `preview`. Its `edit` operation takes source text. The CLI's `--source` flag takes a file path.

## Regression checks

From the workspace root, run `cargo test --workspace --locked` for the standard tests. Run `cargo test --locked -p bluedraft-core --test projects -- --ignored` with Sculta available for the full geometry comparison. This test measures all four stems in both revisions.

## Optional isolated worker

The local CLI and MCP server do not require Docker. For isolated detailed builds, [scripts/build-worker.sh](scripts/build-worker.sh) builds BlueDraft and Sculta offline for the host's Linux musl target, then builds a local image from [Dockerfile.worker](Dockerfile.worker). It expects the matching Rust target, populated Cargo caches and a Sculta checkout. Set `SCULTA_ROOT` to override source discovery. The script prints the image ID.

### Portable geometry helpers

Run `bluedraft kit --out kit.sculta` once in the project directory. The command
writes ordinary editable Sculta functions to a **new** file. Set
`geometry_libraries = ["kit.sculta"]` under `[build]`. Project pack includes it.
Read the signatures in the generated file. The same recipe can use millimeters
or meters as long as the dimensions agree with the blueprint.

```sculta
units("mm")
_w = 40 # @bluedraft width
def brushed(s) = bd_finish(s,"frame","metal",(0.6,0.6,0.6),0.8,0.4)
frame = brushed(bd_frame(-_w/2,0,_w/2,28,5,1))
```

Use `bd_frame` for an XZ tube with rounded corners. Its first four arguments are
centerline extents. Keep the bend radius larger than the tube radius and smaller
than half the shorter side. Choose 2–32 arc segments per corner with
`kit --segments` (default 6). Use `bd_span`, `bd_edge`, `bd_boss`, `bd_bush`,
`bd_wire_run`, `bd_ring_row` and `bd_bolt_circle` for details. `bd_pair` and
`bd_stack` repeat a solid. Wrap a solid with `bd_finish`, `bd_spun` or `bd_lit`
to bind smoothing, UVs, material and group once per finish. The surface
functions accept a solid as their first argument. Use normal function calls.

Successful geometry is checkpointed during a build. After a later verification
failure, rerun the same build without forcing it. Local material plates referenced
by the bake configuration are tracked for rebakes and portable packaging.

When rebuilding isolated copies of a trusted native project, set
`BLUEDRAFT_GEOMETRY_CACHE` to an absolute private directory. Pure Sculta recipes
can share compiled meshes across workspaces. The key includes the compiler
binary, resolved library functions and bound source. A changed recipe, a damaged
entry, external mesh imports or `--force` requires compilation. This opt-in
directory contains disposable geometry and can be cleared between projects.
