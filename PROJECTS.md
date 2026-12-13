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
