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
