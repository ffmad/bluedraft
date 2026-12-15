# Environments

Build the ground once and keep the road, surface masks and placements in the same coordinate system. The native CLI and Companion's terrain worker use the Rust crate [bluedraft-environment](crates/bluedraft-environment/src/lib.rs). A recipe is JSON data. The compiler never opens referenced models, fetches a URL or runs a generator supplied by a project.

## Try the lakeside example

From the repository root, build the CLI and run the supplied [road, raised pad and lake](examples/environments/lakeside.bdenv.json).

```sh
cargo build --release --locked -p bluedraft-cli
./target/release/bluedraft environment examples/environments/lakeside.bdenv.json \
  --out target/lakeside.glb \
  --field target/lakeside.bde \
  --placements target/lakeside-stage.json
```

Omit the output flags to print the summary alone. Add `--cells 128` to try a coarser mesh without editing the recipe. The summary gives the actual grid pitch, elevation range, route lengths and maximum grades as fractions. It also reports accepted placements, cut samples and timings. Destination directories must already exist. Each file is staged beside its destination before replacement.

| Output | Use |
| --- | --- |
| `.glb` | Inspect the static terrain with vertex colours. Includes graded paths, pads and cuts. |
| `.bde` | Load full-precision heights, material masks, ground cover and path frames. |
| Placements JSON | Read the stage, metric route samples and deterministic scatter as ordinary JSON. |

Open the editable `.bdenv.json` in Companion under **Environments** to work with the full site. Companion owns the architecture above the cut, project assets, pose, light rig, sky, water and final material maps. Its **Export** menu can pack a static GLB with those objects and an accompanying Jolteon scene.

## Author a recipe

The world is right-handed. X points east, Y points up and north lies along negative Z. All distances are in metres. The square grid is centred at XZ = (0, 0). Angle fields on the stage and in the terrain recipe use degrees. Path, pad and placement heights are absolute unless the stage explicitly attaches an object to the surface.

```json
{
  "version": 1,
  "title": "Workshop approach",
  "terrain": {"seed": 8, "span": 80, "cells": 160, "relief": 3},
  "paths": [
    {"id": "Lane", "kind": "road", "points": [[-8, 1, 36], [0, 2, 8], [0, 2, -12]],
     "width": 5, "shoulder": 6, "crown": 0.04}
  ],
  "pads": [{"at": [0, 2, -18], "size": [16, 17], "feather": 3, "hardscape": true}]
}
```

1. Start with `terrain`. The grid has `cells + 1` samples per side and pitch `span / cells`. The supported ranges are 8–4096 metres and 32–768 cells. Keep several samples across your narrowest grading feature.
2. Set `datum`, `relief`, `frequency`, `roughness`, `peaks`, `erosion` and `crags`. A peak takes `at` and `size` as XZ pairs, `rise` and optional `yaw`. To use a surveyed base, supply `terrain.elevation` with integer `width` and `depth` and a flat `heights` array in metres, row-major, starting at the north-west corner. Elevation adds to the datum and procedural base. For the original heights at grid samples use matching resolution, zero datum, relief, erosion and crags, and omit peaks.
3. Record strokes as `op`, `points` in XZ, `radius`, `strength` and optional `level`. The kernel supports raise, lower, smooth, level, rock, soil, snow, water, clear and exclude. Water paint changes the surface material. The stage water level controls the reflective plane.
4. Grade roads, trails and streams with unique path IDs and 2–96 XYZ knots. A positive road crown lowers the edges. A stream crown lowers the channel centre. Apply pads and passage grading after paths. Check crossings explicitly, since later operations may change the surface under an earlier route.
5. Use `stage.corridors` for a level passage. Each entry has `at` at the entrance floor centre, `yaw`, `width`, `height`, `depth`, `spacing` and `grading`. At zero yaw it extends toward negative Z. The options are `existing`, `level` and `covered`. A covered passage has a terrain roof and an independently modelled interior floor. The compiler reports the required finer resolution when the seam cannot be cut cleanly.
6. Set `scatter.rocks`, `trees`, `grass` and `gap`. Counts are upper bounds. Paths, slopes, exclusions and pad footprints can reduce the final count.

See [schema.rs](crates/bluedraft-environment/src/schema.rs) for exact bounds and [cover.rs](crates/bluedraft-environment/src/cover.rs) for the entrance rules. A recipe is limited to 8 MiB. The ground is a height field with explicit cuts. Model overhangs and additional stacked surfaces with a stage object.

## Integrate the field

`Recipe::read` checks the input. `build` returns a `Field`. Query `field.surface(x,z)` for ground height, slope, masking and material values using the rendered triangle split. Use `station(&field.routes[i], s)` for a clamped route sample. Sample the actual contact patches separately for bank and suspension.

The [BDE1 wire format](crates/bluedraft-environment/src/wire.rs) uses little-endian 32-bit words. Integer words are unsigned. All other words are IEEE 754 floats.

| Section | Order |
| --- | --- |
| Header | ASCII `BDE1`, side length in samples, route count, instance count, span as float, 12, 8, 0 |
| Grid | One 12-float record per sample, X advancing fastest. Height, four path values, rock, soil, snow, water, aperture mask, scatter exclusion, cavity light |
| Routes | For each route, an integer sample count followed by rows of X, Y, Z, station, tangent X, tangent Z, grade |
| Cover | Eight floats per placement. Kind, X, Y, Z, scale, yaw in radians, variation, random value |

For roads the path values are signed edge distance, lateral position, station and style. Negative distance means inside. Styles are 0 for natural ground, 1 for road, 2 for trail, 3 for stream and 4 for hardscape. Hardscape uses local UV distances in the two middle fields. Cover kinds are 0 for rock, 1 for tree and 2 for grass.

## Verify changes

```sh
cargo test --locked -p bluedraft-environment
cargo test --locked -p bluedraft-cli --test environment
cargo clippy --locked -p bluedraft-environment --all-targets -- -D warnings
```

After changing the kernel, rebuild the Companion copy with `pnpm build:environment` in its checkout. The build uses the `wasm32-unknown-unknown` Rust target. Compare the generated bytes against a native field of the same recipe and run the Companion checks before shipping.
