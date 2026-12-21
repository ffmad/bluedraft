# From blueprint lines to a finished surface

Use one or more `[[build.ink]]` tables in a root blueprint. Each table assigns a cobalt drawing to specific mesh parts. A hinge can move the boundary between drawing and solid material. The same pose produces the same finish on playback, pause and reverse scrub.

## Add ink to a part

This example uses a fold-out stand with a hinge that turns from 0 to 52 degrees. The blueprint uses millimeters. Substitute the part and joint IDs from your own blueprint.

```toml
[[build.ink]]
parts = ["kickstand"]
axis = [0, 1, 0]
fade = [34, 46]
driver = "kickstand_deploy"
angles = [1, 50]
travel = -40
```

- Use separate, opaque mesh nodes. The compiler resolves each part's mesh patterns. A mesh can belong to only one rule.
- The dot product of the normalized axis and each local glTF vertex gives its position along the drawing. Use bind space before pivot transforms. Distances use blueprint units. Below the first value of `fade` the part shows paper and cobalt lines. Above the second it shows the original surface.
- Add an optional `rib = [0, 1, 0]` and `lines = [-0.12]` for interior contours. Each value is a signed cosine against the normalized local surface normal. Up to four contours are supported.
- Omit `driver`, `angles` and `travel` together for a fixed drawing. For a moving drawing, use an increasing pair of angles inside the hinge range, which must lie strictly between −180° and 180°. Negative travel reveals more of the finished material as the angle increases.

## Build and share

```sh
bluedraft build root.bp.toml --native-only --strict --json > build-report.json
bluedraft sample root_animated.glb --list
```

Keep the successful build report beside the project. The Bluedraft app uses its `final_glb` to pick the animated result even if a solid bake is present. The compiler stores normalized directions, distances in meters, driver angles in radians and the pivot node name under `node.extras.bluedraftInk` version 1. Older tools that ignore extras show the underlying PBR surface and ordinary animation tracks.

## Bake a portable pose

```sh
bluedraft sample root_animated.glb --clip seq_leap --time 0 --ink-view 0,0,1 --out drawn.glb
bluedraft sample root_animated.glb --clip seq_leap --frame 0 --count 24 --fps 24 --ink-view 0,0,1 --out 'frames/{frame}.glb'
```

Replace the clip with a name from `--list`. Use fresh output paths. The direction points from the object toward the camera in glTF world space. The first example uses the front view. The native sampler evaluates the hinge and paints new base-color textures into the static GLB, preserving the original source file. A viewer can open the frame without BlueDraft. Render new frames for a different camera direction. Lighting still affects the baked surface.

This optional export supports rigid animations with unique mesh instances, normals and opaque Baker PNG atlases on untransformed, non-overlapping UV0 within the unit square. Use textures up to 4096 pixels per side. The exporter rejects unsupported materials and caps the sampling work and output size. The original `sample` command without `--ink-view` keeps its normal behavior.

