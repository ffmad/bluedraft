# Editable curved geometry

Declare a local shape in `[[build.forms]]`. A `target` is the ID of a local shell part. The solver supplies dimensions and checks constraints. The form supplies its actual surface. The part's nominal bounds, provenance, material class and mass model remain separate. Reported bounds from `bluedraft forms` are useful when checking them.

## Start with a curved section

[The example](examples/forms/section.bp.toml) needs only its blueprint. Copy it to a working directory and run these commands there.

```sh
bluedraft build section.bp.toml --native-only --preflight --strict --json
bluedraft build section.bp.toml --native-only --strict --json
bluedraft forms section.bp.toml --out section-detail.glb
```

Change `loft` and repeat the build. The first command checks the requested surface and bindings without producing files. The second assembles the model. The third writes the local forms in matte clay with a report of per-part centers, extents and triangle counts. Use a distinct output path.

All stations are local and Y-up. Values use the blueprint units. Numeric strings within `params` are expressions over local solved variables. An optional `rotation_deg = [x,y,z]` rotates the whole form in XYZ Euler order, followed by an optional `translation = [x,y,z]`. Place both above `[build.forms.params]`. A parent still controls the assembly placement.

### Curved panels

The panel interpolates bottom-to-top rails of equal length. Use 2–32 rails with 2–64 XYZ samples each. List each rail in the same direction. Its tangent crossed with the Y axis defines the front. Every sampled column must rise. Use `mirror_x = true` for a half rail starting at X = 0. `offsets` gives a positive front and back distance per rail. `roll` gives the side, bottom and top turn distances. `corners` optionally rounds the bottom and top corners using normalized U and V distances, each from 0 to 0.5.

Set `channels` to zero for smooth faces. For repeated ribs use `relief = [front, back, crest]`, where crest is the maximum dip of the upper edge between ribs. The first number of `resolution = [across, up]` must divide evenly into the channel count with at least eight intervals per rib. The product is capped at 120,000. `repeat` specifies the distance per UV repeat. The two sides have separate texture coordinates and continuous normals along the roll.

### Hollow revolved profiles

Replace the form block in the example with the following to try a turned section. Update the part bounds to match the new shape.

```toml
[[build.forms]]
target = "body"
kind = "hollow"
[build.forms.params]
segments = 80
steps = 4
lip_height = 1.5
outer = [[0,2], [16,2], [18,0], [21,0], [22,4], [31,28], [32,58]]
inner = [[0,6], [13,6], [18,8], [28,28], [29,58]]
```

Write both profiles as radius and height from the axis towards the lip. The outer path may turn back for a recessed base. The inner path must rise monotonically, with level stretches allowed. End both at the same height. The rolled lip adds height above those endpoints. Omitting `lip_height` selects half the radial gap. A shape-preserving cubic passes through the stations. Invalid intersections and sampled walls thinner than 0.2 mm fail generation. This tolerance checks representability and does not certify fabrication.

### Variable sections along a path

```toml
[[build.forms]]
target = "body"
kind = "sweep"
[build.forms.params]
up = [0,0,1]
path = [[-20,10,0,4,3], [-10,30,0,6,3], [10,32,2,5,3], [20,12,4,4,3]]
segments = 24
steps = 6
exponent = 2.4
```

Each station specifies X, Y, Z and two positive radii. The first radius follows the starting `up` projected perpendicular to the tangent. Choose an independent direction. Parallel transport carries it along the path. The exponent defaults to 2 for an ellipse. Larger values flatten the sides. Ends close with independent disk UVs. `segments` counts samples around a section and `steps` controls subdivisions between stations.

## Using a template

```sh
bluedraft forms section.bp.toml --source original.glb --out candidate.glb
```

A template must have a unique mesh named for each target. Use a single rigid indexed triangle primitive per target with positions and normals in dedicated, non-interleaved views. Embedded textures, material assignments and other parts survive the replacement. UVs and tangents are regenerated when present. Existing RGB vertex shading resets to white. Animated, skinned, compressed, shared, sparse, morph or vertex-opacity streams are unsuitable templates. Apply forms before adding motion. Check the new UVs and rebake any maps that depend on the old surface.

A native build prefers an authored layout, recipe or existing rigid template. A blueprint covering all its local shells can instead generate from scratch. For an assembly, declare the forms in the owning child blueprint and reference its rigid template with `sub_glb` if one is needed. A flattened assembly cannot replace the editable child sources. Use `project pack` and `project preview --detail` to check portability.

Check clay, rear, rim and grazing-light views as appropriate. A closed mesh can still intersect itself at tight bends. Separate parts can overlap at attachments. The generator does not perform a boolean union, infer hidden construction or grant measurement provenance.
