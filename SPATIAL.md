# Spatial review before reconstruction

Use the offline review to decide which dimensions, outlines and surfaces the capture supports. The original pixels stay on the computer. This command creates no mesh and calls no model.

## Start from a capture

Run from the directory that will hold the root blueprint. Choose a still, a clip or a JSON bundle. For a known physical width, pass `--width-mm 420`. Otherwise leave the option out.

```sh
bluedraft interpret refs/front.png --subject panel --out spatial
bluedraft spatial inspect spatial/interpretation.json
bluedraft plan --interpretation spatial/interpretation.json
```

In Companion, open Creation stage 1 and choose **Spatial review**. A reference in `refs/` can be analyzed directly. Use the CLI for a bundle. Existing reviews open in the same panel. For a different capture, use a separate directory. One review belongs to one subject and one capture.

Read `claims`. A blocking claim lists the allowed choices. Resolve it with the user's stated intent. An irregularity may represent a deliberate shape, a damaged object, an occlusion or a poor mask. A still cannot establish whether a joint works.

For example, if the user wants to retain visible damage with relative proportions, and the report contains both claims, the following commands record that intent. This example uses jq to get the current revision. Each decision also prints the new revision.

```sh
report=spatial/interpretation.json
bluedraft spatial decide "$report" --revision "$(jq -r .revision "$report")" \
  --claim condition --choice preserve_damage
bluedraft spatial decide "$report" --revision "$(jq -r .revision "$report")" \
  --claim scale --choice relative_only
```

Use `--choice set_width --width-mm 420` to update the scale claim when the user provides a width. A proxy decision keeps the target unresolved for detailed geometry. Choosing `as_seen` allows a visual draft while leaving physical accuracy unverified.

## Turn evidence into an editable layout

Start with a reviewed still, a fixed-camera sequence or a registered depth bundle. Keep the review in `spatial/` beside the new blueprint. A ready report means a draft can begin. Geometry also requires supported patches, accepted tracks or strokes, or manual marks. An unresolved target or a proxy decision cannot produce a detailed layout.

### Fit moving surfaces from a fixed camera

Use an unmarked local video or a JSON bundle of 3 to 64 aligned RGB views. For a bundle, set `frames` to an array of objects with a relative `rgb` filename and integer `time_ms`. Start at zero and increase strictly. Use one resolution and framing throughout. Clips use the existing 2 Hz FFmpeg sampling path. For exact timing or a longer clip, select a short interval and supply a bundle.

Keep independent times for validation before fitting. Put those frames in a second bundle with the **same time origin**. Use at least two distinct timestamps during the fitted interval. Do not repeat a fit image under another name. You can review two sets of times from one camera, but this does not verify hidden surfaces from another viewpoint.

```sh
review=spatial/interpretation.json
bluedraft interpret refs/fit.json --out spatial
bluedraft spatial propose "$review" --capture refs/fit.json > proposal.json
jq '{hypotheses,questions}' proposal.json
read -r answers
bluedraft spatial choose "$review" --capture refs/fit.json \
  --proposal "$(jq -r .proposal_id proposal.json)" --answers "$answers"
bluedraft spatial emit-layout "$review" --out study.bp.toml
bluedraft build study.bp.toml --native-only --strict --skip-dfm
bluedraft spatial verify "$review" --spec study.bp.toml \
  --glb study_animated.glb --held-out refs/test.json
```

Rust finds sustained local change, checks the exterior for movement, and compares paired motion with a stationary pair and each alternative with one edge fixed. A single bright flash and an unchanged surface provide insufficient evidence. The fitter handles horizontal and vertical separation, either contrast polarity, optional recurring steps and a bounded perspective correction. A tie or unsupported motion leaves the subject unresolved. Support scores measure agreement with the observed fronts. They are uncalibrated.

Answer only the offered IDs using one JSON object with `yes`, `no` or `unknown` values. Approving `motion` creates two inferred slide joints and the `seq_reveal` clip. Declining it explicitly keeps the first pose. A structural unknown requires more evidence. Declining the optional `steps` keeps the seam straight. In MCP use the capture path as `image` in `spatial_propose` and `spatial_choose`. Supply `held_out` to `spatial_verify` and check `passed`.

The projected geometry is relative without a width anchor. The `profile` layout primitive takes thickness followed by ordered x,y pairs for a simple polygon. The surround, sheets and accent shapes are separate solids. Thickness, trim, material, occluded faces and the mechanical interpretation remain inferences. The method assumes a stationary view of a planar surface opening from a common seam. Handheld walkthroughs, arbitrary articulated mechanisms and full interiors require other evidence.

The structural check measures the actual GLB at rest and through its exported clip. The optional RGB check samples that animation at the independent times and compares projected triangles to per-frame contrast. It requires pooled intersection over union of at least 0.75 for the opening, at least 0.70 outer-edge support, two visible openings, and at least two thirds of frames with both scores at or above 0.60. Occlusion, saturation and glare can lower agreement. Examine individual views even after a pass. Reusing a capture digest or timestamp fails verification. Registered depth bundles use the separate metric checks below.

### Fit a rigid profile with repeated circular contacts

The same commands above accept 5 to 64 timed local RGB images at a common working size of 64 to 512 pixels per side. Supply a short pass with a clear ground edge, distinct upper and end patches, two compact highlights and views of one isolated and at least two repeated circular contacts. No marks or object name are needed. The rigid pass is a fallback when a stationary surround with separating panels cannot be fitted. It has a specific shape prior and can decline other subjects.

BlueDraft finds connected color patches, dark arcs against a brighter ground and co-moving rows. The `assembly` object records local detections, direction, region boundaries, heights and support positions in contact radii. When the two upper edges are visible together, the difference in their heights constrains the fit. Scale stays relative without an anchor. Support counts in the hypothesis describe coverage across frames. They do not give a probability of a correct model.

Read the returned questions before answering. `supports`, `volumes` and `mirror` accept the recovered support structure, layered surfaces and a second inferred row. Decline `rotation` to emit a static layout. If accepted, `seq_roll` demonstrates a turn on each axis. The rate, mechanical connections, depth, concealed faces, relief and finish are design assumptions. The layout is a parametric reconstruction of a shape family. Color or edge evidence alone cannot establish the detail of a mechanism. An unresolved structural choice stops emission.

Keep at least five interleaved verification images with individual times strictly between fitted samples. The build checks the actual GLB for profile heights, contact arcs on both sides, open ground, and the direction and pivot of each animated group. The separate `--held-out` test interpolates image locations between adjacent fitted times, compares independent patch positions and looks for contrast at the projected lower arc of each exported support. It requires two thirds of the views and patches to agree, contact coverage in two thirds of the views, at least 55% lower edge support overall and evidence at every position. Check the denominators in `held_out.views`. A view without a bracketed contact can verify a patch only. This is local image agreement. Absolute dimensions, full outline accuracy and camera travel require further evidence.

### Fit an unmarked still

Use **Creation → Spatial review → Detect structure** on a matching unmarked image. The offline Rust fitter looks for a dominant near-frontal frame with a repeating field. It can follow bent edges, propose a gap at a constriction, extend the repeat into a faint adjacent area and find a contrasting rectangular insert. It checks for sustained diagonal edges in both directions before it accepts a crossing pattern. It can decline a fit when the evidence is weak. Use a clearer view or the manual editor in that case.

Inspect the supported edges, inferred details, open gaps and unknown areas. Answer only the questions offered, then choose **Apply decisions**. A person or an agent can provide up to five answers. The decision input contains no coordinates. Use `unknown` where the evidence and intent leave the answer unclear. It omits optional pattern extensions or inserts and leaves structural choices unresolved. A request for metric scale requires an anchor.

For the CLI, start with the original unmarked review from `interpret`. The following prints the available questions and waits for a JSON object with one answer per ID. If only `relative` and `plate` appear, a possible response is `{"relative":"yes","plate":"unknown"}`. Accepted values are `yes`, `no` and `unknown`.

```sh
report=spatial/interpretation.json
image=refs/front.png
bluedraft spatial propose "$report" --image "$image" > proposal.json
jq .questions proposal.json
read -r answers
bluedraft spatial choose "$report" --image "$image" \
  --proposal "$(jq -r .proposal_id proposal.json)" --answers "$answers"
bluedraft spatial emit-layout "$report" --out draft.bp.toml --surface-source "$image"
```

`spatial choose` recomputes the proposal from the local image and checks its identity against the current review before saving. The `automatic` record binds the answers to the proposal, image and resulting strokes. The strokes remain editable. Manual correction clears the automatic receipt. In MCP, call `spatial_propose`, `spatial_choose` and `spatial_emit_layout`.

The optional `--surface-source` samples accepted inserts from the matching still and writes local decal artwork and a bake configuration. It can copy sensitive pixels into project files. Omit it for geometry alone. A fit describes a front projection. Treat thickness, strand ends, obscured repeats and the physical cause of a break as inferences. Check the rendered draft against the capture even when all support checks pass.

### Mark a still

In Companion, select the matching reference in **Spatial review**. **Suggested edges** displays line candidates in the working image. **Near marks** limits them to the current drawing area. A candidate may come from a shadow or a background object. Select one to add an editable stroke, drag its ends, then save. The overlay is never accepted automatically. Use **Undo** to reverse a change. For a deliberate gap or a hidden area, draw the exclusion separately.

CLI users can save the entire mark list as a JSON array. This example cuts a gap through a line on a 120 × 96 working image.

```json
[
  {"kind":"edge","points_px":[[20,48],[100,48]],"radius_px":2},
  {"kind":"keep_open","points_px":[[60,18],[60,74]],"radius_px":3}
]
```

```sh
report=spatial/interpretation.json
bluedraft spatial inspect "$report" --image refs/front.png
bluedraft spatial mark "$report" --revision "$(jq -r .revision "$report")" \
  --image refs/front.png --marks-file marks.json
```

The CLI checks the working image digest and the revision before replacing marks. Use `image_size` from the report. Coordinates are in pixels from the upper left. The review supports up to 64 marks and up to 32 vertices each.

| Mark | Input and effect |
| --- | --- |
| `edge` | Polyline with optional `radius_px`. Sweep straight runs through the vertices. |
| `lattice` | Polygon with optional `pitch_px`. Fill with inferred crossed strands. |
| `plate` | Three points. The first two locate one side. The third sets the opposite edge by signed distance. |
| `keep_open` | Polyline with optional `radius_px`. Keep the width clear, including the radius of crossing runs. |
| `unknown` | Polygon surrounding an occlusion. Omit the region while keeping the reason distinct from an observed gap. |

Cuts split runs and repeated strands. A plate spanning a protected region fails export verification. Draw separate plates in that case. The single-image draft preserves a front projection. Depth offsets, thickness and repetition are inferred. A width anchor applies to the horizontal extent of the positive control points. Without one, the span defaults to one model metre and stays relative.

### Generate and verify

For a depth bundle, omit the image marking commands. Run the following once the review is ready.

```sh
report=spatial/interpretation.json
bluedraft spatial emit-layout "$report" --out draft.bp.toml > mapping.json
bluedraft build draft.bp.toml --native-only --strict --skip-dfm --json
bluedraft spatial verify "$report" --spec draft.bp.toml --glb draft_animated.glb
bluedraft project pack draft.bp.toml --out draft.bdproject
```

`emit-layout` solves the native layout and creates a new file. It refuses to overwrite existing work. The mapping links each solid to a mark or a measured patch. The generated `[layout].spatial_revision` binds the draft to the evidence and decisions. After changing either, emit a fresh file and review any edits you want to carry forward. In MCP, use `spatial_mark` and `spatial_emit_layout` after `spatial_decide`.

The build checks the final assembled GLB even on a geometry cache hit. See `verify_spatial.json`. Still checks sample each run and plate for support. They test projected triangles against protected regions. For registered depth, the verifier samples a 3 × 3 grid on each surface and an 11 × 11 grid across each opening and unknown patch. Sparse probes can miss narrow defects. Use reference views as a separate visual check. The example skips manufacturing checks for a visual study.

For an independent view, add `--held-out refs/check.json` to `spatial verify`. Use different registered frames in the same coordinate system. Exact sample reuse is rejected. The fraction within 20 mm counts all valid sensor returns, including missed rays in the denominator. Mean absolute error covers rays with a mesh hit. The `passed` flag covers structural checks. Evaluate held-out errors separately against the accuracy needed for the project.

## Use the review in a build

```sh
bluedraft plan --spec root.bp.toml
bluedraft build root.bp.toml --preflight --native-only --strict --json
```

Both commands discover `spatial/interpretation.json` beside the root blueprint. For a separate working directory, pass `--interpretation path/to/interpretation.json` to both commands and to the real build. Existing projects without review files retain their workflow. In MCP use `interpret` with `input` and `out`, then `spatial_decide`, `plan_missing`, `preflight` and `build`.

- A capture-only plan answers whether an as-seen draft can begin. Supplying a spec or traced profiles retains their independent missing-view checks.
- Preflight and build block incomplete, stale and unresolved reviews. Only a matching root `W` can use `MEASURED` from a width anchor. Depth samples alone do not identify named dimensions. Keep inferred values labeled `INFERRED`. Older image profiles without explicit anchor flags are treated as relative.
- Match region IDs exactly to part IDs, layout solids or layer names. Regions with no sampled surface support remain unknown. Omit them or use a part with `detail_level = "proxy"`. The check uses identifiers and cannot detect a renamed part or a hidden detail inside arbitrary mesh data.
- Preflight flags unverified joints and retained damage for visual inspection. Compare the actual shape, discontinuities and deformation with the capture. A successful build does not certify a visual match.

## Reconstruct photos and handheld video locally

Keep source photographs, recorded clips and outputs in a private workspace. Check `bluedraft interpret` and `bluedraft plan` for coverage and missing measurements before treating a result as a design. These commands make editable visual drafts with relative scale by default.

```sh
bluedraft spatial photo front.jpg --out object
bluedraft spatial photo front.jpg --side profile.jpg --out object-two-views
bluedraft spatial photo detail.jpg --room wide.jpg --out placed
bluedraft spatial photo --room wide.jpg --out room
bluedraft spatial reconstruct-video walk.mp4 --out survey
bluedraft solve survey/scene.bp.toml --strict
```

The object mesh closes the visible silhouette. It projects the front image and estimates the hidden rear. For a side image, move to the object's right with the front pointing left in the photo. Keep the camera level and include the full height. A registered profile constrains both depth endpoints per row. A failed match retains the front-only mesh and records the reason in `object.fit`. `--focus x,y` selects a subject and `--place x,y` places it manually. Coordinates are fractions measured from the upper left of the oriented image. If the best match is weak or two locations are plausible, the subject stays separate. Inspect `photo.json` for the proposed rectangle, score, competing match margin and acceptance. A manual placement leaves the background intact. With a confident automatic match, nearby colors fill the occluded area. Give an actual known object width with `--width-mm`. A width anchors the object but cannot validate distances across the room. Change `--thickness` to explore depth. Use fresh output paths for each version.

**Photo evidence.** A usable source alpha channel takes precedence over color segmentation. A tap can select one disconnected subject. Use the `object.fit` fields in `photo.json` to distinguish the source (`segmentation`), registration result (`profile`) and constraints on the hidden axis (`depth_support`). A front view can leave a plate and a deep box indistinguishable. The relative thickness proposals under `hypotheses` are candidates, not a statistical confidence interval. The compact Rust shape prior uses generated geometric solids. Its output is an estimate even with high ensemble agreement. A right-side view takes precedence over that estimate. The output GLB stores separate front, inferred rear and optional right-side UV regions, bounded illumination correction and an estimated dielectric roughness map. Unknown backs and occlusions need more evidence for faithful details.

Build Companion's optional browser module with `cargo build --release --target wasm32-unknown-unknown -p bluedraft-spatial --example capture_preview`. It passes oriented RGBA images up to 448 pixels to the same Rust solver at lower grid resolution. The native path adds optional local depth and full material maps. Reproduce the synthetic training run with `cargo test --release -p bluedraft-spatial reproduce_prior_training -- --ignored --nocapture`. The trainer does not run during inference.

**Relative depth.** Optional local `--room-depth` and `--object-depth` files start with two little-endian u32 values for width and height followed by row-major finite little-endian f32 inverse depths. The field must have the same orientation and approximately the same aspect ratio as the source. Without a field a room stays a flat placement reference. With a field the mesh covers visible surfaces only. The camera is at the origin looking down negative Z, with positive Y up. The field of view is recorded in `photo.json`. A still cannot recover hidden rooms or confirm mechanisms.

**Handheld video.** The video command uses local FFmpeg decoding, feature tracks, triangulation, bundle adjustment and stereo matching. Move sideways while keeping neighboring views overlapping. An in-place pan alone cannot establish scale or depth. The default camera prior is 64 degrees along the longest axis. Use `--fov-deg` if known. The solver samples 12 Hz up to 360 frames, so reduce `--fps` for longer clips. `video.json` records camera intrinsics, poses, pose sources, points, bounded plane candidates and tracking warnings. Camera-Z PNGs store relative distance times 1000 with zero unknown. The optional `scene.bp.toml` is an editable slab study. Its model units are arbitrary until calibrated. Inspect gaps, repeated planes and estimated poses before reusing it.

```sh
bluedraft spatial photo --room survey/keyframes/kf_0000.png --room-depth fields/kf_0000.dpt \
  --sparse-depth survey/depth/kf_0000.png --fov 64 --out aligned-view
bluedraft spatial fuse-depth survey/video.json --fields fields --out fused.json
```

Choose an index with both RGB and sparse depth. The first command fits relative inverse depth using that frame's nonzero stereo samples. A rejected fit keeps its own relative scale and omits `alignment`. The second accepts selected `kf_XXXX.dpt` files. Additional points require depth and photometric agreement from different supported poses. Results carry `inferred_multiview` provenance and never replace the triangulated survey. A low fit residual is an internal consistency check only. Companion can supply the depth fields from a locally installed model.

### Rigid objects from video

In Companion choose **Capture → Object video**. Use a moving camera around a
stationary object or a rotating object with the camera fixed. Keep the whole
subject visible, leave contrast at the borders and include different elevations.
Mark the subject on the first frame if necessary. An arc with little parallax
may be rejected. Geometry and texture use local Rust code with FFmpeg decode.
No API, depth weights, accelerator or Python interpreter is needed to build the
mesh. The interactive Companion stage uses WebGPU.

```sh
bluedraft spatial reconstruct-video sample.mp4 --object --out new-object
bluedraft spatial reconstruct-video second.mp4 --object --object-seed 0.46,0.58 --out second-object
```

Use a fresh directory. The optional seed is normalized x,y from the upper left
of the upright first frame. Inspect `video.json.object.status` or the command's
JSON response. `rejected` is an expected capture result with a reason and a
next-view suggestion. A command failure is different. Success produces
`object.glb` with a foreground-only atlas in relative units. The existing
walkthrough command without `--object` still produces the room survey.

Keyframes used for a measured baseline must pass the pose checks. Fallback
and interpolated poses only support playback. Turntable motion is checked
against the stationary background. Points on the moving foreground alone
constrain the axis. Resolved measurements from another component use a
similarity fit and joint refinement. If a single gap fails the rotation
test, one bounded retry uses additional real tracks between keyframes.
A shared lens update must reduce error on the same observations outside
the keyframe fit across the arc. An explicit field of view stays locked. Up to fourteen sharp, separated views
contribute to the object surface. A bounded local stereo pass tests texture,
parallax and cross-camera agreement. A coarse grid skips empty bricks.
The fused field represents multiple disjoint depth intervals and can carve
an interior where depth exists. Unknown backs are provisional closures.
A clean silhouette does not verify a hollow interior, true scale or material.

A short but sufficiently wide arc can use extra registered views at closer
intervals. Stereo sweeps inverse depth, propagates nearby surfaces as
candidates and checks local texture and at least two other camera samples
at each accepted pixel. Two depth maps must support a cut into a tracked
silhouette. Repeated patterns and reflections can still agree incorrectly.
Depth coverage uses the entire closed surface, including unseen regions,
as its denominator. It measures support and cannot establish accuracy.

After selecting the views, Capture can use tracked foreground and background
motion from neighboring frames to repair broken boundaries. A provisional
visual hull can then suggest additions and removals. Each view gets votes
only from other cameras. Local color and contour checks can reject an edit.
On calibrated orbits, geometric feedback usually replaces temporal warping.
When at least half of the views show grouped, low-contrast boundary cuts,
a bounded second pass tests local extensions against frozen first-pass
masks and colours. These votes cannot supply a depth measurement. Several views
with unexplained foreground can limit the effect of one missing silhouette.
Strong, stable shapes can skip both passes. Fusion, the texture atlas and
retained evidence use the resulting masks. The camera solution stays fixed.

If an unmarked capture repeatedly includes a cluttered border, automatic
localization can try a stable color region, a separate interior, a continuous
dividing edge or a connected group of tracked landmarks. The new subject
must fit the measured views and still have a usable camera arc. Similar items,
reflections and nearby supports can confuse these checks. Use the first-frame
mark to disable automatic re-localization, and inspect the returned mesh.

On unmarked camera orbits, two additional subject proposals are available.
`paired_contours` tests an elongated outline against the camera poses. It
compares the upright and tilted axes, tracks opposing edges and both ends,
and declines when repeated open gaps contradict a solid outline. A wider
closed span across cameras can weaken the score of a narrow internal edge.
It cannot extend the object without image evidence. When a
consistent background separates well from the current mask, the solver
checks that an internal marking has not replaced the outer edge. It retains the earlier group when the new outline would
cut away a substantial connected span with an equally clear outer edge
in multiple views. The rings
project an estimated mask. They supply no depth measurements.
`separate_surfaces` checks for a pair of nearby compact regions with similar
appearance. Both centres must agree across cameras. Narrow, attached ridges
can extend below them if other cameras support the extension. For either
proposal, the recovered outline sets the bounds because the initial landmark
cloud can cover just one patch. Stereo and visibility checks still apply.

If the subject has not been reselected, `object.refinement.removal` records
an accepted background cut. `support_plane` checks for a plane below the
object, verifies it outside the masks and protects elevated features.
`border_attachment` requires repeated contact at a common edge, a distinct
appearance and an image boundary. The two cuts are alternatives. The solver
keeps the earlier masks if any proposed view fails validation. A convincing
outline can still omit thin connectors or include a neighbouring object.
Check the samples and orbit the mesh before accepting an isolation.

In `video.json`, `object.refinement.temporal_pixels` counts changes during
the temporal pass. `changed_views`, `added_pixels` and `removed_pixels` compare
the subsequent pass with its input. `localized` and optional `localization`
identify a subject change. `projected_views` counts provisional hull
projections. These counters describe work. `check_iou` measures agreement
with additional automatic silhouettes, which may include the same clutter.
Use independently traced masks and separate camera views for quality claims.
`object.timing.temporal_us` and `feedback_us` report elapsed microseconds.
The [offline training experiment](scripts/decisions/CURRICULUM.md) runs
separately from Capture. No model calls or training artifacts enter this path.

On short arcs a front bound interpolates between compatible stereo samples
from at least three cameras. A supported radial outline can constrain the
exterior. Any fitted recess is an inference. Inspect `radial_exterior` and
`inferred_recess` separately. Low-frequency colour corrections between
overlapping views keep fine detail from the assigned frame. Capture can
show the current coverage and animate the camera to `suggested_direction`
when available. This is a suggestion for another observation. No new
evidence is created by rotating the viewer.

Neighbouring triangles prefer a common source photograph when their
visibility, projected detail and colour support it. Interior pixels are
preferred near uncertain mask edges. When overlapping photographs disagree
on colour, each face favours the best local projection more strongly.
The atlas records one source per
triangle. Inspect lettering on curved surfaces and thin parts at oblique
angles, particularly when neighbouring faces use different sources.

The object reader overlaps decoding and pyramid construction with tracking.
For elapsed time use `object.timing.decode_tracking_us`. The individual
`decode_us` and `tracking_us` measurements overlap. The entire command
also includes pose recovery, masks, geometry, texturing and output.
`BLUEDRAFT_VIDEO_WORKERS=4` caps parallel workers per participating stage.
It does not simulate a four-core laptop or bound total process threads.

The optional evidence directory is local to the scan. Do not share it as a
public model. `observations/index.json` maps the selected frames to camera
projection, crop, pose status and revision, exposure and sharpness, and
hashes. The coordinates refer to the upright decoded raster. The crop is
[x,y,width,height]. The optional camera depth PNG uses forward axial
relative units with zero for unknown. Multiply stored values by the listed
`depth_per_unit`. `--no-depth` and `--no-keyframe-rgb` suppress those files
without disabling internal matching. The mask is retained. A new image crop
is never a new independent view. Scope frame IDs by capture and revision.
For material review keep the upright source and an interior mask of one
surface. Geometry can create convincing detail on a blank finish. Compare
against a neutral render. If the region lacks pixels, request a closer view
instead of upsampling it or including another surface.

`observations/faces.bin` stores seven bytes per GLB triangle in order.
Three little-endian u16 fields give visibility, depth agreement and depth
conflict. Bit k indexes frame k in the evidence list. The final byte is the
chosen colour source or 255 for no source. Colour visibility alone does not
verify geometry. Match both mesh and sidecar hashes before reuse. Discard
derived patches when their pose, mask or mesh revision changes. A complete
object GLB includes projected colour samples and neutral unobserved regions.
Occlusion, motion blur, reflective surfaces, short arcs and unreliable masks
can still create spurious or missing surfaces. The model is a preview.

See the [offline evaluation tools](scripts/decisions/README.md) for
reproducible diagnostic and prior-training experiments. Cloud evaluation is
an optional development step with synthetic inputs only.

### Evaluate a video locally

Build the optional Rust example and choose two nonadjacent interior indices
in the upright 12 fps stream. Both must be unique images. In this example
the recording must contain at least 74 decoded frames. Use fresh paths.

```sh
cargo build --release -p bluedraft-engine --example capture_eval
target/release/examples/capture_eval split orbit.mov fixture 24 72
bluedraft spatial reconstruct-video fixture/train.mkv --object --fps 12 --max-dim 480 --out scan
```

Trace the target on the two saved source PNGs independently of any capture
output. Save matching single-channel masks as `fixture/mask_0024.png` and
`fixture/mask_0072.png`, with the foreground white. Keep the source scale.

```sh
target/release/examples/capture_eval held fixture scan preview
```

The split removes both frames before tracking. The scorer checks the mesh
digest and selected RGB frame hashes, then rasterizes the exported GLB at
poses interpolated between neighbouring frames. Inspect `direct_neighbors`
for pose fallbacks. Use `full` only with a capture from the original clip.
It measures reconstruction of observed frames. Neither score represents a
new camera trajectory or known 3D depth. Compare the traced silhouette,
RGB error on common pixels, and foreground error charging 255 for omissions
together. Missing surface cannot improve the latter by shrinking overlap.
For speed, time the original clip through file output separately.

## Capture inputs

Stills can be PNG, JPEG or WebP. Working resolution is at most 1024 pixels on the long side. On a reliable silhouette, the analyzer checks asymmetry, connected components, cuts, slots and notches. On cluttered stills it records straight edge candidates for review. Thin details can disappear during downsampling. Use a tighter crop or add a mark when a gap matters.

Video uses local FFmpeg for MP4, M4V, MOV, MKV or WebM. The decoder streams grayscale frames at 2 Hz with a maximum long side of 480 pixels, up to 1,200 samples. Time starts at the first decoded frame. Keyframes are indices into the sample list. `keyframe_ms` gives available times. `review_ranges` lists inclusive sample intervals of repeated views or low detail. These heuristics can also flag a plain surface or a stationary camera. Revisit a flagged interval if it contains a unique view. Keep common edges visible from adjacent viewpoints.

RGB alone supports visual review and relative proportions. This version does not solve camera motion, identify objects or recover a metric floor plan from an ordinary phone clip.

### Capture bundle

Use relative paths within the manifest directory. A bundle has 1–1,200 frames with optional increasing timestamps in milliseconds. Each frame can contain RGB alone. For a depth sample, provide all three fields `depth`, `intrinsics` and `camera_to_world`.

```json
{
  "frames": [{
    "rgb": "frames/000.png",
    "time_ms": 0,
    "depth": "depth/000.png",
    "intrinsics": [525, 525, 319.5, 239.5],
    "camera_to_world": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
  }],
  "regions": [{"id":"recess","min_m":[0,0,2],"max_m":[0.5,0.5,2.4]}]
}
```

Use a single-channel u16 PNG for axial depth in millimetres. Zero represents missing depth. Intrinsics are `[fx, fy, cx, cy]` in depth pixels. The rigid transform uses row-major rows with translation in metres in the last column. Camera coordinates have X right, Y down and Z forward. Region bounds are world-space metres.

`regions` is optional. Use gravity-aligned world coordinates with Y vertical. Rust samples calibrated rays, deduplicates repeated depth observations, and checks a bounded history for conflicts on revisits. Motion, pose error and reflective materials can all create contradictions. A single depth return supplies units without enough evidence for a surface.

Each fitted plane satisfies `normal · point_m = offset_m`. Its error describes inliers only. On horizontal and vertical planes, including oblique walls, an adaptive grid separates surface returns from rays that continued through the plane and cells lacking evidence. The report contains bounded rectangular `patches`, `openings` and `unknown` areas. Only supported patches become geometry. Neither a gap in coverage nor a through-ray identifies a particular object or room. The survey does not estimate a hidden room's extent.

Companion shows this evidence in plan view. Green marks a supported opening. Amber dashes indicate missing coverage. The layout gives each observed patch a separate editable solid with an inferred `skin` of 12 mm. When all views are on one side, thickness extends behind the observed face. Patches viewed from both sides get a centred skin. Sloped roofs, curved surfaces and hidden volumes need other evidence or manual geometry.

## Persistence and privacy

Keep `observations.json`, `decisions.json` and `interpretation.json` together. They contain sample statistics and digests, evidence-linked choices, and the derived review respectively. Treat reports as private because they can contain dimensions, timestamps and spatial information. No source paths, frames or audio are embedded. A digest links decisions to sampled evidence. It does not authenticate the capture or re-read the original media on every build.

`spatial inspect` verifies the saved review without editing it. `spatial replay` regenerates the derived file from the saved observations and valid decisions, for example after a local edit to the answers map. Changed captures require a new directory.

For a bound layout, `project pack` includes all three review files. Archive checks replay them against the declared revision. Reference media require explicit inclusion with `--include`. For a blueprint without a spatial binding, include review files explicitly if you want to share them.

The optional Rust `DecisionProvider` interface only describes future requests and proposals. It has no network transport, credentials, automatic acceptance path or external model dependency.

## Spatial 2.0 additions

- **Multi-room RGB-D surveys (`depth`):** Plane fitting scales up to 64 planes with spatial-neighborhood RANSAC and dual-band curvature rejection so cylindrical/non-planar objects are preserved rather than fragmented into wall slivers. Each supported patch samples a shadow/highlight-rejected median `color_rgb` mapped into calibrated `[layout]` finishes, while residual non-planar clusters are reported in `depth.objects` and emitted as explicit `:proxy_obj*` L1 proxies strictly disjoint from observed `openings` and `unknown` patches.
- **General unmarked still proposer (`general_shape_v1`):** When an unmarked still has a solid filled silhouette (`raw_fill >= 0.30`) without a repeating crossing lattice, `spatial propose` automatically decomposes it into a `rounded_enclosure`, `revolved_profile`, or `layered_silhouette` with sampled palette colors, horizontal two-tone shell splits (`:body` + `:upper_cap` native `profile` extrusions), hole-filled circular/rectangular surface features, bounded `yes`/`no`/`unknown` choices, and an editable parametric `[layout]` blueprint. Passing an optional side orthographic still (`--side refs/side.png`, or `side_image` in MCP, plus `--side-facing left|right` / `side_facing` matching whether the subject front faces image left [`OrthoView::Right`, default] or image right [`OrthoView::Left`]) initializes `depth_ratio` from the height-normalized side silhouette (kept `INFERRED` and editable) and carves stepped dual-view visual hulls (`front ∩ side`) with per-tier Z-offsets. Thin hollow wireframes and cluttered borders remain unresolved.
- **Zero-LLM parametric auto-fitter (`bluedraft fit-vars`):** Tunes editable scalar `[vars]` (preserving `MEASURED` anchors and spatial support verification) against one or more orthographic reference images or 3D meshes (`--ref front=... --ref side=...`) directly in Rust via parallel coordinate search + Nelder-Mead simplex, emitting before/after Red/Blue edge-diff overlays and optionally committing improved values with `--commit`.
- **Composite MCP tools (`bluedraft-mcp`):** `spatial_triage` runs `interpret` + automatic `spatial_propose` + `plan_missing` in one call; `spatial_commit` atomically applies batch claim decisions, proposal answers, `emit_layout`, and optional `native_only` preflight in one call; `fit_vars` exposes the zero-LLM parametric fitter directly to agents.
