# Sampling a BlueDraft animation for Jolteon

Use `sample` on the self-contained GLB produced by `bluedraft animate` or the animation stage of `bluedraft build`. A file containing only a static pose has no timeline to sample. For Jolteon, use the version with uncompressed geometry and embedded PNG or JPEG textures, before game compression.

## Pick a clip and time

```sh
bluedraft sample animated.glb --list
bluedraft sample animated.glb --clip seq_open --frame 12 --fps 24 --out half.glb
```

The list includes each clip’s exact name, zero-based index, duration in seconds and channel count. Replace `seq_open` with your clip name. Use `--index 0` for the first clip, including unnamed clips. With only one clip the selector is optional.

Frame zero starts at time zero. Frame 12 at 24 fps is equivalent to `--time 0.5`. Use fractional seconds for subframe samples. Each channel holds its first and last key outside its own time range. Sampling does not loop or accumulate transforms.

## Render directly or prepare a short batch

```sh
bluedraft sample animated.glb --clip seq_open --time 0.5 --out - |
  jolteon render - --format glb --mode fast --out half.png

bluedraft sample animated.glb --clip seq_open --frame 0 --fps 24 \
  --count 25 --out 'poses/{frame}.glb'
```

`--out -` sends a single binary GLB to stdout. The second command decodes the clip once and writes `000000.glb` through `000024.glb`, including the one-second endpoint. Existing files are protected. A batch uses a complete copy of the geometry and embedded images per frame.

For `jolteon eval-worker`, import each sampled GLB in the corresponding scene script. Keep the camera, lighting and object names in your existing render setup. Use a small batch or one temporary path per in-flight request and release the files once the worker finishes.

## Supported data

The sampler writes absolute local translation, rotation and scale on the original nodes, preserving parent pivots, meshes, materials, extras and images. It removes animation clips and discards BlueDraft’s trailing key buffers when safe. Other file layouts may retain unused accessors.

It supports packed GLB animation tracks with STEP, LINEAR and CUBICSPLINE interpolation. Linear rotations follow the shortest arc. Skins, morph-weight tracks, sparse animation accessors and external resources are unsupported.
