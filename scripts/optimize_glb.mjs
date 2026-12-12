#!/usr/bin/env node
/**
 * BlueDraft animation-safe, UV-preserving glTF/GLB LOD & Meshopt optimizer.
 * Preserves all node names, animation channels, hierarchies, PBR materials, and embedded textures.
 *
 * Usage:
 *   node optimize_glb.mjs --in <input.glb> --out <output.glb> [--simplify <0..1>] [--error <0.008>] [--meshopt] [--min-tris 120]
 */
import { NodeIO } from "@gltf-transform/core";
import { ALL_EXTENSIONS } from "@gltf-transform/extensions";
import { dedup, meshopt, prune, quantize, simplifyPrimitive, weld } from "@gltf-transform/functions";
import { MeshoptDecoder, MeshoptEncoder, MeshoptSimplifier } from "meshoptimizer";

function argVal(args, flag, fallback = null) {
  const i = args.indexOf(flag);
  return i >= 0 && args[i + 1] ? args[i + 1] : fallback;
}

const args = process.argv.slice(2);
const inPath = argVal(args, "--in");
const outPath = argVal(args, "--out");
const ratioRaw = argVal(args, "--simplify");
const ratio = ratioRaw != null ? Number(ratioRaw) : null;
const error = Number(argVal(args, "--error", "0.008"));
const minTris = Number(argVal(args, "--min-tris", "120"));
const useMeshopt = args.includes("--meshopt");

if (!inPath || !outPath) {
  console.error("Usage: optimize_glb.mjs --in <in.glb> --out <out.glb> [--simplify 0.5] [--error 0.008] [--meshopt]");
  process.exit(2);
}

await MeshoptDecoder.ready;
await MeshoptEncoder.ready;
await MeshoptSimplifier.ready;

const io = new NodeIO()
  .registerExtensions(ALL_EXTENSIONS)
  .registerDependencies({
    "meshopt.decoder": MeshoptDecoder,
    "meshopt.encoder": MeshoptEncoder,
  });

const doc = await io.read(inPath);

function countTris(document) {
  let total = 0;
  for (const mesh of document.getRoot().listMeshes()) {
    for (const prim of mesh.listPrimitives()) {
      const idx = prim.getIndices();
      if (idx) total += Math.floor(idx.getCount() / 3);
      else {
        const pos = prim.getAttribute("POSITION");
        if (pos) total += Math.floor(pos.getCount() / 3);
      }
    }
  }
  return total;
}

const trisBefore = countTris(doc);

await doc.transform(dedup(), weld({ overwrite: false }));

if (ratio !== null && Number.isFinite(ratio) && ratio > 0 && ratio < 1) {
  for (const mesh of doc.getRoot().listMeshes()) {
    for (const prim of mesh.listPrimitives()) {
      const idx = prim.getIndices();
      const pos = prim.getAttribute("POSITION");
      const tris = idx ? Math.floor(idx.getCount() / 3) : pos ? Math.floor(pos.getCount() / 3) : 0;
      if (tris < minTris) continue;
      simplifyPrimitive(prim, {
        simplifier: MeshoptSimplifier,
        ratio,
        error,
        lockBorder: true,
      });
    }
  }
}

await doc.transform(prune());

if (useMeshopt) {
  await doc.transform(
    quantize({
      quantizePosition: 14,
      quantizeNormal: 10,
      quantizeTexcoord: 12,
    }),
    meshopt({ encoder: MeshoptEncoder, level: "medium" })
  );
}

await io.write(outPath, doc);
const trisAfter = countTris(doc);

console.log(
  JSON.stringify({
    ok: true,
    in: inPath,
    out: outPath,
    tris_before: trisBefore,
    tris_after: trisAfter,
    meshopt: useMeshopt,
    simplify_ratio: ratio,
  })
);
