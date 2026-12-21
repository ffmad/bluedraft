#!/usr/bin/env node
/**
 * BlueDraft animation-safe, UV-preserving glTF/GLB LOD & Meshopt optimizer.
 * Preserves all node names, animation channels, hierarchies, PBR materials, and embedded textures.
 *
 * Usage:
 *   node optimize_glb.mjs --in <input.glb> --out <output.glb> [--simplify <0..1>] [--error <0.008>] [--meshopt] [--min-tris 120]
 */
import fs from "node:fs/promises";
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

// Read back final POSITION samples rather than formatting a separate f64
// bounding box. In bounds-only mode leave every byte after JSON untouched.
async function auditedGLB(data, repairOnly=false) {
  const bytes=Buffer.from(data);
  if (bytes.toString("ascii",0,4)!=="glTF" || bytes.readUInt32LE(4)!==2 ||
      bytes.readUInt32LE(8)!==bytes.length || bytes.toString("ascii",16,20)!=="JSON")
    throw Error("Expected one GLB 2.0 file.");
  const split=20+bytes.readUInt32LE(12);
  const json=JSON.parse(bytes.toString("utf8",20,split));
  if (json.buffers?.some(b=>b.uri) || json.images?.some(i=>i.uri&&!i.uri.startsWith("data:")))
    throw Error("Audit requires a self-contained GLB.");
  const positions=new Set();
  for (const mesh of json.meshes||[]) for (const p of mesh.primitives) {
    if(p.extensions?.KHR_draco_mesh_compression)throw Error("Decode Draco before position audit.");
    for(const attrs of [p.attributes,...(p.targets||[])])
      if(attrs.POSITION!==undefined)positions.add(attrs.POSITION);
  }
  if(!positions.size)throw Error("No POSITION data to verify.");
  const decoded=await io.readBinary(data);
  const accessors=decoded.getRoot().listAccessors();
  let corrections=0;
  for(const index of positions){
    const a=json.accessors[index], raw=accessors[index]?.getArray();
    if(!raw || a.type!=="VEC3" || a.count<=0 || raw.length!==3*a.count)
      throw Error("Missing POSITION samples.");
    const min=[Infinity,Infinity,Infinity], max=min.map(v=>-v);
    for(let i=0;i<raw.length;i++){
      const v=raw[i], k=i%3;
      if(!Number.isFinite(v))throw Error("Non-finite position.");
      min[k]=Math.min(min[k],v);
      max[k]=Math.max(max[k],v);
    }
    const asStored=a.componentType===5126?Math.fround:Number;
    if ([0,1,2].some(i=>asStored(a.min?.[i])!==min[i]||asStored(a.max?.[i])!==max[i])){
      if(!repairOnly)throw Error("POSITION bounds mismatch on serialized accessor "+index);
      Object.assign(a,{min,max});
      corrections++;
    }
  }
  if(!corrections)return {bytes,corrections};
  const body=Buffer.from(JSON.stringify(json));
  const pad=Buffer.alloc((4-body.length%4)%4,32);
  const out=Buffer.concat([bytes.subarray(0,20),body,pad,bytes.subarray(split)]);
  out.writeUInt32LE(out.length,8);
  out.writeUInt32LE(body.length+pad.length,12);
  await auditedGLB(out);
  return {bytes:out,corrections};
}

if(args.includes("--bounds-only")){
  if(useMeshopt || ratio!==null)throw Error("Bounds repair cannot simplify or recompress.");
  const {bytes,corrections}=await auditedGLB(await fs.readFile(inPath),true);
  await fs.writeFile(outPath,bytes,{flag:"wx"});
  console.log(JSON.stringify({ok:true,corrections,out:outPath}));
  process.exit(0);
}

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

if (/\.glb$/i.test(outPath)) {
  const {bytes}=await auditedGLB(await io.writeBinary(doc));
  await fs.writeFile(outPath,bytes);
} else {
  await io.write(outPath,doc);
}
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
