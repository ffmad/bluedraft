// Offline only. This module has no credentials or model client.
import { readFileSync, writeFileSync, mkdirSync, lstatSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { strict as assert } from 'node:assert';

const sha = (x) => createHash('sha256').update(x).digest('hex');
const id = (x) => sha(JSON.stringify(x));
const hex = /^[a-f0-9]{64}$/;
const read = (file) => JSON.parse(readFileSync(file, 'utf8'));
export const labels = ['complete', 'missing', 'extra', 'gap', 'uncertain'];
const packVersion = 'bluedraft.cutout-review.v1';

function regular(file, max) {
  const s = lstatSync(file);
  assert(
    s.isFile() && s.size > 0 && s.size <= max,
    'Expected a regular local file within the size limit',
  );
  return readFileSync(file);
}
// Nodes never follow paths supplied by a capture except normalized, generated
// PNG basenames under observations/. The browser verifies decoded sample
// digests before showing a frame or enabling labels.
function scan(path) {
  const dir = join(path, 'observations');
  assert(lstatSync(dir).isDirectory());
  const bytes = regular(join(dir, 'index.json'), 1 << 20);
  const index = JSON.parse(bytes);
  assert.equal(index.schema, 'bluedraft.observations.v1');
  assert(hex.test(index.revision) && hex.test(index.glb_sha256));
  assert.equal(
    sha(regular(join(path, 'object.glb'), 128 << 20)),
    index.glb_sha256,
    'Stale model',
  );
  assert.equal(
    sha(regular(join(dir, 'faces.bin'), 32 << 20)),
    index.faces.sha256,
    'Stale visibility',
  );
  assert(index.frames.length >= 1 && index.frames.length <= 16);
  const ordered = [...index.frames].sort((a, b) => a.frame_index - b.frame_index);
  const capture = id(ordered.map((f) => [f.frame_index, f.rgb8_sha256]));
  const receipt = sha(bytes);
  const seen = new Set();
  const frames = ordered.map((f) => {
    assert(f.pose_status === 'direct' || f.pose_status === 'recovered', 'Playback-only pose');
    assert(
      f.sample_grid === 'upright_decoded' &&
        Number.isSafeInteger(f.frame_index) &&
        f.frame_index >= 0 &&
        f.sample_id === 'frame-' + f.frame_index &&
        !seen.has(f.sample_id),
    );
    seen.add(f.sample_id);
    assert(
      Number.isSafeInteger(f.time_ms) &&
        f.time_ms >= 0 &&
        Number.isFinite(f.mask_review_score) &&
        f.mask_review_score >= 0,
    );
    assert(
      f.size.length === 2 && f.size.every((n) => Number.isInteger(n) && n > 0 && n <= 4096),
    );
    assert(
      [f.source_sha256, f.mask8_sha256, f.pose_revision, f.rgb8_sha256].every(
        (v) => typeof v === 'string' && hex.test(v),
      ),
      'Need retained source frames. Reconstruct again with RGB retention.',
    );
    assert(/^source_[0-9]+\.png$/.test(f.rgb_file) && /^mask_[0-9]+\.png$/.test(f.mask_file));
    const mask = regular(join(dir, f.mask_file), 4 << 20);
    const maskHash = sha(mask);
    const key = id([
      receipt,
      capture,
      index.revision,
      f.sample_id,
      f.pose_revision,
      f.source_sha256,
      f.mask8_sha256,
      maskHash,
    ]);
    return {
      key,
      receipt,
      capture,
      revision: index.revision,
      sample: f.sample_id,
      pose: f.pose_revision,
      source: f.source_sha256,
      rgb: f.rgb8_sha256,
      mask: f.mask8_sha256,
      time: f.time_ms,
      size: f.size,
      local: f.mask_review_score,
      load() {
        const image = regular(join(dir, f.rgb_file), 8 << 20);
        assert.equal(sha(image), f.source_sha256, 'Changed frame');
        return { image: image.toString('base64'), matte: mask.toString('base64') };
      },
    };
  });
  return { capture, frames };
}

export function selection(scans, limit) {
  assert(Number.isInteger(limit) && limit >= 1 && limit <= 160);
  // Round-robin distinct scans. Hash order is fixed before seeing local
  // scores, human judgments or model predictions. Context is never a vote.
  const unique = new Set(),
    groups = [],
    picked = [],
    indexed = new Map();
  for (const scan of scans) {
    if (unique.has(scan.capture)) continue;
    unique.add(scan.capture);
    const frames = scan.frames;
    const byTime = frames.map((s, i) => ({
      s,
      context: frames.slice(Math.max(i - 1, 0), i + 2),
    }));
    groups.push({
      key: scan.capture,
      rows: byTime.sort((a, b) => a.s.key.localeCompare(b.s.key)),
    });
  }
  const raw = new Set();
  groups.sort((a, b) => a.key.localeCompare(b.key));
  for (let j = 0; groups.some((g) => g.rows.length > j); j++)
    for (const group of groups) {
      const row = group.rows[j];
      if (!row || raw.has(row.s.rgb) || picked.length >= limit) continue;
      raw.add(row.s.rgb);
      for (const frame of row.context) indexed.set(frame.key, frame);
      picked.push({ key: row.s.key, context: row.context.map((f) => f.key) });
    }
  assert(picked.length, 'No unique observations');
  return {
    items: picked,
    indexed,
    version: packVersion,
    revision: id([packVersion, picked]),
  };
}

export function score(plan, answers) {
  assert(
    answers.version === plan.version && answers.revision === plan.revision,
    'Different panel or stale evidence',
  );
  const values = new Map();
  for (const [key, label] of answers.votes) {
    assert(!values.has(key) && labels.includes(label), 'Duplicate or unknown vote');
    values.set(key, label);
  }
  assert.equal(values.size, plan.items.length, 'Review unfinished');
  const r = { tp: 0, tn: 0, fp: 0, fn: 0, uncertain: 0 },
    clusters = new Set();
  const rows = plan.items.map(({ key }) => {
    const label = values.get(key);
    assert(label, 'Unrecognized sample');
    const { capture, revision, sample, pose, local } = plan.indexed.get(key);
    clusters.add(capture);
    const flag = local >= 1;
    const outcome =
      label === 'uncertain'
        ? 'uncertain'
        : label === 'complete'
          ? flag
            ? 'fp'
            : 'tn'
          : flag
            ? 'tp'
            : 'fn';
    r[outcome]++;
    return { key, capture, revision, sample, pose, local, label, outcome };
  });
  const den = 2 * r.tp + r.fp + r.fn;
  return {
    revision: plan.revision,
    groups: clusters.size,
    counts: r,
    f1: den ? (2 * r.tp) / den : null,
    false_positive_rate: r.fp + r.tn ? r.fp / (r.fp + r.tn) : null,
    rows,
  };
}

function main() {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      out: { type: 'string' },
      count: { type: 'string', default: '40' },
      score: { type: 'string' },
    },
  });
  assert(
    values.out && positionals.length > 0 && positionals.length <= 64,
    'Use --out NEW_DIR [--count 40] [--score votes.json] SCAN_DIR ...',
  );
  const plan = selection(positionals.map(scan), Number(values.count));
  const output = resolve(values.out);
  if (values.score) {
    const result = score(plan, read(values.score));
    mkdirSync(output, { mode: 0o700 });
    writeFileSync(join(output, 'score.json'), JSON.stringify(result, null, 2) + '\n', {
      mode: 0o600,
      flag: 'wx',
    });
    console.log(
      JSON.stringify({ path: output, counts: result.counts, groups: result.groups }),
    );
    return;
  }
  // Leave filesystem paths, solver ranks and object names out of the review.
  let size = 0;
  const frames = Object.fromEntries(
    [...plan.indexed].map(([key, s]) => {
      const media = s.load();
      size += media.image.length + media.matte.length;
      assert(size <= 96 * 1024 * 1024, 'Use a smaller panel');
      return [key, { time: s.time, rgb: s.rgb, mask: s.mask, size: s.size, ...media }];
    }),
  );
  const { version, revision, items } = plan;
  const data = JSON.stringify({ version, revision, labels, items, frames }).replaceAll(
    '<',
    '\\u003c',
  );
  const html = readFileSync(new URL('sequence.html', import.meta.url), 'utf8').replace(
    '/* DATA */null',
    () => data,
  );
  mkdirSync(output, { mode: 0o700 });
  writeFileSync(join(output, 'index.html'), html, { mode: 0o600, flag: 'wx' });
  console.log(
    JSON.stringify({
      path: output,
      revision,
      items: items.length,
      context_included: Object.keys(frames).length,
      private: true,
    }),
  );
}
if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
