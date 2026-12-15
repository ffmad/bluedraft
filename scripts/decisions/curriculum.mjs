// Offline developer experiment. No model client, environment key or media loader.
import { createHash } from 'node:crypto';
import { strict as assert } from 'node:assert';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { assess } from './evaluate.mjs';

const sha = (x) => createHash('sha256').update(x).digest('hex');
const digest = (s) => typeof s === 'string' && /^[0-9a-f]{64}$/.test(s);
const unit = (x) => Number.isFinite(x) && x >= 0 && x <= 1;
const disagrees = ({ review, local }) => {
  const predicted = local >= 1;
  return review !== null && predicted !== (review >= 0.6);
};
const risk = (x) => Number.isFinite(x) && x >= 0;
const uncertain = 'uncertain',
  clean = 'complete';

// The first eight scene IDs are two views of four structures. Their
// interventions are alternatives for one observation, never independent clips.
// Selection sees the CPU diagnostics and optional model votes only.
export function choose(candidates, assisted) {
  const groups = Map.groupBy(candidates, (r) => r.group);
  const priority = (x) => {
    const near = 1 / (1 + Math.abs(x.local - 1));
    if (assisted && disagrees(x)) {
      return 1 + Math.abs(x.review - 0.6);
    }
    return near;
  };
  const queue = [];
  for (const group of groups.values()) {
    // One review per distinct source. Preserve the exact same quota per
    // subject and per viewpoint, including abstentions.
    const views = Map.groupBy(group, (r) => r.view);
    for (const rows of views.values()) {
      rows.sort(
        (a, b) => priority(b) - priority(a) || a.tie.localeCompare(b.tie),
      );
      queue.push(rows[0]);
    }
  }
  return queue;
}

function profile(rows, cutoff) {
  const counts = { tp: 0, fp: 0, fn: 0, tn: 0, uncertain: 0 };
  for (const { local, label } of rows) {
    const defect = local >= cutoff;
    if (label === uncertain) counts.uncertain++;
    else if (label === clean) counts[defect ? 'fp' : 'tn']++;
    else counts[defect ? 'tp' : 'fn']++;
  }
  const { tp, fp, tn, fn } = counts;
  return {
    ...counts,
    n: rows.length,
    f1: 2 * tp + fp + fn ? (2 * tp) / (2 * tp + fp + fn) : null,
    false_positive_rate: fp + tn ? fp / (fp + tn) : null,
  };
}

const cutoffs = Array.from({ length: 17 }, (_, i) => 2 ** ((i - 8) / 4)).sort(
  (a, b) => Math.abs(Math.log2(a)) - Math.abs(Math.log2(b)),
);

// Fit the local triage operating point. Never fit on the Gemini response,
// its classification, the automatic masks, or withheld subjects.
export function fit(labeled) {
  const base = profile(labeled, 1);
  if (!(base.tp + base.fn) || !(base.tn + base.fp))
    return { cutoff: 1, status: 'insufficient_label_support', fit: base };
  let best = { cutoff: 1, status: 'unchanged', fit: base };
  for (const cutoff of cutoffs) {
    const fit = profile(labeled, cutoff);
    if (fit.fp <= base.fp && fit.f1 > best.fit.f1)
      best = { cutoff, status: 'candidate', fit };
  }
  return best;
}

function readControls(audit) {
  assert(audit?.summary?.model === 'gemini-decision-1', 'Unexpected model');
  const temporal = audit.summary.version === 'bluedraft.temporal-controls.v1';
  assert(!audit.summary.version || temporal, 'Unsupported audit');
  const seen = new Set(),
    requests = new Set(),
    train = [],
    validation = [],
    automatic = [];
  const truth = (r) =>
    r.iou < 0.96 ? 'defect' : r.iou >= 0.99 ? clean : uncertain;
  for (const r of audit.cases) {
    assert(Number.isSafeInteger(r.scene) && r.scene >= 0 && r.scene < 12);
    assert((temporal ? [0, 1, 2, 4] : [0, 1, 2, 3, 4]).includes(r.kind));
    assert(
      r.id === 5 * r.scene + r.kind && !seen.has(r.id),
      'Duplicate or invalid case',
    );
    seen.add(r.id);
    assert(
      unit(r.iou) && risk(r.cpu_risk),
      'Need exact IoU and current local risk',
    );
    assert(
      [
        'stable_fraction',
        'flat_cut',
        'grouped_cut',
        'internal_backdrop',
        'darkened_backdrop',
      ].every((k) => risk(r.cpu?.[k])),
      'Need the full CPU features',
    );
    assert(r.cpu.stable_fraction <= 1);
    const expectedRisk = Math.max(
      r.cpu.flat_cut / 0.05,
      r.cpu.grouped_cut / 0.2,
      Math.fround(r.cpu.stable_fraction) < Math.fround(0.7)
        ? 0
        : (r.cpu.internal_backdrop + r.cpu.darkened_backdrop) / 0.035,
    );
    assert(
      Math.abs(r.cpu_risk - expectedRisk) <= 1e-5 * Math.max(1, expectedRisk),
      'Local score does not match expected CPU diagnostics',
    );
    const group = r.scene < 8 ? Math.floor(r.scene / 2) : r.scene - 4;
    if (r.scene >= 8) {
      // Ignore any historical votes on these subjects.
      (r.kind === 4 ? automatic : validation).push({
        group,
        local: r.cpu_risk,
        label: truth(r),
      });
    } else if (r.kind !== 4) {
      assert(
        digest(r.request) && (!temporal || r.request === r.planned),
        'Missing or stale review',
      );
      assert(!requests.has(r.request), 'Duplicate training request');
      requests.add(r.request);
      const vote = assess(r.answers, true);
      assert(
        unit(vote.review_risk) &&
          vote.review_risk === r.review_risk &&
          vote.ready === r.ready,
        'Inconsistent review',
      );
      train.push({
        id: r.id,
        view: r.scene,
        group,
        tie: sha(String(r.id)),
        local: r.cpu_risk,
        review: vote.ready ? vote.review_risk : null,
      });
    }
  }
  assert(
    train.length === (temporal ? 24 : 32) &&
      validation.length === (temporal ? 12 : 16),
    'Incomplete audit',
  );
  train.sort((a, b) => a.id - b.id);
  const labels = new Map(audit.cases.map((r) => [r.id, truth(r)]));
  return { temporal, train, validation, automatic, labels };
}

function byRecording(rows, cutoff) {
  return {
    ...profile(rows, cutoff),
    groups: [...Map.groupBy(rows, (r) => r.group)].map(([group, items]) => ({
      group,
      ...profile(items, cutoff),
    })),
  };
}

// Optional local-only evaluation. Reviewed real sequences can never be
// supplied to the synthetic renderer or to a model call.
export function external(panel, cutoff) {
  assert(digest(panel?.revision) && panel.rows.length > 0);
  const seen = new Set();
  const labels = [clean, 'missing', 'extra', 'gap', uncertain];
  const data = panel.rows.map(({ capture, key, label, local }) => {
    assert(
      digest(key) && digest(capture) && !seen.has(key),
      'Duplicate or invalid panel item',
    );
    seen.add(key);
    assert(
      labels.includes(label) && risk(local),
      'Invalid independent judgment or risk',
    );
    return { group: capture, local, label };
  });
  return { revision: panel.revision, ...byRecording(data, cutoff) };
}

export function run(audit, panel) {
  const { temporal, train, validation, automatic, labels } =
    readControls(audit);
  const arms = { unchanged: { cutoff: 1, status: 'baseline' } };
  for (const [key, assisted] of [
    ['local', false],
    ['assisted', true],
  ]) {
    const selected = choose(train, assisted).map(
      ({ id, view, group, local }) => ({
        id,
        view,
        group,
        local,
        label: labels.get(id),
      }),
    );
    arms[key] = { ...fit(selected), selected };
  }
  assert(arms.local.selected.length === arms.assisted.selected.length);
  // Fit both arms before scoring either against the external or test labels.
  for (const arm of Object.values(arms)) {
    arm.controls = byRecording(validation, arm.cutoff);
    if (automatic.length) arm.automatic = byRecording(automatic, arm.cutoff);
    if (panel) arm.independent = external(panel, arm.cutoff);
  }
  const score = (r) => (r.local >= 1 ? 'flagged' : 'unflagged');
  const queue = train.filter(disagrees).map((r) => ({
    id: r.id,
    group: r.group,
    label: labels.get(r.id),
    cpu: score(r),
    gemini: r.review >= 0.6 ? 'flagged' : 'unflagged',
  }));
  // Diagnostic only, after both models are frozen. Summarize shared misses
  // as well as disagreements. Regroup by the known intervention, never the
  // reviewer's guessed reason.
  const types = [
    'intact',
    'clipped',
    temporal ? 'distractor' : 'shadow',
    'filled',
  ];
  const diagnostics = {};
  for (const [kind, items] of Map.groupBy(train, (r) => r.id % 5)) {
    const rows = items.map((r) => ({ ...r, label: labels.get(r.id) }));
    const ready = rows.filter((r) => r.review !== null);
    diagnostics[types[kind]] = {
      local: profile(rows, 1),
      reviewer: profile(
        ready.map((r) => ({ ...r, local: r.review })),
        0.6,
      ),
      abstained: rows.length - ready.length,
      shared_misses: ready
        .filter((r) => r.label === 'defect' && r.review < 0.6 && r.local < 1)
        .map((r) => r.id),
    };
  }
  return {
    schema: 'bluedraft.cutout-curriculum.v1',
    fixture: temporal ? 'triplets' : 'static',
    policy: 'offline_diagnostic_only',
    train: {
      groups: 4,
      views: 8,
      available: train.length,
      reviewed_per_arm: arms.local.selected.length,
    },
    abstained: train.filter((r) => r.review === null).length,
    overlap: arms.assisted.selected.filter((r) =>
      arms.local.selected.some((x) => x.id === r.id),
    ).length,
    split: { select: [0, 1, 2, 3, 4, 5, 6, 7], evaluate: [8, 9, 10, 11] },
    arms,
    disagreements: queue,
    training_diagnostics: diagnostics,
  };
}

if (
  process.argv[1] &&
  resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
  const { values } = parseArgs({
    options: {
      audit: { type: 'string' },
      out: { type: 'string' },
      score: { type: 'string' },
    },
  });
  assert(
    values.audit && values.out,
    'Use --audit audit.json --out NEW_DIR [--score score.json]',
  );
  const start = performance.now();
  const source = readFileSync(values.audit);
  const panel = values.score && readFileSync(values.score);
  const report = run(JSON.parse(source), panel && JSON.parse(panel));
  const file = join(values.out, 'report.json');
  report.audit_sha256 = sha(source);
  if (panel) report.independent_sha256 = sha(panel);
  mkdirSync(values.out, { mode: 0o700 });
  writeFileSync(file, JSON.stringify(report, null, 2) + '\n', {
    flag: 'wx',
    mode: 0o600,
  });
  console.log(
    JSON.stringify({
      file,
      elapsed_ms: performance.now() - start,
      overlap: report.overlap,
      cutoffs: Object.values(report.arms).map((a) => a.cutoff),
    }),
  );
}
