import { readFileSync, mkdtempSync } from 'node:fs';
import { join } from 'node:path';
import { openClient, save, load, check, model } from './client.mjs';
import { main, cache, args, begin, dir, rust } from './session.mjs';

import { assess, summary as summarize, cpuReport } from './evaluate.mjs';
const binary = {
  visible: 'Is there a clearly visible main physical object in the source?',
  comparable:
    'Do the source and proposed cutout show the same main subject from the same viewpoint?',
  opening:
    'Is there a through-opening between portions of the object in the source through which background is visible?',
  slender: 'Does the source show thin or slender attached parts of the object?',
  floor_shadow:
    'Is there a shadow on the surface underneath or beside the source object?',
  highlight: 'Is a bright specular highlight visible on the object?',
  bleed:
    'Does the cutout include some of the floor or background as part of the foreground object?',
  shadow: 'Does the cutout keep a patch of the cast shadow on the floor?',
  clipped:
    'Does the cutout visibly chop off or lose part of the object that is present in the source?',
  stub: 'Are there missing or abruptly shortened thin parts in the cutout relative to the source?',
  bridge:
    'Does a retained patch of floor or background incorrectly connect separated parts in the cutout?',
  filled:
    'Does a through-opening in the object retain background pixels inside it instead of showing the replacement backdrop?',
};
const questions = Object.fromEntries(
  Object.entries(binary).map(([k, instructions]) => [
    k,
    { type: 'noul', instructions },
  ]),
);
questions.cause = {
  type: 'choice',
  instructions:
    'What is the primary problem of this foreground extraction, if any?',
  criteria: {
    complete: 'Subject appears complete and isolated',
    missing: 'Part of the subject is lost',
    external: 'Includes background outside the object',
    internal: 'Keeps background in a visible opening',
    ambiguous: 'Cannot tell or mixed issues',
  },
};
questions.quality = {
  type: 'score',
  instructions:
    'How useful is this cutout as a foreground mask for reconstruction?',
  criteria: [
    'Contains very substantial background or missing geometry',
    'Clear structural mistake with missing parts or background',
    'Mostly faithful, minor contour issues',
    'Clean and complete',
  ],
};
const prompt =
  'Inspect one object cutout for 3D reconstruction. Source is a photograph-like render. Cutout must keep only the entire object, including visible interior walls. Dark charcoal replaces all removed pixels including through gaps. Shadows on the floor are background. Preserve natural self-shadow on the object. Last image is an automatically selected detail of source on the left and cutout on the right; assess the complete object even if the detail is uninformative.';
await main(async () => {
  check(!args.train, 'Mask review never trains weights');
  const trial = mkdtempSync(join(dir, 'run-')),
    atlas = join(trial, 'synthetic');
  rust('prepare_mask_review', { BLUEDRAFT_REVIEW_DIR: atlas });
  const data = load(join(atlas, 'cases.json'));
  check(
    data.length === 60 &&
      data.every((c, i) => c.id === i && c.scene === Math.floor(i / 5)),
    'Malformed calibration set',
  );
  const rows = (args.pilot ? data.slice(0, 5) : data).filter(
    (r) => !args['controls-only'] || r.kind !== 4,
  );
  const solver = cpuReport(data);
  save(join(trial, 'local.json'), { solver, cases: data });
  if (args.local) return console.log(JSON.stringify({ trial, solver }));

  const file = (name) => {
    const bytes = readFileSync(join(atlas, name + '.png'));
    check(
      bytes.length < 800000 && bytes.readUInt32BE(0) === 0x89504e47,
      'Bad generated image',
    );
    return {
      type: 'image',
      mime_type: 'image/png',
      data: bytes.toString('base64'),
      resolution: 'medium',
    };
  };
  const client = openClient({
    dir: cache,
    send: args.send,
    limit: Number(args['max-usd']),
    envFile: args['env-file'],
  });
  const cases = [];
  for (const row of rows) {
    const input = [
      { type: 'text', text: prompt },
      { type: 'text', text: 'Source' },
      file('source-' + row.scene),
      { type: 'text', text: 'Cutout' },
      file('cutout-' + row.id),
      { type: 'text', text: 'Detail' },
      file('detail-' + row.id),
    ];
    if (!args.send && !args.replay) continue;
    const reply = await client.ask(input, questions);
    const v = assess(reply.answers, true);
    // Independent diagnostic only. No mask edits or possible path to the runtime.
    cases.push({ ...row, ...v, request: reply.hash, answers: reply.answers });
  }
  const base = {
    model,
    trial,
    solver,
    stats: client.stats,
    wall_ms: Math.round(performance.now() - begin),
  };
  if (!cases.length)
    return console.log({ ...base, dry_run: true, cases: rows.length });
  // Synthetic interventions are controls, the actual algorithm is a separate series.
  // Scoring repeated cutouts of the same scene as independent controls biases precision.
  const summary = {
    ...base,
    controls: summarize(cases.filter((v) => v.kind < 4 && v.scene < 8)),
    transfer: summarize(cases.filter((v) => v.kind < 4 && v.scene >= 8)),
    transfer_solver: summarize(
      cases.filter((v) => v.kind === 4 && v.scene >= 8),
    ),
    actual: summarize(cases.filter((v) => v.kind === 4)),
  };
  // Only a review queue. An alarm and a physical diagnosis are different.
  // Paired evidence and a contradiction are kept side by side.
  const queue = cases
    .filter(
      (x) => x.kind === 4 && (x.action !== 'unflagged' || x.cpu_risk >= 1),
    )
    .map((x) => ({
      id: x.id,
      request: x.request,
      action: x.action,
      local_review: x.cpu_risk >= 1,
      crop: x.crop,
      source: 'source-' + x.scene + '.png',
      cutout: 'cutout-' + x.id + '.png',
      truth_iou: x.iou,
      suggested_issue: x.reason,
      trigger:
        x.cpu_risk >= 1 && x.action === 'review' ? 'agreement' : 'disagreement',
    }));
  save(join(trial, 'audit.json'), { summary, cases, queue });
  console.log(JSON.stringify(summary));
});
