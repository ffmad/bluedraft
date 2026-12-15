// Development only. The sole source of images is a private, freshly
// generated Rust test fixture. This command cannot read Capture exports.
import { lstatSync, mkdtempSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { main, args, cache, dir, rust } from './session.mjs';
import { check, digest, load, model, openClient, save } from './client.mjs';
import { assess } from './evaluate.mjs';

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
  'Inspect one object cutout for 3D reconstruction. Source is a photograph-like render. The small strip of three viewpoints is supporting context for the object boundary. Only the full-sized Source image and its Cutout are to be compared. Cutout must keep only the entire object, including visible interior walls. Dark charcoal replaces all removed pixels including through gaps. Shadows on the floor are background. Preserve natural self-shadow on the object. Last image is an automatically selected detail of source on the left and cutout on the right; assess the complete object even if the detail is uninformative.';
await main(async () => {
  check(!args.train && !args['controls-only'], 'Use --local, --replay or --send with optional --pilot');
  const trial = mkdtempSync(join(dir, 'run-'));
  const atlas = join(trial, 'synthetic');
  rust('prepare_temporal_review', { BLUEDRAFT_REVIEW_DIR: atlas });
  const rows = load(join(atlas, 'cases.json'));
  check(rows.length === 48 && rows.every((r, i) => r.scene === Math.floor(i / 4) &&
    r.kind === [0, 1, 2, 4][i % 4] && r.id === 5 * r.scene + r.kind), 'Fixture changed');
  const image = (name, resolution) => {
    const file = join(atlas, name + '.png');
    const info = lstatSync(file);
    check(info.isFile() && info.size <= 800000, 'Unexpected generated image');
    const bytes = readFileSync(file);
    check(bytes.subarray(0, 8).toString('hex') === '89504e470d0a1a0a', 'Unexpected image type');
    return { type: 'image', mime_type: 'image/png', data: bytes.toString('base64'), resolution };
  };
  const mode = args.send ? 'send' : args.replay ? 'replay' : 'local';
  const reviewer = mode === 'local' ? null :
    openClient({ dir: cache, envFile: args['env-file'], send: args.send, limit: Number(args['max-usd']) });
  // Keep validation subjects AND actual automatic segmentations out of all requests.
  for (const r of rows) {
    if (r.scene >= (args.pilot ? 1 : 8) || r.kind === 4) continue;
    const input = [
      { type: 'text', text: prompt },
      { type: 'text', text: 'Context only, before / current / after' },
      image('context-' + r.scene, 'low'),
      { type: 'text', text: 'Source' },
      image('source-' + r.scene, 'medium'),
      { type: 'text', text: 'Cutout' },
      image('cutout-' + r.id, 'medium'),
      { type: 'text', text: 'Detail' },
      image('detail-' + r.id, 'high'),
    ];
    r.planned = digest(JSON.stringify({ model, input, questions }));
    if (!reviewer) continue;
    const reply = await reviewer.ask(input, questions);
    check(reply.hash === r.planned, 'Request identity changed');
    Object.assign(r, assess(reply.answers, true), { request: reply.hash, answers: reply.answers });
  }
  const summary = {
    version: 'bluedraft.temporal-controls.v1', mode, model,
    pilot: Boolean(args.pilot), planned: rows.filter(r => r.planned).length,
    stats: reviewer?.stats ?? null,
  };
  save(join(trial, 'audit.json'), { summary, cases: rows });
  console.log(JSON.stringify({ trial, ...summary }));
});
