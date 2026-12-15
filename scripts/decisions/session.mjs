import { execFileSync } from 'node:child_process';
import { mkdirSync, openSync, closeSync, unlinkSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { check } from './client.mjs';
const root = resolve(import.meta.dirname, '../..');
export const { values: args } = parseArgs({
  options: {
    out: { type: 'string' },
    send: { type: 'boolean' },
    'env-file': { type: 'string' },
    'max-usd': { type: 'string' },
    replay: { type: 'boolean' },
    pilot: { type: 'boolean' },
    train: { type: 'boolean' },
    'controls-only': { type: 'boolean' },
    local: { type: 'boolean' },
  },
});
check(
  args.out && !(args.replay && args.send),
  'Use --out DIR and optionally --send --max-usd LIMIT or --replay',
);
check(
  !args.local || (!args.send && !args.replay),
  '--local does not take cloud options',
);
check(
  !args.send ||
    (Number.isFinite(Number(args['max-usd'])) && Number(args['max-usd']) > 0),
  'Sending requires --max-usd',
);
check(args.send || !args['env-file'], '--env-file is only valid with --send');
export const dir = resolve(args.out);
mkdirSync(dir, { recursive: true, mode: 0o700 });
const lock = join(dir, 'running.lock');
const fd = openSync(lock, 'wx', 0o600);
export const begin = performance.now();
export const cache = join(dir, 'cache');
export function rust(test, vars = {}) {
  const env = { ...process.env };
  for (const k of [
    'GEMINI_API_KEY',
    'GOOGLE_API_KEY',
    'BLUEDRAFT_WRITE_PRIOR_WEIGHTS',
    'BLUEDRAFT_PRIOR_REVIEW_SELECTION',
    'BLUEDRAFT_REVIEW_DIR',
  ])
    delete env[k];
  return execFileSync(
    'cargo',
    [
      'test',
      '--locked',
      '--offline',
      '--release',
      '-p',
      'bluedraft-spatial',
      '--lib',
      test,
      '--',
      '--ignored',
      '--nocapture',
    ],
    { cwd: root, env: { ...env, ...vars }, encoding: 'utf8' },
  );
}

export async function main(run) {
  try {
    await run();
  } catch (e) {
    console.error(e.message);
    process.exitCode = 1;
  } finally {
    closeSync(fd);
    unlinkSync(lock);
  }
}
