import test from 'node:test';
import assert from 'node:assert/strict';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import {
  mkdtempSync,
  readFileSync,
  writeFileSync,
  rmSync,
  readdirSync,
} from 'node:fs';
import { validate, openClient, usd, maxTokens } from './client.mjs';
import { assess, summary, cpuReport } from './evaluate.mjs';

const questions = {
  signal: { type: 'noul' },
  top: { type: 'choice', criteria: { a: 'A', b: 'B' } },
  quality: { type: 'score', criteria: ['Low', 'Medium', 'High'] },
};
const sample = {
  answers: {
    signal: { type: 'noul', noul: 0.94, confidence: 0.94 },
    top: {
      type: 'choice',
      choice: 'a',
      confidence: 0.75,
      probabilities: { a: 0.75, b: 0.25 },
    },
    quality: {
      type: 'score',
      confidence: 0.7,
      score: 1.6,
      probabilities: [0.1, 0.2, 0.7],
    },
  },
  usage: { total_input_tokens: 3000, total_output_tokens: 0 },
};
function create(t, transport, limit = 0.07) {
  const root = mkdtempSync(join(tmpdir(), 'bd-triage-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const dir = join(root, 'results'),
    envFile = join(root, 'env');
  writeFileSync(envFile, 'GEMINI_API_KEY=mock-development-key');
  return {
    dir,
    envFile,
    client: openClient({ dir, send: true, envFile, limit, transport }),
  };
}
test('fail closed on missing or malformed usage and answers', () => {
  assert.equal(validate(sample, questions).usage.total_input_tokens, 3000);
  for (const mutate of [
    (x) => (x.answers.top.choice = 'injected'),
    (x) => (x.answers.top.probabilities.a = 0.1),
    (x) => (x.answers.quality.score = 0.44),
    (x) => (x.answers.signal.noul = 1.2),
    (x) => delete x.answers.signal,
    (x) => (x.usage.total_output_tokens = 1),
    (x) => (x.usage.total_input_tokens = maxTokens + 1),
  ]) {
    const v = structuredClone(sample);
    mutate(v);
    assert.throws(() => validate(v, questions));
  }
});
test('replay requires exact request including the pixels, no secrets or prompts retained', async (t) => {
  let n = 0;
  const { dir, client } = create(t, async (url, config) => {
    n++;
    assert.equal(
      url,
      'https://generativelanguage.googleapis.com/v1beta/decisions',
    );
    assert.equal(config.redirect, 'error');
    assert.equal(config.headers['x-goog-api-key'], 'mock-development-key');
    assert.ok(!config.body.includes('mock-development-key'));
    return { ok: true, json: async () => sample };
  });
  const input = [{ type: 'text', text: 'unique-test-string' }];
  const a = await client.ask(input, questions);
  const offline = openClient({ dir });
  assert.deepEqual(await offline.ask(input, questions), a);
  assert.deepEqual(await offline.ask(input, questions), a);
  assert.equal(offline.stats.hits, 2);
  assert.equal(offline.stats.evaluated_input_tokens, 6000);
  assert.equal(offline.stats.unique_input_tokens, 3000);
  assert.equal(offline.stats.input_tokens, 0);
  await assert.rejects(
    offline.ask([{ type: 'text', text: 'changed' }], questions),
    /Cache miss/,
  );
  assert.equal(n, 1);
  assert.equal(client.stats.estimated_usd, usd(3000));
  for (const file of readdirSync(dir))
    assert.doesNotMatch(
      readFileSync(join(dir, file), 'utf8'),
      /mock-development-key|unique-test-string/,
    );
});
test('worst-case ceiling is cumulative and denied requests never call transport', async (t) => {
  let n = 0;
  const { client } = create(
    t,
    async () => {
      n++;
      return { ok: true, json: async () => sample };
    },
    usd(maxTokens),
  );
  await client.ask(['first'], questions);
  await client.ask(['first'], questions);
  await assert.rejects(client.ask(['second'], questions), /ceiling/);
  assert.equal(n, 1);
});
test('failed request retains the reservation and is never retried or leaked', async (t) => {
  let calls = 0;
  const { dir, envFile, client } = create(t, async () => {
    calls++;
    throw Error('mock-development-key');
  });
  await assert.rejects(
    client.ask([], questions),
    (e) =>
      e.message.includes('Reservation retained') &&
      !e.message.includes('mock-development-key'),
  );
  const again = openClient({
    dir,
    envFile,
    limit: 0.07,
    send: true,
    transport: async () => {
      calls++;
    },
  });
  await assert.rejects(again.ask([], questions), /Unconfirmed/);
  assert.equal(calls, 1);
});
test('a visual mismatch cannot suppress a registered defect or substitute for provenance', () => {
  const names =
    'visible comparable opening slender floor_shadow highlight bleed shadow clipped stub bridge filled'.split(
      ' ',
    );
  const answers = Object.fromEntries(names.map((key) => [key, { noul: 0.02 }]));
  Object.assign(answers, {
    quality: { score: 2.9 },
    cause: { choice: 'ambiguous' },
    visible: { noul: 0.99 },
    clipped: { noul: 0.87 },
  });
  assert.equal(assess(answers, false).action, 'abstain');
  assert.equal(assess(answers, true).action, 'review');
  answers.visible = { noul: 0.5 };
  assert.equal(assess(answers, true).action, 'abstain');
});
test('CPU controls and actual estimates are distinct and boundary exclusions are counted', () => {
  const row = {
    edge_risk: 0,
    review_risk: 0.9,
    cpu_us: 70,
    ready: true,
    scene: 8,
    id: 0,
  };
  const cases = [
    { ...row, kind: 4, cpu_risk: 0, iou: 0.98 },
    { ...row, kind: 0, cpu_risk: 0, iou: 1 },
    { ...row, kind: 1, cpu_risk: 1, iou: 0.83 },
  ];
  const cpu = cpuReport(cases);
  assert.equal(cpu.transfer.cpu.f1, 1);
  assert.equal(cpu.actual.cpu.excluded, 1);
  assert.equal(cpu.controls.n, 0);
  const r = summary(cases);
  assert.equal(r.decisions.fp, 1);
  assert.equal(r.decisions.fn, 0);
  assert.equal(r.cpu.tp, 1);
  assert.equal(r.cpu.excluded, 1);
});
