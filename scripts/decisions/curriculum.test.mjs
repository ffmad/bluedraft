import { strict as assert } from 'node:assert';
import { test } from 'node:test';
import { createHash } from 'node:crypto';
import { choose, fit, run, external } from './curriculum.mjs';
import { assess } from './evaluate.mjs';

const digest = (i) => createHash('sha256').update(String(i)).digest('hex');
function fake() {
  const cases = [];
  const summary = {
    model: 'gemini-decision-1',
    version: 'bluedraft.temporal-controls.v1',
  };
  for (let scene = 0; scene < 12; scene++)
    for (const kind of [0, 1, 2, 4]) {
      const local = [0, 1.5, 1.1, null, 2][kind];
      const cpu = {
        flat_cut: local * 0.05,
        grouped_cut: 0,
        stable_fraction: 0.9,
        internal_backdrop: 0,
        darkened_backdrop: 0,
      };
      const id = 5 * scene + kind;
      const r = {
        id,
        scene,
        kind,
        cpu,
        cpu_risk: local,
        iou: kind === 0 ? 1 : 0.8,
      };
      if (scene < 8 && kind < 3) {
        const answers = Object.fromEntries(
          [
            'visible',
            'comparable',
            'slender',
            'clipped',
            'stub',
            'opening',
            'bridge',
            'filled',
            'bleed',
            'floor_shadow',
            'shadow',
          ].map((k) => [
            k,
            { noul: k === 'visible' || k === 'clipped' ? 1 : 0 },
          ]),
        );
        answers.cause = { choice: 'missing' };
        answers.quality = { score: 1 };
        Object.assign(r, assess(answers, true), {
          answers,
          request: digest(id),
          planned: digest(id),
        });
      }
      cases.push(r);
    }
  return { summary, cases };
}

test('Budget and quotas are identical even if the reviewer rejects all clean masks', () => {
  const a = fake();
  const before = run(a);
  for (const arm of [before.arms.local, before.arms.assisted]) {
    assert.deepEqual(
      arm.selected.map((x) => x.view),
      [0, 1, 2, 3, 4, 5, 6, 7],
    );
    assert.deepEqual(
      arm.selected.map((x) => x.group),
      [0, 0, 1, 1, 2, 2, 3, 3],
    );
    assert.equal(arm.automatic.n, 4);
    assert.equal(arm.controls.n, 12);
  }
  assert(before.arms.assisted.selected.every((x) => x.label === 'complete'));
  assert.equal(before.arms.assisted.status, 'insufficient_label_support');
  a.cases.reverse();
  for (const row of a.cases) {
    if (row.scene >= 8) {
      row.iou = 1;
      row.answers = {};
    }
  }
  const after = run(a);
  for (const arm of ['local', 'assisted']) {
    assert.deepEqual(after.arms[arm].selected, before.arms[arm].selected);
    assert.equal(after.arms[arm].cutoff, before.arms[arm].cutoff);
  }
});

test('Only analytical labels can fit the cutoff. No extra training false alarms', () => {
  const bad = { local: 0.7, label: 'defect', review: 0 };
  assert.equal(fit([bad, { local: 0, label: 'uncertain' }]).cutoff, 1);
  assert.equal(fit([bad, { local: 0.8, label: 'complete' }]).cutoff, 1);
  const c = fit([bad, { local: 0.05, label: 'complete', review: 1 }]);
  assert(c.cutoff < 0.7 && c.cutoff > 0.05);
  assert.equal(c.fit.fp, 0);
  assert.equal(c.fit.tp, 1);
});

test('Abstentions use local ordering, duplicate sources and incomplete audits cannot train', () => {
  const c = [
    { id: 1, group: 0, view: 0, local: 0.3, review: null },
    { id: 2, group: 0, view: 0, local: 1.3, review: null },
  ];
  assert.deepEqual(choose(c, true), choose(c, false));
  for (const corrupt of [
    (a) => a.cases.shift(),
    (a) => a.cases.push(a.cases[1]),
    (a) => (a.cases[0].planned = digest(3)),
    (a) => (a.cases[2].planned = a.cases[2].request = digest(0)),
    (a) => (a.cases[0].cpu.flat_cut = 1),
    (a) => (a.cases[1].review_risk = 0),
    (a) => (a.cases[3].iou = NaN),
    (a) => delete a.cases[0].cpu,
  ]) {
    const a = fake();
    corrupt(a);
    assert.throws(() => run(a));
  }
});

test('New external recordings only score. Uncertainty excluded, duplicate labels rejected', () => {
  const panel = {
    revision: digest('panel'),
    rows: [
      { capture: digest('a'), key: digest('b'), label: 'missing', local: 0.4 },
      { capture: digest('a'), key: digest('c'), label: 'complete', local: 1.3 },
      { capture: digest('d'), key: digest('e'), label: 'uncertain', local: 4 },
    ],
  };
  assert.equal(
    run(fake(), panel).arms.local.cutoff,
    run(fake()).arms.local.cutoff,
  );
  const result = external(panel, 1);
  assert.deepEqual(
    [result.groups.length, result.fn, result.fp, result.uncertain],
    [2, 1, 1, 1],
  );
  panel.rows.push(panel.rows[0]);
  assert.throws(() => external(panel, 1));
});

test('Changing analytical labels cannot change the selected IDs or their order', () => {
  const before = fake(),
    flipped = fake();
  for (const row of flipped.cases) row.iou = row.iou < 0.96 ? 1 : 0.7;
  const a = run(before),
    b = run(flipped);
  for (const key of ['local', 'assisted']) {
    assert.deepEqual(
      a.arms[key].selected.map((r) => r.id),
      b.arms[key].selected.map((r) => r.id),
    );
    assert.notDeepEqual(
      a.arms[key].selected.map((r) => r.label),
      b.arms[key].selected.map((r) => r.label),
    );
  }
});
