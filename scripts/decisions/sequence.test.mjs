import assert from 'node:assert/strict';
import { test } from 'node:test';
import { selection, score } from './sequence.mjs';

function scan(capture, local) {
  return {
    capture,
    frames: local.map((risk, i) => ({
      capture,
      key: capture + i,
      rgb: capture + '#' + i,
      local: risk,
      sample: 'frame-' + i,
    })),
  };
}
test('Local panel balances clips, groups duplicate origins and leaves predictions out of selection', () => {
  const a = scan('a', [0, 1, 0, 1]),
    b = scan('b', [2, 0, 2, 0]);
  const p = selection([a, a, b], 4);
  const q = selection([scan('b', [0, 0, 0, 0]), scan('a', [9, 9, 9, 9])], 4);
  assert.deepEqual(p.items, q.items);
  assert.equal(p.revision, q.revision);
  assert.deepEqual(
    p.items.map((v) => v.key[0]),
    ['a', 'b', 'a', 'b'],
  );
  const duplicate = scan('c', [1]);
  duplicate.frames[0].rgb = a.frames[0].rgb;
  assert.equal(selection([a, duplicate], 20).items.length, 4);
  for (const { context, key } of p.items) {
    assert(context.includes(key));
    assert(context.every((k) => k[0] === key[0] && Math.abs(+k[1] - key[1]) <= 1));
  }
});
test('No votes from context, abstentions, stale exports, invented or repeated labels', () => {
  const p = selection([scan('c', [1, 1, 0, 0, 1])], 5);
  const answers = {
    version: p.version,
    revision: p.revision,
    votes: ['extra', 'complete', 'gap', 'complete', 'uncertain'].map((l, i) => ['c' + i, l]),
  };
  const r = score(p, answers);
  assert.deepEqual(r.counts, { tp: 1, fp: 1, fn: 1, tn: 1, uncertain: 1 });
  assert.equal(r.f1, 0.5);
  assert.equal(r.false_positive_rate, 0.5);
  for (const edits of [
    { revision: 'different' },
    { votes: answers.votes.slice(0, 4) },
    { votes: [...answers.votes, ['c0', 'missing']] },
    { votes: [['c4', 'bad']] },
    { votes: [...answers.votes.slice(1), ['unknown', 'extra']] },
  ]) {
    assert.throws(() => score(p, { ...answers, ...edits }));
  }
});
