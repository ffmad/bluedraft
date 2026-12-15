// Node 24+, developer-only. There is deliberately no configurable API host.
import { createHash } from 'node:crypto';
import {
  mkdirSync,
  readFileSync,
  writeFileSync,
  existsSync,
  renameSync,
} from 'node:fs';
import { join } from 'node:path';
import { parseEnv } from 'node:util';
export const model = 'gemini-decision-1';
const endpoint = 'https://generativelanguage.googleapis.com/v1beta/decisions';
export const digest = (bytes) =>
  createHash('sha256').update(bytes).digest('hex');
export const maxTokens = 262144;
export const usd = (tokens) => tokens / 1e7; // $0.10 / 1M input. Explicitly review on price changes.
export const load = (path) => JSON.parse(readFileSync(path, 'utf8'));
export function save(path, value) {
  const tmp = path + '.' + process.pid + '.tmp';
  writeFileSync(tmp, JSON.stringify(value, null, 2) + '\n', {
    mode: 0o600,
    flag: 'wx',
  });
  renameSync(tmp, path);
}
export function check(test, description) {
  if (!test) throw Error(description);
}
function valid(p) {
  return Number.isFinite(p) && p >= 0 && p <= 1;
}
export function validate(data, questions) {
  const tokens = data?.usage?.total_input_tokens;
  check(
    Number.isSafeInteger(tokens) &&
      tokens > 0 &&
      tokens <= maxTokens &&
      data.usage.total_output_tokens === 0,
    'Missing or unexpected token usage',
  );
  const answers = {};
  for (const [key, q] of Object.entries(questions)) {
    const a = data.answers?.[key];
    check(
      a?.type === q.type && valid(a.confidence),
      'Missing or malformed answer',
    );
    if (q.type === 'choice') {
      const keys = Object.keys(q.criteria);
      check(
        keys.includes(a.choice) &&
          keys.every((k) => valid(a.probabilities?.[k])) &&
          Math.abs(keys.reduce((s, k) => s + a.probabilities[k], 0) - 1) <
            0.001,
        'Invalid choice probabilities',
      );
      answers[key] = {
        type: q.type,
        choice: a.choice,
        confidence: a.confidence,
        probabilities: Object.fromEntries(
          keys.map((k) => [k, a.probabilities[k]]),
        ),
      };
    } else if (q.type === 'score') {
      const probs = q.criteria.map((_, i) => a.probabilities?.[i]);
      check(
        probs.every(valid) &&
          Math.abs(probs.reduce((x, v) => x + v, 0) - 1) < 0.01 &&
          Number.isFinite(a.score) &&
          a.score >= 0 &&
          a.score <= probs.length - 1 &&
          Math.abs(probs.reduce((x, v, i) => x + i * v, 0) - a.score) < 0.01,
        'Invalid score',
      );
      answers[key] = {
        type: q.type,
        score: a.score,
        probabilities: probs,
        confidence: a.confidence,
      };
    } else {
      check(q.type === 'noul' && valid(a.noul), 'Invalid binary probability');
      answers[key] = { type: q.type, noul: a.noul, confidence: a.confidence };
    }
  }
  return {
    answers,
    usage: { total_input_tokens: tokens, total_output_tokens: 0 },
  };
}

// Each call reserves the entire documented context window first. An interrupted
// call keeps its reservation. Never retry a paid request automatically.
export function openClient({ dir, send, envFile, limit, transport = fetch }) {
  mkdirSync(dir, { recursive: true, mode: 0o700 });
  const stats = {
    requests: 0,
    questions: 0,
    hits: 0,
    input_tokens: 0,
    estimated_usd: 0,
    network_ms: 0,
  };
  const file = join(dir, 'budget.json');
  const budget = existsSync(file) ? load(file) : { billed: 0, pending: {} };
  check(
    Number.isSafeInteger(budget.billed) &&
      budget.billed >= 0 &&
      budget.pending &&
      typeof budget.pending === 'object' &&
      !Array.isArray(budget.pending),
    'Invalid budget ledger',
  );
  const seen = new Set();
  stats.evaluated_input_tokens = 0;
  stats.unique_input_tokens = 0;
  function count(hash, tokens) {
    stats.evaluated_input_tokens += tokens;
    if (!seen.has(hash)) {
      seen.add(hash);
      stats.unique_input_tokens += tokens;
    }
  }
  const reserved = () =>
    budget.billed + Object.keys(budget.pending).length * maxTokens;
  async function ask(input, questions) {
    const body = JSON.stringify({ model, input, questions });
    const hash = digest(body);
    const entry = join(dir, hash + '.json');
    if (existsSync(entry)) {
      const hit = load(entry);
      check(hit.hash === hash && hit.model === model, 'Cache key mismatch');
      const validHit = validate(hit, questions);
      count(hash, validHit.usage.total_input_tokens);
      stats.hits++;
      return { ...validHit, hash };
    }
    check(send === true, 'Cache miss in offline replay');
    check(
      Number.isFinite(limit) &&
        limit > 0 &&
        usd(reserved() + maxTokens) <= limit,
      'Cost ceiling reached before next request',
    );
    check(!budget.pending[hash], 'Unconfirmed earlier call for this digest');
    const key = envFile
      ? parseEnv(readFileSync(envFile, 'utf8')).GEMINI_API_KEY
      : process.env.GEMINI_API_KEY;
    check(
      typeof key === 'string' && key.length > 0,
      'Set GEMINI_API_KEY or use --env-file',
    );
    const begin = performance.now();
    budget.pending[hash] = true;
    save(file, budget);
    let res;
    try {
      res = await transport(endpoint, {
        method: 'POST',
        body,
        redirect: 'error',
        headers: { 'Content-Type': 'application/json', 'x-goog-api-key': key },
        signal: AbortSignal.timeout(30000),
      });
    } catch {
      throw Error('Decision request failed. Reservation retained.');
    }
    check(
      res.ok,
      'Decision HTTP ' +
        Number(res.status) +
        '. No retry. Reservation retained.',
    );
    let result;
    try {
      result = validate(await res.json(), questions);
    } catch {
      throw Error('Decision response failed validation. Reservation retained.');
    }
    const elapsed = Math.round(performance.now() - begin);
    save(entry, { model, hash, ...result, elapsed_ms: elapsed });
    budget.billed += result.usage.total_input_tokens;
    delete budget.pending[hash];
    save(file, budget);
    stats.requests++;
    stats.questions += Object.keys(questions).length;
    count(hash, result.usage.total_input_tokens);
    stats.input_tokens += result.usage.total_input_tokens;
    stats.estimated_usd = usd(stats.input_tokens);
    stats.network_ms += elapsed;
    return { ...result, hash };
  }
  return { ask, stats };
}
