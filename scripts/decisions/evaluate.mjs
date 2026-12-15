// Known registration is established by constructing the two images from the
// same decoded buffer. A visual contradiction marks a bad cutout for review,
// it cannot invalidate the pair's provenance or erase a real failure.
export function assess(answers, registered) {
  const p = (k) => answers[k].noul;
  const ready = registered === true && p('visible') >= 0.65;
  const failure = {
    missing: Math.max(p('clipped'), Math.min(p('slender'), p('stub'))),
    shadow: Math.min(p('floor_shadow'), p('shadow')),
    opening: Math.min(p('opening'), Math.max(p('filled'), p('bridge'))),
    bleed: p('bleed'),
  };
  const [reason, risk] = Object.entries(failure).sort((a, b) => b[1] - a[1])[0];
  // This ranking score is not a probability.
  const review_risk = ready ? Math.max(risk, 1 - answers.quality.score / 3) : 0;
  return {
    ready,
    reason: ready ? reason : 'insufficient_context',
    risk,
    review_risk,
    quality: answers.quality.score,
    cause: answers.cause.choice,
    visual_match: p('comparable'),
    action: !ready ? 'abstain' : review_risk >= 0.6 ? 'review' : 'unflagged',
    failure,
  };
}
function metrics(rows, key, cut) {
  const bad = rows.filter((v) => v.iou < 0.96),
    good = rows.filter((v) => v.iou >= 0.99);
  const tp = bad.filter((v) => v[key] >= cut).length,
    fp = good.filter((v) => v[key] >= cut).length;
  const auc =
    bad.reduce(
      (s, v) =>
        s +
        good.reduce(
          (z, w) =>
            z + Number(v[key] > w[key]) + 0.5 * Number(v[key] === w[key]),
          0,
        ),
      0,
    ) /
    (bad.length * good.length);
  return {
    bad: bad.length,
    good: good.length,
    excluded: rows.length - good.length - bad.length,
    tp,
    fp,
    fn: bad.length - tp,
    f1: bad.length + tp + fp ? (2 * tp) / (bad.length + tp + fp) : null,
    auc: Number.isFinite(auc) ? auc : null,
  };
}
export function summary(rows) {
  const n = Math.max(1, Math.floor(rows.length / 2));
  const shortlist = (key) => {
    const audit = [...rows]
      .sort((a, b) => b[key] - a[key] || a.id - b.id)
      .slice(0, n);
    return {
      n: audit.length,
      defects: audit.filter((r) => r.iou < 0.96).length,
      ids: audit.map((r) => r.id),
    };
  };
  const tests = rows.map((r) => ({
    ...r,
    combined: r.edge_risk >= 0.02 ? 1 + r.edge_risk : r.review_risk,
  }));
  return {
    cpu: metrics(tests, 'cpu_risk', 1),
    edges: metrics(tests, 'edge_risk', 0.02),
    decisions: metrics(tests, 'review_risk', 0.6),
    combined: metrics(tests, 'combined', 0.6),
    abstain: tests.filter((r) => !r.ready).length,
    shortlist: {
      cpu: shortlist('cpu_risk'),
      edges: shortlist('edge_risk'),
      decisions: shortlist('review_risk'),
    },
  };
}

// Always emit the unfiltered measurements. IoU bins and exclusion counts
// belong to this synthetic comparison, not to any real-world acceptance test.
export function cpuReport(rows) {
  const all = (r) => r.reduce((s, x) => s + x.iou, 0) / Math.max(1, r.length);
  const times = rows.map((r) => r.cpu_us).sort((a, b) => a - b);
  const group = (items) => ({
    n: items.length,
    mean_iou: items.length ? all(items) : null,
    cpu: metrics(items, 'cpu_risk', 1),
    edges: metrics(items, 'edge_risk', 0.02),
  });
  return {
    controls: group(rows.filter((v) => v.kind < 4 && v.scene < 8)),
    transfer: group(rows.filter((v) => v.kind < 4 && v.scene >= 8)),
    actual: group(rows.filter((v) => v.kind === 4)),
    median_cpu_us: times[Math.floor(times.length / 2)],
  };
}
