# Development checks for reconstruction

Capture and the shipping Rust libraries run locally. This optional lab runs the
Rust synthetic fixtures and compares free measurements with a visual reviewer.
It can also reproduce a controlled training experiment. Nothing here is a
source of measured dimensions, a weight updater, a capture uploader or a
runtime model dependency.

See [Selecting difficult mask examples](CURRICULUM.md) for the optional
temporal study. It uses synthetic camera sweeps to compare local and
Gemini-assisted sample selection at the same review budget. The resulting
cutoff is for evaluation only.

## Start locally

Use Node 24 and the Rust workspace with its locked Cargo dependencies available.
Run these commands from the repository root. Use a private, writable output
directory with enough room for fresh images per run.

```sh
node --test scripts/decisions/decisions.test.mjs
node scripts/decisions/masks.mjs --out /tmp/blue-check/masks --local
node scripts/decisions/prior.mjs --out /tmp/blue-check/prior
```

The first mask command measures clean and damaged masks and the current
automatic segmentations. Each run prints the trial directory. Inspect
`local.json`, `synthetic/cases.json` and the numbered source, cutout and
detail images in it. The prior command without options builds two-view
comparisons without sending anything.

## Optional development API

Use [Decisions](https://ai.google.dev/gemini-api/docs/decisions) only in an
authorized project. Verify [current pricing](https://ai.google.dev/gemini-api/docs/pricing#gemini-decision)
and data terms before sending. The input is regenerated from analytical
solids in Rust. There is no argument for an image, video or project path.
Keep it that way. Do not point a job at a preexisting writable directory
controlled by another process. The API key must be a local environment
variable named GEMINI_API_KEY or a matching assignment in a private file
passed with `--env-file`. Never place a credential on the command line.

```sh
node scripts/decisions/masks.mjs --out /tmp/blue-check/masks --pilot --send --max-usd 0.04
node scripts/decisions/masks.mjs --out /tmp/blue-check/masks --pilot --replay
```

Omit `--pilot` for a full run. `--controls-only` selects the 48 unchanged
control masks and skips the automatic estimates for remote scoring. This
allows exact replay after the segmentation code changes. The current CPU
measurements still include all 12 actual segmentations. Never carry a
previous judgment across edits to the prompt or pixels.

The ceiling is **cumulative per output directory** at $0.10 per million
input tokens. A job reserves 262,144 tokens before each new request. A
$0.04 cap can stop before spending the full amount. A process lock blocks
concurrent work on that directory. Exact requests reuse a local SHA-256
response cache. The API receives questions together in one call per cutout.
The cache retains checked numerical and categorical answers, usage and
elapsed time. It contains no input images or key. A failed call keeps the
reservation. There are no automatic retries. Before recovering a stale lock
or a pending charge, check the running process and provider usage.
`stats.input_tokens` counts successful new requests. `unique_input_tokens`
is the uncached cost basis with exact duplicates collapsed.
`evaluated_input_tokens` includes repeated requests. The currency estimate
does not establish actual billing or tier.

### Mask diagnosis

One source, matte and automatically chosen detail go to fourteen atomic
questions per cutout. The source and cutout share the same generated camera
and geometry. Review scores only rank likely problems. Categorical causes
can be wrong. The independent edge-only baseline misses openings when the
inner contour disappears. The improved local comparator also checks interior
backdrop chromaticity, multiplicative shading and concentrated flat cuts.
Keep control masks and automatic estimates separate. Report misses, false
alarms, exclusions and equal-size shortlists. The IoU bins in this lab
(<0.96 defective, >=0.99 clean) assume exact synthetic truth. They are not
thresholds for unlabeled real footage. The four last control scenes were
reserved for the first comparison. Treat them as regressions after tuning.
Use a new family before claiming transfer.

### Reproduce the prior experiment

The depth-ranking hypothesis failed the initial comparison. This path is
for reproduction or a changed hypothesis, outside routine training. Run
`prior.mjs` with `--send --max-usd 0.05` once to collect a new synthetic
sweep if necessary. A complete cache is enough for all four training runs.

```sh
node scripts/decisions/prior.mjs --out /tmp/blue-check/prior --replay --train
```

The original experiment groups three sheets per request. It exchanges
the candidate order, inserts identical controls and checks choices against
the analytical answer. The visual arm is therefore a hybrid with access to
CAD truth. It can prioritize a previously generated training example but
cannot set its target. The other arms use baseline sampling, largest
geometric residual, and ensemble spread. The three resampling arms replay
equal numbers of training cases. Neither test nor validation data enters
selection. Compare median, mean and p90 errors on the unchanged holdout.
Report both input types separately. The experiment does not install weights
or invoke a cloud model inside Rust. A lower median alone is insufficient
to recommend retraining.


### Private sequence review

Use the selected frames from existing local object scans to check real-world
errors before considering a new external comparison. This path has no model
client. It accepts only local BlueDraft scan directories with retained RGB,
masks, visibility records and the matching mesh. It never reads a key.

```sh
node scripts/decisions/sequence.mjs --out /tmp/local-panel --count 40 scan-a scan-b scan-c
node scripts/decisions/sequence.mjs --out /tmp/local-score --count 40 --score labels.json scan-a scan-b scan-c
```

Open the first directory's index.html locally in Chrome. It embeds source
pixels. Keep the file private. The reviewer can hold Space for the original,
compare the overlay and use 1–5 to label the outlined frame. Neighbouring
selected frames provide context only. The panel verifies the raw source and
mask pixels before enabling labels. Save the completed labels and give
the resulting file path to the second command. Use a fresh output directory.
Recomputing the panel identity with the same inputs detects changed metadata
and rejects mismatched labels. The score command checks source revisions,
mesh and face digests. Review files are local development tools for trusted
captures. A digest is an integrity check, not an author signature.

The ordering balances distinct selected sequences independently of risk,
deduplicates identical RGB, and freezes scope by capture, revision, sample,
pose and pixel digests. Frames from one recording are correlated. Multiple
versions of a recording can share content without sharing an identifier.
Split development and evaluation by original recording and subject before
running. Withhold uncertain labels from both denominators. Scores measure
mask triage only. They establish neither physical shape nor material.
Reports and labels never feed production weights or trigger uploads.

