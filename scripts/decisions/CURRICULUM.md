# Selecting difficult mask examples

This development experiment fits one local review cutoff from a limited number
of verified examples. Production masks, weights, thresholds and Capture are
unchanged. Gemini can influence the order of training examples only. The
scorer reads no credentials and accepts no media. It never contacts a service.

From the Rust workspace root, use Node 24 and a fresh output directory.

```sh
node --test scripts/decisions/*.test.mjs
node scripts/decisions/temporal.mjs --out /tmp/bd-triplets --local
node scripts/decisions/temporal.mjs --out /tmp/bd-triplets --replay
node scripts/decisions/curriculum.mjs --audit /path/to/run-XXXXXX/audit.json --out /tmp/bd-fit
```

The first temporal command only generates local fixtures and request digests.
Replay needs an existing cache in the output directory and refuses a miss.
Use the complete replay's audit path in the last command. A complete
`masks.mjs --controls-only --replay` audit with current CPU diagnostics also
works. Optionally add `--score /path/to/score.json` produced by the private
sequence review to the **last command only**. The reviewed numeric scores
remain evaluation-only and are grouped by capture. Keep exports private.

For authorized new data collection only, follow the opt-in development API
and spending instructions in [README](README.md). Replace `--replay` on
the temporal command with `--send --max-usd LIMIT`. The shared client
reserves an entire context window before each call. Start with `--pilot`
to check three synthetic requests. Omit it for the 24-request training batch.
No camera or user input can be supplied. An ignored Rust test generates
the camera sweep, background distractor and reference masks from analytical
shapes in a new private folder. The adapter withholds the four validation
subjects and all automatic masks from temporal requests. The context
strip is three renders from nearby camera angles, not an uploaded video.

## Interpretation

The static controls and the moving-panel study revisit the same shapes.
The first eight scenes cover four shapes twice each. Each fitted arm spends
eight reviews, one per source view. The local queue uses proximity to
the full CPU cutoff. The assisted queue prioritizes conflicting Gemini
votes, falling back to that same local rule if the reviewer abstains.
These quotas match independent review effort. The API has its own extra
cost. Capture does no extra review work.

Only exact control IoU supplies fit labels. Below 0.96 counts as defective,
at least 0.99 as clean. Intermediate labels still consume quota and do
not affect the fit. The optimizer searches 17 cutoffs from 0.25 to 4 and
retains the incumbent on ties or inadequate labels. It cannot increase
training false alarms. Read the held-apart control and automatic series
separately in report.json, especially false alarms, missed defects and
training_diagnostics entries for shared_misses. Missing negatives yield a null false
positive rate. These are diagnostic trials on known shapes. Check a fresh
recording and independently labeled ordinary masks before adapting policy.
