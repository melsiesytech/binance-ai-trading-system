# Weekly research session: instructions

Scheduled Claude Code session that proposes new strategy hypotheses. Labels: **owner
decision** (settled), **verified fact**, **recommendation**, **assumption**, **open
question**.

## What the session does

1. (owner decision) Read the results the research runner wrote to `reports/research/`
   (`inbox-<date>.md` and `.json`: each hypothesis with its status, family, sources, evidence
   label and the standalone summary of its screened variants) and the hypothesis log export
   (the `hypotheses` ledger table: accepted, rejected and duplicate verdicts with reasons).
   Learn from rejections and from what was already tried; do not resubmit a duplicate.
2. (owner decision) Write each new hypothesis **only** as two files in the inbox repository,
   under `hypotheses/<date>-<short-name>/`:
   - `spec.json`: grammar 1.0, validated against `src/trading_system/strategies/grammar/schema.json`
     (attach that file when working). Mandatory: `mechanism`, `market_state`, `sources` (at
     least one, each with a title, an accessed date and a URL or citation) and
     `evidence_label` (verified fact, recommendation, assumption or open question). Use a new
     `key`; keys of shipped strategies are refused.
   - `rationale.md`: the mechanism, the market state in which it should work, the sources, and
     what would falsify it, with an evidence label on every statement.
3. (owner decision) Check the folder before committing:
   `uv run python -m trading_system research inbox check <inbox checkout>`; fix every problem.
4. (owner decision) Commit to the inbox repository only. At most 20 hypotheses per pull are
   screened (`max_hypotheses_per_pull`); the rest wait for the next pull.

## What the session never does

- (owner decision) Write code, notebooks, scripts, shell, config, risk limits or strategy
  statuses. The inbox holds only `.md` and `.json` files; any other file, a symlink, an
  oversized file or a non-UTF-8 file rejects the whole commit.
- (owner decision) Touch the trading repository, the research data, the ledger, `gate.yaml`
  or the holdout window; promote a strategy; call an exchange; use an API key.
- (owner decision) Claim a hypothesis is profitable. A screened result is a trial in the
  registry, not evidence: only the owner-signed evidence gate can promote anything, and it is
  not signed yet.

## How the runner treats the inbox

- (verified fact) The runner pulls the inbox once a day (`schedules.inbox`, 06:00 UTC) when
  `config/research/inbox.yaml` has a `url`; with `url: null` it does nothing. Inbox content
  is parsed as JSON/text only and is never imported or executed.
- (verified fact) Every accepted hypothesis is screened over a grid of its parameters (min,
  default, max of each; at most 81 variants) in the in-sample range, and every variant is a
  trial in the registry under a family the runner assigns (same entry trigger block and same
  set of filter blocks). Screening never reaches the holdout window.
- (verified fact) A spec that needs a feature the store lacks, or a parameter outside its
  block bounds, is recorded as rejected with the reason.
- (open question) The owner step that remains: set `url` in `config/research/inbox.yaml` to the
  inbox repository (an https URL or an absolute local path, without credentials).
