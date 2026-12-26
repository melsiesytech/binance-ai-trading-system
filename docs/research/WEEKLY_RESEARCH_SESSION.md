# Research session: instructions

Scheduled Claude Code session (twice a week; recommendation, 2026-12-23) that proposes new strategy hypotheses and refines promising ones from their results. Labels: **owner
decision** (settled), **verified fact**, **recommendation**, **assumption**, **open
question**.

## What the session does

1. (owner decision, D-66 2026-12-23) Read the results the PC runner pushes to the inbox
   repository under `results/`: `results/library.json` (every hypothesis ever judged, with
   status, reasons, family, its own screened variants marked `"link": "exact"` and family trial
   counts) and the per-pass `results/inbox-<date>*.json|md`. Also read `history/` (ideas tested
   by hand, with their results; the runner never reads that folder). These are the session's
   view of the hypothesis log. Learn from rejections and from what was already tried; do not
   resubmit a duplicate.
   - (recommendation) **Drop** a hypothesis whose variants all have expectancy at or below 0 R
     after costs, or fewer trades than the gate could ever use: note why in the next
     rationale, do not retry it with tweaked numbers.
   - (recommendation) **Refine** a hypothesis only when a variant is positive after costs with
     enough trades, and only with a stated mechanism for the change (a filter for the market
     state where it lost, a different exit), never by searching parameters. Every refinement
     is a new folder and new trials in the same family: the signed gate deflates a family by
     its trial count, so each refinement makes passing harder. Prefer at most two refinements
     per family and session.
   - (recommendation) **Discover**: each session, at least half of the new folders are new
     mechanisms (new families) from sources, not refinements.
   - (recommendation) The three shipped strategies (trend-pullback, range-reversion,
     vol-breakout) may be improved the same way, as grammar hypotheses with a new `key`; their
     own registry entries are never changed by the session.
2. (owner decision) Write each new hypothesis **only** as two files in the inbox repository,
   under `hypotheses/<date>-<short-name>/` (the folder name must match
   `^[a-z0-9][a-z0-9._-]{0,79}$`: lower case, digits, `.`, `_`, `-`; other folders are
   rejected):
   - `spec.json`: grammar 1.0, validated against `src/trading_system/strategies/grammar/schema.json`
     (attach that file when working). Mandatory: `mechanism`, `market_state`, `sources` (at
     least one, each with a title, an accessed date and a URL or citation) and
     `evidence_label` (verified fact, recommendation, assumption or open question). Use a new
     `key`; keys of shipped strategies are refused.
   - `rationale.md`: the mechanism, the market state in which it should work, the sources, and
     what would falsify it, with an evidence label on every statement.
3. (owner decision) Check the folder before committing:
   `uv run python -m trading_system research inbox check <inbox checkout>`; fix every problem.
4. (owner decision) Commit to the inbox repository only. At most 20 new or changed folders
   are judged per pull (`max_hypotheses_per_pull`); the rest wait for the next pull.
   Folders judged before and left unchanged do not count and are not judged again, whatever
   their verdict: to retry a rejected hypothesis, change its folder.

## What the session never does

- (owner decision) Write code, notebooks, scripts, shell, config, risk limits or strategy
  statuses. The inbox holds only `.md` and `.json` files; any other file, a symlink, an
  oversized file, a non-UTF-8 file or more than 500 files (`max_files`) rejects the whole
  commit.
- (owner decision) Touch the trading repository, the research data, the ledger, `gate.yaml`
  or the holdout window; promote a strategy; call an exchange; use an API key.
- (owner decision) Claim a hypothesis is profitable. A screened result is a trial in the
  registry, not evidence: only the owner-signed evidence gate can promote anything (signed
  2026-12-23), and a research hypothesis needs the owner-approved listing step before it can
  reach paper trading.

## How the runner treats the inbox

- (verified fact) The runner pulls the inbox once a day (`schedules.inbox`, 06:00 UTC) when
  `config/research/inbox.yaml` has a `url`; with `url: null` it does nothing. Inbox content
  is parsed as JSON/text only and is never imported or executed.
- (verified fact) Every accepted hypothesis is screened over a grid of its parameters (min,
  default, max of each; at most 81 variants) in the in-sample range, and every variant is a
  trial in the registry under a family the runner assigns (same entry trigger block and same
  set of filter blocks). Screening never reaches the holdout window.
- (verified fact) A spec that needs a feature the store lacks, a calendar feature
  (`st_macro_window`, `st_event_window`: no events feed yet, D-57) or a parameter outside its
  block bounds, is recorded as rejected with the reason. Market-state conditions do not
  change the family. Any other error (for example an unusable runner config) rejects
  nothing: the pull stops and the next pull retries.
- (verified fact) The runner clones the inbox shallow (depth 1) and never as a local clone;
  a URL with credentials, a query or a fragment is refused, and git errors never show it.
- (verified fact) When screening is refused (no holdout anchor yet, no universe members), the
  pass records nothing and the next pull retries; alerts carry counts and folder names only,
  the reasons are in the results files.
- (owner decision, D-66 2026-12-23) The runner pulls the private inbox repository with a
  GitHub token limited to it and, after each pass that judged something, pushes results to
  `results/` only. It never writes `hypotheses/` or `history/`. The session never writes
  `results/`.
- (verified fact) Inbox address: `https://github.com/melsiesytech/trading-research-inbox.git`
  (`config/research/inbox.yaml`).
