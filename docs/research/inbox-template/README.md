# Hypothesis inbox (template)

This is the layout of the separate inbox repository that the weekly research session writes
to and the research runner reads. Everything in it is **data**: the runner never imports,
executes or evaluates anything from it.

```
hypotheses/<date>-<short-name>/spec.json      grammar 1.0 (validate against schema.json)
hypotheses/<date>-<short-name>/rationale.md   mechanism, market state, sources, a label per statement
results/library.json, results/library.md      written by the runner only (see below)
results/inbox-<date>[-n].json|md              one report per runner pass
```

`results/` belongs to the runner (owner decision D-66): it pushes the reports of each pass
and a cumulative library of every hypothesis judged, with its status, reasons, family and
the screener's recorded summary of each variant. Read it; do not write to it. It is never
read as hypotheses; its files are still checked for type (only `.md` / `.json`, UTF-8, no
symlinks) but do not count toward `max_files` and may be larger than `max_file_bytes`
(up to 16 MiB each, at most 2000 files).
In `library.json` a hypothesis's variants are its own trials (`"link": "exact"`); `"link":
"key_family_fallback"` marks the rare record whose per-pass report is missing, whose list may
include another spec of the same key. A long library summarises its oldest variant lists
(`variants_omitted`); the per-pass reports keep the detail.
Screener summaries are research only, not evidence of profit.

A folder name must match `^[a-z0-9][a-z0-9._-]{0,79}$`; another folder is rejected on its
own. A folder judged before and left unchanged is not judged again, whatever its verdict: to
retry, change the folder.

Rules (a commit that breaks any of them is rejected as a whole and nothing in it is screened):

- Only `.md` and `.json` files, with exactly those lower-case suffixes. No code, no config,
  no symlinks, nothing else.
- Each file at most 262144 bytes (`config/research/inbox.yaml` `max_file_bytes`) and valid UTF-8;
  at most 500 files in the repository outside `results/` (`max_files`).
- `spec.json` follows the rule-block grammar 1.0 and carries `mechanism`, `market_state`,
  at least one source and an `evidence_label` (verified fact, recommendation, assumption or
  open question).
- Use a `key` of your own; a key of a shipped strategy (`trend-pullback`, `range-reversion`,
  `vol-breakout`) is refused. Resubmitting an identical spec under a new folder is recorded
  as a duplicate and not screened again.
- A spec that needs a feature the research store lacks is recorded as rejected with the
  reason; it is never recorded as a zero-trade result.

Check a folder before committing:

```
uv run python -m trading_system research inbox check docs/research/inbox-template
```

The schema is `src/trading_system/strategies/grammar/schema.json`.
