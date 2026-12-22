# Hypothesis inbox (template)

This is the layout of the separate inbox repository that the weekly research session writes
to and the research runner reads. Everything in it is **data**: the runner never imports,
executes or evaluates anything from it.

```
hypotheses/<date>-<short-name>/spec.json      grammar 1.0 (validate against schema.json)
hypotheses/<date>-<short-name>/rationale.md   mechanism, market state, sources, a label per statement
```

A folder name must match `^[a-z0-9][a-z0-9._-]{0,79}$`; another folder is rejected on its
own. A folder judged before and left unchanged is not judged again, whatever its verdict: to
retry, change the folder.

Rules (a commit that breaks any of them is rejected as a whole and nothing in it is screened):

- Only `.md` and `.json` files, with exactly those lower-case suffixes. No code, no config,
  no symlinks, nothing else.
- Each file at most 262144 bytes (`config/research/inbox.yaml` `max_file_bytes`) and valid UTF-8;
  at most 500 files in the repository (`max_files`).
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
