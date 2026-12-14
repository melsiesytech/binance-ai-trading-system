"""Weekly universe report: who entered and left and why, failures per criterion, notes."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta
from typing import Any

from trading_system.research.universe.select import (
    CRITERIA,
    MONITORING_LIMITATION,
    PROVISIONAL_NOTICE,
    UniverseSelection,
    pair_name,
)

NOT_CANDIDATE = "not_candidate"


def report(
    sel: UniverseSelection,
    previous: UniverseSelection | None,
    stragglers: Sequence[str] = (),
) -> dict[str, Any]:
    """The week's selection against ``previous`` (normally last week's). A pair that left
    carries this week's reasons, or ``not_candidate`` when it had no recent candles.
    ``stragglers`` are candidates whose last complete day was not in the archive when a live
    week was selected on the 95% rule (D-52)."""
    rows = {r.symbol: r for r in sel.rows}
    before = set(previous.selected) if previous is not None else set()
    now = set(sel.selected)
    failures = dict.fromkeys(CRITERIA, 0)
    excluded = []
    for r in sel.rows:
        if r.selected:
            continue
        for reason in r.reasons:
            failures[reason] = failures.get(reason, 0) + 1
        excluded.append(
            {
                "symbol": r.symbol,
                "pair": pair_name(r.symbol),
                "reasons": list(r.reasons),
                "notice": r.notice,
            }
        )
    notes = [PROVISIONAL_NOTICE]
    if failures["rank"] == 0:
        notes.append(
            f"All {len(sel.selected)} eligible pairs are selected; the list is never padded "
            "with ineligible pairs."
        )
    if not sel.live:
        notes.append(MONITORING_LIMITATION)
    late = sorted(stragglers)
    if late:
        notes.append(
            f"Archive stragglers: {len(late)} candidate pair(s) had no ingested archive file for "
            f"{sel.week - timedelta(days=1)} when this week was selected (selected more than "
            "24 h late with at least 95% of candidates complete): "
            + ", ".join(pair_name(s) for s in late)
            + "."
        )
    return {
        "week": sel.week.isoformat(),
        "as_of": sel.as_of.isoformat(),
        "live": sel.live,
        "code_version": sel.code_version,
        "sha256": sel.sha256,
        "previous_week": previous.week.isoformat() if previous is not None else None,
        "size": len(sel.selected),
        "selected": [
            {
                "rank": rows[s].rank,
                "symbol": s,
                "pair": pair_name(s),
                "median_quote_volume": rows[s].metrics.median_quote_volume,
                "cost_to_stop": rows[s].metrics.cost_to_stop,
                "spread_source": rows[s].metrics.spread_source,
            }
            for s in sel.selected
        ],
        "entered": [
            {"symbol": s, "pair": pair_name(s), "rank": rows[s].rank}
            for s in sel.selected
            if previous is not None and s not in before
        ],
        "left": [
            {
                "symbol": s,
                "pair": pair_name(s),
                "reasons": list(rows[s].reasons) if s in rows else [NOT_CANDIDATE],
            }
            for s in sorted(before - now)
        ],
        "failures": failures,
        "excluded": excluded,
        "archive_stragglers": late,
        "notes": notes,
    }


def _fmt_volume(v: float | None) -> str:
    return "n/a" if v is None else f"{v / 1e6:,.1f}M"


def _fmt_ratio(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.1%}"


def render_markdown(r: dict[str, Any]) -> str:
    kind = "live" if r["live"] else "past (non-live)"
    lines = [
        f"# Universe, week of {r['week']}",
        "",
        f"Selection {kind} at {r['as_of']}; {r['size']} pairs; sha256 `{r['sha256']}`; "
        f"code {r['code_version']}.",
        "",
        "## Selected",
        "",
        "| Rank | Pair | Median daily quote volume | Cost / 1R | Spread source |",
        "|---:|---|---:|---:|---|",
    ]
    lines += [
        f"| {s['rank']} | {s['pair']} | {_fmt_volume(s['median_quote_volume'])} | "
        f"{_fmt_ratio(s['cost_to_stop'])} | {s['spread_source']} |"
        for s in r["selected"]
    ]
    since = r["previous_week"] or "no previous week"
    lines += ["", f"## In and out (against {since})", ""]
    if r["previous_week"] is None:
        lines.append("No previous week stored.")
    else:
        lines += [f"- In: {e['pair']} (rank {e['rank']})" for e in r["entered"]]
        lines += [f"- Out: {e['pair']} ({', '.join(e['reasons'])})" for e in r["left"]]
        if not r["entered"] and not r["left"]:
            lines.append("No change.")
    lines += ["", "## Failures per criterion", "", "| Criterion | Pairs |", "|---|---:|"]
    lines += [f"| {k} | {v} |" for k, v in r["failures"].items()]
    lines += ["", "## Not selected", ""]
    for e in r["excluded"]:
        extra = f" — {e['notice']}" if e["notice"] else ""
        lines.append(f"- {e['pair']}: {', '.join(e['reasons'])}{extra}")
    if not r["excluded"]:
        lines.append("None.")
    lines += ["", "## Notes", ""]
    lines += [f"- {n}" for n in r["notes"]]
    return "\n".join(lines) + "\n"
