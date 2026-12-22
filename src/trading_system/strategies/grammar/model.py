"""The grammar document (``GRAMMAR_VERSION`` 1.0): strict pydantic models and validators.

A hypothesis is data: one entry trigger plus 0-3 confirmations, filters, a stop, exits and
parameters with ranges, with a mandatory mechanism, market state, sources and evidence label.
Every block name, argument and feature is checked against the block library and the state
feature registry, so a document that loads can always be compiled.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

import trading_system.features.state  # noqa: F401  (registers the state features)
from trading_system.domain.enums import VOLATILITY_LABELS, RegimeLabel
from trading_system.domain.versions import SemVer, Slug
from trading_system.features.state.registry import FEATURES
from trading_system.strategies.blocks import BLOCKS, ArgSpec

GRAMMAR_VERSION = "1.0"


def _library_dir() -> Path:
    """The shipped specs. In an image the package is installed in site-packages and config/
    sits at /freqtrade/config (the rule of ``integrations.freqtrade.launch._config_dir``,
    which this package must not import); a source checkout uses <repo>/config."""
    config = Path(os.environ.get("TRADING_SYSTEM_CONFIG_DIR", "/freqtrade/config"))
    if not config.is_dir():
        config = Path(__file__).resolve().parents[4] / "config"
    return config / "strategies" / "grammar"


LIBRARY_DIR = _library_dir()

# "owner decision" is absent on purpose: a research session cannot make one.
EvidenceLabel = Literal["verified fact", "recommendation", "assumption", "open question"]
Kind = Literal["trigger", "confirmation", "filter", "stop", "exit"]
ParamName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Source(_Strict):
    title: str = Field(min_length=1, max_length=200)
    url: HttpUrl | None = None
    citation: str | None = Field(default=None, min_length=1, max_length=500)
    accessed: date

    @model_validator(mode="after")
    def _one_locator(self) -> Source:
        if self.url is None and self.citation is None:
            raise ValueError("a source needs a url or a citation (one of url/citation)")
        return self


class Condition(_Strict):
    feature: str
    op: Literal["<", "<=", ">", ">=", "==", "!="]
    value: Annotated[float, Field(strict=True, allow_inf_nan=False)]

    @model_validator(mode="after")
    def _known_feature(self) -> Condition:
        if self.feature not in FEATURES:
            raise ValueError(f"unknown state feature {self.feature!r}")
        return self


class MarketState(_Strict):
    regimes: list[RegimeLabel] = Field(min_length=1)
    conditions: list[Condition] = Field(default_factory=list, max_length=5)
    description: str = Field(min_length=20, max_length=1000)

    @model_validator(mode="after")
    def _unique(self) -> MarketState:
        if len(set(self.regimes)) != len(self.regimes):
            raise ValueError("regimes must be unique")
        if VOLATILITY_LABELS.intersection(self.regimes):
            raise ValueError(
                "volatility labels are a separate axis (D-87); use a volatility feature condition"
            )
        return self


class BlockRef(_Strict):
    block: str
    args: dict[str, float | str] = Field(default_factory=dict)


class Entry(_Strict):
    trigger: BlockRef
    confirmations: list[BlockRef] = Field(default_factory=list, max_length=3)


class ParamRange(_Strict):
    default: float
    min: float
    max: float

    @model_validator(mode="after")
    def _ordered(self) -> ParamRange:
        if not self.min <= self.default <= self.max:
            raise ValueError(f"default {self.default} outside [{self.min}, {self.max}]")
        return self


def _check_ref(ref: BlockRef, kind: Kind, params: Mapping[str, ParamRange]) -> None:
    block = BLOCKS.get(ref.block)
    if block is None:
        raise ValueError(f"unknown block {ref.block!r}")
    if block.kind != kind:
        raise ValueError(f"block {ref.block!r} has kind {block.kind!r}, the slot needs {kind!r}")
    unknown = set(ref.args) - set(block.args)
    if unknown:
        raise ValueError(f"block {ref.block!r}: unknown args {sorted(unknown)}")
    for name, spec in block.args.items():
        if name not in ref.args and spec.default is None:
            raise ValueError(f"block {ref.block!r}: arg {name!r} is required")
    for name, value in ref.args.items():
        spec = block.args[name]
        if not isinstance(value, str):
            _check_literal(ref.block, name, spec, value)
            continue
        if not value.startswith("$"):
            raise ValueError(f"block {ref.block!r}: arg {name!r} must be a number or '$param'")
        ref_name = value[1:]
        rng = params.get(ref_name)
        if rng is None:
            raise ValueError(f"block {ref.block!r}: arg {name!r} refers to unknown param {value!r}")
        if spec.kind == "int" and not all(
            float(v).is_integer() for v in (rng.default, rng.min, rng.max)
        ):
            raise ValueError(
                f"param {ref_name!r} feeds the int arg {ref.block}.{name}: its default, min "
                f"and max must be whole numbers"
            )
        if rng.min < spec.min or rng.max > spec.max:
            raise ValueError(
                f"param {ref_name!r} range [{rng.min}, {rng.max}] is outside the bounds "
                f"[{spec.min}, {spec.max}] of {ref.block}.{name}"
            )


def int_params(doc: GrammarSpec) -> frozenset[str]:
    """Names of the parameters that feed an int-kind block argument."""
    refs = [doc.entry.trigger, *doc.entry.confirmations, *doc.filters, doc.stop, *doc.exits]
    return frozenset(
        v[1:]
        for ref in refs
        for name, v in ref.args.items()
        if isinstance(v, str) and BLOCKS[ref.block].args[name].kind == "int"
    )


def _check_literal(block: str, name: str, spec: ArgSpec, value: float) -> None:
    if not spec.min <= value <= spec.max:
        raise ValueError(f"{block}.{name}={value} is outside the bounds [{spec.min}, {spec.max}]")
    if spec.kind == "int" and float(value) != int(value):
        raise ValueError(f"{block}.{name}={value} must be a whole number")


class GrammarSpec(_Strict):
    grammar: Literal["1.0"]
    key: Slug
    name: str = Field(min_length=1, max_length=100)
    version: SemVer
    description: str = Field(min_length=1, max_length=2000)
    mechanism: str = Field(min_length=40, max_length=2000)
    market_state: MarketState
    sources: list[Source] = Field(min_length=1)
    evidence_label: EvidenceLabel
    entry: Entry
    filters: list[BlockRef] = Field(default_factory=list, max_length=5)
    stop: BlockRef
    exits: list[BlockRef] = Field(min_length=1)
    params: dict[ParamName, ParamRange] = Field(min_length=1)

    @model_validator(mode="after")
    def _blocks_and_params(self) -> GrammarSpec:
        _check_ref(self.entry.trigger, "trigger", self.params)
        for c in self.entry.confirmations:
            _check_ref(c, "confirmation", self.params)
        for f in self.filters:
            _check_ref(f, "filter", self.params)
        _check_ref(self.stop, "stop", self.params)
        for e in self.exits:
            _check_ref(e, "exit", self.params)
        names = [e.block for e in self.exits]
        if len(set(names)) != len(names):
            raise ValueError("duplicate exit block")
        stops = [e for e in self.exits if e.block == "time_stop"]
        if len(stops) != 1 or stops[0].args.get("hours") != "$max_hours":
            raise ValueError("exactly one time_stop exit with hours = '$max_hours' is required")
        return self


def load_spec(path: Path) -> GrammarSpec:
    """Parse one JSON spec file (data only: nothing in it is imported or executed)."""
    return GrammarSpec.model_validate_json(Path(path).read_bytes())


def canonical_json(doc: GrammarSpec) -> bytes:
    """Sorted keys, no spaces: the byte string the spec hash is computed over."""
    data = doc.model_dump(mode="json")
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def family_key(doc: GrammarSpec) -> str:
    """The spec's definition, verbatim: the entry-trigger block type and the sorted set of
    unique filter block types. Parameters, confirmations, market-state conditions, the stop
    and the exits do not matter."""
    filters = sorted({f.block for f in doc.filters})
    return f"trigger={doc.entry.trigger.block}|filters={','.join(filters)}"


def library() -> dict[str, GrammarSpec]:
    """The shipped specs in ``config/strategies/grammar``, by key. A missing folder or one
    without a spec file raises ``FileNotFoundError`` (fail closed: an empty library would
    silently change families and let an inbox spec take a shipped key)."""
    if not LIBRARY_DIR.is_dir():
        raise FileNotFoundError(f"grammar library folder {LIBRARY_DIR} is missing")
    paths = sorted(LIBRARY_DIR.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"grammar library folder {LIBRARY_DIR} has no spec files")
    specs = [load_spec(p) for p in paths]
    return {s.key: s for s in specs}
