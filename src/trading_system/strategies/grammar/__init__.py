"""Rule-block grammar: strategies as JSON data over the shared blocks (``strategies/blocks``).

A spec is parsed by pydantic only (never imported or executed) and compiled to a
``StrategySpec``. ``model`` defines and validates the document, ``compile`` turns it into a
strategy and a registry item.
"""

from trading_system.strategies.grammar.compile import MissingFeatureError

__all__ = ["MissingFeatureError"]
