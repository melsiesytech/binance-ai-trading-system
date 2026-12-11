"""Baseline strategy library (STRATEGY_ENGINE_SPECIFICATION.md, STRATEGY_BASELINES.md).

Strategies are pure: they never import Freqtrade, read wallets, size positions or place
orders. They emit entry signals with a stop (and optional target) and decide exits.
"""
