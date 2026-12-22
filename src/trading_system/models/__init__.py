"""Read-only loading and evaluation of trained models on the trading path (Phase 12).

Training lives in ``trading_system.research.ml``; nothing here imports it. A model is a
canonical JSON file checked against its ledger record on every load, never an executable
format.
"""
