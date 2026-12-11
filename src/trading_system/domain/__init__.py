"""Core domain records (docs/ARCHITECTURE.md, "Core data models").

Pure: pydantic models and lifecycle rules only. No database, network or Freqtrade.
Every ledger record is frozen; a change of state is a new record.
"""
