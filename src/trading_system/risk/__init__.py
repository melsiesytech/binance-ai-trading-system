"""Deterministic risk engine (docs/RISK_MANAGEMENT_SPECIFICATION.md).

The final authority over every entry. Pure: no database, network, Freqtrade or ML
imports outside ``service``. Nothing here can change a limit.
"""
