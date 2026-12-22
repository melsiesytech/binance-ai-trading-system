"""Vectorised strategy screener (research only).

``data`` builds per-pair analysed frames (features, regime, state columns) and the weekly
universe eligibility; ``engine`` turns a ``StrategySpec`` into simulated trades (standalone
view: every signal, one open trade per pair, unlimited across pairs) under the research cost
model in ``costs`` and the conservative intrabar rule (stop first); ``summary`` reduces trades
to expectancy, its bootstrap lower bound and per-pair / per-regime views.
"""
