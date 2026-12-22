"""The ML research track (Phase 12, spec 6.6): labelled in-sample trades, purged and embargoed
walk-forward folds, the model ladder (regularised linear, then gradient-boosted trees) and its
recording as hashed JSON artefacts with raw per-fold adoption evidence.

Research image only: nothing outside this package imports it, and ``lightgbm`` is imported
only inside ``fit.fit_gbt``. Nothing here writes a model status."""
