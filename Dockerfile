# Stage 1 only prunes the source tree. The research engine (Phase 10) ships only in
# Dockerfile.research: it is removed here, so no layer of the final image holds its code, and
# the final install holds none of its dependencies (checked by scripts/check_trading_image.py
# in CI).
FROM freqtradeorg/freqtrade:2026.11 AS source
USER root
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN rm -rf src/trading_system/research

FROM freqtradeorg/freqtrade:2026.11
# Our package is installed alongside Freqtrade. Freqtrade's own dependency versions are
# frozen as constraints, so our install can never silently upgrade or downgrade them;
# an incompatibility fails the build instead.
USER ftuser
WORKDIR /freqtrade/trading_system_src
COPY --from=source --chown=ftuser:ftuser /src ./
RUN pip freeze --exclude-editable > /tmp/freqtrade-constraints.txt \
    && pip install --no-cache-dir --user --constraint /tmp/freqtrade-constraints.txt . \
    && rm /tmp/freqtrade-constraints.txt

WORKDIR /freqtrade
# Strategy and reviewed configuration (risk limits, allowlist, Freqtrade dry-run config).
COPY --chown=ftuser:ftuser user_data/strategies /freqtrade/user_data/strategies
COPY --chown=ftuser:ftuser config /freqtrade/config
RUN mkdir -p /freqtrade/user_data/data /freqtrade/user_data/db /freqtrade/user_data/fundamentals \
    /freqtrade/user_data/marketdata /freqtrade/user_data/models
# Lets the guard accept the API server on 0.0.0.0 inside this container only; compose
# publishes it to the host on 127.0.0.1 only.
ENV TRADING_SYSTEM_CONTAINER=1
ENTRYPOINT ["python", "-m", "trading_system"]
CMD ["health"]
