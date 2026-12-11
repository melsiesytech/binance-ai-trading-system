FROM freqtradeorg/freqtrade:2026.11

# Our package is installed alongside Freqtrade. Freqtrade's own dependency versions are
# frozen as constraints, so our install can never silently upgrade or downgrade them;
# an incompatibility fails the build instead.
USER ftuser
WORKDIR /freqtrade/trading_system_src
COPY --chown=ftuser:ftuser pyproject.toml README.md ./
COPY --chown=ftuser:ftuser src ./src
RUN pip freeze --exclude-editable > /tmp/freqtrade-constraints.txt \
    && pip install --no-cache-dir --user --constraint /tmp/freqtrade-constraints.txt . \
    && rm /tmp/freqtrade-constraints.txt

WORKDIR /freqtrade
ENTRYPOINT ["python", "-m", "trading_system"]
CMD ["health"]
