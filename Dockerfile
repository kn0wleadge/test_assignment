FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    WB_USE_BROWSER_SESSION=true \
    WB_HEADLESS=false

WORKDIR /app

# App + browser extra (curl_cffi + Playwright) first, for better layer caching.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[browser]"

# Chromium + all its OS libraries.
RUN python -m playwright install --with-deps chromium
# xvfb (virtual display) + xauth (xvfb-run needs it) so headed Chromium — which
# clears WB's JS challenge far better than headless — runs without a monitor.
# tini = PID 1 that reaps Chromium's child processes; WITHOUT it headed Chromium
# leaves zombies and wedges/hangs (the root cause of the in-container hangs).
RUN apt-get update \
    && apt-get install -y --no-install-recommends xvfb xauth tini \
    && rm -rf /var/lib/apt/lists/*

# tini as PID 1 (reaps zombies) — makes headed Chromium stable without `--init`.
ENTRYPOINT ["/usr/bin/tini", "--"]
# Headed Chromium needs a display; xvfb-run starts a throwaway virtual X server.
# python -u keeps logs unbuffered through xvfb-run (so progress streams live).
CMD ["xvfb-run", "--server-args=-screen 0 1920x1080x24", "-a", "python", "-u", "-m", "src.main"]
