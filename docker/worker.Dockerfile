# An example worker image for the Docker backend. The harness stages its own
# worker beside the checkout, so the image needs only Python, git (the worker
# asks git for a commit) and the research code's own dependencies. Pin the base
# by digest and install dependencies from a hashed lock. Build from the
# repository root:
#   docker build -t research-worker -f docker/worker.Dockerfile .
FROM python:3.14-slim@sha256:03d49e06b761277805c529646a538515c22d7b1e2240fc62b704b0e027a2ae2e
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
COPY docker/worker-requirements.lock /tmp/worker-requirements.lock
RUN pip install --no-cache-dir --require-hashes -r /tmp/worker-requirements.lock \
    && rm /tmp/worker-requirements.lock
