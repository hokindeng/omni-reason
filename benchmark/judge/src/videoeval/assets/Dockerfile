FROM python:3.12.12-slim-bookworm
# Fixed Debian snapshot plus hashed Python requirements make rebuilds auditable.
RUN printf 'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian/20261001T000000Z bookworm main\n' > /etc/apt/sources.list \
    && rm -f /etc/apt/sources.list.d/debian.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /opt/requirements.txt
RUN pip install --no-cache-dir --require-hashes -r /opt/requirements.txt \
    && useradd --uid 1000 --create-home agent
USER 1000:1000
WORKDIR /work
CMD ["sleep", "infinity"]
