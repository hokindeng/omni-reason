# syntax=docker/dockerfile:1
FROM python:3.12.11-slim-bookworm@sha256:c00fc7b44d844b6da22861ec24af43968a5200eac4ec607b4725d585165d6b49

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONHASHSEED=0
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

COPY requirements.lock.txt /tmp/task409-requirements.lock.txt
RUN python3 -m pip install --no-cache-dir --no-compile --no-deps --require-hashes \
      --requirement /tmp/task409-requirements.lock.txt \
    && python3 - <<'PY'
import hashlib
import imageio_ffmpeg
import PIL
from pathlib import Path

binary = Path(imageio_ffmpeg.get_ffmpeg_exe())
assert PIL.__version__ == "11.3.0"
assert imageio_ffmpeg.__version__ == "0.6.0"
assert hashlib.sha256(binary.read_bytes()).hexdigest() == "e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99"
PY

LABEL org.opencontainers.image.title="Task_409 analytical communicating-vessels generator"
LABEL org.opencontainers.image.source="https://github.com/hokindeng/omni-reason"
