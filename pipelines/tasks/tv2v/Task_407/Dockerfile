# syntax=docker/dockerfile:1
FROM python:3.12.11-slim-bookworm@sha256:c00fc7b44d844b6da22861ec24af43968a5200eac4ec607b4725d585165d6b49

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONHASHSEED=0
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

COPY requirements.lock.txt /tmp/task407-requirements.lock.txt
RUN python3 -m pip install --no-cache-dir --no-compile --no-deps --require-hashes \
      --requirement /tmp/task407-requirements.lock.txt \
    && python3 - <<'PY'
import hashlib
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy
import PIL

binary = Path(imageio_ffmpeg.get_ffmpeg_exe())
assert PIL.__version__ == "11.3.0"
assert numpy.__version__ == "2.2.6"
assert cv2.__version__ == "4.12.0"
assert imageio_ffmpeg.__version__ == "0.6.0"
assert hashlib.sha256(binary.read_bytes()).hexdigest() == (
    "e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99"
)
PY

LABEL org.opencontainers.image.title="Task_407 analytical circuit connectivity generator"
LABEL org.opencontainers.image.source="https://github.com/hokindeng/omni-reason"
