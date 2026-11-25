# Bootstrap only the public CA trust bundle from an immutable official image.
FROM python@sha256:9c47360a2a0355e2da18516d0b1c2126ec22c195d2185e97347c9d98398c5bef AS trust
FROM ubuntu@sha256:1e0a86e57d247923571b75e0aaf48a1449cf8c543d51fb3e07a4a7d7bfa79316
COPY --from=trust /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
ENV DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN sed -i 's#http://#https://#g' /etc/apt/sources.list.d/ubuntu.sources \
    && apt-get update --snapshot 20260907T000000Z \
    && apt-get install -y --no-install-recommends --snapshot 20260907T000000Z \
       ca-certificates python3-venv git ffmpeg=7:6.1.1-3ubuntu5 \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv
COPY requirements.lock /opt/requirements.lock
RUN /opt/venv/bin/pip install --disable-pip-version-check --require-hashes -r /opt/requirements.lock \
    && echo 'ed16af623947494a72e284b6eb8ff225f2da22b38b5d5069c2fd4b4ba3384e41  /usr/bin/ffmpeg' | sha256sum -c - \
    && echo '272f6ebc634a63d9c8b4ca68e964119d980f25154e5aa2c35e5487da48e9a58f  /usr/bin/ffprobe' | sha256sum -c -
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /workspace/pipelines/not_ready/Task_493_hmi_vector_magnetic_field_to_aia_171_euv_translation_data-pipeline
# Mount a complete clean producing checkout read-only at /workspace, including
# its .git directory. Code is never copied from a dirty build context at runtime.
ENTRYPOINT ["/opt/venv/bin/python", "scripts/generate.py"]
