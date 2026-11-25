# syntax=docker/dockerfile:1.7
FROM kubricdockerhub/kubruntu@sha256:a4152c8066ffbd7bd303e4ea79c3ce250f190368cb07479fb6763308f165a17f

ARG KUBRIC_COMMIT=95aff56981844efaf2f3fc0bd419d25d661f0a93
ARG TAPNET_COMMIT=c2cbab81cc06092b5f05bfe2da7bfec54e2079c9
ARG SOURCE_DATE_EPOCH=1784757186

RUN git init /opt/kubric \
    && git -C /opt/kubric remote add origin https://github.com/google-research/kubric.git \
    && git -C /opt/kubric fetch --depth 1 origin "$KUBRIC_COMMIT" \
    && git -C /opt/kubric checkout --detach FETCH_HEAD \
    && test "$(git -C /opt/kubric rev-parse HEAD)" = "$KUBRIC_COMMIT" \
    && printf '%s\n' "$KUBRIC_COMMIT" > /opt/kubric/TASK307_PINNED_COMMIT \
    && find /opt/kubric/.git -depth -delete \
    && find /opt/kubric -exec touch -h --date="@$SOURCE_DATE_EPOCH" {} + \
    && touch -h --date="@$SOURCE_DATE_EPOCH" /opt

RUN git init /opt/tapnet \
    && git -C /opt/tapnet remote add origin https://github.com/google-deepmind/tapnet.git \
    && git -C /opt/tapnet fetch --depth 1 origin "$TAPNET_COMMIT" \
    && git -C /opt/tapnet checkout --detach FETCH_HEAD \
    && test "$(git -C /opt/tapnet rev-parse HEAD)" = "$TAPNET_COMMIT" \
    && printf '%s\n' "$TAPNET_COMMIT" > /opt/tapnet/TASK307_PINNED_COMMIT \
    && find /opt/tapnet/.git -depth -delete \
    && find /opt/tapnet -exec touch -h --date="@$SOURCE_DATE_EPOCH" {} + \
    && touch -h --date="@$SOURCE_DATE_EPOCH" /opt

ENV PYTHONPATH=/opt/task307-python:/opt/kubric:/opt/tapnet
ENV PYTHONDONTWRITEBYTECODE=1
ENV MPLCONFIGDIR=/opt/task307-matplotlib-cache
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

RUN --mount=type=bind,source=requirements.lock.txt,target=/tmp/task307-requirements.lock.txt,readonly \
    python3 -m pip install --no-cache-dir --no-compile --no-deps \
    --target /opt/task307-python \
    --requirement /tmp/task307-requirements.lock.txt \
    && find /opt/task307-python -exec touch -h --date="@$SOURCE_DATE_EPOCH" {} + \
    && python3 -m pip check \
    && if test -d /root/.cache/pip/selfcheck; then find /root/.cache/pip/selfcheck -depth -delete; fi \
    && touch -h --date="@$SOURCE_DATE_EPOCH" /opt /root /tmp

RUN python3 -c "import bpy, matplotlib, mediapy, numpy, tensorflow, tensorflow_addons, tensorflow_datasets, tensorflow_graphics; assert bpy.app.version_string == '2.93.4 Release Candidate'; assert numpy.__version__ == '1.21.5'; assert matplotlib.__version__ == '3.5.3'; assert tensorflow.__version__ == '2.8.0'; assert tensorflow_datasets.__version__ == '4.5.2'; assert tensorflow_addons.__version__ == '0.16.1'" \
    && if test -d "$MPLCONFIGDIR"; then find "$MPLCONFIGDIR" -depth -delete; fi \
    && touch -h --date="@$SOURCE_DATE_EPOCH" /opt /root /tmp

ENV TF_CPP_MIN_LOG_LEVEL=3

LABEL org.opencontainers.image.title="Task_307 Kubric point trajectory generator"
LABEL org.opencontainers.image.source="https://github.com/hokindeng/omni-reason"
