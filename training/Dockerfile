FROM ubuntu:26.04@sha256:065aa8626841f16057b78b027b464cd59c4fac36c204c72dcbf48d66f5fa8a96
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y python3 python3-venv curl gnupg libgomp1 ca-certificates
RUN curl -fsSL https://apt.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB \
    | gpg --dearmor -o /usr/share/keyrings/neuron.gpg
RUN . /etc/os-release && echo "deb [signed-by=/usr/share/keyrings/neuron.gpg] https://apt.repos.neuron.amazonaws.com ${VERSION_CODENAME} main" \
    > /etc/apt/sources.list.d/neuron.list
RUN apt-get update && apt-get install -y \
    aws-neuronx-runtime-lib=2.35.33.0-d2725ccb8 \
    aws-neuronx-collectives=2.35.49.0-354ad3064
RUN python3 -m venv /opt/training
RUN /opt/training/bin/pip install --upgrade pip
RUN /opt/training/bin/pip install \
    'torch-neuronx==2.14.3.0.282+dc70ffa' 'torch==2.14.0+cpu' \
    'neuronx-cc==2.28.7631.0+8f7b0cf5' 'nki==0.7.0+37713544100.gfede04bb' \
    'torchvision==0.29.2+cpu' \
    --extra-index-url https://pip.repos.neuron.amazonaws.com \
    --extra-index-url https://download.pytorch.org/whl/cpu
COPY model/cuda-requirements.txt /opt/model-requirements.txt
RUN sed '/^torch/d; /^#/d' /opt/model-requirements.txt > /opt/shared-requirements.txt \
    && /opt/training/bin/pip install -r /opt/shared-requirements.txt \
    && /opt/training/bin/pip check
ENV PATH=/opt/training/bin:$PATH
ENV PYTHONPATH=/workspace/model:/workspace/training
ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /workspace
RUN apt-get update && apt-get install -y libarchive13t64 aws-neuronx-tools=2.33.38.0-f874d5618
ENV PATH=/opt/aws/neuron/bin:$PATH
