# ckksml in a container, for x86-64 and ARM64, with its three CKKS backends, XGBoost and PyTorch: for systems the
# wheels do not cover, or to keep an environment fixed. The published image is ghcr.io/kanokobo/ckksml; to build it
# yourself:
#
#   docker build -t ckksml .
#   docker run --rm -it -v "$PWD:/work" ckksml python my_script.py

# Canonical's Ubuntu image from the public AWS registry, the same as ubuntu:24.04 on Docker Hub. If the registry
# refuses (429, too many requests): --build-arg BASE_IMAGE=ubuntu:24.04
ARG BASE_IMAGE=public.ecr.aws/ubuntu/ubuntu:24.04
FROM ${BASE_IMAGE}
LABEL org.opencontainers.image.source="https://github.com/kanokobo/ckksml" \
      org.opencontainers.image.description="ckksml: encrypted inference for scikit-learn, XGBoost and PyTorch models with CKKS homomorphic encryption" \
      org.opencontainers.image.licenses="BSD-3-Clause"
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH PYTHONDONTWRITEBYTECODE=1
COPY . /src
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu "/src[all-backends,xgboost,torch]" \
    && python -c "import ckksml.sklearn, ckksml.xgboost, ckksml.torch; print('ckksml', __import__('ckksml').__version__)"

WORKDIR /work
CMD ["python3"]
