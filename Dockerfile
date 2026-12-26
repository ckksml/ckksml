# ckksml in a container, for x86-64 and ARM64: the way to use it on macOS (Apple silicon included) and on Windows
# without WSL. The published image is ghcr.io/kanokobo/ckksml; to build it yourself:
#
#   docker build -t ckksml .
#   docker run --rm -it -v "$PWD:/work" ckksml python my_script.py
#
# On x86-64, OpenFHE comes from its PyPI package (built for Ubuntu 24.04 and CPython 3.12). On ARM64 there is no
# such package, so OpenFHE and its Python bindings are compiled from source, which takes a few minutes (about 4
# with 4 cores). BUILD_JOBS limits the parallel compile jobs when Docker has little memory (about 2 GB per job).
ARG TARGETARCH

# Canonical's Ubuntu image from the public AWS registry, the same image as ubuntu:24.04 on Docker Hub
FROM public.ecr.aws/ubuntu/ubuntu:24.04 AS base
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH PYTHONDONTWRITEBYTECODE=1

FROM base AS openfhe-amd64
RUN pip install --no-cache-dir "openfhe==1.6.1.0.24.4" \
    && lib="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/openfhe/lib" \
    && if [ -e "$lib/libgomp.so" ] && [ ! -e "$lib/libgomp.so.1" ]; then ln -s libgomp.so "$lib/libgomp.so.1"; fi

FROM base AS openfhe-arm64
ARG OPENFHE_VERSION=v1.6.1
ARG OPENFHE_PYTHON_VERSION=v1.6.1.0
ARG BUILD_JOBS
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake git ca-certificates python3-dev \
    && pip install --no-cache-dir "pybind11[global]>=2.12" numpy \
    && jobs="${BUILD_JOBS:-$(nproc)}" \
    && git clone --depth 1 --branch "$OPENFHE_VERSION" https://github.com/openfheorg/openfhe-development.git /tmp/openfhe \
    && cmake -S /tmp/openfhe -B /tmp/openfhe/build -DCMAKE_BUILD_TYPE=Release \
         -DBUILD_UNITTESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF \
    && cmake --build /tmp/openfhe/build -j "$jobs" \
    && cmake --install /tmp/openfhe/build \
    && git clone --depth 1 --branch "$OPENFHE_PYTHON_VERSION" https://github.com/openfheorg/openfhe-python.git /tmp/openfhe-python \
    && cmake -S /tmp/openfhe-python -B /tmp/openfhe-python/build -DCMAKE_BUILD_TYPE=Release \
         -DPYTHON_EXECUTABLE_PATH=/opt/venv/bin/python \
    && cmake --build /tmp/openfhe-python/build -j "$jobs" \
    && cmake --install /tmp/openfhe-python/build \
    && ldconfig \
    && pip uninstall -y pybind11 \
    && rm -rf /tmp/openfhe /tmp/openfhe-python \
    && apt-get purge -y --auto-remove build-essential cmake git python3-dev \
    && rm -rf /var/lib/apt/lists/* \
    && python -c "import openfhe; print('openfhe', openfhe.__file__)"

FROM openfhe-${TARGETARCH}
LABEL org.opencontainers.image.source="https://github.com/kanokobo/ckksml" \
      org.opencontainers.image.description="ckksml: encrypted inference for scikit-learn, XGBoost and PyTorch models with CKKS (OpenFHE)" \
      org.opencontainers.image.licenses="BSD-3-Clause"
COPY . /src
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu "/src[xgboost,torch]" \
    && python -c "import ckksml.sklearn, ckksml.xgboost, ckksml.torch; print('ckksml', __import__('ckksml').__version__)"

WORKDIR /work
CMD ["python3"]
