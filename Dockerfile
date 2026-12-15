# ckksml in a container: the way to use it on macOS and on Windows without WSL (the openfhe package on PyPI is
# built for Ubuntu 24.04, x86-64, CPython 3.12). On Apple silicon the image runs under emulation.
#
#   docker build -t ckksml .
#   docker run --rm -it -v "$PWD:/work" ckksml python my_script.py
FROM ubuntu:24.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH PYTHONDONTWRITEBYTECODE=1

RUN pip install --no-cache-dir "openfhe==1.6.1.0.24.4" \
    && lib="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/openfhe/lib" \
    && if [ -e "$lib/libgomp.so" ] && [ ! -e "$lib/libgomp.so.1" ]; then ln -s libgomp.so "$lib/libgomp.so.1"; fi

COPY . /src
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu "/src[xgboost,torch]" \
    && python -c "import ckksml.sklearn, ckksml.xgboost, ckksml.torch; print('ckksml', __import__('ckksml').__version__)"

WORKDIR /work
CMD ["python3"]
