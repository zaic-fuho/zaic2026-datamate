# zaic2026_datamate_fuho:final — layout per the organizers' Docker guideline (/code/predict.sh entry point).
# Base: the official SGLang release image whose pinned stack matches our patched SGLang clone (torch 2.14.1,
# CUDA 13.0, flashinfer 0.7.2; clone 0.5.24.dev674 = v0.5.23 dependencies); its kernels cover the RTX 5090 (sm_120).
# Build context = the directory image/stage.sh writes. Weights first, code last, so code edits rebuild fast.
FROM docker.io/lmsysorg/sglang:v0.5.23-cu130
ENTRYPOINT []
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PIP_NO_CACHE_DIR=1 TRITON_CACHE_DIR=/root/.cache/triton
RUN apt-get update && apt-get install -y --no-install-recommends bubblewrap ninja-build build-essential curl python3-venv \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /code
COPY code/models/ /code/models/
# The image's own environment (/opt/sglang) is used as is: /code/.venv points at it, our patched SGLang replaces
# the image's editable copy (--no-deps: no version changes) and only the missing packages are added.
COPY code/sglang/ /code/sglang/
RUN ln -s /opt/sglang /code/.venv \
    && (/opt/sglang/bin/python -m pip --version > /dev/null 2>&1 || /opt/sglang/bin/python -m ensurepip) \
    && SGLANG_BUILD_RUST_EXTS=none /opt/sglang/bin/python -m pip install --no-deps -e /code/sglang/python
COPY code/requirements.txt /code/requirements.txt
RUN /opt/sglang/bin/python -m pip install -r /code/requirements.txt
COPY code/bin/ /code/bin/
RUN ln -s /code/bin/codex-exec /opt/sglang/bin/codex-exec && ln -s "$(command -v bwrap)" /opt/sglang/bin/bwrap
# JIT kernels (flashinfer top-k for the DFlash2 selector, Triton) prebuilt on an RTX 5090, so the offline run does
# not compile them at startup.
COPY jitcache/ /root/.cache/
COPY code/third_party/ /code/third_party/
COPY code/training_code/ /code/training_code/
COPY code/src/ /code/src/
COPY code/predict.sh code/README.md /code/
RUN chmod +x /code/predict.sh \
    && cd / && /code/.venv/bin/python -c "import sglang, torch, pandas, duckdb, openpyxl; assert sglang.__file__.startswith('/code/sglang'), sglang.__file__; print('sglang', sglang.__file__, 'torch', torch.__version__, torch.version.cuda)"
CMD ["bash", "/code/predict.sh"]
