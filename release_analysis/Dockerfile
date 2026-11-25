FROM --platform=linux/amd64 python:3.12.11-slim@sha256:0b29ab9e420820f53d1cd5ce0157dfe07bea8a7cff5b4754d6d95c07b0e5bc47

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=0 \
    PYTHONNOUSERSITE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    SOURCE_DATE_EPOCH=0 \
    TZ=UTC

WORKDIR /opt/routing-oracle-dependencies
COPY requirements.lock ./
RUN python -m pip install --require-hashes --only-binary=:all: -r requirements.lock

WORKDIR /workspace/release_analysis
USER 65532:65532
ENTRYPOINT ["python", "-I", "-B", "-c", "import sys; sys.path.insert(0, '/workspace/release_analysis/src'); from routing_oracle_audit.cli import main; raise SystemExit(main())"]
