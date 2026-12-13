FROM node:22-bookworm-slim AS frontend-build
WORKDIR /build/frontend
ARG VITE_PUBLIC_DEMO=1
ENV VITE_PUBLIC_DEMO=${VITE_PUBLIC_DEMO}
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.14-slim AS python-wheels
WORKDIR /build
COPY backend/requirements-runtime.txt ./requirements-runtime.txt
RUN python -m pip wheel --only-binary=:all: --wheel-dir /wheels -r requirements-runtime.txt

FROM python:3.14-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app:/app/backend \
    APP_ENV=production \
    ARTIFACT_PROFILE=deployment \
    ARTIFACT_ROOT=/app/artifacts \
    FRONTEND_DIST=/app/frontend/dist \
    MPLCONFIGDIR=/tmp/matplotlib \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2
WORKDIR /app
COPY backend/requirements-runtime.txt /tmp/requirements-runtime.txt
COPY --from=python-wheels /wheels /wheels
RUN python -m pip install --no-cache-dir --no-index --find-links=/wheels -r /tmp/requirements-runtime.txt \
    && rm -rf /wheels /tmp/requirements-runtime.txt \
    && groupadd --gid 10001 solar \
    && useradd --uid 10001 --gid solar --create-home solar \
    && mkdir -p /app/artifacts /tmp/matplotlib \
    && chown solar:solar /tmp/matplotlib
COPY backend/app/ /app/backend/app/
COPY ml/ /app/ml/
COPY deployment/start.py /app/start.py
COPY --from=frontend-build /build/frontend/dist/ /app/frontend/dist/
USER 10001:10001
EXPOSE 10000
CMD ["python", "/app/start.py"]

FROM runtime AS demo-build
USER root
COPY scripts/build_public_demo.py /app/scripts/build_public_demo.py
RUN python /app/scripts/build_public_demo.py --work /tmp/demo_work --output /app/demo_artifacts

FROM runtime AS public-demo
ENV ARTIFACT_PROFILE=demo APP_EDITION=public_demo APP_VERSION=1.0.0-rc.1-demo
COPY --from=demo-build --chown=10001:10001 /app/demo_artifacts/ /app/artifacts/
