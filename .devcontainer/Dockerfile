FROM mcr.microsoft.com/devcontainers/python:3.13

# Install system dependencies for CGAL C++ extensions and geospatial libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libcgal-dev \
    libboost-dev \
    libgmp-dev \
    libmpfr-dev \
    libgdal-dev \
    gdal-bin \
    libgeos-dev \
    libproj-dev \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv using the official image. Pinned on purpose: a floating :latest
# changes the resolver between image builds, and a uv that rejects the current
# uv.lock revision re-resolves the whole dependency set unasked.
COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /uvx /bin/

# Keep container virtualenv isolated in container user home to prevent host-mount collisions
ENV UV_PROJECT_ENVIRONMENT=/home/vscode/.venv
ENV PATH="/home/vscode/.venv/bin:${PATH}"
ENV UV_LINK_MODE=copy
