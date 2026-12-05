FROM rust:1.100.0-slim@sha256:24516ae4487ab804e3db145c93f7240e58e225587ab9b7c62ea31a218727bf67 AS rust-toolchain
FROM python:3.15.2-slim@sha256:65a65fc7b30b06cb6df4930fd4650697cb23f4c2698ab81fc87e4b031bc36928 AS build-source
COPY --from=rust-toolchain /usr/local/cargo /usr/local/cargo
COPY --from=rust-toolchain /usr/local/rustup /usr/local/rustup
ENV CARGO_HOME=/usr/local/cargo RUSTUP_HOME=/usr/local/rustup
ENV PATH=/usr/local/cargo/bin:$PATH
COPY --from=ghcr.io/astral-sh/uv:latest@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af /uv /bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends build-essential pkg-config && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml uv.lock Cargo.toml Cargo.lock README.md LICENSE THIRD-PARTY-LICENSES ./
COPY rust/ rust/
COPY bindings/python/ bindings/python/
ENV CARGO_BUILD_JOBS=2
FROM rust:1.100.0-slim-trixie@sha256:6f14b2b4b278ec0d50aa1d69541c304ce0f95e0f6268487aa9924af1c2e9aebe AS remote-worker-build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential pkg-config && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY Cargo.toml Cargo.lock LICENSE THIRD-PARTY-LICENSES ./
COPY rust/ rust/
ENV CARGO_BUILD_JOBS=2
RUN cargo build --locked --release -p innovate-core --bin innovate-remote-worker

FROM debian:trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0 AS remote-worker
COPY --from=remote-worker-build /app/LICENSE /usr/local/share/doc/innovate/LICENSE
COPY --from=remote-worker-build /app/THIRD-PARTY-LICENSES /usr/local/share/doc/innovate/THIRD-PARTY-LICENSES
COPY --from=remote-worker-build /app/target/release/innovate-remote-worker /usr/local/bin/
USER 65532:65532
ENTRYPOINT ["/usr/local/bin/innovate-remote-worker"]

FROM build-source AS build
RUN uv venv --python /usr/local/bin/python .venv && uv sync --locked --no-dev --no-editable
RUN .venv/bin/python -c 'import sys, innovate; assert sys.version_info[:3] == (3,15,2); print(innovate.capabilities())'

FROM python:3.15.2-slim@sha256:65a65fc7b30b06cb6df4930fd4650697cb23f4c2698ab81fc87e4b031bc36928
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH
CMD ["/bin/bash"]
