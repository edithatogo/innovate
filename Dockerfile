FROM rust:1.100.1-slim@sha256:ad7ede69a91f2774ba938f9beeb7971568f056854f269b7be7b27cfb4d72062e AS rust-toolchain
FROM python:3.15.3-slim@sha256:0f67aa500f18586fe4e9bb124c4431661e28e5254fddab76027fc8b8fc751b8a AS build-source
COPY --from=rust-toolchain /usr/local/cargo /usr/local/cargo
COPY --from=rust-toolchain /usr/local/rustup /usr/local/rustup
ENV CARGO_HOME=/usr/local/cargo RUSTUP_HOME=/usr/local/rustup
ENV PATH=/usr/local/cargo/bin:$PATH
COPY --from=ghcr.io/astral-sh/uv:latest@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f /uv /bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends build-essential pkg-config && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml uv.lock Cargo.toml Cargo.lock README.md LICENSE THIRD-PARTY-LICENSES ./
COPY rust/ rust/
COPY bindings/python/ bindings/python/
ENV CARGO_BUILD_JOBS=2
FROM rust:1.100.1-slim-trixie@sha256:ad7ede69a91f2774ba938f9beeb7971568f056854f269b7be7b27cfb4d72062e AS remote-worker-build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential pkg-config && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY Cargo.toml Cargo.lock LICENSE THIRD-PARTY-LICENSES ./
COPY rust/ rust/
ENV CARGO_BUILD_JOBS=2
RUN cargo build --locked --release -p innovate-core --bin innovate-remote-worker

FROM debian:trixie-slim@sha256:faa19aad47c2bab02ff384beff2e98af8a452d6a089015a639b502e123d48979 AS remote-worker
COPY --from=remote-worker-build /app/LICENSE /usr/local/share/doc/innovate/LICENSE
COPY --from=remote-worker-build /app/THIRD-PARTY-LICENSES /usr/local/share/doc/innovate/THIRD-PARTY-LICENSES
COPY --from=remote-worker-build /app/target/release/innovate-remote-worker /usr/local/bin/
USER 65532:65532
ENTRYPOINT ["/usr/local/bin/innovate-remote-worker"]

FROM build-source AS build
RUN uv venv --python /usr/local/bin/python .venv && uv sync --locked --no-dev --no-editable
RUN .venv/bin/python -c 'import sys, innovate; assert sys.version_info[:3] == (3,15,2); print(innovate.capabilities())'

FROM python:3.15.3-slim@sha256:0f67aa500f18586fe4e9bb124c4431661e28e5254fddab76027fc8b8fc751b8a
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH
CMD ["/bin/bash"]
