FROM rust:1-slim AS build
WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY src src
COPY benches benches
RUN cargo build --release --bin leadserve

FROM gcr.io/distroless/cc-debian12
COPY --from=build /app/target/release/leadserve /leadserve
COPY model/lightgbm_model.json model/features.json model/drift_baseline.json /model/
ENV MODEL_DIR=/model BIND=0.0.0.0:8080 AUDIT_LOG=/tmp/audit/predictions.jsonl
EXPOSE 8080
USER nonroot
ENTRYPOINT ["/leadserve"]
