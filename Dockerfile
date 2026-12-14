# MOULI model server: one static binary in an otherwise empty image.
#
#   docker build -t mouli-serve .
#   docker run --rm -v $PWD/data:/data mouli-serve keygen me /data/keys.txt --tenant acme --user me --role user
#   docker run --rm -p 127.0.0.1:8080:8080 -v $PWD/models:/models:ro -v $PWD/data:/data:ro mouli-serve
FROM rust:1 AS build
RUN rustup target add x86_64-unknown-linux-musl
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
RUN cargo build --release --locked --target x86_64-unknown-linux-musl -p mouli-serve \
 && cp target/x86_64-unknown-linux-musl/release/mouli-serve /mouli-serve

FROM scratch
COPY --from=build /mouli-serve /mouli-serve
USER 10001:10001
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD ["/mouli-serve", "healthcheck", "127.0.0.1:8080"]
ENTRYPOINT ["/mouli-serve"]
CMD ["serve", "--models", "/models", "--keys", "/data/keys.txt", "--bind", "0.0.0.0:8080"]
