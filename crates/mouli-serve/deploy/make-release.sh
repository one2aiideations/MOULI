#!/bin/sh
# Assemble a mouli-serve release from a built binary:
#
#   mouli-serve-<VERSION>-linux-<ARCH>/
#     mouli-serve                 the static binary
#     README.md                   install and run (deploy/README.md)
#     mouli-serve.service  mouli-serve.conf.example  Caddyfile.example
#     docs/API.md  docs/openapi.yaml
#     LICENSE  SECURITY.md  CHANGELOG.md
#     SHA256SUMS                  every file above, checked with `sha256sum -c SHA256SUMS`
#   mouli-serve-<VERSION>-linux-<ARCH>.tar.gz   and   .tar.gz.sha256
#
#   crates/mouli-serve/deploy/make-release.sh BINARY OUTPUT_DIR [VERSION] [ARCH]
#
# VERSION defaults to the version in crates/mouli-serve/Cargo.toml; ARCH to `uname -m`.
# Run it from the repository root. Needs tar and sha256sum. FORCE=1 replaces an existing folder.
set -eu
BIN="${1:-}"
OUT="${2:-}"
[ -n "$BIN" ] && [ -n "$OUT" ] || { echo "usage: $0 BINARY OUTPUT_DIR [VERSION] [ARCH]" >&2; exit 2; }
[ -x "$BIN" ] || { echo "make-release: $BIN is not an executable file" >&2; exit 1; }
DEPLOY=crates/mouli-serve/deploy
[ -f "$DEPLOY/README.md" ] || { echo "make-release: run this from the repository root" >&2; exit 1; }
VERSION="${3:-$(sed -n 's/^version = "\(.*\)"/\1/p' crates/mouli-serve/Cargo.toml | head -1)}"
ARCH="${4:-$(uname -m)}"
NAME="mouli-serve-$VERSION-linux-$ARCH"
DIR="$OUT/$NAME"
if [ -e "$DIR" ] || [ -e "$DIR.tar.gz" ]; then
  [ "${FORCE:-}" = 1 ] || { echo "make-release: $DIR already exists (FORCE=1 replaces it)" >&2; exit 1; }
  rm -rf "$DIR" "$DIR.tar.gz" "$DIR.tar.gz.sha256"
fi
mkdir -p "$DIR/docs"
cp "$BIN" "$DIR/mouli-serve"
chmod 0755 "$DIR/mouli-serve"
cp "$DEPLOY/README.md" "$DIR/README.md"
cp "$DEPLOY/mouli-serve.service" "$DEPLOY/mouli-serve.conf.example" "$DEPLOY/Caddyfile.example" "$DIR/"
cp docs/API.md docs/openapi.yaml "$DIR/docs/"
cp LICENSE SECURITY.md CHANGELOG.md "$DIR/"
# The binary must report the version the folder is named for.
GOT="$("$DIR/mouli-serve" --version 2>/dev/null || true)"
case "$GOT" in
  "mouli-serve $VERSION") ;;
  *) echo "make-release: the binary says '$GOT', not 'mouli-serve $VERSION'" >&2; rm -rf "$DIR"; exit 1 ;;
esac
(cd "$DIR" && find . -type f ! -name SHA256SUMS | sort | sed 's|^\./||' | xargs sha256sum > SHA256SUMS)
(cd "$OUT" && tar --sort=name --owner=0 --group=0 --numeric-owner --mtime='2026-01-01 00:00:00' -czf "$NAME.tar.gz" "$NAME")
(cd "$OUT" && sha256sum "$NAME.tar.gz" > "$NAME.tar.gz.sha256")
echo "$OUT/$NAME.tar.gz"
cat "$OUT/$NAME.tar.gz.sha256"
