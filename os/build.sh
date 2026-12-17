#!/bin/sh
# Build the MOULI x86_64 image with Buildroot.
#   os/build.sh [BUILDROOT_DIR] [OUTPUT_DIR]
# Env: MOULI_MODEL=/path/model.gguf to bake a model into the image.
#      MOULI_JOBS=N limits parallel compile jobs (default: all cores; llama.cpp needs about 1.5 GB per job).
# moulid (the Rust init, crates/moulid) is built here as a static musl binary and installed by the
# Buildroot post-build script; Buildroot itself only builds the kernel, libc and llama.cpp.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
BR="${1:-$HERE/../.buildroot}"
OUT="${2:-$HERE/../.mouli-out}"
BR_VERSION="${BR_VERSION:-2026.02.3}"
ROOT="$(cd "$HERE/.." && pwd)"
TARGET="x86_64-unknown-linux-musl"
cargo build --release --locked -p moulid --target "$TARGET" --manifest-path "$ROOT/Cargo.toml"
MOULID_BIN="${CARGO_TARGET_DIR:-$ROOT/target}/$TARGET/release/moulid"
[ -x "$MOULID_BIN" ] || { echo "moulid build failed: $MOULID_BIN missing"; exit 1; }
export MOULID_BIN
# The model server and the Rust command-line tools ride along in /usr/bin. They are not started at
# boot yet (moulid still runs the llama.cpp server); they are there to be run by hand, and the
# image check proves they build static and fit.
cargo build --release --locked -p mouli-serve -p mouli-coreutils -p mouli-mesh --target "$TARGET" --manifest-path "$ROOT/Cargo.toml"
MOULI_SERVE_BIN="${CARGO_TARGET_DIR:-$ROOT/target}/$TARGET/release/mouli-serve"
MOULI_CORE_BIN="${CARGO_TARGET_DIR:-$ROOT/target}/$TARGET/release/mouli-core"
MOULI_MESH_BIN="${CARGO_TARGET_DIR:-$ROOT/target}/$TARGET/release/mouli-meshd"
[ -x "$MOULI_SERVE_BIN" ] && [ -x "$MOULI_CORE_BIN" ] && [ -x "$MOULI_MESH_BIN" ] || { echo "mouli-serve / mouli-core / mouli-meshd build failed"; exit 1; }
export MOULI_SERVE_BIN MOULI_CORE_BIN MOULI_MESH_BIN
if [ "${MOULI_GPU:-0}" = 1 ]; then
    # The static server cannot load a graphics driver, so the GPU image also carries one linked
    # to the C library (built here, checked in post-build.sh against the image's glibc).
    cargo build --release --locked -p mouli-serve --features gpu --target x86_64-unknown-linux-gnu --manifest-path "$ROOT/Cargo.toml"
    MOULI_SERVE_GPU_BIN="${CARGO_TARGET_DIR:-$ROOT/target}/x86_64-unknown-linux-gnu/release/mouli-serve"
    [ -x "$MOULI_SERVE_GPU_BIN" ] || { echo "mouli-serve (gpu) build failed"; exit 1; }
    export MOULI_SERVE_GPU_BIN
fi
if [ ! -d "$BR" ]; then
    git clone --depth 1 --branch "$BR_VERSION" https://github.com/buildroot/buildroot "$BR"
fi
make -C "$BR" BR2_EXTERNAL="$HERE/buildroot" O="$OUT" qemu_x86_64_defconfig
cat "$HERE/buildroot/configs/mouli_x86_64.fragment" >> "$OUT/.config"
if [ "${MOULI_GPU:-0}" = 1 ]; then
    # The GPU image: Mesa Vulkan drivers, GPU kernel drivers, firmware, and a second, dynamic
    # server build (below). Replaces the kernel fragment list set by the base fragment.
    sed -i '/^BR2_LINUX_KERNEL_CONFIG_FRAGMENT_FILES=/d' "$OUT/.config"
    cat "$HERE/buildroot/configs/mouli_x86_64_gpu.fragment" >> "$OUT/.config"
fi
make -C "$BR" O="$OUT" olddefconfig
for opt in BR2_PACKAGE_MOULI_LLAMA_CPP BR2_TARGET_ROOTFS_CPIO BR2_INIT_NONE BR2_LINUX_KERNEL_USE_DEFCONFIG BR2_PACKAGE_CA_CERTIFICATES; do
    grep -q "^$opt=y" "$OUT/.config" || { echo "config check failed: $opt"; exit 1; }
done
make -C "$BR" O="$OUT" -j"${MOULI_JOBS:-$(nproc)}"
ls -la "$OUT/images"
