#!/bin/sh
# Buildroot post-build: install the Rust moulid as init and add the model, if one was provided.
#   MOULID_BIN   static moulid binary built by os/build.sh (required)
#   MOULI_MODEL  optional GGUF to bake into the image
#   MOULI_RELEASE_VERSION  optional release number, recorded in /etc/mouli-version
set -eu
TARGET_DIR="$1"
if [ -z "${MOULID_BIN:-}" ] || [ ! -x "${MOULID_BIN}" ]; then
    echo "MOULI post-build: MOULID_BIN must point to the built moulid binary" >&2
    exit 1
fi
# Wi-Fi tools, regulatory database and firmware must have been installed into the image.
for f in usr/sbin/wpa_supplicant usr/sbin/wpa_cli usr/sbin/iw; do
    [ -x "${TARGET_DIR}/$f" ] || [ -x "${TARGET_DIR}/${f#usr/}" ] || { echo "MOULI post-build: $f missing from the image" >&2; exit 1; }
done
ls "${TARGET_DIR}"/lib/firmware/regulatory.db >/dev/null 2>&1 || { echo "MOULI post-build: regulatory.db missing" >&2; exit 1; }
ls "${TARGET_DIR}"/lib/firmware/iwlwifi-* >/dev/null 2>&1 || { echo "MOULI post-build: no Intel Wi-Fi firmware in the image" >&2; exit 1; }
# The screen must work on real PCs, which QEMU's serial console never shows: fail the build when
# the kernel configuration lost an option the on-screen console needs.
KCONF="$(ls "${BUILD_DIR:-/nonexistent}"/linux-*/.config 2>/dev/null | head -1 || true)"
if [ -n "$KCONF" ]; then
    for opt in CONFIG_VT_CONSOLE CONFIG_FRAMEBUFFER_CONSOLE CONFIG_FB_EFI CONFIG_VGA_CONSOLE CONFIG_EFI_STUB CONFIG_CFG80211 CONFIG_MAC80211 CONFIG_IWLWIFI CONFIG_MAC80211_HWSIM CONFIG_INPUT_EVDEV CONFIG_MOUSE_BCM5974 CONFIG_HID_MULTITOUCH CONFIG_HID_MAGICMOUSE CONFIG_BT CONFIG_BT_HIDP CONFIG_BT_HCIBTUSB CONFIG_UHID; do
        grep -q "^$opt=y" "$KCONF" || { echo "MOULI post-build: kernel config lacks $opt" >&2; exit 1; }
    done
    if grep -q "^CONFIG_SYSFB_SIMPLEFB=y" "$KCONF"; then
        echo "MOULI post-build: SYSFB_SIMPLEFB must be off (black screen on UEFI)" >&2
        exit 1
    fi
    echo "MOULI post-build: kernel screen options verified"
fi
install -D -m 0755 "${MOULID_BIN}" "${TARGET_DIR}/sbin/moulid"
ln -sf sbin/moulid "${TARGET_DIR}/init"          # initramfs: the kernel runs /init as PID 1
ln -sf moulid "${TARGET_DIR}/sbin/init"
# The Rust model server and command-line tools (built static by os/build.sh); optional here so
# an older build script still works.
for pair in "MOULI_SERVE_BIN:mouli-serve" "MOULI_CORE_BIN:mouli-core" "MOULI_MESH_BIN:mouli-meshd"; do
    var="${pair%%:*}"; name="${pair#*:}"
    eval "bin=\${$var:-}"
    if [ -n "$bin" ] && [ -x "$bin" ]; then
        install -D -m 0755 "$bin" "${TARGET_DIR}/usr/bin/$name"
        echo "MOULI post-build: installed /usr/bin/$name"
    fi
done
if [ -n "${MOULI_SERVE_GPU_BIN:-}" ] && [ -x "$MOULI_SERVE_GPU_BIN" ]; then
    # A program built on the CI machine runs only if the image's glibc is at least as new as the
    # newest glibc symbol it uses. Stop here, with the numbers, if it is not.
    need=$(objdump -T "$MOULI_SERVE_GPU_BIN" | grep -o 'GLIBC_[0-9.]*' | sed 's/GLIBC_//' | sort -V | tail -1)
    have=$(ls "${TARGET_DIR}"/lib/libc-*.so "${TARGET_DIR}"/usr/lib/libc-*.so 2>/dev/null | head -1 | sed 's/.*libc-//; s/\.so//')
    if [ -z "$have" ]; then
        have=$(strings "${TARGET_DIR}/lib/libc.so.6" 2>/dev/null | sed -n 's/.*release version \([0-9.]*\).*/\1/p' | head -1)
    fi
    if [ -n "$need" ] && [ -n "$have" ] && [ "$(printf '%s\n%s\n' "$need" "$have" | sort -V | tail -1)" != "$have" ]; then
        echo "MOULI post-build: mouli-serve-gpu needs glibc $need but the image has $have; build it on an older system" >&2
        exit 1
    fi
    install -D -m 0755 "$MOULI_SERVE_GPU_BIN" "${TARGET_DIR}/usr/bin/mouli-serve-gpu"
    echo "MOULI post-build: installed /usr/bin/mouli-serve-gpu (needs glibc ${need:-?}, image has ${have:-?})"
fi
"$(dirname "$0")/../../../tools/write-version.sh" "${TARGET_DIR}" "${MOULI_RELEASE_VERSION:-}"
mkdir -p "${TARGET_DIR}/mouli/models" "${TARGET_DIR}/var/log"
if [ -n "${MOULI_MODEL:-}" ] && [ -f "${MOULI_MODEL}" ]; then
    cp "${MOULI_MODEL}" "${TARGET_DIR}/mouli/models/"
    echo "MOULI post-build: added model $(basename "${MOULI_MODEL}")"
else
    echo "MOULI post-build: no MOULI_MODEL given; image boots without a model"
fi

# Networking needs BusyBox's udhcpc, its configuration script and `ip`; fail the build now rather
# than boot an image that silently has no network.
for need in usr/share/udhcpc/default.script bin/busybox; do
    [ -e "${TARGET_DIR}/${need}" ] || { echo "MOULI post-build: ${need} missing" >&2; exit 1; }
done
for applet in udhcpc ip hwclock; do
    "${TARGET_DIR}/bin/busybox" 2>&1 | tr ',' '\n' | grep -qw "$applet" \
        || strings "${TARGET_DIR}/bin/busybox" 2>/dev/null | grep -qx "$applet" \
        || { echo "MOULI post-build: BusyBox lacks the $applet applet" >&2; exit 1; }
done
echo "MOULI post-build: networking tools present"
