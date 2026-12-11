#!/bin/sh
# Record the release number in the image so the update check compares the right version.
#   write-version.sh TARGET_DIR [VERSION]
# VERSION is digits and dots ("1.7" or "1.7.0"); two parts get ".0" appended because the update
# check wants major.minor.patch. With no VERSION nothing is written and the program falls back to
# its own crate version. Anything else is an error, so a bad value fails the build.
set -eu
TARGET_DIR="${1:?usage: write-version.sh TARGET_DIR [VERSION]}"
V="${2:-}"
[ -n "$V" ] || { echo "MOULI version: none given; image keeps the built-in version"; exit 0; }
case "$V" in
    *[!0-9.]*|.*|*.|*..*) echo "MOULI version: '$V' is not digits and dots" >&2; exit 1 ;;
esac
case "$(printf '%s' "$V" | tr -cd . | wc -c | tr -d ' ')" in
    1) V="$V.0" ;;
    2) ;;
    *) echo "MOULI version: '$V' must be major.minor or major.minor.patch" >&2; exit 1 ;;
esac
mkdir -p "$TARGET_DIR/etc"
printf '%s\n' "$V" > "$TARGET_DIR/etc/mouli-version"
echo "MOULI version: image records $V"
