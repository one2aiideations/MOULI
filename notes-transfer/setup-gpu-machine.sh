#!/bin/sh
# Checks what the GPU machine has and says what is missing. Changes nothing.
ok() { printf 'ok       %s\n' "$1"; }
no() { printf 'MISSING  %s\n' "$1"; miss=1; }
miss=0
for c in git cargo rustc cc pkg-config unzip vulkaninfo; do
    command -v $c >/dev/null 2>&1 && ok $c || no $c
done
if command -v vulkaninfo >/dev/null 2>&1; then
    vulkaninfo --summary 2>/dev/null | grep -E "deviceName|deviceType" | sed 's/^ */         /'
    vulkaninfo --summary 2>/dev/null | grep -q "deviceType.*\(DISCRETE\|INTEGRATED\)_GPU" || no "a real Vulkan GPU (only llvmpipe/none found: driver not set up)"
fi
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sed 's/^/gpu:      /'
ls ~/models/*.gguf >/dev/null 2>&1 && ok "a model in ~/models" || no "a model in ~/models (scp Llama-3.2-1B-Instruct-Q4_K_M.gguf there)"
[ "$miss" = 0 ] && echo "all set" || echo "something is missing (see above)"
