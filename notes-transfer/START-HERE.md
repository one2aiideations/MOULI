# First message to give Claude on the GPU machine

Paste this as your first message:

> Read `notes-transfer/START-HERE.md` and `notes-transfer/BATCHES-2026-12-17.md`. Then run `sh notes-transfer/setup-gpu-machine.sh` and do everything it says is missing (install Rust, build tools, Vulkan driver for this GPU, with sudo where needed, asking me first for each install). When it passes, build `mouli-serve --features gpu` and run the GPU bench on `~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf`, report the card's memory speed and ms/token, and continue from the plan. Do not build any OS image. Never print keys.

Facts to carry: repo one2aiideations/MOULI (public); branch `gpu-image` has the GPU work (PRs #163/#164 may be merged by now: check `git log origin/main`); `yesmouli/MOULI` is release-only, do not touch. Test model: copy `Llama-3.2-1B-Instruct-Q4_K_M.gguf` (771 MB) from the laptop with scp, it is not in git.
