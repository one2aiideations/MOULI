# MOULI OS v1.5: real-hardware test checklist

Purpose: find out what breaks on real PCs. Everything so far was tested in QEMU or with generated input.
Run it on at least three machines (two laptops of different makes, one desktop). One copy of the record sheet per machine.
Do not fix anything while testing. Write down exactly what happened, then file one issue per failure with the cause if known.

## Before you start
- ISO: `MOULI-OS.iso` from the v1.5 release. Check it: `sha256sum -c 03-Verification/SHA256SUMS` must say OK for every line.
- A USB stick (all data on it is erased), written as a raw image: `sudo dd if=MOULI-OS.iso of=/dev/sdX bs=4M conv=fsync status=progress` (check the device with `lsblk` first), or Rufus in DD Image mode.
- A second USB stick or disk with a `.gguf` model (1 to 3 billion parameters, Q4_K_M), or a network connection to download one with `d`.
- Optional: a partition labelled `MOULI-DATA` (ext4 or FAT) to test saving.
- Secure Boot off in the firmware settings (the kernel is not signed).
- A phone or a second computer to photograph the screen. A photo of every failure.

## Record sheet (fill one per machine)
| Field | Value |
|---|---|
| Make and model | |
| CPU (and AVX2 yes/no) | |
| RAM | |
| Firmware mode tested (BIOS or UEFI) | |
| Screen resolution and type | |
| Keyboard, mouse or touchpad, Bluetooth adapter, Wi-Fi chip | |
| Date, tester | |

## Tests (mark Pass, Fail or Not tested; add what you saw)
1. **Boots from the stick.** The MOULI boot menu appears. Choose "MOULI". If the screen stays blank, restart with "safe graphics" and note that it was needed.
2. **Start-up text.** The logo, then lines starting `MOULI hardware:`, `MOULI plan:`, `MOULI network:`, `MOULI bluetooth:`. Note any warning, especially "this CPU has no AVX2".
3. **Screen.** Desktop is drawn. Colours are right (red looks red, not blue). The picture fills the screen and is not squeezed or shifted. Note the resolution shown.
4. **Keyboard.** US layout. Type in the model menu and in Chat. Note keys that do nothing or give the wrong character.
5. **Model menu.** Plug in the model stick, press `r` then Enter. The model is listed with a memory check. Pick it.
6. **Chat.** A reply arrives. Note the time to the first word and the speed afterwards (words per second), and the free RAM shown before and after loading.
7. **Windows and keys.** F1 Chat, F2 Models, F9 Code, F11 Storage, F12 Preview, Ctrl+B Browser, Ctrl+N new chat, Ctrl+W close window. Open each once.
8. **Mouse or touchpad.** The pointer moves, clicking works. Touchpad: tap to click, press to click, two-finger scroll. Note if the first sweep overshoots. Plug a USB mouse in after the desktop started: it should be picked up.
9. **Bluetooth.** Press `b` in the model menu before choosing a model, scan, pair a mouse or trackpad that needs no code. Note the adapter chip and whether it was found at all.
10. **Wi-Fi.** Press `w` in the model list and connect to a WPA2 network. Note the chip. (Not expected to work: WPA3-only, enterprise, hidden networks, Broadcom chips.)
11. **Wired network.** With a cable: `MOULI network: eth0 ...` shows an address; the clock is set from the network.
12. **Model download.** Press `d`, pick the smallest model. Needs MOULI-DATA, network and free space. The size and SHA-256 check passes; an unplugged cable mid-download then resumes.
13. **Saving.** With a MOULI-DATA partition: settings and chat logs are written (`history/chat-0001.log`). Reboot and check the last model is listed first. Without one, MOULI says nothing will be saved.
14. **Browser and Preview.** F12 renders a small HTML file from the project folder. Ctrl+B opens a plain `http://` or `https://` page. Note pages that fail or look wrong.
15. **Power off.** Ctrl+Q powers the machine off cleanly (no hang, no reboot).

## What to hand back
- The filled record sheet per machine.
- Photos of every failure.
- For each failure, one issue: machine, step number, what you did, what you saw, what you expected, and the kernel messages if you can read them (boot with "verbose boot messages").

## Not expected to work in v1.5 (do not file as bugs)
Secure Boot on, GPU acceleration, sound, video playback, keyboards that ask for a code, headsets, non-US layouts, WPA3-only, enterprise and hidden Wi-Fi networks, Broadcom Wi-Fi, CPUs without AVX2, remembering Wi-Fi networks after a restart.
