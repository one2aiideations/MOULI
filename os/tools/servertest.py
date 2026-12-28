#!/usr/bin/env python3
"""Boot test of the server role (`mouli.role=server`).

  servertest.py ISO MOULI_SERVE MODEL.gguf LOG    boot ISO in QEMU and check the API
  servertest.py --check http://HOST:PORT KEY      check a server that is already running

The first form makes a MOULI-DATA disk holding an API key (made by MOULI_SERVE, only its hash is
stored) and the model, boots the ISO with a forwarded port, and checks from the host that the API
answers, and only with the key. The serial console goes to LOG. ISO must have been built with
`MOULI_SERIAL=1 MOULI_CMDLINE=mouli.role=server`.
"""
import json, os, shutil, socket, subprocess, sys, tempfile, time, urllib.error, urllib.request

BOOT_SECONDS = 900


def request(url, key=None, body=None):
    """The status and body of one request; status 0 when nothing answered."""
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = None if body is None else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=300) as reply:
            return reply.status, reply.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")
    except OSError:
        return 0, ""


def expect(what, ok, got):
    print(f"{'ok  ' if ok else 'FAIL'} {what}" + ("" if ok else f": {got!r:.300}"), flush=True)
    if not ok:
        raise SystemExit(1)


def check(base, key):
    status, _ = request(f"{base}/v1/models")
    expect("no key, no models", status == 401, status)
    status, _ = request(f"{base}/v1/models", "mk-" + "0" * 48)
    expect("a wrong key is refused", status == 401, status)
    status, text = request(f"{base}/v1/models", key)
    expect("the key lists the models", status == 200, (status, text))
    models = [m["id"] for m in json.loads(text)["data"]]
    expect("there is a model", bool(models), text)
    body = {"model": models[0], "max_tokens": 4, "messages": [{"role": "user", "content": "hello MOULI"}]}
    status, text = request(f"{base}/v1/chat/completions", key, body)
    expect("a chat request is answered", status == 200 and "choices" in text, (status, text))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def boot(iso, serve, model, log_path):
    with tempfile.TemporaryDirectory(prefix="mouli-server-") as work:
        seed = os.path.join(work, "seed")
        os.makedirs(os.path.join(seed, "server"))
        os.makedirs(os.path.join(seed, "models"))
        shutil.copy(model, os.path.join(seed, "models"))
        made = subprocess.run(
            [serve, "keygen", "ci", os.path.join(seed, "server", "keys")], capture_output=True, text=True, check=True
        )
        key = made.stdout.strip()
        disk = os.path.join(work, "data.img")
        size = os.path.getsize(model) + (64 << 20)
        with open(disk, "wb") as f:
            f.truncate(size)
        subprocess.run(["mke2fs", "-q", "-F", "-t", "ext4", "-L", "MOULI-DATA", "-d", seed, disk], check=True)
        port = free_port()
        accel = ["-enable-kvm", "-cpu", "host"] if os.access("/dev/kvm", os.W_OK) else ["-cpu", "max"]
        command = [
            "qemu-system-x86_64", "-M", "pc", "-m", "2048", "-smp", "2", *accel,
            "-device", "ich9-ahci,id=ahci", "-drive", f"if=none,id=data,file={disk},format=raw",
            "-device", "ide-hd,drive=data,bus=ahci.0",
            "-nic", f"user,model=e1000,hostfwd=tcp:127.0.0.1:{port}-:8080",
            "-cdrom", iso, "-boot", "d", "-nographic", "-no-reboot",
        ]
        with open(log_path, "wb") as log:
            vm = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            try:
                base = f"http://127.0.0.1:{port}"
                deadline = time.monotonic() + BOOT_SECONDS
                status = 0
                while status != 200 and vm.poll() is None and time.monotonic() < deadline:
                    time.sleep(2)
                    status, _ = request(f"{base}/health")
                expect("the server answers after boot", status == 200, status)
                check(base, key)
            finally:
                vm.kill()
                vm.wait()
    with open(log_path, encoding="utf-8", errors="replace") as log:
        console = log.read()
    expect("moulid took the server role", "MOULI server: running 1 service(s): api" in console, console[-600:])
    expect("there is no chat prompt", "MOULI ready" not in console, console[-600:])


def main(args):
    if len(args) == 3 and args[0] == "--check":
        check(args[1].rstrip("/"), args[2])
    elif len(args) == 4:
        boot(*args)
    else:
        print(__doc__, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
