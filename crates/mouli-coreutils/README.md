# mouli-coreutils

The everyday command-line tools in one small program (`mouli-core`), written from the commands'
public descriptions in safe Rust (the few system calls go through the `nix` crate's safe
wrappers). A static build is under 1 MB, so it fits in an image, a container or an initramfs.

```sh
cargo build --release -p mouli-coreutils
target/release/mouli-core ls -l            # name the tool as the first argument ...
ln -s mouli-core ls && ./ls -l             # ... or link it under the tool's name
```

About seventy tools (tar packs and unpacks the ustar format, without compression):

- text: cat echo head tail wc sort uniq tr cut tee seq tac rev nl printf od yes fold paste comm strings base64 cksum expr cal
- files: tar gzip gunzip zcat ls pwd mkdir rmdir rm cp mv touch ln basename dirname chmod realpath readlink stat mktemp du cmp diff sha256sum
- search and edit: grep sed find xargs
- system: date ps free uptime kill df sync mount umount hostname uname id whoami nproc env which sleep pidof pgrep timeout
- shell helpers: test `[` true false

`grep` and `sed` use their own regular-expression engine with a step limit, so a hostile pattern
cannot hang the program. Not complete: only the common options of each tool, and the differences
from GNU or BSD versions are in the tests, not hidden.
