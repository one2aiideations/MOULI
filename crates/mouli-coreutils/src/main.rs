//! `mouli-core`: run as `mouli-core APPLET ARGS...`, or link it under an applet's name
//! (`ln -s mouli-core ls`) and run that.
#![forbid(unsafe_code)]

use mouli_coreutils::{run, Io};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let stderr = std::io::stderr();
    let (mut inp, mut out, mut err) = (stdin.lock(), stdout.lock(), stderr.lock());
    let code = run(
        &args,
        &mut Io {
            inp: &mut inp,
            out: &mut out,
            err: &mut err,
        },
    );
    std::process::exit(code);
}
