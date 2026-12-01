//! A sliced real model, read from storage on demand, gives the logits of the same sliced model
//! loaded whole. Needs `MOULI_TEST_MODEL_DIR` (skipped without it).

use mouli_llm::{Model, Session};
use mouli_slice::gguf_slice::{round_up_to_block, slice_gguf, DownType};
use std::path::PathBuf;

#[test]
fn a_sliced_model_streams_to_the_same_logits_as_loaded_whole() {
    let Some(dir) = std::env::var_os("MOULI_TEST_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("skipped: set MOULI_TEST_MODEL_DIR");
        return;
    };
    let src = dir.join("Llama-3.2-1B-Instruct-Q4_K_M.gguf");
    if !src.exists() {
        eprintln!("skipped: model not present");
        return;
    }
    let file = std::fs::read(&src).unwrap();
    let whole = Model::from_bytes(file.clone()).unwrap();
    let (layers, d_ff) = (whole.config().n_layer, whole.config().n_ff);
    let kept = round_up_to_block(d_ff / 2, d_ff).unwrap();
    let keep: Vec<Vec<usize>> = (0..layers).map(|_| (0..kept).collect()).collect();
    let out = slice_gguf(&file, &keep, DownType::Q8_0).unwrap();
    assert_eq!(out.d_ff_after, kept);
    assert!(out.bytes_after < out.bytes_before);
    let path = std::env::temp_dir().join(format!("mouli-sliced-{}.gguf", std::process::id()));
    std::fs::write(&path, &out.bytes).unwrap();
    drop(file);

    let tokens = [128000u32, 791, 6864, 315, 9822, 374];
    let loaded = Model::from_bytes(out.bytes.clone()).unwrap();
    let want = Session::new(&loaded, 16)
        .unwrap()
        .prefill(&tokens)
        .unwrap()
        .to_vec();
    let budget = 100 << 20;
    let streamed = Model::open_streamed(&path, budget).unwrap();
    let got = Session::new(&streamed, 16)
        .unwrap()
        .prefill(&tokens)
        .unwrap()
        .to_vec();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(got, want, "streamed and loaded logits must be identical");
    let st = streamed.stream_stats().unwrap();
    eprintln!(
        "sliced file {} -> {} bytes; streamed with {} MB budget: {st:?}",
        out.bytes_before,
        out.bytes_after,
        budget >> 20
    );
    assert!(st.peak_bytes <= budget);
}
