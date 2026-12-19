//! Runs on whatever GPU (or software Vulkan) the machine has; skipped when there is none.

use mouli_gpu::{Gpu, GpuError};
use mouli_llm::backend::{Backend, BackendError, Weights};
use mouli_llm::gguf::GgmlType;
use mouli_llm::quant::dequantize;

fn gpu() -> Option<Gpu> {
    match Gpu::new() {
        Ok(g) => {
            eprintln!("testing on {:?}", g.info());
            Some(g)
        }
        Err(GpuError::NoAdapter) => {
            eprintln!("skipped: no GPU adapter on this machine");
            None
        }
        Err(e) => panic!("{e}"),
    }
}

struct Rng(u32);

impl Rng {
    fn byte(&mut self) -> u8 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 24) as u8
    }
    fn unit(&mut self) -> f32 {
        f32::from(self.byte()) / 128.0 - 1.0
    }
}

/// Random packed rows of `ty`, with small positive half-precision scales where the format has them.
fn random_matrix(ty: GgmlType, rows: usize, cols: usize, seed: u32) -> Vec<u8> {
    let mut r = Rng(seed);
    let (block, size) = match ty {
        GgmlType::Q4_K => (256, 144),
        GgmlType::Q6_K => (256, 210),
        _ => (32, 34),
    };
    let n = rows * cols / block;
    let mut bytes: Vec<u8> = (0..n * size).map(|_| r.byte()).collect();
    for b in 0..n {
        let at = b * size;
        let scale_at: &[usize] = match ty {
            GgmlType::Q4_K => &[0, 2],
            GgmlType::Q6_K => &[208],
            _ => &[0],
        };
        for &s in scale_at {
            // 0x2c00 is about 0.0625; keep the sign and exponent small.
            bytes[at + s] = r.byte();
            bytes[at + s + 1] = 0x28 | (r.byte() & 3);
        }
    }
    bytes
}

fn check(g: &Gpu, ty: GgmlType, rows: usize, cols: usize, t: usize) {
    let bytes = random_matrix(ty, rows, cols, 77 + rows as u32);
    let mut r = Rng(5);
    let xs: Vec<f32> = (0..t * cols).map(|_| r.unit()).collect();
    let w = Weights {
        key: 1,
        ty,
        bytes: &bytes,
        rows,
        cols,
    };
    let mut got = vec![0.0f32; t * rows];
    g.matmat(&w, &xs, t, &mut got).unwrap();
    let mut worst = 0.0f64;
    let rb = bytes.len() / rows;
    for tok in 0..t {
        for row in 0..rows {
            let mut w_row = vec![0.0f32; cols];
            dequantize(ty, &bytes[row * rb..(row + 1) * rb], &mut w_row).unwrap();
            let want: f64 = w_row
                .iter()
                .zip(&xs[tok * cols..(tok + 1) * cols])
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum();
            let have = f64::from(got[tok * rows + row]);
            let scale = want.abs().max(1.0);
            worst = worst.max((have - want).abs() / scale);
        }
    }
    assert!(
        worst < 2e-3,
        "{ty:?} {rows}x{cols} t={t}: worst relative error {worst}"
    );
}

#[test]
fn products_match_the_cpu_dequantisation() {
    let Some(g) = gpu() else { return };
    for ty in [GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::Q8_0] {
        check(&g, ty, 40, 512, 1);
        check(&g, ty, 33, 1024, 5);
        // A batch smaller than a tile.
        check(&g, ty, 21, 512, 19);
        // More than one tile of 64 rows and of 64 tokens, both partly filled.
        check(&g, ty, 130, 512, 70);
    }
}

#[test]
fn single_vector_agrees_with_the_first_row_of_a_batch() {
    let Some(g) = gpu() else { return };
    let bytes = random_matrix(GgmlType::Q4_K, 16, 512, 3);
    let mut r = Rng(9);
    let xs: Vec<f32> = (0..3 * 512).map(|_| r.unit()).collect();
    let w = Weights {
        key: 2,
        ty: GgmlType::Q4_K,
        bytes: &bytes,
        rows: 16,
        cols: 512,
    };
    let mut batch = vec![0.0f32; 3 * 16];
    g.matmat(&w, &xs, 3, &mut batch).unwrap();
    let mut one = vec![0.0f32; 16];
    g.matvec(&w, &xs[..512], &mut one).unwrap();
    // A batch adds up in tiles, so in another order than one vector: close, not identical.
    for (b, o) in batch[..16].iter().zip(&one) {
        assert!((b - o).abs() <= 1e-4 * o.abs().max(1.0), "{b} vs {o}");
    }
}

#[test]
fn weights_are_uploaded_once_and_other_formats_are_declined() {
    let Some(g) = gpu() else { return };
    let bytes = random_matrix(GgmlType::Q8_0, 8, 64, 4);
    let w = Weights {
        key: 3,
        ty: GgmlType::Q8_0,
        bytes: &bytes,
        rows: 8,
        cols: 64,
    };
    let x = vec![0.5f32; 64];
    let mut out = vec![0.0f32; 8];
    g.matvec(&w, &x, &mut out).unwrap();
    let after_one = g.resident_bytes();
    g.matvec(&w, &x, &mut out).unwrap();
    assert_eq!(g.resident_bytes(), after_one);
    assert_eq!(after_one, bytes.len() as u64);
    let f32w = Weights {
        key: 4,
        ty: GgmlType::F32,
        bytes: &[0u8; 64 * 4],
        rows: 1,
        cols: 64,
    };
    assert_eq!(
        g.matvec(&f32w, &x, &mut out[..1]),
        Err(BackendError::Unsupported)
    );
}
