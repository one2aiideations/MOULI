//! Robustness under declared shifts, scored with the theory's operational metrics.
//!
//! Ported from the Python `aeon.robustness` module. A controller is measured by its robust score
//! over a declared, finite class of contexts, not by its clean average: the clean winner is not
//! always the robust winner. The class is 16 contexts: clean, plus five shifts (Gaussian noise,
//! occlusion, translation, contrast loss, rotation) at three strengths each.
//!
//! The Python version ran on the 8x8 scikit-learn digits. This one works on any square images
//! (`side` x `side`, flattened, values in `[0, 1]`), so it applies to the MNIST data the rest of
//! the Lab already reads. Shifts are seeded, so a run is reproducible on one machine. The score
//! ranks models on this class only; it is not a measure of general intelligence.

use crate::core::{EvalNorm, Learner};
use crate::data::Dataset;
use crate::linalg::{softmax_rows, Mat};
use crate::rng::Rng;
use crate::theory::{
    closure_report, score_contexts, self_knowledge_loss, ClosureReport, Context, TheoryError,
};
use crate::F;

/// The five declared shifts.
pub const SHIFTS: [Shift; 5] = [
    Shift::Noise,
    Shift::Occlusion,
    Shift::Translate,
    Shift::Contrast,
    Shift::Rotate,
];

/// One kind of declared distribution shift.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shift {
    /// Gaussian noise added to every pixel.
    Noise,
    /// A square patch set to zero at a random place.
    Occlusion,
    /// The image moved by whole pixels, zero fill.
    Translate,
    /// Pixels pulled toward the image mean.
    Contrast,
    /// Nearest-neighbour rotation about the centre, zero fill.
    Rotate,
}

impl Shift {
    /// The short name used in context labels.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Shift::Noise => "noise",
            Shift::Occlusion => "occlusion",
            Shift::Translate => "translate",
            Shift::Contrast => "contrast",
            Shift::Rotate => "rotate",
        }
    }

    /// The three declared strengths, mildest first: noise sigma, patch side, pixels, contrast
    /// kept, degrees.
    #[must_use]
    pub fn levels(self) -> [F; 3] {
        match self {
            Shift::Noise => [0.15, 0.3, 0.45],
            Shift::Occlusion => [2.0, 3.0, 4.0],
            Shift::Translate => [1.0, 2.0, 3.0],
            Shift::Contrast => [0.6, 0.4, 0.25],
            Shift::Rotate => [12.0, 24.0, 36.0],
        }
    }
}

/// A context: `None` is the clean data, otherwise a shift at one of its strengths.
pub type ContextId = Option<(Shift, F)>;

/// The label of a context, such as `clean` or `noise:0.3`.
#[must_use]
pub fn context_label(c: ContextId) -> String {
    match c {
        None => "clean".to_string(),
        Some((s, level)) => format!("{}:{level}", s.name()),
    }
}

/// The 16 declared contexts, clean first.
#[must_use]
pub fn contexts() -> Vec<ContextId> {
    let mut v = vec![None];
    for s in SHIFTS {
        for level in s.levels() {
            v.push(Some((s, level)));
        }
    }
    v
}

fn rotate(img: &[F], side: usize, degrees: F) -> Vec<F> {
    let (s, c) = degrees.to_radians().sin_cos();
    let centre = (side as F - 1.0) / 2.0;
    let mut out = vec![0.0; img.len()];
    for y in 0..side {
        for x in 0..side {
            let (dy, dx) = (y as F - centre, x as F - centre);
            let sy = (c * dy + s * dx + centre).round();
            let sx = (-s * dy + c * dx + centre).round();
            if sy >= 0.0 && sy < side as F && sx >= 0.0 && sx < side as F {
                out[y * side + x] = img[sy as usize * side + sx as usize];
            }
        }
    }
    out
}

fn translate(img: &[F], side: usize, dy: i64, dx: i64) -> Vec<F> {
    let mut out = vec![0.0; img.len()];
    let n = side as i64;
    for y in 0..n {
        for x in 0..n {
            let (sy, sx) = (y - dy, x - dx);
            if (0..n).contains(&sy) && (0..n).contains(&sx) {
                out[(y * n + x) as usize] = img[(sy * n + sx) as usize];
            }
        }
    }
    out
}

/// Applies one declared shift to a batch of flattened `side` x `side` images in `[0, 1]`. The
/// result is clamped to `[0, 1]`.
///
/// # Errors
/// A message when the images are not `side * side` wide or `side` is zero.
pub fn apply_shift(
    x: &Mat,
    side: usize,
    kind: Shift,
    level: F,
    rng: &mut Rng,
) -> Result<Mat, String> {
    if side == 0 || x.c != side * side {
        return Err(format!(
            "images must be {side}x{side} = {} wide, got {}",
            side * side,
            x.c
        ));
    }
    let mut out = Mat::zeros(x.r, x.c);
    for r in 0..x.r {
        let img = &x.d[r * x.c..(r + 1) * x.c];
        let shifted: Vec<F> = match kind {
            Shift::Noise => img.iter().map(|v| v + rng.normal() * level).collect(),
            Shift::Occlusion => {
                let k = (level as usize).min(side);
                let (top, left) = (rng.below(side - k + 1), rng.below(side - k + 1));
                let mut im = img.to_vec();
                for y in top..top + k {
                    for x in left..left + k {
                        im[y * side + x] = 0.0;
                    }
                }
                im
            }
            Shift::Translate => {
                let k = level as i64;
                let step = |rng: &mut Rng| (rng.below(3) as i64 - 1) * k;
                let (dy, mut dx) = (step(rng), step(rng));
                if dy == 0 && dx == 0 {
                    dx = k;
                }
                translate(img, side, dy, dx)
            }
            Shift::Contrast => {
                let mean = img.iter().sum::<F>() / img.len() as F;
                img.iter()
                    .map(|v| v * level + (1.0 - level) * mean)
                    .collect()
            }
            Shift::Rotate => {
                let sign = if rng.below(2) == 0 { -1.0 } else { 1.0 };
                rotate(img, side, level * sign)
            }
        };
        for (o, v) in out.d[r * x.c..(r + 1) * x.c].iter_mut().zip(shifted) {
            *o = v.clamp(0.0, 1.0);
        }
    }
    Ok(out)
}

/// The training set closed under the declared shifts at their mildest strength only: the original
/// plus one shifted copy per shift (six times the size).
///
/// # Errors
/// As [`apply_shift`].
pub fn closure_augment(ds: &Dataset, side: usize, rng: &mut Rng) -> Result<Dataset, String> {
    let mut x = Mat::zeros(0, ds.x.c);
    x.d.extend_from_slice(&ds.x.d);
    x.r = ds.x.r;
    let mut y = ds.y.clone();
    for s in SHIFTS {
        let shifted = apply_shift(&ds.x, side, s, s.levels()[0], rng)?;
        x.d.extend_from_slice(&shifted.d);
        x.r += shifted.r;
        y.extend_from_slice(&ds.y);
    }
    Ok(Dataset { x, y })
}

/// How a model did in one context.
#[derive(Debug, Clone, PartialEq)]
pub struct ContextResult {
    pub context: String,
    pub accuracy: F,
    /// Mean of the model's largest class probability.
    pub confidence: F,
    /// Mean squared gap between that confidence and being right (0 or 1).
    pub calibration_sq_error: F,
}

/// A fitted model scored over all 16 contexts.
#[derive(Debug, Clone, PartialEq)]
pub struct Evaluation {
    pub contexts: Vec<ContextResult>,
    pub clean_accuracy: F,
    pub mean_accuracy: F,
    pub worst_context: String,
    pub worst_accuracy: F,
    /// Clean accuracy minus the worst context's.
    pub benchmark_gap: F,
    pub normalised_mean: F,
    pub normalised_worst: F,
    /// CVaR at alpha 0.25 of the chance-normalised accuracies.
    pub cvar_0_25: F,
    pub normalised_values: Vec<F>,
    pub calibration_sq_error: F,
    /// Mean confidence minus mean accuracy; positive means the model claims more than it has.
    pub overconfidence: F,
}

/// The tail fraction the robust score looks at.
pub const ALPHA: F = 0.25;

/// Scores a fitted `model` on `test` in every context. Accuracy is normalised so chance (`1 /
/// n_classes`) is 0 and perfect is 1. `seed` makes the shifts reproducible.
///
/// # Errors
/// A message when the test set is empty or not `side` x `side`, or `n_classes < 2`.
pub fn evaluate_model(
    model: &mut dyn Learner,
    test: &Dataset,
    side: usize,
    seed: u64,
    n_classes: usize,
) -> Result<Evaluation, String> {
    if test.x.r == 0 || test.x.r != test.y.len() {
        return Err("the test set must be non-empty with one label per row".into());
    }
    if n_classes < 2 {
        return Err("need at least two classes".into());
    }
    let mut rows = Vec::new();
    for (i, ctx) in contexts().into_iter().enumerate() {
        let xc = match ctx {
            None => Mat::from_vec(test.x.r, test.x.c, test.x.d.clone()),
            Some((kind, level)) => {
                let mut rng = Rng::new(10_000 * seed + i as u64);
                apply_shift(&test.x, side, kind, level, &mut rng)?
            }
        };
        let p = softmax_rows(&model.logits(&xc, EvalNorm::FixedEma));
        let (mut correct, mut conf) = (Vec::new(), Vec::new());
        for r in 0..p.r {
            let row = &p.d[r * p.c..(r + 1) * p.c];
            let (arg, top) =
                row.iter().enumerate().fold(
                    (0, F::NEG_INFINITY),
                    |b, (j, &v)| if v > b.1 { (j, v) } else { b },
                );
            correct.push(if arg == test.y[r] as usize { 1.0 } else { 0.0 });
            conf.push(top);
        }
        let n = correct.len() as F;
        rows.push(ContextResult {
            context: context_label(ctx),
            accuracy: correct.iter().sum::<F>() / n,
            confidence: conf.iter().sum::<F>() / n,
            calibration_sq_error: self_knowledge_loss(&conf, &correct)
                .map_err(|e| e.to_string())?
                .empirical_squared_error,
        });
    }
    let chance = 1.0 / n_classes as F;
    let scored = score_contexts(
        &rows
            .iter()
            .map(|r| Context {
                achieved: r.accuracy.max(chance),
                best: 1.0,
                worst: chance,
            })
            .collect::<Vec<_>>(),
        ALPHA,
    )
    .map_err(|e| e.to_string())?;
    let n = rows.len() as F;
    let worst = rows
        .iter()
        .fold(&rows[0], |b, r| if r.accuracy < b.accuracy { r } else { b })
        .clone();
    let clean = rows[0].accuracy;
    let mean_accuracy = rows.iter().map(|r| r.accuracy).sum::<F>() / n;
    let mean_conf = rows.iter().map(|r| r.confidence).sum::<F>() / n;
    Ok(Evaluation {
        clean_accuracy: clean,
        mean_accuracy,
        worst_context: worst.context.clone(),
        worst_accuracy: worst.accuracy,
        benchmark_gap: clean - worst.accuracy,
        normalised_mean: scored.mean,
        normalised_worst: scored.worst,
        cvar_0_25: scored.cvar,
        normalised_values: scored.values,
        calibration_sq_error: rows.iter().map(|r| r.calibration_sq_error).sum::<F>() / n,
        overconfidence: mean_conf - mean_accuracy,
        contexts: rows,
    })
}

/// Which agent wins on the mean of its normalised scores and which on the lower-tail CVaR, over
/// every context and every seed. When they differ, the clean average was hiding a weak spot.
///
/// # Errors
/// As [`closure_report`].
pub fn rank_agents(per_agent: &[(String, Vec<F>)]) -> Result<ClosureReport, TheoryError> {
    closure_report(per_agent, ALPHA)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::baselines::MlpLearner;
    use crate::core::Mode;
    use crate::data::synthetic_blobs;

    fn images(n: usize, side: usize, seed: u64) -> Mat {
        let mut rng = Rng::new(seed);
        Mat::from_vec(
            n,
            side * side,
            (0..n * side * side).map(|_| rng.uniform()).collect(),
        )
    }

    #[test]
    fn there_are_sixteen_contexts_clean_first_with_distinct_labels() {
        let c = contexts();
        assert_eq!(c.len(), 16);
        assert_eq!(c[0], None);
        let labels: std::collections::BTreeSet<String> =
            c.iter().map(|&x| context_label(x)).collect();
        assert_eq!(labels.len(), 16);
        assert!(
            labels.contains("clean")
                && labels.contains("noise:0.15")
                && labels.contains("rotate:36")
        );
    }

    #[test]
    fn shifts_are_bounded_seeded_and_graded() {
        let x = images(20, 8, 1);
        for s in SHIFTS {
            let mut diffs = Vec::new();
            for level in s.levels() {
                let a = apply_shift(&x, 8, s, level, &mut Rng::new(5)).unwrap();
                let b = apply_shift(&x, 8, s, level, &mut Rng::new(5)).unwrap();
                assert_eq!((a.r, a.c), (x.r, x.c));
                assert_eq!(a.d, b.d, "{s:?} is not reproducible");
                assert!(a.d.iter().all(|v| (0.0..=1.0).contains(v)));
                diffs.push(
                    a.d.iter().zip(&x.d).map(|(p, q)| (p - q).abs()).sum::<F>() / a.d.len() as F,
                );
            }
            assert!(
                diffs[0] <= diffs[2] + 1e-6,
                "{s:?}: stronger level should change more: {diffs:?}"
            );
        }
    }

    #[test]
    fn a_bad_image_width_is_refused() {
        let x = images(2, 7, 1);
        assert!(apply_shift(&x, 8, Shift::Noise, 0.1, &mut Rng::new(1)).is_err());
        assert!(apply_shift(&x, 0, Shift::Noise, 0.1, &mut Rng::new(1)).is_err());
    }

    #[test]
    fn rotation_by_ninety_degrees_moves_a_corner_pixel_and_zero_fills() {
        let mut img = vec![0.0; 25];
        img[0] = 1.0; // top-left of a 5x5
        let r = rotate(&img, 5, 90.0);
        assert_eq!(
            r.iter().filter(|v| **v > 0.0).count(),
            1,
            "one pixel survives"
        );
        assert_eq!(r[20], 1.0, "the corner turns to another corner");
        assert_eq!(rotate(&img, 5, 0.0), img);
    }

    #[test]
    fn translation_shifts_pixels_and_fills_with_zero() {
        let mut img = vec![0.0; 16];
        img[5] = 1.0; // row 1, col 1 of 4x4
        let t = translate(&img, 4, 1, 2);
        assert_eq!(t[(1 + 1) * 4 + (1 + 2)], 1.0);
        assert_eq!(t.iter().sum::<F>(), 1.0);
        let off = translate(&img, 4, 3, 3);
        assert_eq!(off.iter().sum::<F>(), 0.0, "pushed off the edge");
    }

    #[test]
    fn occlusion_zeroes_a_square_patch() {
        let x = Mat::from_vec(1, 64, vec![1.0; 64]);
        let o = apply_shift(&x, 8, Shift::Occlusion, 3.0, &mut Rng::new(2)).unwrap();
        assert_eq!(o.d.iter().filter(|v| **v == 0.0).count(), 9);
    }

    #[test]
    fn contrast_pulls_toward_the_mean_and_keeps_it() {
        let x = Mat::from_vec(1, 4, vec![0.0, 1.0, 0.0, 1.0]);
        let c = apply_shift(&x, 2, Shift::Contrast, 0.5, &mut Rng::new(1)).unwrap();
        assert_eq!(c.d, vec![0.25, 0.75, 0.25, 0.75]);
    }

    #[test]
    fn closure_augment_is_six_times_the_size_and_keeps_the_original_first() {
        let ds = Dataset {
            x: images(10, 8, 3),
            y: (0..10).collect(),
        };
        let a = closure_augment(&ds, 8, &mut Rng::new(0)).unwrap();
        assert_eq!((a.x.r, a.x.c, a.y.len()), (60, 64, 60));
        assert_eq!(&a.x.d[..640], &ds.x.d[..]);
        assert_eq!(&a.y[..10], &ds.y[..]);
        assert_eq!(&a.y[10..20], &ds.y[..]);
    }

    fn fitted(side: usize) -> (MlpLearner, Dataset) {
        let ds = synthetic_blobs(120, side * side, 3, 7);
        let x = Mat::from_vec(ds.x.r, ds.x.c, {
            // blobs are unbounded; squash into [0, 1] so they are valid images
            ds.x.d.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect()
        });
        let ds = Dataset { x, y: ds.y };
        let mut m = MlpLearner::new(side * side, 12, 3, 4, 0.1);
        for _ in 0..60 {
            m.step(&ds.x, &ds.y, Mode::Encode);
        }
        (m, ds)
    }

    #[test]
    fn evaluate_model_reports_sixteen_contexts_with_consistent_summaries() {
        let (mut m, ds) = fitted(4);
        let e = evaluate_model(&mut m, &ds, 4, 0, 3).unwrap();
        assert_eq!(e.contexts.len(), 16);
        assert_eq!(e.contexts[0].context, "clean");
        assert!(
            e.clean_accuracy > 0.5,
            "the model should have learned something"
        );
        assert!(e.worst_accuracy <= e.mean_accuracy + 1e-12);
        assert!((e.benchmark_gap - (e.clean_accuracy - e.worst_accuracy)).abs() < 1e-12);
        assert!(0.0 <= e.cvar_0_25 && e.cvar_0_25 <= e.normalised_mean && e.normalised_mean <= 1.0);
        assert!(e.normalised_worst <= e.cvar_0_25 + 1e-12);
        assert_eq!(e.normalised_values.len(), 16);
        assert!(e
            .contexts
            .iter()
            .all(|c| (0.0..=1.0).contains(&c.confidence)));
        // Same seed, same numbers.
        let again = evaluate_model(&mut m, &ds, 4, 0, 3).unwrap();
        assert_eq!(e, again);
    }

    #[test]
    fn evaluate_model_refuses_what_it_cannot_score() {
        let (mut m, ds) = fitted(4);
        assert!(evaluate_model(&mut m, &ds, 5, 0, 3).is_err(), "wrong side");
        assert!(evaluate_model(&mut m, &ds, 4, 0, 1).is_err(), "one class");
        let empty = Dataset {
            x: Mat::zeros(0, 16),
            y: vec![],
        };
        assert!(evaluate_model(&mut m, &empty, 4, 0, 3).is_err());
    }

    #[test]
    fn the_clean_winner_need_not_be_the_robust_winner() {
        let r = rank_agents(&[
            ("shortcut".to_string(), vec![0.99, 0.99, 0.60, 0.50]),
            ("stable".to_string(), vec![0.70, 0.70, 0.70, 0.70]),
        ])
        .unwrap();
        assert_eq!(r.mean_winner, "shortcut");
        assert_eq!(r.robust_winner, "stable");
    }
}
