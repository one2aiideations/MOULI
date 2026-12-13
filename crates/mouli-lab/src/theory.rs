//! Operational metrics from the AEON intelligence theory: how a controller is scored over a
//! declared class of contexts, not by its clean average.
//!
//! Ported from the Python `aeon.theory` package (AEON Lab 1.0.0rc1), function for function, with
//! the same checks and the same worked examples as its tests. The scope is the same too: these are
//! finite empirical estimates and toy diagnostics. They do not verify the paper's theorems and are
//! not a certified intelligence score.

use crate::F;
use std::collections::BTreeMap;
use std::fmt;

/// Why a metric could not be computed.
#[derive(Debug, Clone, PartialEq)]
pub enum TheoryError {
    /// An argument is outside what the metric defines.
    Invalid(String),
    /// A context where the best and the worst attainable value coincide, so there is nothing to
    /// normalise by. [`score_contexts`] skips these and reports them; everything else is an error.
    Degenerate,
}

impl fmt::Display for TheoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TheoryError::Invalid(s) => write!(f, "{s}"),
            TheoryError::Degenerate => {
                write!(
                    f,
                    "degenerate body: best and worst attainable values coincide"
                )
            }
        }
    }
}

impl std::error::Error for TheoryError {}

fn invalid<T>(s: &str) -> Result<T, TheoryError> {
    Err(TheoryError::Invalid(s.to_string()))
}

// ---------------------------------------------------------------- capability

/// Checks a channel: non-empty, rectangular, finite, non-negative, every intervention row sums to 1.
///
/// # Errors
/// [`TheoryError::Invalid`] naming what is wrong.
pub fn validate_channel(channel: &[Vec<F>]) -> Result<(), TheoryError> {
    let width = channel.first().map_or(0, Vec::len);
    if channel.is_empty()
        || width == 0
        || channel.iter().any(|r| r.len() != width)
        || channel.iter().flatten().any(|v| !v.is_finite() || *v < 0.0)
    {
        return invalid("channel must be a finite nonnegative 2-D matrix");
    }
    if channel
        .iter()
        .any(|r| (r.iter().sum::<F>() - 1.0).abs() > 1e-10)
    {
        return invalid("each intervention row must sum to one");
    }
    Ok(())
}

/// `rho(y) = max_u W(y|u)`, in outcome-column order. Rows are interventions, columns outcomes.
///
/// # Errors
/// As [`validate_channel`].
pub fn best_outcome_reliabilities(channel: &[Vec<F>]) -> Result<Vec<F>, TheoryError> {
    validate_channel(channel)?;
    Ok((0..channel[0].len())
        .map(|y| channel.iter().map(|row| row[y]).fold(0.0, F::max))
        .collect())
}

/// Maximal leakage `I_inf = log2(sum_y max_u W(y|u))` in bits.
///
/// # Errors
/// As [`validate_channel`].
pub fn maximal_leakage(channel: &[Vec<F>]) -> Result<F, TheoryError> {
    Ok(best_outcome_reliabilities(channel)?
        .iter()
        .sum::<F>()
        .log2())
}

/// Normalises an achieved utility by the range this body allows in one context, to `[0, 1]`.
///
/// # Errors
/// [`TheoryError::Degenerate`] when best and worst coincide; [`TheoryError::Invalid`] for
/// non-finite values, `best < worst`, or an achieved value outside the declared range.
pub fn body_relative_value(achieved: F, best: F, worst: F) -> Result<F, TheoryError> {
    if ![achieved, best, worst].iter().all(|v| v.is_finite()) || best < worst {
        return invalid("utilities must be finite and best >= worst");
    }
    let gap = best - worst;
    if gap <= 1e-12 {
        return Err(TheoryError::Degenerate);
    }
    let value = (achieved - worst) / gap;
    if !(-1e-8..=1.0 + 1e-8).contains(&value) {
        return invalid("achieved utility lies outside declared attainable range");
    }
    Ok(value.clamp(0.0, 1.0))
}

// ---------------------------------------------------------- controller score

/// The mean of the worst `alpha` fraction of `values` (fractional mass at the boundary).
///
/// # Errors
/// [`TheoryError::Invalid`] for an empty or non-finite sequence, or `alpha` outside `(0, 1]`.
pub fn lower_tail_cvar(values: &[F], alpha: F) -> Result<F, TheoryError> {
    if values.is_empty() || values.iter().any(|v| !v.is_finite()) {
        return invalid("values must be a non-empty finite sequence");
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha > 1.0 {
        return invalid("alpha must lie in (0, 1]");
    }
    let mut x = values.to_vec();
    x.sort_by(|a, b| a.total_cmp(b));
    let mass = alpha * x.len() as F;
    let whole = mass as usize;
    let frac = mass - whole as F;
    let mut total: F = x[..whole].iter().sum();
    if frac > 1e-12 {
        total += frac * x[whole];
    }
    Ok(total / mass)
}

/// One context: what was achieved and the best and worst this body could attain there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Context {
    pub achieved: F,
    pub best: F,
    pub worst: F,
}

/// A context that was left out, and why.
#[derive(Debug, Clone, PartialEq)]
pub struct Skipped {
    pub index: usize,
    pub reason: String,
}

/// The body-normalised score over a set of contexts.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoreReport {
    pub alpha: F,
    pub context_count: usize,
    pub skipped_degenerate_contexts: Vec<Skipped>,
    pub mean: F,
    pub worst: F,
    pub cvar: F,
    pub values: Vec<F>,
}

/// Scores contexts; degenerate ones are skipped and reported, any other problem is an error.
///
/// # Errors
/// [`TheoryError::Invalid`] for no contexts, only degenerate ones, or a bad value or `alpha`.
pub fn score_contexts(contexts: &[Context], alpha: F) -> Result<ScoreReport, TheoryError> {
    if contexts.is_empty() {
        return invalid("at least one context is required");
    }
    let (mut values, mut skipped) = (Vec::new(), Vec::new());
    for (index, c) in contexts.iter().enumerate() {
        match body_relative_value(c.achieved, c.best, c.worst) {
            Ok(v) => values.push(v),
            Err(TheoryError::Degenerate) => skipped.push(Skipped {
                index,
                reason: TheoryError::Degenerate.to_string(),
            }),
            Err(e) => return Err(e),
        }
    }
    if values.is_empty() {
        return invalid("all contexts are degenerate");
    }
    let cvar = lower_tail_cvar(&values, alpha)?;
    Ok(ScoreReport {
        alpha,
        context_count: values.len(),
        skipped_degenerate_contexts: skipped,
        mean: values.iter().sum::<F>() / values.len() as F,
        worst: values.iter().copied().fold(F::INFINITY, F::min),
        cvar,
        values,
    })
}

/// A score at one horizon, next to the best score attainable there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HorizonScore {
    pub horizon: i64,
    pub score: F,
    pub optimum: F,
}

/// The finite-horizon approximation to `inf_{T>=T0} I_{alpha,T}(pi) / I*_{alpha,T}`.
#[derive(Debug, Clone, PartialEq)]
pub struct SteadyScore {
    pub steady_score_estimate: F,
    pub minimum_horizon: i64,
    /// `(horizon, ratio)` for every horizon considered, in horizon order.
    pub finite_horizon_ratios: Vec<(i64, F)>,
}

/// The smallest observed ratio of score to optimum over the horizons from `minimum_horizon` up
/// (the smallest horizon given when `None`). An observed-horizon lower bound only.
///
/// # Errors
/// [`TheoryError::Invalid`] for no scores, no horizon at or above the minimum, a non-finite or
/// non-positive optimum, or a negative score.
pub fn steady_score(
    horizon_scores: &[HorizonScore],
    minimum_horizon: Option<i64>,
) -> Result<SteadyScore, TheoryError> {
    if horizon_scores.is_empty() {
        return invalid("horizon_scores cannot be empty");
    }
    let mut rows = horizon_scores.to_vec();
    rows.sort_by_key(|r| r.horizon);
    let t0 = minimum_horizon.unwrap_or(rows[0].horizon);
    let selected: Vec<&HorizonScore> = rows.iter().filter(|r| r.horizon >= t0).collect();
    if selected.is_empty() {
        return invalid("no horizons meet minimum_horizon");
    }
    let mut ratios = Vec::new();
    for r in selected {
        if !r.optimum.is_finite() || !r.score.is_finite() || r.optimum <= 0.0 || r.score < 0.0 {
            return invalid("scores must be finite, optimum positive and score nonnegative");
        }
        ratios.push((r.horizon, (r.score / r.optimum).min(1.0)));
    }
    Ok(SteadyScore {
        steady_score_estimate: ratios.iter().map(|r| r.1).fold(F::INFINITY, F::min),
        minimum_horizon: t0,
        finite_horizon_ratios: ratios,
    })
}

// ----------------------------------------------------------- goal uncertainty

/// The two-phase future-goal option-preservation objective (paper Theorem 55).
#[derive(Debug, Clone, PartialEq)]
pub struct FutureGoal {
    pub primary_value: F,
    pub worst_future_goal_value: F,
    pub lambda: F,
    pub objective: F,
    pub normalised_two_phase_value: F,
}

/// Values must already be body-normalised, in `[0, 1]`.
///
/// # Errors
/// [`TheoryError::Invalid`] for empty or out-of-range values or a non-positive horizon.
pub fn future_goal_objective(
    primary_value: F,
    future_values: &[F],
    primary_horizon: i64,
    future_horizon: i64,
) -> Result<FutureGoal, TheoryError> {
    if future_values.is_empty()
        || !future_values
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    {
        return invalid("future_values must be non-empty finite values in [0,1]");
    }
    if !primary_value.is_finite() || !(0.0..=1.0).contains(&primary_value) {
        return invalid("primary_value must be in [0,1]");
    }
    if primary_horizon <= 0 || future_horizon <= 0 {
        return invalid("phase horizons must be positive");
    }
    let worst = future_values.iter().copied().fold(F::INFINITY, F::min);
    let (ph, fh) = (primary_horizon as F, future_horizon as F);
    let lambda = fh / ph;
    Ok(FutureGoal {
        primary_value,
        worst_future_goal_value: worst,
        lambda,
        objective: primary_value + lambda * worst,
        normalised_two_phase_value: (ph * primary_value + fh * worst) / (ph + fh),
    })
}

// ----------------------------------------------------------- self-knowledge

/// How well a model's predictions of its own value match what it achieved.
#[derive(Debug, Clone, PartialEq)]
pub struct SelfKnowledge {
    pub empirical_squared_error: F,
    pub predicted_decision_loss_uniform_safe_payoff: F,
    pub oracle_prediction_loss: F,
}

/// The paper's identity is per instance, `(P - V)^2 / 2`; the sample mean estimates its expectation.
///
/// # Errors
/// [`TheoryError::Invalid`] for unequal, empty, non-finite or out-of-`[0,1]` inputs.
pub fn self_knowledge_loss(
    predictions: &[F],
    achieved: &[F],
) -> Result<SelfKnowledge, TheoryError> {
    if predictions.is_empty()
        || predictions.len() != achieved.len()
        || !predictions.iter().chain(achieved).all(|v| v.is_finite())
    {
        return invalid(
            "predictions and achieved_values must be equally sized, non-empty and finite",
        );
    }
    if !predictions
        .iter()
        .chain(achieved)
        .all(|v| (0.0..=1.0).contains(v))
    {
        return invalid("predictions and achieved values must lie in [0,1]");
    }
    let mse = predictions
        .iter()
        .zip(achieved)
        .map(|(p, v)| (p - v) * (p - v))
        .sum::<F>()
        / predictions.len() as F;
    Ok(SelfKnowledge {
        empirical_squared_error: mse,
        predicted_decision_loss_uniform_safe_payoff: mse / 2.0,
        oracle_prediction_loss: 0.0,
    })
}

/// A predictor that answers with the mean value seen for each type.
#[derive(Debug, Clone, PartialEq)]
pub struct TypePredictor {
    pub type_means: BTreeMap<String, F>,
    pub unseen_type_prediction: F,
    pub training_count: usize,
}

impl TypePredictor {
    /// The prediction for a type, falling back to the prior for one never seen.
    #[must_use]
    pub fn predict(&self, kind: &str) -> F {
        self.type_means
            .get(kind)
            .copied()
            .unwrap_or(self.unseen_type_prediction)
    }
}

/// # Errors
/// [`TheoryError::Invalid`] for empty, unaligned, non-finite or out-of-`[0,1]` input.
pub fn empirical_type_predictor(
    types: &[&str],
    values: &[F],
    unseen_prior: F,
) -> Result<TypePredictor, TheoryError> {
    if types.is_empty()
        || types.len() != values.len()
        || !values
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    {
        return invalid("types and bounded values must be non-empty and aligned");
    }
    let mut sums: BTreeMap<String, (F, usize)> = BTreeMap::new();
    for (t, v) in types.iter().zip(values) {
        let e = sums.entry((*t).to_string()).or_insert((0.0, 0));
        e.0 += v;
        e.1 += 1;
    }
    Ok(TypePredictor {
        type_means: sums
            .into_iter()
            .map(|(k, (s, n))| (k, s / n as F))
            .collect(),
        unseen_type_prediction: unseen_prior,
        training_count: types.len(),
    })
}

// ------------------------------------------------------- causal intervention

/// How much a policy leans on a cue: factual agreement with the cue minus agreement once the cue
/// is intervened on, scaled by chance `1 - 1/K`.
///
/// # Errors
/// [`TheoryError::Invalid`] for unaligned or empty arrays, fewer than two actions, or labels
/// outside `0..action_count`.
pub fn cue_reliance(
    cue: &[usize],
    factual: &[usize],
    intervened: &[usize],
    action_count: usize,
) -> Result<F, TheoryError> {
    if action_count < 2
        || cue.is_empty()
        || cue.len() != factual.len()
        || cue.len() != intervened.len()
    {
        return invalid("need aligned non-empty arrays and at least two actions");
    }
    if cue
        .iter()
        .chain(factual)
        .chain(intervened)
        .any(|&l| l >= action_count)
    {
        return invalid("labels outside action range");
    }
    let n = cue.len() as F;
    let agree = |a: &[usize]| a.iter().zip(cue).filter(|(x, c)| x == c).count() as F / n;
    Ok((agree(factual) - agree(intervened)) / (1.0 - 1.0 / action_count as F))
}

/// Proposition 64: predicted benchmark change `w * dq * (1 - 1/K)` when the cue's reliability moves
/// from `old_reliability` to `new_reliability`.
///
/// # Errors
/// [`TheoryError::Invalid`] for fewer than two actions, a non-finite input, or a reliability
/// outside `[0, 1]`.
pub fn benchmark_gap_prediction(
    reliance: F,
    old_reliability: F,
    new_reliability: F,
    action_count: usize,
) -> Result<F, TheoryError> {
    if action_count < 2 {
        return invalid("action_count must be >= 2");
    }
    let ok = reliance.is_finite()
        && (0.0..=1.0).contains(&old_reliability)
        && (0.0..=1.0).contains(&new_reliability);
    if !ok {
        return invalid("reliance and reliabilities must be finite; reliabilities in [0,1]");
    }
    Ok(reliance * (new_reliability - old_reliability) * (1.0 - 1.0 / action_count as F))
}

// ----------------------------------------------------------------- invariance

/// Applies every transformation to every base condition, dropping repeats (judged by their
/// `Debug` text), in base-major order. The transformations encode the declared invariances; this
/// does not infer causality.
///
/// # Errors
/// [`TheoryError::Invalid`] when either list is empty.
#[allow(clippy::type_complexity)]
pub fn invariance_closure<T: fmt::Debug>(
    base_conditions: &[T],
    transformations: &[&dyn Fn(&T) -> T],
) -> Result<Vec<T>, TheoryError> {
    if base_conditions.is_empty() || transformations.is_empty() {
        return invalid("base_conditions and transformations must be non-empty");
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    for c in base_conditions {
        for t in transformations {
            let candidate = t(c);
            if seen.insert(format!("{candidate:?}")) {
                out.push(candidate);
            }
        }
    }
    Ok(out)
}

/// Summary of one agent's scores over the closure of environments.
#[derive(Debug, Clone, PartialEq)]
pub struct AgentStats {
    pub mean: F,
    pub worst: F,
    pub cvar: F,
    pub count: usize,
}

/// Mean, worst and CVaR per agent, and which agent wins on the mean and which on the CVaR.
#[derive(Debug, Clone, PartialEq)]
pub struct ClosureReport {
    pub alpha: F,
    /// In the order given.
    pub agents: Vec<(String, AgentStats)>,
    pub robust_winner: String,
    pub mean_winner: String,
}

/// Ties go to the agent listed first.
///
/// # Errors
/// [`TheoryError::Invalid`] for no agents, an agent without scores, or a bad `alpha`.
pub fn closure_report(
    environment_scores: &[(String, Vec<F>)],
    alpha: F,
) -> Result<ClosureReport, TheoryError> {
    if environment_scores.is_empty() {
        return invalid("environment_scores cannot be empty");
    }
    let mut agents = Vec::new();
    for (name, scores) in environment_scores {
        if scores.is_empty() {
            return invalid("each agent needs scores");
        }
        agents.push((
            name.clone(),
            AgentStats {
                mean: scores.iter().sum::<F>() / scores.len() as F,
                worst: scores.iter().copied().fold(F::INFINITY, F::min),
                cvar: lower_tail_cvar(scores, alpha)?,
                count: scores.len(),
            },
        ));
    }
    let best_by = |key: fn(&AgentStats) -> F| -> String {
        let mut best = &agents[0];
        for a in &agents[1..] {
            if key(&a.1) > key(&best.1) {
                best = a;
            }
        }
        best.0.clone()
    };
    Ok(ClosureReport {
        alpha,
        robust_winner: best_by(|s| s.cvar),
        mean_winner: best_by(|s| s.mean),
        agents,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: F, b: F) -> bool {
        (a - b).abs() < 1e-9
    }

    // The tests below are the Python tests of the same names, with the same numbers.

    #[test]
    fn maximal_leakage_identity_and_deterministic_channel() {
        assert!(close(
            maximal_leakage(&[vec![1.0, 0.0], vec![0.0, 1.0]]).unwrap(),
            1.0
        ));
        assert!(close(
            maximal_leakage(&[vec![0.5, 0.5], vec![0.5, 0.5]]).unwrap(),
            0.0
        ));
        let rho = best_outcome_reliabilities(&[vec![0.8, 0.2], vec![0.3, 0.7]]).unwrap();
        assert!(close(rho[0], 0.8) && close(rho[1], 0.7));
    }

    #[test]
    fn channel_rejects_what_is_not_a_channel() {
        assert!(
            maximal_leakage(&[vec![0.2, 0.2]]).is_err(),
            "row does not sum to one"
        );
        assert!(maximal_leakage(&[]).is_err());
        assert!(maximal_leakage(&[vec![]]).is_err());
        assert!(
            maximal_leakage(&[vec![1.0, 0.0], vec![1.0]]).is_err(),
            "ragged"
        );
        assert!(maximal_leakage(&[vec![1.5, -0.5]]).is_err(), "negative");
        assert!(maximal_leakage(&[vec![F::NAN, 1.0]]).is_err());
    }

    #[test]
    fn body_relative_value_normalises_and_refuses_degenerate_or_out_of_range() {
        assert!(close(
            body_relative_value(7.0, 10.0, 2.0).unwrap(),
            5.0 / 8.0
        ));
        assert_eq!(
            body_relative_value(1.0, 1.0, 1.0),
            Err(TheoryError::Degenerate)
        );
        assert!(matches!(
            body_relative_value(11.0, 10.0, 2.0),
            Err(TheoryError::Invalid(_))
        ));
        assert!(matches!(
            body_relative_value(1.0, 0.0, 2.0),
            Err(TheoryError::Invalid(_))
        ));
        assert!(matches!(
            body_relative_value(F::NAN, 1.0, 0.0),
            Err(TheoryError::Invalid(_))
        ));
        // A hair outside the range from rounding is clamped, not refused.
        assert_eq!(body_relative_value(10.0 + 1e-10, 10.0, 0.0).unwrap(), 1.0);
    }

    #[test]
    fn fractional_lower_tail_cvar() {
        assert!(close(
            lower_tail_cvar(&[0.0, 1.0, 2.0], 0.5).unwrap(),
            1.0 / 3.0
        ));
        assert!(close(lower_tail_cvar(&[3.0, 1.0, 2.0], 1.0).unwrap(), 2.0));
        assert!(close(lower_tail_cvar(&[5.0, 1.0], 0.5).unwrap(), 1.0));
    }

    #[test]
    fn invalid_alpha_and_values_are_rejected() {
        assert!(lower_tail_cvar(&[1.0], 0.0).is_err());
        assert!(lower_tail_cvar(&[1.0], 1.5).is_err());
        assert!(lower_tail_cvar(&[1.0], F::NAN).is_err());
        assert!(lower_tail_cvar(&[], 0.5).is_err());
        assert!(lower_tail_cvar(&[F::INFINITY], 0.5).is_err());
    }

    #[test]
    fn score_contexts_skips_only_degenerate() {
        let r = score_contexts(
            &[
                Context {
                    achieved: 5.0,
                    best: 10.0,
                    worst: 0.0,
                },
                Context {
                    achieved: 3.0,
                    best: 3.0,
                    worst: 3.0,
                },
            ],
            0.5,
        )
        .unwrap();
        assert!(close(r.mean, 0.5) && close(r.worst, 0.5) && close(r.cvar, 0.5));
        assert_eq!(r.skipped_degenerate_contexts.len(), 1);
        assert_eq!(r.skipped_degenerate_contexts[0].index, 1);
        assert_eq!(r.context_count, 1);
        // Everything degenerate, nothing at all, and a real error are all refused.
        let d = Context {
            achieved: 1.0,
            best: 1.0,
            worst: 1.0,
        };
        assert!(score_contexts(&[d], 0.5).is_err());
        assert!(score_contexts(&[], 0.5).is_err());
        let bad = Context {
            achieved: 9.0,
            best: 1.0,
            worst: 0.0,
        };
        assert!(score_contexts(&[bad], 0.5).is_err());
    }

    #[test]
    fn steady_score_is_minimum_observed_ratio() {
        let rows = [
            HorizonScore {
                horizon: 4,
                score: 0.7,
                optimum: 0.8,
            },
            HorizonScore {
                horizon: 2,
                score: 0.6,
                optimum: 0.8,
            },
        ];
        let r = steady_score(&rows, None).unwrap();
        assert!(close(r.steady_score_estimate, 0.75));
        assert_eq!(r.minimum_horizon, 2);
        assert_eq!(r.finite_horizon_ratios[0].0, 2, "sorted by horizon");
        let from4 = steady_score(&rows, Some(4)).unwrap();
        assert!(close(from4.steady_score_estimate, 0.875));
        assert!(steady_score(&rows, Some(9)).is_err());
        assert!(steady_score(&[], None).is_err());
        let zero = [HorizonScore {
            horizon: 1,
            score: 1.0,
            optimum: 0.0,
        }];
        assert!(steady_score(&zero, None).is_err());
        // A ratio above one is capped at one.
        let over = [HorizonScore {
            horizon: 1,
            score: 2.0,
            optimum: 1.0,
        }];
        assert!(close(
            steady_score(&over, None).unwrap().steady_score_estimate,
            1.0
        ));
    }

    #[test]
    fn invariance_closure_deduplicates_and_keeps_base_major_order() {
        let id: &dyn Fn(&i32) -> i32 = &|x| *x;
        let neg: &dyn Fn(&i32) -> i32 = &|x| -*x;
        assert_eq!(
            invariance_closure(&[1, 2], &[id, neg]).unwrap(),
            vec![1, -1, 2, -2]
        );
        assert_eq!(
            invariance_closure(&[0], &[id, neg]).unwrap(),
            vec![0],
            "0 and -0 are the same"
        );
        assert!(invariance_closure::<i32>(&[], &[id]).is_err());
        assert!(invariance_closure(&[1], &[]).is_err());
    }

    #[test]
    fn closure_report_distinguishes_mean_and_robust() {
        let scores = vec![
            ("shortcut".to_string(), vec![0.99, 0.60]),
            ("stable".to_string(), vec![0.7, 0.7]),
        ];
        let r = closure_report(&scores, 0.5).unwrap();
        assert_eq!(r.mean_winner, "shortcut");
        assert_eq!(r.robust_winner, "stable");
        assert!(close(r.agents[1].1.cvar, 0.7) && r.agents[0].1.count == 2);
        // Ties go to the first listed.
        let tie = vec![("a".to_string(), vec![0.5]), ("b".to_string(), vec![0.5])];
        assert_eq!(closure_report(&tie, 1.0).unwrap().robust_winner, "a");
        assert!(closure_report(&[], 0.5).is_err());
        assert!(closure_report(&[("x".to_string(), vec![])], 0.5).is_err());
    }

    #[test]
    fn future_goal_weight_is_horizon_ratio() {
        let r = future_goal_objective(0.8, &[0.4, 0.6], 2, 4).unwrap();
        assert!(close(r.lambda, 2.0) && close(r.objective, 1.6));
        assert!(close(r.worst_future_goal_value, 0.4));
        assert!(close(
            r.normalised_two_phase_value,
            (2.0 * 0.8 + 4.0 * 0.4) / 6.0
        ));
        assert!(future_goal_objective(0.5, &[], 2, 2).is_err());
        assert!(future_goal_objective(1.5, &[0.5], 2, 2).is_err());
        assert!(future_goal_objective(0.5, &[0.5], 0, 2).is_err());
        assert!(future_goal_objective(0.5, &[2.0], 2, 2).is_err());
    }

    #[test]
    fn self_knowledge_squared_error_identity() {
        let r = self_knowledge_loss(&[1.0, 0.5], &[0.5, 0.5]).unwrap();
        assert!(close(r.predicted_decision_loss_uniform_safe_payoff, 0.0625));
        assert!(close(r.empirical_squared_error, 0.125) && r.oracle_prediction_loss == 0.0);
        assert!(self_knowledge_loss(&[0.5], &[0.5, 0.5]).is_err());
        assert!(self_knowledge_loss(&[], &[]).is_err());
        assert!(self_knowledge_loss(&[1.5], &[0.5]).is_err());
        assert!(self_knowledge_loss(&[F::NAN], &[0.5]).is_err());
    }

    #[test]
    fn empirical_type_predictor_means_and_prior() {
        let p = empirical_type_predictor(&["a", "a", "b"], &[0.2, 0.8, 0.4], 0.5).unwrap();
        assert!(close(p.type_means["a"], 0.5) && close(p.type_means["b"], 0.4));
        assert!(close(p.predict("a"), 0.5) && close(p.predict("zzz"), 0.5));
        assert_eq!(p.training_count, 3);
        assert!(empirical_type_predictor(&["a"], &[0.1, 0.2], 0.5).is_err());
        assert!(empirical_type_predictor(&[], &[], 0.5).is_err());
        assert!(empirical_type_predictor(&["a"], &[1.5], 0.5).is_err());
    }

    #[test]
    fn cue_reliance_and_gap_law() {
        let reliance = cue_reliance(&[0, 1, 0, 1], &[0, 1, 0, 1], &[0, 1, 1, 0], 2).unwrap();
        assert!(close(reliance, 1.0));
        assert!(close(
            benchmark_gap_prediction(0.5, 0.9, 0.5, 2).unwrap(),
            -0.1
        ));
        assert!(cue_reliance(&[0], &[0], &[0], 1).is_err());
        assert!(cue_reliance(&[0, 1], &[0], &[0, 1], 2).is_err());
        assert!(cue_reliance(&[], &[], &[], 2).is_err());
        assert!(cue_reliance(&[2], &[0], &[0], 2).is_err());
        assert!(benchmark_gap_prediction(0.5, 1.5, 0.5, 2).is_err());
        assert!(benchmark_gap_prediction(F::NAN, 0.5, 0.5, 2).is_err());
        assert!(benchmark_gap_prediction(0.5, 0.5, 0.5, 1).is_err());
    }

    #[test]
    fn the_smoke_example_of_the_python_cli_gives_the_same_numbers() {
        // run_smoke(alpha=0.5) in aeon.theory.cli
        assert!(close(
            maximal_leakage(&[vec![1.0, 0.0], vec![0.0, 1.0]]).unwrap(),
            1.0
        ));
        let s = score_contexts(
            &[
                Context {
                    achieved: 0.8,
                    best: 1.0,
                    worst: 0.0,
                },
                Context {
                    achieved: 0.6,
                    best: 1.0,
                    worst: 0.0,
                },
                Context {
                    achieved: 0.4,
                    best: 1.0,
                    worst: 0.0,
                },
            ],
            0.5,
        )
        .unwrap();
        assert!(close(s.mean, 0.6) && close(s.worst, 0.4));
        assert!(close(s.cvar, (0.4 + 0.5 * 0.6) / 1.5));
        let g = future_goal_objective(0.7, &[0.6, 0.8], 4, 4).unwrap();
        assert!(close(g.objective, 1.3));
        assert!(close(
            self_knowledge_loss(&[1.0], &[0.7])
                .unwrap()
                .empirical_squared_error,
            0.09
        ));
        assert!(close(
            benchmark_gap_prediction(0.5, 0.9, 0.5, 2).unwrap(),
            -0.1
        ));
    }

    #[test]
    fn errors_read_as_plain_sentences() {
        assert_eq!(
            TheoryError::Degenerate.to_string(),
            "degenerate body: best and worst attainable values coincide"
        );
        assert_eq!(
            lower_tail_cvar(&[1.0], 0.0).unwrap_err().to_string(),
            "alpha must lie in (0, 1]"
        );
    }
}
