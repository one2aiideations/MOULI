//! Splitting a model's layers across machines in proportion to what each can do, and deciding
//! whether splitting is worth it at all.

/// One machine as the planner sees it.
#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    /// Stable name.
    pub id: String,
    /// Memory (MB) that can hold weights: VRAM for a GPU stage, free RAM for a CPU stage.
    pub mem_mb: u64,
    /// Relative speed: memory bandwidth in GB/s is a good one, since generating a token reads
    /// every weight once.
    pub speed: f64,
    /// Round trip to this node from the one that serves the API (0 for itself).
    pub rtt_ms: f64,
}

/// The model to place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Model {
    /// Transformer layers.
    pub layers: usize,
    /// Memory one layer needs (MB), including its share of the key/value cache.
    pub layer_mb: u64,
    /// Memory the output head needs on the last stage (MB).
    pub head_mb: u64,
}

/// Layers `lo..hi` on a node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Share {
    /// The node's id.
    pub node: String,
    /// First layer.
    pub lo: usize,
    /// One past the last layer.
    pub hi: usize,
}

/// What to do with a model.
#[derive(Debug, Clone, PartialEq)]
pub enum Route {
    /// Everything on one machine; no pipeline.
    Local(String),
    /// Layers spread over several, in order; the last one holds the head.
    Pipeline(Vec<Share>),
}

/// Why no plan exists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanError {
    /// No machines were given.
    NoNodes,
    /// All machines together are too small.
    TooBig {
        /// Memory needed (MB).
        need_mb: u64,
        /// Memory available (MB).
        have_mb: u64,
    },
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlanError::NoNodes => f.write_str("no machines to place the model on"),
            PlanError::TooBig { need_mb, have_mb } => write!(
                f,
                "the model needs {need_mb} MB and all machines together have {have_mb} MB"
            ),
        }
    }
}

impl std::error::Error for PlanError {}

/// How many layers each node takes: proportional to `weights`, never more than `caps`, and every
/// layer placed. `None` when the caps cannot hold `layers`.
#[must_use]
pub fn partition(layers: usize, caps: &[usize], weights: &[f64]) -> Option<Vec<usize>> {
    let n = caps.len();
    if n == 0 || weights.len() != n || caps.iter().sum::<usize>() < layers {
        return None;
    }
    let mut take = vec![0usize; n];
    let mut fixed = vec![false; n];
    let mut left = layers;
    // A node whose proportional share is over its cap gets the cap; share the rest among the others.
    loop {
        let total: f64 = (0..n)
            .filter(|&i| !fixed[i])
            .map(|i| weights[i].max(1e-9))
            .sum();
        let mut again = false;
        for i in 0..n {
            if !fixed[i] && left as f64 * weights[i].max(1e-9) / total > caps[i] as f64 {
                take[i] = caps[i];
                left -= caps[i];
                fixed[i] = true;
                again = true;
            }
        }
        if !again {
            break;
        }
    }
    let free: Vec<usize> = (0..n).filter(|&i| !fixed[i]).collect();
    if free.is_empty() {
        return (left == 0).then_some(take);
    }
    let total: f64 = free.iter().map(|&i| weights[i].max(1e-9)).sum();
    let mut frac = Vec::new();
    let mut placed = 0;
    for &i in &free {
        let ideal = left as f64 * weights[i].max(1e-9) / total;
        take[i] = ideal.floor() as usize;
        placed += take[i];
        frac.push((ideal - ideal.floor(), i));
    }
    // Largest remainders get the leftover layers, if their caps allow.
    frac.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut rest = left - placed;
    while rest > 0 {
        let mut gave = false;
        for &(_, i) in &frac {
            if rest > 0 && take[i] < caps[i] {
                take[i] += 1;
                rest -= 1;
                gave = true;
            }
        }
        if !gave {
            return None;
        }
    }
    Some(take)
}

/// Estimated milliseconds per token for `shares` (layers per node in pipeline order): each stage
/// works its layers at its speed, and each hop to another machine costs one round trip.
#[must_use]
pub fn token_ms(model: &Model, nodes: &[&Node], counts: &[usize]) -> f64 {
    // `speed` is GB/s; a layer reads `layer_mb` MB, so it takes layer_mb / speed ms.
    nodes
        .iter()
        .zip(counts)
        .filter(|(_, &c)| c > 0)
        .map(|(n, &c)| c as f64 * model.layer_mb as f64 / n.speed.max(1e-9) + n.rtt_ms)
        .sum()
}

/// Places `model` on `nodes`: on one machine when one is big enough and splitting would not make
/// tokens faster, otherwise across the fewest machines that give the best estimated speed.
///
/// # Errors
/// [`PlanError`] when nothing fits.
pub fn route(model: &Model, nodes: &[Node]) -> Result<Route, PlanError> {
    if nodes.is_empty() {
        return Err(PlanError::NoNodes);
    }
    let need = model.layers as u64 * model.layer_mb + model.head_mb;
    let have: u64 = nodes.iter().map(|n| n.mem_mb).sum();
    if have < need {
        return Err(PlanError::TooBig {
            need_mb: need,
            have_mb: have,
        });
    }
    let mut sorted: Vec<&Node> = nodes.iter().collect();
    sorted.sort_by(|a, b| b.speed.total_cmp(&a.speed).then(a.id.cmp(&b.id)));
    let mut best: Option<(f64, Vec<(&Node, usize)>)> = None;
    for k in 1..=sorted.len() {
        let mut group: Vec<&Node> = sorted[..k].to_vec();
        // The head goes on the machine with the most memory, which is placed last.
        group.sort_by_key(|n| n.mem_mb);
        let caps: Vec<usize> = group
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let mem = if i + 1 == group.len() {
                    n.mem_mb.saturating_sub(model.head_mb)
                } else {
                    n.mem_mb
                };
                (mem / model.layer_mb.max(1)) as usize
            })
            .collect();
        let weights: Vec<f64> = group.iter().map(|n| n.speed).collect();
        let Some(counts) = partition(model.layers, &caps, &weights) else {
            continue;
        };
        let ms = token_ms(model, &group, &counts);
        if best.as_ref().is_none_or(|(b, _)| ms < *b * 0.97) {
            best = Some((
                ms,
                group
                    .into_iter()
                    .zip(counts)
                    .filter(|(_, c)| *c > 0)
                    .collect(),
            ));
        }
    }
    let Some((_, placed)) = best else {
        return Err(PlanError::TooBig {
            need_mb: need,
            have_mb: have,
        });
    };
    if placed.len() == 1 {
        return Ok(Route::Local(placed[0].0.id.clone()));
    }
    let mut lo = 0;
    let mut shares = Vec::new();
    for (n, c) in placed {
        shares.push(Share {
            node: n.id.clone(),
            lo,
            hi: lo + c,
        });
        lo += c;
    }
    Ok(Route::Pipeline(shares))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(id: &str, mem_mb: u64, speed: f64, rtt_ms: f64) -> Node {
        Node {
            id: id.into(),
            mem_mb,
            speed,
            rtt_ms,
        }
    }

    const M: Model = Model {
        layers: 32,
        layer_mb: 100,
        head_mb: 300,
    };

    #[test]
    fn layers_follow_speed() {
        assert_eq!(partition(30, &[100, 100], &[2.0, 1.0]), Some(vec![20, 10]));
        let t = partition(32, &[100, 100, 100], &[1.0, 1.0, 1.0]).unwrap();
        assert_eq!(t.iter().sum::<usize>(), 32);
        assert!(t.iter().all(|&c| c == 10 || c == 11));
    }

    #[test]
    fn a_small_node_is_filled_and_the_rest_goes_to_the_others() {
        // The fast node would get 24 of 32 but only holds 8.
        let t = partition(32, &[8, 100], &[3.0, 1.0]).unwrap();
        assert_eq!(t, vec![8, 24]);
        assert_eq!(partition(32, &[8, 8], &[1.0, 1.0]), None);
        assert_eq!(partition(0, &[], &[]), None);
    }

    #[test]
    fn every_layer_is_placed_once_whatever_the_weights() {
        for layers in 1..40 {
            let t = partition(layers, &[40, 17, 9], &[5.0, 0.3, 2.2]).unwrap();
            assert_eq!(t.iter().sum::<usize>(), layers);
            assert!(t[0] <= 40 && t[1] <= 17 && t[2] <= 9);
        }
    }

    #[test]
    fn a_model_that_fits_one_fast_machine_stays_there() {
        // 3500 MB model; the second node is slow and far.
        let nodes = [node("a", 8000, 40.0, 0.0), node("b", 8000, 10.0, 20.0)];
        assert_eq!(route(&M, &nodes), Ok(Route::Local("a".into())));
    }

    #[test]
    fn a_model_too_big_for_one_machine_is_split_by_speed() {
        let nodes = [node("a", 2500, 30.0, 0.0), node("b", 2500, 10.0, 1.0)];
        let Ok(Route::Pipeline(shares)) = route(&M, &nodes) else {
            panic!("expected a pipeline");
        };
        assert_eq!(shares.len(), 2);
        assert_eq!(shares[0].lo, 0);
        assert_eq!(shares[1].hi, 32);
        assert_eq!(shares[0].hi, shares[1].lo);
        assert!(shares.iter().all(|s| s.hi > s.lo));
    }

    #[test]
    fn a_slow_link_is_not_worth_it_when_one_machine_is_enough() {
        // b is as fast as a, but 80 ms away: splitting would add more than it saves.
        let nodes = [node("a", 8000, 20.0, 0.0), node("b", 8000, 20.0, 80.0)];
        assert_eq!(route(&M, &nodes), Ok(Route::Local("a".into())));
    }

    #[test]
    fn nothing_fits_is_an_error() {
        assert_eq!(route(&M, &[]), Err(PlanError::NoNodes));
        let small = [node("a", 1000, 10.0, 0.0), node("b", 1000, 10.0, 0.0)];
        assert!(matches!(route(&M, &small), Err(PlanError::TooBig { .. })));
    }

    #[test]
    fn the_head_goes_where_there_is_room() {
        // Both could hold 16 layers, but only b has room for the head too.
        let nodes = [node("a", 1600, 10.0, 0.0), node("b", 2000, 10.0, 0.0)];
        let Ok(Route::Pipeline(s)) = route(&M, &nodes) else {
            panic!("expected a pipeline");
        };
        assert_eq!(s.last().unwrap().node, "b");
        assert!(s.last().unwrap().hi - s.last().unwrap().lo <= 17);
    }
}
