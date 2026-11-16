//! Multi-product competing diffusion rates with shared market boundary (A04).

use crate::inference::InnovationError;

/// Current market state for competing products.
#[derive(Debug, Clone, PartialEq)]
pub struct MarketState {
    /// Current adoption for each product, in the same order as the parameters.
    pub adoption: Vec<f64>,
}

/// Parameters for competing-product diffusion rates.
#[derive(Debug, Clone, PartialEq)]
pub struct CompetitionParameters {
    /// Shared market capacity across products.
    pub market_capacity: f64,
    /// Time at which each product enters the market.
    pub entry_times: Vec<f64>,
    /// Per-product innovation coefficients.
    pub p: Vec<f64>,
    /// Per-product imitation coefficients.
    pub q: Vec<f64>,
    /// Interaction matrix `alpha[i][j]` (product `j` effect on product `i`).
    pub interaction: Vec<Vec<f64>>,
}

/// Instantaneous adoption rates returned by [`competing_rates`].
#[derive(Debug, Clone, PartialEq)]
pub struct MarketRates {
    /// Instantaneous adoption rate for each product.
    pub rates: Vec<f64>,
}

/// Compute instantaneous adoption rates for competing products under a shared market capacity (A04).
/// Finite interaction coefficients may be signed; negative combined pressure is clipped to zero.
///
/// # Errors
/// Returns [`InnovationError`] on mismatched dimensions, invalid time or capacity,
/// non-finite parameters, negative state or `p`/`q` values, or non-finite results.
pub fn competing_rates(
    t: f64,
    state: &MarketState,
    params: &CompetitionParameters,
) -> Result<MarketRates, InnovationError> {
    let k = state.adoption.len();
    if k == 0
        || params.entry_times.len() != k
        || params.p.len() != k
        || params.q.len() != k
        || params.interaction.len() != k
        || params.interaction.iter().any(|row| row.len() != k)
    {
        return Err(InnovationError::new(
            "invalid_dimension",
            "competition state and parameter dimensions must match",
        ));
    }
    if !t.is_finite()
        || !params.market_capacity.is_finite()
        || params.market_capacity <= 0.0
        || state.adoption.iter().any(|x| !x.is_finite() || *x < 0.0)
        || params.entry_times.iter().any(|x| !x.is_finite())
        || params.p.iter().any(|x| !x.is_finite() || *x < 0.0)
        || params.q.iter().any(|x| !x.is_finite() || *x < 0.0)
        || params.interaction.iter().flatten().any(|x| !x.is_finite())
    {
        return Err(InnovationError::new(
            "invalid_parameter",
            "time and parameters must be finite; capacity must be positive and state, p, q nonnegative",
        ));
    }
    let total: f64 = state.adoption.iter().sum();
    if !total.is_finite() {
        return Err(InnovationError::new(
            "non_finite_result",
            "total market adoption must be finite",
        ));
    }
    let remaining = (params.market_capacity - total).max(0.0);
    let mut rates = vec![0.0_f64; k];
    if remaining == 0.0 {
        return Ok(MarketRates { rates });
    }
    for (i, rate_out) in rates.iter_mut().enumerate() {
        if t < params.entry_times[i] {
            continue;
        }
        let own_share = state.adoption[i] / params.market_capacity;
        let mut pressure = params.p[i] + params.q[i] * own_share;
        for j in 0..k {
            if i != j && t >= params.entry_times[j] {
                pressure += params.interaction[i][j] * (state.adoption[j] / params.market_capacity);
            }
        }
        if !pressure.is_finite() {
            return Err(InnovationError::new(
                "non_finite_result",
                "competition pressure must be finite",
            ));
        }
        let rate = pressure.max(0.0) * remaining;
        if !rate.is_finite() {
            return Err(InnovationError::new(
                "non_finite_result",
                "competition adoption rate must be finite",
            ));
        }
        *rate_out = rate;
    }
    Ok(MarketRates { rates })
}
