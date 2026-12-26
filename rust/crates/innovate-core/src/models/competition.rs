//! Multi-product competing diffusion rates with shared market boundary (A04).

use crate::inference::InnovationError;

/// Current market state for competing products.
#[derive(Debug, Clone, PartialEq)]
pub struct MarketState {
    /// Current adoption for each product in parameter order.
    pub adoption: Vec<f64>,
}

/// Parameters for competing-product diffusion rates.
#[derive(Debug, Clone, PartialEq)]
pub struct CompetitionParameters {
    /// Total capacity shared by all products.
    pub market_capacity: f64,
    /// First time each product can contribute to adoption rates.
    pub entry_times: Vec<f64>,
    /// Innovation coefficient for each product, independent of current share.
    pub p: Vec<f64>,
    /// Imitation coefficient multiplying each product’s own share of capacity.
    pub q: Vec<f64>,
    /// Interaction matrix `alpha[i][j]` (product `j` effect on product `i`).
    pub interaction: Vec<Vec<f64>>,
}

/// Instantaneous adoption rates returned by [`competing_rates`].
#[derive(Debug, Clone, PartialEq)]
pub struct MarketRates {
    /// Nonnegative adoption per unit time for each product, zero before entry.
    pub rates: Vec<f64>,
}

/// Compute instantaneous adoption rates for competing products under a shared market capacity (A04).
///
/// # Errors
/// Returns [`InnovationError`] on mismatched dimensions, negative states, or non-finite inputs.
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
        || t < 0.0
        || !params.market_capacity.is_finite()
        || params.market_capacity <= 0.0
        || state.adoption.iter().any(|x| !x.is_finite() || *x < 0.0)
        || params.entry_times.iter().any(|x| !x.is_finite())
        || params.p.iter().any(|x| !x.is_finite() || *x < 0.0)
        || params.q.iter().any(|x| !x.is_finite() || *x < 0.0)
        || params
            .interaction
            .iter()
            .flatten()
            .any(|x| !x.is_finite())
    {
        return Err(InnovationError::new(
            "invalid_parameter",
            "competition inputs must be finite, with nonnegative time, adoption, and coefficients",
        ));
    }
    let total: f64 = state.adoption.iter().sum();
    if !total.is_finite() {
        return Err(InnovationError::new(
            "non_finite_result",
            "competing rate result must be finite",
        ));
    }
    let remaining = (params.market_capacity - total).max(0.0);
    let mut rates = vec![0.0; k];
    for i in 0..k {
        if t < params.entry_times[i] {
            continue;
        }
        let interaction_pressure: f64 = (0..k)
            .filter(|&j| j != i && t >= params.entry_times[j])
            .map(|j| params.interaction[i][j] * (state.adoption[j] / params.market_capacity))
            .sum();
        if !interaction_pressure.is_finite() {
            return Err(InnovationError::new(
                "non_finite_result",
                "competing rate result must be finite",
            ));
        }
        if remaining == 0.0 {
            continue;
        }
        let own_share = state.adoption[i] / params.market_capacity;
        let pressure = params.p[i] + params.q[i] * own_share + interaction_pressure;
        let rate = pressure * remaining;
        if !rate.is_finite() {
            return Err(InnovationError::new(
                "non_finite_result",
                "competing rate result must be finite",
            ));
        }
        rates[i] = rate.max(0.0);
    }
    Ok(MarketRates { rates })
}
