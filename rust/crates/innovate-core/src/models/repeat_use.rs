//! Repeat-use, switching, and abandonment stock-flow conservation (A05).

use crate::inference::InnovationError;

/// Active-user stock vector across products/states.
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveUseState {
    /// Active-user stock for each product or state.
    pub active: Vec<f64>,
    /// Accumulated start flows for each product or state.
    pub cumulative_starts: Vec<f64>,
    /// Accumulated stop flows for each product or state.
    pub cumulative_stops: Vec<f64>,
}

/// Flow rates per unit time: starts, abandonment/stops, and pairwise switching matrix `switch[from][to]`.
#[derive(Debug, Clone, PartialEq)]
pub struct UseRates {
    /// Start flow per unit time for each product or state.
    pub starts: Vec<f64>,
    /// Stop flow per unit time for each product or state.
    pub stops: Vec<f64>,
    /// Switching flow per unit time, indexed by source then destination.
    pub switch: Vec<Vec<f64>>,
}

/// Supply intensity (transactions per active user per unit time) separating transactions from actor counts.
#[derive(Debug, Clone, PartialEq)]
pub struct SupplyIntensity {
    /// Expected prescriptions per active user per unit time, by product.
    pub prescriptions_per_active: Vec<f64>,
}

/// Advance [`ActiveUseState`] by `dt`, enforcing exact stock-flow balance (A05).
///
/// $\Delta A_i = (\text{starts}_i + \sum_{j \ne i} \text{switch}_{j \to i} - \text{stops}_i - \sum_{j \ne i} \text{switch}_{i \to j}) \Delta t$.
///
/// # Errors
/// Returns [`InnovationError`] on invalid rates or stocks, dimension mismatches,
/// negative resulting stock, or non-finite computed results.
pub fn step_active_use(
    state: &ActiveUseState,
    rates: &UseRates,
    dt: f64,
) -> Result<ActiveUseState, InnovationError> {
    let k = state.active.len();
    if k == 0
        || state.cumulative_starts.len() != k
        || state.cumulative_stops.len() != k
        || rates.starts.len() != k
        || rates.stops.len() != k
        || rates.switch.len() != k
        || rates.switch.iter().any(|row| row.len() != k)
    {
        return Err(InnovationError::new(
            "invalid_dimension",
            "active use state and rates dimensions must match",
        ));
    }
    if !dt.is_finite()
        || dt < 0.0
        || state.active.iter().any(|x| !x.is_finite() || *x < 0.0)
        || state
            .cumulative_starts
            .iter()
            .any(|x| !x.is_finite() || *x < 0.0)
        || state
            .cumulative_stops
            .iter()
            .any(|x| !x.is_finite() || *x < 0.0)
        || rates.starts.iter().any(|x| !x.is_finite() || *x < 0.0)
        || rates.stops.iter().any(|x| !x.is_finite() || *x < 0.0)
        || rates
            .switch
            .iter()
            .flatten()
            .any(|x| !x.is_finite() || *x < 0.0)
    {
        return Err(InnovationError::new(
            "invalid_input",
            "stocks, rates, and dt must be finite and nonnegative",
        ));
    }

    if dt == 0.0 {
        return Ok(state.clone());
    }

    let mut next_active = Vec::with_capacity(k);
    let mut next_starts = Vec::with_capacity(k);
    let mut next_stops = Vec::with_capacity(k);
    for i in 0..k {
        let in_switch: f64 = (0..k).filter(|&j| j != i).map(|j| rates.switch[j][i]).sum();
        let out_switch: f64 = (0..k).filter(|&j| j != i).map(|j| rates.switch[i][j]).sum();
        let updated =
            state.active[i] + (rates.starts[i] + in_switch - rates.stops[i] - out_switch) * dt;
        let updated_starts = state.cumulative_starts[i] + rates.starts[i] * dt;
        let updated_stops = state.cumulative_stops[i] + rates.stops[i] * dt;
        if !updated.is_finite() || !updated_starts.is_finite() || !updated_stops.is_finite() {
            return Err(InnovationError::new(
                "non_finite_result",
                "active use update must be finite",
            ));
        }
        if updated < -1e-12 {
            return Err(InnovationError::new(
                "negative_stock",
                "active use stock cannot become negative",
            ));
        }
        next_active.push(updated.max(0.0));
        next_starts.push(updated_starts);
        next_stops.push(updated_stops);
    }
    Ok(ActiveUseState {
        active: next_active,
        cumulative_starts: next_starts,
        cumulative_stops: next_stops,
    })
}

/// Convert active user stock to expected transaction/prescription rates (A05).
///
/// # Errors
/// Returns [`InnovationError`] on mismatched lengths, invalid active stocks or
/// intensities, or non-finite computed rates.
pub fn expected_transactions(
    state: &ActiveUseState,
    supply: &SupplyIntensity,
) -> Result<Vec<f64>, InnovationError> {
    if state.active.len() != supply.prescriptions_per_active.len() {
        return Err(InnovationError::new(
            "invalid_dimension",
            "supply intensity must match active stock dimension",
        ));
    }
    state
        .active
        .iter()
        .zip(&supply.prescriptions_per_active)
        .map(|(&a, &s)| {
            if !a.is_finite() || a < 0.0 {
                return Err(InnovationError::new(
                    "invalid_active_stock",
                    "active stock must be finite and nonnegative",
                ));
            }
            if !s.is_finite() || s < 0.0 {
                return Err(InnovationError::new(
                    "invalid_supply_intensity",
                    "supply intensity must be finite and nonnegative",
                ));
            }
            let transactions = a * s;
            if !transactions.is_finite() {
                return Err(InnovationError::new(
                    "non_finite_result",
                    "expected transaction rate must be finite",
                ));
            }
            Ok(transactions)
        })
        .collect()
}
