//! Typed time-grid, observation, unit, and denominator contracts (R02).

use crate::inference::InnovationError;

/// Strictly increasing, finite, non-empty time grid.
#[derive(Debug, Clone, PartialEq)]
pub struct TimeGrid {
    times: Vec<f64>,
}

impl TimeGrid {
    /// Borrow the validated strictly increasing time coordinates.
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.times
    }

    /// Number of time points in the grid.
    #[must_use]
    pub fn len(&self) -> usize {
        self.times.len()
    }

    /// Returns `true` if the grid is empty (never true for a constructed `TimeGrid`).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }
}

impl TryFrom<Vec<f64>> for TimeGrid {
    type Error = InnovationError;

    fn try_from(times: Vec<f64>) -> Result<Self, Self::Error> {
        if times.is_empty() {
            return Err(InnovationError::new(
                "empty_time_grid",
                "time grid must be nonempty",
            ));
        }
        if times.iter().any(|t| !t.is_finite()) {
            return Err(InnovationError::new(
                "non_finite_time",
                "time grid must contain only finite values",
            ));
        }
        if times.windows(2).any(|w| w[1] <= w[0]) {
            return Err(InnovationError::new(
                "unsorted_or_duplicate_time",
                "time grid must be strictly increasing without duplicates",
            ));
        }
        Ok(Self { times })
    }
}

/// Semantic kind of observed series; observations do not infer an underlying actor count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObservationKind {
    /// New adoptions during an observation interval.
    NewAdoption,
    /// Active users at the observation time.
    ActiveStock,
    /// Transactions, including repeat use by the same actor.
    Transactions,
    /// A flow measured per unit of time.
    Rate,
    /// The fraction attributable to a particular group or product.
    Share,
    /// An indicator of interest that need not represent adoption.
    Attention,
}

/// Measurement units for an observation series.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Units {
    /// Number of units or events.
    Count,
    /// Fraction of a whole, expressed on a zero-to-one scale.
    Proportion,
    /// Amount per unit of time.
    RatePerUnitTime,
    /// Amount expressed in monetary units.
    Currency,
    /// Value on the observation series’ index scale.
    Index,
}

/// Optional explicit denominator accompanying normalized or share observations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Denominator {
    /// Size of the reference population.
    Population(f64),
    /// Size of the potential market.
    MarketPotential(f64),
}

impl Denominator {
    fn validate(self) -> Result<(), InnovationError> {
        let value = match self {
            Self::Population(v) | Self::MarketPotential(v) => v,
        };
        if !value.is_finite() || value <= 0.0 {
            return Err(InnovationError::new(
                "invalid_denominator",
                "denominator must be finite and strictly positive",
            ));
        }
        Ok(())
    }
}

/// Typed observation series preserving missingness (`None`) distinct from zero (`Some(0.0)`).
#[derive(Debug, Clone, PartialEq)]
pub struct DomainObservationSeries {
    grid: TimeGrid,
    values: Vec<Option<f64>>,
    kind: ObservationKind,
    units: Units,
    denominator: Option<Denominator>,
}

impl DomainObservationSeries {
    /// Construct and validate a [`DomainObservationSeries`].
    ///
    /// # Errors
    /// Returns [`InnovationError`] on length mismatch, non-finite values, negative counts,
    /// shares outside `[0, 1]`, or incompatible units/denominators.
    pub fn try_new(
        grid: TimeGrid,
        values: Vec<Option<f64>>,
        kind: ObservationKind,
        units: Units,
        denominator: Option<Denominator>,
    ) -> Result<Self, InnovationError> {
        if values.len() != grid.len() {
            return Err(InnovationError::new(
                "length_mismatch",
                "values length must match time grid length",
            ));
        }
        if let Some(denom) = denominator {
            denom.validate()?;
        }
        match (kind, units) {
            (ObservationKind::Share, Units::Proportion)
            | (
                ObservationKind::NewAdoption
                | ObservationKind::ActiveStock
                | ObservationKind::Transactions,
                Units::Count | Units::Currency,
            )
            | (ObservationKind::Rate, Units::RatePerUnitTime | Units::Proportion)
            | (ObservationKind::Attention, Units::Index | Units::Count | Units::Proportion) => {}
            _ => {
                return Err(InnovationError::new(
                    "incompatible_units",
                    "observation kind and units combination is incompatible",
                ));
            }
        }
        if matches!(
            kind,
            ObservationKind::NewAdoption
                | ObservationKind::ActiveStock
                | ObservationKind::Transactions
        ) && denominator.is_some()
        {
            return Err(InnovationError::new(
                "incompatible_denominator",
                "raw count series cannot carry a share denominator",
            ));
        }
        for val in values.iter().flatten() {
            if !val.is_finite() {
                return Err(InnovationError::new(
                    "non_finite_observation",
                    "observation values must be finite when present",
                ));
            }
            match kind {
                ObservationKind::NewAdoption
                | ObservationKind::ActiveStock
                | ObservationKind::Transactions
                    if *val < 0.0 =>
                {
                    return Err(InnovationError::new(
                        "negative_count",
                        "count observations cannot be negative",
                    ));
                }
                ObservationKind::Share if *val < 0.0 || *val > 1.0 => {
                    return Err(InnovationError::new(
                        "invalid_share",
                        "share observations must lie in [0, 1]",
                    ));
                }
                _ => {}
            }
        }
        Ok(Self {
            grid,
            values,
            kind,
            units,
            denominator,
        })
    }

    /// Return the ordered observation times.
    #[must_use]
    pub fn grid(&self) -> &TimeGrid {
        &self.grid
    }

    /// Return observations in grid order, with missing values represented by `None`.
    #[must_use]
    pub fn values(&self) -> &[Option<f64>] {
        &self.values
    }

    /// Return the quantity represented by the series.
    #[must_use]
    pub fn kind(&self) -> ObservationKind {
        self.kind
    }

    /// Return the measurement units of the observations.
    #[must_use]
    pub fn units(&self) -> Units {
        self.units
    }

    /// Return the supplied normalization denominator, if any.
    #[must_use]
    pub fn denominator(&self) -> Option<Denominator> {
        self.denominator
    }
}

/// Evaluate cumulative Bass diffusion $F(t) = m \frac{1 - e^{-(p+q)t}}{1 + (q/p)e^{-(p+q)t}}$ (R01).
///
/// # Errors
/// Returns [`InnovationError`] if `t < 0`, `p <= 0`, `q < 0`, `m <= 0`, or any input is non-finite.
pub fn bass_cumulative(t: f64, p: f64, q: f64, m: f64) -> Result<f64, InnovationError> {
    if !t.is_finite() || t < 0.0 {
        return Err(InnovationError::new(
            "invalid_time",
            "t must be finite and nonnegative",
        ));
    }
    if !p.is_finite() || p <= 0.0 {
        return Err(InnovationError::new(
            "invalid_parameter",
            "p must be finite and strictly positive",
        ));
    }
    if !q.is_finite() || q < 0.0 {
        return Err(InnovationError::new(
            "invalid_parameter",
            "q must be finite and nonnegative",
        ));
    }
    if !m.is_finite() || m <= 0.0 {
        return Err(InnovationError::new(
            "invalid_parameter",
            "m must be finite and strictly positive",
        ));
    }
    if t == 0.0 {
        return Ok(0.0);
    }
    let (x, ratio_term) = bass_x_and_ratio(t, p, q)?;
        let value = bass_cumulative_value(x, p, q, m, t, ratio_term);
    Ok(value.clamp(0.0, m))
}
pub(crate) fn bass_curve(p: f64, q: f64, m: f64) -> impl Fn(f64) -> (f64, f64) {
    let scale = p.max(q);
    let normalized_sum = p / scale + q / scale;
    let log_m = m.ln();
    let log_p = p.ln();
    let log_sum = scale.ln() + normalized_sum.ln();
    let log_ratio = q.ln() - log_p;
    move |t| {
        if t == 0.0 {
            return (0.0, m * p);
        }
        let elapsed = (scale * t) * normalized_sum;
        if elapsed == f64::INFINITY {
            return (m, 0.0);
        }
        if elapsed < f64::MIN_POSITIVE {
            // F(t) = p*t to relative accuracy O((p+q)*t). Keep the
            // market-scaled level representable even if p*t underflows.
            return ((log_m + log_p + t.ln()).exp(), m * p);
        }
        let odds = log_ratio - elapsed;
        let log_denominator = odds.max(0.0) + (-odds.abs()).exp().ln_1p();
        let level = (log_m + (-(-elapsed).exp_m1()).ln() - log_denominator)
            .exp()
            .min(m);
        let rate = (log_m + 2.0 * log_sum - log_p - elapsed - 2.0 * log_denominator).exp();
        (level, rate)
    }
}
    fn bass_cumulative_value(x: f64, p: f64, q: f64, m: f64, t: f64, ratio_term: f64) -> f64 {
        let scale = p.max(q);
    let log_rate = scale.ln() + (p / scale + q / scale).ln();
    if x < 1e-8 {
        let log_value = m.ln() + log_rate + t.ln() - ratio_term.ln_1p();
        if log_value >= -700.0 {
            log_value.exp()
        } else {
            let scale = p.max(q);
            let denom_ratio = (p / scale + q / scale) / (p / scale + (q / scale) * (-x).exp());
            let numer_ratio = if x == 0.0 { 1.0 } else { -(-x).exp_m1() / x };
            let correction = numer_ratio * denom_ratio;
            let (lm, lp, lt) = (m.ln(), p.ln(), t.ln());
            if (lm + lp).abs() <= (lm + lt).abs() && (lm + lp).abs() <= (lp + lt).abs() {
                (m * p) * t * correction
            } else if (lm + lt).abs() <= (lp + lt).abs() {
                (m * t) * p * correction
            } else {
                (p * t) * m * correction
            }
        }
    } else {
        m * (-(-x).exp_m1()) / (1.0 + ratio_term)
        }
    }
    




















fn bass_x_and_ratio(t: f64, p: f64, q: f64) -> Result<(f64, f64), InnovationError> {
    // Scale each rate by time before summing so p + q cannot overflow
    // when the rate-time product itself is representable.
    let x = p * t + q * t;
    if x == 0.0 && p <= f64::MIN_POSITIVE {
        return Err(InnovationError::new(
            "numerical_underflow",
            "rate-time product underflows to zero",
        ));
    }
    if q > 0.0 && q.ln() - p.ln() > f64::MAX.ln() && q.ln() - p.ln() - x < -f64::MAX.ln() {
        return Err(InnovationError::new(
            "non_finite_result",
            "rate-time product is not representable",
        ));
    }
    let ratio_term = if q == 0.0 {
        0.0
    } else {
        (q.ln() - p.ln() - x).exp()
    };
    Ok((x, ratio_term))
}
