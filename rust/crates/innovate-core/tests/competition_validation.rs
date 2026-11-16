use innovate_core::models::competition::{CompetitionParameters, MarketState, competing_rates};

fn fixture() -> (MarketState, CompetitionParameters) {
    (
        MarketState {
            adoption: vec![100.0, 50.0],
        },
        CompetitionParameters {
            market_capacity: 1000.0,
            entry_times: vec![0.0, 2.0],
            p: vec![0.02, 0.03],
            q: vec![0.3, 0.4],
            interaction: vec![vec![0.0, -0.1], vec![0.05, 0.0]],
        },
    )
}

#[test]
fn rejects_nonfinite_launch_times_and_interactions() {
    let (state, params) = fixture();
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut invalid_time = params.clone();
        invalid_time.entry_times[1] = value;
        assert_eq!(
            competing_rates(1.0, &state, &invalid_time)
                .unwrap_err()
                .code,
            "invalid_parameter"
        );
        for (i, j) in [(0, 0), (0, 1)] {
            let mut invalid_interaction = params.clone();
            invalid_interaction.interaction[i][j] = value;
            assert_eq!(
                competing_rates(1.0, &state, &invalid_interaction)
                    .unwrap_err()
                    .code,
                "invalid_parameter"
            );
        }
    }
}

#[test]
fn rejects_unrepresentable_total_pressure_and_rates() {
    let (state, params) = fixture();
    let mut total_overflow = state.clone();
    total_overflow.adoption = vec![f64::MAX, f64::MAX];
    let mut huge_capacity = params.clone();
    huge_capacity.market_capacity = f64::MAX;
    assert_eq!(
        competing_rates(1.0, &total_overflow, &huge_capacity)
            .unwrap_err()
            .code,
        "non_finite_result"
    );

    let single = MarketState {
        adoption: vec![1.0],
    };
    let mut large_pressure = CompetitionParameters {
        market_capacity: 2.0,
        entry_times: vec![0.0],
        p: vec![f64::MAX],
        q: vec![f64::MAX],
        interaction: vec![vec![0.0]],
    };
    assert_eq!(
        competing_rates(1.0, &single, &large_pressure)
            .unwrap_err()
            .code,
        "non_finite_result"
    );
    // Finite pressure, but multiplication by the remaining market overflows.
    large_pressure.q[0] = 0.0;
    let empty = MarketState {
        adoption: vec![0.0],
    };
    assert_eq!(
        competing_rates(1.0, &empty, &large_pressure)
            .unwrap_err()
            .code,
        "non_finite_result"
    );
}

#[test]
fn signed_interactions_entry_and_saturated_market_keep_their_semantics() {
    let (state, params) = fixture();
    let before = competing_rates(1.0, &state, &params).unwrap();
    assert!((before.rates[0] - 42.5).abs() < 1e-12);
    assert_eq!(before.rates[1], 0.0);
    let after = competing_rates(2.0, &state, &params).unwrap();
    assert!((after.rates[0] - 38.25).abs() < 1e-12);
    assert!((after.rates[1] - 46.75).abs() < 1e-12);
    let mut suppressing = params.clone();
    suppressing.interaction[0][1] = -10.0;
    assert_eq!(
        competing_rates(2.0, &state, &suppressing).unwrap().rates[0],
        0.0
    );

    let saturated = MarketState {
        adoption: vec![1000.0, 0.0],
    };
    let mut extreme = params;
    extreme.p[0] = f64::MAX;
    extreme.q[0] = f64::MAX;
    assert_eq!(
        competing_rates(2.0, &saturated, &extreme).unwrap().rates,
        vec![0.0, 0.0]
    );
    extreme.entry_times[1] = f64::NAN;
    assert_eq!(
        competing_rates(2.0, &saturated, &extreme).unwrap_err().code,
        "invalid_parameter"
    );
}
