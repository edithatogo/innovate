use innovate_core::models::repeat_use::{
    ActiveUseState, SupplyIntensity, UseRates, expected_transactions, step_active_use,
};

#[test]
fn repeat_use_conserves_stock_flows_and_separates_transactions() {
    let state = ActiveUseState {
        active: vec![100.0, 50.0],
        cumulative_starts: vec![100.0, 50.0],
        cumulative_stops: vec![0.0, 0.0],
    };
    let rates = UseRates {
        starts: vec![10.0, 5.0],
        stops: vec![4.0, 2.0],
        switch: vec![vec![0.0, 3.0], vec![1.0, 0.0]],
    };
    let next = step_active_use(&state, &rates, 2.0).unwrap();
    // Product 0: 100 + (10 + 1 - 4 - 3)*2 = 108
    // Product 1: 50 + (5 + 3 - 2 - 1)*2 = 60
    assert!((next.active[0] - 108.0).abs() < 1e-12);
    assert!((next.active[1] - 60.0).abs() < 1e-12);

    // Total stock balances total starts minus total stops across switching.
    let delta_total: f64 = next.active.iter().sum::<f64>() - state.active.iter().sum::<f64>();
    let net_starts: f64 = next.cumulative_starts.iter().sum::<f64>()
        - state.cumulative_starts.iter().sum::<f64>()
        - (next.cumulative_stops.iter().sum::<f64>() - state.cumulative_stops.iter().sum::<f64>());
    assert!((delta_total - net_starts).abs() < 1e-12);

    // Expected transactions are scaled by supply intensity, distinct from actor counts.
    let tx = expected_transactions(
        &next,
        &SupplyIntensity {
            prescriptions_per_active: vec![2.5, 0.0],
        },
    )
    .unwrap();
    assert!((tx[0] - 270.0).abs() < 1e-12);
    assert_eq!(tx[1], 0.0);
}

#[test]
fn repeat_use_rejects_invalid_accumulated_flows() {
    let rates = UseRates {
        starts: vec![0.0],
        stops: vec![0.0],
        switch: vec![vec![0.0]],
    };
    for value in [-1.0, f64::NAN, f64::INFINITY] {
        for invalid_starts in [true, false] {
            let mut state = ActiveUseState {
                active: vec![1.0],
                cumulative_starts: vec![1.0],
                cumulative_stops: vec![0.0],
            };
            if invalid_starts {
                state.cumulative_starts[0] = value;
            } else {
                state.cumulative_stops[0] = value;
            }
            assert_eq!(
                step_active_use(&state, &rates, 1.0).unwrap_err().code,
                "invalid_input"
            );
        }
    }
}

#[test]
fn repeat_use_rejects_unrepresentable_stock_and_flow_updates() {
    let cases = [
        // Active stock overflows.
        (f64::MAX, 0.0, 0.0, f64::MAX, 0.0, 1.0),
        // Each accumulated counter can overflow even if active stock remains finite.
        (0.0, f64::MAX, 0.0, f64::MAX, 0.0, 1.0),
        (f64::MAX, 0.0, f64::MAX, 0.0, f64::MAX, 1.0),
        // A negative infinity must not be reported as an ordinary finite deficit.
        (0.0, 0.0, 0.0, 0.0, f64::MAX, 2.0),
    ];
    for (active, cumulative_starts, cumulative_stops, starts, stops, dt) in cases {
        let state = ActiveUseState {
            active: vec![active],
            cumulative_starts: vec![cumulative_starts],
            cumulative_stops: vec![cumulative_stops],
        };
        let rates = UseRates {
            starts: vec![starts],
            stops: vec![stops],
            switch: vec![vec![0.0]],
        };
        assert_eq!(
            step_active_use(&state, &rates, dt).unwrap_err().code,
            "non_finite_result"
        );
    }
}

#[test]
fn repeat_use_zero_time_preserves_state_even_with_extreme_rates() {
    // A zero-length step must not turn an overflowing intermediate into lost stock.
    let state = ActiveUseState {
        active: vec![1.0, 1.0],
        cumulative_starts: vec![1.0, 1.0],
        cumulative_stops: vec![0.0, 0.0],
    };
    let rates = UseRates {
        starts: vec![f64::MAX, 0.0],
        stops: vec![0.0, 0.0],
        switch: vec![vec![0.0, 0.0], vec![f64::MAX, 0.0]],
    };
    assert_eq!(step_active_use(&state, &rates, 0.0).unwrap(), state);
}

#[test]
fn transactions_reject_invalid_active_stock_and_overflow() {
    let supply = SupplyIntensity {
        prescriptions_per_active: vec![2.0],
    };
    for active in [-1.0, f64::NAN, f64::INFINITY] {
        let state = ActiveUseState {
            active: vec![active],
            cumulative_starts: vec![0.0],
            cumulative_stops: vec![0.0],
        };
        assert_eq!(
            expected_transactions(&state, &supply).unwrap_err().code,
            "invalid_active_stock"
        );
    }
    let state = ActiveUseState {
        active: vec![f64::MAX],
        cumulative_starts: vec![0.0],
        cumulative_stops: vec![0.0],
    };
    assert_eq!(
        expected_transactions(&state, &supply).unwrap_err().code,
        "non_finite_result"
    );
}

#[test]
fn repeat_use_has_a_steady_state_and_zero_transaction_limit() {
    // A subscription service has three starts and three stops per time unit.
    let state = ActiveUseState {
        active: vec![20.0],
        cumulative_starts: vec![30.0],
        cumulative_stops: vec![10.0],
    };
    let rates = UseRates {
        starts: vec![3.0],
        stops: vec![3.0],
        switch: vec![vec![0.0]],
    };
    let next = step_active_use(&state, &rates, 2.0).unwrap();
    assert_eq!(next.active, vec![20.0]);
    assert_eq!(next.cumulative_starts, vec![36.0]);
    assert_eq!(next.cumulative_stops, vec![16.0]);
    let supply = SupplyIntensity {
        prescriptions_per_active: vec![0.0],
    };
    assert_eq!(expected_transactions(&next, &supply).unwrap(), vec![0.0]);
}
