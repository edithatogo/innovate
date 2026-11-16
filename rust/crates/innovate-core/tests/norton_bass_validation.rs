use innovate_core::models::norton_bass::norton_bass_two_gen;

#[test]
fn validates_second_generation_parameters_before_launch() {
    for m2 in [-1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            norton_bass_two_gen(3.0, 0.03, 0.38, 1000.0, 0.04, 0.4, m2, 5.0)
                .unwrap_err()
                .code,
            "invalid_parameter"
        );
    }
    for (p2, q2) in [
        (0.0, 0.4),
        (f64::NAN, 0.4),
        (0.04, -1.0),
        (0.04, f64::INFINITY),
    ] {
        assert_eq!(
            norton_bass_two_gen(3.0, 0.03, 0.38, 1000.0, p2, q2, 500.0, 5.0)
                .unwrap_err()
                .code,
            "invalid_parameter"
        );
    }
}

#[test]
fn keeps_representable_large_capacity_and_rejects_actual_overflow() {
    let half = std::f64::consts::LN_2;
    let result = norton_bass_two_gen(1.0, half, 0.0, f64::MAX, half, 0.0, f64::MAX, 0.0).unwrap();
    // Both generations have adopted one half of their own market.
    assert!((result[0] / f64::MAX - 0.25).abs() < 1e-14);
    assert!((result[1] / f64::MAX - 0.75).abs() < 1e-14);

    assert_eq!(
        norton_bass_two_gen(100.0, 1.0, 0.0, f64::MAX, 1.0, 0.0, f64::MAX, 0.0)
            .unwrap_err()
            .code,
        "non_finite_result"
    );
}

#[test]
fn rejects_nonfinite_internal_bass_fraction() {
    // q / p overflows, and its product with exp(-q*t) becomes NaN.
    assert_eq!(
        norton_bass_two_gen(
            1.0,
            0.1,
            0.0,
            100.0,
            f64::MIN_POSITIVE,
            f64::MAX,
            100.0,
            0.0
        )
        .unwrap_err()
        .code,
        "non_finite_result"
    );
    assert_eq!(
        norton_bass_two_gen(
            1.0,
            f64::MIN_POSITIVE,
            f64::MAX,
            100.0,
            0.04,
            0.4,
            100.0,
            2.0
        )
        .unwrap_err()
        .code,
        "non_finite_result"
    );
}

#[test]
fn zero_incremental_capacity_preserves_the_existing_adopter_total() {
    let output = norton_bass_two_gen(3.0, 0.03, 0.38, 1000.0, 0.04, 0.4, 0.0, 1.0).unwrap();
    let base = innovate_core::domain::bass_cumulative(3.0, 0.03, 0.38, 1000.0).unwrap();
    assert!(output[0] > 0.0 && output[1] > 0.0);
    assert!((output[0] + output[1] - base).abs() < 1e-10);
}
