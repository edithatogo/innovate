use innovate_core::domain::bass_cumulative;

#[test]
fn preserves_small_adoption_when_exponential_rounds_to_one() {
    // For p=q=0.5 and t=1e-20, m=1e20 gives adoption approximately 0.5.
    let result = bass_cumulative(1e-20, 0.5, 0.5, 1e20).unwrap();
    assert!((result - 0.5).abs() < 1e-14, "{result}");
}

#[test]
fn avoids_overflowing_the_rate_sum_before_time_scaling() {
    let p = f64::MAX;
    let t = 1e-308;
    // When p=q, the independent closed form is m*tanh((p*t+q*t)/2).
    let expected = 100.0 * (p * t).tanh();
    let result = bass_cumulative(t, p, p, 100.0).unwrap();
    assert!((result - expected).abs() < 1e-12, "{result} vs {expected}");
}

#[test]
fn rejects_unrepresentable_rate_ratio_or_rate_time() {
    assert_eq!(
        bass_cumulative(1.0, f64::MIN_POSITIVE, f64::MAX, 100.0)
            .unwrap_err()
            .code,
        "non_finite_result"
    );
    assert_eq!(
        bass_cumulative(1e-100, f64::MIN_POSITIVE, 0.0, f64::MAX)
            .unwrap_err()
            .code,
        "numerical_underflow"
    );
    assert_eq!(
        bass_cumulative(0.0, f64::MIN_POSITIVE, f64::MAX, 100.0).unwrap(),
        0.0
    );
}
