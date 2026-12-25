use innovate_tabular::{
    JointDrawBundle, JointDrawRow, decode_joint_draws, encode_joint_draws, export_ipc_stream,
};

fn sample_bundle() -> JointDrawBundle {
    JointDrawBundle {
        schema_version: "1.0".into(),
        dependence: "paired_joint_posterior".into(),
        rows: vec![
            JointDrawRow {
                draw_id: 0,
                chain_id: 0,
                scenario_id: "base".into(),
                strategy_id: "status_quo".into(),
                product: "therapy_a".into(),
                region: "AU".into(),
                time: 0.0,
                value: None,
                units: "count".into(),
                fit_status: "valid".into(),
                provenance: "innovate-core:nuts".into(),
            },
            JointDrawRow {
                draw_id: 0,
                chain_id: 0,
                scenario_id: "base".into(),
                strategy_id: "status_quo".into(),
                product: "therapy_a".into(),
                region: "AU".into(),
                time: 1.0,
                value: Some(42.5),
                units: "count".into(),
                fit_status: "valid".into(),
                provenance: "innovate-core:nuts".into(),
            },
        ],
    }
}

#[test]
fn joint_draw_ipc_roundtrips_with_nulls_and_metadata() {
    let bundle = sample_bundle();
    let bytes = encode_joint_draws(&bundle).expect("encode valid bundle");
    let decoded = decode_joint_draws(&bytes).expect("decode valid bundle");
    assert_eq!(decoded, bundle);
    let stream = export_ipc_stream(&bytes).expect("export valid bundle as a stream");
    assert_eq!(decode_joint_draws(&stream).unwrap(), bundle);
}

#[test]
fn joint_draw_rejects_unsupported_schema_duplicate_keys_missing_units_and_invalid_fit() {
    let mut bad_schema = sample_bundle();
    bad_schema.schema_version = "9.9".into();
    assert!(encode_joint_draws(&bad_schema).is_err());

    let mut dup_key = sample_bundle();
    dup_key.rows[1].time = 0.0;
    assert!(encode_joint_draws(&dup_key).is_err());

    let mut missing_units = sample_bundle();
    missing_units.rows[0].units = " ".into();
    assert!(encode_joint_draws(&missing_units).is_err());

    let mut invalid_fit = sample_bundle();
    invalid_fit.rows[1].fit_status = "failed".into();
    assert!(encode_joint_draws(&invalid_fit).is_err());
}

#[test]
fn joint_draw_ipc_rejects_inconsistent_or_null_bundle_metadata() {
    use polars_arrow::io::ipc::write::{FileWriter, WriteOptions};
    use polars_core::prelude::*;

    let cases = [
        (
            "mixed schema",
            [Some("1.0"), Some("9.9")],
            [Some("paired"), Some("paired")],
        ),
        (
            "null schema",
            [Some("1.0"), None],
            [Some("paired"), Some("paired")],
        ),
        (
            "mixed dependence",
            [Some("1.0"), Some("1.0")],
            [Some("paired"), Some("independent")],
        ),
        (
            "null dependence",
            [Some("1.0"), Some("1.0")],
            [Some("paired"), None],
        ),
    ];
    let mut accepted = Vec::new();
    for (name, versions, dependence) in cases {
        let mut frame = df!(
            "schema_version" => versions,
            "dependence" => dependence,
            "draw_id" => [0_u64, 1_u64],
            "chain_id" => [0_u64, 0_u64],
            "scenario_id" => ["base", "base"],
            "strategy_id" => ["status_quo", "status_quo"],
            "product" => ["therapy_a", "therapy_a"],
            "region" => ["AU", "AU"],
            "time" => [1.0_f64, 1.0_f64],
            "value" => [Some(1.0_f64), Some(2.0_f64)],
            "units" => ["count", "count"],
            "fit_status" => ["valid", "valid"],
            "provenance" => ["model", "model"]
        )
        .unwrap();
        let compat = CompatLevel::oldest();
        let schema = frame.schema().to_arrow(compat);
        frame.align_chunks_par();
        let mut bytes = Vec::new();
        let mut writer = FileWriter::new(
            &mut bytes,
            schema.into(),
            None,
            WriteOptions { compression: None },
        );
        writer.start().unwrap();
        for batch in frame.iter_chunks(compat, true) {
            writer.write(&batch, None).unwrap();
        }
        writer.finish().unwrap();

        let stream = export_ipc_stream(&bytes).unwrap();
        for (encoding, payload) in [("file", bytes.as_slice()), ("stream", stream.as_slice())] {
            if decode_joint_draws(payload).is_ok() {
                accepted.push(format!("{name} ({encoding})"));
            }
        }
    }
    assert!(
        accepted.is_empty(),
        "decoder accepted invalid metadata: {accepted:?}"
    );
}
