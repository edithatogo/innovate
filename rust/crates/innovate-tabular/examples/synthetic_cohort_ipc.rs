//! Synthetic, source-level cohort IPC fixture for the tobac parity check.
//!
//! The row/flow convention is local to this example; it is not a production
//! interchange contract. All counts and rates are constructed inputs.

use innovate_core::models::semi_markov::{CompetingRisksGenerator, TunnelStateModel};
use innovate_tabular::{CohortOccupancyRow, cohort_occupancy_ipc};
use serde_json::json;
use std::{env, error::Error, fs, path::PathBuf};

const STATES: [&str; 6] = [
    "never",
    "origin",
    "alternate",
    "combined",
    "former",
    "absorbing",
];
const INTERVALS: usize = 4;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let output = PathBuf::from(args.next().ok_or("expected one output directory")?);
    if args.next().is_some() {
        return Err("expected one output directory".into());
    }
    fs::create_dir_all(&output)?;
    let mut rates = vec![vec![0.0; STATES.len()]; STATES.len()];
    rates[1][2] = 0.1;
    rates[1][4] = 0.2;
    let transition = CompetingRisksGenerator::new(rates)?.uniformization_step(1.0)?;
    let tunnel = TunnelStateModel {
        max_tunnel: 2,
        baseline_relapse: 0.0,
        frailty_amplitude: 0.0,
        decay_rate: 0.0,
    };
    let cases = [
        (7_u64, "baseline", "cohort-a", "subgroup-a", 100.0_f64),
        (11_u64, "scenario-b", "cohort-b", "subgroup-b", 50.0_f64),
    ];
    let mut rows = Vec::new();
    for (draw, scenario, cohort, subgroup, initial) in cases {
        let mut population = [0.0_f64; 6];
        population[1] = initial;
        let mut former_bins = vec![0.0_f64; 3];
        for time in 0..=INTERVALS {
            for (state_index, state) in STATES.iter().enumerate() {
                let occupancies: Vec<f64> = if *state == "former" {
                    former_bins.clone()
                } else {
                    vec![population[state_index]]
                };
                for (duration, occupancy) in occupancies.into_iter().enumerate() {
                    let transition_flow = if time < INTERVALS && state_index == 1 {
                        population[1] * (transition[1][2] + transition[1][4])
                    } else {
                        0.0
                    };
                    rows.push(CohortOccupancyRow {
                        draw_id: draw,
                        scenario_id: scenario.into(),
                        cohort_id: cohort.into(),
                        subgroup: subgroup.into(),
                        state: (*state).into(),
                        duration_bin: duration as u32,
                        time: time as f64,
                        occupancy,
                        transition_flow,
                    });
                }
            }
            if time < INTERVALS {
                let entry = population[1] * transition[1][4];
                let (next_bins, relapsed) = tunnel.step_cohort(&former_bins, entry)?;
                assert_eq!(relapsed, 0.0);
                let mut next_population = [0.0_f64; 6];
                for (i, &count) in population.iter().enumerate() {
                    for (j, &probability) in transition[i].iter().enumerate() {
                        next_population[j] += count * probability;
                    }
                }
                former_bins = next_bins;
                population = next_population;
            }
        }
    }
    let metadata = json!({
        "purpose": "synthetic test fixture; not a versioned production contract",
        "time_unit": "years",
        "flow_meaning": "total outgoing from this state in the next interval; terminal is zero",
        "states": STATES,
        "transition": transition,
        "cases": cases,
        "intervals": INTERVALS,
        "former_max_duration_bin": tunnel.max_tunnel,
    });
    fs::write(output.join("cohorts.arrow"), cohort_occupancy_ipc(&rows)?)?;
    fs::write(
        output.join("fixture.json"),
        serde_json::to_vec_pretty(&metadata)?,
    )?;
    Ok(())
}
