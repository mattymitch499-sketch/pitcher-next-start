//! Writes one row per replayed start with both strikeout distributions, so the
//! market comparison can be recomputed outside this codebase.
//!
//! `backtest_market` reports pooled scores only. Checking those scores with a
//! second implementation needs the forecasts themselves, which is all this
//! does: the same [`pns_core::backtest::replay`], the same artifact, the same
//! simulator seed per start, and no market data and no network.
//!
//! Columns: identity, the actual strikeout total, then `model_ge_1..=14` and
//! `sim_ge_1..=14`, each a survival probability P(K >= t).
//!
//! Usage:
//! `cargo run --release -p pns-core --example export_forecasts -- --model PATH --sim-params PATH --dataset PATH --out PATH`

use chrono::NaiveDate;
use pns_core::backtest;
use pns_core::model::artifact::ModelArtifact;
use pns_core::paper::pmf_over_probability;
use pns_core::sim::{DEFAULT_DRAWS, SimParams, simulate_start};
use std::collections::HashMap;
use std::path::PathBuf;

/// Highest threshold Kalshi listed in the benchmark window.
const MAX_THRESHOLD: u16 = 14;

struct Args {
    model: PathBuf,
    sim_params: PathBuf,
    dataset: PathBuf,
    lines: PathBuf,
    from: NaiveDate,
    through: NaiveDate,
    draws: usize,
    out: PathBuf,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let args = parse_args(&root)?;

    let artifact = ModelArtifact::load(&args.model)?;
    let params = SimParams::load_path(&args.sim_params)?;
    if artifact.training.data_through >= args.from {
        return Err(format!(
            "model artifact is trained through {}, inside the {} window",
            artifact.training.data_through, args.from
        )
        .into());
    }

    let starts = pns_core::data::dataset::read_csv(&args.dataset)?;
    let lines: Vec<_> = pns_core::data::batters::read_batter_lines(&args.lines)?
        .into_iter()
        .map(|row| row.line())
        .collect();
    let names: HashMap<u32, String> = starts
        .iter()
        .map(|start| (start.pitcher_id, start.pitcher_name.clone()))
        .collect();
    let replay = backtest::replay(&starts, &lines, args.from, args.through)?;

    if let Some(parent) = args.out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut writer = csv::Writer::from_path(&args.out)?;
    writer.write_record(header())?;
    for case in &replay.cases {
        let projection = artifact.score(&case.row)?;
        let sim_pmf = simulate_start(
            &case.inputs(projection.k_rate_mean, projection.batters_faced_mean),
            &params,
            args.draws,
            case.seed(),
        );
        let mut record = vec![
            case.game_date.to_string(),
            case.pitcher_id.to_string(),
            names.get(&case.pitcher_id).cloned().unwrap_or_default(),
            case.game_pk.to_string(),
            case.actual_strikeouts.to_string(),
        ];
        record.extend(survival_ladder(&projection.strikeout_probabilities)?);
        record.extend(survival_ladder(&sim_pmf)?);
        writer.write_record(&record)?;
    }
    writer.flush()?;
    println!(
        "wrote {} starts from {} to {} with {} to {}",
        replay.cases.len(),
        args.from,
        args.through,
        artifact.artifact_id,
        args.out.display()
    );
    Ok(())
}

fn header() -> Vec<String> {
    let mut columns: Vec<String> = [
        "game_date",
        "pitcher_id",
        "pitcher_name",
        "game_pk",
        "strikeouts",
    ]
    .map(String::from)
    .to_vec();
    for source in ["model", "sim"] {
        columns.extend((1..=MAX_THRESHOLD).map(|threshold| format!("{source}_ge_{threshold}")));
    }
    columns
}

/// P(K >= t) for every exported threshold, from a PMF over exact counts.
fn survival_ladder(pmf: &[f64]) -> Result<Vec<String>, String> {
    (1..=MAX_THRESHOLD)
        .map(|threshold| {
            pmf_over_probability(pmf, threshold)
                // An empty tail sums to -0.0; adding 0.0 writes it as plain zero.
                .map(|probability| format!("{:.10}", probability.clamp(0.0, 1.0) + 0.0))
                .ok_or_else(|| "empty strikeout distribution".to_string())
        })
        .collect()
}

fn parse_args(root: &std::path::Path) -> Result<Args, Box<dyn std::error::Error>> {
    let mut args = Args {
        model: root.join("models/pns-model-hist-v4-2026-04-30.json"),
        sim_params: root.join("models/pns-sim-params-hist-v4-2026-04-30.json"),
        dataset: root.join("data/processed/training_starts_v4.csv"),
        lines: root.join("data/processed/batter_lines.csv"),
        from: NaiveDate::from_ymd_opt(2026, 5, 24).expect("valid default window start"),
        through: NaiveDate::from_ymd_opt(2026, 7, 16).expect("valid default window end"),
        draws: DEFAULT_DRAWS,
        out: root.join("analysis/data/forecasts.csv"),
    };
    let mut raw = std::env::args().skip(1);
    while let Some(name) = raw.next() {
        let mut value = || raw.next().ok_or_else(|| format!("{name} needs a value"));
        match name.as_str() {
            "--model" => args.model = PathBuf::from(value()?),
            "--sim-params" => args.sim_params = PathBuf::from(value()?),
            "--dataset" => args.dataset = PathBuf::from(value()?),
            "--lines" => args.lines = PathBuf::from(value()?),
            "--from" => args.from = NaiveDate::parse_from_str(&value()?, "%Y-%m-%d")?,
            "--through" => args.through = NaiveDate::parse_from_str(&value()?, "%Y-%m-%d")?,
            "--draws" => args.draws = value()?.parse()?,
            "--out" => args.out = PathBuf::from(value()?),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    if args.draws == 0 {
        return Err("--draws must be positive".into());
    }
    Ok(args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ladder_is_the_upper_tail_at_each_threshold() {
        // P(K=0..=3) = 0.1, 0.2, 0.3, 0.4
        let ladder = survival_ladder(&[0.1, 0.2, 0.3, 0.4]).unwrap();
        assert_eq!(ladder.len(), MAX_THRESHOLD as usize);
        assert_eq!(
            &ladder[..4],
            [
                "0.9000000000",
                "0.7000000000",
                "0.4000000000",
                "0.0000000000"
            ]
        );
    }

    #[test]
    fn empty_distribution_is_refused() {
        assert!(survival_ladder(&[]).is_err());
    }

    #[test]
    fn header_matches_the_record_width() {
        assert_eq!(header().len(), 5 + 2 * MAX_THRESHOLD as usize);
    }
}
