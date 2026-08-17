//! Cross-slate read on the accumulated book-vs-Kalshi probe.
//!
//! `book_probe` appends every slate it collects to `data/processed/book_probe.csv`,
//! but its summary only ever sees the current run's rows. This report is the
//! cross-slate view over the whole file.
//!
//! It re-applies the pregame filter first, because rows written before the
//! collection-time guard existed are contaminated by in-play quotes: once a game
//! starts the market can see strikeouts that have already happened while the
//! forecasts cannot, and the 2026-08-12 slate measured the damage at 15.64pp of
//! model-vs-Kalshi RMS with in-play rows against 9.28pp without. Unreadable or
//! missing start offsets are treated as NOT pregame — the cost of dropping a good
//! row is one row, the cost of keeping an in-play one is a corrupted measurement.
//!
//! On the surviving rows it answers the pre-registered question (fixed at
//! tasks/todo.md:88-93, before any data existed):
//!
//! * RMS gap between the **devigged book consensus** and the Kalshi mid <= ~2pp —
//!   books carry the same information as Kalshi, the model loses to both, and the
//!   sportsbook-divergence thread closes.
//! * Materially wider — re-measure on the **best number across books** rather than
//!   the consensus before considering the paid month.
//!
//! Usage:
//! `cargo run --release -p pns-core --example book_probe_report -- [--csv PATH] [--out PATH]`

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

/// The columns of `data/processed/book_probe.csv` this report reads. The row
/// shape mirrors `ProbeRow` in `book_probe.rs`; only the fields the measurement
/// needs are declared (csv matches by header name).
#[derive(Deserialize)]
struct ProbeRow {
    date: String,
    pitcher_name: String,
    threshold: u16,
    book_devigged_over: f64,
    kalshi_mid: Option<f64>,
    model_over: Option<f64>,
    sim_over: Option<f64>,
    minutes_to_first_pitch: Option<i64>,
}

/// Whether a quote is usable: its game had not started when it was captured.
///
/// Mirrors `is_pregame` in `book_probe.rs` (examples cannot import from other
/// examples). An unreadable start time is treated as **not** usable, for the
/// same reason as there: the first slate showed in-play contamination is not
/// hypothetical.
fn is_pregame(minutes_to_first_pitch: Option<i64>) -> bool {
    minutes_to_first_pitch.is_some_and(|minutes| minutes >= 0)
}

/// Every book's quote on one rung, collapsed toward a consensus. The forecasts
/// and the Kalshi mid are properties of the rung rather than of any one book,
/// so they are carried from whichever quote arrived first.
#[derive(Default)]
struct Rung {
    devigged_sum: f64,
    quotes: usize,
    kalshi_mid: Option<f64>,
    model_over: Option<f64>,
    sim_over: Option<f64>,
}

/// One RMS series: how many rungs fed it, and the gap size in percentage
/// points. `rms_pp` is absent when no rung had both sides of the comparison.
#[derive(Clone, Copy, Serialize)]
struct Series {
    n: usize,
    rms_pp: Option<f64>,
}

/// The three RMS series for one scope (a single slate, or everything pooled).
#[derive(Serialize)]
struct ScopeSummary {
    /// The slate date, or `"pooled"` for the cross-slate measurement.
    slate: String,
    quotes: usize,
    rungs: usize,
    book_consensus_vs_kalshi: Series,
    model_vs_kalshi: Series,
    sim_vs_kalshi: Series,
}

#[derive(Serialize)]
struct Report {
    csv: String,
    total_rows: usize,
    excluded_in_play_rows: usize,
    pregame_rows: usize,
    slates: Vec<ScopeSummary>,
    pooled: ScopeSummary,
    verdict: String,
}

fn rms(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    Some((values.iter().map(|value| value * value).sum::<f64>() / values.len() as f64).sqrt())
}

/// Consensus across books for each (date, pitcher, threshold), then the RMS gap
/// of the consensus — and of each forecast — to the Kalshi mid, in percentage
/// points. Keying pooled rows on the date as well keeps the same pitcher on two
/// slates as two rungs, which is what they are: two separate markets.
fn measure(slate: &str, rows: &[&ProbeRow]) -> ScopeSummary {
    let mut rungs: HashMap<(&str, &str, u16), Rung> = HashMap::new();
    for row in rows {
        let entry = rungs
            .entry((&row.date, &row.pitcher_name, row.threshold))
            .or_default();
        entry.devigged_sum += row.book_devigged_over;
        entry.quotes += 1;
        entry.kalshi_mid = entry.kalshi_mid.or(row.kalshi_mid);
        entry.model_over = entry.model_over.or(row.model_over);
        entry.sim_over = entry.sim_over.or(row.sim_over);
    }

    let mut book_gaps = Vec::new();
    let mut model_gaps = Vec::new();
    let mut sim_gaps = Vec::new();
    for rung in rungs.values() {
        let Some(mid) = rung.kalshi_mid else { continue };
        let consensus = rung.devigged_sum / rung.quotes.max(1) as f64;
        book_gaps.push((consensus - mid) * 100.0);
        if let Some(model) = rung.model_over {
            model_gaps.push((model - mid) * 100.0);
        }
        if let Some(sim) = rung.sim_over {
            sim_gaps.push((sim - mid) * 100.0);
        }
    }

    let series = |gaps: Vec<f64>| Series {
        n: gaps.len(),
        rms_pp: rms(&gaps),
    };
    ScopeSummary {
        slate: slate.to_string(),
        quotes: rows.len(),
        rungs: rungs.len(),
        book_consensus_vs_kalshi: series(book_gaps),
        model_vs_kalshi: series(model_gaps),
        sim_vs_kalshi: series(sim_gaps),
    }
}

fn print_scope(scope: &ScopeSummary) {
    let cell = |series: Series| match series.rms_pp {
        Some(pp) => format!("{pp:6.2} (n={})", series.n),
        None => format!("     - (n={})", series.n),
    };
    println!(
        "{:<12} {:>6} {:>6} {:>16} {:>16} {:>16}",
        scope.slate,
        scope.quotes,
        scope.rungs,
        cell(scope.book_consensus_vs_kalshi),
        cell(scope.model_vs_kalshi),
        cell(scope.sim_vs_kalshi),
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut csv_path = root.join("data/processed/book_probe.csv");
    let mut out = root.join("outputs/book_probe_report.json");
    let mut raw = std::env::args().skip(1);
    while let Some(argument) = raw.next() {
        let (name, inline) = match argument.split_once('=') {
            Some((name, value)) => (name.to_string(), Some(value.to_string())),
            None => (argument, None),
        };
        let mut value = || -> Result<String, Box<dyn std::error::Error>> {
            inline
                .clone()
                .or_else(|| raw.next())
                .ok_or_else(|| format!("{name} needs a value").into())
        };
        match name.as_str() {
            "--csv" => csv_path = PathBuf::from(value()?),
            "--out" => out = PathBuf::from(value()?),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }

    let mut reader = csv::Reader::from_path(&csv_path)?;
    let mut rows: Vec<ProbeRow> = Vec::new();
    for record in reader.deserialize() {
        rows.push(record?);
    }
    let pregame: Vec<&ProbeRow> = rows
        .iter()
        .filter(|row| is_pregame(row.minutes_to_first_pitch))
        .collect();
    let excluded = rows.len() - pregame.len();
    println!(
        "{} rows in {}: {excluded} excluded as in-play (or untimed), {} pregame",
        rows.len(),
        csv_path.display(),
        pregame.len()
    );
    if pregame.is_empty() {
        return Err("no pregame rows to measure".into());
    }

    let mut slates: Vec<ScopeSummary> = Vec::new();
    let mut dates: Vec<&str> = pregame.iter().map(|row| row.date.as_str()).collect();
    dates.sort();
    dates.dedup();
    for date in dates {
        let slate_rows: Vec<&ProbeRow> = pregame
            .iter()
            .filter(|row| row.date == date)
            .copied()
            .collect();
        slates.push(measure(date, &slate_rows));
    }
    let pooled = measure("pooled", &pregame);

    println!(
        "\n{:<12} {:>6} {:>6} {:>16} {:>16} {:>16}",
        "slate", "quotes", "rungs", "book RMS pp", "model pp", "sim pp"
    );
    for scope in &slates {
        print_scope(scope);
    }
    println!("{}", "-".repeat(76));
    print_scope(&pooled);

    // The rule was fixed before any data existed (tasks/todo.md:88-93); naming
    // it afterwards is the failure mode this probe exists to avoid.
    let verdict = match pooled.book_consensus_vs_kalshi.rms_pp {
        None => "no rungs matched to a Kalshi mid; the pre-registered rule cannot fire".to_string(),
        Some(pp) if pp <= 2.0 => format!(
            "books track Kalshi ({pp:.2}pp <= ~2pp): they carry the same information, the \
             model loses to both, and the sportsbook-divergence thread closes — nothing gets \
             bought"
        ),
        Some(pp) => format!(
            "books diverge from Kalshi ({pp:.2}pp, materially wider than ~2pp): re-measure on \
             the BEST number across books rather than the consensus before considering the \
             paid month"
        ),
    };
    println!("\n--- the pre-registered rule ---\n{verdict}");

    let report = Report {
        csv: csv_path.display().to_string(),
        total_rows: rows.len(),
        excluded_in_play_rows: excluded,
        pregame_rows: pregame.len(),
        slates,
        pooled,
        verdict,
    };
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    std::fs::write(&out, serde_json::to_string_pretty(&report)?)?;
    println!("\nwrote {}", out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A game already underway must never enter the measurement. On the first
    /// real slate, 8 of 96 quotes came from started games and dragged the
    /// model's measured error from 9.28pp to 15.64pp — the market could see
    /// strikeouts that had already happened while the forecast could not.
    #[test]
    fn in_play_quotes_are_excluded_and_unknown_times_are_treated_as_in_play() {
        assert!(is_pregame(Some(180)), "a game three hours out is usable");
        assert!(
            is_pregame(Some(0)),
            "first pitch exactly now is still pregame"
        );
        assert!(!is_pregame(Some(-1)), "one minute in is already in play");
        assert!(!is_pregame(Some(-54)), "the Jack Perkins case");
        assert!(
            !is_pregame(None),
            "an unreadable start time must not be assumed pregame"
        );
    }

    #[test]
    fn rms_is_root_mean_square_and_empty_is_none() {
        assert_eq!(rms(&[]), None);
        // 3-4-5: rms of [3, 4] is sqrt(12.5), not the 3.5 an average would give.
        let value = rms(&[3.0, 4.0]).unwrap();
        assert!((value - 12.5f64.sqrt()).abs() < 1e-12, "got {value}");
    }

    fn row(
        date: &str,
        pitcher: &str,
        threshold: u16,
        devigged: f64,
        kalshi_mid: Option<f64>,
        model: Option<f64>,
        sim: Option<f64>,
    ) -> ProbeRow {
        ProbeRow {
            date: date.to_string(),
            pitcher_name: pitcher.to_string(),
            threshold,
            book_devigged_over: devigged,
            kalshi_mid,
            model_over: model,
            sim_over: sim,
            minutes_to_first_pitch: Some(120),
        }
    }

    /// Two books quoting 0.50 and 0.54 on one rung against a 0.52 mid must
    /// measure a 0.0pp consensus gap — the mean is exact — while the model at
    /// 0.62 shows a 10.0pp gap. Rungs with no Kalshi mid must not count.
    #[test]
    fn consensus_averages_books_and_gaps_against_the_mid() {
        let rows = vec![
            row(
                "2026-08-12",
                "A Pitcher",
                6,
                0.50,
                Some(0.52),
                Some(0.62),
                None,
            ),
            row(
                "2026-08-12",
                "A Pitcher",
                6,
                0.54,
                Some(0.52),
                Some(0.62),
                None,
            ),
            row(
                "2026-08-12",
                "No Mid",
                5,
                0.50,
                None,
                Some(0.60),
                Some(0.55),
            ),
        ];
        let refs: Vec<&ProbeRow> = rows.iter().collect();
        let scope = measure("2026-08-12", &refs);
        assert_eq!(scope.rungs, 2);
        assert_eq!(scope.book_consensus_vs_kalshi.n, 1);
        assert!(scope.book_consensus_vs_kalshi.rms_pp.unwrap().abs() < 1e-9);
        assert!((scope.model_vs_kalshi.rms_pp.unwrap() - 10.0).abs() < 1e-9);
        assert_eq!(
            scope.sim_vs_kalshi.n, 0,
            "the only sim is on a mid-less rung"
        );
        assert_eq!(scope.sim_vs_kalshi.rms_pp, None);
    }
}
