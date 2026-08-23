//! Pull every book's two-sided price for the legs the SGP study builds tickets
//! from, and reduce them to one consensus marginal per leg.
//!
//! ## Why
//!
//! The same-game-parlay thesis needs `EV = P_true/q − 1` at **devigged**
//! marginals, and devigging needs both sides of both legs. Hand collection
//! produced both sides on 8 of 32 rows, and never on batter strikeouts —
//! DraftKings lists one side of those. So most of the sheet cannot be scored
//! at all, and the marginals that can be are one book's proportional devig.
//!
//! This fixes both. Region `us` carries DraftKings, FanDuel, BetMGM, Caesars
//! and Fanatics, every market comes back two-sided, and the median devigged
//! probability across books is a sharper anchor than any single book's.
//!
//! ## Cost discipline
//!
//! The events list is free; only per-event odds calls bill, at
//! `unique markets returned × regions`. On the free 500-credit tier that is
//! roughly 15 credits a night for three games and five markets — about 450 a
//! month, which fits with the floor as the backstop.
//!
//! Two guards, both deliberate:
//!
//! * **`--games` is required.** With no selection the run prints tonight's
//!   pregame slate and the per-game cost, then exits without spending. There
//!   is no "just pull everything" default, because that is how a free tier
//!   disappears in a week.
//! * **`--dry-run`** prints the estimate for the selected games and stops
//!   before the first billed call.
//!
//! Both discovery modes cost nothing, so the estimate can always be checked
//! against `x-requests-remaining` before committing.
//!
//! ## Output
//!
//! * `data/processed/leg_board.csv` — append-only, one row per
//!   (date, game, book, market, subject, line) with both sides. Appending
//!   matches `book_probe.csv`: this file is a sample being accumulated, and a
//!   run that overwrote yesterday would destroy it.
//! * `outputs/leg_consensus.csv` — rebuilt from the whole board each run, one
//!   row per (date, market, subject, line): median devigged probability, how
//!   many books backed it, and their spread.
//!
//! Usage:
//! `cargo run --release -p pns-core --example leg_board -- --games Pirates,Yankees [--markets k,er,outs,batter-k] [--date YYYY-MM-DD] [--region us] [--floor N] [--dry-run]`

use pns_core::data::odds::{DEFAULT_REGION, OddsApiClient, OddsEvent, TwoSidedQuote};
use pns_core::paper::normalize_name;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Short names for the feed's market keys, so a nightly command stays typable.
/// The study's families map onto these one for one: `indep` and `k_x_teamk`
/// need `k` alone (team strikeouts thrown is not carried by the feed and stays
/// hand-collected), `k_x_er` needs `k,er`, and so on.
const MARKET_ALIASES: &[(&str, &str)] = &[
    ("k", "pitcher_strikeouts"),
    ("k-alt", "pitcher_strikeouts_alternate"),
    ("outs", "pitcher_outs"),
    ("er", "pitcher_earned_runs"),
    ("hits", "pitcher_hits_allowed"),
    ("batter-k", "batter_strikeouts"),
    ("f5ml", "h2h_1st_5_innings"),
];

/// The four markets most tickets in the sheet need. `hits` and `f5ml` are
/// opt-in rather than default: each one is another credit per game, and they
/// appear in a minority of the collected families.
const DEFAULT_MARKETS: &str = "k,er,outs,batter-k";

struct Args {
    date: chrono::NaiveDate,
    /// Case-insensitive substrings matched against `"Away @ Home"`. Empty
    /// means "no selection", which triggers the free slate listing.
    games: Vec<String>,
    markets: Vec<String>,
    region: String,
    /// Stop before the remaining credit balance falls to or below this.
    floor: u32,
    dry_run: bool,
    out: PathBuf,
    consensus_out: PathBuf,
}

/// One book's two-sided quote on one leg, as stored.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct BoardRow {
    date: String,
    /// `"Away @ Home"` in the feed's own team names — no abbreviation table to
    /// invent, and the same string the consensus and the join key off.
    game: String,
    commence_time: String,
    /// Negative would mean in-play; only pregame rows are ever written, and
    /// the field is kept so analysis can re-filter an accumulated file.
    minutes_to_first_pitch: i64,
    book: String,
    market: String,
    subject: String,
    /// Empty for a moneyline.
    point: Option<f64>,
    /// American price on the Over (or on `subject` for a moneyline).
    price: f64,
    /// American price on the other side.
    other_price: f64,
    /// `price`'s side with the margin removed proportionally.
    devigged: f64,
    overround: f64,
    pulled_at: String,
}

/// The cross-book anchor for one leg.
#[derive(Debug, Serialize)]
struct ConsensusRow {
    date: String,
    market: String,
    /// Display spelling from whichever book sorted first; grouping is on the
    /// accent-folded form, so "Cristopher Sánchez" and "Cristopher Sanchez"
    /// are one leg.
    subject: String,
    point: Option<f64>,
    n_books: usize,
    /// Median devigged probability across books. Median, not mean, so one
    /// stale or wide book cannot drag the anchor.
    consensus_devigged: f64,
    min_devigged: f64,
    max_devigged: f64,
    /// `max − min`: how much the books disagree, which is the honest error bar
    /// on the anchor.
    spread: f64,
    books: String,
}

/// What one run will cost, in credits.
///
/// The feed bills `unique markets returned × regions` per event, and the
/// events list is free. Markets no book offers for a game are not billed, so
/// this is an upper bound rather than an exact charge — which is the right
/// direction for a spending guard to be wrong in.
fn estimate_credits(games: usize, markets: usize, regions: usize) -> usize {
    games * markets * regions
}

fn resolve_market(alias: &str) -> Option<&'static str> {
    MARKET_ALIASES
        .iter()
        .find(|(short, key)| *short == alias || *key == alias)
        .map(|(_, key)| *key)
}

fn median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let middle = sorted.len() / 2;
    Some(if sorted.len() % 2 == 1 {
        sorted[middle]
    } else {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    })
}

/// Groups the board into one consensus row per leg.
///
/// Two rules that matter:
///
/// * **Latest row per book wins.** The board appends, so pulling the same
///   slate twice in an evening leaves two rows per book. Counting both would
///   double-weight whichever book was re-pulled; the later quote is also the
///   better one.
/// * **In-play rows are dropped again here.** Only pregame rows are ever
///   written, but the file accumulates across runs and a filter applied only
///   at collection is one code change away from being bypassed.
fn consensus(rows: &[BoardRow]) -> Vec<ConsensusRow> {
    // (date, market, folded subject, line) -> book -> (pulled_at, row)
    type Key = (String, String, String, String);
    let mut grouped: BTreeMap<Key, BTreeMap<String, (String, BoardRow)>> = BTreeMap::new();
    for row in rows.iter().filter(|row| row.minutes_to_first_pitch >= 0) {
        let key = (
            row.date.clone(),
            row.market.clone(),
            normalize_name(&row.subject),
            row.point
                .map_or_else(String::new, |point| format!("{point:.1}")),
        );
        let per_book = grouped.entry(key).or_default();
        match per_book.get(&row.book) {
            Some((seen, _)) if *seen >= row.pulled_at => {}
            _ => {
                per_book.insert(row.book.clone(), (row.pulled_at.clone(), row.clone()));
            }
        }
    }
    grouped
        .into_values()
        .filter_map(|per_book| {
            let latest: Vec<&BoardRow> = per_book.values().map(|(_, row)| row).collect();
            let first = latest.first()?;
            let devigged: Vec<f64> = latest.iter().map(|row| row.devigged).collect();
            let min = devigged.iter().copied().fold(f64::INFINITY, f64::min);
            let max = devigged.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let books: Vec<String> = per_book.keys().cloned().collect();
            Some(ConsensusRow {
                date: first.date.clone(),
                market: first.market.clone(),
                subject: first.subject.clone(),
                point: first.point,
                n_books: latest.len(),
                consensus_devigged: median(&devigged)?,
                min_devigged: min,
                max_devigged: max,
                spread: max - min,
                books: books.join("|"),
            })
        })
        .collect()
}

fn board_row(event: &OddsEvent, quote: &TwoSidedQuote, pulled_at: &str) -> Option<BoardRow> {
    let (devigged, overround) = quote.devigged()?;
    Some(BoardRow {
        // The slate date, not the UTC date of first pitch — see
        // `odds::slate_date`. A late game is 02:00Z tomorrow, and the sheet
        // this joins to calls it tonight.
        date: event.slate_date()?.to_string(),
        game: event.label(),
        commence_time: event.commence_time.clone(),
        minutes_to_first_pitch: event.minutes_to_first_pitch()?,
        book: quote.book.clone(),
        market: quote.market.clone(),
        subject: quote.subject.clone(),
        point: quote.point,
        price: quote.price,
        other_price: quote.other_price,
        devigged,
        overround,
        pulled_at: pulled_at.to_string(),
    })
}

fn read_board(path: &Path) -> Result<Vec<BoardRow>, Box<dyn std::error::Error>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let mut reader = csv::Reader::from_path(path)?;
    Ok(reader.deserialize().collect::<Result<Vec<BoardRow>, _>>()?)
}

fn append_board(path: &Path, rows: &[BoardRow]) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    let exists = path.exists();
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    let mut writer = csv::WriterBuilder::new()
        .has_headers(!exists)
        .from_writer(file);
    for row in rows {
        writer.serialize(row)?;
    }
    writer.flush()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let args = parse_args(&root)?;
    let markets: Vec<&str> = args
        .markets
        .iter()
        .map(|alias| {
            resolve_market(alias).ok_or_else(|| {
                format!(
                    "unknown market {alias:?}; known aliases: {}",
                    MARKET_ALIASES
                        .iter()
                        .map(|(short, _)| *short)
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })
        })
        .collect::<Result<_, _>>()?;

    let mut client = OddsApiClient::from_env()?;
    // Free: this call does not count against the quota, so both the slate
    // listing and the dry run cost nothing.
    let events = client.events()?;
    let date = args.date.to_string();
    let mut underway = 0usize;
    let mut untimed = 0usize;
    let pregame: Vec<&OddsEvent> = events
        .iter()
        .filter(|event| event.slate_date() == Some(args.date))
        .filter(|event| match event.minutes_to_first_pitch() {
            Some(minutes) if minutes >= 0 => true,
            Some(_) => {
                underway += 1;
                false
            }
            None => {
                untimed += 1;
                false
            }
        })
        .collect();
    eprintln!(
        "{} pregame events on {date} ({underway} underway, {untimed} untimed — both skipped); \
         credits remaining {}",
        pregame.len(),
        client
            .credits_remaining()
            .map_or("unknown".into(), |left| left.to_string())
    );

    if args.games.is_empty() {
        eprintln!(
            "\nno --games given, so nothing was pulled. Tonight's pregame slate, at {} credits \
             per game for markets [{}]:\n",
            estimate_credits(1, markets.len(), 1),
            args.markets.join(", ")
        );
        for event in &pregame {
            eprintln!(
                "  {:<50} first pitch in {}m",
                event.label(),
                event.minutes_to_first_pitch().unwrap_or_default()
            );
        }
        eprintln!("\nre-run with --games with a substring of the games you want.");
        return Ok(());
    }

    let selected: Vec<&&OddsEvent> = pregame
        .iter()
        .filter(|event| {
            let label = event.label().to_lowercase();
            args.games
                .iter()
                .any(|wanted| label.contains(&wanted.to_lowercase()))
        })
        .collect();
    if selected.is_empty() {
        return Err(format!("none of {:?} matched a pregame game on {date}", args.games).into());
    }
    let estimate = estimate_credits(selected.len(), markets.len(), 1);
    eprintln!(
        "{} games selected x {} markets x 1 region = up to {estimate} credits",
        selected.len(),
        markets.len()
    );
    for event in &selected {
        eprintln!("  {}", event.label());
    }
    if args.dry_run {
        eprintln!("dry run: stopping before the first billed call");
        return Ok(());
    }

    let pulled_at = chrono::Utc::now().to_rfc3339();
    let mut rows: Vec<BoardRow> = Vec::new();
    for event in &selected {
        if let Some(left) = client.credits_remaining()
            && left <= args.floor
        {
            eprintln!(
                "stopping: {left} credits remain, at or below the {} floor",
                args.floor
            );
            break;
        }
        let quotes = match client.event_odds(&event.id, &markets, &args.region) {
            Ok(quotes) => quotes,
            Err(error) => {
                // One game without props is normal; it must not abort the rest
                // of the slate after credits have already been spent.
                eprintln!("  {}: request failed ({error})", event.label());
                continue;
            }
        };
        let before = rows.len();
        rows.extend(
            quotes
                .iter()
                .filter_map(|quote| board_row(event, quote, &pulled_at)),
        );
        eprintln!(
            "  {}: {} two-sided quotes ({} credits left)",
            event.label(),
            rows.len() - before,
            client
                .credits_remaining()
                .map_or("?".into(), |left| left.to_string())
        );
    }

    if rows.is_empty() {
        return Err("no two-sided quotes collected; nothing written".into());
    }
    append_board(&args.out, &rows)?;
    eprintln!("appended {} rows to {}", rows.len(), args.out.display());

    // Consensus is rebuilt from the whole accumulated board, not just this
    // run, so the file stays a complete index of every leg ever priced.
    let all = read_board(&args.out)?;
    let anchors = consensus(&all);
    if let Some(parent) = args.consensus_out.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    let mut writer = csv::Writer::from_path(&args.consensus_out)?;
    for row in &anchors {
        writer.serialize(row)?;
    }
    writer.flush()?;
    eprintln!(
        "{} consensus legs across {} board rows -> {}",
        anchors.len(),
        all.len(),
        args.consensus_out.display()
    );
    let thin = anchors.iter().filter(|row| row.n_books < 2).count();
    if thin > 0 {
        eprintln!("  {thin} of them are single-book and cannot be used as a consensus anchor");
    }
    Ok(())
}

fn parse_args(root: &Path) -> Result<Args, Box<dyn std::error::Error>> {
    let mut args = Args {
        date: chrono::Local::now().date_naive(),
        games: Vec::new(),
        markets: DEFAULT_MARKETS.split(',').map(str::to_string).collect(),
        region: DEFAULT_REGION.to_string(),
        floor: 50,
        dry_run: false,
        out: root.join("data/processed/leg_board.csv"),
        consensus_out: root.join("outputs/leg_consensus.csv"),
    };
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
            "--date" => args.date = chrono::NaiveDate::parse_from_str(&value()?, "%Y-%m-%d")?,
            "--games" => {
                args.games = value()?
                    .split(',')
                    .map(str::trim)
                    .filter(|part| !part.is_empty())
                    .map(str::to_string)
                    .collect();
            }
            "--markets" => {
                args.markets = value()?
                    .split(',')
                    .map(str::trim)
                    .filter(|part| !part.is_empty())
                    .map(str::to_string)
                    .collect();
            }
            "--region" => args.region = value()?,
            "--floor" => args.floor = value()?.parse()?,
            "--dry-run" => args.dry_run = true,
            "--out" => args.out = PathBuf::from(value()?),
            "--consensus-out" => args.consensus_out = PathBuf::from(value()?),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    Ok(args)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(book: &str, subject: &str, devigged: f64, pulled_at: &str) -> BoardRow {
        BoardRow {
            date: "2026-08-19".into(),
            game: "Pittsburgh Pirates @ Detroit Tigers".into(),
            commence_time: "2026-08-19T23:05:00Z".into(),
            minutes_to_first_pitch: 105,
            book: book.into(),
            market: "pitcher_strikeouts".into(),
            subject: subject.into(),
            point: Some(5.5),
            price: -162.0,
            other_price: 127.0,
            devigged,
            overround: 1.0588,
            pulled_at: pulled_at.into(),
        }
    }

    #[test]
    fn credit_estimate_is_markets_times_games_times_regions() {
        assert_eq!(estimate_credits(3, 5, 1), 15);
        assert_eq!(estimate_credits(3, 5, 2), 30);
        assert_eq!(estimate_credits(0, 5, 1), 0);
    }

    #[test]
    fn market_aliases_resolve_both_ways_and_reject_junk() {
        assert_eq!(resolve_market("k"), Some("pitcher_strikeouts"));
        assert_eq!(
            resolve_market("pitcher_strikeouts"),
            Some("pitcher_strikeouts")
        );
        assert_eq!(resolve_market("batter-k"), Some("batter_strikeouts"));
        assert_eq!(resolve_market("team-k"), None, "the feed does not carry it");
    }

    #[test]
    fn the_default_market_set_resolves() {
        for alias in DEFAULT_MARKETS.split(',') {
            assert!(resolve_market(alias).is_some(), "{alias} must resolve");
        }
    }

    #[test]
    fn median_handles_both_parities() {
        assert_eq!(median(&[0.5]), Some(0.5));
        assert_eq!(median(&[0.4, 0.6]), Some(0.5));
        assert_eq!(median(&[0.1, 0.5, 0.9]), Some(0.5));
        assert_eq!(median(&[]), None);
    }

    #[test]
    fn consensus_takes_the_median_across_books() {
        let rows = vec![
            row("draftkings", "Paul Skenes", 0.60, "2026-08-19T18:00:00Z"),
            row("fanduel", "Paul Skenes", 0.58, "2026-08-19T18:00:00Z"),
            row("betmgm", "Paul Skenes", 0.64, "2026-08-19T18:00:00Z"),
        ];
        let anchors = consensus(&rows);
        assert_eq!(anchors.len(), 1);
        let anchor = &anchors[0];
        assert_eq!(anchor.n_books, 3);
        assert!((anchor.consensus_devigged - 0.60).abs() < 1e-12);
        assert!((anchor.spread - 0.06).abs() < 1e-12);
        assert_eq!(anchor.books, "betmgm|draftkings|fanduel");
    }

    /// The board appends, so a second pull of the same slate must refresh a
    /// book's quote rather than counting it twice — otherwise the re-pulled
    /// book gets double the weight in the median.
    #[test]
    fn a_repulled_book_refreshes_instead_of_double_counting() {
        let rows = vec![
            row("draftkings", "Paul Skenes", 0.60, "2026-08-19T18:00:00Z"),
            row("fanduel", "Paul Skenes", 0.50, "2026-08-19T18:00:00Z"),
            row("draftkings", "Paul Skenes", 0.70, "2026-08-19T20:00:00Z"),
        ];
        let anchors = consensus(&rows);
        assert_eq!(anchors.len(), 1);
        assert_eq!(anchors[0].n_books, 2);
        assert!((anchors[0].consensus_devigged - 0.60).abs() < 1e-12);
        assert!(
            (anchors[0].max_devigged - 0.70).abs() < 1e-12,
            "the later DraftKings quote is the one that counts"
        );
    }

    /// Accent spellings differ across books; the folded key is what makes
    /// "Cristopher Sánchez" and "Cristopher Sanchez" one leg rather than two
    /// single-book anchors that both fail the n_books >= 2 bar.
    #[test]
    fn subjects_group_across_accent_spellings() {
        let rows = vec![
            row(
                "draftkings",
                "Cristopher Sánchez",
                0.24,
                "2026-08-19T18:00:00Z",
            ),
            row(
                "fanduel",
                "Cristopher Sanchez",
                0.26,
                "2026-08-19T18:00:00Z",
            ),
        ];
        let anchors = consensus(&rows);
        assert_eq!(anchors.len(), 1);
        assert_eq!(anchors[0].n_books, 2);
        assert!((anchors[0].consensus_devigged - 0.25).abs() < 1e-12);
    }

    #[test]
    fn in_play_rows_are_filtered_again_at_analysis() {
        let mut started = row("draftkings", "Paul Skenes", 0.60, "2026-08-19T18:00:00Z");
        started.minutes_to_first_pitch = -20;
        assert!(consensus(&[started]).is_empty());
    }

    #[test]
    fn different_lines_on_one_pitcher_stay_separate_legs() {
        let mut alternate = row("fanduel", "Paul Skenes", 0.30, "2026-08-19T18:00:00Z");
        alternate.point = Some(7.5);
        let rows = vec![
            row("draftkings", "Paul Skenes", 0.60, "2026-08-19T18:00:00Z"),
            alternate,
        ];
        let anchors = consensus(&rows);
        assert_eq!(anchors.len(), 2, "5.5 and 7.5 are different questions");
    }
}
