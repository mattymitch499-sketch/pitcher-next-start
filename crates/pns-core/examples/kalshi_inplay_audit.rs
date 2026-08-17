//! Does Kalshi's KXMLBKS strikeout series keep trading AFTER games start?
//!
//! The answer decides whether the paper-trading path needs a first-pitch gate:
//! if quotes sit flat from before the game until settlement, any quote on the
//! event date is a pregame quote and no gate is needed; if they move while the
//! game is being played, a "closing price" sampled after first pitch is an
//! in-play price and the gate is mandatory.
//!
//! ## Method
//!
//! Take a modest sample of settled KXMLBKS markets (one rung per pitcher, a few
//! pitchers per slate, ~3 weeks back) and pull each market's hourly
//! candlesticks. The ticker's event segment carries the scheduled first pitch in
//! US Eastern (`KXMLBKS-26JUL201910...` → 2026-07-20 19:10 ET), which converts
//! to a per-market estimated game window. That parse is cross-checked against
//! `close_time`, which lands just after the game ends: a game-length gap between
//! the two across the sample is what makes the window trustworthy.
//!
//! Movement is measured against a **pregame baseline** (mid of the last hourly
//! candle whose hour ends at or before first pitch) in two disjoint windows:
//!
//! * **early window** — candles whose full hour starts inside
//!   [first_pitch, first_pitch + 2h). A pitch-clock-era game essentially never
//!   ends inside two hours, and settlement always follows the game, so any move
//!   here is in-play by construction.
//! * **late window** — [first_pitch + 2h, first_pitch + 4h). Games end and the
//!   settlement repricing candle lands here, so moves are reported but do NOT
//!   count as in-play evidence.
//!
//! A candle straddling first pitch counts as neither baseline nor in-window, so
//! pregame drift cannot masquerade as an in-play move. Hourly granularity is the
//! limitation: moves are located to the hour, not the minute, and a fast first
//! inning can hide inside the straddling candle. That makes the audit
//! conservative — it can miss in-play trading, but it will not invent it.
//!
//! No auth is needed (market data is public) and the client caches candlestick
//! responses, so re-runs do not re-hit the API.
//!
//! Usage:
//! `cargo run --release -p pns-core --example kalshi_inplay_audit -- [--out PATH] [--sample N] [--lookback-days N]`

use chrono::{DateTime, Duration, NaiveDate, Utc};
use pns_core::data::kalshi::{self, KalshiClient, KalshiMarket};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::PathBuf;

const SAMPLE_TARGET: usize = 21;
const MAX_PITCHERS_PER_DATE: usize = 3;
const LOOKBACK_DAYS: i64 = 21;
/// Generous upper bound on game length; candles past this are post-game.
const GAME_WINDOW_HOURS: i64 = 4;
/// A game essentially never ends inside two hours, so a market that moves or
/// reaches a rail before this did so while the game was certainly still on.
const CERTAINLY_IN_PLAY_HOURS: i64 = 2;
/// Mid at or beyond these rails is "the market considers it decided".
const CONVERGED_HIGH: f64 = 90.0;
const CONVERGED_LOW: f64 = 10.0;
/// One cent of mid wiggle is spread noise on a two-sided book; two is not.
const MOVE_THRESHOLD_PP: f64 = 2.0;

#[derive(Serialize)]
struct QuoteSnapshot {
    time_utc: String,
    yes_bid_cents: u16,
    yes_ask_cents: u16,
    mid_cents: f64,
}

#[derive(Serialize)]
struct MarketAudit {
    ticker: String,
    pitcher: String,
    event_date: String,
    threshold: u16,
    result: Option<String>,
    scheduled_first_pitch_et: String,
    first_pitch_utc: String,
    close_time_utc: Option<String>,
    /// Sanity check on the ET parse: a game-length gap to `close_time`.
    hours_first_pitch_to_close: Option<f64>,
    candles_returned: usize,
    pregame_baseline: Option<QuoteSnapshot>,
    /// Candles whose full hour starts inside [first_pitch, first_pitch + 2h).
    early_window_quoted_candles: usize,
    /// Largest |mid - pregame mid| among early-window candles, in points.
    early_max_abs_mid_move_pp: Option<f64>,
    /// Candles whose full hour starts inside [first_pitch + 2h, + 4h).
    late_window_quoted_candles: usize,
    /// Largest |mid - pregame mid| among late-window candles, in points.
    /// Settlement repricing lands here, so this is reported but never counts
    /// as in-play evidence on its own.
    late_max_abs_mid_move_pp: Option<f64>,
    first_early_move_over_threshold_utc: Option<String>,
    converged_utc: Option<String>,
    converged_while_game_certainly_on: bool,
    /// Hours between the rail candle's hour START and `close_time`. Around an
    /// hour or less means the market railed in the candle containing the
    /// settlement-side close — settlement repricing, not trading. Two or more
    /// hours means the outcome was priced mid-game.
    hours_railed_before_close_time: Option<f64>,
    convergence_matches_result: Option<bool>,
    /// The question this audit exists for, per market.
    in_play_trading_evidence: bool,
}

#[derive(Serialize)]
struct Aggregate {
    markets_sampled: usize,
    markets_with_pregame_baseline: usize,
    markets_with_early_window_quotes: usize,
    markets_moved_over_threshold_early: usize,
    markets_moved_over_threshold_late_only: usize,
    markets_converged_while_game_certainly_on: usize,
    /// Railed at least 1.5h before `close_time` — priced the outcome mid-game
    /// rather than at settlement.
    markets_railed_well_before_close: usize,
    markets_with_in_play_evidence: usize,
    first_pitch_parse_failures: usize,
    close_time_consistent_with_parse: usize,
    median_early_max_abs_mid_move_pp: Option<f64>,
    largest_early_movers: Vec<String>,
}

#[derive(Serialize)]
struct AuditReport {
    generated_at_utc: String,
    lookback_days: i64,
    method: String,
    aggregate: Aggregate,
    markets: Vec<MarketAudit>,
    verdict: String,
    implication_for_paper_path: String,
}

/// The event segment's raw `HHMM`, for the report. The parsed instant itself
/// comes from the library: `kalshi::scheduled_first_pitch_utc`.
fn scheduled_first_pitch_et(ticker: &str) -> Option<String> {
    let event = ticker.split('-').nth(1)?;
    Some(format!("{}:{}", event.get(7..9)?, event.get(9..11)?))
}

/// Midquotes of candles with a two-sided book, oldest first:
/// (hour end, bid, ask, mid in cents).
fn quoted_mids(candles: &[kalshi::KalshiCandle]) -> Vec<(i64, u16, u16, f64)> {
    candles
        .iter()
        .filter_map(
            |candle| match (candle.yes_bid.close, candle.yes_ask.close) {
                (Some(bid), Some(ask)) => Some((
                    candle.end_period_ts,
                    bid,
                    ask,
                    (f64::from(bid) + f64::from(ask)) / 2.0,
                )),
                _ => None,
            },
        )
        .collect()
}

/// Largest |mid - baseline| among candles whose hour starts inside
/// `[window_start_ts, window_end_ts)`, plus when the threshold was first
/// crossed. Returns `(0.0, None)` for an empty window so the caller can tell
/// "quoted and flat" from "no baseline" (which returns `None` upstream).
fn max_move_in_window(
    quoted: &[(i64, u16, u16, f64)],
    baseline_mid: f64,
    window_start_ts: i64,
    window_end_ts: i64,
) -> (usize, f64, Option<i64>) {
    let mut candles = 0;
    let mut max_move = 0.0f64;
    let mut first_big: Option<i64> = None;
    for (end_ts, _, _, mid) in quoted {
        let start_ts = end_ts - 3600;
        if start_ts < window_start_ts || start_ts >= window_end_ts {
            continue;
        }
        candles += 1;
        let movement = (mid - baseline_mid).abs();
        max_move = max_move.max(movement);
        if movement > MOVE_THRESHOLD_PP && first_big.is_none() {
            first_big = Some(start_ts);
        }
    }
    (candles, max_move, first_big)
}

/// One market's candle history measured against its estimated game window.
fn audit_market(market: &KalshiMarket, candles: &[kalshi::KalshiCandle]) -> Option<MarketAudit> {
    let (event_date, threshold) = kalshi::parse_ticker(&market.ticker)?;
    let first_pitch = kalshi::scheduled_first_pitch_utc(&market.ticker)?;
    let first_pitch_ts = first_pitch.timestamp();
    let close_time = market
        .close_time
        .as_deref()
        .and_then(|raw| DateTime::parse_from_rfc3339(raw).ok())
        .map(|parsed| parsed.with_timezone(&Utc));

    let quoted = quoted_mids(candles);

    // Baseline: the last candle whose whole hour is pregame. A candle
    // straddling first pitch is neither baseline nor in-window.
    let pregame = quoted
        .iter()
        .rev()
        .find(|(end_ts, _, _, _)| *end_ts <= first_pitch_ts);

    let early_end_ts = (first_pitch + Duration::hours(CERTAINLY_IN_PLAY_HOURS)).timestamp();
    let late_end_ts = (first_pitch + Duration::hours(GAME_WINDOW_HOURS)).timestamp();
    let (early_candles, early_move, first_big_move) = match pregame {
        Some((_, _, _, baseline_mid)) => {
            let (count, movement, first) =
                max_move_in_window(&quoted, *baseline_mid, first_pitch_ts, early_end_ts);
            (count, Some(movement), first)
        }
        None => (0, None, None),
    };
    let (late_candles, late_move) = match pregame {
        Some((_, _, _, baseline_mid)) => {
            let (count, movement, _) =
                max_move_in_window(&quoted, *baseline_mid, early_end_ts, late_end_ts);
            (count, Some(movement))
        }
        None => (0, None),
    };

    // Convergence: the first post-first-pitch candle whose mid touches a rail.
    let converged = quoted.iter().find(|(end_ts, _, _, mid)| {
        end_ts - 3600 >= first_pitch_ts && (*mid >= CONVERGED_HIGH || *mid <= CONVERGED_LOW)
    });
    let converged_ts = converged.map(|(end_ts, _, _, _)| end_ts - 3600);
    let converged_early = converged_ts.is_some_and(|ts| ts < early_end_ts);
    let hours_railed_before_close = match (converged_ts, close_time) {
        (Some(ts), Some(close)) => Some((close.timestamp() - ts) as f64 / 3600.0),
        _ => None,
    };
    let result = market
        .result
        .as_deref()
        .filter(|value| !value.is_empty())
        .map(str::to_string);
    let convergence_matches_result = match (converged, result.as_deref()) {
        (Some((_, _, _, mid)), Some("yes")) => Some(*mid >= CONVERGED_HIGH),
        (Some((_, _, _, mid)), Some("no")) => Some(*mid <= CONVERGED_LOW),
        _ => None,
    };

    let moved_early = early_move.is_some_and(|movement| movement > MOVE_THRESHOLD_PP);
    Some(MarketAudit {
        ticker: market.ticker.clone(),
        pitcher: kalshi::market_pitcher_name(market)
            .unwrap_or("?")
            .to_string(),
        event_date: event_date.to_string(),
        threshold,
        result,
        scheduled_first_pitch_et: scheduled_first_pitch_et(&market.ticker)?,
        first_pitch_utc: first_pitch.to_rfc3339(),
        close_time_utc: close_time.map(|close| close.to_rfc3339()),
        hours_first_pitch_to_close: close_time
            .map(|close| (close.timestamp() - first_pitch_ts) as f64 / 3600.0),
        candles_returned: candles.len(),
        pregame_baseline: pregame.map(|(end_ts, bid, ask, mid)| QuoteSnapshot {
            time_utc: DateTime::from_timestamp_secs(*end_ts)
                .expect("candle timestamps are valid unix seconds")
                .to_rfc3339(),
            yes_bid_cents: *bid,
            yes_ask_cents: *ask,
            mid_cents: *mid,
        }),
        early_window_quoted_candles: early_candles,
        early_max_abs_mid_move_pp: early_move,
        late_window_quoted_candles: late_candles,
        late_max_abs_mid_move_pp: late_move,
        first_early_move_over_threshold_utc: first_big_move
            .and_then(DateTime::from_timestamp_secs)
            .map(|ts| ts.to_rfc3339()),
        converged_utc: converged_ts
            .and_then(DateTime::from_timestamp_secs)
            .map(|ts| ts.to_rfc3339()),
        converged_while_game_certainly_on: converged_early,
        hours_railed_before_close_time: hours_railed_before_close,
        convergence_matches_result,
        in_play_trading_evidence: moved_early || converged_early,
    })
}

/// One rung per pitcher (the median threshold, the most liquid rung), a few
/// pitchers per slate, newest slates first, until the target is met.
fn sample_markets(settled: &[KalshiMarket], target: usize) -> Vec<&KalshiMarket> {
    let mut by_date: BTreeMap<NaiveDate, Vec<&KalshiMarket>> = BTreeMap::new();
    for market in settled {
        let Some((event_date, _)) = kalshi::parse_ticker(&market.ticker) else {
            continue;
        };
        if market.result.as_deref().is_none_or(str::is_empty) {
            continue;
        }
        by_date.entry(event_date).or_default().push(market);
    }

    let mut sample = Vec::new();
    for markets in by_date.values().rev() {
        let mut by_pitcher: BTreeMap<String, Vec<&KalshiMarket>> = BTreeMap::new();
        for market in markets {
            let Some(name) = kalshi::market_pitcher_name(market) else {
                continue;
            };
            by_pitcher.entry(name.to_string()).or_default().push(market);
        }
        for rungs in by_pitcher.values().take(MAX_PITCHERS_PER_DATE) {
            let mut rungs = rungs.clone();
            rungs.sort_by_key(|market| {
                kalshi::parse_ticker(&market.ticker)
                    .map(|(_, threshold)| threshold)
                    .unwrap_or(0)
            });
            sample.push(rungs[rungs.len() / 2]);
            if sample.len() >= target {
                return sample;
            }
        }
    }
    sample
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut out = root.join("outputs/kalshi_inplay_audit.json");
    let mut target = SAMPLE_TARGET;
    let mut lookback_days = LOOKBACK_DAYS;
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
            "--out" => out = PathBuf::from(value()?),
            "--sample" => target = value()?.parse()?,
            "--lookback-days" => lookback_days = value()?.parse()?,
            other => return Err(format!("unknown argument {other}").into()),
        }
    }

    let client = KalshiClient::new()?;
    let earliest = Utc::now().date_naive() - Duration::days(lookback_days);
    eprintln!("fetching settled KXMLBKS markets since {earliest}...");
    let settled = client.settled_strikeout_markets(earliest)?;
    eprintln!("  {} settled markets", settled.len());

    let sample = sample_markets(&settled, target);
    eprintln!("sampling {} markets for candlesticks", sample.len());

    let mut audits = Vec::new();
    let mut parse_failures = 0usize;
    for market in &sample {
        let Some(first_pitch) = kalshi::scheduled_first_pitch_utc(&market.ticker) else {
            parse_failures += 1;
            eprintln!("  {}: no first-pitch parse, skipped", market.ticker);
            continue;
        };
        let start_ts = (first_pitch - Duration::hours(12)).timestamp();
        let end_ts = market
            .close_time
            .as_deref()
            .and_then(|raw| DateTime::parse_from_rfc3339(raw).ok())
            .map(|close| close.timestamp() + 3600)
            .unwrap_or_else(|| (first_pitch + Duration::hours(16)).timestamp());
        let candles = match client.candlesticks(&market.ticker, start_ts, end_ts) {
            Ok(candles) => candles,
            Err(error) => {
                eprintln!("  {}: candlesticks failed: {error}", market.ticker);
                continue;
            }
        };
        match audit_market(market, &candles) {
            Some(audit) => {
                println!(
                    "  {} | {} {}+ | fp {} | baseline {} | early candles {} move {} | late \
                     candles {} move {} | {}",
                    audit.ticker,
                    audit.pitcher,
                    audit.threshold,
                    audit.first_pitch_utc,
                    audit
                        .pregame_baseline
                        .as_ref()
                        .map_or("none".to_string(), |quote| format!(
                            "{:.1}c",
                            quote.mid_cents
                        )),
                    audit.early_window_quoted_candles,
                    audit
                        .early_max_abs_mid_move_pp
                        .map_or("-".to_string(), |movement| format!("{movement:.1}pp")),
                    audit.late_window_quoted_candles,
                    audit
                        .late_max_abs_mid_move_pp
                        .map_or("-".to_string(), |movement| format!("{movement:.1}pp")),
                    if audit.in_play_trading_evidence {
                        "IN-PLAY EVIDENCE"
                    } else {
                        "flat"
                    }
                );
                audits.push(audit);
            }
            None => {
                parse_failures += 1;
                eprintln!("  {}: audit failed", market.ticker);
            }
        }
    }

    let with_baseline = audits
        .iter()
        .filter(|audit| audit.pregame_baseline.is_some())
        .count();
    let with_early_quotes = audits
        .iter()
        .filter(|audit| audit.early_window_quoted_candles > 0)
        .count();
    let moved_early = audits
        .iter()
        .filter(|audit| {
            audit
                .early_max_abs_mid_move_pp
                .is_some_and(|movement| movement > MOVE_THRESHOLD_PP)
        })
        .count();
    let moved_late_only = audits
        .iter()
        .filter(|audit| {
            audit
                .late_max_abs_mid_move_pp
                .is_some_and(|movement| movement > MOVE_THRESHOLD_PP)
                && !audit
                    .early_max_abs_mid_move_pp
                    .is_some_and(|movement| movement > MOVE_THRESHOLD_PP)
        })
        .count();
    let converged_early = audits
        .iter()
        .filter(|audit| audit.converged_while_game_certainly_on)
        .count();
    let railed_well_before_close = audits
        .iter()
        .filter(|audit| {
            audit
                .hours_railed_before_close_time
                .is_some_and(|hours| hours >= 1.5)
        })
        .count();
    let in_play = audits
        .iter()
        .filter(|audit| audit.in_play_trading_evidence)
        .count();
    let close_consistent = audits
        .iter()
        .filter(|audit| {
            audit
                .hours_first_pitch_to_close
                .is_some_and(|hours| (1.5..=6.0).contains(&hours))
        })
        .count();
    let mut early_moves: Vec<f64> = audits
        .iter()
        .filter_map(|audit| audit.early_max_abs_mid_move_pp)
        .collect();
    early_moves.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median_early_move = (!early_moves.is_empty()).then(|| early_moves[early_moves.len() / 2]);
    let mut by_early_move: Vec<&MarketAudit> = audits
        .iter()
        .filter(|audit| audit.early_max_abs_mid_move_pp.is_some())
        .collect();
    by_early_move.sort_by(|a, b| {
        b.early_max_abs_mid_move_pp
            .partial_cmp(&a.early_max_abs_mid_move_pp)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let largest_early_movers: Vec<String> = by_early_move
        .iter()
        .take(3)
        .map(|audit| {
            format!(
                "{} ({:.1}pp)",
                audit.ticker,
                audit.early_max_abs_mid_move_pp.unwrap_or(0.0)
            )
        })
        .collect();

    let aggregate = Aggregate {
        markets_sampled: audits.len(),
        markets_with_pregame_baseline: with_baseline,
        markets_with_early_window_quotes: with_early_quotes,
        markets_moved_over_threshold_early: moved_early,
        markets_moved_over_threshold_late_only: moved_late_only,
        markets_converged_while_game_certainly_on: converged_early,
        markets_railed_well_before_close: railed_well_before_close,
        markets_with_in_play_evidence: in_play,
        first_pitch_parse_failures: parse_failures,
        close_time_consistent_with_parse: close_consistent,
        median_early_max_abs_mid_move_pp: median_early_move,
        largest_early_movers,
    };

    // The verdict keys off markets that HAVE a pregame baseline: a market with
    // no pregame quote cannot show movement relative to one.
    let measurable = with_baseline.max(1) as f64;
    let any_window_quotes = audits
        .iter()
        .filter(|audit| {
            audit.early_window_quoted_candles > 0 || audit.late_window_quoted_candles > 0
        })
        .count();
    let (verdict, implication) = if with_baseline > 0 && in_play as f64 >= measurable / 2.0 {
        (
            format!(
                "Kalshi KXMLBKS markets keep trading after games start: {in_play} of \
                 {with_baseline} measurable markets moved >{MOVE_THRESHOLD_PP:.0}pp in the \
                 first two hours after first pitch (median max early move {:.1}pp; \
                 {converged_early} reached a rail while the game was certainly still on).",
                median_early_move.unwrap_or(f64::NAN)
            ),
            "The paper-trading path needs a first-pitch gate: only quotes whose candle ends \
             at or before first pitch are pregame prices."
                .to_string(),
        )
    } else if with_baseline > 0 && any_window_quotes == 0 {
        (
            format!(
                "No evidence of in-play trading: across {with_baseline} measurable markets \
                 the book carried NO quoted candles in the four hours after first pitch at \
                 all — quotes freeze at first pitch and the market simply settles."
            ),
            "No first-pitch gate is needed for these markets: there is no in-play price to \
             accidentally trade at. A candle-end-before-first-pitch rule is still correct \
             hygiene, but it changes nothing."
                .to_string(),
        )
    } else {
        (
            format!(
                "Little to no in-play trading: {in_play} of {with_baseline} measurable \
                 markets moved >{MOVE_THRESHOLD_PP:.0}pp in the first two hours after first \
                 pitch (median max early move {:.1}pp; {moved_late_only} moved only in the \
                 late window, where games end and settlement repricing lands). Quotes sit \
                 flat from before the game until settlement.",
                median_early_move.unwrap_or(f64::NAN)
            ),
            "A first-pitch gate is not load-bearing for KXMLBKS paper trading, but keeping \
             the candle-end-before-first-pitch rule costs nothing and guards the tail."
                .to_string(),
        )
    };

    println!("\n=== aggregate ===");
    println!(
        "{} markets sampled ({} first-pitch parse failures, {} with a close time consistent \
         with the ET parse)",
        aggregate.markets_sampled, parse_failures, close_consistent
    );
    println!(
        "{with_baseline} with a pregame baseline; {with_early_quotes} with quoted candles in \
         the first two hours after first pitch"
    );
    println!(
        "{moved_early} moved >{MOVE_THRESHOLD_PP:.0}pp early; {moved_late_only} moved only \
         late; {converged_early} railed while the game was certainly on; \
         {railed_well_before_close} railed 1.5h+ before close_time"
    );
    println!("\nverdict: {verdict}");
    println!("implication: {implication}");

    let report = AuditReport {
        generated_at_utc: Utc::now().to_rfc3339(),
        lookback_days,
        method: format!(
            "hourly candlesticks around each market's scheduled first pitch (parsed from \
             the ticker's ET timestamp, cross-checked against close_time); pregame baseline \
             = last candle ending at/before first pitch; early window = candles fully \
             inside [first_pitch, first_pitch+{CERTAINLY_IN_PLAY_HOURS}h), where a game \
             cannot be over; late window = [+{CERTAINLY_IN_PLAY_HOURS}h, \
             +{GAME_WINDOW_HOURS}h), which settlement repricing also lands in; move \
             threshold {MOVE_THRESHOLD_PP:.0}pp; rails \
             {CONVERGED_LOW:.0}c/{CONVERGED_HIGH:.0}c; straddling candles count as neither \
             baseline nor in-window"
        ),
        aggregate,
        markets: audits,
        verdict,
        implication_for_paper_path: implication,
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

    /// The ticker→scheduled-first-pitch parse itself is pinned in the library
    /// (`kalshi::scheduled_first_pitch_utc`, including its DST boundaries);
    /// these tests pin the audit's own window logic against it.
    fn market(result: &str) -> KalshiMarket {
        KalshiMarket {
            ticker: "KXMLBKS-26JUL201910LADPHI-PHICSANCHEZ61-9".to_string(),
            yes_sub_title: "Cristopher Sánchez: 9+".to_string(),
            yes_bid: None,
            yes_ask: None,
            status: "settled".to_string(),
            result: Some(result.to_string()),
            close_time: Some("2026-07-21T02:30:00Z".to_string()),
        }
    }

    fn candle(end_period_ts: i64, bid: Option<u16>, ask: Option<u16>) -> kalshi::KalshiCandle {
        kalshi::KalshiCandle {
            end_period_ts,
            yes_bid: kalshi::CandleQuote { close: bid },
            yes_ask: kalshi::CandleQuote { close: ask },
        }
    }

    /// The straddle rule: the candle whose hour contains first pitch is neither
    /// baseline nor in-window, so pregame drift cannot count as an in-play
    /// move. First pitch 23:10 UTC: the 23:00-24:00 candle straddles.
    #[test]
    fn straddling_candle_is_neither_baseline_nor_in_window() {
        let first_pitch_ts = kalshi::scheduled_first_pitch_utc(&market("no").ticker)
            .unwrap()
            .timestamp();
        let candles = vec![
            // Last full pregame hour ends 23:00, mid 50c.
            candle(first_pitch_ts - 600, Some(49), Some(51)),
            // Straddling candle 23:00-24:00, mid already 40c (drift OR early
            // in-play move — the audit must not credit either reading).
            candle(first_pitch_ts + 3000, Some(39), Some(41)),
            // First fully early-window hour 24:00-25:00, mid 30c.
            candle(first_pitch_ts + 6600, Some(29), Some(31)),
        ];
        let audit = audit_market(&market("no"), &candles).unwrap();
        let baseline = audit.pregame_baseline.unwrap();
        assert!((baseline.mid_cents - 50.0).abs() < 1e-9);
        assert_eq!(
            audit.early_window_quoted_candles, 1,
            "the straddle is excluded"
        );
        // 50c -> 30c is a 20pp early-window move.
        assert!((audit.early_max_abs_mid_move_pp.unwrap() - 20.0).abs() < 1e-9);
        assert!(audit.in_play_trading_evidence);
    }

    /// A market whose quotes never move while the game is certainly on and only
    /// rails at the settlement candle (which lands in the LATE window) shows no
    /// in-play evidence — settlement repricing must not count.
    #[test]
    fn settlement_repricing_in_the_late_window_is_not_in_play() {
        let market = market("yes");
        let first_pitch_ts = kalshi::scheduled_first_pitch_utc(&market.ticker)
            .unwrap()
            .timestamp();
        let mut candles = vec![candle(first_pitch_ts - 600, Some(49), Some(51))];
        // Quoted and flat at 50c mid through the whole game estimate.
        for hour in 1..=4i64 {
            candles.push(candle(
                first_pitch_ts - 600 + hour * 3600,
                Some(49),
                Some(51),
            ));
        }
        // Settlement candle at close_time (02:30, first pitch + 3h20m) rails.
        let close_ts = DateTime::parse_from_rfc3339("2026-07-21T02:30:00Z")
            .unwrap()
            .timestamp();
        candles.push(candle(close_ts, Some(96), Some(98)));

        let audit = audit_market(&market, &candles).unwrap();
        // Early window: hour 1 straddles; hours 2 and 3 start before +2h... 02:00
        // start is exactly +2h50m? No: starts at 01:00 and 00:00 — both < +2h.
        assert_eq!(audit.early_window_quoted_candles, 2);
        assert!((audit.early_max_abs_mid_move_pp.unwrap() - 0.0).abs() < 1e-9);
        // The rail candle sits in the late window and shows 47pp — reported,
        // but not in-play evidence.
        assert!((audit.late_max_abs_mid_move_pp.unwrap() - 47.0).abs() < 1e-9);
        assert!(!audit.in_play_trading_evidence);
        assert!(!audit.converged_while_game_certainly_on);
        // The rail candle's hour contains close_time: 1.0h before, i.e.
        // settlement repricing, not mid-game price discovery.
        assert_eq!(audit.hours_railed_before_close_time, Some(1.0));
        assert_eq!(audit.convergence_matches_result, Some(true));
    }

    /// A rail touched inside the first two hours is in-play by construction:
    /// the game cannot be over yet.
    #[test]
    fn railing_inside_two_hours_is_in_play() {
        let market = market("yes");
        let first_pitch_ts = kalshi::scheduled_first_pitch_utc(&market.ticker)
            .unwrap()
            .timestamp();
        let candles = vec![
            candle(first_pitch_ts - 600, Some(70), Some(74)),
            // Straddle, then a 00:00-01:00 candle (starts 50m after first
            // pitch) already at 95c.
            candle(first_pitch_ts + 3000, Some(80), Some(84)),
            candle(first_pitch_ts + 6600, Some(94), Some(96)),
        ];
        let audit = audit_market(&market, &candles).unwrap();
        assert!(audit.converged_while_game_certainly_on);
        assert!(audit.in_play_trading_evidence);
        assert_eq!(audit.convergence_matches_result, Some(true));
        // Railed at 00:00 against an 02:30 close: 2.5h before settlement, deep
        // inside the game.
        assert_eq!(audit.hours_railed_before_close_time, Some(2.5));
    }
}
