//! The Odds API client: two-sided sportsbook quotes for the legs the
//! same-game-parlay study prices.
//!
//! ## Why this is in the library and not an example
//!
//! `examples/book_probe.rs` proved this API works, but examples cannot import
//! examples, and the leg board needs the same fetching, the same Over/Under
//! pairing and the same pregame discipline. That example is deliberately left
//! untouched — it works, it spends real credits, and re-plumbing it to import
//! this module would risk a working path for nothing. The overlap is a few
//! dozen lines and is repeated on purpose, the same call the two SGP examples
//! make about `PriceRow`.
//!
//! ## What a "quote" is here
//!
//! [`TwoSidedQuote`] is always **both sides of one market**. That is the whole
//! point: a one-sided price cannot be devigged, and a raw implied probability
//! carries the book's margin into every downstream joint. One-sided outcomes
//! are dropped rather than emitted with a missing side, so a consumer can
//! never accidentally treat a vig-loaded number as a fair one.
//!
//! Two market shapes are handled, which covers every leg family in the study:
//!
//! * **Over/Under lines** — `pitcher_strikeouts`, `pitcher_outs`,
//!   `pitcher_earned_runs`, `pitcher_hits_allowed`, `batter_strikeouts`. The
//!   subject is the player, paired by (player, line).
//! * **Two-way moneylines** — `h2h_1st_5_innings`. The subject is a team and
//!   the other side is the opposing team, so each game yields two quotes, one
//!   from each team's perspective. A three-way response (a listed tie) is
//!   skipped: its margin does not devig two-sidedly.
//!
//! ## Credits
//!
//! The events list is **free** — it does not count against the quota — so game
//! selection costs nothing and only the per-event odds calls bill, at
//! `unique markets returned × regions`. Markets a book does not offer are not
//! billed, so asking for a market that turns out to be absent is safe. Every
//! response carries `x-requests-remaining`; the client records it after each
//! call so a caller can stop *before* a floor rather than discovering the cap
//! by exhausting it. That matters more than it sounds: a spent key returns
//! empty slates that look exactly like a quiet day.
//!
//! **Nothing here is cached.** The MLB client caches aggressively because
//! completed box scores never change; a live price is the opposite kind of
//! object, and serving one from disk would silently answer a question about
//! the past.
//!
//! Needs `ODDS_API_KEY` in the environment. Get a free key at the-odds-api.com;
//! it is never read from a file or written to one.

use crate::{PnsError, Result};
use serde::Deserialize;
use std::collections::HashMap;
use std::time::Duration as StdDuration;

pub const ODDS_BASE: &str = "https://api.the-odds-api.com/v4";
pub const SPORT: &str = "baseball_mlb";

/// Region `us` alone carries every book a ticket can actually be placed at
/// here — DraftKings, FanDuel, BetMGM, Caesars (listed as `williamhill_us`)
/// and Fanatics are all inside it. Since cost is `markets × regions`, adding
/// `us2` for ESPN Bet and Hard Rock would double the bill for books that are
/// not in the plan.
pub const DEFAULT_REGION: &str = "us";

/// One scheduled game as the odds feed sees it.
#[derive(Debug, Clone)]
pub struct OddsEvent {
    pub id: String,
    /// RFC-3339 first pitch, UTC.
    pub commence_time: String,
    pub home_team: String,
    pub away_team: String,
}

impl OddsEvent {
    /// `"Away @ Home"` in the feed's own full team names — the game label
    /// written to the board, so the join never depends on an abbreviation
    /// table this crate would have to invent and maintain.
    pub fn label(&self) -> String {
        format!("{} @ {}", self.away_team, self.home_team)
    }

    /// Minutes until first pitch; negative once the game is underway, `None`
    /// when the timestamp does not parse.
    pub fn minutes_to_first_pitch(&self) -> Option<i64> {
        minutes_until(&self.commence_time)
    }

    /// The slate this game belongs to — see [`slate_date`].
    pub fn slate_date(&self) -> Option<chrono::NaiveDate> {
        slate_date(&self.commence_time)
    }

    /// Whether the game has yet to start. An unreadable timestamp counts as
    /// **started**, never as pregame.
    pub fn is_pregame(&self) -> bool {
        matches!(self.minutes_to_first_pitch(), Some(minutes) if minutes >= 0)
    }
}

/// Both sides of one book's quote on one market.
///
/// `price` and `other_price` are American odds and are always populated —
/// see the module note on why a one-sided quote is dropped instead.
#[derive(Debug, Clone, PartialEq)]
pub struct TwoSidedQuote {
    /// The feed's bookmaker key, e.g. `draftkings`, `fanduel`, `betmgm`.
    pub book: String,
    /// The feed's market key, e.g. `pitcher_strikeouts`.
    pub market: String,
    /// Player name for props; team name for moneylines.
    pub subject: String,
    /// The line for Over/Under markets; `None` for a moneyline.
    pub point: Option<f64>,
    /// Price on the Over (or on `subject` for a moneyline).
    pub price: f64,
    /// Price on the Under (or on the opposing team).
    pub other_price: f64,
}

impl TwoSidedQuote {
    /// The margin-free probability of `price`'s side, and the overround it was
    /// stripped from. Delegates to [`crate::sgp::devig`] so the board and the
    /// hand-collected sheet cannot drift apart on devigging convention.
    pub fn devigged(&self) -> Option<(f64, f64)> {
        crate::sgp::devig(self.price, self.other_price)
    }
}

/// A blocking Odds API client that tracks its own credit balance.
pub struct OddsApiClient {
    http: reqwest::blocking::Client,
    api_key: String,
    base_url: String,
    remaining: Option<u32>,
}

impl OddsApiClient {
    /// Reads `ODDS_API_KEY` from the environment.
    pub fn from_env() -> Result<Self> {
        let key = std::env::var("ODDS_API_KEY").map_err(|_| {
            PnsError::Data(
                "ODDS_API_KEY is not set. Get a free key at the-odds-api.com and export it.".into(),
            )
        })?;
        Self::with_key(key)
    }

    pub fn with_key(api_key: String) -> Result<Self> {
        let http = reqwest::blocking::Client::builder()
            .timeout(StdDuration::from_secs(20))
            .user_agent("pitcher-next-start/0.1")
            .build()?;
        Ok(Self {
            http,
            api_key,
            base_url: ODDS_BASE.into(),
            remaining: None,
        })
    }

    /// Credits left as of the last response, or `None` before any call.
    pub fn credits_remaining(&self) -> Option<u32> {
        self.remaining
    }

    /// Every listed MLB event. **Free** — this endpoint does not count against
    /// the quota, so filtering the slate down to the games worth pricing costs
    /// nothing.
    pub fn events(&mut self) -> Result<Vec<OddsEvent>> {
        let request = self
            .http
            .get(format!("{}/sports/{SPORT}/events", self.base_url))
            .query(&[("apiKey", self.api_key.as_str())]);
        let body = self.send(request, "events")?;
        normalize_events(&body)
    }

    /// Two-sided quotes for one event across every book in `region`.
    ///
    /// Billed at `unique markets returned × regions`, so requesting a market
    /// no book offers for this game is free. Returns an empty vector when the
    /// event has no priced markets, which is normal and not an error.
    pub fn event_odds(
        &mut self,
        event_id: &str,
        markets: &[&str],
        region: &str,
    ) -> Result<Vec<TwoSidedQuote>> {
        let markets = markets.join(",");
        let request = self
            .http
            .get(format!(
                "{}/sports/{SPORT}/events/{event_id}/odds",
                self.base_url
            ))
            .query(&[
                ("apiKey", self.api_key.as_str()),
                ("regions", region),
                ("markets", markets.as_str()),
                ("oddsFormat", "american"),
            ]);
        let body = self.send(request, "event odds")?;
        normalize_event_odds(&body)
    }

    /// Sends a request, records the credit header from the response — whether
    /// or not it succeeded, since a rejected call still reports the balance —
    /// and returns the body.
    fn send(&mut self, request: reqwest::blocking::RequestBuilder, what: &str) -> Result<String> {
        let response = request.send()?;
        if let Some(value) = response
            .headers()
            .get("x-requests-remaining")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.trim().parse::<f64>().ok())
        {
            self.remaining = Some(value as u32);
        }
        let status = response.status();
        let body = response.text()?;
        if !status.is_success() {
            return Err(PnsError::Data(format!(
                "odds {what} request failed ({status}): {body}"
            )));
        }
        Ok(body)
    }
}

#[derive(Deserialize)]
struct WireEvent {
    id: String,
    commence_time: String,
    home_team: String,
    away_team: String,
}

#[derive(Deserialize)]
struct WireEventOdds {
    #[serde(default)]
    bookmakers: Vec<WireBookmaker>,
}

#[derive(Deserialize)]
struct WireBookmaker {
    key: String,
    #[serde(default)]
    markets: Vec<WireMarket>,
}

#[derive(Deserialize)]
struct WireMarket {
    key: String,
    #[serde(default)]
    outcomes: Vec<WireOutcome>,
}

#[derive(Deserialize)]
struct WireOutcome {
    /// `"Over"` / `"Under"` for lines; the team name for a moneyline.
    name: String,
    /// The player a prop is on. Absent on moneylines.
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    price: Option<f64>,
    #[serde(default)]
    point: Option<f64>,
}

/// Parses the events list.
pub fn normalize_events(body: &str) -> Result<Vec<OddsEvent>> {
    let wire: Vec<WireEvent> = serde_json::from_str(body)?;
    Ok(wire
        .into_iter()
        .map(|event| OddsEvent {
            id: event.id,
            commence_time: event.commence_time,
            home_team: event.home_team,
            away_team: event.away_team,
        })
        .collect())
}

/// Parses an event-odds payload into two-sided quotes.
///
/// Emits nothing for a side without a partner, for a price that is missing,
/// or for a market whose shape is neither an Over/Under pair nor a two-way
/// moneyline. Order is deterministic (book, market, subject, line) so the
/// board file is stable across runs on identical input.
pub fn normalize_event_odds(body: &str) -> Result<Vec<TwoSidedQuote>> {
    let wire: WireEventOdds = serde_json::from_str(body)?;
    let mut quotes: Vec<TwoSidedQuote> = Vec::new();
    for bookmaker in &wire.bookmakers {
        for market in &bookmaker.markets {
            quotes.extend(pair_market(&bookmaker.key, market));
        }
    }
    quotes.sort_by(|a, b| {
        (&a.book, &a.market, &a.subject)
            .cmp(&(&b.book, &b.market, &b.subject))
            .then(
                a.point
                    .partial_cmp(&b.point)
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
    });
    Ok(quotes)
}

/// One market's outcomes, paired into two-sided quotes.
fn pair_market(book: &str, market: &WireMarket) -> Vec<TwoSidedQuote> {
    let is_line = market
        .outcomes
        .iter()
        .any(|outcome| is_over(&outcome.name) || is_under(&outcome.name));
    if is_line {
        pair_over_under(book, market)
    } else {
        pair_moneyline(book, market)
    }
}

fn pair_over_under(book: &str, market: &WireMarket) -> Vec<TwoSidedQuote> {
    // Pair Over with Under by (subject, line) before devigging: a one-sided
    // quote carries no removable margin.
    let mut sides: HashMap<(String, String), (Option<f64>, Option<f64>)> = HashMap::new();
    for outcome in &market.outcomes {
        let (Some(price), Some(point)) = (outcome.price, outcome.point) else {
            continue;
        };
        // Player props name the player in `description`; a market without one
        // (a team total) falls back to the outcome name so the two sides still
        // pair with each other rather than silently merging across subjects.
        let subject = outcome
            .description
            .clone()
            .unwrap_or_else(|| outcome.name.clone());
        let key = (subject, format!("{point:.1}"));
        let entry = sides.entry(key).or_insert((None, None));
        if is_over(&outcome.name) {
            entry.0 = Some(price);
        } else if is_under(&outcome.name) {
            entry.1 = Some(price);
        }
    }
    sides
        .into_iter()
        .filter_map(|((subject, point_text), (over, under))| {
            let point = point_text.parse::<f64>().ok()?;
            Some(TwoSidedQuote {
                book: book.to_string(),
                market: market.key.clone(),
                subject,
                point: Some(point),
                price: over?,
                other_price: under?,
            })
        })
        .collect()
}

fn pair_moneyline(book: &str, market: &WireMarket) -> Vec<TwoSidedQuote> {
    let priced: Vec<(&str, f64)> = market
        .outcomes
        .iter()
        .filter_map(|outcome| Some((outcome.name.as_str(), outcome.price?)))
        .collect();
    // Exactly two sides, or the margin does not devig two-sidedly. A listed
    // tie (three-way) is skipped rather than folded into one of the teams.
    if priced.len() != 2 {
        return Vec::new();
    }
    let [(first, first_price), (second, second_price)] = [priced[0], priced[1]];
    vec![
        TwoSidedQuote {
            book: book.to_string(),
            market: market.key.clone(),
            subject: first.to_string(),
            point: None,
            price: first_price,
            other_price: second_price,
        },
        TwoSidedQuote {
            book: book.to_string(),
            market: market.key.clone(),
            subject: second.to_string(),
            point: None,
            price: second_price,
            other_price: first_price,
        },
    ]
}

fn is_over(name: &str) -> bool {
    name.eq_ignore_ascii_case("over")
}

fn is_under(name: &str) -> bool {
    name.eq_ignore_ascii_case("under")
}

/// Minutes from now until an RFC-3339 timestamp; negative once it is past.
///
/// Same rule as `book_probe`: the caller treats `None` as "already started".
/// Once a game is underway the market is answering a different question — it
/// can see the strikeouts already recorded — and mixing those quotes into a
/// pregame sample once inflated a measured model error from 9.28pp to 15.64pp.
pub fn minutes_until(commence_time: &str) -> Option<i64> {
    let start = chrono::DateTime::parse_from_rfc3339(commence_time).ok()?;
    Some((start.with_timezone(&chrono::Utc) - chrono::Utc::now()).num_minutes())
}

/// The **slate** a first pitch belongs to, which is not the same as the UTC
/// date of its timestamp.
///
/// A 10pm Eastern start is 02:00Z the following day, so keying a game off
/// `commence_time[..10]` files late games under tomorrow — and the collection
/// sheet, written by a human watching tonight's board, calls them tonight.
/// Joining the two on a raw UTC prefix silently loses every late game.
///
/// The rule: a game belongs to slate `D` when its first pitch falls in
/// `[D 10:00Z, D+1 10:00Z)`. 10:00Z is 6am Eastern and 3am Pacific — no MLB
/// game has ever started in that window, so the boundary never splits a real
/// slate, and unlike a timezone conversion it needs no DST table.
pub fn slate_date(commence_time: &str) -> Option<chrono::NaiveDate> {
    let start = chrono::DateTime::parse_from_rfc3339(commence_time)
        .ok()?
        .with_timezone(&chrono::Utc);
    Some((start - chrono::Duration::hours(10)).date_naive())
}

#[cfg(test)]
mod tests {
    use super::*;

    const EVENTS: &str = r#"[
        {"id":"abc","commence_time":"2026-08-19T23:05:00Z",
         "home_team":"Detroit Tigers","away_team":"Pittsburgh Pirates"},
        {"id":"def","commence_time":"2026-08-19T22:40:00Z",
         "home_team":"New York Yankees","away_team":"Baltimore Orioles"}
    ]"#;

    #[test]
    fn events_parse_with_a_readable_label() {
        let events = normalize_events(EVENTS).unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].id, "abc");
        assert_eq!(events[0].label(), "Pittsburgh Pirates @ Detroit Tigers");
    }

    /// Two books, one shared market, plus every shape that must be dropped:
    /// a one-sided player line, an outcome with no price, and a three-way
    /// moneyline.
    const ODDS: &str = r#"{
      "bookmakers": [
        {"key":"draftkings","markets":[
          {"key":"pitcher_strikeouts","outcomes":[
            {"name":"Over","description":"Paul Skenes","price":-162,"point":5.5},
            {"name":"Under","description":"Paul Skenes","price":127,"point":5.5},
            {"name":"Over","description":"Jackson Jobe","price":-109,"point":4.5}
          ]},
          {"key":"h2h_1st_5_innings","outcomes":[
            {"name":"Los Angeles Dodgers","price":-160},
            {"name":"Colorado Rockies","price":124}
          ]}
        ]},
        {"key":"fanduel","markets":[
          {"key":"pitcher_strikeouts","outcomes":[
            {"name":"Over","description":"Paul Skenes","price":-155,"point":5.5},
            {"name":"Under","description":"Paul Skenes","price":120,"point":5.5}
          ]},
          {"key":"h2h_3_way_1st_5_innings","outcomes":[
            {"name":"Los Angeles Dodgers","price":-140},
            {"name":"Draw","price":320},
            {"name":"Colorado Rockies","price":260}
          ]},
          {"key":"pitcher_outs","outcomes":[
            {"name":"Over","description":"Paul Skenes","point":16.5},
            {"name":"Under","description":"Paul Skenes","price":-124,"point":16.5}
          ]}
        ]}
      ]
    }"#;

    #[test]
    fn over_under_pairs_by_player_and_line() {
        let quotes = normalize_event_odds(ODDS).unwrap();
        let skenes: Vec<&TwoSidedQuote> = quotes
            .iter()
            .filter(|quote| quote.subject == "Paul Skenes" && quote.market == "pitcher_strikeouts")
            .collect();
        assert_eq!(skenes.len(), 2, "one per book");
        let dk = skenes.iter().find(|q| q.book == "draftkings").unwrap();
        assert_eq!(dk.point, Some(5.5));
        assert_eq!(dk.price, -162.0);
        assert_eq!(dk.other_price, 127.0);
    }

    #[test]
    fn one_sided_and_priceless_outcomes_are_dropped() {
        let quotes = normalize_event_odds(ODDS).unwrap();
        assert!(
            !quotes.iter().any(|quote| quote.subject == "Jackson Jobe"),
            "an Over with no Under cannot be devigged, so it must not appear"
        );
        assert!(
            !quotes.iter().any(|quote| quote.market == "pitcher_outs"),
            "an outcome missing its price leaves the pair incomplete"
        );
    }

    #[test]
    fn a_two_way_moneyline_yields_both_perspectives_and_a_three_way_yields_none() {
        let quotes = normalize_event_odds(ODDS).unwrap();
        let f5: Vec<&TwoSidedQuote> = quotes
            .iter()
            .filter(|quote| quote.market == "h2h_1st_5_innings")
            .collect();
        assert_eq!(f5.len(), 2);
        let dodgers = f5
            .iter()
            .find(|quote| quote.subject == "Los Angeles Dodgers")
            .unwrap();
        assert_eq!(dodgers.price, -160.0);
        assert_eq!(dodgers.other_price, 124.0);
        assert!(
            !quotes
                .iter()
                .any(|quote| quote.market == "h2h_3_way_1st_5_innings"),
            "a listed tie does not devig two-sidedly, so the market is skipped"
        );
    }

    #[test]
    fn devigging_a_quote_matches_the_sgp_module() {
        let quote = TwoSidedQuote {
            book: "draftkings".into(),
            market: "pitcher_strikeouts".into(),
            subject: "Paul Skenes".into(),
            point: Some(5.5),
            price: -110.0,
            other_price: -110.0,
        };
        let (devigged, overround) = quote.devigged().unwrap();
        assert!((devigged - 0.5).abs() < 1e-12);
        assert!(overround > 1.0);
    }

    #[test]
    fn ordering_is_stable_across_runs() {
        let first = normalize_event_odds(ODDS).unwrap();
        let second = normalize_event_odds(ODDS).unwrap();
        assert_eq!(first, second);
        assert!(
            first.windows(2).all(|pair| pair[0].book <= pair[1].book),
            "books must come out sorted so the board file does not churn"
        );
    }

    #[test]
    fn an_unreadable_start_time_is_never_pregame() {
        let event = OddsEvent {
            id: "x".into(),
            commence_time: "not a timestamp".into(),
            home_team: "Detroit Tigers".into(),
            away_team: "Pittsburgh Pirates".into(),
        };
        assert_eq!(event.minutes_to_first_pitch(), None);
        assert!(!event.is_pregame());
    }

    /// The case that would otherwise silently lose every late game: a 9:10pm
    /// Pacific first pitch is 04:10Z the next day, but the collection sheet
    /// calls it tonight.
    #[test]
    fn late_games_stay_on_the_slate_a_human_would_call_them() {
        let day = |text: &str| slate_date(text).unwrap().to_string();
        // 7:05pm Eastern on the 19th.
        assert_eq!(day("2026-08-19T23:05:00Z"), "2026-08-19");
        // 9:10pm Pacific on the 19th — already the 20th in UTC.
        assert_eq!(day("2026-08-20T04:10:00Z"), "2026-08-19");
        // 1:05pm Eastern day game on the 20th.
        assert_eq!(day("2026-08-20T17:05:00Z"), "2026-08-20");
        // The boundary itself, 6am Eastern, belongs to the later slate.
        assert_eq!(day("2026-08-20T10:00:00Z"), "2026-08-20");
        assert_eq!(day("2026-08-20T09:59:00Z"), "2026-08-19");
        assert_eq!(slate_date("not a timestamp"), None);
    }

    #[test]
    fn a_past_first_pitch_is_not_pregame() {
        let event = OddsEvent {
            id: "x".into(),
            commence_time: "2020-05-01T18:00:00Z".into(),
            home_team: "Detroit Tigers".into(),
            away_team: "Pittsburgh Pirates".into(),
        };
        assert!(event.minutes_to_first_pitch().unwrap() < 0);
        assert!(!event.is_pregame());
    }
}
