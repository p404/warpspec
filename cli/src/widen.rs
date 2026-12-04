//! Adaptive re-layout: a check whose successor leaves the state encoding runs again with a
//! wider one
//!
//! The generator sizes what no invariant, TypeOK or CONSTRAINT bounds from two flags:
//! `--int-bits`, the room an integer gets past the values it is known to take, and
//! `--seq-words`, the words a sequence with no length bound may fill. A successor past that
//! room stops the run as an encoding overflow, and the model's failed check names its site
//! from the table the generator prints (`site:` lines). Where the site is one of those two
//! kinds, the check runs again from scratch with that flag doubled, up to TLC's 32-bit
//! integers or `MAX_SEQ_WORDS`, so no state of the narrower layout is mixed into the wider
//! one's search. A wider layout encodes every state the narrower one did, so the rerun
//! explores the same states up to the overflow and goes on past it

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::generator::GenFlags;
use crate::outcome::{EvalError, Failure, OverflowSite, Verdict};

/// The `--int-bits` the generator uses when it is not given
pub const DEFAULT_INT_BITS: u32 = 5;
/// The widest `--int-bits`: TLC's integers are 32-bit, so a value past that is TLC's
/// overflow too
pub const MAX_INT_BITS: u32 = 32;
/// The most words `--seq-words` gives a sequence with no length bound
pub const MAX_SEQ_WORDS: u32 = 16;
/// The `--seq-words` a first widening asks for: the generator's own choice is one word, or two
/// when one holds fewer than 8 elements, so 4 is always wider
const FIRST_SEQ_WORDS: u32 = 4;
/// The most times one check runs again: enough to take both flags from their defaults to
/// their limits
pub const MAX_WIDENINGS: usize = 6;

/// What the generator's `site:` lines say a site's check stops on
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SiteKind {
    /// An integer past the range its encoding holds
    Int,
    /// A sequence longer than its encoding holds
    SeqLen,
    /// A value no wider layout holds, such as one outside a finite universe
    Value,
    /// A sequence past the widest one the generator packs, whatever the flags
    Limit,
    /// A sequence cut short in a successor the CONSTRAINT prunes, at the capacity the
    /// CONSTRAINT's cap gives it; only integer elements wide enough to round its words up to
    /// room for one more move that, so `--int-bits` widens to its limit
    Cut,
}

/// One overflow site of a generated model, as the generator's `site:` line lists it
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Site {
    /// The value `build` leaves in the successor's first word, from 1
    pub id: u64,
    pub kind: SiteKind,
    /// The variable being stored, or the operator whose result leaves the encoding
    pub at: String,
    /// What the encoding holds there, such as `at most 31`
    pub detail: String,
}

impl Site {
    /// The site from one `site:` line's JSON
    pub fn parse(line: &str) -> Result<Self, String> {
        serde_json::from_str(line).map_err(|e| format!("a site line `{line}`: {e}"))
    }
}

/// Why a successor's evaluation stopped the run, as far as the run names it
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Cause {
    /// An error TLC raises too, such as a division by zero
    EvalError,
    /// A check the generator's site table describes
    Site(Site),
    /// The run named no site, or one the table does not hold, so either flag may be the one
    Unknown,
    /// A successor overflowed in the level where an invariant failed: in a wider layout that
    /// successor may fail an invariant TLC checks first, so either flag may be the one
    SameLevel,
}

impl Cause {
    /// The cause the verdict names against the model's site table, or None for a verdict that
    /// is no overflow in Next; `level_overflow` says a successor overflowed in the level of
    /// a failed invariant
    pub fn of(verdict: &Verdict, sites: &[Site], level_overflow: bool) -> Option<Self> {
        match verdict {
            Verdict::Violated { .. } | Verdict::Error(EvalError::Invariant(_))
                if level_overflow =>
            {
                Some(Cause::SameLevel)
            }
            Verdict::Error(EvalError::EncodingOverflow(OverflowSite::Next { site, .. })) => {
                Some(match site {
                    Some(0) => Cause::EvalError,
                    Some(tla_gpu_host::generated::TRUNCATED_SITE) => Cause::Site(Site {
                        id: tla_gpu_host::generated::TRUNCATED_SITE,
                        kind: SiteKind::Cut,
                        at: "Append".into(),
                        detail: "the capacity its CONSTRAINT's cap gives it".into(),
                    }),
                    Some(id) => sites
                        .iter()
                        .find(|s| s.id == *id)
                        .map_or(Cause::Unknown, |s| Cause::Site(s.clone())),
                    None => Cause::Unknown,
                })
            }
            // a --continue search skipped a successor past the encoding, so it missed the
            // states past it; the summary names no site for it
            Verdict::Violations { found, .. }
                if found
                    .all()
                    .iter()
                    .any(|f| f.failure == Failure::EncodingOverflow(None)) =>
            {
                Some(Cause::Unknown)
            }
            _ => None,
        }
    }

    pub fn to_json(&self) -> Value {
        match self {
            Cause::EvalError => json!({ "kind": "evaluation_error" }),
            Cause::Site(s) => {
                json!({ "kind": s.kind, "at": s.at, "detail": s.detail })
            }
            Cause::Unknown => json!({ "kind": "unknown" }),
            Cause::SameLevel => json!({ "kind": "same_level" }),
        }
    }

    /// The cause in words, for a note or an error message
    pub fn describe(&self) -> String {
        match self {
            Cause::EvalError => "evaluating the action raised an error TLC raises too".into(),
            Cause::Site(s) => match s.kind {
                SiteKind::Int => format!(
                    "an integer in {} went past its encoding ({})",
                    s.at, s.detail
                ),
                SiteKind::SeqLen => {
                    format!(
                        "a sequence in {} went past its encoding ({})",
                        s.at, s.detail
                    )
                }
                SiteKind::Value => {
                    format!(
                        "a value in {} fell outside its encoding ({})",
                        s.at, s.detail
                    )
                }
                SiteKind::Limit => format!(
                    "a sequence in {} went past the widest one warpspec packs ({})",
                    s.at, s.detail
                ),
                SiteKind::Cut => format!(
                    "a sequence in {} was cut short in a successor the CONSTRAINT prunes ({})",
                    s.at, s.detail
                ),
            },
            Cause::Unknown => "the run did not name the value that left the encoding".into(),
            Cause::SameLevel => "a successor left the encoding in the level where an invariant failed, and may fail an invariant TLC checks first".into(),
        }
    }
}

/// The generator flags a widening moves, as the generator reads them
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Room {
    pub int_bits: u32,
    /// None: the generator's own choice of one or two words
    pub seq_words: Option<u32>,
}

impl Room {
    pub fn of(flags: &GenFlags) -> Self {
        Room {
            int_bits: flags.int_bits.unwrap_or(DEFAULT_INT_BITS),
            seq_words: flags.seq_words,
        }
    }

    pub fn to_json(self) -> Value {
        json!({ "int_bits": self.int_bits, "seq_words": self.seq_words })
    }

    fn wider_ints(self) -> Option<Self> {
        (self.int_bits < MAX_INT_BITS).then(|| Room {
            int_bits: (self.int_bits * 2).min(MAX_INT_BITS),
            ..self
        })
    }

    fn wider_seqs(self) -> Option<Self> {
        let next = match self.seq_words {
            None => FIRST_SEQ_WORDS,
            Some(n) if n < MAX_SEQ_WORDS => (n * 2).min(MAX_SEQ_WORDS),
            Some(_) => return None,
        };
        Some(Room {
            seq_words: Some(next),
            ..self
        })
    }

    /// The rooms the next run may get for an overflow at `cause`, the first tried first and
    /// the rest in turn while a wider layout fails to generate, or why no wider layout holds
    /// it. A cause either flag may be widens both, then each alone, since a flag widened for
    /// no need may make another value too wide to pack
    pub fn choices(self, cause: &Cause) -> Result<Vec<Self>, String> {
        let first = self.widen(cause)?;
        let mut all = vec![first];
        if matches!(cause, Cause::Unknown | Cause::SameLevel) {
            for one in [self.wider_seqs(), self.wider_ints()].into_iter().flatten() {
                if !all.contains(&one) {
                    all.push(one);
                }
            }
        }
        Ok(all)
    }

    /// The room the next run gets for an overflow at `cause`, or why no wider layout holds it
    pub fn widen(self, cause: &Cause) -> Result<Self, String> {
        match cause {
            Cause::EvalError => Err("it is an error TLC raises too, which no layout avoids".into()),
            Cause::Site(s) => match s.kind {
                SiteKind::Int => self.wider_ints().ok_or_else(|| {
                    format!(
                        "--int-bits is already {MAX_INT_BITS}, the width of TLC's integers, which overflow there too"
                    )
                }),
                SiteKind::SeqLen => self.wider_seqs().ok_or_else(|| {
                    format!(
                        "--seq-words is already {MAX_SEQ_WORDS}, the most a sequence with no length bound is given; bound it with `Len(s) <= k` in an invariant or CONSTRAINT"
                    )
                }),
                SiteKind::Value => {
                    Err("the value is of a kind the encoding does not hold, which no wider layout changes".into())
                }
                SiteKind::Limit => Err(format!(
                    "no flag packs a sequence wider than {MAX_SEQ_WORDS} words; bound its length with `Len(s) <= k` in an invariant or CONSTRAINT"
                )),
                SiteKind::Cut => self.wider_ints().ok_or_else(|| {
                    format!(
                        "--int-bits is already {MAX_INT_BITS}, and the CONSTRAINT's cap sets the sequence's capacity; guard the action that grows it with `Len(s) < k`"
                    )
                }),
            },
            Cause::Unknown | Cause::SameLevel => self.wider_both(),
        }
    }

    // either flag may be the one, so both move while they can
    fn wider_both(self) -> Result<Self, String> {
        let ints = self.wider_ints().unwrap_or(self);
        let both = ints.wider_seqs().unwrap_or(ints);
        if both == self {
            Err(format!(
                "--int-bits is {MAX_INT_BITS} and --seq-words {MAX_SEQ_WORDS} already"
            ))
        } else {
            Ok(both)
        }
    }

    /// `flags` with this room; an `--int-bits` left at its default stays unset, since giving
    /// it explicitly also gives integers typed only by Init room below Init's values
    pub fn apply(self, flags: &GenFlags) -> GenFlags {
        let int_bits = if self.int_bits == Room::of(flags).int_bits {
            flags.int_bits
        } else {
            Some(self.int_bits)
        };
        GenFlags {
            int_bits,
            seq_words: self.seq_words,
            ..flags.clone()
        }
    }
}

/// One rerun with a wider layout
#[derive(Clone, Debug)]
pub struct Step {
    pub cause: Cause,
    /// The action that overflowed, when the trace names it
    pub action: Option<String>,
    pub from: Room,
    pub to: Room,
}

impl Step {
    pub fn to_json(&self) -> Value {
        json!({
            "cause": self.cause.to_json(),
            "action": self.action,
            "from": self.from.to_json(),
            "to": self.to.to_json(),
        })
    }

    /// The status line a rerun prints on stderr
    pub fn describe(&self) -> String {
        let mut moved = Vec::new();
        if self.from.int_bits != self.to.int_bits {
            moved.push(format!(
                "--int-bits {} to {}",
                self.from.int_bits, self.to.int_bits
            ));
        }
        if self.from.seq_words != self.to.seq_words {
            let from = self
                .from
                .seq_words
                .map_or("its default".to_string(), |n| n.to_string());
            moved.push(format!(
                "--seq-words {from} to {}",
                self.to.seq_words.unwrap_or(0)
            ));
        }
        let at = self
            .action
            .as_ref()
            .map(|a| format!(" with action {a}"))
            .unwrap_or_default();
        format!(
            "encoding overflow computing a successor{at}: {}; widening {} and checking again",
            self.cause.describe(),
            moved.join(" and ")
        )
    }
}

/// What adaptive re-layout did over a whole check
#[derive(Clone, Debug, Default)]
pub struct Log {
    pub steps: Vec<Step>,
    /// Why the last overflow was not widened, when the check still stopped on one
    pub refused: Option<String>,
    /// The cause of the overflow the check stopped on, named against its model's site table
    pub cause: Option<Cause>,
}

impl Log {
    pub fn to_json(&self, room: Room) -> Value {
        json!({
            "steps": self.steps.iter().map(Step::to_json).collect::<Vec<_>>(),
            "room": room.to_json(),
            "refused": self.refused,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn site(kind: SiteKind) -> Cause {
        Cause::Site(Site {
            id: 1,
            kind,
            at: "x".into(),
            detail: "at most 31".into(),
        })
    }

    #[test]
    fn each_cause_widens_its_own_flag_to_its_limit() {
        let start = Room {
            int_bits: DEFAULT_INT_BITS,
            seq_words: None,
        };
        let mut r = start;
        let mut bits = Vec::new();
        while let Ok(n) = r.widen(&site(SiteKind::Int)) {
            assert_eq!(n.seq_words, None);
            bits.push(n.int_bits);
            r = n;
        }
        assert_eq!(bits, [10, 20, 32]);
        assert!(r.widen(&site(SiteKind::Int)).unwrap_err().contains("32"));

        let mut r = start;
        let mut words = Vec::new();
        while let Ok(n) = r.widen(&site(SiteKind::SeqLen)) {
            assert_eq!(n.int_bits, DEFAULT_INT_BITS);
            words.push(n.seq_words.unwrap());
            r = n;
        }
        assert_eq!(words, [4, 8, 16]);

        // a cut sequence's capacity moves only with its integer elements
        let mut r = start;
        let mut cut = Vec::new();
        while let Ok(n) = r.widen(&site(SiteKind::Cut)) {
            cut.push((n.int_bits, n.seq_words));
            r = n;
        }
        assert_eq!(cut, [(10, None), (20, None), (32, None)]);
        assert!(
            r.widen(&site(SiteKind::Cut))
                .unwrap_err()
                .contains("Len(s) < k")
        );

        assert!(start.widen(&site(SiteKind::Value)).is_err());
        assert!(start.widen(&Cause::EvalError).is_err());
        // an unnamed overflow moves both, until neither can move
        let mut r = start;
        let mut n = 0;
        while let Ok(next) = r.widen(&Cause::Unknown) {
            r = next;
            n += 1;
        }
        assert_eq!(n, 3);
        assert_eq!(
            (r.int_bits, r.seq_words),
            (MAX_INT_BITS, Some(MAX_SEQ_WORDS))
        );
        assert!(n <= MAX_WIDENINGS);
        // an unnamed overflow falls back to each flag alone when both fail to generate
        assert_eq!(
            start.choices(&Cause::Unknown).unwrap(),
            [
                Room {
                    int_bits: 10,
                    seq_words: Some(4)
                },
                Room {
                    int_bits: DEFAULT_INT_BITS,
                    seq_words: Some(4)
                },
                Room {
                    int_bits: 10,
                    seq_words: None
                },
            ]
        );
        assert_eq!(start.choices(&site(SiteKind::Int)).unwrap().len(), 1);
        assert!(start.widen(&site(SiteKind::Limit)).is_err());
    }

    #[test]
    fn a_site_resolves_against_the_table() {
        let table =
            [Site::parse(r#"{"id":2,"kind":"int","at":"x","detail":"at most 31"}"#).unwrap()];
        let next = |site| {
            Verdict::Error(EvalError::EncodingOverflow(OverflowSite::Next {
                action: Some("Next".into()),
                site,
            }))
        };
        assert_eq!(
            Cause::of(&next(Some(2)), &table, false),
            Some(Cause::Site(table[0].clone()))
        );
        assert_eq!(
            Cause::of(&next(Some(0)), &table, false),
            Some(Cause::EvalError)
        );
        assert_eq!(
            Cause::of(&next(Some(9)), &table, false),
            Some(Cause::Unknown)
        );
        assert_eq!(Cause::of(&next(None), &table, false), Some(Cause::Unknown));
        let inv = Verdict::Error(EvalError::EncodingOverflow(OverflowSite::Invariant(
            "I".into(),
        )));
        assert_eq!(Cause::of(&inv, &table, false), None);
        // a violation is the verdict alone, or settled wider when its level also overflowed
        let violated = Verdict::Violated {
            property: "Inv".into(),
        };
        assert_eq!(Cause::of(&violated, &table, false), None);
        assert_eq!(Cause::of(&violated, &table, true), Some(Cause::SameLevel));
    }
}
