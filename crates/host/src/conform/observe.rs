//! The observation log `warpspec conform` reads: either JSON Lines (one JSON object per line)
//! or a single top-level JSON array of JSON objects (`[{...}, {...}]`), each a full or partial
//! assignment of the spec's variables with an optional action name
//!
//! Parsing is in two steps. [`RawLog::parse`] reads the JSON alone, so a malformed log stops
//! before any model is built. [`RawLog::resolve`] then reads each observation against the spec's
//! variable and action names into a [`Log`], whose observations name variables by index and
//! actions by the slots that build them, so matching never looks at a name again
//!
//! An observation is either flat, `{"x": 1, "msgs": [...], "action": "Send"}`, or an envelope,
//! `{"state": {"x": 1}, "action": "Send", "timestamp": 123, "trace_id": "t1"}`. It is an
//! envelope when `"state"` holds a JSON object and the spec has no variable named `state`: its
//! variable assignments come from `"state"` (where unknown variable names are rejected), its
//! optional action from `"action"`, and extra non-spec top-level metadata keys (timestamps,
//! trace IDs, etc.) are ignored; top-level keys that name a spec variable (other than `action`)
//! or mistype `action`'s casing are rejected so misplaced constraints never silently become
//! wildcards. In a flat observation, `"action"` names the action unless the spec has a variable
//! of that name, and every other key must name a variable of the spec so typos are rejected
//! instead of silently turning into wildcard observations

use std::borrow::Borrow;
use std::fmt;

use serde_json::Value;

use crate::trace::Val;

/// A line of the log that did not parse, or names what the spec lacks
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogError {
    /// The 1-based line of the log file, or `None` for the log as a whole
    pub line: Option<usize>,
    pub message: String,
}

impl fmt::Display for LogError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.line {
            Some(n) => write!(f, "log line {n}: {}", self.message),
            None => write!(f, "log: {}", self.message),
        }
    }
}

impl std::error::Error for LogError {}

fn at(line: usize, message: impl Into<String>) -> LogError {
    LogError { line: Some(line), message: message.into() }
}

/// One observation of the log as JSON gave it, before the spec's names resolve it
#[derive(Debug, Clone)]
pub struct RawLine {
    /// The 1-based line of a JSON Lines log, or 1-based element number in a JSON array log
    pub line: usize,
    pub fields: serde_json::Map<String, Value>,
}

/// The log's observations as JSON objects; blank lines in JSON Lines are skipped while keeping
/// the file's line numbering
#[derive(Debug, Clone)]
pub struct RawLog {
    pub lines: Vec<RawLine>,
}

impl RawLog {
    /// Reads `text` as either a single top-level JSON array of JSON objects (`[{...}, ...]`)
    /// or JSON Lines (each non-blank line one JSON object)
    pub fn parse(text: &str) -> Result<Self, LogError> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(LogError { line: None, message: "the log holds no observations".to_string() });
        }
        if trimmed.starts_with('[') {
            let items = match serde_json::from_str::<Value>(text) {
                Ok(Value::Array(items)) => items,
                Ok(other) => return Err(at(1, format!("expected a JSON array, found {}", kind_of(&other)))),
                Err(e) => return Err(at(e.line().max(1), format!("malformed JSON: {e}"))),
            };
            if items.is_empty() {
                return Err(LogError { line: None, message: "the log holds no observations".to_string() });
            }
            let mut lines = Vec::with_capacity(items.len());
            for (i, item) in items.into_iter().enumerate() {
                let pos = i + 1;
                match item {
                    Value::Object(fields) => lines.push(RawLine { line: pos, fields }),
                    other => return Err(at(pos, format!("expected a JSON object, found {}", kind_of(&other)))),
                }
            }
            return Ok(Self { lines });
        }
        let mut lines = Vec::new();
        for (i, l) in text.lines().enumerate() {
            let line = i + 1;
            if l.trim().is_empty() {
                continue;
            }
            match serde_json::from_str::<Value>(l) {
                Ok(Value::Object(fields)) => lines.push(RawLine { line, fields }),
                Ok(other) => return Err(at(line, format!("expected a JSON object, found {}", kind_of(&other)))),
                Err(e) => return Err(at(line, format!("malformed JSON: {e}"))),
            }
        }
        if lines.is_empty() {
            return Err(LogError { line: None, message: "the log holds no observations".to_string() });
        }
        Ok(Self { lines })
    }

    /// Reads each line against the spec's variables (`vars`, in `decode_var` order) and the
    /// action of each slot (`slots`)
    pub fn resolve(&self, vars: &[&str], slots: &[&str]) -> Result<Log, LogError> {
        let steps = self.lines.iter().map(|l| Observation::resolve(l, vars, slots)).collect::<Result<_, _>>()?;
        Ok(Log { steps })
    }
}

/// The log, resolved against the spec
#[derive(Debug, Clone)]
pub struct Log {
    /// One observation per non-blank line, in order; never empty
    pub steps: Vec<Observation>,
}

/// What one observation of the log saw
#[derive(Debug, Clone)]
pub struct Observation {
    /// The 1-based line of a JSON Lines log, or 1-based element number in a JSON array log
    pub line: usize,
    /// The variables it gives, ascending by variable index; the others match any value
    pub vars: Vec<VarObs>,
    /// The action that took the step to this state, when the line names one
    pub action: Option<ActionFilter>,
}

/// One observed variable
#[derive(Debug, Clone)]
pub struct VarObs {
    /// The variable's index, as `decode_var` numbers it
    pub var: usize,
    pub value: Observed,
    /// The value as the log wrote it, for reports
    pub raw: Value,
}

/// An action a line names, with the slots whose action it is
#[derive(Debug, Clone)]
pub struct ActionFilter {
    pub name: String,
    /// Never empty: a name no slot has is refused when the log is resolved
    pub slots: Vec<u32>,
}

impl ActionFilter {
    pub fn allows(&self, slot: u32) -> bool {
        self.slots.contains(&slot)
    }
}

/// The operator an action names: `Send` for the call `Send(p1,0)`
fn op_name(action: &str) -> &str {
    action.split_once('(').map_or(action, |(op, _)| op)
}

impl Observation {
    fn resolve(raw: &RawLine, vars: &[&str], slots: &[&str]) -> Result<Self, LogError> {
        let line = raw.line;
        let has_var = |n: &str| vars.contains(&n);
        let envelope = !has_var("state") && matches!(raw.fields.get("state"), Some(Value::Object(_)));
        let (assigned, action) = if envelope {
            for k in raw.fields.keys() {
                if k == "state" || k == "action" {
                    continue;
                }
                if k.eq_ignore_ascii_case("action") {
                    return Err(at(line, format!("unknown envelope key {k}; use \"action\" to filter by action name")));
                }
                if has_var(k) {
                    return Err(at(line, format!("spec variable {k} sits outside \"state\" in an envelope observation; move it inside \"state\"")));
                }
            }
            let Some(Value::Object(state)) = raw.fields.get("state") else { unreachable!("checked above") };
            (state.iter().collect::<Vec<_>>(), raw.fields.get("action"))
        } else {
            let action = if has_var("action") { None } else { raw.fields.get("action") };
            (raw.fields.iter().filter(|(k, _)| has_var(k) || *k != "action").collect(), action)
        };

        let mut obs = Vec::with_capacity(assigned.len());
        for (name, v) in assigned {
            let Some(var) = vars.iter().position(|n| n == name) else {
                return Err(at(line, format!("unknown variable {name}; the spec's variables are {}", vars.join(", "))));
            };
            let value = Observed::parse(v).map_err(|e| at(line, format!("variable {name}: {e}")))?;
            obs.push(VarObs { var, value, raw: v.clone() });
        }
        obs.sort_by_key(|o| o.var);

        let action = match action {
            None | Some(Value::Null) => None,
            Some(Value::String(name)) => {
                let matching: Vec<u32> = slots.iter().enumerate().filter(|(_, s)| **s == name || op_name(s) == name).map(|(k, _)| k as u32).collect();
                if matching.is_empty() {
                    let mut known: Vec<&str> = slots.iter().map(|s| op_name(s)).collect();
                    known.dedup();
                    return Err(at(line, format!("unknown action {name}; the spec's actions are {}", known.join(", "))));
                }
                Some(ActionFilter { name: name.clone(), slots: matching })
            }
            Some(other) => return Err(at(line, format!("the action must be a string, found {}", kind_of(other)))),
        };
        Ok(Self { line, vars: obs, action })
    }
}

fn kind_of(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "a Boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// A value the log gives, which matches TLA+ values as their JSON forms do. The `#set`,
/// `#tup`, `#map` and `#bigint` objects are the Informal Trace Format's, for a log that must
/// say which kind of value it means
#[derive(Debug, Clone)]
pub enum Observed {
    Int(i64),
    Bool(bool),
    /// A string: a TLA+ string or a model value of that name
    Text(String),
    /// An array: a sequence or a function on `1..n` in order, a set in any order, or, when
    /// every element is a `[key, value]` pair, a function of those pairs, as a trace writes a
    /// function whose keys an object cannot hold
    List(Vec<Observed>),
    /// `{"#tup": [...]}`: a sequence, or a function on `1..n`, in order
    Tuple(Vec<Observed>),
    /// `{"#set": [...]}`: a set, duplicates dropped
    Set(Vec<Observed>),
    /// An object: a record, or a function whose keys print as the object's keys (integers in
    /// decimal, Booleans as `TRUE` and `FALSE`, strings and model values as themselves)
    Object(Vec<(String, Observed)>),
    /// `{"#map": [[k, v], ...]}`: a function, record or sequence of these pairs, no key twice
    Map(Vec<(Observed, Observed)>),
}

impl Observed {
    /// The value JSON `v` stands for
    pub fn parse(v: &Value) -> Result<Self, String> {
        Ok(match v {
            Value::Null => return Err("null is no TLA+ value".to_string()),
            Value::Bool(b) => Self::Bool(*b),
            Value::Number(n) => Self::Int(n.as_i64().ok_or_else(|| format!("{n} is not a 64-bit integer; TLA+ values here are integers"))?),
            Value::String(s) => Self::Text(s.clone()),
            Value::Array(xs) => Self::List(xs.iter().map(Self::parse).collect::<Result<_, _>>()?),
            Value::Object(m) => match m.iter().next() {
                Some((tag, inner)) if m.len() == 1 && is_tag(tag, inner) => Self::tagged(tag, inner)?,
                // any other key, `#` or not, is a record field or a function key, as is a tag's
                // name holding what the tag does not take: `check --json` writes the function
                // `"#set" :> 1` as `{"#set": 1}`
                _ => Self::Object(m.iter().map(|(k, v)| Ok((k.clone(), Self::parse(v)?))).collect::<Result<_, String>>()?),
            },
        })
    }

    fn tagged(tag: &str, inner: &Value) -> Result<Self, String> {
        let items = |what: &str| match inner {
            Value::Array(xs) => xs.iter().map(Self::parse).collect::<Result<Vec<_>, _>>(),
            _ => Err(format!("{what} takes an array")),
        };
        Ok(match tag {
            "#set" => Self::Set(distinct(items("#set")?)),
            "#tup" => Self::Tuple(items("#tup")?),
            "#map" => {
                let malformed = || "#map takes an array of [key, value] pairs".to_string();
                let Value::Array(pairs) = inner else { return Err(malformed()) };
                let mut out: Vec<(Observed, Observed)> = Vec::with_capacity(pairs.len());
                for p in pairs {
                    let Value::Array(kv) = p else { return Err(malformed()) };
                    let [k, v] = kv.as_slice() else { return Err(malformed()) };
                    let k = Self::parse(k)?;
                    if out.iter().any(|(o, _)| o.same(&k)) {
                        return Err(format!("#map gives the key {} twice", serde_json::to_string(&kv[0]).unwrap_or_default()));
                    }
                    out.push((k, Self::parse(v)?));
                }
                Self::Map(out)
            }
            "#bigint" => match inner {
                Value::String(s) => Self::Int(s.parse().map_err(|_| format!("#bigint {s} is not a 64-bit integer"))?),
                _ => return Err("#bigint takes a string of digits".to_string()),
            },
            _ => unreachable!("only tags reach here"),
        })
    }

    /// Whether two observed values say the same thing: sets, objects and maps compare in any
    /// order
    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Text(a), Self::Text(b)) => a == b,
            (Self::List(a), Self::List(b)) | (Self::Tuple(a), Self::Tuple(b)) => a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.same(y)),
            (Self::Set(a), Self::Set(b)) => paired(a, b, |x, y| x.same(y)),
            (Self::Object(a), Self::Object(b)) => paired(a, b, |(m, x), (n, y)| m == n && x.same(y)),
            (Self::Map(a), Self::Map(b)) => paired(a, b, |(j, x), (k, y)| j.same(k) && x.same(y)),
            _ => false,
        }
    }

    /// Whether the spec's value `v` is this value
    pub fn matches(&self, v: &Val) -> bool {
        match (self, v) {
            (Self::Int(a), Val::Int(b)) => a == b,
            (Self::Bool(a), Val::Bool(b)) => a == b,
            (Self::Text(a), Val::Str(b) | Val::Model(b)) => a == b,
            (Self::List(xs) | Self::Tuple(xs), Val::Seq(ys)) => xs.len() == ys.len() && xs.iter().zip(ys).all(|(x, y)| x.matches(y)),
            (Self::List(xs), Val::Fun(kv)) => on_one_to_n(xs, kv) || as_pairs(xs).is_some_and(|ps| map_matches(&ps, kv)),
            (Self::Tuple(xs), Val::Fun(kv)) => on_one_to_n(xs, kv),
            (Self::List(xs) | Self::Set(xs), Val::Set(ys)) => covers(xs, ys),
            (Self::Object(fs), Val::Rec(gs)) => paired(fs, gs, |(m, x), (n, v)| m == n && x.matches(v)),
            (Self::Object(fs), Val::Fun(kv)) => paired(fs, kv, |(m, x), (k, v)| key_text(k).as_deref() == Some(m) && x.matches(v)),
            (Self::Object(fs), Val::Seq(ys)) => paired(fs, &indexed(ys), |(m, x), (i, v)| *m == i.to_string() && x.matches(v)),
            (Self::Map(ps), Val::Fun(kv)) => map_matches(ps, kv),
            (Self::Map(ps), Val::Rec(gs)) => paired(ps, gs, |(pk, pv), (n, v)| matches!(pk, Self::Text(t) if t == n) && pv.matches(v)),
            (Self::Map(ps), Val::Seq(ys)) => paired(ps, &indexed(ys), |(pk, pv), (i, v)| matches!(pk, Self::Int(k) if k == i) && pv.matches(v)),
            _ => false,
        }
    }
}

/// Whether the one-key object `{tag: inner}` is an Informal Trace Format tag rather than a
/// record or function: a tag's name with what that tag takes, an array, or for `#bigint` a
/// string
fn is_tag(tag: &str, inner: &Value) -> bool {
    match tag {
        "#set" | "#tup" | "#map" => inner.is_array(),
        "#bigint" => inner.is_string(),
        _ => false,
    }
}

/// Whether the observed elements `xs`, repeats allowed, are the set `ys`: every observed
/// element matches a spec element and every spec element pairs with a distinct observed one,
/// so repeats of one spec element never stand in for another. Repeats are judged by the spec's
/// elements, not by how the log writes them, so `[[1, 2], [2, 1]]` is the set `{{1, 2}}` whose
/// element both arrays match
fn covers(xs: &[Observed], ys: &[Val]) -> bool {
    xs.len() >= ys.len() && match_entries(xs, ys, |x, y| x.matches(y))
}

/// `xs` without repeats, the first of each kept
fn distinct(xs: Vec<Observed>) -> Vec<Observed> {
    let mut out: Vec<Observed> = Vec::with_capacity(xs.len());
    for x in xs {
        if !out.iter().any(|o| o.same(&x)) {
            out.push(x);
        }
    }
    out
}

/// Whether the observed entries `obs` and the spec's `spec` pair up one-to-one: as many of
/// each, with a bijection matching each spec entry to a distinct observed entry, so one
/// observed entry never stands for two
fn paired<A, B>(obs: &[A], spec: &[B], m: impl Fn(&A, &B) -> bool) -> bool {
    obs.len() == spec.len() && match_entries(obs, spec, m)
}

const UNMATCHED: usize = usize::MAX;

/// Doubly-linked index list over `0..len` preserving ascending order with `O(1)` removal
struct FreeList {
    head: usize,
    prev: Vec<usize>,
    next: Vec<usize>,
}

impl FreeList {
    fn new(len: usize) -> Self {
        let prev = (0..len).map(|i| if i == 0 { UNMATCHED } else { i - 1 }).collect();
        let next = (0..len).map(|i| if i + 1 == len { UNMATCHED } else { i + 1 }).collect();
        Self { head: if len == 0 { UNMATCHED } else { 0 }, prev, next }
    }

    fn remove(&mut self, i: usize) {
        let p = self.prev[i];
        let n = self.next[i];
        if p == UNMATCHED {
            self.head = n;
        } else {
            self.next[p] = n;
        }
        if n != UNMATCHED {
            self.prev[n] = p;
        }
        self.prev[i] = UNMATCHED;
        self.next[i] = UNMATCHED;
    }
}

/// Whether every observed entry matches some spec entry and every spec entry pairs with a
/// distinct observed entry under `m`. Evaluates edges implicitly on demand in `O(obs.len() +
/// spec.len())` heap space and `O(1)` call stack using iterative Hopcroft-Karp
fn match_entries<A, B>(obs: &[A], spec: &[B], m: impl Fn(&A, &B) -> bool) -> bool {
    let (obs_len, spec_len) = (obs.len(), spec.len());
    if spec_len == 0 {
        return obs_len == 0;
    }
    if obs_len < spec_len {
        return false;
    }
    if spec_len == 1 {
        return obs.iter().all(|a| m(a, &spec[0]));
    }

    let mut match_spec = vec![UNMATCHED; spec_len];
    let mut match_obs = vec![UNMATCHED; obs_len];
    let mut free_list = FreeList::new(obs_len);
    let mut unmatched_count = spec_len;

    // Greedy pass: pair each spec entry with the first free observed entry it matches. If a
    // spec entry matches no free observed entry and no matched observed entry either, it has
    // degree zero and we fail fast without allocating search buffers
    for spec_idx in 0..spec_len {
        let mut matched_obs = UNMATCHED;
        let mut obs_idx = free_list.head;
        while obs_idx != UNMATCHED {
            if m(&obs[obs_idx], &spec[spec_idx]) {
                matched_obs = obs_idx;
                break;
            }
            obs_idx = free_list.next[obs_idx];
        }
        if matched_obs != UNMATCHED {
            match_spec[spec_idx] = matched_obs;
            match_obs[matched_obs] = spec_idx;
            free_list.remove(matched_obs);
            unmatched_count -= 1;
        } else {
            let has_edge = (0..obs_len).any(|o| match_obs[o] != UNMATCHED && m(&obs[o], &spec[spec_idx]));
            if !has_edge {
                return false;
            }
        }
    }

    if unmatched_count > 0 {
        // Iterative Hopcroft-Karp over implicit edges: BFS builds shortest-path layers across
        // matched spec entries and an explicit-stack DFS augments a maximal vertex-disjoint
        // set of shortest augmenting paths per round
        let mut dist = vec![UNMATCHED; spec_len];
        let mut next_idx = vec![0usize; spec_len];
        let mut layer_specs = Vec::with_capacity(spec_len);
        let mut layer_starts = Vec::with_capacity(spec_len + 2);
        let mut unvisited_obs = Vec::with_capacity(obs_len);
        let mut free_snapshot = Vec::with_capacity(obs_len);
        let mut stack: Vec<(usize, usize)> = Vec::new();

        while unmatched_count > 0 {
            dist.fill(UNMATCHED);
            layer_specs.clear();
            layer_starts.clear();
            layer_starts.push(0);
            for (spec_idx, &obs_idx) in match_spec.iter().enumerate() {
                if obs_idx == UNMATCHED {
                    dist[spec_idx] = 0;
                    layer_specs.push(spec_idx);
                }
            }
            layer_starts.push(layer_specs.len());

            unvisited_obs.clear();
            for (obs_idx, &spec_idx) in match_obs.iter().enumerate() {
                if spec_idx != UNMATCHED {
                    unvisited_obs.push(obs_idx);
                }
            }

            let mut aug_dist = None;
            let mut level = 0usize;
            loop {
                let start = layer_starts[level];
                let end = layer_starts[level + 1];
                if start == end {
                    break;
                }
                // After the greedy pass no unmatched spec entry at level 0 matches a free
                // observed entry, so free endpoints can only appear at level >= 1
                if level > 0 {
                    let mut found_free = false;
                    'free_check: for &spec_idx in &layer_specs[start..end] {
                        let mut obs_idx = free_list.head;
                        while obs_idx != UNMATCHED {
                            if m(&obs[obs_idx], &spec[spec_idx]) {
                                found_free = true;
                                break 'free_check;
                            }
                            obs_idx = free_list.next[obs_idx];
                        }
                    }
                    if found_free {
                        aug_dist = Some(level);
                        break;
                    }
                }
                if unvisited_obs.is_empty() {
                    break;
                }
                for pos in start..end {
                    let spec_idx = layer_specs[pos];
                    let mut i = 0;
                    while i < unvisited_obs.len() {
                        let obs_idx = unvisited_obs[i];
                        if m(&obs[obs_idx], &spec[spec_idx]) {
                            let next_spec = match_obs[obs_idx];
                            dist[next_spec] = level + 1;
                            layer_specs.push(next_spec);
                            unvisited_obs.swap_remove(i);
                        } else {
                            i += 1;
                        }
                    }
                }
                layer_starts.push(layer_specs.len());
                level += 1;
            }

            let Some(target_level) = aug_dist else {
                return false;
            };

            free_snapshot.clear();
            let mut obs_idx = free_list.head;
            while obs_idx != UNMATCHED {
                free_snapshot.push(obs_idx);
                obs_idx = free_list.next[obs_idx];
            }
            for &spec_idx in &layer_specs {
                next_idx[spec_idx] = 0;
            }

            let before_unmatched = unmatched_count;
            let root_start = layer_starts[0];
            let root_end = layer_starts[1];
            for root_pos in root_start..root_end {
                let start_spec = layer_specs[root_pos];
                stack.clear();
                stack.push((start_spec, UNMATCHED));
                while let Some(&(spec_idx, _)) = stack.last() {
                    let cur_level = stack.len() - 1;
                    if cur_level == target_level {
                        let mut found_obs = UNMATCHED;
                        while next_idx[spec_idx] < free_snapshot.len() {
                            let cand_obs = free_snapshot[next_idx[spec_idx]];
                            next_idx[spec_idx] += 1;
                            if match_obs[cand_obs] != UNMATCHED {
                                continue;
                            }
                            if m(&obs[cand_obs], &spec[spec_idx]) {
                                found_obs = cand_obs;
                                break;
                            }
                        }
                        if found_obs != UNMATCHED {
                            stack.last_mut().expect("DFS stack is non-empty").1 = found_obs;
                            for &(s, o) in &stack {
                                match_spec[s] = o;
                                match_obs[o] = s;
                                dist[s] = UNMATCHED;
                            }
                            free_list.remove(found_obs);
                            unmatched_count -= 1;
                            stack.clear();
                            break;
                        }
                        dist[spec_idx] = UNMATCHED;
                        stack.pop();
                    } else {
                        let next_start = layer_starts[cur_level + 1];
                        let next_end = layer_starts[cur_level + 2];
                        let next_len = next_end - next_start;
                        let mut pushed = false;
                        while next_idx[spec_idx] < next_len {
                            let next_spec = layer_specs[next_start + next_idx[spec_idx]];
                            next_idx[spec_idx] += 1;
                            if dist[next_spec] != cur_level + 1 {
                                continue;
                            }
                            let edge_obs = match_spec[next_spec];
                            if m(&obs[edge_obs], &spec[spec_idx]) {
                                stack.last_mut().expect("DFS stack is non-empty").1 = edge_obs;
                                stack.push((next_spec, UNMATCHED));
                                pushed = true;
                                break;
                            }
                        }
                        if !pushed {
                            dist[spec_idx] = UNMATCHED;
                            stack.pop();
                        }
                    }
                }
            }
            if unmatched_count == before_unmatched {
                return false;
            }
        }
    }

    // When `obs.len() == spec.len()`, every observed entry is now matched so `free_list` is
    // empty. When `obs.len() > spec.len()` (as in `covers`), verify each extra observed entry
    // still matches at least one spec entry
    let mut obs_idx = free_list.head;
    while obs_idx != UNMATCHED {
        if !spec.iter().any(|b| m(&obs[obs_idx], b)) {
            return false;
        }
        obs_idx = free_list.next[obs_idx];
    }
    true
}

/// The elements of a sequence with their positions from 1
fn indexed(ys: &[Val]) -> Vec<(i64, &Val)> {
    ys.iter().enumerate().map(|(i, y)| (i as i64 + 1, y)).collect()
}

/// Whether `kv` is a function on exactly `1..n` whose value at `i + 1` is `xs[i]`
fn on_one_to_n(xs: &[Observed], kv: &[(Val, Val)]) -> bool {
    kv.len() == xs.len()
        && kv.iter().all(|(k, v)| match k {
            Val::Int(i) if (1..=xs.len() as i64).contains(i) => xs[*i as usize - 1].matches(v),
            _ => false,
        })
}

/// An array as `[key, value]` pairs, when every element is one. Repeated observed keys are
/// allowed here because distinct TLA+ keys such as `"a"` and model value `a` share a JSON
/// form when written by `Val::to_json`; `paired` still matches them one-to-one against the
/// spec's distinct keys
fn as_pairs(xs: &[Observed]) -> Option<Vec<(&Observed, &Observed)>> {
    let mut out = Vec::with_capacity(xs.len());
    for x in xs {
        let Observed::List(kv) = x else { return None };
        let [k, v] = kv.as_slice() else { return None };
        out.push((k, v));
    }
    Some(out)
}

/// Whether the function `kv` pairs one-to-one with the observed pairs `ps`
fn map_matches<K: Borrow<Observed>, V: Borrow<Observed>>(ps: &[(K, V)], kv: &[(Val, Val)]) -> bool {
    paired(ps, kv, |(pk, pv), (k, v)| pk.borrow().matches(k) && pv.borrow().matches(v))
}

/// A function key as an object key prints it, as `Val::to_json` writes one
fn key_text(k: &Val) -> Option<String> {
    match k {
        Val::Int(i) => Some(i.to_string()),
        Val::Bool(b) => Some(if *b { "TRUE" } else { "FALSE" }.to_string()),
        Val::Str(s) | Val::Model(s) => Some(s.to_string()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const VARS: &[&str] = &["x", "msgs", "state"];
    const SLOTS: &[&str] = &["Send(p1,0)", "Send(p2,0)", "Recv"];

    fn obs(v: Value) -> Observed {
        Observed::parse(&v).expect("the value parses")
    }

    #[test]
    fn values_match_their_json_forms() {
        let fun = Val::Fun(vec![(Val::Model("k1"), Val::Int(1)), (Val::Model("k2"), Val::Model("NoVal"))]);
        // every decoded value matches the JSON the trace writes for it
        let all = [
            Val::Int(-3),
            Val::Bool(true),
            Val::Str("a"),
            Val::Model("m"),
            Val::Seq(vec![Val::Int(1), Val::Int(2)]),
            Val::Set(vec![Val::Int(2), Val::Int(1)]),
            Val::Rec(vec![("a", Val::Int(1)), ("b", Val::Bool(false))]),
            fun.clone(),
            Val::Fun(vec![(Val::Int(1), Val::Str("x"))]),
        ];
        for v in &all {
            assert!(obs(v.to_json()).matches(v), "{v:?}");
        }
        assert!(obs(json!({"k1": 1, "k2": "NoVal"})).matches(&fun));
        assert!(!obs(json!({"k1": 1, "k2": "v1"})).matches(&fun));
        assert!(!obs(json!({"k1": 1})).matches(&fun));
        // a set is any order and ignores duplicates; a sequence keeps its order
        let set = Val::Set(vec![Val::Int(1), Val::Int(2)]);
        assert!(obs(json!([2, 1, 2])).matches(&set));
        assert!(!obs(json!([1])).matches(&set));
        let seq = Val::Seq(vec![Val::Int(1), Val::Int(2)]);
        assert!(!obs(json!([2, 1])).matches(&seq));
        // the ITF tags pin the kind
        assert!(!obs(json!({"#set": [1, 2]})).matches(&seq));
        assert!(obs(json!({"#set": [2, 1]})).matches(&set));
        assert!(!obs(json!({"#tup": [1, 2]})).matches(&set));
        assert!(obs(json!({"#map": [[{"#tup": [1, 2]}, true]]})).matches(&Val::Fun(vec![(seq.clone(), Val::Bool(true))])));
        assert!(obs(json!({"#bigint": "-7"})).matches(&Val::Int(-7)));
        assert!(Observed::parse(&json!(1.5)).is_err());
        assert!(Observed::parse(&json!({"#map": [[1, 2], [1, 3]]})).is_err());

        // a function whose keys an object cannot hold is written as an array of pairs, and a
        // `#` key that is no tag is a key
        let tuple_keys = Val::Fun(vec![(seq.clone(), Val::Int(3))]);
        let hash_key = Val::Fun(vec![(Val::Str("#owner"), Val::Int(1))]);
        for v in [&tuple_keys, &hash_key] {
            assert!(obs(v.to_json()).matches(v), "{v:?} as {}", v.to_json());
        }

        // one observed entry never stands for two keys that print alike
        let twins = Val::Fun(vec![(Val::Model("a"), Val::Int(0)), (Val::Str("a"), Val::Int(0))]);
        assert!(!obs(json!({"a": 0, "b": 0})).matches(&twins));
        assert!(!obs(json!({"#map": [["a", 0], ["b", 0]]})).matches(&twins));

        // equal nested sets, objects and maps are one element whatever their order
        let nested = Val::Set(vec![Val::Set(vec![Val::Int(1), Val::Int(2)])]);
        assert!(obs(json!({"#set": [{"#set": [1, 2]}, {"#set": [2, 1]}]})).matches(&nested));
        let recs = Val::Set(vec![Val::Rec(vec![("a", Val::Int(1)), ("b", Val::Int(2))])]);
        assert!(obs(json!([{"a": 1, "b": 2}, {"b": 2, "a": 1}])).matches(&recs));
    }

    #[test]
    fn a_tag_holding_what_it_does_not_take_is_a_function_key() {
        // `check --json` writes `"#set" :> 123` as `{"#set": 123}`
        let fun = Val::Fun(vec![(Val::Str("#set"), Val::Int(123))]);
        assert!(obs(json!({"#set": 123})).matches(&fun));
        assert!(obs(json!({"#bigint": 7})).matches(&Val::Fun(vec![(Val::Str("#bigint"), Val::Int(7))])));
        assert!(obs(json!({"#tup": {"a": 1}})).matches(&Val::Fun(vec![(Val::Str("#tup"), Val::Rec(vec![("a", Val::Int(1))]))])));
        // with an array it is still the Informal Trace Format's set
        assert!(obs(json!({"#set": [1, 2]})).matches(&Val::Set(vec![Val::Int(2), Val::Int(1)])));
        assert!(!obs(json!({"#set": [1, 2]})).matches(&Val::Fun(vec![(Val::Str("#set"), Val::Seq(vec![Val::Int(1), Val::Int(2)]))])));
    }

    #[test]
    fn repeats_in_a_set_are_judged_by_the_spec_elements() {
        let one = Val::Set(vec![Val::Set(vec![Val::Int(1), Val::Int(2)])]);
        // both arrays are the set {1, 2}
        assert!(obs(json!([[1, 2], [2, 1]])).matches(&one));
        assert!(obs(json!({"#set": [[1, 2], [2, 1]]})).matches(&one));
        assert!(obs(json!([[1, 2]])).matches(&one));
        // every element of each must match one of the other
        assert!(!obs(json!([[1, 2], [1, 3]])).matches(&one));
        let two = Val::Set(vec![Val::Set(vec![Val::Int(1), Val::Int(2)]), Val::Set(vec![Val::Int(3)])]);
        assert!(!obs(json!([[1, 2], [2, 1]])).matches(&two));
        assert!(obs(json!([[3], [2, 1], [1, 2]])).matches(&two));
    }

    #[test]
    fn lines_resolve_against_the_spec_names() {
        let raw = RawLog::parse("{\"x\": 1, \"action\": \"Send\"}\n\n{\"state\": {\"x\": 2}}\n{\"msgs\": [], \"action\": \"Recv\"}\n").expect("parses");
        // with a variable named `state`, an envelope is a flat line
        let flat = raw.resolve(VARS, SLOTS).expect("resolves");
        assert_eq!(flat.steps[1].vars[0].var, 2);
        let vars = &["x", "msgs"];
        let log = raw.resolve(vars, SLOTS).expect("resolves");
        assert_eq!(log.steps.len(), 3);
        assert_eq!(log.steps[0].line, 1);
        assert_eq!(log.steps[0].action.as_ref().map(|a| a.slots.clone()), Some(vec![0, 1]));
        assert_eq!(log.steps[1].line, 3);
        assert_eq!(log.steps[1].vars[0].var, 0);
        assert_eq!(log.steps[2].action.as_ref().map(|a| a.slots.clone()), Some(vec![2]));

        let bad = RawLog::parse("{\"x\": 1}\n{\"y\": 2}\n").expect("parses").resolve(vars, SLOTS).expect_err("y is unknown");
        assert_eq!(bad.line, Some(2));
        assert!(bad.message.contains("unknown variable y"), "{bad}");
        let bad = RawLog::parse("{\"x\": 1, \"action\": \"Nope\"}").expect("parses").resolve(vars, SLOTS).expect_err("Nope is unknown");
        assert!(bad.message.contains("Send, Recv"), "{bad}");
        let call = RawLog::parse("{\"action\": \"Send(p2,0)\"}").expect("parses").resolve(vars, SLOTS).expect("a call names its slot");
        assert_eq!(call.steps[0].action.as_ref().map(|a| a.slots.clone()), Some(vec![1]));

        assert_eq!(RawLog::parse("{\"x\": 1}\n[1]\n").expect_err("not an object").line, Some(2));
        assert_eq!(RawLog::parse("{\"x\": 1}\n\n{\"x\": \n").expect_err("malformed").line, Some(3));
        assert_eq!(RawLog::parse("\n\n").expect_err("empty").line, None);
    }

    #[test]
    fn json_array_logs_parse_compact_and_multiline() {
        let vars = &["x", "msgs"];
        let compact = RawLog::parse(r#"[{"x": 1, "action": "Send"}, {"state": {"x": 2}, "action": "Recv"}]"#)
            .expect("compact array parses");
        let log = compact.resolve(vars, SLOTS).expect("resolves");
        assert_eq!(log.steps.len(), 2);
        assert_eq!(log.steps[0].line, 1);
        assert_eq!(log.steps[0].vars[0].var, 0);
        assert_eq!(log.steps[0].action.as_ref().map(|a| a.slots.clone()), Some(vec![0, 1]));
        assert_eq!(log.steps[1].line, 2);
        assert_eq!(log.steps[1].vars[0].var, 0);
        assert_eq!(log.steps[1].action.as_ref().map(|a| a.slots.clone()), Some(vec![2]));

        let pretty = RawLog::parse(
            "  [\n  {\n    \"x\": 0\n  },\n  {\n    \"x\": 1,\n    \"msgs\": []\n  }\n]\n",
        )
        .expect("multiline array parses");
        let log = pretty.resolve(vars, SLOTS).expect("resolves");
        assert_eq!(log.steps.len(), 2);
        assert_eq!(log.steps[0].line, 1);
        assert_eq!(log.steps[1].line, 2);
        assert_eq!(log.steps[1].vars.len(), 2);

        // empty array, non-object element, and malformed array all report clear errors
        assert_eq!(RawLog::parse("[]").expect_err("empty array").line, None);
        assert_eq!(RawLog::parse("  [  \n ] ").expect_err("empty whitespace array").line, None);
        let non_obj = RawLog::parse(r#"[{"x": 1}, 42]"#).expect_err("non-object element");
        assert_eq!(non_obj.line, Some(2));
        assert!(non_obj.message.contains("expected a JSON object, found a number"), "{non_obj}");
        let bad_syntax = RawLog::parse("[\n  {\"x\": 1},\n  {\"x\": }\n]").expect_err("malformed array");
        assert_eq!(bad_syntax.line, Some(3));
        assert!(bad_syntax.message.contains("malformed JSON"), "{bad_syntax}");
    }

    #[test]
    fn envelope_ignores_extra_metadata_while_flat_rejects_unknown_keys() {
        let vars = &["x", "msgs"];
        // envelope allows timestamps, trace IDs, step numbers, and null action
        let raw = RawLog::parse(
            r#"[
                {"state": {"x": 1}, "timestamp": "2026-01-01T00:00:00Z", "trace_id": "abc", "action": null},
                {"state": {"x": 2, "msgs": []}, "action": "Send", "step": 1}
            ]"#,
        )
        .expect("parses");
        let log = raw.resolve(vars, SLOTS).expect("envelope metadata ignored");
        assert_eq!(log.steps.len(), 2);
        assert!(log.steps[0].action.is_none());
        assert!(log.steps[0].vars[0].value.matches(&Val::Int(1)));
        assert_eq!(log.steps[1].action.as_ref().map(|a| a.name.as_str()), Some("Send"));
        assert!(log.steps[1].vars[0].value.matches(&Val::Int(2)));

        // top-level spec variable or mistyped `Action` on an envelope is rejected
        let misplaced = RawLog::parse(r#"{"state": {"x": 1}, "x": 999}"#)
            .expect("parses")
            .resolve(vars, SLOTS)
            .expect_err("spec variable outside state is rejected");
        assert!(misplaced.message.contains("outside \"state\""), "{misplaced}");
        let bad_action_case = RawLog::parse(r#"{"state": {"x": 1}, "Action": "Send"}"#)
            .expect("parses")
            .resolve(vars, SLOTS)
            .expect_err("mistyped Action is rejected");
        assert!(bad_action_case.message.contains("use \"action\""), "{bad_action_case}");

        // unknown variable inside envelope's `state` is still rejected
        let bad_env = RawLog::parse(r#"{"state": {"y": 1}, "timestamp": 123}"#)
            .expect("parses")
            .resolve(vars, SLOTS)
            .expect_err("y is unknown inside state");
        assert!(bad_env.message.contains("unknown variable y"), "{bad_env}");

        // non-object `state` when spec has no variable `state` is rejected as flat
        let bad_state = RawLog::parse(r#"{"state": 1, "x": 2}"#)
            .expect("parses")
            .resolve(vars, SLOTS)
            .expect_err("non-object state is not an envelope");
        assert!(bad_state.message.contains("unknown variable state"), "{bad_state}");

        // flat observation rejects extra non-spec keys (catches typos)
        let bad_flat = RawLog::parse(r#"{"x": 1, "timestamp": 123}"#)
            .expect("parses")
            .resolve(vars, SLOTS)
            .expect_err("flat rejects unknown keys");
        assert!(bad_flat.message.contains("unknown variable timestamp"), "{bad_flat}");

        // flat observation accepts `"action": null` when spec has no variable named `action`
        let null_act = RawLog::parse(r#"{"x": 1, "action": null}"#)
            .expect("parses")
            .resolve(vars, SLOTS)
            .expect("null action is ignored");
        assert!(null_act.steps[0].action.is_none());

        // when spec has a variable named `action`, `"action": null` is still rejected as a variable value
        let vars_with_action = &["x", "action"];
        let err = RawLog::parse(r#"{"x": 1, "action": null}"#)
            .expect("parses")
            .resolve(vars_with_action, SLOTS)
            .expect_err("null is not a TLA+ value for variable action");
        assert!(err.message.contains("variable action: null is no TLA+ value"), "{err}");
    }

    #[test]
    fn paired_requires_one_to_one_bijection_for_maps_and_functions() {
        let set12 = Val::Set(vec![Val::Int(1), Val::Int(2)]);
        let spec = Val::Fun(vec![
            (Val::Seq(vec![Val::Model("a"), set12.clone()]), Val::Int(0)),
            (Val::Seq(vec![Val::Str("a"), set12.clone()]), Val::Int(0)),
            (Val::Seq(vec![Val::Str("b"), set12]), Val::Int(0)),
        ]);
        // 1 `"a"` entry and 2 `"b"` entries (distinct under `Observed::same` because `[1, 2]` != `[2, 1]`)
        let bad_map = obs(json!({"#map": [[["a", [1, 2]], 0], [["b", [1, 2]], 0], [["b", [2, 1]], 0]]}));
        assert!(!bad_map.matches(&spec));
        let bad_list = obs(json!([[["a", [1, 2]], 0], [["b", [1, 2]], 0], [["b", [2, 1]], 0]]));
        assert!(!bad_list.matches(&spec));
        // 2 `"a"` entries and 1 `"b"` entry admit a one-to-one bijection
        let good_map = obs(json!({"#map": [[["a", [1, 2]], 0], [["a", [2, 1]], 0], [["b", [1, 2]], 0]]}));
        assert!(good_map.matches(&spec));

        // Mismatched multiplicities in a plain array of `[key, value]` pairs
        let flat_spec = Val::Fun(vec![
            (Val::Model("a"), Val::Int(0)),
            (Val::Str("a"), Val::Int(0)),
            (Val::Str("b"), Val::Int(0)),
        ]);
        assert!(!obs(json!([["a", 0], ["b", 0], ["b", 0]])).matches(&flat_spec));
        assert!(obs(json!([["a", 0], ["a", 0], ["b", 0]])).matches(&flat_spec));

        // Augmenting path required: `{1, 2}` matches `[1, 2]` and `[2, 1]`, while `<<1, 2>>` matches only `[1, 2]`
        let aug_spec = Val::Fun(vec![
            (Val::Set(vec![Val::Int(1), Val::Int(2)]), Val::Int(0)),
            (Val::Seq(vec![Val::Int(1), Val::Int(2)]), Val::Int(0)),
        ]);
        assert!(obs(json!({"#map": [[[1, 2], 0], [[2, 1], 0]]})).matches(&aug_spec));
        assert!(!obs(json!([[[2, 1], 0], [[2, 1], 0]])).matches(&aug_spec));
    }

    #[test]
    fn mixed_key_function_round_trips_through_to_json() {
        let mixed = Val::Fun(vec![
            (Val::Str("a"), Val::Int(15)),
            (Val::Int(-16), Val::Int(-15)),
            (Val::Model("a"), Val::Int(-9)),
        ]);
        assert!(obs(mixed.to_json()).matches(&mixed));
        assert!(obs(json!([["a", -9], [-16, -15], ["a", 15]])).matches(&mixed));
        assert!(!obs(json!([["a", 15], [-16, -15], ["a", 15]])).matches(&mixed));

        // Distinct keys sharing both JSON key and value
        let twins = Val::Fun(vec![(Val::Model("a"), Val::Int(0)), (Val::Str("a"), Val::Int(0))]);
        assert!(obs(twins.to_json()).matches(&twins));

        // Distinct compound keys sharing a JSON form (`{1, 2}` and `<<1, 2>>`)
        let compound = Val::Fun(vec![
            (Val::Set(vec![Val::Int(1), Val::Int(2)]), Val::Int(1)),
            (Val::Seq(vec![Val::Int(1), Val::Int(2)]), Val::Int(2)),
        ]);
        assert!(obs(compound.to_json()).matches(&compound));
    }

    #[test]
    fn tagged_map_still_rejects_duplicate_keys() {
        assert!(Observed::parse(&json!({"#map": [["a", 15], [-16, -15], ["a", -9]]})).is_err());
        assert!(Observed::parse(&json!({"#map": [[1, 2], [1, 3]]})).is_err());
        assert!(Observed::parse(&json!({"#map": [[{"#set": [1, 2]}, 1], [{"#set": [2, 1]}, 2]]})).is_err());
    }

    #[test]
    fn set_matching_requires_distinct_observed_elements_for_spec_elements() {
        let twins = Val::Set(vec![Val::Model("a"), Val::Str("a")]);
        assert!(!obs(json!(["a", "b"])).matches(&twins));
        assert!(!obs(json!(["a"])).matches(&twins));
        assert!(obs(json!(["a", "a"])).matches(&twins));
        assert!(obs(twins.to_json()).matches(&twins));

        // Repeating `"b"` cannot supply the missing second `"a"`
        let three = Val::Set(vec![Val::Model("a"), Val::Str("a"), Val::Str("b")]);
        assert!(!obs(json!(["a", "b", "b"])).matches(&three));
        assert!(obs(json!(["a", "a", "b"])).matches(&three));
        assert!(obs(json!(["a", "a", "b", "b"])).matches(&three));

        // Same mismatched multiplicity via `#set` with two orderings of `{1, 2}`
        let set12 = Val::Set(vec![Val::Int(1), Val::Int(2)]);
        let nested = Val::Set(vec![
            Val::Seq(vec![Val::Model("a"), set12.clone()]),
            Val::Seq(vec![Val::Str("a"), set12.clone()]),
            Val::Seq(vec![Val::Str("b"), set12]),
        ]);
        assert!(!obs(json!({"#set": [["a", [1, 2]], ["b", [1, 2]], ["b", [2, 1]]]})).matches(&nested));
        assert!(obs(json!({"#set": [["a", [1, 2]], ["a", [2, 1]], ["b", [1, 2]]]})).matches(&nested));

        // Augmenting path in a set: `{1, 2}` matches `[1, 2]` or `[2, 1]`, `<<1, 2>>` matches only `[1, 2]`
        let set_and_seq = Val::Set(vec![
            Val::Set(vec![Val::Int(1), Val::Int(2)]),
            Val::Seq(vec![Val::Int(1), Val::Int(2)]),
        ]);
        assert!(obs(json!([[1, 2], [2, 1]])).matches(&set_and_seq));
        assert!(obs(json!([[1, 2], [2, 1], [2, 1]])).matches(&set_and_seq));
        assert!(!obs(json!([[2, 1], [2, 1]])).matches(&set_and_seq));
    }

    #[test]
    fn paired_bipartite_handles_long_augmenting_chains_without_blowup() {
        use std::cell::Cell;

        let n = 20usize;
        let indices: Vec<usize> = (0..n).collect();

        // Dense Hall violation (19 spec entries compete for 18 obs entries while the last spec
        // entry matches 2 obs entries): every vertex has degree >= 1, yet no bijection exists.
        let calls = Cell::new(0usize);
        let ok = paired(&indices, &indices, |&obs_i, &spec_j| {
            calls.set(calls.get() + 1);
            if spec_j < n - 1 { obs_i < n - 2 } else { obs_i >= n - 2 }
        });
        assert!(!ok);
        assert!(calls.get() <= n * n, "calls = {}", calls.get());

        // Length-n augmenting chain: spec j < n-1 greedily claims obs j, forcing spec n-1
        // (which matches only obs 0) to shift every earlier match by one.
        let calls = Cell::new(0usize);
        let ok = paired(&indices, &indices, |&obs_i, &spec_j| {
            calls.set(calls.get() + 1);
            if spec_j < n - 1 { obs_i == spec_j || obs_i == spec_j + 1 } else { obs_i == 0 }
        });
        assert!(ok);
        assert!(calls.get() <= n * n, "calls = {}", calls.get());
    }

    #[test]
    fn match_entries_rejects_large_disjoint_collections_without_dense_matrix() {
        use std::cell::Cell;

        let n = 20_000usize;
        let obs_entries: Vec<usize> = (0..n).collect();
        let spec_entries: Vec<usize> = (n..2 * n).collect();

        // Completely disjoint 20k x 20k collection fails fast on the first spec entry in O(n)
        // calls and O(n) memory rather than allocating a 400 MB adjacency matrix
        let calls = Cell::new(0usize);
        let ok = paired(&obs_entries, &spec_entries, |&a, &b| {
            calls.set(calls.get() + 1);
            a == b
        });
        assert!(!ok);
        assert_eq!(calls.get(), n);

        // Disjoint `covers`-shaped call (`obs.len() > spec.len()`) also exits on spec[0]
        let wider_obs: Vec<usize> = (2 * n..2 * n + 25_000).collect();
        let calls = Cell::new(0usize);
        let ok = match_entries(&wider_obs, &spec_entries, |&a, &b| {
            calls.set(calls.get() + 1);
            a == b
        });
        assert!(!ok);
        assert_eq!(calls.get(), wider_obs.len());

        // One early match followed by a disjoint spec entry still fails fast in O(n) calls
        let calls = Cell::new(0usize);
        let ok = paired(&obs_entries, &obs_entries, |&obs_i, &spec_j| {
            calls.set(calls.get() + 1);
            obs_i == 0 && spec_j == 0
        });
        assert!(!ok);
        assert_eq!(calls.get(), n + 1);

        // Large 1-to-1 identity bijection succeeds in O(n) calls via the greedy pass
        let calls = Cell::new(0usize);
        let ok = paired(&obs_entries, &obs_entries, |&a, &b| {
            calls.set(calls.get() + 1);
            a == b
        });
        assert!(ok);
        assert_eq!(calls.get(), n);
    }

    #[test]
    fn paired_handles_deep_augmenting_chain_on_small_stack() {
        // Recursive DFS overflows a 512 KiB stack around ~12k entries; iterative Hopcroft-Karp
        // uses O(1) call stack even on a 15k-entry augmenting chain
        let handle = std::thread::Builder::new()
            .name("deep-augmenting-chain".to_string())
            .stack_size(512 * 1024)
            .spawn(|| {
                let n = 15_000usize;
                let indices: Vec<usize> = (0..n).collect();

                // Valid length-n augmenting chain: spec j < n-1 greedily claims obs j, so spec n-1
                // (matching only obs 0) must shift all n-1 earlier pairs down by one
                let ok = paired(&indices, &indices, |&obs_i, &spec_j| {
                    if spec_j < n - 1 { obs_i == spec_j || obs_i == spec_j + 1 } else { obs_i == 0 }
                });
                assert!(ok);

                // Broken tail: spec n-2 cannot reach obs n-1, so no bijection exists even though
                // every spec vertex has degree >= 1 and BFS traverses the full n-vertex chain
                let bad = paired(&indices, &indices, |&obs_i, &spec_j| {
                    if spec_j < n - 2 {
                        obs_i == spec_j || obs_i == spec_j + 1
                    } else if spec_j == n - 2 {
                        obs_i == spec_j
                    } else {
                        obs_i == 0
                    }
                });
                assert!(!bad);
            })
            .expect("spawn 512 KiB stack thread");
        handle.join().expect("augmenting chain completes without stack overflow");
    }

    #[test]
    fn match_entries_matches_brute_force_oracle_on_all_small_graphs() {
        // Brute-force oracle: checks that every obs has some matching spec and there exists an
        // injective assignment of each spec entry to a distinct matching obs entry
        fn oracle(obs_len: usize, spec_len: usize, bits: u32) -> bool {
            let edge = |o: usize, s: usize| -> bool { ((bits >> (s * obs_len + o)) & 1) != 0 };
            if spec_len == 0 {
                return obs_len == 0;
            }
            if obs_len < spec_len {
                return false;
            }
            if !(0..obs_len).all(|o| (0..spec_len).any(|s| edge(o, s))) {
                return false;
            }
            fn search(s: usize, obs_len: usize, spec_len: usize, used: u32, edge: &impl Fn(usize, usize) -> bool) -> bool {
                if s == spec_len {
                    return true;
                }
                for o in 0..obs_len {
                    if (used & (1 << o)) == 0 && edge(o, s) && search(s + 1, obs_len, spec_len, used | (1 << o), edge) {
                        return true;
                    }
                }
                false
            }
            search(0, obs_len, spec_len, 0, &edge)
        }

        let obs_buf = [0usize, 1, 2, 3];
        let spec_buf = [0usize, 1, 2, 3];
        let mut checked = 0usize;
        for obs_len in 0..=4 {
            for spec_len in 0..=4 {
                let total = 1u32 << (obs_len * spec_len);
                let obs_slice = &obs_buf[..obs_len];
                let spec_slice = &spec_buf[..spec_len];
                for bits in 0..total {
                    let expected = oracle(obs_len, spec_len, bits);
                    let got = match_entries(obs_slice, spec_slice, |&o, &s| ((bits >> (s * obs_len + o)) & 1) != 0);
                    assert_eq!(got, expected, "match_entries mismatch for {obs_len}x{spec_len} bits={bits:#x}");
                    let expected_paired = obs_len == spec_len && expected;
                    let got_paired = paired(obs_slice, spec_slice, |&o, &s| ((bits >> (s * obs_len + o)) & 1) != 0);
                    assert_eq!(got_paired, expected_paired, "paired mismatch for {obs_len}x{spec_len} bits={bits:#x}");
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 74_963);

        // Multi-round Hopcroft-Karp: greedy pairs s0..s3 with o0..o3, leaving s4 and s5 unmatched
        // and o4, o5 free. In the first round (distance 2), s4 augments via s2->o1->s1->o4,
        // blocking s5's distance-2 path through s1; the next round (distance 3) traverses the
        // flipped edge s2<->o1 along s5->o0==s0->o1==s2->o3==s3->o5
        let obs_idx: Vec<usize> = (0..6).collect();
        let spec_idx: Vec<usize> = (0..6).collect();
        let edges: [&[usize]; 6] = [&[0, 1], &[1, 4], &[2, 1, 3], &[3, 5], &[2], &[0]];
        assert!(paired(&obs_idx, &spec_idx, |&o, &s| edges[s].contains(&o)));

        // Removing s3->o5 breaks the second round while leaving the first round's path intact
        let broken_edges: [&[usize]; 6] = [&[0, 1], &[1, 4], &[2, 1, 3], &[3], &[2], &[0]];
        assert!(!paired(&obs_idx, &spec_idx, |&o, &s| broken_edges[s].contains(&o)));

        // `match_entries` with extra observed entries (`obs.len() > spec.len()`, as in `covers`)
        // still checks every unmatched observed entry after Hopcroft-Karp augmentation succeeds
        let wide_obs: Vec<usize> = (0..7).collect();
        let covered_edges: [&[usize]; 6] = [&[0, 1, 6], &[1, 4], &[2, 1, 3], &[3, 5], &[2], &[0]];
        assert!(match_entries(&wide_obs, &spec_idx, |&o, &s| covered_edges[s].contains(&o)));
        assert!(!match_entries(&wide_obs, &spec_idx, |&o, &s| edges[s].contains(&o)));
    }
}
