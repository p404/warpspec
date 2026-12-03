//! Adaptive re-layout end to end: a check that overflows its encoding runs again with a
//! wider one and reports what TLC reports, a violation TLC reports first still wins, and
//! sequences past two words, Append at a full carrier (issue #26) included, keep TLC's
//! counts and traces on every CPU backend

#[path = "support/harness.rs"]
mod harness;

use std::process::Output;

use serde_json::Value;

use harness::{counts, json, run, stdout};

fn check(spec: &str, extra: &[&str]) -> (Output, Value) {
    let mut args = vec!["check", spec, "--cpu", "--json"];
    args.extend_from_slice(extra);
    let out = run(&args);
    let v = json(&out);
    (out, v)
}

fn trace_of(v: &Value, var: &str) -> Vec<Value> {
    v["trace"]
        .as_array()
        .unwrap_or_else(|| panic!("a trace: {v}"))
        .iter()
        .map(|s| s["vars"][var].clone())
        .collect()
}

#[test]
fn a_narrow_integer_widens_to_tlcs_counts() {
    let spec = "cli/tests/specs/WidenCount.tla";
    let (out, v) = check(spec, &[]);
    assert_eq!(out.status.code(), Some(0), "{v}");
    // TLC: 101 states generated, 101 distinct, depth 101
    assert_eq!(counts(&v), (101, 101, 101), "{v}");
    let steps = v["auto_widen"]["steps"].as_array().expect("widening steps");
    assert_eq!(steps.len(), 1, "{v}");
    assert_eq!(steps[0]["cause"]["kind"], "int", "{v}");
    assert_eq!(steps[0]["cause"]["at"], "x", "{v}");
    assert_eq!(steps[0]["from"]["int_bits"], 5, "{v}");
    assert_eq!(steps[0]["to"]["int_bits"], 10, "{v}");
    assert_eq!(v["auto_widen"]["room"]["int_bits"], 10, "{v}");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("widening --int-bits 5 to 10"), "{err}");

    // the same check without widening stops at the overflow, naming what overflowed
    let (out, v) = check(spec, &["--no-auto-widen"]);
    assert_eq!(out.status.code(), Some(75), "{v}");
    assert_eq!(v["error"]["kind"], "encoding_overflow", "{v}");
    assert_eq!(v["error"]["cause"]["kind"], "int", "{v}");
    assert_eq!(v["error"]["cause"]["at"], "x", "{v}");
    assert_eq!(v["auto_widen"], Value::Null, "{v}");

    // a checkpoint holds one layout's states, so a checkpointed check never widens
    let dir = harness::target().join("widen-checkpoint");
    let _ = std::fs::remove_dir_all(&dir);
    let (out, v) = check(spec, &["--checkpoint", dir.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(75), "{v}");
    assert!(
        v["auto_widen"]["refused"]
            .as_str()
            .is_some_and(|r| r.contains("--checkpoint")),
        "{v}"
    );
}

#[test]
fn a_wider_run_finds_the_violation_past_an_overflow() {
    // x = 40 overflows in the first level; TLC breaks Inv at x = 2 in the second
    let (out, v) = check("cli/tests/specs/WidenPast.tla", &[]);
    assert_eq!(out.status.code(), Some(12), "{v}");
    assert_eq!(v["violation"]["property"], "Inv", "{v}");
    assert_eq!(trace_of(&v, "x"), [0, 1, 2], "{v}");
    assert_eq!(
        v["auto_widen"]["steps"].as_array().map(Vec::len),
        Some(1),
        "{v}"
    );
}

#[test]
fn a_violation_in_the_overflows_level_outranks_it() {
    // x = 100 overflows and x = 1 breaks Inv in the same level: TLC reports the violation,
    // which no wider run is needed to find, on one thread or many
    for threads in ["1", "8"] {
        let (out, v) = check(
            "cli/tests/specs/WidenSameLevel.tla",
            &["--threads", threads],
        );
        assert_eq!(out.status.code(), Some(12), "{threads} threads: {v}");
        assert_eq!(v["violation"]["property"], "Inv", "{v}");
        assert_eq!(trace_of(&v, "x"), [0, 1], "{v}");
        assert_eq!(v["auto_widen"], Value::Null, "{v}");
    }
}

#[test]
fn append_at_a_full_carrier_keeps_the_tail_successor() {
    // issue #26: twelve 10-bit elements fill 124 of a u128's bits, and Tail(Append(s, x))
    // passes through thirteen; TLC breaks Safe in the 13th state
    for backend in ["jit", "c", "rustc"] {
        let (out, v) = check(
            "cli/tests/specs/SeqAppendTail.tla",
            &["--cpu-backend", backend],
        );
        assert_eq!(out.status.code(), Some(12), "{backend}: {v}");
        assert_eq!(v["violation"]["property"], "Safe", "{backend}: {v}");
        let trace = trace_of(&v, "s");
        assert_eq!(trace.len(), 13, "{backend}: {v}");
        assert_eq!(trace[12], Value::from(vec![1023; 12]), "{backend}: {v}");
    }
}

#[test]
fn sequences_past_two_words_keep_tlcs_counts() {
    // twenty 10-bit elements take four words; TLC: 2999 generated, 2402 distinct, depth 6
    for backend in ["jit", "c", "rustc"] {
        let out = run(&[
            "check",
            "specs/regress/TraceWideSeq.tla",
            "specs/regress/TraceWideSeqAll.cfg",
            "--cpu",
            "--json",
            "--cpu-backend",
            backend,
        ]);
        let v = json(&out);
        assert_eq!(out.status.code(), Some(0), "{backend}: {v}");
        assert_eq!(counts(&v), (2402, 2999, 6), "{backend}: {v}");
    }
    // and its counterexample prints as TLC's does
    let text = stdout(&run(&["check", "specs/regress/TraceWideSeq.tla", "--cpu"]));
    assert!(text.contains("Invariant Bad is violated"), "{text}");
    assert!(
        text.contains("/\\ s = <<200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 850, 900, 950>>"),
        "{text}"
    );
}
