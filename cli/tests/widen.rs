//! Adaptive re-layout end to end: a check that overflows its encoding runs again with a
//! wider one and reports what TLC reports, a violation TLC reports first still wins, and
//! sequences past two words, Append at a full carrier (issue #26) included, keep TLC's
//! counts and traces on every CPU backend; widening runs depth first and on Metal too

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
    // on one thread or many, and without widening so does the narrow run
    for threads in ["1", "8"] {
        let spec = "cli/tests/specs/WidenSameLevel.tla";
        let (out, v) = check(spec, &["--threads", threads]);
        assert_eq!(out.status.code(), Some(12), "{threads} threads: {v}");
        assert_eq!(v["violation"]["property"], "Inv", "{v}");
        assert_eq!(trace_of(&v, "x"), [0, 1], "{v}");
        // the overflowing successor might have failed an invariant TLC checks first, which
        // one wider run settles
        let steps = v["auto_widen"]["steps"].as_array().expect("widening steps");
        assert_eq!(steps.len(), 1, "{v}");
        assert_eq!(steps[0]["cause"]["kind"], "same_level", "{v}");

        let (out, v) = check(spec, &["--threads", threads, "--no-auto-widen"]);
        assert_eq!(out.status.code(), Some(12), "{threads} threads: {v}");
        assert_eq!(v["violation"]["property"], "Inv", "{v}");
        assert_eq!(v["auto_widen"], Value::Null, "{v}");
    }
}

#[test]
fn an_overflow_beside_a_violation_does_not_hide_one_tlc_reports_first() {
    // x = 100 overflows beside x = 1, which breaks B; wider, x = 100 breaks A, which TLC
    // reports as it comes first in the cfg
    let spec = "cli/tests/specs/WidenFirstInCfg.tla";
    let (out, v) = check(spec, &[]);
    assert_eq!(out.status.code(), Some(12), "{v}");
    assert_eq!(v["violation"]["property"], "A", "{v}");
    assert_eq!(trace_of(&v, "x"), [0, 100], "{v}");

    // --continue, past a violation, does not widen, as a wider search of a spec with no bound
    // may not end: it reports B and the overflow it skipped, and says how to search past it
    let (out, v) = check(spec, &["--continue"]);
    assert_eq!(out.status.code(), Some(12), "{v}");
    let kinds: Vec<&str> = v["violations"]
        .as_array()
        .expect("violations")
        .iter()
        .map(|f| {
            f["name"]
                .as_str()
                .unwrap_or_else(|| f["kind"].as_str().unwrap_or(""))
        })
        .collect();
    assert!(kinds.contains(&"B"), "{v}");
    assert!(
        v["auto_widen"]["refused"]
            .as_str()
            .is_some_and(|r| r.contains("--continue")),
        "{v}"
    );
    // with the room given, it finds both, as TLC -continue does
    let (_, v) = check(spec, &["--continue", "--int-bits", "10"]);
    let names: Vec<&str> = v["violations"]
        .as_array()
        .expect("violations")
        .iter()
        .filter_map(|f| f["name"].as_str())
        .collect();
    assert_eq!(names, ["A", "B"], "{v}");
    assert_eq!(v["stats"]["distinct"], 5, "{v}");
}

#[test]
fn a_layout_too_wide_to_generate_falls_back_to_one_flag() {
    // --no-trace names no site, so the first widening moves both flags, which makes s too
    // wide to pack; the sequences alone then widen, and the check passes with TLC's 14 states
    let (out, v) = check("cli/tests/specs/WidenTooWide.tla", &["--no-trace"]);
    assert_eq!(out.status.code(), Some(0), "{v}");
    assert_eq!(v["stats"]["distinct"], 14, "{v}");
    let steps = v["auto_widen"]["steps"].as_array().expect("widening steps");
    assert_eq!(steps.len(), 1, "{v}");
    assert_eq!(steps[0]["to"]["int_bits"], 5, "{v}");
    assert_eq!(steps[0]["to"]["seq_words"], 4, "{v}");
}

#[test]
fn append_at_a_full_carrier_keeps_the_tail_successor() {
    // issue #26: twelve 10-bit elements fill 124 of a u128's bits, and Tail(Append(s, x))
    // passes through thirteen; TLC breaks Safe in the 13th state
    let spec = "cli/tests/specs/SeqAppendTail.tla";
    for backend in ["jit", "rustc"] {
        let (out, v) = check(spec, &["--cpu-backend", backend]);
        assert_eq!(out.status.code(), Some(12), "{backend}: {v}");
        assert_eq!(v["violation"]["property"], "Safe", "{backend}: {v}");
        let trace = trace_of(&v, "s");
        assert_eq!(trace.len(), 13, "{backend}: {v}");
        assert_eq!(trace[12], Value::from(vec![1023; 12]), "{backend}: {v}");
    }
    // its CONSTRAINT prunes states TLC still checks, which the C model library skips
    let (out, v) = check(spec, &["--cpu-backend", "c"]);
    assert_eq!(out.status.code(), Some(1), "{v}");
    assert_eq!(v["error"]["kind"], "build", "{v}");
}

#[test]
fn a_trimmed_concatenation_grows_past_its_operands_carriers() {
    // TLC breaks Safe in the second state, after Tail(s \o <<1023>>) passes through 19
    // elements
    for backend in ["jit", "c", "rustc"] {
        let (out, v) = check(
            "cli/tests/specs/SeqConcatTail.tla",
            &["--cpu-backend", backend],
        );
        assert_eq!(out.status.code(), Some(12), "{backend}: {v}");
        assert_eq!(v["violation"]["property"], "Safe", "{backend}: {v}");
        assert_eq!(trace_of(&v, "s").len(), 2, "{backend}: {v}");
    }
}

#[test]
fn a_trim_past_the_widest_carrier_stops_rather_than_prunes() {
    // pruning the 102-element Append under the CONSTRAINT would lose the state TLC breaks
    // Safe in, a false pass; the run stops, naming the limit, without a futile widening
    let (out, v) = check("cli/tests/specs/SeqLimit.tla", &[]);
    assert_eq!(out.status.code(), Some(75), "{v}");
    assert_eq!(v["error"]["cause"]["kind"], "limit", "{v}");
    assert!(
        v["auto_widen"]["refused"]
            .as_str()
            .is_some_and(|r| r.contains("16 words")),
        "{v}"
    );
    assert!(
        v["auto_widen"]["steps"]
            .as_array()
            .is_some_and(Vec::is_empty),
        "{v}"
    );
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

#[test]
fn a_dfid_overflow_before_a_violation_widens_and_one_after_does_not() {
    // depth first, Next reaches x = 100 before x = 1: an overflow there may fail an
    // invariant TLC checks first, so the check widens and reports A, as TLC -dfid does
    for backend in ["jit", "rustc"] {
        let extra = ["--dfid", "10", "--cpu-backend", backend];
        let (out, v) = check("cli/tests/specs/WidenFirstInCfg.tla", &extra);
        assert_eq!(out.status.code(), Some(12), "{backend}: {v}");
        assert_eq!(v["violation"]["property"], "A", "{backend}: {v}");
        assert_eq!(trace_of(&v, "x"), [0, 100], "{backend}: {v}");
        let steps = v["auto_widen"]["steps"].as_array().expect("widening steps");
        assert_eq!(steps[0]["cause"]["kind"], "same_level", "{backend}: {v}");

        let (out, v) = check("cli/tests/specs/WidenSameLevel.tla", &extra);
        assert_eq!(out.status.code(), Some(12), "{backend}: {v}");
        assert_eq!(v["violation"]["property"], "Inv", "{backend}: {v}");
        assert_eq!(trace_of(&v, "x"), [0, 1], "{backend}: {v}");
        assert_eq!(
            v["auto_widen"]["steps"].as_array().map(Vec::len),
            Some(1),
            "{backend}: {v}"
        );

        // x = 1 fails before Next reaches the overflow, so it is reported from the narrow run
        let (out, v) = check("cli/tests/specs/WidenDfidAfter.tla", &extra);
        assert_eq!(out.status.code(), Some(12), "{backend}: {v}");
        assert_eq!(v["violation"]["property"], "Inv", "{backend}: {v}");
        assert_eq!(trace_of(&v, "x"), [0, 1], "{backend}: {v}");
        assert_eq!(v["auto_widen"]["steps"], Value::Null, "{backend}: {v}");
    }

    // a lone overflow widens past it to TLC's counts, depth first as breadth first
    let (out, v) = check("cli/tests/specs/WidenCount.tla", &["--dfid", "200"]);
    assert_eq!(out.status.code(), Some(0), "{v}");
    assert_eq!(v["stats"]["distinct"], 101, "{v}");
    assert_eq!(v["auto_widen"]["steps"][0]["cause"]["kind"], "int", "{v}");
}

/// Widening on Metal, whose stop names each failure of the level it stopped in as the CPU
/// runner's does; the GPU names no overflow's site, so a lone overflow widens both flags
#[cfg(all(target_os = "macos", feature = "metal"))]
mod metal {
    use super::*;

    fn gpu(spec: &str) -> (Output, Value) {
        let out = run(&["check", spec, "--gpu", "--json"]);
        let v = json(&out);
        assert_eq!(v["backend"], "metal", "{v}");
        (out, v)
    }

    #[test]
    fn a_narrow_integer_widens_on_metal() {
        let (out, v) = gpu("cli/tests/specs/WidenCount.tla");
        assert_eq!(out.status.code(), Some(0), "{v}");
        assert_eq!(counts(&v), (101, 101, 101), "{v}");
        let steps = v["auto_widen"]["steps"].as_array().expect("widening steps");
        assert_eq!(steps.len(), 1, "{v}");
        assert_eq!(steps[0]["cause"]["kind"], "unknown", "{v}");
        assert_eq!(steps[0]["to"]["int_bits"], 10, "{v}");

        let (out, v) = gpu("cli/tests/specs/WidenPast.tla");
        assert_eq!(out.status.code(), Some(12), "{v}");
        assert_eq!(v["violation"]["property"], "Inv", "{v}");
        assert_eq!(trace_of(&v, "x"), [0, 1, 2], "{v}");
    }

    #[test]
    fn a_same_level_overflow_settles_on_metal() {
        let (out, v) = gpu("cli/tests/specs/WidenSameLevel.tla");
        assert_eq!(out.status.code(), Some(12), "{v}");
        assert_eq!(v["violation"]["property"], "Inv", "{v}");
        assert_eq!(trace_of(&v, "x"), [0, 1], "{v}");
        let steps = v["auto_widen"]["steps"].as_array().expect("widening steps");
        assert_eq!(steps.len(), 1, "{v}");
        assert_eq!(steps[0]["cause"]["kind"], "same_level", "{v}");

        // wider, x = 100 fails A, which comes first in the cfg, as TLC reports
        let (out, v) = gpu("cli/tests/specs/WidenFirstInCfg.tla");
        assert_eq!(out.status.code(), Some(12), "{v}");
        assert_eq!(v["violation"]["property"], "A", "{v}");
        assert_eq!(trace_of(&v, "x"), [0, 100], "{v}");
    }
}
