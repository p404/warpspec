//! `SYMMETRY` canonicalization when permuting states compares values of incomparable types:
//! TLC stops with exit 75 (`FcnRcdValue`/`ModelValue`/`BoolValue`/`SetEnumValue.compareTo`),
//! so neither the tier-0 interpreter nor any compiled CPU backend (`auto`, `jit`, `rustc`,
//! `--compact`, `--spill`) may silently compare packed encodings and exit 0. Different-size
//! functions compare cardinality before domain keys in TLC (`FcnRcdValue.compareTo`), so the
//! different-size function orbit passes with TLC's counts on tier 0 and `auto`, while direct
//! compiled runs conservatively refuse its mixed-key map layout.

use std::path::Path;

use serde_json::Value;

use crate::harness::{json, tier0};
use crate::support::{Tlc, arg, assert_report, write_spec};

/// Equal-sized functions with incomparable domain keys (`FALSE` vs `0`) under `SYMMETRY`.
/// TLC 2.20 exits 75: `Attempted to compare integer 0 with non-integer: FALSE`.
const FUN_EQ_LEN: &str = "---- MODULE SymFunEqLen ----
EXTENDS Integers, TLC
CONSTANTS p1, p2
VARIABLE x
Sym == Permutations({p1, p2})
F1 == (FALSE :> 1)
F2 == (0 :> 1)
Init == x = (p1 :> F1) @@ (p2 :> F2)
Next == x' \\in {(p1 :> F1) @@ (p2 :> F2), (p1 :> F2) @@ (p2 :> F1)}
====
";

const CFG_P2: &str = "INIT Init
NEXT Next
SYMMETRY Sym
CHECK_DEADLOCK FALSE
CONSTANTS
  p1 = p1
  p2 = p2
";

/// Differently-typed model values (`a_1` vs `b_1`) swapped across `SYMMETRY` slots (`Ty::Enum`).
/// TLC 2.20 exits 75: `Attempted to compare the differently-typed model values b_1 and a_1`.
const TYPED_MODEL_PAIR: &str = "---- MODULE SymTypedModelPair ----
EXTENDS TLC
CONSTANTS p1, p2, a_1, b_1
VARIABLE x
Sym == Permutations({p1, p2})
Init == x = (p1 :> a_1) @@ (p2 :> b_1)
Next == x' = (p1 :> b_1) @@ (p2 :> a_1)
====
";

const CFG_P2_AB: &str = "INIT Init
NEXT Next
SYMMETRY Sym
CHECK_DEADLOCK FALSE
CONSTANTS
  p1 = p1
  p2 = p2
  a_1 = a_1
  b_1 = b_1
";

/// Equal-sized sets holding incomparable elements (`{0}` vs `{FALSE}`) under `SYMMETRY`
/// (`Lay::Set`). TLC 2.20 exits 75: `Attempted to compare boolean FALSE with non-boolean: 0`.
const SET_EQ_LEN: &str = "---- MODULE SymSetEqLen ----
EXTENDS Integers, TLC
CONSTANTS p1, p2
VARIABLE x
Sym == Permutations({p1, p2})
Init == x = (p1 :> {0}) @@ (p2 :> {FALSE})
Next == x' = (p1 :> {FALSE}) @@ (p2 :> {0})
====
";

/// Single set whose tuples have comparable orbits individually (`<<p1, a_1>>` vs `<<p2, a_1>>`),
/// yet permuting `p1 <-> p2` compares `<<p1, a_1>>` against `<<p1, b_1>>` across orbits.
/// TLC 2.20 exits 75: `Attempted to compare the differently-typed model values b_1 and a_1`.
const SET_CROSS_ORBIT: &str = "---- MODULE SymSetCrossOrbit ----
EXTENDS TLC
CONSTANTS p1, p2, a_1, b_1
VARIABLE x
Sym == Permutations({p1, p2})
Init == x = {<<p1, a_1>>, <<p2, b_1>>}
Next == x' = {<<p1, b_1>>, <<p2, a_1>>}
====
";

/// Fixed-domain function mixing typed model keys (`a_1`, `a_2`) with an integer key (`0`).
/// TLC 2.20 exits 75 while building/normalizing the initial state.
const MIXED_FUN_DOM: &str = "---- MODULE SymMixedFunDom ----
EXTENDS Integers, TLC
CONSTANTS a_1, a_2
VARIABLE x
Sym == Permutations({a_1, a_2})
Init == x = (a_1 :> 1) @@ (a_2 :> 2) @@ (0 :> 3)
Next == UNCHANGED x
====
";

const CFG_A2: &str = "INIT Init
NEXT Next
SYMMETRY Sym
CHECK_DEADLOCK FALSE
CONSTANTS
  a_1 = a_1
  a_2 = a_2
";

/// Scalar non-transitive cycle (`u < FALSE < b_1 < u`) where TLC stops comparing `b_1` and
/// `FALSE`. TLC 2.20 exits 75.
const SCALAR_CYCLE: &str = "---- MODULE SymScalarCycleInit ----
EXTENDS TLC
CONSTANTS p1, p2, p3, u, b_1
VARIABLE x
Sym == Permutations({p1, p2, p3})
Init == x \\in {
    (p1 :> u) @@ (p2 :> FALSE) @@ (p3 :> b_1),
    (p1 :> FALSE) @@ (p2 :> b_1) @@ (p3 :> u),
    (p1 :> b_1) @@ (p2 :> u) @@ (p3 :> FALSE)
}
Next == UNCHANGED x
====
";

const CFG_SCALAR_CYCLE: &str = "INIT Init
NEXT Next
SYMMETRY Sym
CHECK_DEADLOCK FALSE
CONSTANTS
  p1 = p1
  p2 = p2
  p3 = p3
  u = u
  b_1 = b_1
";

/// Interned (`Ty::Dyn`) sequence containing a function over `SYMMETRY` slots with differently
/// typed model values (`a_1` vs `b_1`). TLC 2.20 exits 75.
const DYN_INCOMPARABLE: &str = "---- MODULE SymDynTrue ----
EXTENDS Integers, Sequences, TLC
CONSTANTS p1, p2, a_1, b_1
VARIABLE q
Sym == Permutations({p1, p2})
Init == q = <<>>
Next ==
    /\\ Len(q) < 1
    /\\ q' = Append(q, [f |-> (p1 :> a_1) @@ (p2 :> b_1), pad |-> [i \\in 1..20 |-> i]])
====
";

/// Different-size functions (`|F1| = 1`, `|F2| = |F3| = 2`): TLC's `FcnRcdValue.compareTo`
/// orders `F1` before `F2` and `F3` by cardinality without comparing `FALSE` against `0`/`-1`,
/// and `F2` vs `F3` compares integers only. TLC 2.20 exits 0 with 1 distinct, 4 generated,
/// depth 1.
const FUN_DIFF_LEN: &str = "---- MODULE SymFunCycleInit ----
EXTENDS Integers, TLC
CONSTANTS p1, p2, p3
VARIABLE x
Sym == Permutations({p1, p2, p3})
F1 == (FALSE :> 1)
F2 == (0 :> 1) @@ (1 :> 1)
F3 == (-1 :> 1) @@ (2 :> 1)
Init == x \\in {
    (p1 :> F1) @@ (p2 :> F2) @@ (p3 :> F3),
    (p1 :> F2) @@ (p2 :> F3) @@ (p3 :> F1),
    (p1 :> F3) @@ (p2 :> F1) @@ (p3 :> F2)
}
Next == UNCHANGED x
====
";

const CFG_P3: &str = "INIT Init
NEXT Next
SYMMETRY Sym
CHECK_DEADLOCK FALSE
CONSTANTS
  p1 = p1
  p2 = p2
  p3 = p3
";

/// Comparable passing controls: integers, same-type model values, and uniform records.
const CTRL_INT: &str = "---- MODULE SymCtrlInt ----
EXTENDS Integers, TLC
CONSTANTS p1, p2, p3
VARIABLE x
Sym == Permutations({p1, p2, p3})
Init == x = (p1 :> 1) @@ (p2 :> 2) @@ (p3 :> 3)
Next == x' \\in {
    (p1 :> 1) @@ (p2 :> 2) @@ (p3 :> 3),
    (p1 :> 2) @@ (p2 :> 3) @@ (p3 :> 1),
    (p1 :> 3) @@ (p2 :> 1) @@ (p3 :> 2)
}
====
";

const CTRL_MODEL: &str = "---- MODULE SymCtrlModel ----
EXTENDS TLC
CONSTANTS p1, p2, p3, a_1, a_2, a_3
VARIABLE x
Sym == Permutations({p1, p2, p3})
Init == x = (p1 :> a_1) @@ (p2 :> a_2) @@ (p3 :> a_3)
Next == x' \\in {
    (p1 :> a_1) @@ (p2 :> a_2) @@ (p3 :> a_3),
    (p1 :> a_2) @@ (p2 :> a_3) @@ (p3 :> a_1),
    (p1 :> a_3) @@ (p2 :> a_1) @@ (p3 :> a_2)
}
====
";

const CFG_CTRL_MODEL: &str = "INIT Init
NEXT Next
SYMMETRY Sym
CHECK_DEADLOCK FALSE
CONSTANTS
  p1 = p1
  p2 = p2
  p3 = p3
  a_1 = a_1
  a_2 = a_2
  a_3 = a_3
";

const CTRL_REC: &str = "---- MODULE SymCtrlRec ----
EXTENDS Integers, TLC
CONSTANTS p1, p2
VARIABLE x
Sym == Permutations({p1, p2})
Init == x = (p1 :> [a |-> 1, b |-> p2]) @@ (p2 :> [a |-> 2, b |-> p1])
Next == x' = (p1 :> [a |-> 2, b |-> p2]) @@ (p2 :> [a |-> 1, b |-> p1])
====
";

#[derive(Clone, Copy, Debug)]
enum Mode {
    InterpT1,
    InterpT4,
    AutoCold,
    AutoPromoted,
    Jit,
    JitCompact,
    JitSpill,
    Rustc,
    AutoWarm,
}

impl Mode {
    const ALL: [Mode; 9] = [
        Mode::InterpT1,
        Mode::InterpT4,
        Mode::AutoCold,
        Mode::AutoPromoted,
        Mode::Jit,
        Mode::JitCompact,
        Mode::JitSpill,
        Mode::Rustc,
        Mode::AutoWarm,
    ];
}

fn run_mode(
    spec: &Path,
    cfg: &Path,
    cache: &Path,
    spill: &Path,
    mode: Mode,
) -> (Option<i32>, Value) {
    if matches!(mode, Mode::JitSpill) {
        let _ = std::fs::remove_dir_all(spill);
    }
    let mut args = vec![
        "check".to_string(),
        arg(spec).to_string(),
        arg(cfg).to_string(),
        "--cpu".to_string(),
        "--json".to_string(),
    ];
    let mut env: Vec<(&str, &str)> = Vec::new();
    match mode {
        Mode::InterpT1 => {
            args.extend(
                ["--cpu-backend", "interp", "--threads", "1", "--no-cache"].map(String::from),
            );
        }
        Mode::InterpT4 => {
            args.extend(
                ["--cpu-backend", "interp", "--threads", "4", "--no-cache"].map(String::from),
            );
        }
        Mode::AutoCold => {
            args.extend(["--cpu-backend", "auto", "--no-cache"].map(String::from));
        }
        Mode::AutoPromoted => {
            args.extend(["--cpu-backend", "auto", "--no-cache"].map(String::from));
            env.push(("WARPSPEC_TIER0_MAX_STATES", "0"));
        }
        Mode::Jit => {
            args.extend(["--cpu-backend", "jit"].map(String::from));
        }
        Mode::JitCompact => {
            args.extend(["--cpu-backend", "jit", "--compact", "1024"].map(String::from));
        }
        Mode::JitSpill => {
            args.extend(
                [
                    "--cpu-backend",
                    "jit",
                    "--compact",
                    "1024",
                    "--spill",
                    arg(spill),
                    "--spill-ram",
                    "0",
                ]
                .map(String::from),
            );
        }
        Mode::Rustc => {
            args.extend(["--cpu-backend", "rustc"].map(String::from));
        }
        Mode::AutoWarm => {
            args.extend(["--cpu-backend", "auto"].map(String::from));
        }
    }
    let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let mut cmd = tier0(&arg_refs);
    cmd.env("WARPSPEC_CACHE_DIR", cache);
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("run warpspec");
    (out.status.code(), json(&out))
}

#[test]
fn symmetry_incomparable_values_are_refused_across_all_backends() {
    let dir = tempfile::tempdir().expect("temp dir");
    let cases = [
        ("SymFunEqLen", FUN_EQ_LEN, CFG_P2),
        ("SymTypedModelPair", TYPED_MODEL_PAIR, CFG_P2_AB),
        ("SymSetEqLen", SET_EQ_LEN, CFG_P2),
        ("SymSetCrossOrbit", SET_CROSS_ORBIT, CFG_P2_AB),
        ("SymScalarCycleInit", SCALAR_CYCLE, CFG_SCALAR_CYCLE),
        ("SymDynTrue", DYN_INCOMPARABLE, CFG_P2_AB),
    ];
    for (name, tla, cfg) in cases {
        let (spec, conf) = write_spec(dir.path(), name, tla, cfg);
        let cache = dir.path().join(format!("cache-{name}"));
        let spill = dir.path().join(format!("spill-{name}"));
        std::fs::create_dir_all(&cache).expect("cache dir");
        for mode in Mode::ALL {
            let (code, v) = run_mode(&spec, &conf, &cache, &spill, mode);
            assert_report(&format!("{name} on {mode:?}"), code, v, &Tlc::Refused);
        }
    }

    // Fixed-domain function mixing typed model keys with an integer key: tier 0 and `auto`
    // raise TLC's exit-75 init evaluation error, and direct compiled runs refuse the layout.
    let name = "SymMixedFunDom";
    let (spec, conf) = write_spec(dir.path(), name, MIXED_FUN_DOM, CFG_A2);
    let cache = dir.path().join(format!("cache-{name}"));
    let spill = dir.path().join(format!("spill-{name}"));
    std::fs::create_dir_all(&cache).expect("cache dir");
    for mode in Mode::ALL {
        let (code, v) = run_mode(&spec, &conf, &cache, &spill, mode);
        let want = match mode {
            Mode::InterpT1
            | Mode::InterpT4
            | Mode::AutoCold
            | Mode::AutoPromoted
            | Mode::AutoWarm => Tlc::InitEvaluation,
            Mode::Jit | Mode::JitCompact | Mode::JitSpill | Mode::Rustc => Tlc::Refused,
        };
        assert_report(&format!("{name} on {mode:?}"), code, v, &want);
    }
}

#[test]
fn symmetry_different_size_functions_and_comparable_controls_match_tlc() {
    let dir = tempfile::tempdir().expect("temp dir");

    // Different-size function orbit: tier 0 and `auto` (cold, promoted, warm) match TLC
    // (exit 0, 1 distinct, 4 generated, depth 1); direct compiled backends conservatively
    // refuse the mixed-key map layout rather than silently comparing packed encodings.
    {
        let name = "SymFunCycleInit";
        let (spec, conf) = write_spec(dir.path(), name, FUN_DIFF_LEN, CFG_P3);
        let cache = dir.path().join(format!("cache-{name}"));
        let spill = dir.path().join(format!("spill-{name}"));
        std::fs::create_dir_all(&cache).expect("cache dir");
        for mode in Mode::ALL {
            let (code, v) = run_mode(&spec, &conf, &cache, &spill, mode);
            let want = match mode {
                Mode::InterpT1
                | Mode::InterpT4
                | Mode::AutoCold
                | Mode::AutoPromoted
                | Mode::AutoWarm => Tlc::Passed((1, 4, 1)),
                Mode::Jit | Mode::JitCompact | Mode::JitSpill | Mode::Rustc => Tlc::Refused,
            };
            assert_report(&format!("{name} on {mode:?}"), code, v, &want);
        }
    }

    // Comparable controls compile and pass with TLC's counts on every backend and storage mode.
    let controls = [
        ("SymCtrlInt", CTRL_INT, CFG_P3, (1, 4, 1)),
        ("SymCtrlModel", CTRL_MODEL, CFG_CTRL_MODEL, (1, 4, 1)),
        ("SymCtrlRec", CTRL_REC, CFG_P2, (1, 2, 1)),
    ];
    for (name, tla, cfg, counts) in controls {
        let (spec, conf) = write_spec(dir.path(), name, tla, cfg);
        let cache = dir.path().join(format!("cache-{name}"));
        let spill = dir.path().join(format!("spill-{name}"));
        std::fs::create_dir_all(&cache).expect("cache dir");
        for mode in Mode::ALL {
            let (code, v) = run_mode(&spec, &conf, &cache, &spill, mode);
            assert_report(
                &format!("{name} on {mode:?}"),
                code,
                v,
                &Tlc::Passed(counts),
            );
        }
    }
}
