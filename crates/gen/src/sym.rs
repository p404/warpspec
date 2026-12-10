//! SYMMETRY: the cfg's permutations of model values, closed into the group they generate
//! as TLC does (`tlc2/value/impl/MVPerms.java`, `permutationSubgroup`), and lowered per
//! group element to masked shifts and table lookups over the packed layout. `fingerprint`
//! hashes the least of a state and its images, which is constant on each orbit, so the
//! distinct states found are the orbits TLC's least-value representative finds, whatever
//! order either side compares in
//!
//! Permutations of disjoint sets of model values (`Permutations(A) \cup Permutations(B)`)
//! generate the direct product of their groups. When the images show that no factor moves a
//! bit another factor moves or reads (no variable holds values of both sets, say), the least
//! image under the product is each factor's least image in its own bits, so `canon` finds it
//! factor by factor, `|A|! + |B|!` images in place of `|A|! * |B|!`, with the same result to
//! the bit. Any coupling, down to one field whose position one set picks and whose value the
//! other remaps, keeps the whole group's images

use crate::cv::{CV, R, Sym, Univ};
use crate::stage::TlcOrder;
use crate::ty::{Edge, KeySeg, Lay, Layout, Pos, Ty, clog2};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;

/// A permutation of model values; points it fixes are left out
pub type Perm = BTreeMap<String, String>;

/// Above this many group elements the per-state cost (one map per element) is too high
const MAX_GROUP: usize = 40320;

/// The adjacent transpositions of `vals`, which generate every permutation of it
pub fn generators(vals: &[CV]) -> R<Vec<Perm>> {
    let names: Vec<String> = vals
        .iter()
        .map(|v| match v {
            CV::Model(m) => Ok(m.clone()),
            v => Err(format!("SYMMETRY permutes model values only, not {v}")),
        })
        .collect::<R<_>>()?;
    Ok(names
        .windows(2)
        .map(|w| Perm::from([(w[0].clone(), w[1].clone()), (w[1].clone(), w[0].clone())]))
        .collect())
}

/// A permutation given as a constant function from model values to model values
pub fn from_fun(f: &CV) -> R<Perm> {
    let g = f
        .graph()
        .ok_or_else(|| format!("SYMMETRY: {f} is not a function"))?;
    // TLC takes a member that merges or leaves its domain as given, and then finds orbits
    // that are not ones, so only a bijection of the domain onto itself is taken
    let domain: BTreeSet<&CV> = g.iter().map(|(k, _)| k).collect();
    let image: BTreeSet<&CV> = g.iter().map(|(_, v)| v).collect();
    if domain != image || domain.len() != g.len() {
        return Err(format!("SYMMETRY: {f} is not a permutation of its domain"));
    }
    let mut p = Perm::new();
    for (k, v) in g {
        match (k, v) {
            (CV::Model(a), CV::Model(b)) if a != b => {
                p.insert(a, b);
            }
            (CV::Model(_), CV::Model(_)) => {}
            (k, v) => {
                return Err(format!(
                    "SYMMETRY: {k} :> {v} does not map a model value to one"
                ));
            }
        }
    }
    Ok(p)
}

/// `a` after `b`: x -> a(b(x))
fn compose(a: &Perm, b: &Perm) -> Perm {
    let keys: BTreeSet<&String> = a.keys().chain(b.keys()).collect();
    let mut out = Perm::new();
    for k in keys {
        let mid = b.get(k).unwrap_or(k);
        let img = a.get(mid).unwrap_or(mid);
        if img != k {
            out.insert(k.clone(), img.clone());
        }
    }
    out
}

/// The group the generators generate, without the identity
pub fn group(gens: &[Perm]) -> R<Vec<Perm>> {
    let gens: Vec<&Perm> = gens.iter().filter(|p| !p.is_empty()).collect();
    let mut seen: BTreeSet<Perm> = gens.iter().map(|p| (*p).clone()).collect();
    let mut out: Vec<Perm> = seen.iter().cloned().collect();
    let mut frontier = out.clone();
    while !frontier.is_empty() {
        let mut next = Vec::new();
        for p in &frontier {
            for g in &gens {
                let q = compose(g, p);
                if !q.is_empty() && seen.insert(q.clone()) {
                    if seen.len() > MAX_GROUP {
                        return Err(format!("SYMMETRY group has over {MAX_GROUP} elements"));
                    }
                    next.push(q);
                }
            }
        }
        out.extend(next.iter().cloned());
        frontier = next;
    }
    Ok(out)
}

/// `c` with every model value renamed by `p`
pub fn apply(c: &CV, p: &Perm) -> CV {
    match c {
        CV::Model(m) => CV::Model(p.get(m).unwrap_or(m).clone()),
        CV::Tup(xs) => CV::Tup(xs.iter().map(|x| apply(x, p)).collect()),
        CV::Rec(fs) => CV::rec(fs.iter().map(|(n, x)| (n.clone(), apply(x, p))).collect()),
        CV::Fun(kv) => CV::fun(kv.iter().map(|(k, v)| (apply(k, p), apply(v, p))).collect()),
        CV::Set(xs) => CV::set(xs.iter().map(|x| apply(x, p)).collect()),
        CV::Sym(s) => CV::Sym(Box::new(apply_sym(s, p))),
        CV::Bool(_) | CV::Int(_) | CV::Str(_) => c.clone(),
    }
}

/// A described set with every model value in its parameters renamed by `p`, so that
/// `SUBSET {a}` and `[{a} -> BOOLEAN]` move with `a` the way their elements would
fn apply_sym(s: &Sym, p: &Perm) -> Sym {
    match s {
        Sym::Nat | Sym::Int | Sym::Str | Sym::Any | Sym::Interval(..) => s.clone(),
        Sym::Seq(x) => Sym::Seq(apply(x, p)),
        Sym::FuncSet(d, r) => Sym::FuncSet(apply(d, p), apply(r, p)),
        Sym::Subset(x) => Sym::Subset(apply(x, p)),
        Sym::RecSet(fs) => Sym::RecSet(fs.iter().map(|(n, x)| (n.clone(), apply(x, p))).collect()),
        Sym::Product(xs) => Sym::Product(xs.iter().map(|x| apply(x, p)).collect()),
        Sym::Cup(xs) => Sym::Cup(xs.iter().map(|x| apply(x, p)).collect()),
        Sym::Unlisted(x) => Sym::Unlisted(apply(x, p)),
        Sym::Diff(a, b) => Sym::Diff(apply(a, p), apply(b, p)),
        Sym::Perms(b) => Sym::Perms(apply(b, p)),
    }
}

/// `t` without where its bounds came from: that changes what crossing a bound means, not how
/// a value is stored, so two leaves that differ only in it can trade bits
fn encoding(t: &Ty) -> Ty {
    match t {
        Ty::Dyn => Ty::Dyn,
        Ty::Int { lo, hi, .. } => Ty::Int {
            lo: *lo,
            hi: *hi,
            lo_e: Edge::Encoding,
            hi_e: Edge::Encoding,
        },
        Ty::Rec(fs) => Ty::Rec(fs.iter().map(|(n, t)| (n.clone(), encoding(t))).collect()),
        Ty::Var { shapes, fields } => Ty::Var {
            shapes: shapes.clone(),
            fields: fields
                .iter()
                .map(|(n, t)| (n.clone(), encoding(t)))
                .collect(),
        },
        Ty::Fun(kv) => Ty::Fun(kv.iter().map(|(k, t)| (k.clone(), encoding(t))).collect()),
        Ty::Seq { elem, cap, .. } => Ty::Seq {
            elem: Box::new(encoding(elem)),
            cap: *cap,
            cap_c: false,
        },
        Ty::Map { keys, val } => Ty::Map {
            keys: keys.clone(),
            val: Box::new(encoding(val)),
        },
        Ty::Bool | Ty::Enum(_) | Ty::Set(_) | Ty::Sparse { .. } => t.clone(),
    }
}

/// Where each element of `u` goes under `p`, by index
fn remap(u: &Univ, p: &Perm, path: &str) -> R<Vec<usize>> {
    u.list
        .iter()
        .map(|x| {
            let y = apply(x, p);
            u.idx.get(&y).copied().ok_or_else(|| {
                crate::stage::want(u, &y);
                format!(
                    "{path}: holds {x} but not its symmetric image {y}, so SYMMETRY does not apply"
                )
            })
        })
        .collect()
}

fn is_id(m: &[usize]) -> bool {
    m.iter().enumerate().all(|(i, j)| i == *j)
}

/// A test on the source state that a remapped field is present: the code at (word, bit,
/// width) is one of the bits of `mask`. A sequence position past the length and a field
/// a variant record's shape lacks are packed as zero bits, which must stay zero in the
/// image rather than be remapped as if they held the code 0
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Cond {
    w: usize,
    off: u32,
    width: u32,
    mask: u64,
}

/// The bits of a packed value, lowest first: one field, or one per word the value crosses
/// when it is part of a sequence wider than a word (`Lay::Wide`). A value of at most 64 bits
/// crosses at most one word boundary, so it has at most two
#[derive(Clone, Debug)]
struct Span {
    parts: Vec<Pos>,
}

impl Span {
    fn one(p: Pos) -> Span {
        Span { parts: vec![p] }
    }

    fn width(&self) -> u32 {
        self.parts.iter().map(|p| p.width).sum()
    }

    /// The part holding the low bits
    fn lo(&self) -> Pos {
        self.parts[0]
    }

    /// The part holding the high bits of a field that crosses a word boundary
    fn hi(&self) -> Option<Pos> {
        self.parts.get(1).copied()
    }

    /// The field holding the `width` bits at `off`, which must not cross a word boundary
    fn piece(&self, off: u32, width: u32, path: &str) -> R<Pos> {
        match sub(self, off, width).parts[..] {
            [p] => Ok(p),
            _ => Err(format!(
                "{path}: SYMMETRY tests a field that crosses the word boundary of a sequence wider than a word, which is not supported"
            )),
        }
    }
}

/// A field read from the source state, remapped through a table, and written to the image,
/// when every one of `conds` holds: the table's value shifted right by `dshr`, so a value
/// split across two destination fields is written as two lookups
struct Look {
    src: Span,
    dst: Pos,
    dshr: u32,
    tab: u32,
    conds: Vec<Cond>,
}

/// The image of one group element over the packed layout: bit runs copied by a shift, which
/// merge into one masked shift per (source word, destination word, distance), and fields
/// remapped through tables
struct Emit<'a> {
    p: &'a Perm,
    /// (destination word, source word, distance) -> the source bits moved that far
    shifts: BTreeMap<(usize, usize, i32), u64>,
    looks: Vec<Look>,
    /// handles into the interned arena, permuted there (`tab` unused)
    dyns: Vec<Look>,
    /// remap tables, flat, shared across fields and elements by contents
    tables: &'a mut HashMap<Vec<u64>, u32>,
    flat: &'a mut Vec<u64>,
    /// the sparse sets whose slots the image must sort again: (member count, slots), each in
    /// the image
    sorts: Vec<(Pos, Vec<Pos>)>,
}

/// The `width` bits at `off` within the field at `p`
fn at(p: &Pos, off: u32, width: u32) -> Pos {
    Pos {
        id: p.id,
        w: p.w,
        off: p.off + off,
        width,
    }
}

/// The `width` bits at `off` within the value at `s`
fn sub(s: &Span, off: u32, width: u32) -> Span {
    let mut parts = Vec::new();
    let mut base = 0;
    for p in &s.parts {
        let end = base + p.width;
        let (lo, hi) = (off.max(base), (off + width).min(end));
        if lo < hi {
            parts.push(at(p, lo - base, hi - lo));
        }
        base = end;
    }
    if parts.is_empty() {
        // no bits, which have nothing to move
        parts.push(at(&s.parts[0], 0, 0));
    }
    Span { parts }
}

/// Where each part of `s` ends, as offsets within the value
fn ends(s: &Span) -> impl Iterator<Item = u32> + '_ {
    s.parts.iter().scan(0, |end, p| {
        *end += p.width;
        Some(*end)
    })
}

impl Emit<'_> {
    /// Copies the bits of `a` into `b`, which has as many, split wherever either is
    fn copy(&mut self, a: &Span, b: &Span) {
        let n = a.width();
        let mut cuts: Vec<u32> = [0, n]
            .into_iter()
            .chain(ends(a))
            .chain(ends(b))
            .filter(|&c| c <= n)
            .collect();
        cuts.sort_unstable();
        cuts.dedup();
        for c in cuts.windows(2) {
            let (x, y) = (sub(a, c[0], c[1] - c[0]), sub(b, c[0], c[1] - c[0]));
            self.copy_pos(&x.lo(), &y.lo());
        }
    }

    fn copy_pos(&mut self, a: &Pos, b: &Pos) {
        if a.width == 0 {
            return;
        }
        let d = b.off as i32 - a.off as i32;
        *self.shifts.entry((b.w, a.w, d)).or_default() |= crate::stage::mask(a.width) << a.off;
    }

    /// Looks the field at `a` up in table `tab` and writes the value to `b`, a part at a time
    /// when `b` is split
    fn look(&mut self, a: &Span, b: &Span, tab: u32, conds: Vec<Cond>) {
        // a table lists every code of its field, which is so narrow it crosses at most one
        // word boundary
        debug_assert!(
            a.parts.len() <= 2,
            "a looked-up field in {} parts",
            a.parts.len()
        );
        let mut dshr = 0;
        for &dst in &b.parts {
            self.looks.push(Look {
                src: a.clone(),
                dst,
                dshr,
                tab,
                conds: conds.clone(),
            });
            dshr += dst.width;
        }
    }

    /// Offset of the table mapping each code of a `width`-bit field through `m`, and whether
    /// it maps 0 to itself
    fn table(&mut self, m: &[usize], width: u32) -> (u32, bool) {
        // padded to every code the field can hold, so a lookup never goes out of bounds
        let mut v: Vec<u64> = (0..1u64 << width).collect();
        for (i, j) in m.iter().enumerate() {
            v[i] = *j as u64;
        }
        let zero = v[0] == 0;
        if let Some(o) = self.tables.get(&v) {
            return (*o, zero);
        }
        let o = self.flat.len() as u32;
        self.flat.extend(&v);
        self.tables.insert(v, o);
        (o, zero)
    }

    /// Whether `p` leaves every value of `t` unchanged; an error when it takes some value of
    /// `t` outside `t`. Every part is checked, a zero-width one included, since a part `p`
    /// fixes can still be one whose image is missing
    fn fixed(&self, t: &Ty, path: &str) -> R<bool> {
        Ok(match t {
            // a handle's value is only in the arena, which `canon` permutes at run time
            Ty::Dyn => false,
            Ty::Int { .. } | Ty::Bool => true,
            Ty::Enum(u) | Ty::Set(u) => is_id(&remap(u, self.p, path)?),
            // a shape that is a model value, rather than a field set, moves with its image
            Ty::Var { shapes, fields } => {
                let mut all = is_id(&remap(shapes, self.p, path)?);
                for (n, t) in fields {
                    all &= self.fixed(t, &format!("{path}.{n}"))?;
                }
                all
            }
            Ty::Rec(fs) => {
                let mut all = true;
                for (n, t) in fs {
                    all &= self.fixed(t, &format!("{path}.{n}"))?;
                }
                all
            }
            Ty::Fun(kv) => {
                let mut all = true;
                for (k, t) in kv {
                    let k2 = apply(k, self.p);
                    if !kv.iter().any(|(k, _)| *k == k2) {
                        return Err(format!(
                            "{path}: domain holds {k} but not its symmetric image {k2}"
                        ));
                    }
                    all &= k2 == *k;
                    all &= self.fixed(t, &format!("{path}[{k}]"))?;
                }
                all
            }
            Ty::Map { keys, val } => is_id(&remap(keys, self.p, path)?) && self.fixed(val, path)?,
            // a sequence bounded to length 0 is only `<<>>`, so its element type holds nothing
            Ty::Seq { cap: Some(0), .. } => true,
            Ty::Seq { elem, .. } | Ty::Sparse { elem, .. } => self.fixed(elem, path)?,
        })
    }

    /// Whether the image of a value of type `t` reads the conditions `leaf` is given: whether
    /// a lookup in it could turn the zero bits of an absent value into nonzero ones. Shifts,
    /// and a set's moved bits, keep zero bits zero, and so does a table that maps 0 to itself
    fn reads_conds(&self, t: &Ty, path: &str) -> R<bool> {
        if t.width()? == 0 || self.fixed(t, path)? {
            return Ok(false);
        }
        Ok(match t {
            Ty::Int { .. } | Ty::Bool | Ty::Set(_) => false,
            // the image of handle 0 is some other value's handle
            Ty::Dyn => true,
            Ty::Enum(u) => remap(u, self.p, path)?.first().is_some_and(|&j| j != 0),
            Ty::Var { shapes, fields } => {
                let mut any = remap(shapes, self.p, path)?
                    .first()
                    .is_some_and(|&j| j != 0);
                for (n, t) in fields {
                    any |= self.reads_conds(t, &format!("{path}.{n}"))?;
                }
                any
            }
            Ty::Rec(fs) => {
                let mut any = false;
                for (n, t) in fs {
                    any |= self.reads_conds(t, &format!("{path}.{n}"))?;
                }
                any
            }
            Ty::Fun(kv) => {
                let mut any = false;
                for (k, t) in kv {
                    any |= self.reads_conds(t, &format!("{path}[{k}]"))?;
                }
                any
            }
            Ty::Seq { elem, .. } | Ty::Sparse { elem, .. } => self.reads_conds(elem, path)?,
            // `leaf` refuses a map it would have to remap
            Ty::Map { .. } => false,
        })
    }

    /// Moves the image of the value of type `t` packed at `a` into `b`, inside one leaf;
    /// `conds` say when the value is present at all
    fn leaf(&mut self, t: &Ty, a: &Span, b: &Span, conds: &[Cond], path: &str) -> R<()> {
        // a zero-width value has no bits to move, but its type must still hold its image
        if self.fixed(t, path)? || a.width() == 0 {
            self.copy(a, b);
            return Ok(());
        }
        match t {
            Ty::Int { .. } | Ty::Bool => self.copy(a, b),
            Ty::Dyn => {
                // a handle is read and written whole, so it must not cross a word boundary
                let src = Span::one(a.piece(0, a.width(), path)?);
                let dst = b.piece(0, b.width(), path)?;
                self.dyns.push(Look {
                    src,
                    dst,
                    dshr: 0,
                    tab: 0,
                    conds: conds.to_vec(),
                });
            }
            Ty::Enum(u) => {
                let m = remap(u, self.p, path)?;
                let (tab, zero) = self.table(&m, a.width());
                // absent bits are zero, and a table that keeps 0 keeps them so
                let conds = if zero { Vec::new() } else { conds.to_vec() };
                self.look(a, b, tab, conds);
            }
            Ty::Set(u) => {
                for (i, j) in remap(u, self.p, path)?.into_iter().enumerate() {
                    self.copy(&sub(a, i as u32, 1), &sub(b, j as u32, 1));
                }
            }
            Ty::Rec(fs) => {
                let mut off = 0;
                for (n, ft) in fs {
                    let fw = ft.width()?;
                    let (x, y) = (sub(a, off, fw), sub(b, off, fw));
                    self.leaf(ft, &x, &y, conds, &format!("{path}.{n}"))?;
                    off += fw;
                }
            }
            Ty::Fun(kv) => {
                let mut offs = Vec::with_capacity(kv.len());
                let mut off = 0;
                for (_, ft) in kv {
                    offs.push(off);
                    off += ft.width()?;
                }
                for (i, (k, ft)) in kv.iter().enumerate() {
                    let k2 = apply(k, self.p);
                    let j = kv.iter().position(|(k, _)| *k == k2).ok_or_else(|| {
                        format!("{path}: domain holds {k} but not its symmetric image {k2}")
                    })?;
                    if encoding(ft) != encoding(&kv[j].1) {
                        return Err(format!(
                            "{path}[{k}]: its type differs from its symmetric image's ({ft:?} against {:?}), so SYMMETRY does not apply",
                            kv[j].1
                        ));
                    }
                    let fw = ft.width()?;
                    let (x, y) = (sub(a, offs[i], fw), sub(b, offs[j], fw));
                    self.leaf(ft, &x, &y, conds, &format!("{path}[{k}]"))?;
                }
            }
            Ty::Seq {
                elem,
                cap: Some(cap),
                ..
            } => {
                let lw = clog2(*cap as u128 + 1);
                let ew = elem.width()?;
                self.copy(&sub(a, 0, lw), &sub(b, 0, lw));
                if ew == 0 {
                    // only the length is stored, and `fixed` has checked the elements' images
                    return Ok(());
                }
                // a sequence that fits one word holds fewer than 64 nonzero-width elements, so
                // every length code has a bit in the mask; a wider one may not, and needs the
                // test only where a lookup could turn an absent element's zero bits nonzero
                if *cap >= 64 && self.reads_conds(elem, path)? {
                    return Err(format!(
                        "{path}: SYMMETRY remaps the elements of a sequence of up to {cap} elements, over the 63 whose presence it can test"
                    ));
                }
                let len = a.piece(0, lw, path)?;
                for i in 0..*cap as u32 {
                    let longer =
                        (i as u64 + 1..=(*cap as u64).min(63)).fold(0u64, |m, n| m | 1 << n);
                    let mut c = conds.to_vec();
                    c.push(Cond {
                        w: len.w,
                        off: len.off,
                        width: lw,
                        mask: longer,
                    });
                    let off = lw + ew * i;
                    let (x, y) = (sub(a, off, ew), sub(b, off, ew));
                    self.leaf(elem, &x, &y, &c, &format!("{path}[{}]", i + 1))?;
                }
            }
            Ty::Seq { .. } => return Err(format!("{path}: a sequence without a length bound")),
            Ty::Map { .. } => {
                return Err(format!(
                    "{path}: SYMMETRY over a function whose domain varies, held in another value, is not supported"
                ));
            }
            // a permuted member would move to another slot to keep the slots sorted, which
            // no per-leaf table does
            Ty::Sparse { .. } => {
                return Err(format!(
                    "{path}: SYMMETRY permutes the members of a sparse set, which is not supported"
                ));
            }
            Ty::Var { shapes, fields } => {
                let sw = clog2(shapes.len() as u128);
                let m = remap(shapes, self.p, path)?;
                if is_id(&m) {
                    self.copy(&sub(a, 0, sw), &sub(b, 0, sw));
                } else {
                    // a shape that is a symmetric model value takes its image's index, as
                    // an enum's code does; field sets name strings, which stay put
                    let (tab, zero) = self.table(&m, sw);
                    let conds = if zero { Vec::new() } else { conds.to_vec() };
                    self.look(&sub(a, 0, sw), &sub(b, 0, sw), tab, conds);
                }
                let mut off = sw;
                for (n, ft) in fields {
                    let fw = ft.width()?;
                    let has: Vec<bool> = shapes
                        .list
                        .iter()
                        .map(|s| s.elems().is_ok_and(|xs| xs.contains(&CV::Str(n.clone()))))
                        .collect();
                    let mut c = conds.to_vec();
                    let path_n = format!("{path}.{n}");
                    // an absent field's zero bits stay zero under a shift or a table that
                    // keeps 0, so only a field remapped through another table needs the test
                    // that it is present
                    if has.iter().any(|h| !h) && self.reads_conds(ft, &path_n)? {
                        if shapes.len() > 64 {
                            return Err(format!(
                                "{path}: SYMMETRY permutes field {n} of a record with over 64 shapes, which is not supported"
                            ));
                        }
                        let mask = has
                            .iter()
                            .enumerate()
                            .filter(|(_, h)| **h)
                            .fold(0u64, |m, (i, _)| m | 1 << i);
                        let tag = a.piece(0, sw, path)?;
                        c.push(Cond {
                            w: tag.w,
                            off: tag.off,
                            width: sw,
                            mask,
                        });
                    }
                    let (x, y) = (sub(a, off, fw), sub(b, off, fw));
                    self.leaf(ft, &x, &y, &c, &path_n)?;
                    off += fw;
                }
            }
        }
        Ok(())
    }

    /// The image of each member of a sparse set of members of type `t`, from slot `ps[i]`
    /// into `qs[i]`. A slot holds a member's order key, whose leaves are the code's in
    /// another order (`Ty::key_perm`), so the member's image is built over its code as
    /// `leaf` builds any value's, and each bit it moves, and each field it looks up, is then
    /// placed where the key holds it. An empty slot's lookups can write nonzero bits, which
    /// the image clears when it sorts the slots
    fn sparse(&mut self, t: &Ty, ps: &[Pos], qs: &[Pos], path: &str) -> R<()> {
        let cw = t.width()?;
        // the key bit of each code bit
        let mut kb = vec![None; cw as usize];
        // the key bits a set's member count takes, which no code bit does
        let mut counts = Vec::new();
        for (seg, d) in t.key_perm()? {
            match seg {
                KeySeg::Bits { off, w } => {
                    for k in 0..w {
                        kb[(off + k) as usize] = Some(d + k);
                    }
                }
                // a member's bit lands reversed, and complemented, which a permutation of
                // the members' bits keeps; the count above them stays as it is
                KeySeg::Set { off, n } => {
                    for i in 0..n {
                        kb[(off + i) as usize] = Some(d + n - 1 - i);
                    }
                    counts.push((d + n, seg.width() - n));
                }
            }
        }
        let key = |b: u32| -> R<u32> {
            kb.get(b as usize)
                .copied()
                .flatten()
                .ok_or_else(|| format!("{path}: bit {b} of a member is not in its order key"))
        };
        // a field the key holds in a run of bits, as the code does
        let run = |p: &Pos| -> R<u32> {
            let d = key(p.off)?;
            for k in 1..p.width {
                if key(p.off + k)? != d + k {
                    return Err(format!(
                        "{path}: SYMMETRY remaps a field of a member that its order key does not hold whole"
                    ));
                }
            }
            Ok(d)
        };
        let code = Span::one(Pos {
            id: 0,
            w: 0,
            off: 0,
            width: cw,
        });
        let mut e = Emit {
            p: self.p,
            shifts: BTreeMap::new(),
            looks: Vec::new(),
            dyns: Vec::new(),
            tables: &mut *self.tables,
            flat: &mut *self.flat,
            sorts: Vec::new(),
        };
        e.leaf(t, &code, &code, &[], path)?;
        // a handle's image is computed in the arena, whose order keys the slots cannot sort
        if !e.dyns.is_empty() {
            return Err(format!(
                "{path}: SYMMETRY over a sparse set of interned values is not supported"
            ));
        }
        let (shifts, looks) = (e.shifts, e.looks);
        for (a, b) in ps.iter().zip(qs) {
            for (&(_, _, d), &mask) in &shifts {
                for bit in (0..64).filter(|i| mask >> i & 1 != 0) {
                    let to = (bit as i32 + d) as u32;
                    self.copy_pos(&at(a, key(bit)?, 1), &at(b, key(to)?, 1));
                }
            }
            for &(off, w) in &counts {
                self.copy_pos(&at(a, off, w), &at(b, off, w));
            }
            for l in &looks {
                let mut conds = Vec::with_capacity(l.conds.len());
                for c in &l.conds {
                    let p = Pos {
                        id: 0,
                        w: 0,
                        off: c.off,
                        width: c.width,
                    };
                    conds.push(Cond {
                        w: a.w,
                        off: a.off + run(&p)?,
                        ..*c
                    });
                }
                self.looks.push(Look {
                    src: Span::one(at(a, run(&l.src.lo())?, l.src.lo().width)),
                    dst: at(b, run(&l.dst)?, l.dst.width),
                    dshr: 0,
                    tab: l.tab,
                    conds,
                });
            }
        }
        Ok(())
    }

    /// Moves the image of the value at `src` into `dst`, which has the same type
    fn mv(&mut self, src: &Lay, dst: &Lay, path: &str) -> R<()> {
        match (src, dst) {
            // a field and its image can have different encodings (bounds inferred per
            // argument, say 0..2 at f[a] and 1..3 at f[b]); copying bits between them would
            // give symmetric states different images, so they must be stored the same way
            (Lay::Leaf(_, t), Lay::Leaf(_, t2)) if encoding(t) != encoding(t2) => {
                return Err(format!(
                    "{path}: its type differs from its symmetric image's ({t:?} against {t2:?}), so SYMMETRY does not apply"
                ));
            }
            (Lay::Sparse(t, ..), Lay::Sparse(t2, ..)) if encoding(t) != encoding(t2) => {
                return Err(format!(
                    "{path}: its type differs from its symmetric image's ({t:?} against {t2:?}), so SYMMETRY does not apply"
                ));
            }
            (Lay::Set(u, _), Lay::Set(u2, _)) if u != u2 => {
                return Err(format!(
                    "{path}: a set over a different universe than its symmetric image's, so SYMMETRY does not apply"
                ));
            }
            (Lay::Rec(fs), Lay::Rec(gs))
                if fs.len() != gs.len() || fs.iter().zip(gs).any(|((n, _), (m, _))| n != m) =>
            {
                return Err(format!(
                    "{path}: record fields differ from its symmetric image's, so SYMMETRY does not apply"
                ));
            }
            (Lay::Leaf(a, t), Lay::Leaf(b, _)) => {
                self.leaf(t, &Span::one(*a), &Span::one(*b), &[], path)?
            }
            (Lay::Wide(ps, t), Lay::Wide(qs, t2)) => {
                if encoding(t) != encoding(t2) {
                    return Err(format!(
                        "{path}: its type differs from its symmetric image's ({t:?} against {t2:?}), so SYMMETRY does not apply"
                    ));
                }
                let (a, b) = (Span { parts: ps.clone() }, Span { parts: qs.clone() });
                self.leaf(t, &a, &b, &[], path)?;
            }
            (Lay::Set(u, ps), Lay::Set(_, qs)) => {
                let m = remap(u, self.p, path)?;
                for (i, j) in m.iter().enumerate() {
                    let a = at(&ps[i / 64], (i % 64) as u32, 1);
                    let b = at(&qs[j / 64], (j % 64) as u32, 1);
                    self.copy_pos(&a, &b);
                }
            }
            (Lay::Map { keys: u, .. }, Lay::Map { keys: u2, .. }) if u != u2 => {
                return Err(format!(
                    "{path}: a function over different keys than its symmetric image's, so SYMMETRY does not apply"
                ));
            }
            // values copy bit for bit, so both maps must store them the same way
            (Lay::Map { val: t, .. }, Lay::Map { val: t2, .. }) if encoding(t) != encoding(t2) => {
                return Err(format!(
                    "{path}: its values' type differs from its symmetric image's ({t:?} against {t2:?}), so SYMMETRY does not apply"
                ));
            }
            (
                Lay::Map {
                    keys,
                    dom,
                    vals,
                    val,
                },
                Lay::Map {
                    dom: dom2,
                    vals: vals2,
                    ..
                },
            ) => {
                // a key's domain bit and value move to its image's; a value is remapped only
                // where its key is present, so an absent key's zero bits stay zero
                let m = remap(keys, self.p, path)?;
                let fixed = val.width()? == 0 || self.fixed(val, path)?;
                let tab = match (fixed, val) {
                    (true, _) => None,
                    (false, Ty::Enum(u)) => {
                        let r = remap(u, self.p, path)?;
                        Some(self.table(&r, val.width()?))
                    }
                    (false, t) => {
                        return Err(format!(
                            "{path}: SYMMETRY over function values of {t:?} is not supported"
                        ));
                    }
                };
                let bit = |ps: &[Pos], i: usize| at(&ps[i / 64], (i % 64) as u32, 1);
                for (i, j) in m.iter().enumerate() {
                    let (a, b) = (bit(dom, i), bit(dom2, *j));
                    self.copy_pos(&a, &b);
                    let Some((tab, zero)) = tab else {
                        self.copy_pos(&vals[i], &vals2[*j]);
                        continue;
                    };
                    // the value is looked up only where its key's domain bit is 1, unless the
                    // table keeps an absent value's 0
                    let conds = if zero {
                        Vec::new()
                    } else {
                        vec![Cond {
                            w: a.w,
                            off: a.off,
                            width: 1,
                            mask: 1 << 1,
                        }]
                    };
                    self.looks.push(Look {
                        src: Span::one(vals[i]),
                        dst: vals2[*j],
                        dshr: 0,
                        tab,
                        conds,
                    });
                }
            }
            (Lay::Sparse(t, n, ps), Lay::Sparse(_, m, qs)) => {
                self.copy_pos(n, m);
                if self.fixed(t, path)? {
                    for (a, b) in ps.iter().zip(qs) {
                        self.copy_pos(a, b);
                    }
                } else {
                    let Ty::Sparse { elem, .. } = &**t else {
                        return Err(format!("{path}: a sparse set's layout of {t:?}"));
                    };
                    self.sparse(elem, ps, qs, path)?;
                    // a permuted member's key can land anywhere among the others', so the
                    // image sorts its slots again
                    self.sorts.push((*m, qs.clone()));
                }
            }
            (Lay::Rec(fs), Lay::Rec(gs)) => {
                for ((n, a), (_, b)) in fs.iter().zip(gs) {
                    self.mv(a, b, &format!("{path}.{n}"))?;
                }
            }
            (Lay::Fun(kv), Lay::Fun(kv2)) => {
                for (k, a) in kv {
                    let k2 = apply(k, self.p);
                    let b = kv2
                        .iter()
                        .find(|(k, _)| *k == k2)
                        .map(|(_, l)| l)
                        .ok_or_else(|| {
                            format!("{path}: domain holds {k} but not its symmetric image {k2}")
                        })?;
                    self.mv(a, b, &format!("{path}[{k}]"))?;
                }
            }
            _ => return Err(format!("{path}: layouts differ under SYMMETRY")),
        }
        Ok(())
    }
}

/// The tables `canon` walks, grouped by (group element, destination word)
#[derive(Default)]
struct Tables {
    /// where each group's masked shifts start; one more entry than there are groups
    shift_at: Vec<usize>,
    /// (source word, left shift, right shift, source mask)
    shifts: Vec<(usize, u32, u32, u64)>,
    look_at: Vec<usize>,
    looks: Vec<LookRow>,
    dyn_at: Vec<usize>,
    /// (source word, source bit, destination bit, first condition, end)
    dyns: Vec<(usize, u32, u32, usize, usize)>,
    conds: Vec<Cond>,
    cond_ix: HashMap<Vec<Cond>, usize>,
    /// the sparse sets the image sorts, by the id of their member count's field
    sorts: BTreeMap<usize, (Pos, Vec<Pos>)>,
}

/// One table lookup as `canon` reads it
struct LookRow {
    src: Span,
    dst: Pos,
    dshr: u32,
    tab: u32,
    c0: usize,
    c1: usize,
}

impl Tables {
    /// The range of `cs` in the flat condition list, shared by every look with the same list
    fn conds(&mut self, cs: &[Cond]) -> (usize, usize) {
        if cs.is_empty() {
            return (0, 0);
        }
        let at = match self.cond_ix.get(cs) {
            Some(&at) => at,
            None => {
                let at = self.conds.len();
                self.conds.extend_from_slice(cs);
                self.cond_ix.insert(cs.to_vec(), at);
                at
            }
        };
        (at, at + cs.len())
    }

    fn push(&mut self, e: &Image, words: usize) {
        for w in 0..words {
            self.shift_at.push(self.shifts.len());
            self.look_at.push(self.looks.len());
            self.dyn_at.push(self.dyns.len());
            for (&(_, sw, d), &mask) in e.shifts.range((w, 0, i32::MIN)..=(w, usize::MAX, i32::MAX))
            {
                let (l, r) = if d >= 0 {
                    (d as u32, 0)
                } else {
                    (0, d.unsigned_abs())
                };
                self.shifts.push((sw, l, r, mask));
            }
            for l in e.looks.iter().filter(|l| l.dst.w == w) {
                let (c0, c1) = self.conds(&l.conds);
                self.looks.push(LookRow {
                    src: l.src.clone(),
                    dst: l.dst,
                    dshr: l.dshr,
                    tab: l.tab,
                    c0,
                    c1,
                });
            }
            for l in e.dyns.iter().filter(|l| l.dst.w == w) {
                let (c0, c1) = self.conds(&l.conds);
                self.dyns
                    .push((l.src.lo().w, l.src.lo().off, l.dst.off, c0, c1));
            }
        }
        for (n, slots) in &e.sorts {
            self.sorts.entry(n.id).or_insert((*n, slots.clone()));
        }
    }

    /// Whether some lookup reads or writes a field in two parts, or some image must sort a
    /// sparse set's slots, which only the extended `canon` does
    fn extended(&self) -> bool {
        !self.sorts.is_empty()
            || self
                .looks
                .iter()
                .any(|l| l.src.hi().is_some() || l.dshr != 0)
    }
}

fn row<T: std::fmt::Debug>(xs: impl IntoIterator<Item = T>) -> String {
    xs.into_iter()
        .map(|x| format!("{x:?}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// A `const` array of `items`, or of the single `zero` when there are none: the `_AT` bounds
/// never reach that entry, and the C-family lowerings have no type for an empty array
fn table_const(name: &str, ty: &str, items: Vec<String>, zero: &str) -> String {
    let items = if items.is_empty() {
        vec![zero.to_string()]
    } else {
        items
    };
    format!(
        "const {name}: [{ty}; {}] = [{}];\n",
        items.len(),
        items.join(", ")
    )
}

/// Whether TLC's `compareTo` can stop (or depend on built form) when comparing two distinct
/// values from `xs`
fn values_incomparable(xs: &[CV], ord: &TlcOrder) -> bool {
    if xs.len() < 2 {
        return false;
    }
    if crate::stage::sort_stops(xs, ord) {
        return true;
    }
    form_ambiguous(xs)
}

/// Whether `xs` contains two values whose `CV` form erases a TLC representation distinction
/// that decides whether `compareTo` stops:
/// - a non-empty record vs `<<>>` (which may have been built as an empty interval function
///   whose `toRcd()` stops TLC), or
/// - an equal-length consecutive-integer function vs a function with an untyped model key
///   (where an `IntervalValue` domain stops TLC while a listed domain succeeds).
fn form_ambiguous(xs: &[CV]) -> bool {
    if xs.len() < 2 {
        return false;
    }
    // Fast path: scalar values have no erased function/record/set form.
    if xs
        .iter()
        .all(|v| matches!(v, CV::Bool(_) | CV::Int(_) | CV::Str(_) | CV::Model(_)))
    {
        return false;
    }
    let mut has_rec = false;
    let mut has_empty_tup = false;
    let mut intv_lens: BTreeSet<usize> = BTreeSet::new();
    let mut untyped_lens: BTreeSet<usize> = BTreeSet::new();
    type RecGroups<'a> = BTreeMap<Vec<&'a str>, Vec<&'a [(String, CV)]>>;
    type FunGroups<'a> = BTreeMap<Vec<&'a CV>, Vec<&'a [(CV, CV)]>>;
    let mut recs_by_fields: RecGroups<'_> = BTreeMap::new();
    let mut funs_by_dom: FunGroups<'_> = BTreeMap::new();
    let mut tups_by_len: BTreeMap<usize, Vec<&[CV]>> = BTreeMap::new();
    let mut sets_by_len: BTreeMap<usize, Vec<CV>> = BTreeMap::new();

    for v in xs {
        match v {
            CV::Rec(fs) if !fs.is_empty() => {
                has_rec = true;
                let keys: Vec<&str> = fs.iter().map(|(n, _)| n.as_str()).collect();
                recs_by_fields.entry(keys).or_default().push(fs);
            }
            CV::Tup(ts) if ts.is_empty() => {
                has_empty_tup = true;
            }
            CV::Tup(ts) => {
                intv_lens.insert(ts.len());
                tups_by_len.entry(ts.len()).or_default().push(ts);
            }
            CV::Fun(kv) if !kv.is_empty() => {
                let consecutive = kv.iter().enumerate().all(|(i, (k, _))| {
                    matches!((k, &kv[0].0), (CV::Int(n), CV::Int(lo)) if *n == lo + i as i64)
                });
                if consecutive {
                    intv_lens.insert(kv.len());
                }
                if kv
                    .iter()
                    .any(|(k, _)| matches!(k, CV::Model(m) if crate::cv::model_type(m).is_none()))
                {
                    untyped_lens.insert(kv.len());
                }
                let dom: Vec<&CV> = kv.iter().map(|(k, _)| k).collect();
                funs_by_dom.entry(dom).or_default().push(kv);
            }
            CV::Set(es) => {
                sets_by_len
                    .entry(es.len())
                    .or_default()
                    .extend(es.iter().cloned());
            }
            _ => {}
        }
    }
    if (has_rec && has_empty_tup) || intv_lens.iter().any(|n| untyped_lens.contains(n)) {
        return true;
    }
    for group in recs_by_fields.values() {
        if group.len() < 2 {
            continue;
        }
        for i in 0..group[0].len() {
            let col: Vec<CV> = group.iter().map(|fs| fs[i].1.clone()).collect();
            if form_ambiguous(&col) {
                return true;
            }
        }
    }
    for group in funs_by_dom.values() {
        if group.len() < 2 {
            continue;
        }
        for i in 0..group[0].len() {
            let col: Vec<CV> = group.iter().map(|kv| kv[i].1.clone()).collect();
            if form_ambiguous(&col) {
                return true;
            }
        }
    }
    for group in tups_by_len.values() {
        if group.len() < 2 {
            continue;
        }
        for i in 0..group[0].len() {
            let col: Vec<CV> = group.iter().map(|ts| ts[i].clone()).collect();
            if form_ambiguous(&col) {
                return true;
            }
        }
    }
    for es in sets_by_len.values() {
        if form_ambiguous(es) {
            return true;
        }
    }
    false
}

fn check_univ_comparable(u: &Univ, ord: &TlcOrder, path: &str) -> R<()> {
    if values_incomparable(&u.list, ord) {
        return Err(format!(
            "{path}: SYMMETRY compares values of incomparable types under TLC's order, which the compiled canonicalizer does not reproduce"
        ));
    }
    Ok(())
}

fn check_pair_comparable(a: &CV, b: &CV, ord: &TlcOrder, path: &str) -> R<()> {
    if a != b && values_incomparable(&[a.clone(), b.clone()], ord) {
        return Err(format!(
            "{path}: SYMMETRY compares {a} with its incomparable image {b} under TLC's order, which the compiled canonicalizer does not reproduce"
        ));
    }
    Ok(())
}

/// Checks that all subsets of a `Ty::Map` key universe `keys` form mutually comparable function
/// domains under TLC's `compareTo`. In addition to key-vs-key comparability, mixing strings with
/// non-strings risks `RecordValue.toRcd()` failing against a non-record function, and mixing
/// integers with untyped model values risks an `IntervalValue` domain rejecting the model key.
fn check_map_keys_comparable(keys: &Univ, ord: &TlcOrder, path: &str) -> R<()> {
    check_univ_comparable(keys, ord, path)?;
    let has_str = keys.list.iter().any(|k| matches!(k, CV::Str(_)));
    let has_non_str = keys.list.iter().any(|k| !matches!(k, CV::Str(_)));
    if has_str && has_non_str {
        return Err(format!(
            "{path}: SYMMETRY compares variable-domain functions mixing string and non-string keys, which TLC may stop on"
        ));
    }
    let has_int = keys.list.iter().any(|k| matches!(k, CV::Int(_)));
    let has_untyped_model = keys
        .list
        .iter()
        .any(|k| matches!(k, CV::Model(m) if crate::cv::model_type(m).is_none()));
    if has_int && has_untyped_model {
        return Err(format!(
            "{path}: SYMMETRY compares variable-domain functions mixing integer and untyped model keys, where TLC's interval and listed forms diverge"
        ));
    }
    Ok(())
}

fn check_var_shapes_comparable(shapes: &Univ, ord: &TlcOrder, path: &str) -> R<()> {
    let has_rec = shapes.list.iter().any(|s| matches!(s, CV::Set(_)));
    let atoms: Vec<CV> = shapes
        .list
        .iter()
        .filter(|s| !matches!(s, CV::Set(_)))
        .cloned()
        .collect();
    if has_rec
        && atoms
            .iter()
            .any(|a| !matches!(a, CV::Model(m) if crate::cv::model_type(m).is_none()))
    {
        return Err(format!(
            "{path}: SYMMETRY compares variant records with an incomparable value, which TLC stops on"
        ));
    }
    if values_incomparable(&atoms, ord) {
        return Err(format!(
            "{path}: SYMMETRY compares incomparable variant values under TLC's order, which the compiled canonicalizer does not reproduce"
        ));
    }
    Ok(())
}

/// Whether `p` fixes every value of `t`, without touching layout positions
fn ty_fixed(t: &Ty, p: &Perm, path: &str) -> R<bool> {
    Ok(match t {
        Ty::Dyn => false,
        Ty::Int { .. } | Ty::Bool => true,
        Ty::Enum(u) | Ty::Set(u) => is_id(&remap(u, p, path)?),
        Ty::Var { shapes, fields } => {
            let mut all = is_id(&remap(shapes, p, path)?);
            for (n, ft) in fields {
                all &= ty_fixed(ft, p, &format!("{path}.{n}"))?;
            }
            all
        }
        Ty::Rec(fs) => {
            let mut all = true;
            for (n, ft) in fs {
                all &= ty_fixed(ft, p, &format!("{path}.{n}"))?;
            }
            all
        }
        Ty::Fun(kv) => {
            let mut all = true;
            for (k, ft) in kv {
                all &= apply(k, p) == *k;
                all &= ty_fixed(ft, p, &format!("{path}[{k}]"))?;
            }
            all
        }
        Ty::Map { keys, val } => is_id(&remap(keys, p, path)?) && ty_fixed(val, p, path)?,
        Ty::Seq { cap: Some(0), .. } => true,
        Ty::Seq { elem, .. } | Ty::Sparse { elem, .. } => ty_fixed(elem, p, path)?,
    })
}

/// Verifies that comparing a state with its image under `p` never requires TLC's `compareTo` to
/// compare incomparable values at `path`. When `moved` is true, an enclosing function or map
/// moves a different slot into this position so any two values of `t` may be compared; when
/// `moved` is false, a value is compared only with its own image under `p` (except inside sets
/// and maps whose domains re-sort across orbits).
fn check_ty(t: &Ty, p: &Perm, ord: &TlcOrder, moved: bool, path: &str) -> R<()> {
    match t {
        Ty::Int { .. } | Ty::Bool => Ok(()),
        Ty::Dyn => {
            if moved {
                Err(format!(
                    "{path}: SYMMETRY moves an interned value across slots, where TLC's comparison order is not checked statically"
                ))
            } else {
                Ok(())
            }
        }
        Ty::Enum(u) => {
            if moved {
                check_univ_comparable(u, ord, path)
            } else {
                for x in &u.list {
                    let y = apply(x, p);
                    if y != *x {
                        check_pair_comparable(x, &y, ord, path)?;
                    }
                }
                Ok(())
            }
        }
        Ty::Set(u) => {
            if moved || !is_id(&remap(u, p, path)?) {
                check_univ_comparable(u, ord, path)
            } else {
                Ok(())
            }
        }
        Ty::Rec(fs) => {
            for (n, ft) in fs {
                check_ty(ft, p, ord, moved, &format!("{path}.{n}"))?;
            }
            Ok(())
        }
        Ty::Fun(kv) => {
            if moved || kv.iter().any(|(k, _)| apply(k, p) != *k) {
                let ks: Vec<CV> = kv.iter().map(|(k, _)| k.clone()).collect();
                if values_incomparable(&ks, ord) {
                    return Err(format!(
                        "{path}: SYMMETRY compares functions with incomparable domain keys under TLC's order, which the compiled canonicalizer does not reproduce"
                    ));
                }
            }
            for (k, ft) in kv {
                let child_moved = moved || apply(k, p) != *k;
                check_ty(ft, p, ord, child_moved, &format!("{path}[{k}]"))?;
            }
            Ok(())
        }
        Ty::Seq { cap: Some(0), .. } => Ok(()),
        Ty::Seq { elem, .. } => check_ty(elem, p, ord, moved, path),
        Ty::Sparse { elem, .. } => {
            if moved || !ty_fixed(elem, p, path)? {
                check_ty(elem, p, ord, true, path)
            } else {
                Ok(())
            }
        }
        Ty::Map { keys, val } => {
            let keys_moved = moved || !is_id(&remap(keys, p, path)?);
            if keys_moved {
                check_map_keys_comparable(keys, ord, path)?;
            }
            check_ty(val, p, ord, keys_moved, path)
        }
        Ty::Var { shapes, fields } => {
            if moved {
                check_var_shapes_comparable(shapes, ord, path)?;
            } else {
                for x in &shapes.list {
                    if !matches!(x, CV::Set(_)) {
                        let y = apply(x, p);
                        if y != *x {
                            check_pair_comparable(x, &y, ord, path)?;
                        }
                    }
                }
            }
            for (n, ft) in fields {
                check_ty(ft, p, ord, moved, &format!("{path}.{n}"))?;
            }
            Ok(())
        }
    }
}

fn check_lay(lay: &Lay, p: &Perm, ord: &TlcOrder, moved: bool, path: &str) -> R<()> {
    match lay {
        Lay::Leaf(_, t) | Lay::Wide(_, t) => check_ty(t, p, ord, moved, path),
        Lay::Set(u, _) => {
            if moved || !is_id(&remap(u, p, path)?) {
                check_univ_comparable(u, ord, path)
            } else {
                Ok(())
            }
        }
        Lay::Sparse(t, _, _) => {
            let Ty::Sparse { elem, .. } = &**t else {
                return Ok(());
            };
            if moved || !ty_fixed(elem, p, path)? {
                check_ty(elem, p, ord, true, path)
            } else {
                Ok(())
            }
        }
        Lay::Rec(fs) => {
            for (n, child) in fs {
                check_lay(child, p, ord, moved, &format!("{path}.{n}"))?;
            }
            Ok(())
        }
        Lay::Fun(kv) => {
            if moved || kv.iter().any(|(k, _)| apply(k, p) != *k) {
                let ks: Vec<CV> = kv.iter().map(|(k, _)| k.clone()).collect();
                if values_incomparable(&ks, ord) {
                    return Err(format!(
                        "{path}: SYMMETRY compares functions with incomparable domain keys under TLC's order, which the compiled canonicalizer does not reproduce"
                    ));
                }
            }
            for (k, child) in kv {
                let child_moved = moved || apply(k, p) != *k;
                check_lay(child, p, ord, child_moved, &format!("{path}[{k}]"))?;
            }
            Ok(())
        }
        Lay::Map { keys, val, .. } => {
            let keys_moved = moved || !is_id(&remap(keys, p, path)?);
            if keys_moved {
                check_map_keys_comparable(keys, ord, path)?;
            }
            check_ty(val, p, ord, keys_moved, path)
        }
    }
}

/// Closes `xs` under the symmetry group generated by `gens`, returning `None` if the orbit
/// closure grows past the static check budget.
fn sym_closure(xs: &[CV], gens: &[Perm]) -> Option<Vec<CV>> {
    const LIMIT: usize = 4096;
    let mut seen: BTreeSet<CV> = xs.iter().cloned().collect();
    if seen.len() > LIMIT {
        return None;
    }
    let mut frontier: Vec<CV> = seen.iter().cloned().collect();
    while !frontier.is_empty() {
        let mut next = Vec::new();
        for x in &frontier {
            for p in gens {
                let y = apply(x, p);
                if seen.insert(y.clone()) {
                    if seen.len() > LIMIT {
                        return None;
                    }
                    next.push(y);
                }
            }
        }
        frontier = next;
    }
    Some(seen.into_iter().collect())
}

/// Whether every pair of values in the symmetry closure of the constant set `s` under `gens` is
/// guaranteed mutually comparable in TLC's `compareTo` (used to prove an interned `Ty::Dyn` state
/// variable safe under `SYMMETRY`).
pub fn set_values_comparable(s: &CV, gens: &[Perm], ord: &TlcOrder) -> bool {
    match s {
        CV::Set(xs) => {
            sym_closure(xs, gens).is_some_and(|closed| !values_incomparable(&closed, ord))
        }
        CV::Sym(sym) => match &**sym {
            Sym::Nat | Sym::Int | Sym::Str | Sym::Interval(..) => true,
            Sym::Seq(elem) | Sym::Subset(elem) | Sym::Perms(elem) | Sym::Unlisted(elem) => {
                set_values_comparable(elem, gens, ord)
            }
            Sym::Diff(base, _) => set_values_comparable(base, gens, ord),
            Sym::Product(parts) => parts.iter().all(|p| set_values_comparable(p, gens, ord)),
            Sym::RecSet(fs) => fs.iter().all(|(_, f)| set_values_comparable(f, gens, ord)),
            Sym::FuncSet(dom, range) => {
                !matches!(dom, CV::Sym(x) if matches!(**x, Sym::Any))
                    && set_values_comparable(dom, gens, ord)
                    && set_values_comparable(range, gens, ord)
            }
            Sym::Cup(parts) => {
                let untyped_models = |c: &CV| match c {
                    CV::Set(xs) => sym_closure(xs, gens).is_some_and(|closed| {
                        closed.iter().all(
                            |x| matches!(x, CV::Model(m) if crate::cv::model_type(m).is_none()),
                        )
                    }),
                    _ => false,
                };
                let rest: Vec<&CV> = parts.iter().filter(|p| !untyped_models(p)).collect();
                match rest.as_slice() {
                    [] => true,
                    [only] => set_values_comparable(only, gens, ord),
                    many => {
                        // Disjoint record-set shapes compare by field names without clashing.
                        let mut shapes: BTreeSet<Vec<&str>> = BTreeSet::new();
                        for p in many {
                            let CV::Sym(s) = p else { return false };
                            let Sym::RecSet(fs) = &**s else { return false };
                            let names: Vec<&str> = fs.iter().map(|(n, _)| n.as_str()).collect();
                            if !shapes.insert(names) || !set_values_comparable(p, gens, ord) {
                                return false;
                            }
                        }
                        true
                    }
                }
            }
            Sym::Any => false,
        },
        _ => false,
    }
}

/// Rust source for `canon`, the least of a state and its images under `group`. Each image
/// is a few masked shifts and table lookups per word, read from tables rather than unrolled,
/// so code size does not grow with the group. Images are built a word at a time and
/// compared with the least so far as they go, so most stop after their first word
pub fn canon_src(layout: &Layout, group: &[Perm], ord: &TlcOrder) -> R<String> {
    let mut tables = HashMap::new();
    let mut flat = Vec::new();
    let images = images(layout, group, ord, &mut tables, &mut flat)?;
    Ok(tables_src(layout, &[images], &flat))
}

/// The images of the elements of `group` over `layout`, their remap tables added to `tables`
/// and `flat`
fn images(
    layout: &Layout,
    group: &[Perm],
    ord: &TlcOrder,
    tables: &mut HashMap<Vec<u64>, u32>,
    flat: &mut Vec<u64>,
) -> R<Vec<Image>> {
    let mut out = Vec::new();
    for p in group {
        let mut e = Emit {
            p,
            shifts: BTreeMap::new(),
            looks: Vec::new(),
            dyns: Vec::new(),
            tables: &mut *tables,
            flat: &mut *flat,
            sorts: Vec::new(),
        };
        for (n, l) in &layout.vars {
            e.mv(l, l, n)?;
            check_lay(l, p, ord, false, n)?;
        }
        out.push(Image {
            perm: p.clone(),
            shifts: e.shifts,
            looks: e.looks,
            dyns: e.dyns,
            sorts: e.sorts,
        });
    }
    Ok(out)
}

/// `canon` for a SYMMETRY group, with how it walks the group
pub struct Canon {
    pub src: String,
    pub walk: Walk,
}

/// How `canon` finds a state's least image
pub enum Walk {
    /// Over every element of the group, of this order (the identity included)
    Whole { order: usize },
    /// Factor by factor, over a direct product of groups of these orders
    Factored { orders: Vec<usize> },
}

impl Walk {
    /// The group's order in decimal, exact however many factors multiply into it
    pub fn order(&self) -> String {
        match self {
            Walk::Whole { order } => order.to_string(),
            Walk::Factored { orders } => decimal_product(orders),
        }
    }

    /// The images `canon` builds per state, the state itself included
    pub fn images(&self) -> usize {
        match self {
            Walk::Whole { order } => *order,
            Walk::Factored { orders } => orders.iter().map(|f| f - 1).sum::<usize>() + 1,
        }
    }
}

/// The product of `xs` in decimal, in base-10^9 limbs so no product overflows
fn decimal_product(xs: &[usize]) -> String {
    const BASE: u128 = 1_000_000_000;
    // least significant limb first
    let mut limbs: Vec<u128> = vec![1];
    for &x in xs {
        let mut carry = 0u128;
        for l in &mut limbs {
            let v = *l * x as u128 + carry;
            *l = v % BASE;
            carry = v / BASE;
        }
        while carry > 0 {
            limbs.push(carry % BASE);
            carry /= BASE;
        }
    }
    let mut out = limbs.last().unwrap().to_string();
    for l in limbs.iter().rev().skip(1) {
        out.push_str(&format!("{l:09}"));
    }
    out
}

/// `canon` for the group the generators `gens` generate: factor by factor when the group is a
/// direct product whose factors' images are independent over `layout` ([`independent`]), else
/// over every element of the group
pub fn canon(layout: &Layout, gens: &[Perm], ord: &TlcOrder) -> R<Canon> {
    let comps = components(gens);
    if comps.len() > 1 {
        let mut tables = HashMap::new();
        let mut flat = Vec::new();
        let mut factors = Vec::new();
        for c in &comps {
            factors.push(images(layout, &group(c)?, ord, &mut tables, &mut flat)?);
        }
        if independent(&factors, layout.words) {
            return Ok(Canon {
                src: tables_src(layout, &factors, &flat),
                walk: Walk::Factored {
                    orders: factors.iter().map(|f| f.len() + 1).collect(),
                },
            });
        }
    }
    let g = group(gens)?;
    Ok(Canon {
        src: canon_src(layout, &g, ord)?,
        walk: Walk::Whole { order: g.len() + 1 },
    })
}

/// The generators split by the model values they move: two generators that move a common
/// value land in one part, so the parts move disjoint sets of values, commute, and generate
/// the direct product of the groups each part generates. Parts keep the generators' order,
/// by their first generator
fn components(gens: &[Perm]) -> Vec<Vec<Perm>> {
    let gens: Vec<&Perm> = gens.iter().filter(|p| !p.is_empty()).collect();
    // union-find over generator indices, joined through the values they move
    let mut parent: Vec<usize> = (0..gens.len()).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut owner: HashMap<&String, usize> = HashMap::new();
    for (i, p) in gens.iter().enumerate() {
        for v in p.keys().chain(p.values()) {
            match owner.get(v) {
                Some(&j) => {
                    let (a, b) = (root(&mut parent, i), root(&mut parent, j));
                    parent[a.max(b)] = a.min(b);
                }
                None => {
                    owner.insert(v, i);
                }
            }
        }
    }
    let mut parts: BTreeMap<usize, Vec<Perm>> = BTreeMap::new();
    for (i, p) in gens.iter().enumerate() {
        let r = root(&mut parent, i);
        parts.entry(r).or_default().push((*p).clone());
    }
    parts.into_values().collect()
}

/// A group element's image over the layout: the masked shifts and lookups `Emit` made
struct Image {
    /// The element, which the arena applies to interned handles
    perm: Perm,
    shifts: BTreeMap<(usize, usize, i32), u64>,
    looks: Vec<Look>,
    /// Handles into the interned arena, permuted there
    dyns: Vec<Look>,
    /// Sparse sets whose slots must be sorted again
    sorts: Vec<(Pos, Vec<Pos>)>,
}

/// Per word, a set of bit positions
type Bits = Vec<u64>;

fn set_field(b: &mut Bits, w: usize, off: u32, width: u32) {
    b[w] |= crate::stage::mask(width) << off;
}

impl Image {
    /// The bits the image copies to themselves, the bits it writes otherwise (moved by a
    /// shift or written by a lookup), and the source bits those other writes read
    fn effect(&self, words: usize) -> (Bits, Bits, Bits) {
        let (mut same, mut moved, mut reads) = (vec![0; words], vec![0; words], vec![0; words]);
        for (&(w, sw, d), &m) in &self.shifts {
            let to = if d >= 0 {
                m << d
            } else {
                m >> d.unsigned_abs()
            };
            if w == sw && d == 0 {
                same[w] |= m;
            } else {
                moved[w] |= to;
                reads[sw] |= m;
            }
        }
        for l in self.looks.iter().chain(&self.dyns) {
            set_field(&mut moved, l.dst.w, l.dst.off, l.dst.width);
            set_field(&mut reads, l.src.lo().w, l.src.lo().off, l.src.lo().width);
            if let Some(hi) = l.src.hi() {
                set_field(&mut reads, hi.w, hi.off, hi.width);
            }
            for c in &l.conds {
                set_field(&mut reads, c.w, c.off, c.width);
            }
        }
        (same, moved, reads)
    }
}

/// Whether the factors' images are independent: over the bits some image writes (the rest
/// are zero in every state and every image), no two factors change a common bit, and no
/// factor's changes read a bit another factor changes, where an image changes every bit it
/// writes other than by copying it to itself. Then an element `a b` of the product, `a` and
/// `b` from different factors, gives `a`'s image in the bits `a`'s factor changes, `b`'s in
/// the bits `b`'s factor changes and the state's own bits elsewhere, so the least image
/// under the product, compared word by word and so bit by bit, is each factor's least image
/// in its own bits, and finding the factors' least images one after another, each from the
/// last's result, gives it exactly
fn independent(factors: &[Vec<Image>], words: usize) -> bool {
    // an interned value can hold model values of every factor, and its image comes from the
    // arena, not from its bits, so no bit test shows the factors apart; extended layouts
    // (split-word lookups or re-sorted sparse sets) keep the whole group's CANON_EXT
    if factors.iter().flatten().any(|i| {
        !i.dyns.is_empty()
            || !i.sorts.is_empty()
            || i.looks.iter().any(|l| l.src.hi().is_some() || l.dshr != 0)
    }) {
        return false;
    }
    let effects: Vec<Vec<(Bits, Bits, Bits)>> = factors
        .iter()
        .map(|f| f.iter().map(|i| i.effect(words)).collect())
        .collect();
    let mut written = vec![0u64; words];
    for (same, moved, _) in effects.iter().flatten() {
        for w in 0..words {
            written[w] |= same[w] | moved[w];
        }
    }
    // per factor, the bits some element changes and the bits those changes read
    let per: Vec<(Bits, Bits)> = effects
        .iter()
        .map(|f| {
            let (mut changed, mut reads) = (vec![0u64; words], vec![0u64; words]);
            for (same, moved, r) in f {
                for w in 0..words {
                    changed[w] |= written[w] & (moved[w] | !same[w]);
                    reads[w] |= r[w];
                }
            }
            (changed, reads)
        })
        .collect();
    per.iter().enumerate().all(|(i, (ci, ri))| {
        per.iter().enumerate().all(|(j, (cj, _))| {
            i == j || (0..words).all(|w| ci[w] & cj[w] == 0 && ri[w] & cj[w] == 0)
        })
    })
}

/// Rust source for `canon` over the images of `factors`, one factor's elements after
/// another's, each factor's images taken of the least image the factors before it left; one
/// factor holding the whole group's elements is the plain least image
fn tables_src(layout: &Layout, factors: &[Vec<Image>], flat: &[u64]) -> String {
    let mut t = Tables::default();
    for f in factors {
        for i in f {
            t.push(i, layout.words);
        }
    }
    let group: Vec<Perm> = factors.iter().flatten().map(|i| i.perm.clone()).collect();
    let group_len = group.len();
    t.shift_at.push(t.shifts.len());
    t.look_at.push(t.looks.len());
    t.dyn_at.push(t.dyns.len());
    let interned = !t.dyns.is_empty();

    let mut o = String::new();
    let hex = |m: u64| format!("{m:#x}");
    writeln!(
        o,
        "/// SYMMETRY: the group's elements other than the identity"
    )
    .unwrap();
    writeln!(o, "const SYM_N: usize = {group_len};").unwrap();
    writeln!(
        o,
        "/// Where the masked shifts building word w of element k's image start: entry k * W + w"
    )
    .unwrap();
    writeln!(
        o,
        "const SYM_SHIFT_AT: [u32; {}] = [{}];",
        t.shift_at.len(),
        row(&t.shift_at)
    )
    .unwrap();
    writeln!(o, "/// (source word, left shift, right shift, source mask)").unwrap();
    o.push_str(&table_const(
        "SYM_SHIFT",
        "(u32, u32, u32, u64)",
        t.shifts
            .iter()
            .map(|(w, l, r, m)| format!("({w}, {l}, {r}, {})", hex(*m)))
            .collect(),
        "(0, 0, 0, 0)",
    ));
    writeln!(
        o,
        "/// Where the table lookups building word w of element k's image start"
    )
    .unwrap();
    writeln!(
        o,
        "const SYM_LOOK_AT: [u32; {}] = [{}];",
        t.look_at.len(),
        row(&t.look_at)
    )
    .unwrap();
    let ext = t.extended();
    if ext {
        writeln!(
            o,
            "/// (source word, source bit, width, high part's word, bit, width, destination bit, right shift, destination mask, table offset, first condition, end)"
        )
        .unwrap();
        o.push_str(&table_const(
            "SYM_LOOK",
            "(u32, u32, u32, u32, u32, u32, u32, u32, u64, u32, u32, u32)",
            t.looks
                .iter()
                .map(|l| {
                    let hi = l.src.hi().unwrap_or(Pos {
                        id: 0,
                        w: 0,
                        off: 0,
                        width: 0,
                    });
                    format!(
                        "({}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {})",
                        l.src.lo().w,
                        l.src.lo().off,
                        l.src.lo().width,
                        hi.w,
                        hi.off,
                        hi.width,
                        l.dst.off,
                        l.dshr,
                        hex(crate::stage::mask(l.dst.width)),
                        l.tab,
                        l.c0,
                        l.c1
                    )
                })
                .collect(),
            "(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)",
        ));
        let mut sorts = Vec::new();
        let mut slots = Vec::new();
        for (n, qs) in t.sorts.values() {
            sorts.push(format!(
                "({}, {}, {}, {}, {})",
                n.w,
                n.off,
                n.width,
                slots.len(),
                qs.len()
            ));
            slots.extend(
                qs.iter()
                    .map(|q| format!("({}, {}, {})", q.w, q.off, q.width)),
            );
        }
        writeln!(o, "/// The sparse sets whose slots an image sorts again").unwrap();
        writeln!(o, "const SYM_SORT_N: usize = {};", sorts.len()).unwrap();
        writeln!(
            o,
            "/// (member count's word, bit, width, first slot, slots)"
        )
        .unwrap();
        o.push_str(&table_const(
            "SYM_SORT",
            "(u32, u32, u32, u32, u32)",
            sorts,
            "(0, 0, 0, 0, 0)",
        ));
        writeln!(o, "/// (word, bit, width) of each slot").unwrap();
        o.push_str(&table_const(
            "SYM_SLOT",
            "(u32, u32, u32)",
            slots,
            "(0, 0, 0)",
        ));
    } else {
        writeln!(
            o,
            "/// (source word, source bit, width, destination bit, table offset, first condition, end)"
        )
        .unwrap();
        o.push_str(&table_const(
            "SYM_LOOK",
            "(u32, u32, u32, u32, u32, u32, u32)",
            t.looks
                .iter()
                .map(|l| {
                    format!(
                        "({}, {}, {}, {}, {}, {}, {})",
                        l.src.lo().w,
                        l.src.lo().off,
                        l.src.lo().width,
                        l.dst.off,
                        l.tab,
                        l.c0,
                        l.c1
                    )
                })
                .collect(),
            "(0, 0, 0, 0, 0, 0, 0)",
        ));
    }
    writeln!(
        o,
        "/// (word, bit, width, codes): a lookup applies only when each of its fields holds one of the codes"
    )
    .unwrap();
    o.push_str(&table_const(
        "SYM_COND",
        "(u32, u32, u32, u64)",
        t.conds
            .iter()
            .map(|c| format!("({}, {}, {}, {})", c.w, c.off, c.width, hex(c.mask)))
            .collect(),
        "(0, 0, 0, 0)",
    ));
    writeln!(o, "/// Remap tables, flat").unwrap();
    o.push_str(&table_const(
        "SYM_TAB",
        "u64",
        flat.iter().map(|x| hex(*x)).collect(),
        "0",
    ));
    if interned {
        o.push_str(&dyn_src(&t, &group));
    }
    o.push_str(SYM_FIELD);
    if factors.len() == 1 {
        let dyn_loop = if interned {
            "            x |= sym_dyn(s, k, g);\n"
        } else {
            ""
        };
        o.push_str(&(if ext { CANON_EXT } else { CANON }).replace("@DYN@", dyn_loop));
    } else {
        debug_assert!(!ext && !interned);
        writeln!(
            o,
            "/// SYMMETRY: the factors of the group, a direct product, whose least images `canon` finds in turn"
        )
        .unwrap();
        writeln!(o, "const SYM_FACTORS: usize = {};", factors.len()).unwrap();
        writeln!(
            o,
            "/// Where each factor's elements start among the elements, and where the last ends"
        )
        .unwrap();
        let mut at = vec![0usize];
        for f in factors {
            at.push(at.last().unwrap() + f.len());
        }
        writeln!(
            o,
            "const SYM_FACTOR_AT: [u32; {}] = [{}];",
            at.len(),
            row(&at)
        )
        .unwrap();
        o.push_str(FACTORED);
    }
    o
}

/// Reads a single-word field from `s`
const SYM_FIELD: &str = r#"
#[inline(always)]
fn sym_field(s: &State, w: u32, off: u32, width: u32) -> u64 {
    let m = if width >= 64 { u64::MAX } else { (1u64 << width) - 1 };
    (s[w as usize] >> off) & m
}
"#;

/// `canon` over a layout of single-field lookups and no sparse set to sort
const CANON: &str = r#"
/// The least of `s` and its images under the other elements of the SYMMETRY group, which
/// TLC fingerprints. An image is built a word at a time and dropped at the first word above
/// the least so far. Inlined because the GPU build allows no calls in the PTX; the body is
/// a walk over the tables, so each copy stays small whatever the group's size
#[inline(always)]
pub fn canon(s: &State) -> State {
    let mut m = *s;
    let mut k = 0;
    while k < SYM_N {
        let mut t = [0u64; W];
        // whether the image's words so far equal the least's
        let mut tie = true;
        let mut w = 0;
        while w < W {
            let g = k * W + w;
            let mut x = 0u64;
            let mut i = SYM_SHIFT_AT[g] as usize;
            while i < SYM_SHIFT_AT[g + 1] as usize {
                let (sw, l, r, mask) = SYM_SHIFT[i];
                x |= ((s[sw as usize] & mask) << l) >> r;
                i += 1;
            }
            let mut i = SYM_LOOK_AT[g] as usize;
            while i < SYM_LOOK_AT[g + 1] as usize {
                let (sw, so, width, dof, tab, c0, c1) = SYM_LOOK[i];
                let mut on = true;
                let mut c = c0 as usize;
                while c < c1 as usize {
                    let (cw, co, cwidth, codes) = SYM_COND[c];
                    on &= (codes >> sym_field(s, cw, co, cwidth)) & 1 != 0;
                    c += 1;
                }
                if on {
                    x |= SYM_TAB[tab as usize + sym_field(s, sw, so, width) as usize] << dof;
                }
                i += 1;
            }
@DYN@            t[w] = x;
            if tie {
                if x > m[w] {
                    break;
                }
                tie = x == m[w];
            }
            w += 1;
        }
        // an image that stopped early is above the least; one equal to it changes nothing
        if !tie {
            m = t;
        }
        k += 1;
    }
    m
}

"#;

/// `canon` where a lookup reads or writes a field split across two words, or a sparse set's
/// slots must be sorted again: each image is built whole, its sparse sets' slots past the
/// member count cleared and the rest sorted, and only then compared with the least
const CANON_EXT: &str = r#"
/// The least of `s` and its images under the other elements of the SYMMETRY group, which
/// TLC fingerprints. Inlined because the GPU build allows no calls in the PTX; the body is a
/// walk over the tables, so each copy stays small whatever the group's size
#[inline(always)]
pub fn canon(s: &State) -> State {
    let mut m = *s;
    let mut k = 0;
    while k < SYM_N {
        let mut t = [0u64; W];
        let mut w = 0;
        while w < W {
            let g = k * W + w;
            let mut x = 0u64;
            let mut i = SYM_SHIFT_AT[g] as usize;
            while i < SYM_SHIFT_AT[g + 1] as usize {
                let (sw, l, r, mask) = SYM_SHIFT[i];
                x |= ((s[sw as usize] & mask) << l) >> r;
                i += 1;
            }
            let mut i = SYM_LOOK_AT[g] as usize;
            while i < SYM_LOOK_AT[g + 1] as usize {
                let (sw, so, width, hw, ho, hwidth, dof, dshr, dmask, tab, c0, c1) = SYM_LOOK[i];
                let mut on = true;
                let mut c = c0 as usize;
                while c < c1 as usize {
                    let (cw, co, cwidth, codes) = SYM_COND[c];
                    on &= (codes >> sym_field(s, cw, co, cwidth)) & 1 != 0;
                    c += 1;
                }
                if on {
                    let mut f = sym_field(s, sw, so, width);
                    if hwidth > 0 {
                        f |= sym_field(s, hw, ho, hwidth) << width;
                    }
                    x |= ((SYM_TAB[tab as usize + f as usize] >> dshr) & dmask) << dof;
                }
                i += 1;
            }
@DYN@            t[w] = x;
            w += 1;
        }
        // a sparse set's slots hold its members' keys ascending, then zeros
        let mut j = 0;
        while j < SYM_SORT_N {
            let (nw, no, nwidth, s0, ns) = SYM_SORT[j];
            let n = ((t[nw as usize] >> no) & ((1u64 << nwidth) - 1)) as u32;
            let mut a = 0;
            while a < ns {
                let (aw, ao, awidth) = SYM_SLOT[(s0 + a) as usize];
                let am = if awidth >= 64 { u64::MAX } else { (1u64 << awidth) - 1 };
                let v = (t[aw as usize] >> ao) & am;
                if a >= n {
                    t[aw as usize] &= !(am << ao);
                } else {
                    // insertion: the slots before `a` are sorted, so larger keys move up one
                    let mut b = a;
                    while b > 0 {
                        let (pw, po, pwidth) = SYM_SLOT[(s0 + b - 1) as usize];
                        let pm = if pwidth >= 64 { u64::MAX } else { (1u64 << pwidth) - 1 };
                        let u = (t[pw as usize] >> po) & pm;
                        if u <= v {
                            break;
                        }
                        let (bw, bo, _) = SYM_SLOT[(s0 + b) as usize];
                        t[bw as usize] = (t[bw as usize] & !(pm << bo)) | (u << bo);
                        b -= 1;
                    }
                    let (bw, bo, _) = SYM_SLOT[(s0 + b) as usize];
                    t[bw as usize] = (t[bw as usize] & !(am << bo)) | (v << bo);
                }
                a += 1;
            }
            j += 1;
        }
        let mut w = 0;
        while w < W {
            if t[w] != m[w] {
                if t[w] < m[w] {
                    m = t;
                }
                break;
            }
            w += 1;
        }
        k += 1;
    }
    m
}

"#;

/// The tables and code that permute the handles a state holds into the interned arena:
/// each group element's permutation, built in the arena once, and `sym_dyn`, the handles'
/// images in word `g` of element `k`'s image. An image the arena cannot build stops the run
fn dyn_src(t: &Tables, group: &[Perm]) -> String {
    let mut o = String::new();
    writeln!(
        o,
        "/// Where the permuted handles of word w of element k's image start"
    )
    .unwrap();
    writeln!(
        o,
        "const SYM_DYN_AT: [u32; {}] = [{}];",
        t.dyn_at.len(),
        row(&t.dyn_at)
    )
    .unwrap();
    writeln!(
        o,
        "/// (source word, source bit, destination bit, first condition, end)"
    )
    .unwrap();
    o.push_str(&table_const(
        "SYM_DYN",
        "(u32, u32, u32, u32, u32)",
        t.dyns.iter().map(|x| format!("{x:?}")).collect(),
        "(0, 0, 0, 0, 0)",
    ));
    let perms: Vec<String> = group
        .iter()
        .map(|p| {
            let pairs: Vec<String> = p.iter().map(|(a, b)| format!("({a:?}, {b:?})")).collect();
            format!("&[{}]", pairs.join(", "))
        })
        .collect();
    writeln!(
        o,
        "/// Each group element as pairs of model values\nconst SYM_PERM: [&[(&str, &str)]; {}] = [{}];",
        perms.len(),
        perms.join(", ")
    )
    .unwrap();
    o.push_str(
        r#"
/// The group's elements as permutations of the arena's model values, built once
fn sym_perms() -> &'static [::warpspec_intern::Perm] {
    static P: std::sync::OnceLock<Vec<::warpspec_intern::Perm>> = std::sync::OnceLock::new();
    P.get_or_init(|| SYM_PERM.iter().map(|p| gm::perm_named(arena(), p)).collect())
}

/// The permuted handles of word `g` of element `k`'s image of `s`
#[inline(always)]
fn sym_dyn(s: &State, k: usize, g: usize) -> u64 {
    let mut x = 0u64;
    let mut i = SYM_DYN_AT[g] as usize;
    while i < SYM_DYN_AT[g + 1] as usize {
        let (sw, so, dof, c0, c1) = SYM_DYN[i];
        let mut on = true;
        let mut c = c0 as usize;
        while c < c1 as usize {
            let (cw, co, cwidth, codes) = SYM_COND[c];
            on &= (codes >> sym_field(s, cw, co, cwidth)) & 1 != 0;
            c += 1;
        }
        if on {
            let h = sym_field(s, sw, so, 32) as u32;
            x |= (gm::permute(arena(), h, &sym_perms()[k]) as u64) << dof;
        }
        i += 1;
    }
    x
}
"#,
    );
    o
}

/// `canon` factor by factor
const FACTORED: &str = r#"
/// The least of `s` and its images under the other elements of the SYMMETRY group, which
/// TLC fingerprints, found factor by factor: the group is the direct product of the factors,
/// whose images change disjoint bits and read none another changes, so each factor's least
/// image of what the factors before it left is the least image under the whole group. An
/// image is built a word at a time and dropped at the first word above the least so far.
/// Inlined because the GPU build allows no calls in the PTX
#[inline(always)]
pub fn canon(s: &State) -> State {
    let mut m = *s;
    let mut f = 0;
    while f < SYM_FACTORS {
        // the least image so far, which this factor's elements map
        let src = m;
        let mut k = SYM_FACTOR_AT[f] as usize;
        while k < SYM_FACTOR_AT[f + 1] as usize {
            let mut t = [0u64; W];
            // whether the image's words so far equal the least's
            let mut tie = true;
            let mut w = 0;
            while w < W {
                let g = k * W + w;
                let mut x = 0u64;
                let mut i = SYM_SHIFT_AT[g] as usize;
                while i < SYM_SHIFT_AT[g + 1] as usize {
                    let (sw, l, r, mask) = SYM_SHIFT[i];
                    x |= ((src[sw as usize] & mask) << l) >> r;
                    i += 1;
                }
                let mut i = SYM_LOOK_AT[g] as usize;
                while i < SYM_LOOK_AT[g + 1] as usize {
                    let (sw, so, width, dof, tab, c0, c1) = SYM_LOOK[i];
                    let mut on = true;
                    let mut c = c0 as usize;
                    while c < c1 as usize {
                        let (cw, co, cwidth, codes) = SYM_COND[c];
                        on &= (codes >> sym_field(&src, cw, co, cwidth)) & 1 != 0;
                        c += 1;
                    }
                    if on {
                        x |= SYM_TAB[tab as usize + sym_field(&src, sw, so, width) as usize] << dof;
                    }
                    i += 1;
                }
                t[w] = x;
                if tie {
                    if x > m[w] {
                        break;
                    }
                    tie = x == m[w];
                }
                w += 1;
            }
            // an image that stopped early is above the least; one equal to it changes nothing
            if !tie {
                m = t;
            }
            k += 1;
        }
        f += 1;
    }
    m
}

"#;

#[cfg(test)]
pub(crate) mod test_support {
    use super::{Image, Perm, R, components, group, images, independent};
    use crate::ty::Layout;
    use std::collections::HashMap;

    fn field(s: &[u64], w: usize, off: u32, width: u32) -> u64 {
        (s[w] >> off) & crate::stage::mask(width)
    }

    impl Image {
        /// The image of `s`, as `canon` builds it from the tables
        fn apply(&self, s: &[u64], flat: &[u64]) -> Vec<u64> {
            let mut t = vec![0u64; s.len()];
            for (&(w, sw, d), &m) in &self.shifts {
                let x = s[sw] & m;
                t[w] |= if d >= 0 {
                    x << d
                } else {
                    x >> d.unsigned_abs()
                };
            }
            for l in &self.looks {
                let on = l
                    .conds
                    .iter()
                    .all(|c| c.mask.wrapping_shr(field(s, c.w, c.off, c.width) as u32) & 1 != 0);
                if on {
                    let mut code = field(s, l.src.lo().w, l.src.lo().off, l.src.lo().width);
                    if let Some(hi) = l.src.hi() {
                        code |= field(s, hi.w, hi.off, hi.width) << l.src.lo().width;
                    }
                    let val = (flat[l.tab as usize + code as usize] >> l.dshr)
                        & crate::stage::mask(l.dst.width);
                    t[l.dst.w] |= val << l.dst.off;
                }
            }
            for (cnt, slots) in &self.sorts {
                let n = field(&t, cnt.w, cnt.off, cnt.width) as usize;
                let mut vals: Vec<u64> = slots
                    .iter()
                    .take(n)
                    .map(|q| field(&t, q.w, q.off, q.width))
                    .collect();
                vals.sort_unstable();
                for (i, q) in slots.iter().enumerate() {
                    let m = crate::stage::mask(q.width);
                    t[q.w] &= !(m << q.off);
                    if let Some(&v) = vals.get(i) {
                        t[q.w] |= (v & m) << q.off;
                    }
                }
            }
            t
        }
    }

    /// The least of `s` and its images under `elems`, compared word by word as `canon` does
    fn least(s: &[u64], elems: &[Image], flat: &[u64]) -> Vec<u64> {
        elems
            .iter()
            .map(|e| e.apply(s, flat))
            .fold(s.to_vec(), |m, t| m.min(t))
    }

    /// What [`differential`] found
    pub struct Differential {
        /// Whether `canon` finds the least image factor by factor
        pub factored: bool,
        /// States whose least image, found factor by factor, differs from the whole group's:
        /// zero whenever `factored` holds, and the reason it does not otherwise
        pub naive_misses: usize,
    }

    /// Checks `canon`'s tables for the group `gens` generates over `layout` against the
    /// group's orbits, enumerated in full: on the `reachable` states, the least image is the
    /// same from every member of the orbit; and on those and on `random` pseudo-random bit
    /// patterns over the bits the images write (which need not be states, but the proof of
    /// [`independent`] is over bits), when the group factors, the least image found factor by
    /// factor is the whole group's, bit for bit. Fails with the first state where either does
    /// not hold
    pub fn differential(
        layout: &Layout,
        gens: &[Perm],
        reachable: &[Vec<u64>],
        random: usize,
    ) -> R<Differential> {
        let ord = crate::stage::TlcOrder::default();
        let (mut tables, mut flat) = (HashMap::new(), Vec::new());
        let whole = images(layout, &group(gens)?, &ord, &mut tables, &mut flat)?;
        let factors: Vec<Vec<Image>> = components(gens)
            .iter()
            .map(|c| images(layout, &group(c)?, &ord, &mut tables, &mut flat))
            .collect::<R<_>>()?;
        let words = layout.words;
        let factored = factors.len() > 1 && independent(&factors, words);
        // the bits some image writes; every other bit is zero in a packed state
        let mut written = vec![0u64; words];
        for (same, moved, _) in whole.iter().map(|i| i.effect(words)) {
            for w in 0..words {
                written[w] |= same[w] | moved[w];
            }
        }
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let patterns: Vec<Vec<u64>> = (0..random)
            .map(|n| {
                // sparse patterns too, as states are mostly zero bits
                let thin = n % 2 == 0;
                written
                    .iter()
                    .map(|&m| {
                        let r = next();
                        m & if thin { r & next() & next() } else { r }
                    })
                    .collect()
            })
            .collect();
        let mut naive_misses = 0;
        for (n, s) in reachable.iter().chain(&patterns).enumerate() {
            let want = least(s, &whole, &flat);
            if n < reachable.len() {
                for g in &whole {
                    let other = least(&g.apply(s, &flat), &whole, &flat);
                    if other != want {
                        return Err(format!(
                            "{s:x?} and its image {:x?} have least images {want:x?} and {other:x?}",
                            g.apply(s, &flat)
                        ));
                    }
                }
            }
            let stepwise = factors.iter().fold(s.clone(), |m, f| least(&m, f, &flat));
            if stepwise != want {
                if factored {
                    return Err(format!(
                        "{s:x?}: least image {want:x?}, found factor by factor {stepwise:x?}"
                    ));
                }
                naive_misses += 1;
            }
        }
        Ok(Differential {
            factored,
            naive_misses,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{canon_src, generators, set_values_comparable};
    use crate::cv::{CV, Sym, Univ};
    use crate::stage::TlcOrder;
    use crate::ty::{Lay, Layout, Pos, Ty};
    use std::rc::Rc;

    /// f[a] and f[b] are sparse sets of integers with different bounds, so their slot keys
    /// encode a member differently; copying keys between them would give symmetric states
    /// different images, so the permutation must be refused
    #[test]
    fn symmetry_refuses_sparse_sets_with_different_encodings() {
        let sparse = |lo, hi| {
            Rc::new(Ty::Sparse {
                elem: Box::new(Ty::int_range(lo, hi)),
                cap: Some(1),
            })
        };
        let at = |w| Pos {
            id: w,
            w,
            off: 0,
            width: 14,
        };
        let key = |name: &str, t, w| {
            (
                CV::Model(name.into()),
                Lay::Sparse(t, at(w), vec![at(w + 1)]),
            )
        };
        let layout = |tb| Layout {
            vars: vec![(
                "f".into(),
                Lay::Fun(vec![key("a", sparse(0, 9999), 0), key("b", tb, 2)]),
            )],
            words: 4,
            table: Vec::new(),
            arena_temps: None,
        };
        let ord = TlcOrder::default();
        let group = generators(&[CV::Model("a".into()), CV::Model("b".into())]).unwrap();
        let err = canon_src(&layout(sparse(1, 10000)), &group, &ord)
            .expect_err("sparse sets of different encodings must be refused");
        assert!(
            err.contains("f[a]: its type differs from its symmetric image's"),
            "{err}"
        );
        // the same encoding at both keys copies slot by slot
        assert!(canon_src(&layout(sparse(0, 9999)), &group, &ord).is_ok());
    }

    #[test]
    fn symmetry_refuses_incomparable_types_and_keeps_comparable_ones() {
        let ord = TlcOrder::default();
        let group = generators(&[CV::Model("p1".into()), CV::Model("p2".into())]).unwrap();
        let pos = |w, width| Pos {
            id: w,
            w,
            off: 0,
            width,
        };

        // 1. Moved enum mixing incomparable values (a_1 vs b_1, FALSE vs 0) must be refused.
        let bad_enum = Rc::new(Univ::new(vec![
            CV::Model("a_1".into()),
            CV::Model("b_1".into()),
        ]));
        let fun_enum = |u: Rc<Univ>| Layout {
            vars: vec![(
                "x".into(),
                Lay::Fun(vec![
                    (
                        CV::Model("p1".into()),
                        Lay::Leaf(pos(0, 1), Ty::Enum(u.clone())),
                    ),
                    (CV::Model("p2".into()), Lay::Leaf(pos(1, 1), Ty::Enum(u))),
                ]),
            )],
            words: 2,
            table: Vec::new(),
            arena_temps: None,
        };
        let err = canon_src(&fun_enum(bad_enum), &group, &ord)
            .expect_err("differently-typed model values under moved keys must be refused");
        assert!(err.contains("incomparable"), "{err}");

        // Same-type model values under moved keys remain allowed.
        let ok_enum = Rc::new(Univ::new(vec![
            CV::Model("a_1".into()),
            CV::Model("a_2".into()),
        ]));
        assert!(canon_src(&fun_enum(ok_enum), &group, &ord).is_ok());

        // 2. Moved Lay::Map with incomparable key universe ({FALSE, 0}) must be refused.
        let bad_keys = Rc::new(Univ::new(vec![CV::Bool(false), CV::Int(0)]));
        let fun_map = |keys: Rc<Univ>| Layout {
            vars: vec![(
                "x".into(),
                Lay::Fun(vec![
                    (
                        CV::Model("p1".into()),
                        Lay::Map {
                            keys: keys.clone(),
                            dom: vec![pos(0, 2)],
                            vals: vec![pos(1, 0), pos(2, 0)],
                            val: Ty::int_range(1, 1),
                        },
                    ),
                    (
                        CV::Model("p2".into()),
                        Lay::Map {
                            keys,
                            dom: vec![pos(3, 2)],
                            vals: vec![pos(4, 0), pos(5, 0)],
                            val: Ty::int_range(1, 1),
                        },
                    ),
                ]),
            )],
            words: 6,
            table: Vec::new(),
            arena_temps: None,
        };
        let err = canon_src(&fun_map(bad_keys), &group, &ord)
            .expect_err("moved map with mixed Bool/Int keys must be refused");
        assert!(err.contains("incomparable"), "{err}");

        // Map with uniform integer keys remains allowed.
        let ok_keys = Rc::new(Univ::new(vec![CV::Int(0), CV::Int(1)]));
        assert!(canon_src(&fun_map(ok_keys), &group, &ord).is_ok());

        // 3. Moved Lay::Set with incomparable universe ({FALSE, 0}) must be refused.
        let bad_set = Rc::new(Univ::new(vec![CV::Bool(false), CV::Int(0)]));
        let fun_set = Layout {
            vars: vec![(
                "x".into(),
                Lay::Fun(vec![
                    (
                        CV::Model("p1".into()),
                        Lay::Set(bad_set.clone(), vec![pos(0, 2)]),
                    ),
                    (CV::Model("p2".into()), Lay::Set(bad_set, vec![pos(1, 2)])),
                ]),
            )],
            words: 2,
            table: Vec::new(),
            arena_temps: None,
        };
        let err = canon_src(&fun_set, &group, &ord)
            .expect_err("moved bitset with mixed Bool/Int universe must be refused");
        assert!(err.contains("incomparable"), "{err}");

        // 4. Fixed variable outside the symmetry group holding mixed values stays allowed.
        let fixed_mixed = Layout {
            vars: vec![
                (
                    "fixed".into(),
                    Lay::Leaf(
                        pos(0, 1),
                        Ty::Enum(Rc::new(Univ::new(vec![CV::Bool(false), CV::Int(0)]))),
                    ),
                ),
                (
                    "p".into(),
                    Lay::Leaf(
                        pos(1, 1),
                        Ty::Enum(Rc::new(Univ::new(vec![
                            CV::Model("p1".into()),
                            CV::Model("p2".into()),
                        ]))),
                    ),
                ),
            ],
            words: 2,
            table: Vec::new(),
            arena_temps: None,
        };
        assert!(canon_src(&fixed_mixed, &group, &ord).is_ok());

        // 5. Moved Lay::Fun with incomparable domain keys (typed model vs int) must be refused.
        let typed_group = super::group(&[super::Perm::from([
            ("a_1".into(), "a_2".into()),
            ("a_2".into(), "a_1".into()),
        ])])
        .unwrap();
        let bad_fun_dom = Layout {
            vars: vec![(
                "x".into(),
                Lay::Fun(vec![
                    (
                        CV::Model("a_1".into()),
                        Lay::Leaf(pos(0, 2), Ty::int_range(1, 2)),
                    ),
                    (
                        CV::Model("a_2".into()),
                        Lay::Leaf(pos(1, 2), Ty::int_range(1, 2)),
                    ),
                    (CV::Int(0), Lay::Leaf(pos(2, 2), Ty::int_range(3, 3))),
                ]),
            )],
            words: 3,
            table: Vec::new(),
            arena_temps: None,
        };
        let err = canon_src(&bad_fun_dom, &typed_group, &ord)
            .expect_err("moved function with mixed typed-model and int keys must be refused");
        assert!(err.contains("incomparable"), "{err}");

        // 6. TypeOK set comparability helper for Ty::Dyn variables (including symmetry closure).
        let swap_p = vec![super::Perm::from([
            ("p1".into(), "p2".into()),
            ("p2".into(), "p1".into()),
        ])];
        let swap_ab = vec![super::Perm::from([
            ("a_1".into(), "b_1".into()),
            ("b_1".into(), "a_1".into()),
        ])];
        let swap_aa = vec![super::Perm::from([
            ("a_1".into(), "a_2".into()),
            ("a_2".into(), "a_1".into()),
        ])];
        assert!(set_values_comparable(
            &CV::Sym(Box::new(Sym::Seq(CV::Sym(Box::new(Sym::Seq(CV::Sym(
                Box::new(Sym::Nat),
            ))))))),
            &swap_p,
            &ord
        ));
        assert!(set_values_comparable(
            &CV::Sym(Box::new(Sym::Seq(CV::Set(vec![
                CV::Model("p1".into()),
                CV::Model("p2".into()),
            ])))),
            &swap_p,
            &ord
        ));
        assert!(!set_values_comparable(
            &CV::Set(vec![CV::Bool(false), CV::Int(0)]),
            &swap_p,
            &ord
        ));
        assert!(
            !set_values_comparable(
                &CV::Sym(Box::new(Sym::Seq(CV::Set(vec![CV::Model("a_1".into())])))),
                &swap_ab,
                &ord
            ),
            "closure of {{a_1}} under a_1 <-> b_1 contains incomparable typed model values"
        );
        assert!(set_values_comparable(
            &CV::Sym(Box::new(Sym::Seq(CV::Set(vec![CV::Model("a_1".into())])))),
            &swap_aa,
            &ord
        ));
    }
}
