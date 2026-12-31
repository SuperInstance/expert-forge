//! Expert-surgery operations on top of the gguf-mmap writer primitives.
//!
//! Two journal methods, honestly labeled in every report:
//!
//! * `repack` — [`gguf_mmap::GgufFile::repack`] with a [`gguf_mmap::RepackEdits`]
//!   list. Used by `glue`: expert *replacement* keeps every directory entry
//!   (dims/dtype unchanged), so the shipped reopen-validate gate applies
//!   verbatim, with `FromTensor` stream-copy for split layouts.
//! * `write_gguf-rewrite` — rebuild the container through the same crate's
//!   public writer ([`gguf_mmap::write_gguf`], the family fixture writer),
//!   which is the only writer path that can *shrink* dims (packed expert axis,
//!   router columns). Extract and prune need exactly that: keeping 2 of 128
//!   experts means `dims[2]=2`, and repack by contract keeps the directory
//!   entry. The rewrite runs its own gate mirroring the repack gate (reopen,
//!   table compare, `validate()`, spot digests) before renaming the `.part`
//!   file into place, so an inconsistent model never appears at the output
//!   path.
//!
//! Both methods keep the expert-count contradiction discipline: metadata is
//! rewritten in the same pass as the tensor table, and the gate refuses to
//! ship when dims and metadata disagree.

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use fleet_cell::json::Value as J;
use gguf_mmap::{write_gguf, GgufFile, GgufSpec, Journal, RepackEdits, RepackError, SpecTensor, TensorSource, Value};

use crate::quant::{self, Agg, QKind};
use crate::report::utc_now;
use crate::scan::{census, classify, Census, Pattern, Role};

/// Everything that can go wrong in an operation, mapped to fleet exit codes
/// (0 ok / 1 findings / 2 error / 3 refusal).
#[derive(Debug)]
pub enum ForgeError {
    /// Usage or input problem the caller must fix (exit 2).
    Usage(String),
    /// A safety guard refused the operation: thermal, RAM, disk (exit 3).
    Refused(String),
    /// A verification/consistency gate failed after work started (exit 2).
    Gate(String),
    /// Container read/write error from gguf-mmap (exit 2).
    Gguf(gguf_mmap::Error),
    /// Repack error from gguf-mmap (exit 2).
    Repack(RepackError),
    /// Plain IO (exit 2).
    Io(std::io::Error),
    /// Witness (cell/tape) assembly failure (exit 2).
    Witness(String),
}

impl std::fmt::Display for ForgeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ForgeError::Usage(s) => write!(f, "{s}"),
            ForgeError::Refused(s) => write!(f, "refused: {s}"),
            ForgeError::Gate(s) => write!(f, "gate failed: {s}"),
            ForgeError::Gguf(e) => write!(f, "{e}"),
            ForgeError::Repack(e) => write!(f, "{e}"),
            ForgeError::Io(e) => write!(f, "{e}"),
            ForgeError::Witness(s) => write!(f, "witness: {s}"),
        }
    }
}

impl std::error::Error for ForgeError {}

impl From<gguf_mmap::Error> for ForgeError {
    fn from(e: gguf_mmap::Error) -> Self {
        ForgeError::Gguf(e)
    }
}

impl From<RepackError> for ForgeError {
    fn from(e: RepackError) -> Self {
        ForgeError::Repack(e)
    }
}

impl From<std::io::Error> for ForgeError {
    fn from(e: std::io::Error) -> Self {
        ForgeError::Io(e)
    }
}

/// Result alias for forge operations.
pub type ForgeResult<T> = std::result::Result<T, ForgeError>;

/// SHA-256 of a whole file, chunked (bounded memory), plus file size.
pub fn sha256_file(path: &Path) -> std::io::Result<(String, u64)> {
    use gguf_mmap::Sha256;
    let mut f = fs::File::open(path)?;
    let size = f.metadata()?.len();
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 4 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h = h.update(&buf[..n]);
    }
    Ok((h.finish_hex(), size))
}

/// The witness payload every op produces, before `expert-forge/v1` wrapping.
#[derive(Debug)]
pub struct OpOutcome {
    /// Operation name.
    pub op: &'static str,
    /// Input file witness objects (path, sha256, structure summary).
    pub inputs: Vec<J>,
    /// What the op selected (kept experts, pattern, router handling, ...).
    pub selection: J,
    /// Output file witness (path, sha256, size, counts).
    pub output: J,
    /// Journal: method + repack report or rewrite manifest.
    pub journal: J,
    /// Honest boundary notes attached to this outcome.
    pub honesty: Vec<String>,
}

/// Base honesty notes every op carries.
pub fn base_honesty() -> Vec<String> {
    vec![
        "expert-forge 0.1.0 does NOT compute importance scores; prune consumes caller-supplied scores (ranking/ablation is experiment #13 territory)".into(),
        "produced files are gated by reparse + validate + digest checks, not by a llama.cpp generation smoke (separate witness step)".into(),
    ]
}

fn expert_axis_meta(n: u64) -> J {
    J::num_u(n)
}

/// Uniform expert count over all layers, or a Usage error.
pub fn uniform_experts(c: &Census) -> ForgeResult<usize> {
    if c.layers.is_empty() {
        return Err(ForgeError::Usage("no MoE expert tensors found in this file".into()));
    }
    let n = c.layers[0]
        .n_experts
        .ok_or_else(|| ForgeError::Usage(format!("layer {} has no usable expert evidence", c.layers[0].layer)))?;
    for l in &c.layers[1..] {
        if l.n_experts != Some(n) {
            return Err(ForgeError::Usage(format!(
                "expert count is not uniform (layer {} has {:?}, layer {} has {:?}); 0.1.0 applies one selection to every layer",
                c.layers[0].layer, c.layers[0].n_experts, l.layer, l.n_experts
            )));
        }
    }
    Ok(n)
}

/// Map a split-layout representative name (`blk.N.ffn_gate_exps.0.weight`) to
/// the tensor of expert `idx`; errors when the name is not split-shaped.
fn expert_name(rep: &str, idx: usize) -> ForgeResult<String> {
    let parts: Vec<&str> = rep.split('.').collect();
    if parts.len() < 4 || parts[3].parse::<usize>().is_err() {
        return Err(ForgeError::Usage(format!("{rep}: not a split expert tensor name")));
    }
    let mut owned: Vec<String> = parts.iter().map(|s| s.to_string()).collect();
    owned[3] = idx.to_string();
    Ok(owned.join("."))
}

/// One tensor digest row for manifests.
fn tensor_row(name: &str, dims: &[u64], dtype_code: u32, offset: u64, byte_len: u64, sha: &str) -> J {
    J::obj(vec![
        ("name", J::Str(name.to_string())),
        ("dims", J::Arr(dims.iter().map(|d| J::num_u(*d)).collect())),
        ("dtype_code", J::num_u(dtype_code as u64)),
        ("offset", J::num_u(offset)),
        ("byte_len", J::num_u(byte_len)),
        ("sha256", J::Str(sha.to_string())),
    ])
}

fn provenance_meta(meta: &mut Vec<(String, Value)>, op: &str, surgery: &str, source_shas: &[String]) {
    for k in ["expert-forge.op", "expert-forge.surgery", "expert-forge.source_sha256", "expert-forge.timestamp_utc"] {
        meta.retain(|(mk, _)| mk != k);
    }
    meta.push(("expert-forge.op".into(), Value::Str(op.into())));
    meta.push(("expert-forge.surgery".into(), Value::Str(surgery.into())));
    meta.push(("expert-forge.source_sha256".into(), Value::Str(source_shas.join(",").into())));
    meta.push(("expert-forge.timestamp_utc".into(), Value::Str(utc_now().into())));
}

/// One layer's shrink selection inside a rewrite plan.
#[derive(Clone, Debug)]
pub struct ShrinkPlan {
    /// Layer index (`blk.N`).
    pub layer: u32,
    /// Experts the layer has (observed).
    pub n: usize,
    /// Experts kept, ascending, renumbered to `0..keep.len()-1`.
    pub keep: Vec<usize>,
    /// How this layer stores experts.
    pub pattern: Pattern,
    /// Provenance of the decision: `uniform` (flat list, 0.1 semantics),
    /// `roster` (per-layer entry), `flat` (roster file absent-layer fallback
    /// to `--scores`) or `untouched` (absent layers keep all experts).
    pub origin: &'static str,
}

/// Policy for MoE layers that no roster entry names.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AbsentPolicy {
    /// Leave the layer byte-untouched (all experts kept). **Default in
    /// 0.2.0** — the prune-demo's loud limit was extrapolating one layer's
    /// evidence to every layer; untouched is the non-extrapolating choice.
    Untouched,
    /// Fall back to the flat `--scores` + `--keep-top` selection (explicit
    /// `--absent flat`; requires both).
    Flat,
}

impl AbsentPolicy {
    /// Stable snake_case tag.
    pub fn as_str(self) -> &'static str {
        match self {
            AbsentPolicy::Untouched => "untouched",
            AbsentPolicy::Flat => "flat",
        }
    }
}

/// Uniform expert count over all layers, or a Usage error. Still used by the
/// 0.1-style flat prune (`--scores` without `--rosters`).
pub fn flat_uniform(c: &Census) -> ForgeResult<usize> {
    let n = uniform_experts(c)?;
    for l in &c.layers[1..] {
        if l.pattern != c.layers[0].pattern {
            return Err(ForgeError::Usage("mixed packed/split layouts in one file: a flat uniform roster is ambiguous, use --rosters".into()));
        }
    }
    Ok(n)
}

/// EXTRACT / PRUNE (0.1 flat semantics): rebuild keeping `keep` experts in
/// EVERY MoE layer. Delegates to the per-layer engine with a uniform plan.
pub fn shrink_file(
    input: &Path,
    output: &Path,
    keep: &[usize],
    op: &'static str,
    selection_extra: Vec<(&'static str, J)>,
    spot_all: bool,
    max_ram_bytes: u64,
) -> ForgeResult<OpOutcome> {
    let g = GgufFile::open(input)?;
    let c = census(&g);
    let n = flat_uniform(&c)?;
    let mut keep: Vec<usize> = keep.to_vec();
    keep.sort_unstable();
    keep.dedup();
    if keep.is_empty() {
        return Err(ForgeError::Usage("no experts kept".into()));
    }
    if let Some(&bad) = keep.iter().find(|e| **e >= n) {
        return Err(ForgeError::Usage(format!("expert {bad} is out of range (file has experts 0..{n})")));
    }
    let plans: Vec<ShrinkPlan> = c.layers.iter().map(|l| ShrinkPlan { layer: l.layer, n, keep: keep.clone(), pattern: l.pattern, origin: "uniform" }).collect();
    shrink_file_planned(input, output, &plans, "flat", op, selection_extra, spot_all, max_ram_bytes)
}

/// Build per-layer plans from a parsed roster map (0.2 headline: the
/// prune-demo proved one-layer evidence must not be extrapolated uniformly).
pub fn build_roster_plans(
    c: &Census,
    rosters: &RosterMap,
    absent: AbsentPolicy,
    flat: Option<(&BTreeMap<usize, f64>, usize)>,
    default_top: Option<usize>,
) -> ForgeResult<Vec<ShrinkPlan>> {
    if c.layers.is_empty() {
        return Err(ForgeError::Usage("no MoE expert tensors found in this file".into()));
    }
    if let Some(unknown) = rosters.keys().find(|k| !c.layers.iter().any(|l| l.layer == **k)) {
        let known: Vec<u32> = c.layers.iter().map(|l| l.layer).collect();
        return Err(ForgeError::Usage(format!("rosters name unknown layer {unknown} (file MoE layers: {known:?})")));
    }
    let mut plans = Vec::new();
    for l in &c.layers {
        let n = l.n_experts.ok_or_else(|| ForgeError::Usage(format!("layer {} has no usable expert evidence", l.layer)))?;
        let (keep, origin) = match rosters.get(&l.layer) {
            None => match absent {
                AbsentPolicy::Untouched => ((0..n).collect::<Vec<_>>(), "untouched"),
                AbsentPolicy::Flat => {
                    let (scores, k) = flat.ok_or_else(|| ForgeError::Usage(format!("layer {} has no roster and --absent flat needs --scores + --keep-top", l.layer)))?;
                    (roster_top_k(scores, k, n, l.layer)?, "flat")
                }
            },
            Some(e) => {
                if e.keep_all {
                    ((0..n).collect::<Vec<_>>(), "roster")
                } else if let Some(keep) = &e.keep {
                    let mut v = keep.clone();
                    v.sort_unstable();
                    v.dedup();
                    if v.is_empty() {
                        return Err(ForgeError::Usage(format!("roster layer {}: keep list is empty", l.layer)));
                    }
                    if let Some(&bad) = v.iter().find(|x| **x >= n) {
                        return Err(ForgeError::Usage(format!("roster layer {}: expert {bad} out of range (layer has 0..{n})", l.layer)));
                    }
                    (v, "roster")
                } else if let Some(sc) = &e.scores {
                    let k = e.keep_top.or(default_top).ok_or_else(|| ForgeError::Usage(format!("roster layer {}: scores given but no keep_top (set it per entry or pass --keep-top as the default)", l.layer)));
                    let k = match k {
                        Ok(k) => k,
                        Err(e) => return Err(e),
                    };
                    (roster_top_k(sc, k, n, l.layer)?, "roster")
                } else {
                    return Err(ForgeError::Usage(format!("roster layer {}: entry has none of keep / scores / keep_all", l.layer)));
                }
            }
        };
        plans.push(ShrinkPlan { layer: l.layer, n, keep, pattern: l.pattern, origin });
    }
    Ok(plans)
}

fn roster_top_k(scores: &BTreeMap<usize, f64>, k: usize, n: usize, layer: u32) -> ForgeResult<Vec<usize>> {
    let missing: Vec<usize> = (0..n).filter(|i| !scores.contains_key(i)).collect();
    if !missing.is_empty() {
        return Err(ForgeError::Usage(format!("roster layer {layer}: scores must cover every expert 0..{n}; missing {missing:?}")));
    }
    if k == 0 || k > n {
        return Err(ForgeError::Usage(format!("roster layer {layer}: keep_top {k} out of range (layer has {n} experts)")));
    }
    Ok(top_k(scores, k))
}

/// EXTRACT / PRUNE / roster engine: rebuild the container per `plans`.
/// Router matrices and router/expert biases are column-shrunk to the kept set
/// of their OWN layer; layers whose plan keeps every expert are copied
/// verbatim; `*.expert_count` metadata is rewritten when every layer ends up
/// with the same kept count, and REMOVED (never left lying) when kept counts
/// differ — a scalar cannot describe a mixed roster, and llama.cpp cannot load
/// one either (honesty note carries the warning).
pub fn shrink_file_planned(
    input: &Path,
    output: &Path,
    plans: &[ShrinkPlan],
    roster_mode: &'static str,
    op: &'static str,
    selection_extra: Vec<(&'static str, J)>,
    spot_all: bool,
    max_ram_bytes: u64,
) -> ForgeResult<OpOutcome> {
    if plans.is_empty() || plans.iter().any(|p| p.keep.is_empty()) {
        return Err(ForgeError::Usage("every planned layer must keep at least one expert".into()));
    }
    let g = GgufFile::open(input)?;
    let c = census(&g);
    let by_layer: BTreeMap<u32, &ShrinkPlan> = plans.iter().map(|p| (p.layer, p)).collect();
    if c.layers.len() != plans.len() || c.layers.iter().any(|l| !by_layer.contains_key(&l.layer)) {
        return Err(ForgeError::Usage("plan does not cover exactly the file's MoE layers".into()));
    }
    let counts: Vec<usize> = plans.iter().map(|p| p.keep.len()).collect();
    let uniform_count = counts.iter().all(|x| *x == counts[0]);
    let k_all = counts[0];
    let (in_sha, in_size) = sha256_file(input)?;

    // --- metadata ---
    let mut meta: Vec<(String, Value)> = g.metadata().to_vec();
    let mut updated_keys = Vec::new();
    let mut removed_keys = Vec::new();
    if uniform_count {
        for (key, v) in meta.iter_mut() {
            if key.ends_with("expert_count") && v.as_u64().is_some() {
                *v = crate::scan::remap_int(v, k_all as u64);
                updated_keys.push(key.clone());
            }
        }
    } else {
        meta.retain(|(key, v)| {
            let drop = key.ends_with("expert_count") && v.as_u64().is_some();
            if drop {
                removed_keys.push(key.clone());
            }
            !drop
        });
    }
    let surgery = describe_plans(plans, roster_mode, op, c.layers.len());
    provenance_meta(&mut meta, op, &surgery, &[in_sha.clone()]);
    let alignment = meta.iter().find(|(k, _)| k == "general.alignment").and_then(|(_, v)| v.as_u64());

    // --- tensor table rebuild ---
    let mut plan: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let mut dropped_tensors = 0usize;
    let mut staged_bytes = 0u64;
    for t in g.tensors() {
        let cl = match classify(&t.name) {
            Some(x) => x,
            None => {
                let data = g.read_tensor_bytes(t)?;
                staged_bytes += data.len() as u64;
                plan.push((t.name.clone(), t.dims.clone(), t.dtype.code, data));
                continue;
            }
        };
        let sp = by_layer.get(&cl.layer).expect("plan covers every MoE layer");
        let n = sp.n;
        let keep: &[usize] = &sp.keep;
        let k = keep.len();
        let untouched = k == n && keep.iter().enumerate().all(|(i, e)| *e == i);
        match (cl.role, cl.expert, sp.pattern) {
            (role, None, Pattern::Packed3D) if role.is_expert_weight() => {
                if untouched {
                    let data = g.read_tensor_bytes(t)?;
                    staged_bytes += data.len() as u64;
                    plan.push((t.name.clone(), t.dims.clone(), t.dtype.code, data));
                    continue;
                }
                if t.n_dims() != 3 || t.dims[2] as usize != n {
                    return Err(ForgeError::Usage(format!("{}: packed expert axis {:?} contradicts layer expert count {n}", t.name, t.dims)));
                }
                let total = t.byte_len().ok_or_else(|| ForgeError::Usage(format!("{}: unknown dtype", t.name)))?;
                let bpe = total / n as u64;
                if bpe * n as u64 != total {
                    return Err(ForgeError::Usage(format!("{}: tensor bytes not evenly divisible by expert count", t.name)));
                }
                let mut data = Vec::with_capacity(bpe as usize * k);
                for &e in keep {
                    data.extend_from_slice(&g.read_tensor_chunk(t, e as u64 * bpe, bpe as usize)?);
                }
                let mut dims = t.dims.clone();
                dims[2] = k as u64;
                staged_bytes += data.len() as u64;
                plan.push((t.name.clone(), dims, t.dtype.code, data));
            }
            (role, Some(idx), Pattern::PerExpert) if role.is_expert_weight() => {
                if untouched {
                    let data = g.read_tensor_bytes(t)?;
                    staged_bytes += data.len() as u64;
                    plan.push((t.name.clone(), t.dims.clone(), t.dtype.code, data));
                    continue;
                }
                let pos = match keep.binary_search(&idx) {
                    Ok(p) => p,
                    Err(_) => {
                        dropped_tensors += 1;
                        continue;
                    }
                };
                let new_name = expert_name(&t.name, pos)?;
                let data = g.read_tensor_bytes(t)?;
                staged_bytes += data.len() as u64;
                plan.push((new_name, t.dims.clone(), t.dtype.code, data));
            }
            (Role::Router, None, _) => {
                if untouched {
                    let data = g.read_tensor_bytes(t)?;
                    staged_bytes += data.len() as u64;
                    plan.push((t.name.clone(), t.dims.clone(), t.dtype.code, data));
                    continue;
                }
                if t.n_dims() != 2 || t.dims[1] as usize != n {
                    return Err(ForgeError::Usage(format!("{}: router dims {:?} contradict expert count {n}", t.name, t.dims)));
                }
                let total = t.byte_len().ok_or_else(|| ForgeError::Usage(format!("{}: unknown dtype", t.name)))?;
                let col = total / n as u64;
                if col * n as u64 != total {
                    return Err(ForgeError::Usage(format!("{}: router bytes not divisible by expert count", t.name)));
                }
                let mut data = Vec::with_capacity(col as usize * k);
                for &e in keep {
                    data.extend_from_slice(&g.read_tensor_chunk(t, e as u64 * col, col as usize)?);
                }
                let mut dims = t.dims.clone();
                dims[1] = k as u64;
                staged_bytes += data.len() as u64;
                plan.push((t.name.clone(), dims, t.dtype.code, data));
            }
            (role @ (Role::RouterBias | Role::ExpertBias), None, _) => {
                if untouched {
                    let data = g.read_tensor_bytes(t)?;
                    staged_bytes += data.len() as u64;
                    plan.push((t.name.clone(), t.dims.clone(), t.dtype.code, data));
                    continue;
                }
                if t.n_dims() != 1 || t.dims[0] as usize != n {
                    return Err(ForgeError::Usage(format!("{}: {} axis {:?} contradicts expert count {n}", t.name, role.as_str(), t.dims)));
                }
                let total = t.byte_len().ok_or_else(|| ForgeError::Usage(format!("{}: unknown dtype", t.name)))?;
                let el = total / n as u64;
                if el * n as u64 != total {
                    return Err(ForgeError::Usage(format!("{}: bias bytes not divisible by expert count", t.name)));
                }
                let mut data = Vec::with_capacity(el as usize * k);
                for &e in keep {
                    data.extend_from_slice(&g.read_tensor_chunk(t, e as u64 * el, el as usize)?);
                }
                let mut dims = t.dims.clone();
                dims[0] = k as u64;
                staged_bytes += data.len() as u64;
                plan.push((t.name.clone(), dims, t.dtype.code, data));
            }
            _ => {
                let data = g.read_tensor_bytes(t)?;
                staged_bytes += data.len() as u64;
                plan.push((t.name.clone(), t.dims.clone(), t.dtype.code, data));
            }
        }
    }

    if max_ram_bytes > 0 && staged_bytes > max_ram_bytes {
        return Err(ForgeError::Refused(format!(
            "rewrite needs {} MiB of tensor data in RAM, above --max-ram-mib {} (keeping fewer experts shrinks the output; raise the limit deliberately)",
            staged_bytes / (1 << 20),
            max_ram_bytes / (1 << 20)
        )));
    }

    let digests: Vec<(String, Vec<u64>, u32, u64, String)> = plan
        .iter()
        .map(|(name, dims, code, data)| (name.clone(), dims.clone(), *code, data.len() as u64, gguf_mmap::sha256_hex(data)))
        .collect();

    let spec = GgufSpec {
        version: g.version(),
        alignment,
        metadata: meta,
        tensors: plan
            .into_iter()
            .map(|(name, dims, code, data)| SpecTensor { name, dims, dtype: gguf_mmap::DType::new(code), data })
            .collect(),
    };

    let part = part_path(output);
    write_gguf(&part, &spec)?;
    let (spot, offsets, data_start, out_size) = verify_rewrite(&part, &digests, spot_all).map_err(ForgeError::Gate)?;
    let (out_sha, _) = sha256_file(&part)?;
    fs::rename(&part, output)?;

    let rows: Vec<J> = digests
        .iter()
        .zip(offsets.iter())
        .map(|((name, dims, code, bl, sha), off)| tensor_row(name, dims, *code, *off, *bl, sha))
        .collect();
    let n_rows = rows.len();

    let per_layer: Vec<J> = plans
        .iter()
        .map(|p| {
            J::obj(vec![
                ("layer", J::num_u(p.layer as u64)),
                ("key", J::Str(format!("blk.{}", p.layer))),
                ("pattern", J::Str(p.pattern.as_str().to_string())),
                ("original_experts", J::num_u(p.n as u64)),
                ("kept_experts", J::Arr(p.keep.iter().map(|e| J::num_u(*e as u64)).collect())),
                ("kept_count", J::num_u(p.keep.len() as u64)),
                ("origin", J::Str(p.origin.to_string())),
            ])
        })
        .collect();

    let all_same_keep = plans.iter().all(|p| p.keep == plans[0].keep);
    let mut sel_pairs: Vec<(String, J)> = vec![
        ("kept_experts".into(), if all_same_keep { J::Arr(plans[0].keep.iter().map(|e| J::num_u(*e as u64)).collect()) } else { J::Null }),
        ("kept_count".into(), if uniform_count { J::num_u(k_all as u64) } else { J::Null }),
        ("kept_counts_mixed".into(), J::Bool(!uniform_count)),
        ("original_experts".into(), if plans.iter().all(|p| p.n == plans[0].n) { J::num_u(plans[0].n as u64) } else { J::Null }),
        ("pattern".into(), if plans.iter().all(|p| p.pattern == plans[0].pattern) { J::Str(plans[0].pattern.as_str().to_string()) } else { J::Str("mixed".into()) }),
        ("moe_layers".into(), expert_axis_meta(plans.len() as u64)),
        ("roster_mode".into(), J::Str(roster_mode.to_string())),
        ("untouched_layers".into(), J::Arr(plans.iter().filter(|p| p.origin == "untouched").map(|p| J::num_u(p.layer as u64)).collect())),
        ("router_handling".into(), J::Str("column-shrunk per layer to that layer's kept experts, same order; untouched layers keep full router columns".into())),
        ("expert_count_metadata".into(), J::Arr(updated_keys.iter().map(|s| J::Str(s.clone())).collect())),
        ("expert_count_metadata_removed".into(), J::Arr(removed_keys.iter().map(|s| J::Str(s.clone())).collect())),
        ("tensors_dropped".into(), expert_axis_meta(dropped_tensors as u64)),
        ("per_layer".into(), J::Arr(per_layer)),
    ];
    sel_pairs.extend(selection_extra.into_iter().map(|(a, b)| (a.to_string(), b)));

    let journal = J::obj(vec![
        ("method", J::Str("write_gguf-rewrite".into())),
        ("reason", J::Str("per-expert shrink changes tensor dims; gguf-mmap 0.3 repack keeps directory entries, so the rewrite path uses the same crate's public writer + a mirrored reopen-validate gate".into())),
        ("rewrite_manifest", J::obj(vec![
            ("input_tensor_count", expert_axis_meta(g.tensor_count() as u64)),
            ("output_tensor_count", expert_axis_meta(n_rows as u64)),
            ("input_size_bytes", J::num_u(in_size)),
            ("file_size", J::num_u(out_size)),
            ("data_start", J::num_u(data_start)),
            ("alignment", J::num_u(g.alignment())),
            ("verified", J::Bool(true)),
            ("spot_checked", expert_axis_meta(spot as u64)),
            ("validate_warnings", J::Arr(vec![])),
            ("output_sha256", J::Str(out_sha.clone())),
            ("tensors", J::Arr(rows)),
        ])),
    ]);

    let output_obj = J::obj(vec![
        ("path", J::Str(output.display().to_string())),
        ("size_bytes", J::num_u(out_size)),
        ("sha256", J::Str(out_sha)),
        ("tensor_count", expert_axis_meta(n_rows as u64)),
        ("expert_count", if uniform_count { J::num_u(k_all as u64) } else { J::Null }),
        ("verified", J::Bool(true)),
    ]);

    let inputs = vec![J::obj(vec![
        ("path", J::Str(input.display().to_string())),
        ("size_bytes", J::num_u(in_size)),
        ("sha256", J::Str(in_sha)),
        ("architecture", c.architecture.clone().map(J::Str).unwrap_or(J::Null)),
        ("tensor_count", expert_axis_meta(c.tensor_count as u64)),
        ("expert_count_meta", J::Arr(c.expert_count_meta.iter().map(|(kk, nn)| J::obj(vec![("key", J::Str(kk.clone())), ("value", J::num_u(*nn))])).collect())),
        ("pattern", J::Str(if plans.iter().all(|p| p.pattern == plans[0].pattern) { plans[0].pattern.as_str().to_string() } else { "mixed".into() })),
        ("moe_layers", expert_axis_meta(c.layers.len() as u64)),
        ("pre_existing_mismatches", J::Arr(c.mismatches.iter().map(|s| J::Str(s.clone())).collect())),
    ])];

    let mut honesty = base_honesty();
    honesty.push(format!(
        "rewrite staged {} MiB of tensor data in RAM; roster mode: {roster_mode}; {} MoE layers addressed individually",
        staged_bytes / (1 << 20),
        plans.len()
    ));
    if !uniform_count {
        honesty.push("kept expert counts DIFFER per layer, so *.expert_count metadata was REMOVED (a scalar cannot describe it) — llama.cpp assumes a uniform expert count and will refuse this container; mixed-count files are for per-layer experimentation and evidence, not serving".into());
    }
    if roster_mode == "rosters" {
        honesty.push("layers absent from the roster kept ALL experts (untouched) unless --absent flat was passed — no silent cross-layer extrapolation".into());
    }

    Ok(OpOutcome { op, inputs, selection: J::Obj(sel_pairs), output: output_obj, journal, honesty })
}

fn describe_plans(plans: &[ShrinkPlan], roster_mode: &str, op: &str, n_layers: usize) -> String {
    let counts: Vec<usize> = plans.iter().map(|p| p.keep.len()).collect();
    if roster_mode == "flat" {
        format!("{op}: kept experts {:?} of {}, uniformly across {n_layers} MoE layers", plans[0].keep, plans[0].n)
    } else if counts.iter().all(|c| *c == counts[0]) && plans.iter().all(|p| p.keep == plans[0].keep) {
        format!("{op}: per-layer rosters agreeing on one kept set {:?} across {} layers", plans[0].keep, plans.len())
    } else {
        let mut s = format!("{op}: per-layer rosters across {} layers (", plans.len());
        for (i, p) in plans.iter().enumerate() {
            if i > 0 {
                s.push_str("; ");
            }
            s.push_str(&format!("blk.{} keep {}/{} via {}", p.layer, p.keep.len(), p.n, p.origin));
        }
        s.push(')');
        s
    }
}

fn part_path(out: &Path) -> PathBuf {
    let mut s = out.as_os_str().to_os_string();
    s.push(".part");
    PathBuf::from(s)
}

/// Reopen-validate gate for the rewrite path: table compare, extent check via
/// validate(), fixed-position spot digests (0, mid, last — deterministic and
/// documented). Returns (spot_checked, reopened-table offsets, data_start,
/// file_size) or a gate detail string. The `.part` file is deleted on failure.
fn verify_rewrite(part: &Path, digests: &[(String, Vec<u64>, u32, u64, String)], spot_all: bool) -> Result<(usize, Vec<u64>, u64, u64), String> {
    let g = GgufFile::open(part).map_err(|e| format!("reopen failed: {e}"))?;
    if g.tensor_count() != digests.len() {
        let _ = fs::remove_file(part);
        return Err(format!("tensor count {} != planned {}", g.tensor_count(), digests.len()));
    }
    for (i, (name, dims, code, bl, _)) in digests.iter().enumerate() {
        let t = &g.tensors()[i];
        if &t.name != name || &t.dims != dims || t.dtype.code != *code || t.byte_len() != Some(*bl) {
            let _ = fs::remove_file(part);
            return Err(format!("tensor {i} table mismatch: file {} dims={:?} dtype={} vs planned {name} dims={dims:?} dtype={code}", t.name, t.dims, t.dtype.code));
        }
    }
    let warns = g.validate().map_err(|e| format!("validate: {e}"))?;
    if !warns.is_empty() {
        let _ = fs::remove_file(part);
        return Err(format!("validate warnings: {warns:?}"));
    }
    let n = g.tensor_count();
    let picks: Vec<usize> = if spot_all || n <= 3 {
        (0..n).collect()
    } else {
        vec![0usize, n / 2, n - 1]
    };
    for &i in &picks {
        let t = &g.tensors()[i];
        let bytes = g.read_tensor_bytes(t).map_err(|e| format!("spot read {}: {e}", t.name))?;
        let got = gguf_mmap::sha256_hex(&bytes);
        if got != digests[i].4 {
            let _ = fs::remove_file(part);
            return Err(format!("spot digest mismatch for {}: planned {}, file {got}", t.name, digests[i].4));
        }
    }
    let offsets: Vec<u64> = g.tensors().iter().map(|t| t.offset).collect();
    Ok((picks.len(), offsets, g.data_start(), g.file_size()))
}

/// One pending packed-slice splice for the streamed glue path.
struct PendingPatch {
    tensor: String,
    offset_in_tensor: u64,
    bytes: Vec<u8>,
    sha_before: String,
    sha_after: String,
}

/// GLUE: replace `expert`'s weights in `base` with the donor's (donor bytes
/// -> output). Packed layouts stream in 0.2: repack restreams the base
/// container (bounded chunk copies — `TensorSource::FromTensor` for the
/// touched tensors), then each donor slice is written into the OUTPUT through
/// the gguf-mmap FILE journal — same `PatchRecord` schema family as `modify`
/// and experiment #13's live patches, so the tapes compose and the glue is
/// itself undoable. Split layouts use `FromTensor` whole-tensor stream-copy
/// (0.1 behavior). `stage_bytes = true` restores the 0.1 Bytes-staging path
/// (kept as a fallback with the `--max-replace-mib` cap). Preflight
/// hard-refuses cross-arch, cross-pattern, cross-dtype, or cross-shape roles
/// (cross-dtype glue is P3 research needing fleet-cert enclosure). The
/// donor's *router* is not copied (base routing is kept; honest note).
pub fn glue_file(base: &Path, donor: &Path, expert: usize, output: &Path, max_replace_bytes: u64, stage_bytes: bool) -> ForgeResult<OpOutcome> {
    let bg = GgufFile::open(base)?;
    let dg = GgufFile::open(donor)?;
    let bc = census(&bg);
    let dc = census(&dg);
    let bn = uniform_experts(&bc)?;
    let dn = uniform_experts(&dc)?;
    if expert >= bn {
        return Err(ForgeError::Usage(format!("base expert {expert} out of range (0..{bn})")));
    }
    if expert >= dn {
        return Err(ForgeError::Usage(format!("donor expert {expert} out of range (0..{dn})")));
    }
    if bc.architecture != dc.architecture {
        return Err(ForgeError::Usage(format!("arch mismatch: base {:?} donor {:?}", bc.architecture, dc.architecture)));
    }
    if bc.layers.len() != dc.layers.len() {
        return Err(ForgeError::Usage(format!("layer count mismatch: base {} donor {}", bc.layers.len(), dc.layers.len())));
    }
    let pat = bc.layers[0].pattern;
    if dc.layers[0].pattern != pat {
        return Err(ForgeError::Usage(format!("pattern mismatch: base {} donor {}", pat.as_str(), dc.layers[0].pattern.as_str())));
    }

    let (base_sha, base_size) = sha256_file(base)?;
    let (donor_sha, donor_size) = sha256_file(donor)?;

    // hard preflight: role-by-role dtype/dims/byte equality
    for (bl, dl) in bc.layers.iter().zip(dc.layers.iter()) {
        if bl.layer != dl.layer {
            return Err(ForgeError::Usage(format!("layer order mismatch: base blk.{} donor blk.{}", bl.layer, dl.layer)));
        }
        if bl.n_experts != dl.n_experts {
            return Err(ForgeError::Usage(format!("layer {}: base has {} experts, donor has {}", bl.layer, bl.n_experts.unwrap_or(0), dl.n_experts.unwrap_or(0))));
        }
        for role in [Role::Gate, Role::Up, Role::Down] {
            let br = bl.roles.get(role.as_str()).ok_or_else(|| ForgeError::Usage(format!("base layer {} missing role {}", bl.layer, role.as_str())))?;
            let dr = dl.roles.get(role.as_str()).ok_or_else(|| ForgeError::Usage(format!("donor layer {} missing role {}", dl.layer, role.as_str())))?;
            if br.dtype_code != dr.dtype_code || br.dims != dr.dims || br.byte_len != dr.byte_len {
                return Err(ForgeError::Usage(format!(
                    "layer {} role {} incompatible: base {} (dtype {} dims {:?} bytes {:?}) vs donor {} (dtype {} dims {:?} bytes {:?})",
                    bl.layer, role.as_str(), br.name, br.dtype_code, br.dims, br.byte_len, dr.name, dr.dtype_code, dr.dims, dr.byte_len
                )));
            }
            if pat == Pattern::PerExpert && br.bytes_per_expert.is_none() {
                return Err(ForgeError::Usage(format!("base layer {} role {}: non-uniform split tensors", bl.layer, role.as_str())));
            }
        }
    }

    // RAM estimate only matters on the staged fallback path
    let mut estimate = 0u64;
    if pat == Pattern::Packed3D && stage_bytes {
        for bl in &bc.layers {
            for role in [Role::Gate, Role::Up, Role::Down] {
                estimate += bl.roles[role.as_str()].byte_len.unwrap_or(0);
            }
        }
        if max_replace_bytes > 0 && estimate > max_replace_bytes {
            return Err(ForgeError::Refused(format!(
                "--stage-bytes packed glue stages {} MiB of replaced tensors in RAM, above --max-replace-mib {} (the default 0.2 path streams + journals and needs no staging; raise the limit only to force the fallback)",
                estimate / (1 << 20),
                max_replace_bytes / (1 << 20)
            )));
        }
    }

    let mut replace: Vec<(String, TensorSource)> = Vec::new();
    let mut swapped_regions: Vec<J> = Vec::new();
    let mut pending: Vec<PendingPatch> = Vec::new();
    for (bl, dl) in bc.layers.iter().zip(dc.layers.iter()) {
        for role in [Role::Gate, Role::Up, Role::Down] {
            let br = &bl.roles[role.as_str()];
            let dr = &dl.roles[role.as_str()];
            match pat {
                Pattern::Packed3D => {
                    let bt = bg.tensor(&br.name).expect("census name").clone();
                    let dt = dg.tensor(&dr.name).expect("census name").clone();
                    let bpe = bt.byte_len().unwrap() / bn as u64;
                    let off = expert as u64 * bpe;
                    let donor_slice = dg.read_tensor_chunk(&dt, off, bpe as usize)?;
                    let before = ggslice_sha(&bg, &bt, off, bpe as usize)?;
                    let after = gguf_mmap::sha256_hex(&donor_slice);
                    if stage_bytes {
                        let mut new = bg.read_tensor_bytes(&bt)?;
                        new[off as usize..off as usize + bpe as usize].copy_from_slice(&donor_slice);
                        swapped_regions.push(J::obj(vec![
                            ("tensor", J::Str(bt.name.clone())),
                            ("offset_in_tensor", J::num_u(off)),
                            ("len", J::num_u(bpe)),
                            ("sha256_before", J::Str(before)),
                            ("sha256_after", J::Str(after.clone())),
                            ("donor_slice_sha256", J::Str(after)),
                            ("method", J::Str("bytes-staged".into())),
                        ]));
                        replace.push((bt.name.clone(), TensorSource::Bytes(new)));
                    } else {
                        // streamed: repack restreams the base tensor (FromTensor,
                        // bounded chunks), then the slice lands via the file journal
                        replace.push((bt.name.clone(), TensorSource::FromTensor { file: &bg, tensor: bt.clone() }));
                        pending.push(PendingPatch {
                            tensor: bt.name.clone(),
                            offset_in_tensor: off,
                            sha_before: before.clone(),
                            sha_after: after.clone(),
                            bytes: donor_slice.clone(),
                        });
                        swapped_regions.push(J::obj(vec![
                            ("tensor", J::Str(bt.name.clone())),
                            ("offset_in_tensor", J::num_u(off)),
                            ("len", J::num_u(bpe)),
                            ("sha256_before", J::Str(before)),
                            ("sha256_after", J::Str(after.clone())),
                            ("donor_slice_sha256", J::Str(after)),
                            ("method", J::Str("repack-stream + file-journal patch".into())),
                        ]));
                    }
                }
                Pattern::PerExpert => {
                    let bname = expert_name(&br.name, expert)?;
                    let dname = expert_name(&dr.name, expert)?;
                    let bt = bg.tensor(&bname).ok_or_else(|| ForgeError::Usage(format!("base tensor {bname} not found")))?.clone();
                    let dt = dg.tensor(&dname).ok_or_else(|| ForgeError::Usage(format!("donor tensor {dname} not found")))?.clone();
                    let b_before = bg.read_tensor_bytes(&bt)?;
                    let d_bytes = dg.read_tensor_bytes(&dt)?;
                    swapped_regions.push(J::obj(vec![
                        ("tensor", J::Str(bt.name.clone())),
                        ("donor_tensor", J::Str(dname.clone())),
                        ("offset_in_tensor", J::num_u(0)),
                        ("len", J::num_u(b_before.len() as u64)),
                        ("sha256_before", J::Str(gguf_mmap::sha256_hex(&b_before))),
                        ("sha256_after", J::Str(gguf_mmap::sha256_hex(&d_bytes))),
                        ("donor_note", J::Str("stream-copied via TensorSource::FromTensor; digest measured on an equivalent donor read".into())),
                    ]));
                    replace.push((bname, TensorSource::FromTensor { file: &dg, tensor: dt }));
                }
            }
        }
    }

    let surgery = format!(
        "glue: expert {expert} of {} layers from donor {} (sha256 {donor_sha}) into base (sha256 {base_sha}), pattern {}, {}",
        bc.layers.len(),
        donor.display(),
        pat.as_str(),
        if stage_bytes { "bytes-staged (0.1 fallback)" } else if pat == Pattern::Packed3D { "streamed + journaled slice patches (0.2)" } else { "FromTensor stream-copy" }
    );
    let mut set_metadata: Vec<(String, Value)> = Vec::new();
    provenance_meta(&mut set_metadata, "glue", &surgery, &[base_sha.clone(), donor_sha.clone()]);

    let edits = RepackEdits { replace_tensors: replace, set_metadata, ..Default::default() };
    let report = bg.repack(output, &edits)?;

    // --- 0.2 streamed packed path: patch the output slices through the file journal ---
    let mut journal_extra: Vec<(String, J)> = Vec::new();
    let mut out_sha = report.output_sha256.clone();
    let mut out_size = report.file_size;
    if !pending.is_empty() {
        let jpath = glue_journal_path(output);
        if let Some(p) = jpath.parent() {
            if !p.as_os_str().is_empty() {
                fs::create_dir_all(p).map_err(|e| ForgeError::Usage(format!("journal dir {}: {e}", p.display())))?;
            }
        }
        let og = GgufFile::open_rw(output)?;
        let mut journal = Journal::open(&jpath)?;
        for pp in &pending {
            let t = og.tensor(&pp.tensor).ok_or_else(|| ForgeError::Gate(format!("repacked output lost tensor {}", pp.tensor)))?.clone();
            let rec = journal.patch(&og, &t, pp.offset_in_tensor, &pp.bytes)?;
            if rec.sha256_before != pp.sha_before || rec.sha256_after != pp.sha_after {
                return Err(ForgeError::Gate(format!("journal digest disagreement on {}: before {} vs {}", pp.tensor, rec.sha256_before, pp.sha_before)));
            }
        }
        let mismatches = journal.verify(&og)?;
        if mismatches != 0 {
            return Err(ForgeError::Gate(format!("post-patch journal verify: {mismatches} regions do not match the donor digests")));
        }
        let warns = og.validate()?;
        if !warns.is_empty() {
            return Err(ForgeError::Gate(format!("post-patch validate warnings: {warns:?}")));
        }
        // repack's digest covers the pre-patch container — recompute honestly
        let (sha256, size) = sha256_file(output)?;
        out_sha = sha256;
        out_size = size;
        journal_extra.push(("patch_journal".to_string(), J::obj(vec![
            ("path", J::Str(jpath.display().to_string())),
            ("backup_dir", J::Str(format!("{}.d", jpath.display()))),
            ("records", J::Arr(journal.records().iter().map(record_json).collect())),
            ("verified_mismatches", J::num_u(0)),
            ("undo", J::Str(format!("expert-forge undo {} --file {}", jpath.display(), output.display()))),
        ])));
    }

    let mut journal_pairs: Vec<(String, J)> = vec![
        ("method".to_string(), J::Str("repack".into())),
        ("gguf_repack".to_string(), J::parse(&report.to_json()).map_err(|e| ForgeError::Witness(format!("repack report parse: {e}")))?),
    ];
    journal_pairs.extend(journal_extra);
    journal_pairs.push(("swapped_regions".to_string(), J::Arr(swapped_regions)));
    let journal = J::Obj(journal_pairs);
    let output_obj = J::obj(vec![
        ("path", J::Str(report.output_path.display().to_string())),
        ("size_bytes", J::num_u(out_size)),
        ("sha256", J::Str(out_sha)),
        ("tensor_count", expert_axis_meta(report.tensor_count as u64)),
        ("expert_count", expert_axis_meta(bn as u64)),
        ("verified", J::Bool(report.verified)),
    ]);
    let selection = J::obj(vec![
        ("expert", expert_axis_meta(expert as u64)),
        ("direction", J::Str("donor -> base; every other byte of base is preserved".into())),
        ("pattern", J::Str(pat.as_str().to_string())),
        ("moe_layers", expert_axis_meta(bc.layers.len() as u64)),
        ("staging", J::Str(if stage_bytes { "bytes-staged".into() } else { "streamed".into() })),
        ("router_handling", J::Str("router/expert-bias columns NOT taken from donor (base routing kept)".into())),
        ("preflight", J::obj(vec![
            ("arch_equal", J::Bool(true)),
            ("layers_equal", J::Bool(true)),
            ("dtype_dims_bytes_equal_per_role", J::Bool(true)),
        ])),
    ]);
    let inputs = vec![
        J::obj(vec![
            ("path", J::Str(base.display().to_string())),
            ("role", J::Str("base".into())),
            ("size_bytes", J::num_u(base_size)),
            ("sha256", J::Str(base_sha)),
            ("architecture", bc.architecture.clone().map(J::Str).unwrap_or(J::Null)),
            ("tensor_count", expert_axis_meta(bc.tensor_count as u64)),
            ("expert_count", expert_axis_meta(bn as u64)),
        ]),
        J::obj(vec![
            ("path", J::Str(donor.display().to_string())),
            ("role", J::Str("donor".into())),
            ("size_bytes", J::num_u(donor_size)),
            ("sha256", J::Str(donor_sha)),
            ("architecture", dc.architecture.clone().map(J::Str).unwrap_or(J::Null)),
            ("tensor_count", expert_axis_meta(dc.tensor_count as u64)),
            ("expert_count", expert_axis_meta(dn as u64)),
        ]),
    ];
    let mut honesty = base_honesty();
    if pat == Pattern::Packed3D {
        if stage_bytes {
            honesty.push(format!("--stage-bytes: packed glue staged ~{} MiB of spliced tensors in RAM before repack (0.1 fallback path)", estimate / (1 << 20)));
        } else {
            honesty.push("packed glue streams: repack restreams base tensors in bounded chunks and the donor slices land through the gguf-mmap file journal (no whole-tensor RAM staging, no --max-replace-mib ceiling; the journal makes the splice undoable)".into());
        }
    } else {
        honesty.push("split glue streams donor bytes via TensorSource::FromTensor (bounded chunk copies)".into());
    }
    honesty.push("cross-dtype / cross-shape glue refused preflight; re-quantized glue needs fleet-cert bounds (lane doc P3)".into());

    Ok(OpOutcome { op: "glue", inputs, selection, output: output_obj, journal, honesty })
}

fn ggslice_sha(g: &GgufFile, t: &gguf_mmap::TensorInfo, off: u64, len: usize) -> ForgeResult<String> {
    Ok(gguf_mmap::sha256_hex(&g.read_tensor_chunk(t, off, len)?))
}

/// Default glue journal path: `<output>.glue.journal.jsonl` (backups in
/// `<output>.glue.journal.jsonl.d/`).
pub fn glue_journal_path(output: &Path) -> PathBuf {
    let mut s = output.as_os_str().to_os_string();
    s.push(".glue.journal.jsonl");
    PathBuf::from(s)
}

/// Render one PatchRecord in the journal-schema family (field names kept
/// byte-identical to gguf-mmap's on-disk JSON so tapes compose).
pub fn record_json(r: &gguf_mmap::PatchRecord) -> J {
    J::obj(vec![
        ("ts", J::num_f(r.ts)),
        ("tensor", J::Str(r.tensor.clone())),
        ("file_offset", J::num_u(r.file_offset)),
        ("len", J::num_u(r.len as u64)),
        ("sha256_before", J::Str(r.sha256_before.clone())),
        ("sha256_after", J::Str(r.sha256_after.clone())),
        ("backup_path", J::Str(r.backup_path.clone())),
        ("target", J::Str(r.target.clone())),
    ])
}

/// Parse an importance-scores payload: either a path to a JSON file or an
/// inline `{"0": 0.5, ...}` object / `[0.5, ...]` array. Values are raw
/// importance weights in any unit — expert-forge only ranks them.
pub fn parse_scores(src: &str) -> ForgeResult<BTreeMap<usize, f64>> {
    let text = if src.trim_start().starts_with('{') || src.trim_start().starts_with('[') {
        src.to_string()
    } else {
        fs::read_to_string(src).map_err(|e| ForgeError::Usage(format!("scores file {src}: {e}")))?
    };
    let v = J::parse(&text).map_err(|e| ForgeError::Usage(format!("scores JSON: {e}")))?;
    let mut out: BTreeMap<usize, f64> = BTreeMap::new();
    match &v {
        J::Obj(pairs) => {
            for (k, val) in pairs {
                let idx: usize = k.parse().map_err(|_| ForgeError::Usage(format!("scores key {k:?} is not an expert index")))?;
                let s = val.as_f64().ok_or_else(|| ForgeError::Usage(format!("scores value for {k} is not numeric")))?;
                if !s.is_finite() {
                    return Err(ForgeError::Usage(format!("score for {k} is not finite")));
                }
                if out.insert(idx, s).is_some() {
                    return Err(ForgeError::Usage(format!("duplicate score for expert {idx}")));
                }
            }
        }
        J::Arr(items) => {
            for (i, val) in items.iter().enumerate() {
                let s = val.as_f64().ok_or_else(|| ForgeError::Usage(format!("scores[{i}] is not numeric")))?;
                if !s.is_finite() {
                    return Err(ForgeError::Usage(format!("score for expert {i} is not finite")));
                }
                out.insert(i, s);
            }
        }
        _ => return Err(ForgeError::Usage("scores must be a JSON object or array".into())),
    }
    if out.is_empty() {
        return Err(ForgeError::Usage("scores are empty".into()));
    }
    Ok(out)
}

/// Top-K experts by score, ties broken toward the lower index; returned in
/// ascending expert order (the rewrite input format).
pub fn top_k(scores: &BTreeMap<usize, f64>, k: usize) -> Vec<usize> {
    let mut v: Vec<(usize, f64)> = scores.iter().map(|(i, s)| (*i, *s)).collect();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
    let mut kept: Vec<usize> = v.into_iter().take(k).map(|(i, _)| i).collect();
    kept.sort_unstable();
    kept
}

/// One parsed roster entry for a layer.
#[derive(Clone, Debug, Default)]
pub struct RosterEntry {
    /// Explicit kept-expert list.
    pub keep: Option<Vec<usize>>,
    /// Per-layer scores (ranked by `keep_top`).
    pub scores: Option<BTreeMap<usize, f64>>,
    /// K for `scores` (falls back to the CLI `--keep-top` default).
    pub keep_top: Option<usize>,
    /// Keep every expert of this layer (explicit). 
    pub keep_all: bool,
}

/// Layer index -> roster entry.
pub type RosterMap = BTreeMap<u32, RosterEntry>;

/// Parse a numeric JSON value as usize (integer-valued only).
fn j_usize(v: &J) -> ForgeResult<usize> {
    if let Some(u) = v.as_u64() {
        return Ok(u as usize);
    }
    // floats like 2.0 are accepted only when integral
    if let Some(x) = v.as_f64() {
        if x.fract() == 0.0 && x >= 0.0 && x < (usize::MAX as f64) {
            return Ok(x as usize);
        }
    }
    Err(ForgeError::Usage(format!("roster value {} is not an integer", v.canonical())))
}

/// Parse a scores map out of a JSON value (object of numeric keys, or array).
pub fn scores_from_value(v: &J) -> ForgeResult<BTreeMap<usize, f64>> {
    let mut out: BTreeMap<usize, f64> = BTreeMap::new();
    match v {
        J::Obj(pairs) => {
            for (k, val) in pairs {
                let idx: usize = k.parse().map_err(|_| ForgeError::Usage(format!("scores key {k:?} is not an expert index")))?;
                let s = val.as_f64().ok_or_else(|| ForgeError::Usage(format!("scores value for {k} is not numeric")))?;
                if !s.is_finite() {
                    return Err(ForgeError::Usage(format!("score for {k} is not finite")));
                }
                if out.insert(idx, s).is_some() {
                    return Err(ForgeError::Usage(format!("duplicate score for expert {idx}")));
                }
            }
        }
        J::Arr(items) => {
            for (i, val) in items.iter().enumerate() {
                let s = val.as_f64().ok_or_else(|| ForgeError::Usage(format!("scores[{i}] is not numeric")))?;
                if !s.is_finite() {
                    return Err(ForgeError::Usage(format!("score for expert {i} is not finite")));
                }
                out.insert(i, s);
            }
        }
        _ => return Err(ForgeError::Usage("scores must be a JSON object or array".into())),
    }
    if out.is_empty() {
        return Err(ForgeError::Usage("scores are empty".into()));
    }
    Ok(out)
}

/// Parse a per-layer roster payload: path or inline JSON.
///
/// Accepted shapes (documented loudly in the README — the prune-demo's exact
/// gap: L0-measured evidence must NOT be extrapolated uniformly):
///
/// * flat map: `{"0": [2,7], "1": {"scores": {...}, "keep_top": 3}, "2": {"keep_all": true}}`
///   — array values are KEPT-INDEX LISTS (not score arrays); objects whose keys
///   are all expert indices are score maps; objects with `keep` / `scores` /
///   `keep_all` (+ optional `keep_top`, `note`) are tagged entries.
/// * wrapped: `{"schema": "expert-forge-rosters/v1", "absent": "untouched|flat",
///   "layers": {<flat map>}}`
/// * layer keys accept `"0"` or `"blk.0"`.
///
/// Returns (map, optional absent-policy declared in the file).
///
/// ```
/// use expert_forge::ops::{parse_rosters, AbsentPolicy};
/// let (m, absent) = parse_rosters(r#"{"0": [1, 3], "blk.1": {"keep_all": true}, "2": {"scores": {"0": 0.4, "1": 0.9}, "keep_top": 1}}"#).unwrap();
/// assert_eq!(m.get(&0).unwrap().keep.as_deref(), Some(&[1usize, 3][..])); // array = KEPT INDICES
/// assert!(m.get(&1).unwrap().keep_all);
/// assert_eq!(m.get(&2).unwrap().scores.as_ref().unwrap().len(), 2);
/// assert!(absent.is_none()); // CLI default policy: absent layers untouched
/// let (_m2, a2) = parse_rosters(r#"{"schema": "expert-forge-rosters/v1", "absent": "flat", "layers": {"0": [2]}}"#).unwrap();
/// assert!(matches!(a2, Some(AbsentPolicy::Flat)));
/// ```
pub fn parse_rosters(src: &str) -> ForgeResult<(RosterMap, Option<AbsentPolicy>)> {
    let text = if src.trim_start().starts_with('{') {
        src.to_string()
    } else {
        fs::read_to_string(src).map_err(|e| ForgeError::Usage(format!("rosters file {src}: {e}")))?
    };
    let v = J::parse(&text).map_err(|e| ForgeError::Usage(format!("rosters JSON: {e}")))?;
    let mut declared: Option<AbsentPolicy> = None;
    let mapv = match &v {
        J::Obj(pairs) if pairs.iter().any(|(k, _)| k == "layers") => {
            for (k, val) in pairs {
                match k.as_str() {
                    "schema" => {
                        let s = val.as_str().ok_or_else(|| ForgeError::Usage("rosters schema must be a string".into()))?;
                        if !s.starts_with("expert-forge-rosters/") {
                            return Err(ForgeError::Usage(format!("unknown rosters schema {s:?}")));
                        }
                    }
                    "absent" => declared = Some(parse_absent(val.as_str().ok_or_else(|| ForgeError::Usage("absent must be a string".into()))?)?),
                    "layers" => {}
                    other => return Err(ForgeError::Usage(format!("rosters wrapper key {other:?} unknown (schema / absent / layers only)"))),
                }
            }
            v.get("layers").expect("checked above")
        }
        J::Obj(_) => &v,
        _ => return Err(ForgeError::Usage("rosters must be a JSON object (flat layer map or {layers: ...} wrapper)".into())),
    };
    let mut out: RosterMap = BTreeMap::new();
    let pairs = match mapv {
        J::Obj(p) => p,
        _ => return Err(ForgeError::Usage("rosters layer map must be a JSON object".into())),
    };
    if pairs.is_empty() {
        return Err(ForgeError::Usage("rosters are empty".into()));
    }
    for (k, val) in pairs {
        let key = k.strip_prefix("blk.").unwrap_or(k);
        let layer: u32 = key.parse().map_err(|_| ForgeError::Usage(format!("rosters key {k:?} is not a layer index (\"L\" or \"blk.L\")")))?;
        if out.contains_key(&layer) {
            return Err(ForgeError::Usage(format!("duplicate roster for layer {layer}")));
        }
        let entry = match val {
            J::Arr(items) => {
                let mut keep = Vec::with_capacity(items.len());
                for it in items {
                    keep.push(j_usize(it)?);
                }
                if keep.is_empty() {
                    return Err(ForgeError::Usage(format!("rosters layer {layer}: empty keep list")));
                }
                RosterEntry { keep: Some(keep), ..Default::default() }
            }
            J::Obj(inner) => {
                let tagged = inner.iter().any(|(ik, _)| matches!(ik.as_str(), "keep" | "scores" | "keep_all" | "keep_top" | "note"));
                if tagged {
                    let mut e = RosterEntry::default();
                    for (ik, iv) in inner {
                        match ik.as_str() {
                            "keep" => {
                                let items = match iv {
                                    J::Arr(a) => a,
                                    _ => return Err(ForgeError::Usage(format!("rosters layer {layer}: keep must be an array"))),
                                };
                                let mut keep = Vec::with_capacity(items.len());
                                for it in items {
                                    keep.push(j_usize(it)?);
                                }
                                e.keep = Some(keep);
                            }
                            "scores" => e.scores = Some(scores_from_value(iv)?),
                            "keep_top" => e.keep_top = Some(j_usize(iv)?),
                            "keep_all" => e.keep_all = matches!(iv, J::Bool(true)),
                            "note" => {}
                            other => return Err(ForgeError::Usage(format!("rosters layer {layer}: entry key {other:?} unknown (keep / scores / keep_top / keep_all / note)"))),
                        }
                    }
                    if e.keep.is_some() && e.scores.is_some() {
                        return Err(ForgeError::Usage(format!("rosters layer {layer}: give either keep or scores, not both")));
                    }
                    e
                } else {
                    RosterEntry { scores: Some(scores_from_value(val)?), ..Default::default() }
                }
            }
            other => return Err(ForgeError::Usage(format!("rosters layer {layer}: value {} must be a keep array or entry object", other.canonical()))),
        };
        out.insert(layer, entry);
    }
    Ok((out, declared))
}

/// Parse the absent-layer policy string.
pub fn parse_absent(s: &str) -> ForgeResult<AbsentPolicy> {
    match s {
        "untouched" => Ok(AbsentPolicy::Untouched),
        "flat" => Ok(AbsentPolicy::Flat),
        other => Err(ForgeError::Usage(format!("absent policy {other:?} unknown (untouched | flat)"))),
    }
}

/// Parse a `--bytes` value: `@path` reads the file; anything else is hex
/// (optional `0x` prefix, whitespace tolerated).
pub fn parse_bytes_arg(src: &str) -> ForgeResult<Vec<u8>> {
    if let Some(p) = src.strip_prefix('@') {
        let b = fs::read(p).map_err(|e| ForgeError::Usage(format!("bytes file {p}: {e}")))?;
        if b.is_empty() {
            return Err(ForgeError::Usage("bytes file is empty".into()));
        }
        return Ok(b);
    }
    let hex: String = src.trim().trim_start_matches("0x").chars().filter(|c| !c.is_whitespace()).collect();
    if hex.is_empty() || hex.len() % 2 != 0 {
        return Err(ForgeError::Usage("--bytes must be @FILE or an even-length hex string".into()));
    }
    (0..hex.len() / 2)
        .map(|i| u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).map_err(|_| ForgeError::Usage(format!("--bytes: non-hex pair {:?}", &hex[i * 2..i * 2 + 2]))))
        .collect()
}

/// Default MODIFY journal path: `<gguf>.expert-forge.journal.jsonl`.
pub fn default_journal_path(gguf: &Path) -> PathBuf {
    let mut s = gguf.as_os_str().to_os_string();
    s.push(".expert-forge.journal.jsonl");
    PathBuf::from(s)
}

/// Journal/backup layout for `modify` given optional `--journal`/`--backup`.
pub fn modify_journal_path(gguf: &Path, journal: Option<&Path>, backup: Option<&Path>) -> ForgeResult<PathBuf> {
    if let Some(j) = journal {
        return Ok(j.to_path_buf());
    }
    let stem = gguf.file_stem().ok_or_else(|| ForgeError::Usage("cannot derive journal name from input path".into()))?;
    match backup {
        Some(dir) => {
            fs::create_dir_all(dir).map_err(|e| ForgeError::Usage(format!("backup dir {}: {e}", dir.display())))?;
            let mut p = dir.to_path_buf();
            p.push(format!("{}.expert-forge.journal.jsonl", stem.to_string_lossy()));
            Ok(p)
        }
        None => Ok(default_journal_path(gguf)),
    }
}

/// MODIFY: single-tensor byte edit through the gguf-mmap FILE journal — the
/// on-disk sibling of experiment #13's live `/proc` patches (same PatchRecord
/// schema family, `target: "file"`, so tapes and undo tooling compose).
///
/// Records sha256 before/after, keeps a backup file, and re-reads the region
/// to confirm the patch landed before returning. `undo_file` restores
/// byte-identically (verified per record by digest).
pub fn modify_file(
    gguf: &Path,
    tensor: &str,
    offset: u64,
    bytes: &[u8],
    journal_path: &Path,
    whole_sha: bool,
) -> ForgeResult<OpOutcome> {
    if bytes.is_empty() {
        return Err(ForgeError::Usage("modify needs non-empty --bytes".into()));
    }
    let (before_sha, size) = if whole_sha { sha256_file(gguf)? } else { (String::new(), fs::metadata(gguf).map_err(ForgeError::Io)?.len()) };
    let g = GgufFile::open_rw(gguf).map_err(|e| ForgeError::Usage(format!("{}: {e} (modify needs a writable file)", gguf.display())))?;
    let t = g.tensor(tensor).ok_or_else(|| ForgeError::Usage(format!("tensor {tensor:?} not found in {}", gguf.display())))?.clone();
    let tlen = t.byte_len().ok_or_else(|| ForgeError::Usage(format!("{tensor}: unknown dtype code {}", t.dtype.code)))?;
    if offset.checked_add(bytes.len() as u64).map(|e| e > tlen).unwrap_or(true) {
        return Err(ForgeError::Usage(format!("{tensor}: patch {len} bytes at offset {offset} exceeds tensor length {tlen}", len = bytes.len())));
    }
    if let Some(p) = journal_path.parent() {
        if !p.as_os_str().is_empty() {
            fs::create_dir_all(p).map_err(|e| ForgeError::Usage(format!("journal dir {}: {e}", p.display())))?;
        }
    }
    let mut journal = Journal::open(journal_path)?;
    let rec = journal.patch(&g, &t, offset, bytes)?;
    if journal.verify(&g)? != 0 {
        return Err(ForgeError::Gate("post-patch verify: bytes do not match the journal's after-digest".into()));
    }
    let warns = g.validate()?;
    if !warns.is_empty() {
        return Err(ForgeError::Gate(format!("post-patch validate warnings: {warns:?}")));
    }
    let records: Vec<J> = journal.records().iter().map(record_json).collect();
    let (after_sha, out_size) = if whole_sha { sha256_file(gguf)? } else { (String::new(), size) };

    let selection = J::obj(vec![
        ("tensor", J::Str(tensor.to_string())),
        ("offset_in_tensor", J::num_u(offset)),
        ("len", J::num_u(bytes.len() as u64)),
        ("sha256_before", J::Str(rec.sha256_before.clone())),
        ("sha256_after", J::Str(rec.sha256_after.clone())),
        ("abs_file_offset", J::num_u(rec.file_offset)),
    ]);
    let journalv = J::obj(vec![
        ("method", J::Str("file-journal".into())),
        ("reason", J::Str("single-tensor byte edit rides gguf-mmap 0.3's witnessed file journal (PatchRecord schema family: sha256 before/after + backup + undo); the tensor table and container structure are untouched".into())),
        ("journal_path", J::Str(journal_path.display().to_string())),
        ("backup_dir", J::Str(format!("{}.d", journal_path.display()))),
        ("records", J::Arr(records)),
        ("undo", J::Str(format!("expert-forge undo {} --file {}", journal_path.display(), gguf.display()))),
    ]);
    let mut out_pairs: Vec<(String, J)> = vec![
        ("path".to_string(), J::Str(gguf.display().to_string())),
        ("size_bytes".to_string(), J::num_u(out_size)),
        ("in_place".to_string(), J::Bool(true)),
        ("verified".to_string(), J::Bool(true)),
    ];
    if whole_sha {
        out_pairs.push(("sha256_before".to_string(), J::Str(before_sha.clone())));
        out_pairs.push(("sha256".to_string(), J::Str(after_sha)));
    } else {
        out_pairs.push(("sha256".to_string(), J::Null));
        out_pairs.push(("sha256_note".to_string(), J::Str("whole-file sha256 not computed (pass --sha; region digests are in the journal records)".into())));
    }
    let inputs = vec![J::obj(vec![
        ("path", J::Str(gguf.display().to_string())),
        ("role", J::Str("target".into())),
        ("size_bytes", J::num_u(size)),
        ("sha256", if whole_sha { J::Str(before_sha) } else { J::Null }),
        ("architecture", g.architecture().map(|s| J::Str(s.to_string())).unwrap_or(J::Null)),
        ("tensor_count", expert_axis_meta(g.tensor_count() as u64)),
    ])];
    let honesty = vec![
        "MODIFY edits bytes IN PLACE (the input file changes; there is no separate output) — undo restores byte-identically via the journal".into(),
        "journal records share gguf-mmap's PatchRecord schema (target: file), so #13-style tapes and this file's journal are the same family".into(),
        format!("tensor table untouched: dims/dtype/offsets unchanged, only {} bytes of tensor {tensor} at offset {offset} moved", bytes.len()),
    ];
    let mut honesty = honesty;
    if !whole_sha {
        honesty.push("--sha was not passed: the report carries region digests only, not a whole-file before/after".into());
    }
    Ok(OpOutcome { op: "modify", inputs, selection, output: J::Obj(out_pairs), journal: journalv, honesty })
}

/// UNDO: replay a file journal backwards. Restores every `target: "file"`
/// record newest-first, verifying each restore by digest; `live`-target
/// records (the #13 /proc family) are counted and skipped (their process is
/// gone). Tamper BEFORE undo is detected and reported: `verify` counts the
/// regions whose current bytes match neither expectation cleanly — undo still
/// restores the ORIGINAL bytes from the backups (digest-checked), so an
/// outside edit between patch and undo cannot corrupt the restore.
pub fn undo_file(journal_path: &Path, gguf: &Path, whole_sha: bool) -> ForgeResult<OpOutcome> {
    if !journal_path.exists() {
        return Err(ForgeError::Usage(format!("no journal at {} (undo never creates one)", journal_path.display())));
    }
    let recs_probe = Journal::open(journal_path)?;
    let records = recs_probe.records();
    if records.iter().filter(|r| r.target == "file").count() == 0 {
        return Err(ForgeError::Usage(format!("journal {} has no file-target records to undo", journal_path.display())));
    }
    let (before_sha, size) = if whole_sha { sha256_file(gguf)? } else { (String::new(), fs::metadata(gguf).map_err(ForgeError::Io)?.len()) };
    let g = GgufFile::open_rw(gguf)?;
    let journal = Journal::open(journal_path)?;
    let tampered = journal.verify(&g)?;
    let undone = journal.undo_all(&g)?;
    let still_after = journal.verify(&g)?;
    let warns = g.validate()?;
    if !warns.is_empty() {
        return Err(ForgeError::Gate(format!("post-undo validate warnings: {warns:?}")));
    }
    let restored: Vec<J> = journal
        .records()
        .iter()
        .rev()
        .filter(|r| r.target == "file")
        .map(|r| {
            let cur = g.read_bytes(r.file_offset, r.len).map(From::from);
            let got = cur.map(|b: Vec<u8>| gguf_mmap::sha256_hex(&b)).unwrap_or_default();
            J::obj(vec![
                ("tensor", J::Str(r.tensor.clone())),
                ("file_offset", J::num_u(r.file_offset)),
                ("len", J::num_u(r.len as u64)),
                ("sha256_before", J::Str(r.sha256_before.clone())),
                ("restored_sha256", J::Str(got.clone())),
                ("byte_identity", J::Bool(got == r.sha256_before)),
            ])
        })
        .collect();
    let (after_sha, out_size) = if whole_sha { sha256_file(gguf)? } else { (String::new(), size) };
    let mut out_pairs: Vec<(String, J)> = vec![
        ("path".to_string(), J::Str(gguf.display().to_string())),
        ("size_bytes".to_string(), J::num_u(out_size)),
        ("in_place".to_string(), J::Bool(true)),
        ("verified".to_string(), J::Bool(true)),
    ];
    if whole_sha {
        out_pairs.push(("sha256_before_undo".to_string(), J::Str(before_sha.clone())));
        out_pairs.push(("sha256".to_string(), J::Str(after_sha)));
    } else {
        out_pairs.push(("sha256".to_string(), J::Null));
    }
    let selection = J::obj(vec![
        ("journal", J::Str(journal_path.display().to_string())),
        ("records_total", J::num_u(records.len() as u64)),
        ("records_undone", J::num_u(undone as u64)),
        ("records_skipped_live", J::num_u((records.len() - undone) as u64)),
        ("tamper_mismatched_before_undo", J::num_u(tampered as u64)),
        ("still_matching_after_digests", J::num_u(still_after as u64)),
    ]);
    let journalv = J::obj(vec![
        ("method", J::Str("file-journal-undo".into())),
        ("reason", J::Str("gguf-mmap undo_all restores each backup newest-first and verifies the restore against sha256_before; tampered live bytes cannot poison the restore because backups carry the originals".into())),
        ("journal_path", J::Str(journal_path.display().to_string())),
        ("restored", J::Arr(restored)),
    ]);
    let inputs = vec![J::obj(vec![
        ("path", J::Str(gguf.display().to_string())),
        ("role", J::Str("target (undo)".into())),
        ("size_bytes", J::num_u(size)),
        ("sha256", if whole_sha { J::Str(before_sha) } else { J::Null }),
    ])];
    let mut honesty = vec![
        format!("undo restored {undone} record(s); {tampered} region(s) did NOT match their journal after-digest before undo (outside edits or a previous undo) — flagged, and the restore used the digest-verified backups regardless"),
        "live-target records in the same journal are audit-only (the process is gone); they stay recorded, never replayed".into(),
    ];
    if !whole_sha {
        honesty.push("--sha was not passed: per-region byte-identity is asserted in journal.restored, whole-file identity is not".into());
    }
    honesty.extend(base_honesty().into_iter().take(1));
    Ok(OpOutcome { op: "undo", inputs, selection, output: J::Obj(out_pairs), journal: journalv, honesty })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known_vector_and_size() {
        let p = std::env::temp_dir().join(format!("expert-forge-sha-{}.bin", std::process::id()));
        fs::write(&p, b"abc").unwrap();
        let (hex, size) = sha256_file(&p).unwrap();
        assert_eq!(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(size, 3);
        fs::remove_file(&p).ok();
    }

    #[test]
    fn scores_parse_object_and_array() {
        let m = parse_scores(r#"{"0": 0.9, "2": 0.1}"#).unwrap();
        assert_eq!(m.get(&0), Some(&0.9));
        assert_eq!(m.len(), 2);
        let a = parse_scores("[0.5, 0.25]").unwrap();
        assert_eq!(a.get(&1), Some(&0.25));
        assert!(parse_scores("{\"x\": 1}").is_err());
        assert!(parse_scores("{}").is_err());
    }

    #[test]
    fn top_k_ties_and_order() {
        let mut m = BTreeMap::new();
        for (i, s) in [(0, 0.5), (1, 0.9), (2, 0.5), (3, 0.1)] {
            m.insert(i, s);
        }
        assert_eq!(top_k(&m, 2), vec![0, 1]);
        assert_eq!(top_k(&m, 4), vec![0, 1, 2, 3]);
    }

    #[test]
    fn expert_name_maps_split_position() {
        assert_eq!(expert_name("blk.3.ffn_down_exps.0.weight", 7).unwrap(), "blk.3.ffn_down_exps.7.weight");
        assert_eq!(expert_name("blk.0.ffn_gate.12.weight", 0).unwrap(), "blk.0.ffn_gate.0.weight");
        assert!(expert_name("blk.0.ffn_gate_inp.weight", 1).is_err());
    }

    #[test]
    fn parse_bytes_arg_hex_and_file() {
        assert_eq!(parse_bytes_arg("0xdeadBEEF").unwrap(), vec![0xde, 0xad, 0xbe, 0xef]);
        assert_eq!(parse_bytes_arg("00 ff\n1a").unwrap(), vec![0x00, 0xff, 0x1a]);
        assert!(parse_bytes_arg("xyz").is_err());
        assert!(parse_bytes_arg("abc").is_err()); // odd length
        assert!(parse_bytes_arg("").is_err());
        let p = std::env::temp_dir().join(format!("expert-forge-bytes-{}.bin", std::process::id()));
        fs::write(&p, [1u8, 2, 3]).unwrap();
        assert_eq!(parse_bytes_arg(&format!("@{}", p.display())).unwrap(), vec![1, 2, 3]);
        fs::remove_file(&p).ok();
    }

    #[test]
    fn rosters_parse_all_shapes() {
        // array = keep list; scores-map object; tagged entry; wrapped form
        let (m, absent) = parse_rosters(r#"{"0": [2, 0], "1": {"2": 0.5, "0": 0.1}, "blk.2": {"keep": [1], "note": "x"}, "3": {"keep_all": true}}"#).unwrap();
        assert_eq!(m.get(&0).unwrap().keep, Some(vec![2, 0]));
        assert_eq!(m.get(&1).unwrap().scores.as_ref().unwrap().len(), 2);
        assert_eq!(m.get(&2).unwrap().keep, Some(vec![1]));
        assert!(m.get(&3).unwrap().keep_all);
        assert!(absent.is_none());
        let (m2, absent2) = parse_rosters(r#"{"schema": "expert-forge-rosters/v1", "absent": "flat", "layers": {"0": [1]}}"#).unwrap();
        assert_eq!(m2.get(&0).unwrap().keep, Some(vec![1]));
        assert!(matches!(absent2, Some(AbsentPolicy::Flat)));
        assert!(parse_rosters("{\"schema\": \"weird/v9\", \"layers\": {\"0\": [1]}}").is_err());
        assert!(parse_rosters("{}").is_err());
        assert!(parse_rosters(r#"{"0": {"keep": [1], "scores": {"0": 1}}}"#).is_err()); // both
        assert!(parse_rosters(r#"{"0": {"bogus": 1}}"#).is_err()); // unknown tagged key
        assert!(parse_rosters(r#"{"x": [1]}"#).is_err()); // bad layer key
        assert!(parse_rosters(r#"{"0": 4}"#).is_err()); // bare number not accepted — no guessing
    }

    #[test]
    fn roster_plans_origins_and_policies() {
        let mut c = Census {
            architecture: None,
            tensor_count: 0,
            alignment: 32,
            file_size: 0,
            expert_count_meta: vec![],
            expert_used_meta: vec![],
            layers: vec![
                crate::scan::LayerCensus { layer: 0, pattern: Pattern::Packed3D, n_experts: Some(4), roles: Default::default(), anomalies: vec![] },
                crate::scan::LayerCensus { layer: 1, pattern: Pattern::Packed3D, n_experts: Some(4), roles: Default::default(), anomalies: vec![] },
                crate::scan::LayerCensus { layer: 2, pattern: Pattern::Packed3D, n_experts: Some(4), roles: Default::default(), anomalies: vec![] },
            ],
            mismatches: vec![],
            non_moe_tensors: 0,
            expert_bytes_total: None,
        };
        let (m, _a) = parse_rosters(r#"{"0": [2], "1": {"scores": {"0": 0.1, "1": 0.9, "2": 0.5, "3": 0.2}, "keep_top": 2}}"#).unwrap();
        let plans = build_roster_plans(&c, &m, AbsentPolicy::Untouched, None, None).unwrap();
        assert_eq!(plans[0].keep, vec![2]);
        assert_eq!(plans[1].keep, vec![1, 2]);
        assert_eq!(plans[2].keep, vec![0, 1, 2, 3]);
        assert_eq!(plans[2].origin, "untouched");
        // absent=flat needs scores+top and fills the rest
        let scores: BTreeMap<usize, f64> = [(0, 0.1), (1, 0.9), (2, 0.5), (3, 0.2)].into_iter().collect();
        let plans2 = build_roster_plans(&c, &m, AbsentPolicy::Flat, Some((&scores, 3)), None).unwrap();
        assert_eq!(plans2[2].keep, vec![1, 2, 3]);
        assert_eq!(plans2[2].origin, "flat");
        assert_eq!(plans2[0].origin, "roster");
        // scores entry without any keep_top -> usage error
        let (m3, _a3) = parse_rosters(r#"{"0": {"scores": {"0": 1, "1": 2, "2": 3, "3": 4}}}"#).unwrap();
        assert!(build_roster_plans(&c, &m3, AbsentPolicy::Untouched, None, None).is_err());
        assert_eq!(build_roster_plans(&c, &m3, AbsentPolicy::Untouched, None, Some(2)).unwrap()[0].keep, vec![2, 3]);
        // out of range expert in a roster -> error
        let (m4, _a4) = parse_rosters(r#"{"0": [9]}"#).unwrap();
        assert!(build_roster_plans(&c, &m4, AbsentPolicy::Untouched, None, None).is_err());
        c.layers[0].n_experts = None;
        assert!(build_roster_plans(&c, &m, AbsentPolicy::Untouched, None, None).is_err());
    }
}

// ---------------------------------------------------------------------------
// 0.3.0 -- batch MODIFY ops-files, native task vectors, weight-diff compose
// ---------------------------------------------------------------------------

/// One op of a batch MODIFY ops-file: replace `bytes.len()` bytes of tensor
/// `tensor` at tensor-relative `offset`.
#[derive(Clone, Debug)]
pub struct ModifyOp {
    /// Target tensor name.
    pub tensor: String,
    /// Byte offset inside the tensor (default 0).
    pub offset: u64,
    /// Replacement bytes.
    pub bytes: Vec<u8>,
    /// Where the bytes came from (report label: `hex` or `file:PATH`).
    pub source: String,
}

/// Parse a batch-MODIFY ops payload: a JSON array of ops, or
/// `{"schema": "expert-forge-ops/v1"?, "ops": [...]}`. Each op object:
/// `{"tensor": NAME, "offset": N?, "bytes_hex": HEX | "bytes_file": PATH}`
/// (exactly one byte source). Returns `(source_label, ops)`.
///
/// ```
/// use expert_forge::ops::parse_ops_file;
/// let (label, ops) = parse_ops_file(r#"[{"tensor":"a.weight","offset":2,"bytes_hex":"deadbeef"}]"#).unwrap();
/// assert_eq!(label, "inline");
/// assert_eq!(ops[0].bytes, vec![0xde, 0xad, 0xbe, 0xef]);
/// assert_eq!(ops[0].offset, 2);
/// ```
pub fn parse_ops_file(src: &str) -> ForgeResult<(String, Vec<ModifyOp>)> {
    let trimmed = src.trim_start();
    let (label, text) = if trimmed.starts_with('[') || trimmed.starts_with('{') {
        ("inline".to_string(), src.to_string())
    } else {
        (
            format!("file:{src}"),
            fs::read_to_string(src).map_err(|e| ForgeError::Usage(format!("ops file {src}: {e}")))?,
        )
    };
    let v = J::parse(&text).map_err(|e| ForgeError::Usage(format!("ops JSON: {e}")))?;
    let items: Vec<J> = match &v {
        J::Arr(a) => a.clone(),
        J::Obj(pairs) => {
            for (k, _) in pairs {
                if k != "ops" && k != "schema" {
                    return Err(ForgeError::Usage(format!("ops wrapper key {k:?} unknown (ops / schema only)")));
                }
            }
            match v.get("ops") {
                Some(J::Arr(a)) => a.clone(),
                _ => return Err(ForgeError::Usage("ops object needs an \"ops\" array".into())),
            }
        }
        _ => return Err(ForgeError::Usage("ops payload must be a JSON array or {ops: [...]}".into())),
    };
    if items.is_empty() {
        return Err(ForgeError::Usage("ops payload is empty".into()));
    }
    let mut ops = Vec::with_capacity(items.len());
    for (i, it) in items.iter().enumerate() {
        let pairs = match it {
            J::Obj(p) => p.clone(),
            _ => return Err(ForgeError::Usage(format!("ops[{i}] must be an object"))),
        };
        let mut tensor: Option<String> = None;
        let mut offset: u64 = 0;
        let mut hex: Option<String> = None;
        let mut file: Option<String> = None;
        for (k, val) in pairs {
            match k.as_str() {
                "tensor" => tensor = Some(val.as_str().ok_or_else(|| ForgeError::Usage(format!("ops[{i}].tensor must be a string")))?.to_string()),
                "offset" => offset = j_usize(&val)? as u64,
                "bytes_hex" => hex = Some(val.as_str().ok_or_else(|| ForgeError::Usage(format!("ops[{i}].bytes_hex must be a string")))?.to_string()),
                "bytes_file" => file = Some(val.as_str().ok_or_else(|| ForgeError::Usage(format!("ops[{i}].bytes_file must be a string")))?.to_string()),
                other => return Err(ForgeError::Usage(format!("ops[{i}] key {other:?} unknown (tensor / offset / bytes_hex / bytes_file)"))),
            }
        }
        let tensor = tensor.ok_or_else(|| ForgeError::Usage(format!("ops[{i}] needs a tensor name")))?;
        let (bytes, source) = match (hex, file) {
            (Some(h), None) => (parse_bytes_arg(&h)?, "hex".to_string()),
            (None, Some(p)) => {
                let b = fs::read(&p).map_err(|e| ForgeError::Usage(format!("ops[{i}] bytes_file {p}: {e}")))?;
                (b, format!("file:{p}"))
            }
            (Some(_), Some(_)) => return Err(ForgeError::Usage(format!("ops[{i}] gives both bytes_hex and bytes_file"))),
            (None, None) => return Err(ForgeError::Usage(format!("ops[{i}] needs bytes_hex or bytes_file"))),
        };
        if bytes.is_empty() {
            return Err(ForgeError::Usage(format!("ops[{i}] byte source is empty")));
        }
        ops.push(ModifyOp { tensor, offset, bytes, source });
    }
    Ok((label, ops))
}

/// Reject ops whose [offset, offset+len) ranges overlap inside one tensor.
/// Exact adjacency is allowed; any shared byte is refused up-front (no silent
/// last-writer-wins).
fn check_ops_overlap(ops: &[ModifyOp]) -> ForgeResult<()> {
    let mut by_tensor: BTreeMap<&str, Vec<(u64, u64, usize)>> = BTreeMap::new();
    for (i, o) in ops.iter().enumerate() {
        by_tensor.entry(o.tensor.as_str()).or_default().push((o.offset, o.offset + o.bytes.len() as u64, i));
    }
    for (t, mut spans) in by_tensor {
        spans.sort();
        for w in spans.windows(2) {
            if w[1].0 < w[0].1 {
                return Err(ForgeError::Usage(format!(
                    "ops[{}] and ops[{}] overlap in tensor {t}: [{}..{}) vs [{}..{}) -- split across journals or merge the ranges",
                    w[0].2, w[1].2, w[0].0, w[0].1, w[1].0, w[1].1
                )));
            }
        }
    }
    Ok(())
}

/// MODIFY (batch): apply an ops-file through ONE gguf-mmap file journal --
/// the answer to exp #14's "238 CLI calls per transfer is the friction". Ops
/// are applied in file order (each its own PatchRecord, so undo replays them
/// newest-first), overlapping ops in one tensor are refused BEFORE any byte
/// moves, and the backup/undo semantics are exactly single [`modify_file`].
pub fn modify_ops_file(gguf: &Path, ops: &[ModifyOp], journal_path: &Path, whole_sha: bool) -> ForgeResult<OpOutcome> {
    if ops.is_empty() {
        return Err(ForgeError::Usage("batch modify needs at least one op".into()));
    }
    check_ops_overlap(ops)?;
    let (before_sha, size) = if whole_sha { sha256_file(gguf)? } else { (String::new(), fs::metadata(gguf).map_err(ForgeError::Io)?.len()) };
    let g = GgufFile::open_rw(gguf).map_err(|e| ForgeError::Usage(format!("{}: {e} (modify needs a writable file)", gguf.display())))?;
    if let Some(p) = journal_path.parent() {
        if !p.as_os_str().is_empty() {
            fs::create_dir_all(p).map_err(|e| ForgeError::Usage(format!("journal dir {}: {e}", p.display())))?;
        }
    }
    let mut journal = Journal::open(journal_path)?;
    let mut applied: Vec<J> = Vec::with_capacity(ops.len());
    let mut touched: Vec<&str> = Vec::new();
    let mut total_bytes = 0u64;
    for (i, op) in ops.iter().enumerate() {
        let t = g.tensor(&op.tensor).ok_or_else(|| ForgeError::Usage(format!("ops[{i}]: tensor {:?} not found in {}", op.tensor, gguf.display())))?.clone();
        let tlen = t.byte_len().ok_or_else(|| ForgeError::Usage(format!("ops[{i}]: {}: unknown dtype code {}", op.tensor, t.dtype.code)))?;
        if op.offset.checked_add(op.bytes.len() as u64).map(|e| e > tlen).unwrap_or(true) {
            return Err(ForgeError::Usage(format!("ops[{i}]: {}: patch {} bytes at offset {} exceeds tensor length {tlen}", op.tensor, op.bytes.len(), op.offset)));
        }
        let rec = journal.patch(&g, &t, op.offset, &op.bytes)?;
        if !touched.contains(&op.tensor.as_str()) {
            touched.push(op.tensor.as_str());
        }
        total_bytes += op.bytes.len() as u64;
        applied.push(J::obj(vec![
            ("op".into(), J::num_u(i as u64)),
            ("tensor".into(), J::Str(op.tensor.clone())),
            ("offset_in_tensor".into(), J::num_u(op.offset)),
            ("len".into(), J::num_u(op.bytes.len() as u64)),
            ("bytes_source".into(), J::Str(op.source.clone())),
            ("record".into(), record_json(&rec)),
        ]));
    }
    if journal.verify(&g)? != 0 {
        return Err(ForgeError::Gate("post-patch verify: bytes do not match the journal's after-digests".into()));
    }
    let warns = g.validate()?;
    if !warns.is_empty() {
        return Err(ForgeError::Gate(format!("post-patch validate warnings: {warns:?}")));
    }
    let records: Vec<J> = journal.records().iter().map(record_json).collect();
    let (after_sha, out_size) = if whole_sha { sha256_file(gguf)? } else { (String::new(), size) };
    let selection = J::obj(vec![
        ("batch".into(), J::Bool(true)),
        ("ops_count".into(), J::num_u(ops.len() as u64)),
        ("tensors_touched".into(), J::Arr(touched.iter().map(|t| J::Str(t.to_string())).collect())),
        ("total_bytes".into(), J::num_u(total_bytes)),
        ("overlap_check".into(), J::Str("passed: no overlapping [offset, offset+len) ranges per tensor (adjacency allowed)".into())),
        ("applied".into(), J::Arr(applied)),
    ]);
    let journalv = J::obj(vec![
        ("method".into(), J::Str("file-journal-batch".into())),
        ("reason".into(), J::Str("one pass, one journal: every op is its own PatchRecord in the SAME gguf-mmap journal (sha256 before/after + backup + undo), so a whole-model patch-set lands without 238 CLI invocations".into())),
        ("journal_path".into(), J::Str(journal_path.display().to_string())),
        ("backup_dir".into(), J::Str(format!("{}.d", journal_path.display()))),
        ("records".into(), J::Arr(records)),
        ("undo".into(), J::Str(format!("expert-forge undo {} --file {}", journal_path.display(), gguf.display()))),
    ]);
    let mut out_pairs: Vec<(String, J)> = vec![
        ("path".to_string(), J::Str(gguf.display().to_string())),
        ("size_bytes".to_string(), J::num_u(out_size)),
        ("in_place".to_string(), J::Bool(true)),
        ("verified".to_string(), J::Bool(true)),
    ];
    if whole_sha {
        out_pairs.push(("sha256_before".to_string(), J::Str(before_sha.clone())));
        out_pairs.push(("sha256".to_string(), J::Str(after_sha)));
    } else {
        out_pairs.push(("sha256".to_string(), J::Null));
        out_pairs.push(("sha256_note".to_string(), J::Str("whole-file sha256 not computed (pass --sha; region digests are in the journal records)".into())));
    }
    let inputs = vec![J::obj(vec![
        ("path".into(), J::Str(gguf.display().to_string())),
        ("role".into(), J::Str("target (batch modify)".into())),
        ("size_bytes".into(), J::num_u(size)),
        ("sha256".into(), if whole_sha { J::Str(before_sha) } else { J::Null }),
        ("architecture".into(), g.architecture().map(|s| J::Str(s.to_string())).unwrap_or(J::Null)),
        ("tensor_count".into(), J::num_u(g.tensor_count() as u64)),
    ])];
    let honesty = vec![
        format!("batch MODIFY edited {total_bytes} bytes across {} tensor(s) IN PLACE through one journal of {} record(s) -- undo restores byte-identically", touched.len(), ops.len()),
        "ops are applied in file order and each op's original bytes are backed up BEFORE its write; overlapping ops in one tensor are refused up-front (no silent last-writer-wins)".into(),
        "journal records share gguf-mmap's PatchRecord schema (target: file), so #13-style tapes and single-modify journals compose with this file".into(),
    ];
    Ok(OpOutcome { op: "modify", inputs, selection, output: J::Obj(out_pairs), journal: journalv, honesty })
}

/// Chunked byte-equality of two tensors (nothing sampled).
fn tensors_bytes_equal(a: &GgufFile, at: &gguf_mmap::TensorInfo, b: &GgufFile, bt: &gguf_mmap::TensorInfo) -> ForgeResult<bool> {
    let tlen = match at.byte_len() {
        Some(n) => n,
        None => return Err(ForgeError::Usage(format!("{}: unknown dtype", at.name))),
    };
    const CH: u64 = 8 << 20;
    let mut off = 0u64;
    while off < tlen {
        let n = CH.min(tlen - off) as usize;
        if a.read_tensor_chunk(at, off, n)? != b.read_tensor_chunk(bt, off, n)? {
            return Ok(false);
        }
        off += n as u64;
    }
    Ok(true)
}

/// Chunked sha256 of one tensor's bytes.
fn tensor_sha(g: &GgufFile, t: &gguf_mmap::TensorInfo) -> ForgeResult<String> {
    use gguf_mmap::Sha256;
    let tlen = match t.byte_len() {
        Some(n) => n,
        None => return Err(ForgeError::Usage(format!("{}: unknown dtype", t.name))),
    };
    const CH: usize = 8 << 20;
    let mut h = Sha256::new();
    let mut off = 0u64;
    while off < tlen {
        let n = CH.min((tlen - off) as usize);
        h = h.update(&g.read_tensor_chunk(t, off, n)?);
        off += n as u64;
    }
    Ok(h.finish_hex())
}

/// Default taskvec journal path: `<output>.taskvec.journal.jsonl`.
pub fn taskvec_journal_path(output: &Path) -> PathBuf {
    let mut s = output.as_os_str().to_os_string();
    s.push(".taskvec.journal.jsonl");
    PathBuf::from(s)
}

/// Default compose journal path: `<output>.compose.journal.jsonl`.
pub fn compose_journal_path(output: &Path) -> PathBuf {
    let mut s = output.as_os_str().to_os_string();
    s.push(".compose.journal.jsonl");
    PathBuf::from(s)
}

/// Per-dtype error/stats accumulator for the taskvec report block.
struct DtypeAgg {
    tag: &'static str,
    tensors: usize,
    blocks: u64,
    elems: u64,
    err_sum: f64,
    err_max: f64,
    abs_tgt_sum: f64,
}

impl DtypeAgg {
    fn merge(&mut self, a: &Agg) {
        self.blocks += a.blocks;
        self.elems += a.elems;
        self.err_sum += a.err_sum;
        self.err_max = self.err_max.max(a.err_max);
        self.abs_tgt_sum += a.abs_target_sum;
    }
    fn value(&self) -> J {
        J::obj(vec![
            ("tensors".into(), J::num_u(self.tensors as u64)),
            ("blocks".into(), J::num_u(self.blocks)),
            ("elems".into(), J::num_u(self.elems)),
            ("err_mean_abs".into(), J::num_f(if self.elems > 0 { self.err_sum / self.elems as f64 } else { 0.0 })),
            ("err_max_abs".into(), J::num_f(self.err_max)),
            ("target_absmean".into(), J::num_f(if self.elems > 0 { self.abs_tgt_sum / self.elems as f64 } else { 0.0 })),
            ("err_mean_relative".into(), J::num_f(if self.abs_tgt_sum > 0.0 { self.err_sum / self.abs_tgt_sum } else { 0.0 })),
            ("note".into(), J::Str("err = |requantized-dequantized - f64 target| per element; zero on the lam=0/1 anchor paths by definition".into())),
        ])
    }
}

/// TASKVEC (0.3 headline): `output = base + lambda*(target - base)` computed
/// per dequantized element and requantized onto the interpolated grid -- the
/// native in-tool port of exp #14's numpy path (see [`crate::quant`]).
///
/// Census: every tensor present in both files is byte-compared (chunked, none
/// sampled). Tensors whose dims/dtype differ are exit-2 (no elementwise
/// meaning), as are differing tensors whose dtype has no exact dequant/requant
/// path -- nothing is ever approximated silently. `tensors`/`layers` restrict
/// which DIFFERING tensors move (the rest stay at base and are reported as
/// `tensors_filtered_out`).
///
/// Mechanics: the base container is repacked to `output` (gguf-mmap's `.part`
/// + reopen-validate gate), then every changed tensor lands as ONE journaled
/// PatchRecord (undoable). At lambda==1.0 every rebuilt tensor MUST equal the
/// target's bytes (digest-checked per tensor); any mismatch is a gate failure
/// -- a task vector that is not the target at full strength is never shipped.
pub fn taskvec_file(
    base: &Path,
    target: &Path,
    output: &Path,
    lambda: f64,
    tensors: &[String],
    layers: &[usize],
    max_staging_bytes: u64,
) -> ForgeResult<OpOutcome> {
    if !lambda.is_finite() {
        return Err(ForgeError::Usage(format!("--lambda must be finite, got {lambda}")));
    }
    let bg = GgufFile::open(base)?;
    let tg = GgufFile::open(target)?;
    let (base_sha, base_size) = sha256_file(base)?;
    let (target_sha, target_size) = sha256_file(target)?;
    let tmap: BTreeMap<&str, &gguf_mmap::TensorInfo> = tg.tensors().iter().map(|t| (t.name.as_str(), t)).collect();
    let bmap: BTreeMap<&str, &gguf_mmap::TensorInfo> = bg.tensors().iter().map(|t| (t.name.as_str(), t)).collect();
    let only_base: Vec<&str> = bmap.keys().copied().filter(|n| !tmap.contains_key(n)).collect();
    let only_target: Vec<&str> = tmap.keys().copied().filter(|n| !bmap.contains_key(n)).collect();
    if !only_base.is_empty() || !only_target.is_empty() {
        return Err(ForgeError::Usage(format!(
            "tensor sets differ (task arithmetic needs identical directories): only-in-base {:?}, only-in-target {:?}",
            only_base.iter().take(10).collect::<Vec<_>>(),
            only_target.iter().take(10).collect::<Vec<_>>()
        )));
    }
    if !tensors.is_empty() {
        for n in tensors {
            if !bmap.contains_key(n.as_str()) {
                return Err(ForgeError::Usage(format!("--tensors: {n:?} not in base")));
            }
        }
    }
    let layer_pref: Vec<String> = layers.iter().map(|l| format!("blk.{l}.")).collect();
    for p in &layer_pref {
        if !bg.tensors().iter().any(|t| t.name.starts_with(p.as_str())) {
            return Err(ForgeError::Usage(format!("--layer: no tensor starts with {p:?} in base")));
        }
    }
    let in_filter = |name: &str| -> bool {
        (tensors.is_empty() || tensors.iter().any(|t| t == name))
            && (layer_pref.is_empty() || layer_pref.iter().any(|p| name.starts_with(p.as_str())))
    };

    let mut differing: Vec<(&gguf_mmap::TensorInfo, QKind)> = Vec::new();
    let mut layout_mismatch: Vec<String> = Vec::new();
    let mut unsupported: Vec<String> = Vec::new();
    let mut identical = 0usize;
    let mut filtered_out = 0usize;
    for bt in bg.tensors() {
        let tt = tmap[bt.name.as_str()];
        if bt.dims != tt.dims || bt.dtype.code != tt.dtype.code {
            layout_mismatch.push(format!("{}: base {:?} dtype {} vs target {:?} dtype {}", bt.name, bt.dims, bt.dtype, tt.dims, tt.dtype));
            continue;
        }
        if bt.byte_len().is_none() {
            layout_mismatch.push(format!("{}: unknown dtype code {} (no size traits)", bt.name, bt.dtype.code));
            continue;
        }
        if !tensors_bytes_equal(&bg, bt, &tg, tt)? {
            if !in_filter(&bt.name) {
                filtered_out += 1;
                continue;
            }
            match quant::kind_of(bt.dtype) {
                Some(k) => {
                    let bl = k.block_bytes() as u64;
                    if bt.byte_len().map(|n| n % bl != 0).unwrap_or(true) {
                        unsupported.push(format!("{}: {} bytes is not a whole number of {bl}-byte {} blocks (ragged tail refused, not approximated)", bt.name, bt.byte_len().unwrap_or(0), k.tag()));
                    } else {
                        differing.push((bt, k));
                    }
                }
                None => unsupported.push(format!("{}: dtype {} has no exact dequant/requant path in 0.3.0 (supported: f32 f16 bf16 q4_0 q4_1 q5_0 q5_1 q8_0 q4_K q5_K q6_K) -- refusing rather than approximating", bt.name, bt.dtype)),
            }
        } else {
            identical += 1;
        }
    }
    if !layout_mismatch.is_empty() {
        return Err(ForgeError::Usage(format!(
            "layout mismatch (dims/dtype must match per tensor): {}",
            layout_mismatch.iter().take(10).cloned().collect::<Vec<_>>().join(" | ")
        )));
    }
    if !unsupported.is_empty() {
        return Err(ForgeError::Usage(format!(
            "unsupported dtype in changed tensors ({} total): {}",
            unsupported.len(),
            unsupported.iter().take(10).cloned().collect::<Vec<_>>().join(" | ")
        )));
    }
    if differing.is_empty() {
        return Err(ForgeError::Usage(if filtered_out > 0 { "no differing tensors left after the --tensors/--layer filter".into() } else { "base and target tensors are byte-identical -- nothing to compose".into() }));
    }
    let max_tensor = differing.iter().map(|(t, _)| t.byte_len().unwrap_or(0)).max().unwrap_or(0);
    if max_staging_bytes > 0 && max_tensor > max_staging_bytes {
        return Err(ForgeError::Refused(format!(
            "taskvec stages one tensor at a time; the largest differing tensor is {} MiB > --max-replace-mib {} (raise deliberately)",
            max_tensor / (1 << 20),
            max_staging_bytes / (1 << 20)
        )));
    }

    let surgery = format!(
        "taskvec: base + {lambda}*(target-base) on {} of {} tensors ({identical} byte-identical); base sha {base_sha}, target sha {target_sha}",
        differing.len(),
        bg.tensor_count()
    );
    let mut set_metadata: Vec<(String, Value)> = Vec::new();
    provenance_meta(&mut set_metadata, "taskvec", &surgery, &[base_sha.clone(), target_sha.clone()]);
    let rep = bg.repack(output, &RepackEdits { set_metadata, ..Default::default() })?;
    let jpath = taskvec_journal_path(output);
    if let Some(p) = jpath.parent() {
        if !p.as_os_str().is_empty() {
            fs::create_dir_all(p).map_err(|e| ForgeError::Usage(format!("journal dir {}: {e}", p.display())))?;
        }
    }
    let og = GgufFile::open_rw(output)?;
    let mut journal = Journal::open(&jpath)?;
    let mut dtype_aggs: BTreeMap<&'static str, DtypeAgg> = BTreeMap::new();
    let mut rows: Vec<J> = Vec::new();
    let mut exact_count = 0usize;
    let mut exact_mismatch: Vec<String> = Vec::new();
    let anchor: Option<&str> = if lambda == 1.0 { Some("target") } else if lambda == 0.0 { Some("base") } else { None };
    let mut staged_bytes = 0u64;
    for (bt, kind) in &differing {
        let tt = tmap[bt.name.as_str()];
        let ot = og.tensor(&bt.name).ok_or_else(|| ForgeError::Gate(format!("repacked output lost tensor {}", bt.name)))?.clone();
        let tlen = bt.byte_len().unwrap_or(0) as usize;
        let mut out = vec![0u8; tlen];
        let bl = kind.block_bytes();
        let chunk = (65536usize * bl).min(tlen.max(1));
        let mut agg = Agg::default();
        let mut off = 0usize;
        while off < tlen {
            let n = chunk.min(tlen - off);
            let ab = bg.read_tensor_chunk(bt, off as u64, n)?;
            let tb = tg.read_tensor_chunk(tt, off as u64, n)?;
            agg.merge(&quant::task_vec(*kind, &ab, &tb, lambda, &mut out[off..off + n]).map_err(ForgeError::Usage)?);
            off += n;
        }
        let out_sha = gguf_mmap::sha256_hex(&out);
        if let Some(which) = anchor {
            let ref_sha = if which == "target" { tensor_sha(&tg, tt)? } else { tensor_sha(&bg, bt)? };
            if out_sha == ref_sha {
                exact_count += 1;
            } else {
                exact_mismatch.push(format!("{}: rebuilt {out_sha} != {which} {ref_sha}", bt.name));
            }
        }
        let rec = journal.patch(&og, &ot, 0, &out)?;
        if rec.sha256_after != out_sha {
            return Err(ForgeError::Gate(format!("journal digest disagreement on {}: {} vs {}", bt.name, rec.sha256_after, out_sha)));
        }
        staged_bytes += tlen as u64;
        let e = dtype_aggs.entry(kind.tag()).or_insert_with(|| DtypeAgg { tag: kind.tag(), tensors: 0, blocks: 0, elems: 0, err_sum: 0.0, err_max: 0.0, abs_tgt_sum: 0.0 });
        e.tensors += 1;
        e.merge(&agg);
        rows.push(J::obj(vec![
            ("name".into(), J::Str(bt.name.clone())),
            ("dtype".into(), J::Str(kind.tag().to_string())),
            ("byte_len".into(), J::num_u(tlen as u64)),
            ("blocks".into(), J::num_u(agg.blocks)),
            ("err_mean_abs".into(), J::num_f(if agg.elems > 0 { agg.err_sum / agg.elems as f64 } else { 0.0 })),
            ("err_max_abs".into(), J::num_f(agg.err_max)),
            ("sha256_written".into(), J::Str(out_sha)),
        ]));
    }
    if !exact_mismatch.is_empty() {
        return Err(ForgeError::Gate(format!(
            "lambda={lambda} exactness violated on {} tensor(s) -- a task vector at lambda=1 that is not byte-identical to the target is never shipped: {} (output {} carries the pure-base repack; its taskvec journal is undoable)",
            exact_mismatch.len(),
            exact_mismatch.iter().take(10).cloned().collect::<Vec<_>>().join(" | "),
            output.display()
        )));
    }
    if journal.verify(&og)? != 0 {
        return Err(ForgeError::Gate("post-patch journal verify: regions do not match their after-digests".into()));
    }
    let warns = og.validate()?;
    if !warns.is_empty() {
        return Err(ForgeError::Gate(format!("post-patch validate warnings: {warns:?}")));
    }
    let (out_sha, out_size) = sha256_file(output)?;
    let dtype_block: Vec<(String, J)> = dtype_aggs.values().map(|d| (d.tag.to_string(), d.value())).collect();
    let selection = J::obj(vec![
        ("lambda".into(), J::num_f(lambda)),
        ("lambda_anchor".into(), J::Str(match anchor {
            Some("target") => "lambda=1.0 anchor: target bytes emitted byte-for-byte (exp #14 definition anchor; the non-shortcut requant is proven nibble-exact in tests)".into(),
            Some(_) => "lambda=0.0 anchor: base bytes emitted byte-for-byte".into(),
            None => "full interpolation: f16 scale blend, f64 elementwise target, round-half-even nearest requant (#14 numpy port)".into(),
        })),
        ("tensors_total".into(), J::num_u(bg.tensor_count() as u64)),
        ("tensors_changed".into(), J::num_u(differing.len() as u64)),
        ("tensors_identical".into(), J::num_u(identical as u64)),
        ("tensors_filtered_out".into(), J::num_u(filtered_out as u64)),
        ("filters".into(), J::obj(vec![
            ("tensors".into(), J::Arr(tensors.iter().map(|s| J::Str(s.clone())).collect())),
            ("layers".into(), J::Arr(layers.iter().map(|l| J::num_u(*l as u64)).collect())),
        ])),
        ("exactness_at_lambda1".into(), J::obj(vec![
            ("applied".into(), J::Bool(anchor == Some("target"))),
            ("tensors_checked".into(), J::num_u(if anchor == Some("target") { differing.len() } else { 0 } as u64)),
            ("tensors_exact".into(), J::num_u(if anchor == Some("target") { exact_count } else { 0 } as u64)),
            ("mismatched_tensors".into(), J::Arr(vec![])),
            ("note".into(), J::Str(if anchor == Some("target") { "every changed tensor's rebuilt bytes equal the target tensor's bytes (digest-checked per tensor); identical tensors were already equal".into() } else { "lambda=1.0 exactness is only asserted at lambda=1.0; lambda=0.0 checks base equality instead".into() })),
        ])),
        ("tensors".into(), J::Arr(rows)),
        ("requant_error_by_dtype".into(), J::Obj(dtype_block)),
        ("staged_bytes_total".into(), J::num_u(staged_bytes)),
    ]);
    let journalv = J::obj(vec![
        ("method".into(), J::Str("repack + file-journal patch".into())),
        ("reason".into(), J::Str("base container restreamed through gguf-mmap's repack .part gate; every task-arithmetic tensor lands as ONE PatchRecord in the output journal (modify/glue schema family), so the whole vector is undoable back to the pure-base repack".into())),
        ("gguf_repack".into(), J::parse(&rep.to_json()).map_err(|e| ForgeError::Witness(format!("repack report parse: {e}")))?),
        ("patch_journal".into(), J::obj(vec![
            ("path".into(), J::Str(jpath.display().to_string())),
            ("backup_dir".into(), J::Str(format!("{}.d", jpath.display()))),
            ("records".into(), J::Arr(journal.records().iter().map(record_json).collect())),
            ("undo".into(), J::Str(format!("expert-forge undo {} --file {}", jpath.display(), output.display()))),
        ])),
    ]);
    let output_obj = J::obj(vec![
        ("path".into(), J::Str(output.display().to_string())),
        ("size_bytes".into(), J::num_u(out_size)),
        ("sha256".into(), J::Str(out_sha)),
        ("tensor_count".into(), J::num_u(og.tensor_count() as u64)),
        ("verified".into(), J::Bool(true)),
    ]);
    let inputs = vec![
        J::obj(vec![
            ("path".into(), J::Str(base.display().to_string())),
            ("role".into(), J::Str("base (A)".into())),
            ("size_bytes".into(), J::num_u(base_size)),
            ("sha256".into(), J::Str(base_sha)),
            ("architecture".into(), bg.architecture().map(|s| J::Str(s.to_string())).unwrap_or(J::Null)),
            ("tensor_count".into(), J::num_u(bg.tensor_count() as u64)),
        ]),
        J::obj(vec![
            ("path".into(), J::Str(target.display().to_string())),
            ("role".into(), J::Str("target (B)".into())),
            ("size_bytes".into(), J::num_u(target_size)),
            ("sha256".into(), J::Str(target_sha)),
            ("architecture".into(), tg.architecture().map(|s| J::Str(s.to_string())).unwrap_or(J::Null)),
            ("tensor_count".into(), J::num_u(tg.tensor_count() as u64)),
        ]),
    ];
    let mut honesty = base_honesty();
    honesty.push("census is exact: every tensor byte-compared in chunks (nothing sampled); layout mismatches and unimplementable dtypes are exit-2 refusals, never silent skips".into());
    honesty.push(format!("output container is BASE's (header/metadata from base; {surgery}); the vector lives in tensor data only -- label bytes are not patched (per exp #14)"));
    honesty.push("per-dtype err = |requantized-dequantized - f64 target| (the requant cost of the grid, NOT model distance); worked example #14: lambda=0.5 q4_0 mean 4.3e-5 ~= 0.34% of mean weight magnitude, lambda=1.0 byte-exact 238/238".into());
    if anchor.is_some() {
        honesty.push("lambda anchor path active: bytes emitted by the 0/1 copy anchor (exact by definition), so error stats are zero by definition on this path".into());
    }
    Ok(OpOutcome { op: "taskvec", inputs, selection, output: output_obj, journal: journalv, honesty })
}

/// COMPOSE (0.3): consume a `weight-diff/v1` 0.2.0 report and make BASE's
/// listed tensors equal the donor's -- expert-transplant BY REPORT. Content
/// anchored: base's whole-file sha256 MUST equal the report's `a_sha256` and
/// the b-file's sha MUST equal its `b_sha256` (exactly the digest fields
/// weight-diff 0.2.0 added; the 0.2 deferral of this verb is resolved).
///
/// This applies weight-diff's CENSUS (the per-tensor bytes-differ list): the
/// listed tensors are copied from the b-file, journal + gate like glue. It is
/// NOT arithmetic -- task arithmetic is [`taskvec_file`]. Only `bytes_differ`
/// tensors transplant; shape/dtype/only_a/only_b statuses are refused (those
/// need the structural surgery verbs).
pub fn compose_file(base: &Path, report_path: &Path, output: &Path) -> ForgeResult<OpOutcome> {
    let rtext = fs::read_to_string(report_path).map_err(|e| ForgeError::Usage(format!("report {}: {e}", report_path.display())))?;
    let rv = J::parse(&rtext).map_err(|e| ForgeError::Usage(format!("weight-diff report JSON: {e}")))?;
    if rv.get("schema").and_then(|v| v.as_str()) != Some("weight-diff/v1") {
        return Err(ForgeError::Usage(format!("report schema must be weight-diff/v1, got {:?}", rv.get("schema").and_then(|v| v.as_str()))));
    }
    let report_sha = gguf_mmap::sha256_hex(rtext.as_bytes());
    let need_anchor = |slot: &str| -> ForgeResult<String> {
        rv.get(slot)
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .ok_or_else(|| ForgeError::Usage(format!("report {slot} is null/missing -- meta-only reports carry no content anchor; rerun weight-diff --json without --meta-only")))
    };
    let a_expect = need_anchor("a_sha256")?;
    let b_expect = need_anchor("b_sha256")?;
    let (a_actual, a_size) = sha256_file(base)?;
    if a_actual != a_expect {
        return Err(ForgeError::Usage(format!(
            "content anchor mismatch: base {} sha256 {a_actual} != report a_sha256 {a_expect} -- this report was computed against different content",
            base.display()
        )));
    }
    let b_path = PathBuf::from(rv.get("b").and_then(|v| v.as_str()).ok_or_else(|| ForgeError::Usage("report b path missing".to_string()))?);
    if !b_path.exists() {
        return Err(ForgeError::Usage(format!("report's b-file {} does not exist", b_path.display())));
    }
    let (b_actual, b_size) = sha256_file(&b_path)?;
    if b_actual != b_expect {
        return Err(ForgeError::Usage(format!("content anchor mismatch: donor {} sha256 {b_actual} != report b_sha256 {b_expect}", b_path.display())));
    }
    let bg = GgufFile::open(base)?;
    let dg = GgufFile::open(&b_path)?;
    let rows = match rv.get("tensors") {
        Some(J::Arr(a)) => a.clone(),
        _ => return Err(ForgeError::Usage("report tensors must be an array".into())),
    };
    let mut transplant: Vec<(String, Option<String>)> = Vec::new();
    let mut equal_skipped = 0usize;
    let mut structural: Vec<String> = Vec::new();
    for row in &rows {
        let name = row.get("name").and_then(|v| v.as_str()).ok_or_else(|| ForgeError::Usage("report tensor row missing name".into()))?.to_string();
        let status = row.get("status").and_then(|v| v.as_str()).unwrap_or("?").to_string();
        match status.as_str() {
            "equal" => equal_skipped += 1,
            "bytes_differ" => transplant.push((name, row.get("sha256_b").and_then(|v| v.as_str()).map(|s| s.to_string()))),
            other => structural.push(format!("{name}: {other}")),
        }
    }
    if !structural.is_empty() {
        return Err(ForgeError::Usage(format!(
            "report lists structural differences compose cannot apply ({}): {} -- compose replaces same-shape tensor bytes; shapes/dtypes/exclusives need the surgery verbs",
            structural.len(),
            structural.iter().take(10).cloned().collect::<Vec<_>>().join(" | ")
        )));
    }
    if transplant.is_empty() {
        return Err(ForgeError::Usage("report lists no bytes_differ tensors -- nothing to compose".into()));
    }
    for (name, _) in &transplant {
        let bt = bg.tensor(name).ok_or_else(|| ForgeError::Usage(format!("tensor {name:?} not in base")))?;
        let dt = dg.tensor(name).ok_or_else(|| ForgeError::Usage(format!("tensor {name:?} not in donor")))?;
        if bt.dims != dt.dims || bt.dtype.code != dt.dtype.code {
            return Err(ForgeError::Usage(format!("tensor {name:?}: base {:?} {} vs donor {:?} {}", bt.dims, bt.dtype, dt.dims, dt.dtype)));
        }
    }
    let surgery = format!("compose: {} tensors from donor {} (sha {b_actual}) per weight-diff report {} (report sha {report_sha})", transplant.len(), b_path.display(), report_path.display());
    let mut set_metadata: Vec<(String, Value)> = Vec::new();
    provenance_meta(&mut set_metadata, "compose", &surgery, &[a_actual.clone(), b_actual.clone()]);
    let rep = bg.repack(output, &RepackEdits { set_metadata, ..Default::default() })?;
    let jpath = compose_journal_path(output);
    if let Some(p) = jpath.parent() {
        if !p.as_os_str().is_empty() {
            fs::create_dir_all(p).map_err(|e| ForgeError::Usage(format!("journal dir {}: {e}", p.display())))?;
        }
    }
    let og = GgufFile::open_rw(output)?;
    let mut journal = Journal::open(&jpath)?;
    let mut rows_out: Vec<J> = Vec::new();
    let mut total_bytes = 0u64;
    for (name, sha_b) in &transplant {
        let ot = og.tensor(name).ok_or_else(|| ForgeError::Gate(format!("repacked output lost tensor {name}")))?.clone();
        let dt = dg.tensor(name).expect("checked").clone();
        let tlen = dt.byte_len().ok_or_else(|| ForgeError::Usage(format!("{name}: unknown dtype")))? as usize;
        let mut off = 0usize;
        const CH: usize = 8 << 20;
        let mut acc = gguf_mmap::Sha256::new();
        while off < tlen {
            let n = CH.min(tlen - off);
            let bytes = dg.read_tensor_chunk(&dt, off as u64, n)?;
            acc = acc.update(&bytes);
            journal.patch(&og, &ot, off as u64, &bytes)?;
            off += n;
        }
        let got = acc.finish_hex();
        if let Some(want) = sha_b {
            if *want != got {
                return Err(ForgeError::Gate(format!("tensor {name}: donor read {got} != report sha256_b {want}")));
            }
        }
        total_bytes += tlen as u64;
        rows_out.push(J::obj(vec![
            ("name".into(), J::Str(name.clone())),
            ("byte_len".into(), J::num_u(tlen as u64)),
            ("sha256_b_expected".into(), sha_b.as_ref().map(|s| J::Str(s.clone())).unwrap_or(J::Null)),
            ("sha256_applied".into(), J::Str(got)),
            ("digest_anchor".into(), J::Bool(sha_b.is_some())),
        ]));
    }
    if journal.verify(&og)? != 0 {
        return Err(ForgeError::Gate("post-patch journal verify: regions do not match their after-digests".into()));
    }
    let warns = og.validate()?;
    if !warns.is_empty() {
        return Err(ForgeError::Gate(format!("post-patch validate warnings: {warns:?}")));
    }
    let (out_sha, out_size) = sha256_file(output)?;
    let selection = J::obj(vec![
        ("report_path".into(), J::Str(report_path.display().to_string())),
        ("report_sha256".into(), J::Str(report_sha.clone())),
        ("anchors".into(), J::obj(vec![
            ("a_sha256_report".into(), J::Str(a_expect)),
            ("a_sha256_actual".into(), J::Str(a_actual.clone())),
            ("a_match".into(), J::Bool(true)),
            ("b_sha256_report".into(), J::Str(b_expect)),
            ("b_sha256_actual".into(), J::Str(b_actual.clone())),
            ("b_match".into(), J::Bool(true)),
            ("note".into(), J::Str("whole-file digest anchors (weight-diff 0.2.0 fields): compose refuses unless BOTH files match the report byte-for-byte".into())),
        ])),
        ("tensors_transplanted".into(), J::num_u(transplant.len() as u64)),
        ("tensors_skipped_equal".into(), J::num_u(equal_skipped as u64)),
        ("total_bytes".into(), J::num_u(total_bytes)),
        ("tensors".into(), J::Arr(rows_out)),
        ("census_note".into(), J::Str("this verb applies weight-diff's CENSUS (which tensors differ) -- listed tensors are copied from the donor; per-tensor arithmetic is the taskvec verb".into())),
    ]);
    let journalv = J::obj(vec![
        ("method".into(), J::Str("repack + file-journal patch".into())),
        ("reason".into(), J::Str("base restreamed through the repack gate; each transplanted tensor lands through the compose journal as PatchRecords (chunked for big tensors), undoable to the pure-base repack".into())),
        ("gguf_repack".into(), J::parse(&rep.to_json()).map_err(|e| ForgeError::Witness(format!("repack report parse: {e}")))?),
        ("patch_journal".into(), J::obj(vec![
            ("path".into(), J::Str(jpath.display().to_string())),
            ("backup_dir".into(), J::Str(format!("{}.d", jpath.display()))),
            ("records".into(), J::Arr(journal.records().iter().map(record_json).collect())),
            ("undo".into(), J::Str(format!("expert-forge undo {} --file {}", jpath.display(), output.display()))),
        ])),
    ]);
    let output_obj = J::obj(vec![
        ("path".into(), J::Str(output.display().to_string())),
        ("size_bytes".into(), J::num_u(out_size)),
        ("sha256".into(), J::Str(out_sha)),
        ("tensor_count".into(), J::num_u(og.tensor_count() as u64)),
        ("verified".into(), J::Bool(true)),
    ]);
    let inputs = vec![
        J::obj(vec![
            ("path".into(), J::Str(base.display().to_string())),
            ("role".into(), J::Str("a (base)".into())),
            ("size_bytes".into(), J::num_u(a_size)),
            ("sha256".into(), J::Str(a_actual)),
            ("architecture".into(), bg.architecture().map(|s| J::Str(s.to_string())).unwrap_or(J::Null)),
        ]),
        J::obj(vec![
            ("path".into(), J::Str(b_path.display().to_string())),
            ("role".into(), J::Str("b (donor)".into())),
            ("size_bytes".into(), J::num_u(b_size)),
            ("sha256".into(), J::Str(b_actual)),
            ("architecture".into(), dg.architecture().map(|s| J::Str(s.to_string())).unwrap_or(J::Null)),
        ]),
        J::obj(vec![
            ("path".into(), J::Str(report_path.display().to_string())),
            ("role".into(), J::Str("weight-diff/v1 report".into())),
            ("sha256".into(), J::Str(report_sha.clone())),
        ]),
    ];
    let mut honesty = base_honesty();
    honesty.push("COMPOSE composes weight-diff's CENSUS, not arithmetic: listed tensors are transplanted byte-for-byte from the donor (digest-verified against the report's per-tensor sha256_b when present); A + (B - A) arithmetic is taskvec".into());
    honesty.push("content-anchored end to end: whole-file a_sha256/b_sha256 verified before any write; a report whose anchors do not match the files on disk is exit-2 (the digest fields weight-diff 0.2.0 added are the point)".into());
    honesty.push(format!("report parsed BY HAND from the stable weight-diff/v1 schema -- no weight-diff crate dependency (expert-forge stays zero-third-party beyond gguf-mmap/fleet-cell)"));
    Ok(OpOutcome { op: "compose", inputs, selection, output: output_obj, journal: journalv, honesty })
}