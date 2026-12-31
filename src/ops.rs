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
use gguf_mmap::{write_gguf, GgufFile, GgufSpec, RepackEdits, RepackError, SpecTensor, TensorSource, Value};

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

/// EXTRACT / PRUNE: rebuild the model keeping only `keep` experts (deduped,
/// sorted), uniformly across every MoE layer.
///
/// Router matrices (2-D, expert axis dims[1]) and router/expert biases (1-D,
/// len == experts) are column-shrunk; shared experts and all non-MoE tensors
/// are copied byte-identical; `*.expert_count` metadata is rewritten in the
/// same pass. Split layouts renumber kept experts to `0..K-1` so router
/// columns keep pointing at the right weights.
pub fn shrink_file(
    input: &Path,
    output: &Path,
    keep: &[usize],
    op: &'static str,
    selection_extra: Vec<(&'static str, J)>,
    spot_all: bool,
    max_ram_bytes: u64,
) -> ForgeResult<OpOutcome> {
    let mut keep: Vec<usize> = keep.to_vec();
    keep.sort_unstable();
    keep.dedup();
    let g = GgufFile::open(input)?;
    let c = census(&g);
    let n = uniform_experts(&c)?;
    if keep.is_empty() {
        return Err(ForgeError::Usage("no experts kept".into()));
    }
    if let Some(&bad) = keep.iter().find(|e| **e >= n) {
        return Err(ForgeError::Usage(format!("expert {bad} is out of range (file has experts 0..{n})")));
    }
    let k = keep.len();
    let pat = c.layers[0].pattern;
    let (in_sha, in_size) = sha256_file(input)?;

    // --- metadata: copy, rewrite expert counts, stamp provenance ---
    let mut meta: Vec<(String, Value)> = g.metadata().to_vec();
    let mut updated_keys = Vec::new();
    for (key, v) in meta.iter_mut() {
        if key.ends_with("expert_count") && v.as_u64().is_some() {
            *v = crate::scan::remap_int(v, k as u64);
            updated_keys.push(key.clone());
        }
    }
    let surgery = format!("{op}: kept experts {keep:?} of {n}, uniformly across {} MoE layers (pattern {})", c.layers.len(), pat.as_str());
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
        match (cl.role, cl.expert, pat) {
            (role, None, Pattern::Packed3D) if role.is_expert_weight() => {
                if t.n_dims() != 3 || t.dims[2] as usize != n {
                    return Err(ForgeError::Usage(format!("{}: packed expert axis {:?} contradicts layer expert count {n}", t.name, t.dims)));
                }
                let total = t.byte_len().ok_or_else(|| ForgeError::Usage(format!("{}: unknown dtype", t.name)))?;
                let bpe = total / n as u64;
                if bpe * n as u64 != total {
                    return Err(ForgeError::Usage(format!("{}: tensor bytes not evenly divisible by expert count", t.name)));
                }
                let mut data = Vec::with_capacity(bpe as usize * k);
                for &e in &keep {
                    data.extend_from_slice(&g.read_tensor_chunk(t, e as u64 * bpe, bpe as usize)?);
                }
                let mut dims = t.dims.clone();
                dims[2] = k as u64;
                staged_bytes += data.len() as u64;
                plan.push((t.name.clone(), dims, t.dtype.code, data));
            }
            (role, Some(idx), Pattern::PerExpert) if role.is_expert_weight() => {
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
                if t.n_dims() != 2 || t.dims[1] as usize != n {
                    return Err(ForgeError::Usage(format!("{}: router dims {:?} contradict expert count {n}", t.name, t.dims)));
                }
                let total = t.byte_len().ok_or_else(|| ForgeError::Usage(format!("{}: unknown dtype", t.name)))?;
                let col = total / n as u64;
                if col * n as u64 != total {
                    return Err(ForgeError::Usage(format!("{}: router bytes not divisible by expert count", t.name)));
                }
                let mut data = Vec::with_capacity(col as usize * k);
                for &e in &keep {
                    data.extend_from_slice(&g.read_tensor_chunk(t, e as u64 * col, col as usize)?);
                }
                let mut dims = t.dims.clone();
                dims[1] = k as u64;
                staged_bytes += data.len() as u64;
                plan.push((t.name.clone(), dims, t.dtype.code, data));
            }
            (role @ (Role::RouterBias | Role::ExpertBias), None, _) => {
                if t.n_dims() != 1 || t.dims[0] as usize != n {
                    return Err(ForgeError::Usage(format!("{}: {} axis {:?} contradicts expert count {n}", t.name, role.as_str(), t.dims)));
                }
                let total = t.byte_len().ok_or_else(|| ForgeError::Usage(format!("{}: unknown dtype", t.name)))?;
                let el = total / n as u64;
                if el * n as u64 != total {
                    return Err(ForgeError::Usage(format!("{}: bias bytes not divisible by expert count", t.name)));
                }
                let mut data = Vec::with_capacity(el as usize * k);
                for &e in &keep {
                    data.extend_from_slice(&g.read_tensor_chunk(t, e as u64 * el, el as usize)?);
                }
                let mut dims = t.dims.clone();
                dims[0] = k as u64;
                staged_bytes += data.len() as u64;
                plan.push((t.name.clone(), dims, t.dtype.code, data));
            }
            // shared experts, dense FFN, anything else classified or not: verbatim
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

    // source-side digests of everything we plan to write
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

    // --- rewrite gate (mirrors the repack gate; no bypass) ---
    let (spot, offsets, data_start, out_size) = verify_rewrite(&part, &digests, spot_all).map_err(ForgeError::Gate)?;
    let (out_sha, _) = sha256_file(&part)?;
    fs::rename(&part, output)?;

    let rows: Vec<J> = digests
        .iter()
        .zip(offsets.iter())
        .map(|((name, dims, code, bl, sha), off)| tensor_row(name, dims, *code, *off, *bl, sha))
        .collect();
    let n_rows = rows.len();

    let mut sel_pairs: Vec<(String, J)> = vec![
        ("kept_experts".into(), J::Arr(keep.iter().map(|e| J::num_u(*e as u64)).collect())),
        ("kept_count".into(), expert_axis_meta(k as u64)),
        ("original_experts".into(), expert_axis_meta(n as u64)),
        ("pattern".into(), J::Str(pat.as_str().to_string())),
        ("moe_layers".into(), expert_axis_meta(c.layers.len() as u64)),
        ("router_handling".into(), J::Str("column-shrunk to kept experts, same order".into())),
        ("expert_count_metadata".into(), J::Arr(updated_keys.iter().map(|s| J::Str(s.clone())).collect())),
        ("tensors_dropped".into(), expert_axis_meta(dropped_tensors as u64)),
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
        ("expert_count", expert_axis_meta(k as u64)),
        ("verified", J::Bool(true)),
    ]);

    let inputs = vec![J::obj(vec![
        ("path", J::Str(input.display().to_string())),
        ("size_bytes", J::num_u(in_size)),
        ("sha256", J::Str(in_sha)),
        ("architecture", c.architecture.clone().map(J::Str).unwrap_or(J::Null)),
        ("tensor_count", expert_axis_meta(c.tensor_count as u64)),
        ("expert_count_meta", J::Arr(c.expert_count_meta.iter().map(|(kk, nn)| J::obj(vec![("key", J::Str(kk.clone())), ("value", J::num_u(*nn))])).collect())),
        ("pattern", J::Str(pat.as_str().to_string())),
        ("moe_layers", expert_axis_meta(c.layers.len() as u64)),
        ("pre_existing_mismatches", J::Arr(c.mismatches.iter().map(|s| J::Str(s.clone())).collect())),
    ])];

    let mut honesty = base_honesty();
    honesty.push(format!(
        "rewrite staged {} MiB of tensor data in RAM; every MoE layer keeps one uniform expert roster (mixed per-layer rosters are 0.2 scope)",
        staged_bytes / (1 << 20)
    ));

    Ok(OpOutcome { op, inputs, selection: J::Obj(sel_pairs), output: output_obj, journal, honesty })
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

/// GLUE: replace `expert`'s weights in `base` with the donor's (donor bytes ->
/// output). Packed layouts splice the donor slice into a full-size copy of the
/// base tensor and stream it through repack as `Bytes`; split layouts use
/// `FromTensor` stream-copy. Preflight hard-refuses cross-arch, cross-pattern,
/// cross-dtype, or cross-shape roles (cross-dtype glue is P3 research needing
/// fleet-cert enclosure — see the lane doc). The donor's *router* is not
/// copied in 0.1.0 (base routing is kept; honest note in every report).
pub fn glue_file(base: &Path, donor: &Path, expert: usize, output: &Path, max_replace_bytes: u64) -> ForgeResult<OpOutcome> {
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

    // RAM estimate for the packed Bytes staging
    let mut estimate = 0u64;
    if pat == Pattern::Packed3D {
        for bl in &bc.layers {
            for role in [Role::Gate, Role::Up, Role::Down] {
                estimate += bl.roles[role.as_str()].byte_len.unwrap_or(0);
            }
        }
        if max_replace_bytes > 0 && estimate > max_replace_bytes {
            return Err(ForgeError::Refused(format!(
                "packed glue stages {} MiB of replaced tensors in RAM, above --max-replace-mib {} (raise the limit deliberately; the box must have the headroom)",
                estimate / (1 << 20),
                max_replace_bytes / (1 << 20)
            )));
        }
    }

    let mut replace: Vec<(String, TensorSource)> = Vec::new();
    let mut swapped_regions: Vec<J> = Vec::new();
    for (bl, dl) in bc.layers.iter().zip(dc.layers.iter()) {
        for role in [Role::Gate, Role::Up, Role::Down] {
            let br = &bl.roles[role.as_str()];
            let dr = &dl.roles[role.as_str()];
            match pat {
                Pattern::Packed3D => {
                    let bt = bg.tensor(&br.name).expect("census name").clone();
                    let dt = dg.tensor(&dr.name).expect("census name").clone();
                    let bpe = bt.byte_len().unwrap() / bn as u64;
                    let off = expert * bpe as usize;
                    let donor_slice = dg.read_tensor_chunk(&dt, expert as u64 * bpe, bpe as usize)?;
                    let mut new = bg.read_tensor_bytes(&bt)?;
                    let before = gguf_mmap::sha256_hex(&new[off..off + bpe as usize]);
                    new[off..off + bpe as usize].copy_from_slice(&donor_slice);
                    let after = gguf_mmap::sha256_hex(&new[off..off + bpe as usize]);
                    swapped_regions.push(J::obj(vec![
                        ("tensor", J::Str(bt.name.clone())),
                        ("offset_in_tensor", J::num_u(off as u64)),
                        ("len", J::num_u(bpe)),
                        ("sha256_before", J::Str(before)),
                        ("sha256_after", J::Str(after.clone())),
                        ("donor_slice_sha256", J::Str(gguf_mmap::sha256_hex(&donor_slice))),
                    ]));
                    replace.push((bt.name.clone(), TensorSource::Bytes(new)));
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
        "glue: expert {expert} of {} layers from donor {} (sha256 {donor_sha}) into base (sha256 {base_sha}), pattern {}",
        bc.layers.len(),
        donor.display(),
        pat.as_str()
    );
    let mut set_metadata: Vec<(String, Value)> = Vec::new();
    provenance_meta(&mut set_metadata, "glue", &surgery, &[base_sha.clone(), donor_sha.clone()]);

    let edits = RepackEdits { replace_tensors: replace, set_metadata, ..Default::default() };
    let report = bg.repack(output, &edits)?;

    let journal = J::obj(vec![
        ("method", J::Str("repack".into())),
        ("gguf_repack", J::parse(&report.to_json()).map_err(|e| ForgeError::Witness(format!("repack report parse: {e}")))?),
        ("swapped_regions", J::Arr(swapped_regions)),
    ]);
    let output_obj = J::obj(vec![
        ("path", J::Str(report.output_path.display().to_string())),
        ("size_bytes", J::num_u(report.file_size)),
        ("sha256", J::Str(report.output_sha256.clone())),
        ("tensor_count", expert_axis_meta(report.tensor_count as u64)),
        ("expert_count", expert_axis_meta(bn as u64)),
        ("verified", J::Bool(report.verified)),
    ]);
    let selection = J::obj(vec![
        ("expert", expert_axis_meta(expert as u64)),
        ("direction", J::Str("donor -> base; every other byte of base is preserved".into())),
        ("pattern", J::Str(pat.as_str().to_string())),
        ("moe_layers", expert_axis_meta(bc.layers.len() as u64)),
        ("router_handling", J::Str("router/expert-bias columns NOT taken from donor in 0.1.0 (base routing kept)".into())),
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
        honesty.push(format!("packed glue stages ~{} MiB of spliced tensors in RAM before repack; split glue streams via FromTensor", estimate / (1 << 20)));
    } else {
        honesty.push("split glue streams donor bytes via TensorSource::FromTensor (bounded chunk copies)".into());
    }
    honesty.push("cross-dtype / cross-shape glue refused preflight in 0.1.0; re-quantized glue needs fleet-cert bounds (lane doc P3)".into());

    Ok(OpOutcome { op: "glue", inputs, selection, output: output_obj, journal, honesty })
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
}
