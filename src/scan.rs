//! Expert census: classify MoE tensors in a GGUF by discovery, not guessing.
//!
//! Naming patterns mirror `moe-scan` 0.1.0 (packed-3D `blk.N.ffn_{gate,up,down}_exps.weight`
//! vs split `blk.N.ffn_{gate,up,down}_exps.E.weight` plus the legacy `blk.N.ffn_gate.E.weight`
//! form, shared experts `ffn_*_shexp`, router `ffn_gate_inp`, gpt-oss `ffn_gate_exps.bias`).
//! The census is an **exact** full-tensor-directory scan — it reads no tensor data, only
//! names/dims/dtype/metadata — so its `exactness` field is honest by construction.

use std::collections::BTreeMap;

use fleet_cell::json::Value as J;
use gguf_mmap::{GgufFile, TensorInfo, Value};

/// How a layer stores its experts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pattern {
    /// One tensor per role, expert axis is `dims[2]` of a 3-D tensor.
    Packed3D,
    /// One tensor per role per expert (`..._exps.E.weight`).
    PerExpert,
}

impl Pattern {
    /// Stable snake_case tag for JSON output.
    pub fn as_str(self) -> &'static str {
        match self {
            Pattern::Packed3D => "packed_3d",
            Pattern::PerExpert => "per_expert",
        }
    }
}

/// FFN role of a classified MoE tensor.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Role {
    /// `ffn_gate_exps` (packed or split)
    Gate,
    /// `ffn_up_exps`
    Up,
    /// `ffn_down_exps`
    Down,
    /// `ffn_gate_inp.weight` — the router matrix
    Router,
    /// `ffn_gate_inp.bias` — router bias
    RouterBias,
    /// `ffn_gate_exps.bias` — gpt-oss per-expert routing bias
    ExpertBias,
    /// `ffn_gate_shexp` shared expert
    SharedGate,
    /// `ffn_up_shexp`
    SharedUp,
    /// `ffn_down_shexp`
    SharedDown,
}

impl Role {
    /// Stable snake_case name for JSON output.
    pub fn as_str(self) -> &'static str {
        match self {
            Role::Gate => "gate",
            Role::Up => "up",
            Role::Down => "down",
            Role::Router => "router",
            Role::RouterBias => "router_bias",
            Role::ExpertBias => "expert_bias",
            Role::SharedGate => "shared_gate",
            Role::SharedUp => "shared_up",
            Role::SharedDown => "shared_down",
        }
    }

    /// True for the three per-expert weight roles (gate/up/down).
    pub fn is_expert_weight(self) -> bool {
        matches!(self, Role::Gate | Role::Up | Role::Down)
    }
}

/// A classified MoE tensor name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Classified {
    /// Layer index from `blk.N`.
    pub layer: u32,
    /// FFN role.
    pub role: Role,
    /// `Some(e)` only for split (per-expert) tensor names.
    pub expert: Option<usize>,
}

/// Classify one tensor name; `None` = not an MoE expert-family name.
pub fn classify(name: &str) -> Option<Classified> {
    let mut it = name.split('.');
    if it.next()? != "blk" {
        return None;
    }
    let layer: u32 = it.next()?.parse().ok()?;
    let ffn = it.next()?;
    let rest = ffn.strip_prefix("ffn_")?;
    let mut parts = rest.splitn(2, '_');
    let family = parts.next()?;
    let suffix = parts.next();
    let role = match family {
        "gate" => Role::Gate,
        "up" => Role::Up,
        "down" => Role::Down,
        _ => return None,
    };
    let t3 = it.next();
    match suffix {
        Some("exps") => match t3 {
            Some("weight") | None => Some(Classified { layer, role, expert: None }),
            Some("bias") => Some(Classified { layer, role: Role::ExpertBias, expert: None }),
            Some(e) => {
                let idx: usize = e.parse().ok()?;
                Some(Classified { layer, role, expert: Some(idx) })
            }
        },
        Some("shexp") => {
            let r = match role {
                Role::Gate => Role::SharedGate,
                Role::Up => Role::SharedUp,
                _ => Role::SharedDown,
            };
            Some(Classified { layer, role: r, expert: None })
        }
        Some("inp") => match t3 {
            Some("weight") | None => Some(Classified { layer, role: Role::Router, expert: None }),
            Some("bias") => Some(Classified { layer, role: Role::RouterBias, expert: None }),
            Some(_) => None,
        },
        Some(_) => None,
        None => match t3 {
            // `blk.N.ffn_gate.weight` is a dense FFN, not MoE.
            Some("weight") | None => None,
            // legacy split form `blk.N.ffn_gate.3[.weight]`
            Some(e) => {
                let idx: usize = e.parse().ok()?;
                Some(Classified { layer, role, expert: Some(idx) })
            }
        },
    }
}

/// Per-role census row for one layer.
#[derive(Clone, Debug)]
pub struct RoleCensus {
    /// Representative tensor name (the first seen; for split layouts the
    /// lowest-index expert tensor).
    pub name: String,
    /// Role.
    pub role: Role,
    /// Declared dimensions of the representative tensor.
    pub dims: Vec<u64>,
    /// dtype name (`None` for unknown dtype codes).
    pub dtype: Option<String>,
    /// Raw ggml dtype code.
    pub dtype_code: u32,
    /// Byte length of the representative tensor.
    pub byte_len: Option<u64>,
    /// Bytes belonging to one expert slice (packed: `byte_len / dims[2]`;
    /// split: the whole tensor). `None` when not derivable or non-uniform.
    pub bytes_per_expert: Option<u64>,
    /// Number of tensors observed for this role in this layer.
    pub n_tensors: usize,
}

/// One MoE layer's census.
#[derive(Clone, Debug)]
pub struct LayerCensus {
    /// Layer index.
    pub layer: u32,
    /// Decided from evidence in this layer.
    pub pattern: Pattern,
    /// Observed expert count on the expert-weight tensors (`None` if no
    /// usable evidence).
    pub n_experts: Option<usize>,
    /// Role -> census row.
    pub roles: BTreeMap<&'static str, RoleCensus>,
    /// Per-layer anomalies (role tensors disagreeing on the expert axis,
    /// non-contiguous split indices, ...). Anomalies are findings, not
    /// blockers — ops re-check what they depend on.
    pub anomalies: Vec<String>,
}

/// Full expert census of one GGUF file.
#[derive(Clone, Debug)]
pub struct Census {
    /// `general.architecture`.
    pub architecture: Option<String>,
    /// Total tensor count.
    pub tensor_count: usize,
    /// `general.alignment` honored by the reader.
    pub alignment: u64,
    /// File size in bytes.
    pub file_size: u64,
    /// Every `*.expert_count` metadata key and its integer value.
    pub expert_count_meta: Vec<(String, u64)>,
    /// Every `*.expert_used_count` metadata key and value.
    pub expert_used_meta: Vec<(String, u64)>,
    /// Discovered MoE layers, sorted by index.
    pub layers: Vec<LayerCensus>,
    /// Metadata-vs-observed contradictions (these are *findings*, exit 1).
    pub mismatches: Vec<String>,
    /// Tensors not classified as MoE-family.
    pub non_moe_tensors: usize,
    /// Sum of expert-weight tensor bytes across all layers.
    pub expert_bytes_total: Option<u64>,
}

fn note_n(cur: &mut Option<usize>, n: usize, what: &str, anomalies: &mut Vec<String>) {
    match cur {
        None => *cur = Some(n),
        Some(c) if *c != n => anomalies.push(format!("{what}: {n} experts contradicts earlier evidence of {c}")),
        _ => {}
    }
}

/// Run the census over an open file (metadata-only: no tensor data is read).
pub fn census(g: &GgufFile) -> Census {
    let mut expert_count_meta = Vec::new();
    let mut expert_used_meta = Vec::new();
    for (k, v) in g.metadata() {
        let Some(n) = v.as_u64() else { continue };
        if k.ends_with("expert_count") {
            expert_count_meta.push((k.clone(), n));
        } else if k.ends_with("expert_used_count") {
            expert_used_meta.push((k.clone(), n));
        }
    }

    let mut per_layer: BTreeMap<u32, Vec<(&TensorInfo, Classified)>> = BTreeMap::new();
    let mut non_moe = 0usize;
    for t in g.tensors() {
        match classify(&t.name) {
            Some(c) => per_layer.entry(c.layer).or_default().push((t, c)),
            None => non_moe += 1,
        }
    }

    let mut layers = Vec::new();
    let mut expert_bytes: u64 = 0;
    let mut have_expert_bytes = false;
    for (layer, ts) in per_layer {
        let mut anomalies = Vec::new();
        let packed = ts.iter().any(|(t, c)| c.role.is_expert_weight() && c.expert.is_none() && t.n_dims() >= 3);
        let split = ts.iter().any(|(_, c)| c.expert.is_some());
        let pattern = if packed && !split { Pattern::Packed3D } else { Pattern::PerExpert };
        if packed && split {
            anomalies.push("layer mixes packed-3D and split expert naming".into());
        }

        // gather split-layout evidence first
        let mut split_idx: BTreeMap<&'static str, Vec<usize>> = BTreeMap::new();
        let mut split_len: BTreeMap<&'static str, Option<u64>> = BTreeMap::new();
        for (t, c) in &ts {
            if let Some(e) = c.expert {
                split_idx.entry(c.role.as_str()).or_default().push(e);
                let slot = split_len.entry(c.role.as_str()).or_insert(t.byte_len());
                if *slot != t.byte_len() {
                    *slot = None;
                }
            }
        }

        let mut n_experts: Option<usize> = None;
        for (t, c) in &ts {
            if !c.role.is_expert_weight() {
                continue;
            }
            match (pattern, c.expert) {
                (Pattern::Packed3D, None) => note_n(&mut n_experts, t.dims[2] as usize, &t.name, &mut anomalies),
                (_, Some(_)) => {
                    if let Some(idxs) = split_idx.get(c.role.as_str()) {
                        if let Some(n) = idxs.iter().max().map(|m| m + 1) {
                            note_n(&mut n_experts, n, c.role.as_str(), &mut anomalies);
                        }
                    }
                }
                _ => {}
            }
        }

        let mut roles: BTreeMap<&'static str, RoleCensus> = BTreeMap::new();
        for (t, c) in &ts {
            let key = c.role.as_str();
            let bpe = match (pattern, c.expert) {
                (Pattern::Packed3D, None) if c.role.is_expert_weight() => t.byte_len().map(|b| b / t.dims[2]),
                (_, Some(_)) if c.role.is_expert_weight() => *split_len.get(key).unwrap_or(&None),
                _ => None,
            };
            let entry = roles.entry(key).or_insert_with(|| RoleCensus {
                name: t.name.clone(),
                role: c.role,
                dims: t.dims.clone(),
                dtype: t.dtype.name().map(|s| s.to_string()),
                dtype_code: t.dtype.code,
                byte_len: t.byte_len(),
                bytes_per_expert: bpe,
                n_tensors: 0,
            });
            entry.n_tensors += 1;
            if c.role.is_expert_weight() {
                if let Some(b) = t.byte_len() {
                    expert_bytes += b;
                    have_expert_bytes = true;
                }
            }
        }

        if let Some(n) = n_experts {
            // split contiguity
            for (key, idxs) in &split_idx {
                let mut sorted: Vec<usize> = idxs.clone();
                sorted.sort_unstable();
                sorted.dedup();
                if sorted.len() != n || sorted.first() != Some(&0) || sorted.last() != Some(&(n - 1)) {
                    anomalies.push(format!("{key}: split expert indices not contiguous 0..{n} ({} tensors)", sorted.len()));
                }
            }
            // router/bias axes must carry the expert count
            if let Some(r) = roles.get(Role::Router.as_str()) {
                if r.dims.len() == 2 && r.dims[1] as usize != n {
                    anomalies.push(format!("router {} dims[1]={} != observed experts {n}", r.name, r.dims[1]));
                }
            }
            for key in [Role::RouterBias.as_str(), Role::ExpertBias.as_str()] {
                if let Some(r) = roles.get(key) {
                    if r.dims.len() == 1 && r.dims[0] as usize != n {
                        anomalies.push(format!("{} dims[0]={} != observed experts {n}", r.name, r.dims[0]));
                    }
                }
            }
        }
        layers.push(LayerCensus { layer, pattern, n_experts, roles, anomalies });
    }

    let mut mismatches = Vec::new();
    for (k, n) in &expert_count_meta {
        for l in &layers {
            if let Some(obs) = l.n_experts {
                if obs as u64 != *n {
                    mismatches.push(format!("metadata {k}={n} contradicts layer {} observed {obs}", l.layer));
                }
            }
        }
        if layers.is_empty() {
            mismatches.push(format!("metadata {k}={n} present but no MoE expert tensors were found"));
        }
    }

    Census {
        architecture: g.architecture().map(|s| s.to_string()),
        tensor_count: g.tensor_count(),
        alignment: g.alignment(),
        file_size: g.file_size(),
        expert_count_meta,
        expert_used_meta,
        mismatches,
        non_moe_tensors: non_moe,
        expert_bytes_total: if have_expert_bytes { Some(expert_bytes) } else { None },
        layers,
    }
}

/// Render the census as the `census` sub-object of an expert-forge/v1 report.
pub fn census_value(c: &Census) -> J {
    let meta = |v: &[(String, u64)]| {
        J::Arr(v.iter().map(|(k, n)| J::obj(vec![("key", J::Str(k.clone())), ("value", J::num_u(*n))])).collect())
    };
    let layers = J::Arr(
        c.layers
            .iter()
            .map(|l| {
                let roles = J::Arr(
                    l.roles
                        .values()
                        .map(|r| {
                            J::obj(vec![
                                ("role", J::Str(r.role.as_str().to_string())),
                                ("name", J::Str(r.name.clone())),
                                ("name_pattern", expert_name_pattern(&r.name).map(J::Str).unwrap_or(J::Null)),
                                ("dims", J::Arr(r.dims.iter().map(|d| J::num_u(*d)).collect())),
                                ("dtype", r.dtype.clone().map(J::Str).unwrap_or(J::Null)),
                                ("dtype_code", J::num_u(r.dtype_code as u64)),
                                ("byte_len", r.byte_len.map(J::num_u).unwrap_or(J::Null)),
                                ("bytes_per_expert", r.bytes_per_expert.map(J::num_u).unwrap_or(J::Null)),
                                ("n_tensors", J::num_u(r.n_tensors as u64)),
                            ])
                        })
                        .collect(),
                );
                J::obj(vec![
                    ("layer", J::num_u(l.layer as u64)),
                    ("key", J::Str(format!("blk.{}", l.layer))),
                    ("pattern", J::Str(l.pattern.as_str().to_string())),
                    ("n_experts", l.n_experts.map(|n| J::num_u(n as u64)).unwrap_or(J::Null)),
                    ("roles", roles),
                    ("anomalies", J::Arr(l.anomalies.iter().map(|s| J::Str(s.clone())).collect())),
                ])
            })
            .collect(),
    );
    let expert_share = match (c.expert_bytes_total, c.file_size) {
        (Some(eb), fs) if fs > 0 => J::num_f(eb as f64 * 100.0 / fs as f64),
        _ => J::Null,
    };
    J::obj(vec![
        ("architecture", c.architecture.clone().map(J::Str).unwrap_or(J::Null)),
        ("tensor_count", J::num_u(c.tensor_count as u64)),
        ("non_moe_tensors", J::num_u(c.non_moe_tensors as u64)),
        ("alignment", J::num_u(c.alignment)),
        ("file_size", J::num_u(c.file_size)),
        ("moe_layers", J::num_u(c.layers.len() as u64)),
        ("expert_count_meta", meta(&c.expert_count_meta)),
        ("expert_used_count_meta", meta(&c.expert_used_meta)),
        ("expert_bytes_total", c.expert_bytes_total.map(J::num_u).unwrap_or(J::Null)),
        ("expert_bytes_share_pct", expert_share),
        ("layers", layers),
        ("mismatches", J::Arr(c.mismatches.iter().map(|s| J::Str(s.clone())).collect())),
        ("exactness", J::Str("exact: full tensor-directory scan, metadata-only (no sampling)".into())),
    ])
}

/// Derive the per-expert naming template from a representative split
/// tensor name: `blk.3.ffn_gate_exps.12.weight` ->
/// `blk.3.ffn_gate_exps.{expert}.weight`. `None` when the name carries no
/// numeric expert segment (packed layouts, routers) — never guessed.
pub fn expert_name_pattern(name: &str) -> Option<String> {
    let mut parts: Vec<&str> = name.split('.').collect();
    if parts.len() < 4 {
        return None;
    }
    let hit = (3..parts.len()).find(|&i| parts[i].parse::<usize>().is_ok())?;
    parts[hit] = "{expert}";
    Some(parts.join("."))
}

/// Int metadata values must keep their wire type when rewritten; map n to the
/// same variant the input used.
pub fn remap_int(v: &Value, n: u64) -> Value {
    match v {
        Value::U8(_) => Value::U8(n as u8),
        Value::I8(_) => Value::I8(n as i8),
        Value::U16(_) => Value::U16(n as u16),
        Value::I16(_) => Value::I16(n as i16),
        Value::U32(_) => Value::U32(n as u32),
        Value::I32(_) => Value::I32(n as i32),
        Value::U64(_) => Value::U64(n),
        Value::I64(_) => Value::I64(n as i64),
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_packed_split_legacy() {
        assert_eq!(classify("blk.3.ffn_gate_exps.weight"), Some(Classified { layer: 3, role: Role::Gate, expert: None }));
        assert_eq!(classify("blk.3.ffn_down_exps.7.weight"), Some(Classified { layer: 3, role: Role::Down, expert: Some(7) }));
        assert_eq!(classify("blk.0.ffn_gate.12"), Some(Classified { layer: 0, role: Role::Gate, expert: Some(12) }));
        assert_eq!(classify("blk.0.ffn_gate_inp.weight"), Some(Classified { layer: 0, role: Role::Router, expert: None }));
        assert_eq!(classify("blk.0.ffn_gate_inp.bias"), Some(Classified { layer: 0, role: Role::RouterBias, expert: None }));
        assert_eq!(classify("blk.0.ffn_gate_exps.bias"), Some(Classified { layer: 0, role: Role::ExpertBias, expert: None }));
        assert_eq!(classify("blk.0.ffn_up_shexp.weight"), Some(Classified { layer: 0, role: Role::SharedUp, expert: None }));
        assert_eq!(classify("blk.0.attn_q.weight"), None);
        assert_eq!(classify("blk.0.ffn_gate.weight"), None);
        assert_eq!(classify("token_embd.weight"), None);
    }

    #[test]
    fn name_pattern_split_and_packed() {
        assert_eq!(
            expert_name_pattern("blk.3.ffn_gate_exps.12.weight").as_deref(),
            Some("blk.3.ffn_gate_exps.{expert}.weight")
        );
        assert_eq!(expert_name_pattern("blk.0.ffn_gate.12").as_deref(), Some("blk.0.ffn_gate.{expert}"));
        assert_eq!(expert_name_pattern("blk.0.ffn_gate_exps.weight"), None);
        assert_eq!(expert_name_pattern("blk.0.ffn_gate_inp.weight"), None);
        assert_eq!(expert_name_pattern("token_embd.weight"), None);
    }

    #[test]
    fn remap_int_keeps_type() {
        assert_eq!(remap_int(&Value::U32(128), 2), Value::U32(2));
        assert_eq!(remap_int(&Value::I32(128), 2), Value::I32(2));
        assert_eq!(remap_int(&Value::U64(128), 2), Value::U64(2));
        assert_eq!(remap_int(&Value::Str("x".into()), 2), Value::Str("x".into()));
    }
}
