//! # expert-forge
//!
//! Witnessed MoE expert surgery for GGUF models — the operation-policy CLI on
//! top of the `gguf-mmap` container primitives (repack + `write_gguf`), the
//! witness envelope of `fleet-cell` (quilt-cell/v1 + hash-chained tapes), and
//! `box-state` energy labels. Sibling of gguf-mmap / moe-scan / fleet-cell in
//! the SuperInstance fleet: zero third-party dependencies, `std` only, fleet
//! conventions (`schema` first key, exit codes 0=ok / 1=findings / 2=error /
//! 3=refused, `RESULT key=value` lines, honest labels beside every number).
//!
//! ## Verbs (0.1.0)
//!
//! * `inventory` — exact expert census (packed-3D vs split layout, per-expert
//!   byte sizes, router detection, metadata-vs-observed contradiction list).
//! * `extract --expert E...` — new model keeping only the named experts.
//! * `prune --keep-top K --scores S` — keep the top-K experts by *supplied*
//!   importance scores (0.1.0 never computes scores itself).
//! * `glue BASE DONOR --expert E` — replace expert E's weights in base with
//!   the donor's, hard preflight on arch/dtype/shape.
//!
//! Every op emits an `expert-forge/v1` JSON report carrying whole-file sha256
//! of inputs and output, per-tensor digests from the repack report or the
//! rewrite manifest, and can additionally attach energy ([`report::parse_energy`]),
//! a quilt-cell/v1 envelope and a tape.py-compatible hash-chained tape record
//! ([`report::append_tape`]).
//!
//! ## A complete round trip (synthetic fixture, runs in-place)
//!
//! ```
//! use expert_forge::gguf_mmap::{write_gguf, DType, GgufFile, GgufSpec, SpecTensor, Value};
//! use expert_forge::ops::shrink_file;
//!
//! let dir = std::env::temp_dir().join(format!("expert-forge-doctest-{}", std::process::id()));
//! std::fs::create_dir_all(&dir).unwrap();
//! let input = dir.join("moe.gguf");
//! let output = dir.join("keep13.gguf");
//!
//! let tensors = vec![
//!     SpecTensor { name: "token_embd.weight".into(), dims: vec![8, 8], dtype: DType::F32, data: vec![7u8; 8 * 8 * 4] },
//!     SpecTensor { name: "blk.0.ffn_gate_exps.weight".into(), dims: vec![8, 4, 4], dtype: DType::F32, data: (0..8 * 4 * 4 * 4).map(|i| (i % 251) as u8).collect() },
//!     SpecTensor { name: "blk.0.ffn_gate_inp.weight".into(), dims: vec![8, 4], dtype: DType::F32, data: (0..8 * 4 * 4).map(|i| (i % 253) as u8).collect() },
//!     SpecTensor { name: "blk.0.ffn_up_exps.weight".into(), dims: vec![8, 4, 4], dtype: DType::F32, data: vec![3u8; 8 * 4 * 4 * 4] },
//!     SpecTensor { name: "blk.0.ffn_down_exps.weight".into(), dims: vec![4, 8, 4], dtype: DType::F32, data: vec![4u8; 4 * 8 * 4 * 4] },
//! ];
//! let spec = GgufSpec {
//!     version: 3,
//!     alignment: Some(32),
//!     metadata: vec![
//!         ("general.architecture".into(), Value::Str("qwen3vlmoe".into())),
//!         ("qwen3vlmoe.expert_count".into(), Value::U32(4)),
//!     ],
//!     tensors,
//! };
//! write_gguf(&input, &spec).unwrap();
//!
//! let outcome = shrink_file(&input, &output, &[1, 3], "extract", vec![], true, 0).unwrap();
//! assert_eq!(outcome.op, "extract");
//!
//! let g = GgufFile::open(&output).unwrap();
//! assert_eq!(g.tensor("blk.0.ffn_gate_exps.weight").unwrap().dims[2], 2);
//! assert_eq!(g.tensor("blk.0.ffn_gate_inp.weight").unwrap().dims[1], 2);
//! assert_eq!(g.get("qwen3vlmoe.expert_count").unwrap().as_u64(), Some(2));
//! std::fs::remove_dir_all(&dir).ok();
//! ```
//!
//! ## Scope honesty (0.1.0)
//!
//! * Importance scores are caller-supplied; nothing here ranks experts (that
//!   is experiment #13 on live servers, `moe-scan` hot/cold is a weight-ge
//!   heuristic — its README says so).
//! * Ops assume one uniform expert roster across layers (mixed per-layer
//!   rosters are 0.2 scope).
//! * The router keeps base semantics under glue (donor router columns are not
//!   copied); cross-dtype glue is refused (needs fleet-cert bounds).
//! * llama.cpp generation smokes are NOT part of the gate — reparse, table
//!   compare, `validate()`, and digest verification are.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod ops;
pub mod report;
pub mod scan;

/// Container/writer primitives (re-exported so dependents and tests share the
/// exact same gguf-mmap version as this crate).
pub use gguf_mmap;
/// Witness envelope + tape module (same rationale).
pub use fleet_cell;

/// Crate version, mirrors Cargo.toml.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// The stable report schema tag; always the first key of every JSON report.
pub const SCHEMA: &str = "expert-forge/v1";
