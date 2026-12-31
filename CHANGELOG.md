# Changelog

## 0.3.0 — 2026-12-31

Additive minor release answering experiment #14's three tool requests
(`fleet-handoff/data/exp14-task-vector-2026-12-30/SUMMARY.json`
`tool_requests_0_3`). Zero new dependencies.

* **`taskvec BASE TARGET --lambda L -o OUT`** (headline) — native
  dequant -> task-arithmetic -> requant, a byte-faithful port of #14's numpy
  path: per-block scale blend `d' = f16(d1 + λ(d2−d1))`, f64 elementwise
  target `t = v1 + λ(v2−v1)`, nearest requant
  `q' = clamp(round_half_even(t/d') + off, lo, hi)` — `np.round` semantics
  (half-to-EVEN), not f64::round. Exactness anchors: λ=1.0 emits the
  TARGET's bytes byte-for-byte (asserted per tensor by digest — any mismatch
  is exit 2, a task vector that is not the target at full strength is never
  shipped), λ=0.0 emits base; the NON-shortcut requant is proven
  nibble-exact at equal endpoints for every supported format (the #14
  selftest port `quant_lam1_requant_path_is_nibble_exact`). Formats: f32
  f16 bf16 q4_0 q4_1 q5_0 q5_1 q8_0 q4_K q5_K q6_K (layouts ported from
  llama.cpp `ggml-quants.c` dequantize_row_* / ggml-common.h block structs,
  sizes cross-checked against the gguf-mmap dtype table); K-quant
  interpolation blends the f16 super/min scales AND the integer sub-block
  scales/mins (6-bit q4_K/q5_K, int8 q6_K). Any other dtype in a CHANGED
  tensor is refused exit 2 with the list — never approximated silently.
  Census: every tensor byte-compared (chunked, nothing sampled); per-tensor
  dims/dtype mismatches are exit 2. Reports: `selection.exactness_at_lambda1`,
  per-dtype `requant_error_by_dtype` (mean/max |requantized − float target|,
  #14 measured mean 4.3e-5 ≈ 0.34% of mean weight magnitude at λ=0.5, and
  238/238 byte-exact at λ=1.0), per-tensor rows with written digests.
  Mechanics: repack `.part` gate for the container, then ONE PatchRecord per
  changed tensor through the output journal — the whole vector is undoable
  back to the pure-base repack.
* **`modify FILE --ops OPS.json`** — batch byte edits from a JSON ops-file
  (`[{tensor, offset?, bytes_hex|bytes_file}]`, or `{ops: [...]}`) applied in
  ONE pass through ONE journal; overlapping ranges in one tensor are refused
  BEFORE any byte moves; same backup/undo semantics and PatchRecord schema
  as single modify. #14's "238 CLI calls per transfer is the friction" dies
  here.
* **`compose BASE REPORT.json -o OUT`** — weight-diff/v1 0.2.0 reports are
  now consumable: base's whole-file sha256 MUST equal the report's
  `a_sha256` and the b-file's sha MUST equal `b_sha256` (exit 2 otherwise —
  the digest fields weight-diff 0.2.0 added are the point; its 0.2 deferral
  condition is resolved). The report's `bytes_differ` tensors are transplanted
  from the donor through journal + gate (per-tensor `sha256_b` verified when
  present). Honest scope: this composes weight-diff's CENSUS, not arithmetic
  — arithmetic is `taskvec`. The report is parsed by hand from the stable
  schema (no weight-diff dependency).
* Reports stay `expert-forge/v1` with ADDITIVE fields only; tape/cell/energy
  witness paths run unchanged over the new ops.
* Tests: 40 -> 58 (quant unit 8 incl. the #14 selftest port, taskvec/ops/compose
  integration 9, doctests 3).

## 0.2.0 — 2026-12-31


Additive minor release, driven by the tool gaps the fleet's first real user
(the prune-demo, `fleet-handoff/data/prune-demo-2026-12-30/REPORT.md` §5–§6)
documented.

* **Per-layer rosters** (headline): `prune --rosters FILE|JSON` with
  keep-lists (`{"1": [0,2,3]}` — array values are KEPT INDICES), per-layer
  score entries (`{"scores": {...}, "keep_top": K}`), `keep_all`, `blk.N`
  keys, and an optional `expert-forge-rosters/v1` wrapper carrying the
  absent-layer policy. **Absent layers are left UNTOUCHED by default** (no
  cross-layer extrapolation — the demo's loud limit); `--absent flat`
  (+ `--scores` + `--keep-top`) opts into the uniform fallback. Reports gain
  `selection.per_layer` origin rows; mixed kept counts REMOVE
  `*.expert_count` metadata and say so loudly (uniform counts keep 0.1
  behavior byte-for-byte).
* `extract --layer L --expert E...` — single-layer expert-set targeting,
  other layers untouched.
* **Inventory addressability**: per-layer `key` (`blk.N`) and split-layout
  `name_pattern` templates (`blk.N.ffn_gate_exps.{expert}.weight`; packed
  rows stay `null` — never guessed).
* **MODIFY / UNDO verbs**: single-tensor byte edits through gguf-mmap 0.3's
  file journal (`modify FILE --tensor NAME --offset O --bytes HEX|@FILE
  --backup DIR [--journal PATH] [--sha]`); PatchRecord JSON-lines schema
  family (sha256 before/after + backup + undo), so #13-style live-patch
  tapes and file-patch tapes compose. `undo JOURNAL --file FILE`
  restores newest-first with per-region digest verification, flags
  pre-undo tamper counts, and restores the ORIGINAL byte-identically even
  when regions were externally edited after backup (asserted in tests).
* **Streamed packed glue**: packed splices now restream the base container
  through repack and land donor slices into the output via the file journal
  — no whole-tensor RAM staging, no `--max-replace-mib` ceiling, and glue
  becomes UNDOABLE (journal at `<output>.glue.journal.jsonl`). The final
  output sha256 is recomputed post-patch (repack's digest is labeled
  pre-patch). `--stage-bytes` keeps the 0.1 staging path as documented
  fallback.
* **Energy honesty fix**: overlapping rail sums no longer masquerade as a
  total — reports carry a labeled per-rail `rails[]` array,
  `wall_joules_total` (with an explicit NOT-energy-per-operation note; the
  demo measured 26,513 J summed vs 13,826 J on `ina238_in1`), `largest_rail`
  as the quotable single-rail figure, plus `joules_by_rail`/`joules_total`
  compat aliases. RESULT lines print all three.
* **COMPOSE deferred to 0.3 (documented, not blocking)**: weight-diff 0.2.0
  (whole-file `a_sha256`/`b_sha256` digests needed to bind delta
  provenance) was not yet live on crates.io at ship time; 0.2.0 refuses to
  depend on an unreleased API or invent a side-channel. MODIFY's journal is
  the apply path COMPOSE will ride.
* `--version` reports 0.2.0; README gained the rosters section (prune-demo
  worked example), journal-method table rows for modify/undo/streamed glue,
  and the honest energy block description.
* Tests: 40 (14 unit + 24 integration + 2 doctests) — all 28 pre-existing
  tests still green unchanged; synthetic fixtures only (multi-layer packed
  + split MoE), including roster mixed-count pruning, per-layer extract,
  MODIFY journal + undo byte-identity + tamper detection, streamed glue
  journal + undo, and the energy report shape.

## 0.1.0 — 2026-12-30

First release. Verbs: `inventory`, `extract`, `prune --keep-top K --scores`,
`glue` (donor -> base, one expert). Journal methods: gguf-mmap 0.3 `repack`
with the shipped reopen-validate + expert-count contradiction gates (glue),
and a `write_gguf-rewrite` path with a mirrored gate for per-expert dim
shrinkage (extract/prune). Every op emits an `expert-forge/v1` JSON report
(whole-file sha256 in/out, per-tensor digests), optional box-state energy
labels (`--energy`), a quilt-cell/v1 envelope (`--cell`) and a tape.py-compatible
hash-chained tape record (`--tape`), fleet exit codes 0/1/2/3, `RESULT` lines.
Zero third-party deps (family crates only: gguf-mmap 0.3, fleet-cell 0.1).
17 integration tests + 10 unit tests + 1 doctest.
