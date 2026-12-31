# Changelog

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
