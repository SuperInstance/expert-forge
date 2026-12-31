# Changelog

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
