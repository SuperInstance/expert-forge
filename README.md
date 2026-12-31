# expert-forge

Witnessed MoE expert surgery for GGUF models. The operation-policy CLI on top
of **gguf-mmap 0.3** (repack writer + `write_gguf` fixture writer), emitting
`expert-forge/v1` JSON journals with whole-file sha256 in/out, per-tensor
digests, optional **box-state energy labels**, **quilt-cell/v1** envelopes and
**tape.py-compatible hash-chained witness tapes** (via fleet-cell). Sibling of
gguf-mmap / moe-scan / fleet-cell in the SuperInstance fleet: zero third-party
dependencies, `std` only, no `unsafe`.

Design source: `fleet-handoff/reports/expert-extractor-lane.md` (EXTRACT /
PRUNE / GLUE / MODIFY / COMPOSE taxonomy). This crate ships the file-producing
verbs for 0.1.0; MODIFY (in-place byte surgery) already lives in gguf-mmap's
journal path and COMPOSE needs weight-diff 0.2 (both intentionally out of scope
here — see Boundaries).

## Install

```sh
cargo install expert-forge
# or on the fleet box:
cd ~/expert-forge && cargo build --release
```

## Verbs

```sh
# expert census: layout, expert count, per-expert bytes, router, mismatches
expert-forge inventory Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf
expert-forge inventory model.gguf --json --sha

# EXTRACT: new model keeping only experts 0 and 5 (all layers, renumbered)
expert-forge extract model.gguf --expert 0,5 -o keep05.gguf

# PRUNE: keep the top-8 experts by CALLER-SUPPLIED importance scores
expert-forge prune model.gguf --keep-top 8 --scores heat.json -o top8.gguf
expert-forge prune model.gguf --keep-top 8 --scores '{"0":0.9,...}' -o top8.gguf

# GLUE: replace expert 113's weights in base with the donor's (one repack pass)
expert-forge glue base.gguf donor.gguf --expert 113 --from-donor -o franken.gguf

# every op, optionally witnessed:
expert-forge extract m.gguf --expert 7 -o e7.gguf \
    --energy --cell --tape ~/fleet-handoff/data/unoq-witness/tape/ops.jsonl
```

## Journal methods (read this before trusting a number)

| op | method | why |
|---|---|---|
| `glue` | `repack` (gguf-mmap 0.3) | replacement keeps every directory entry, so `GgufFile::repack`'s shipped reopen-validate gate + `.part` staging + per-tensor digests apply verbatim; split layouts stream via `TensorSource::FromTensor` |
| `extract` / `prune` | `write_gguf-rewrite` (gguf-mmap 0.3 public writer) | keeping K of N experts **shrinks dims** (`ffn_*_exps.weight[2]=K`, router `[1]=K`); repack by contract keeps directory entries, so the rebuild goes through the same crate's writer with a mirrored gate: reopen, table compare, `validate()`, fixed-position spot digests, `.part` staging, then rename |

Both methods rewrite `*.expert_count` metadata in the same pass as the tensor
table, and both keep every metadata key they don't own. The expert-count
contradiction gate (`MetadataContradiction`) is exercised in the test suite —
a deliberately inconsistent repack aborts and leaves no output file.

## `expert-forge/v1` report

Written by default to `<output>.expert-forge.json` (`--report PATH` overrides,
`--no-report` suppresses). `schema` is the first key. Contents:

* `inputs[]` — path, size, **whole-file sha256**, arch, expert-count metadata,
  pre-existing mismatches (an input that already contradicts itself is said so,
  loudly, before surgery).
* `selection` — kept experts, pattern, layers, `router_handling`, and for prune
  the scores source + the honest note that expert-forge did not score anything.
* `output` — path, size, sha256, tensor count, `verified`.
* `journal` — the `gguf-repack/v1` report verbatim (glue) or the
  `rewrite_manifest` with per-tensor `{name, dims, dtype_code, offset, byte_len,
  sha256}` rows (extract/prune), plus the method's stated reason.
* `thermal_precheck` — box-state tj-temperature gate (exit 3 at limit; skipped
  honestly when box-state is absent).
* `energy` — null unless `--energy`; then box-state `RESULT rail=… joules=…`
  rollups with an attribution label (joules cover the WHOLE run incl. hashing).
* `honesty[]` — boundary notes beside the numbers.
* `witness` — report/cell/tape paths (tape seq + record hash ride in the
  `RESULT tape_record …` lines so the embedded payload stays acyclic).

## Witness integration

* `--cell` — quilt-cell/v1 envelope (fleet-cell 0.1.1 builder) written next to
  the report; `payload_sha256` is the sha of the report file bytes; the cell
  address anchors on the output digest (`artifact.<12hex>`), via fleet-cell's
  sanctioned `sniff_override` path for new artifact classes.
* `--tape` — one hash-chained record appended per witnessed op, byte-exact
  against the unoq-witness `tape.py` / `verify_tape.py` semantics (fleet-cell's
  tape module is the Rust twin; the test suite cross-verifies written tapes with
  both, incl. a Python canonical-JSON pass and a tamper detection check).
* `--energy` — the CLI re-runs itself under `box-state energy` and merges the
  joules into the report BEFORE cell/tape witnesses are emitted, so a witnessed
  tape entry always contains the final energy-labeled report.
* `--no-banner` is accepted (this CLI never prints one); with `--json`, report
  JSON goes to stdout and `RESULT` lines to stderr so pipes stay parseable.

## Exit codes

`0` ok · `1` findings (inventory mismatches/anomalies, non-MoE files) ·
`2` error (usage, IO, gate refusal) · `3` refusal (thermal precheck,
RAM-staging guards).

## Boundaries — what 0.1.0 honestly does NOT do

* **It does not score experts.** `prune --scores` consumes caller-supplied
  importances; ranking is experiment #13 / moe-scan hot-cold territory (and
  hot-cold is itself a weight-geometry heuristic, as its README says).
* **One uniform roster per file.** Per-layer mixed rosters (drop e113 only in
  L0) are 0.2 scope; the ops apply the selection across all layers and say so.
* **No router surgery.** Glue never takes the donor's router columns; prune
  only shrinks router/bias columns (renorm=none, the lane doc's correct-for-cold
  default). Router renorm= bias/rescale needs a calibration pass (P3).
* **No cross-dtype glue, no task vectors, no MODIFY/COMPOSE verbs** — MODIFY is
  the gguf-mmap journal/live-patch path; COMPOSE needs weight-diff 0.2
  (`--emit-delta-bin`).
* **The gate is container-level**: reopen + validate + digests. A llama.cpp
  generation smoke of every produced file is a separate witness step (run
  `llama-cli -c 8 -b 8` init smokes on real outputs before serving them).
* Packed `glue` stages the spliced tensors in RAM before repack
  (`--max-replace-mib`, default 4096 MiB → exit 3 above it; the 122 GiB fleet
  box can raise it deliberately for the full ~16 GiB Qwen3-VL expert section).
  Extract/prune RAM ≈ output size (`--max-ram-mib`, default 16 GiB).

## Family

| crate | role here |
|---|---|
| gguf-mmap 0.3.0 | container reader + `repack` + `write_gguf` (all writing goes through it) |
| fleet-cell 0.1.1 | quilt-cell/v1 envelopes + tape.py-exact hash chain |
| moe-scan 0.1.0 | naming/pattern concepts reused (packed_3d / per_expert / shexp / expert-bias); not a dependency — its lib binds gguf-mmap 0.2 types |
| box-state | `--energy` joules, thermal precheck, cell `box` label |

Tests: 27 (10 unit + 17 integration + 1 doctest), all on synthetic fixtures
built with `write_gguf` — the suite never needs a 19 G model. `cargo test
--release` is the ship gate.

License: MIT OR Apache-2.0.
