# expert-forge

Witnessed MoE expert surgery for GGUF models. The operation-policy CLI on top
of **gguf-mmap 0.3** (repack writer + `write_gguf` fixture writer), emitting
`expert-forge/v1` JSON journals with whole-file sha256 in/out, per-tensor
digests, optional **box-state energy labels**, **quilt-cell/v1** envelopes and
**tape.py-compatible hash-chained witness tapes** (via fleet-cell). Sibling of
gguf-mmap / moe-scan / fleet-cell in the SuperInstance fleet: zero third-party
dependencies, `std` only, no `unsafe`.

Design source: `fleet-handoff/reports/expert-extractor-lane.md` (EXTRACT /
PRUNE / GLUE / MODIFY / COMPOSE taxonomy). 0.2.0 shipped the taxonomy the
prune-demo (2026-12-30) proved necessary: **per-layer rosters**, **MODIFY**
(in-place byte surgery riding gguf-mmap's file journal, with `undo`),
**streamed journaled glue** (no whole-tensor RAM staging), and an honest
energy block. 0.3.0 closes the taxonomy: **TASKVEC** (native
dequant -> task-arithmetic -> requant, exp #14's math in-tool),
**batch MODIFY ops-files** (one journal for a whole patch-set), and
**COMPOSE** riding weight-diff 0.2.0's whole-file digest anchors.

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

# GLUE: replace expert 113's weights in base with the donor's
# (0.2: packed layouts stream — repack + file-journal slice patches, undoable;
#  --stage-bytes keeps the 0.1 RAM-staging path)
expert-forge glue base.gguf donor.gguf --expert 113 --from-donor -o franken.gguf

# PRUNE --ROSTERS: per-layer keep-lists / score maps (headline, see section)
expert-forge prune model.gguf --rosters rosters.json -o mixed.gguf

# EXTRACT one layer's expert set (others untouched)
expert-forge extract model.gguf --layer 0 --expert 49,101,111 -o l0.gguf

# MODIFY: journaled in-place byte edit (PatchRecord family) + UNDO
expert-forge modify model.gguf --tensor blk.7.ffn_gate_exps.weight --offset 4096 --bytes @slice.bin
# MODIFY --OPS: a WHOLE patch-set from one JSON file, ONE journal, overlaps refused
expert-forge modify model.gguf --ops patches.json   # [{tensor, offset?, bytes_hex|bytes_file}, ...]

# TASKVEC (0.3 headline): base + lambda*(target - base), dequant -> arithmetic
# -> requant, journaled; lambda=1 rebuilds target bytes EXACTLY (asserted)
expert-forge taskvec sft1.gguf sft2.gguf --lambda 1.0 -o transferred.gguf
expert-forge taskvec a.gguf b.gguf --lambda 0.5 -o half.gguf --layer 0 --layer 1   # per-layer

# COMPOSE (0.3): transplant the bytes_differ tensors of a weight-diff/v1 0.2
# report into base, both whole-file sha256 anchors verified (exit 2 otherwise)
weight-diff a.gguf donor.gguf --json > diff.json
expert-forge compose a.gguf diff.json -o composed.gguf
expert-forge modify model.gguf --tensor blk.0.ffn_gate_exps.weight \
    --offset 4096 --bytes @patch.bin --backup ./backups
expert-forge undo ./backups/model.expert-forge.journal.jsonl --file model.gguf --sha

# every op, optionally witnessed:
expert-forge extract m.gguf --expert 7 -o e7.gguf \
    --energy --cell --tape ~/fleet-handoff/data/unoq-witness/tape/ops.jsonl
```

## Per-layer rosters (`prune --rosters`) — the prune-demo worked example

The fleet's first real user, `fleet-handoff/data/prune-demo-2026-12-30`,
proved the pipeline (scores in → witnessed prune out → dual-verified tape)
and documented its one loud limit in §5.1: **behavioral evidence was measured
on layer 0 only, yet expert-forge 0.1.0 had to apply that single roster
uniformly to all 48 layers** — every non-L0 keep/drop was an unmeasured
extrapolation, and the pruned model generated degraded output. The behavioral
signal itself was real: at K=64 it changed 3 of 64 roster slots —
`{e49, e101, e111}` rescued (geometry ranks 127/66/65, each diverged 3/6
prompts) against `{e22, e85, e98}` demoted (e98: heat rank 4 but measured
only 2/6). A 3-for-3 swap on direct measurement. Rosters exist so that
next-time answer can be scoped to the layer it was earned on.

**Format.** `--rosters FILE|inline-json`, one entry per layer:

```json
{
  "schema": "expert-forge-rosters/v1",
  "absent": "untouched",
  "layers": {
    "0": {"scores": {"0": 0.4, "1": 0.9, "...": "..."}, "keep_top": 64},
    "1": [0, 2, 3, 7],
    "2": {"keep_all": true}
  }
}
```

* The top level may also be the bare layer map (`{"0": [...], "1": {...}}`);
  layer keys accept `"0"` or `"blk.0"`.
* **Array values are KEPT-INDEX LISTS, not score arrays** (say it twice: the
  two readings of `[2, 7]` disagree and this tool does not guess).
* `{"scores": {...}, "keep_top": K}` entries run the same ranking as flat
  prune (score DESC, tie → lower index — the rule the demo's
  `build-scores.py` replicated); `keep_top` may come from the CLI
  `--keep-top` as a default, per-entry `keep_top` wins.
* Scores in a layer entry must cover that layer's whole expert range.

**Absent-layer policy (loud, the policy the demo asked for):** layers no
entry names are **left UNTOUCHED** by default — all experts kept, router
columns intact, `origin: "untouched"` in the report. Extrapolating one
layer's evidence is exactly what the demo flagged as its limit, so it is
opt-in only: `--absent flat` (or `"absent": "flat"` in the file) makes
unnamed layers fall back to the flat `--scores` + `--keep-top`, which are
then required.

**Mixed kept counts.** When layers end up keeping different counts, the
scalar `*.expert_count` metadata cannot describe the file: it is REMOVED
(recorded in `selection.expert_count_metadata_removed`), never left lying,
and the report carries the llama.cpp-loadability warning. The demo's next
shape (`"0"` → 64, all other layers untouched) is exactly this mixed case:
serveable-container guarantees apply only when every layer keeps the SAME
count (`{"0": K, "1": K, …}` — metadata is then rewritten as in 0.1); mixed
files are per-layer evidence artifacts.

```sh
# the demo rerun as it SHOULD read next time: layer 0 gets the behavioral
# roster (64 of 128); layers 1..47 keep everything until they are measured
expert-forge prune source.gguf --rosters rosters.json -o per-layer.gguf
```

## Task vectors (`taskvec`) — the exp #14 worked example

`taskvec` is `output = base + λ·(target − base)` computed in weight space and
requantized back onto the file's own grid — the math experiment #14
hand-rolled in numpy (`fleet-handoff/data/exp14-task-vector-2026-12-30/`),
now in-tool and witnessed:

```sh
expert-forge taskvec wide4-sft1.gguf wide4-sft2.gguf --lambda 1.0 -o transferred.gguf --cell --tape tape.jsonl
```

* Per 32-weight block (q4_0): `d' = f16(d1 + λ(d2−d1))`, target
  `t = deq1 + λ(deq2−deq1)` in f64, requant
  `q' = clamp(round_half_even(t/d') + 8, 0, 15)` — the SAME nearest-rounding
  the #14 script used (numpy's `np.round` is half-to-EVEN). K-quants blend
  the f16 super/min scales and the integer sub-block scales/mins too.
* Measured on the #14 pair (wide4-gemma3 sft1→sft2, 7 LoRA targets × 34 q4_0
  layers = 238 tensors): **λ=1.0 rebuilt 238/238 tensors byte-equal to
  sft2** (applied data-region sha256 `f3b34bae3b88…` == sft2's blob region)
  and **λ=0.5 requant error mean 4.3e-5 ≈ 0.34% of mean weight magnitude**
  (per-kind 0.19–0.44%). 0.3.0 re-derives both numbers as test expectations
  on synthetic q4_0/q8_0/f16/f32 fixtures; the λ=1 exactness is asserted at
  runtime per tensor (any mismatch = exit 2, nothing ships).
* λ anchors: `--lambda 1.0` emits target bytes, `--lambda 0.0` base bytes
  (the definition anchors; the non-shortcut requant path is separately
  proven nibble-exact). Any λ in/out of [0,1] is accepted arithmetic.
* Refusals are loud: differing tensor with an unimplemented dtype (q2_K,
  IQ*, …) or per-tensor dims/dtype mismatch = exit 2 with the list.
* Every changed tensor = ONE PatchRecord in `<out>.taskvec.journal.jsonl` —
  `undo` restores the pure-base repack; per-dtype error stats and the
  exactness count ride in the `expert-forge/v1` report.

## Journal methods (read this before trusting a number)

| op | method | why |
|---|---|---|
| `glue` (split) | `repack` + `TensorSource::FromTensor` | donor tensors stream into the new container in bounded chunks (0.1 behavior, unchanged) |
| `glue` (packed, 0.2 default) | `repack` + `file-journal` | repack restreams the base container (the touched tensors as `FromTensor` stream-copies, gate included), then each donor expert slice lands in the OUTPUT through gguf-mmap's witnessed file journal — no whole-tensor RAM staging, no `--max-replace-mib` ceiling, and the splice is **undoable** (`undo <out>.glue.journal.jsonl --file <out>`). Repack's `output_sha256` covers the PRE-patch container; the report carries the recomputed post-patch digest as `output.sha256`. `--stage-bytes` keeps the 0.1 `Bytes` path (with its cap) as fallback |
| `extract` / `prune` | `write_gguf-rewrite` (gguf-mmap 0.3 public writer) | keeping K of N experts **shrinks dims** (`ffn_*_exps.weight[2]=K`, router `[1]=K`); repack by contract keeps directory entries, so the rebuild goes through the same crate's writer with a mirrored gate: reopen, table compare, `validate()`, fixed-position spot digests, `.part` staging, then rename |
| `modify` / `undo` | `file-journal` (gguf-mmap `Journal`) | single-tensor byte edits ride the public journal path: every patch records `sha256` before/after + backup file in PatchRecord JSON-lines (`target: "file"`), the same schema family as experiment #13's live `/proc` records, so tapes and undo tooling compose; `undo` restores newest-first, digest-verifies every region, and FLAGS tamper (regions no longer matching the after-digest) without letting it poison the restore |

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
* `selection` — kept experts / `per_layer` roster rows (`{layer, key, pattern,
  original_experts, kept_experts, kept_count, origin}` where origin is
  `uniform` / `roster` / `flat` / `untouched`), pattern, layers,
  `router_handling`, and for prune the scores/rosters source + the honest note
  that expert-forge did not score anything. Mixed kept counts set
  `kept_count: null` + `kept_counts_mixed: true`.
* `output` — path, size, sha256, tensor count, `verified`.
* `journal` — the `gguf-repack/v1` report verbatim (glue) or the
  `rewrite_manifest` with per-tensor `{name, dims, dtype_code, offset, byte_len,
  sha256}` rows (extract/prune), plus the method's stated reason.
* `thermal_precheck` — box-state tj-temperature gate (exit 3 at limit; skipped
  honestly when box-state is absent).
* `energy` — null unless `--energy`; then the 0.2 honest shape: a labeled
  per-rail `rails[]` array, `wall_joules_total` (naive sum over the run's wall
  window, explicitly labeled as NOT energy-per-operation because rails
  overlap — the prune-demo measured 26,513 J summed vs 13,826 J on the
  `ina238_in1` bus rail), `largest_rail` as the quotable single-rail figure,
  plus `joules_by_rail` / `joules_total` compat aliases. (joules cover the
  WHOLE run incl. hashing.)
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
* **COMPOSE is 0.3, deliberately.** Applying weight-diff deltas needs 0.2.0's
  whole-file `a_sha256`/`b_sha256` digest fields to bind delta provenance;
  crates.io still showed 0.1.0 at this release's ship time (checked
  2026-12-31), so 0.2.0 does not depend on an unreleased API and does not
  invent a side-channel instead. MODIFY's journal is the apply path COMPOSE
  will ride.
* **Mixed-count rosters are not servable.** When layers keep different expert
  counts the file drops `*.expert_count` metadata and llama.cpp's loader
  assumes a uniform count — such outputs are per-layer evidence artifacts
  (screens, ablations), not serving models. Uniform-count roster output is
  servable exactly as the 0.1 flat output was.
* **No router surgery.** Glue never takes the donor's router columns; prune
  only shrinks router/bias columns (renorm=none, the lane doc's correct-for-cold
  default). Router renorm= bias/rescale needs a calibration pass (P3).
* **No cross-dtype glue, no task vectors, no MODIFY/COMPOSE verbs** — MODIFY is
  the gguf-mmap journal/live-patch path; COMPOSE needs weight-diff 0.2
  (`--emit-delta-bin`).
* **The gate is container-level**: reopen + validate + digests. A llama.cpp
  generation smoke of every produced file is a separate witness step (run
  `llama-cli -c 8 -b 8` init smokes on real outputs before serving them).
* Packed `glue` no longer stages by default (see Journal methods): the
  `--max-replace-mib` cap only guards the `--stage-bytes` fallback.
  Extract/prune RAM ≈ output size (`--max-ram-mib`, default 16 GiB).
* `modify` edits the file IN PLACE — the target must be writable and the
  journal/backup dir must survive until you undo (or accept the patch).

## Family

| crate | role here |
|---|---|
| gguf-mmap 0.3.0 | container reader + `repack` + `write_gguf` (all writing goes through it) |
| fleet-cell 0.1.1 | quilt-cell/v1 envelopes + tape.py-exact hash chain |
| moe-scan 0.1.0 | naming/pattern concepts reused (packed_3d / per_expert / shexp / expert-bias); not a dependency — its lib binds gguf-mmap 0.2 types |
| box-state | `--energy` joules, thermal precheck, cell `box` label |

Tests: 40 (14 unit + 24 integration + 2 doctests), all on synthetic fixtures
built with `write_gguf` — the suite never needs a 19 G model. `cargo test
--release` is the ship gate.

License: MIT OR Apache-2.0.
