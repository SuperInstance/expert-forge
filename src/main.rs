//! `expert-forge` — witnessed MoE expert surgery CLI.
//!
//! Fleet conventions: `schema` first key in JSON reports, exit codes
//! 0=ok / 1=findings / 2=error / 3=thermal-or-safety refusal, `RESULT
//! key=value` grep lines, honest labels beside numbers, `--version`, `--json`
//! (report JSON goes to stdout, RESULT lines move to stderr so pipelines stay
//! clean; without `--json` everything is on stdout).

use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use expert_forge::fleet_cell::cell;
use expert_forge::fleet_cell::json::Value as J;
use expert_forge::gguf_mmap::sha256_hex;
use expert_forge::gguf_mmap::GgufFile;
use expert_forge::ops::{self, ForgeError, OpOutcome};
use expert_forge::report;
use expert_forge::scan::{census, census_value};
use expert_forge::{SCHEMA, VERSION};

const USAGE_T: &str = "\
expert-forge VER — witnessed MoE expert surgery on GGUF models (expert-forge/v1)

USAGE:
  expert-forge inventory FILE.gguf [--sha] [--json] [--report PATH] [--cell] [--tape P]
  expert-forge extract   FILE.gguf --expert E[,E...]... [-o OUT.gguf | --layer L ...]
  expert-forge prune     FILE.gguf --keep-top K --scores FILE|JSON -o OUT.gguf [common]
  expert-forge prune     FILE.gguf --rosters FILE|JSON [--absent untouched|flat] [-o OUT.gguf] [common]
  expert-forge glue      BASE.gguf DONOR.gguf --expert E [--from-donor] [--stage-bytes] -o OUT.gguf [common]
  expert-forge modify    FILE.gguf --tensor NAME --offset O --bytes HEX|@FILE [--backup DIR] [--journal PATH] [--sha] [common]
  expert-forge modify    FILE.gguf --ops OPS.json [--backup DIR] [--journal PATH] [--sha] [common]
  expert-forge undo      JOURNAL [--file FILE.gguf] [--sha] [common]
  expert-forge taskvec   BASE.gguf TARGET.gguf --lambda L [-o OUT.gguf] [--tensors NAME,...] [--layer N] [common]
  expert-forge compose   BASE.gguf REPORT.json -o OUT.gguf [common]

TASKVEC (0.3 headline): output = BASE + lambda*(TARGET-BASE) per dequantized
element, requantized onto the interpolated grid (exp #14's math in-tool).
Supported dtypes: f32 f16 bf16 q4_0 q4_1 q5_0 q5_1 q8_0 q4_K q5_K q6_K —
anything else in a changed tensor is refused (exit 2), never approximated.
lambda=1.0 rebuilds target bytes EXACTLY (asserted per tensor); lambda=0.0
rebuilds base. --tensors/--layer restrict which differing tensors move.

OPS-FILE (--ops): JSON array (or object with an ops key) of
  { tensor: NAME, offset: N?, bytes_hex: HEX | bytes_file: PATH }
applied in ONE pass through ONE journal; overlapping ranges in one tensor are
refused up-front. This is the batch answer to exp #14's 238-call friction.

COMPOSE: consumes a weight-diff/v1 0.2.0 report (weight-diff --json). base's
whole-file sha256 MUST equal the report a_sha256 and the b-file's sha MUST
equal b_sha256 (exit 2 otherwise). Transplants the report's bytes_differ
tensors from the donor (census composition; arithmetic = taskvec). --lambda
defaults to 1.0 (full strength) when omitted.

IN-PLACE VERBS (modify/undo): no -o; the input file is patched/restored through
the gguf-mmap file journal (PatchRecord schema family — same as experiment #13's
live patches). undo reports tamper counts and restores byte-identically.

ROSTERS (--rosters, 0.2 headline): per-layer keep-lists or score maps:
  {\"0\": [2,7], \"1\": {\"scores\": {\"0\":0.9,...}, \"keep_top\": 3}, \"2\": {\"keep_all\": true}}
  wrapped: {\"schema\":\"expert-forge-rosters/v1\",\"absent\":\"untouched\",\"layers\":{...}}
  array values are KEPT INDICES (not scores). Layer keys: \"0\" or \"blk.0\".
  ABSENT-LAYER POLICY (loud): default --absent untouched = unnamed layers keep
  ALL experts (no cross-layer extrapolation — the prune-demo's limit). Use
  --absent flat (requires --scores + --keep-top) to fall back to the flat roster.

COMMON FLAGS:
  -o, --output PATH       output GGUF (required for extract/prune/glue)
  --json                  print the expert-forge/v1 report JSON to stdout
  --report PATH           report file (ops default <output>.expert-forge.json)
  --no-report             do not write the report file (then --cell is unavailable)
  --energy                run the whole op under `box-state energy`, attach joules
  --interval-ms N         box-state sampling interval (default 50)
  --cell                  emit a quilt-cell/v1 envelope next to the report
  --tape PATH             append the report as a tape.py-compatible chained record
  --box LABEL             cell box label (default: box-state label snapshot)
  --max-ram-mib N         rewrite staging cap, 0=unchecked (default 16384)
  --max-replace-mib N     packed-glue staging cap, 0=unchecked (default 4096)
  --max-temp C            refuse above this tj-temperature (default 90)
  --spot-all              digest every output tensor in the rewrite gate
  --no-banner             accepted; this CLI never prints a banner
  -V, --version           print version

EXIT CODES: 0=ok  1=findings  2=error  3=thermal-or-resource refusal
";

fn usage() -> String {
    USAGE_T.replace("VER", VERSION)
}

#[derive(Default, Clone)]
struct Opts {
    cmd: String,
    files: Vec<String>,
    experts: Vec<usize>,
    keep_top: Option<usize>,
    scores: Option<String>,
    output: Option<String>,
    json: bool,
    energy: bool,
    interval_ms: Option<u64>,
    cell: bool,
    tape: Option<String>,
    report_path: Option<String>,
    no_report: bool,
    sha: bool,
    spot_all: bool,
    max_ram_mib: Option<u64>,
    max_replace_mib: Option<u64>,
    max_temp: Option<f64>,
    box_label: Option<String>,
    from_donor: bool,
    rosters: Option<String>,
    absent: Option<String>,
    layer: Option<usize>,
    stage_bytes: bool,
    tensor: Option<String>,
    lambda: Option<f64>,
    ops: Option<String>,
    tensors: Vec<String>,
    layers: Vec<usize>,
    offset: Option<u64>,
    bytes: Option<String>,
    backup: Option<String>,
    journal: Option<String>,
    file: Option<String>,
}

const DEFAULT_MAX_RAM_MIB: u64 = 16384;
const DEFAULT_MAX_REPLACE_MIB: u64 = 4096;
const DEFAULT_MAX_TEMP: f64 = 90.0;
const DEFAULT_INTERVAL_MS: u64 = 50;

struct Fail {
    code: u8,
    op: String,
    msg: String,
}

type RunResult = Result<ExitCode, Fail>;

fn err(op: &str, msg: impl Into<String>) -> Fail {
    Fail { code: 2, op: op.to_string(), msg: msg.into() }
}

fn forge_err(op: &str, e: ForgeError) -> Fail {
    let code = match &e {
        ForgeError::Refused(_) => 3,
        _ => 2,
    };
    Fail { code, op: op.to_string(), msg: e.to_string() }
}

fn parse_experts(v: &str, out: &mut Vec<usize>) -> Result<(), String> {
    for p in v.split(',') {
        let p = p.trim();
        if p.is_empty() {
            continue;
        }
        out.push(p.parse::<usize>().map_err(|_| format!("bad --expert value {p:?}"))?);
    }
    Ok(())
}

fn parse_opts(argv: &[String]) -> Result<Opts, String> {
    let mut o = Opts::default();
    let mut i = 1usize;
    while i < argv.len() {
        let a = argv[i].clone();
        macro_rules! getv {
            ($name:expr) => {{
                i += 1;
                argv.get(i).cloned().ok_or_else(|| format!("{} needs a value", $name))?
            }};
        }
        match a.as_str() {
            "inventory" | "extract" | "prune" | "glue" | "modify" | "undo" | "taskvec" | "compose" if o.cmd.is_empty() => o.cmd = a,
            "-o" | "--output" => o.output = Some(getv!(a)),
            "--expert" => parse_experts(&getv!(a), &mut o.experts)?,
            "--keep-top" => o.keep_top = Some(getv!(a).parse().map_err(|_| "bad --keep-top".to_string())?),
            "--scores" => o.scores = Some(getv!(a)),
            "--json" => o.json = true,
            "--energy" => o.energy = true,
            "--interval-ms" => o.interval_ms = Some(getv!(a).parse().map_err(|_| "bad --interval-ms".to_string())?),
            "--cell" => o.cell = true,
            "--tape" => o.tape = Some(getv!(a)),
            "--report" => o.report_path = Some(getv!(a)),
            "--no-report" => o.no_report = true,
            "--sha" => o.sha = true,
            "--spot-all" => o.spot_all = true,
            "--max-ram-mib" => o.max_ram_mib = Some(getv!(a).parse().map_err(|_| "bad --max-ram-mib".to_string())?),
            "--max-replace-mib" => o.max_replace_mib = Some(getv!(a).parse().map_err(|_| "bad --max-replace-mib".to_string())?),
            "--max-temp" => o.max_temp = Some(getv!(a).parse().map_err(|_| "bad --max-temp".to_string())?),
            "--box" => o.box_label = Some(getv!(a)),
            "--from-donor" => o.from_donor = true,
            "--rosters" => o.rosters = Some(getv!(a)),
            "--absent" => { let v = getv!(a); if !matches!(v.as_str(), "untouched" | "flat") { return Err(format!("--absent must be untouched|flat, got {v:?}")); } o.absent = Some(v); }
            "--layer" => {
                let l: usize = getv!(a).parse().map_err(|_| "bad --layer".to_string())?;
                o.layer = Some(l);
                o.layers.push(l);
            }
            "--stage-bytes" => o.stage_bytes = true,
            "--tensor" => o.tensor = Some(getv!(a)),
            "--tensors" => o.tensors.extend(getv!(a).split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty())),
            "--lambda" => o.lambda = Some({
                let v: f64 = getv!(a).parse().map_err(|_| "bad --lambda (finite number)".to_string())?;
                if !v.is_finite() {
                    return Err("--lambda must be finite".to_string());
                }
                v
            }),
            "--ops" => o.ops = Some(getv!(a)),
            "--offset" => o.offset = Some(getv!(a).parse().map_err(|_| "bad --offset (bytes, integer)".to_string())?),
            "--bytes" => o.bytes = Some(getv!(a)),
            "--backup" => o.backup = Some(getv!(a)),
            "--journal" => o.journal = Some(getv!(a)),
            "--file" => o.file = Some(getv!(a)),
            "--no-banner" => {}
            s if s.starts_with("--") => return Err(format!("unknown flag {s:?}")),
            p => o.files.push(p.to_string()),
        }
        i += 1;
    }
    Ok(o)
}

fn main() -> ExitCode {
    let argv: Vec<String> = env::args().collect();
    match run(&argv) {
        Ok(c) => c,
        Err(f) => {
            let _ = std::io::stdout().flush();
            eprintln!("{}", f.msg);
            eprintln!("RESULT status=error op={} exit={} msg=\"{}\"", f.op, f.code, f.msg.replace('"', "'").replace('\n', " "));
            ExitCode::from(f.code)
        }
    }
}

fn run(argv: &[String]) -> RunResult {
    if argv.len() < 2 {
        eprintln!("{}", usage());
        return Ok(ExitCode::from(2));
    }
    match argv[1].as_str() {
        "-V" | "--version" => {
            println!("expert-forge {VERSION}");
            return Ok(ExitCode::SUCCESS);
        }
        "-h" | "--help" | "help" => {
            println!("{}", usage());
            return Ok(ExitCode::SUCCESS);
        }
        _ => {}
    }
    let o = parse_opts(argv).map_err(|e| err("cli", format!("{e}\n{}", usage())))?;
    if o.cmd.is_empty() {
        return Err(err("cli", format!("no subcommand (expected inventory|extract|prune|glue|modify|undo|taskvec|compose)\n{}", usage())));
    }
    if o.energy && !report::is_energy_inner() {
        return run_energy_outer(argv, &o);
    }
    // inner run of the energy wrapper: witness steps happen in the outer pass
    // (on the energy-merged report), never twice.
    let inner_witness_suppressed = report::is_energy_inner();
    o_energy_inner_note(inner_witness_suppressed, &o);

    match o.cmd.as_str() {
        "inventory" => cmd_inventory(&o, argv, inner_witness_suppressed),
        "extract" => cmd_shrink(&o, "extract", argv, inner_witness_suppressed),
        "prune" => cmd_shrink(&o, "prune", argv, inner_witness_suppressed),
        "glue" => cmd_glue(&o, argv, inner_witness_suppressed),
        "modify" => cmd_modify(&o, argv, inner_witness_suppressed),
        "undo" => cmd_undo(&o, argv, inner_witness_suppressed),
        "taskvec" => cmd_taskvec(&o, argv, inner_witness_suppressed),
        "compose" => cmd_compose(&o, argv, inner_witness_suppressed),
        other => Err(err(other, "unreachable")),
    }
}

fn o_energy_inner_note(suppressed: bool, o: &Opts) {
    if suppressed && (o.cell || o.tape.is_some()) {
        eprintln!("NOTE energy-inner: witness (cell/tape) deferred to the outer --energy pass");
    }
}

fn resolve_report_path(o: &Opts) -> Option<PathBuf> {
    if o.no_report {
        return None;
    }
    if let Some(p) = &o.report_path {
        return Some(PathBuf::from(p));
    }
    if let Some(out) = &o.output {
        return report::default_report_path(Some(Path::new(out)));
    }
    // in-place verbs have no output file: anchor the report on the journal
    // (modify/undo) so --energy/--cell/--tape still work uniformly.
    if o.cmd == "modify" || o.cmd == "undo" {
        if let Some(j) = &o.journal {
            return Some(PathBuf::from(format!("{j}.expert-forge.json")));
        }
        let jp = if o.cmd == "undo" {
            o.files.first().cloned()
        } else {
            o.files.first().map(|f| ops::default_journal_path(Path::new(f)).display().to_string())
        };
        return jp.map(|j| PathBuf::from(format!("{j}.expert-forge.json")));
    }
    None
}

fn inner_args(argv: &[String]) -> Vec<String> {
    argv.iter().skip(1).filter(|a| a.as_str() != "--energy").cloned().collect()
}

/// Outer `--energy` pass: re-run this exact command under `box-state energy`,
/// merge joules into the (inner-written) report file, then do cell/tape
/// witnesses on the merged report so every witness entry carries energy.
fn run_energy_outer(argv: &[String], o: &Opts) -> RunResult {
    let op = o.cmd.clone();
    let bs = report::find_boxstate().ok_or_else(|| err(&op, "--energy: box-state not found (set EXPERT_FORGE_BOX_STATE or install ~/fleet-handoff/bin/box-state)"))?;
    let exe = env::current_exe().map_err(|e| err(&op, format!("current_exe: {e}")))?;
    if op == "inventory" && resolve_report_path(o).is_none() {
        return Err(err(&op, "--energy with inventory needs --report PATH to merge joules into"));
    }
    let er = report::run_energy_wrapped(&bs, o.interval_ms.unwrap_or(DEFAULT_INTERVAL_MS), &exe, &inner_args(argv)).map_err(|e| forge_err(&op, e))?;
    print!("{}", er.stdout);
    let _ = std::io::stdout().flush();
    if er.exit != 0 {
        return Ok(ExitCode::from(er.exit.max(0) as u8));
    }
    let rp = resolve_report_path(o).ok_or_else(|| err(&op, "energy merge: no report file"))?;
    let text = fs::read_to_string(&rp).map_err(|e| err(&op, format!("energy merge: read {}: {e}", rp.display())))?;
    let parsed = J::parse(&text).map_err(|e| err(&op, format!("energy merge: parse {}: {e}", rp.display())))?;
    let merged = report::add_energy(&parsed, er.energy.clone());
    let mtext = report::report_text(&merged);
    fs::write(&rp, &mtext).map_err(|e| err(&op, format!("energy merge: write {}: {e}", rp.display())))?;
    if o.cell || o.tape.is_some() {
        let (cell_note, tape_note) = emit_witness_capture(&merged, &mtext, o, argv, Some(&rp)).map_err(|e| forge_err(&op, e))?;
        let _ = (&cell_note, &tape_note); // printed by emit helper into RESULT tail
    }
    let total = er.energy.get("wall_joules_total").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let jr = er.energy.get("joules_total").and_then(|v| v.as_f64()).unwrap_or(total);
    let lrail = er.energy.get("largest_rail").and_then(|v| v.get("rail")).and_then(|v| v.as_str()).unwrap_or("none").to_string();
    let lj = er.energy.get("largest_rail").and_then(|v| v.get("joules")).and_then(|v| v.as_f64()).unwrap_or(0.0);
    println!("RESULT status=ok op={op} energy=joules_total:{jr:.3} wall_joules_total:{total:.3} largest_rail={lrail}:{lj:.3} merged_report={}", rp.display());
    Ok(ExitCode::SUCCESS)
}

/// Build envelope + (optionally) cell file + (optionally) tape record.
/// Returns (cell_note, tape_note) fragments for the main RESULT line.
fn emit_witness_capture(rep: &J, text: &str, o: &Opts, argv: &[String], rp: Option<&Path>) -> Result<(String, String), ForgeError> {
    let sha = sha256_hex(text.as_bytes());
    let ts = cell::now_ts_token();
    let label = report::resolve_box_label(o.box_label.as_deref());
    let env = report::build_envelope(rep, &sha, &argv[1..], &label, 0, &ts);
    let mut cell_note = String::new();
    let mut tape_note = String::new();
    if o.cell {
        let base = match rp {
            Some(p) => p.to_path_buf(),
            None => return Err(ForgeError::Witness("--cell needs a report file (drop --no-report or pass --report)".into())),
        };
        let cp = report::default_cell_path(&base);
        report::emit_cell(&env, &cp)?;
        cell_note = format!(" cell={}", cp.display());
    }
    if let Some(t) = &o.tape {
        let (rsha, seq, how) = report::append_tape(Path::new(t), &env, rep, text, &sha, &ts)?;
        tape_note = format!(" tape={t} tape_seq={seq}");
        let line = format!("RESULT tape_record path={t} seq={seq} record_sha256={rsha} payload={how}");
        if o.json {
            eprintln!("{line}");
        } else {
            println!("{line}");
        }
    }
    Ok((cell_note, tape_note))
}

fn witness_fields(o: &Opts, rp: Option<&Path>) -> J {
    J::obj(vec![
        ("report_path", rp.map(|p| J::Str(p.display().to_string())).unwrap_or(J::Null)),
        ("cell", if o.cell { rp.map(|p| J::Str(report::default_cell_path(p).display().to_string())).unwrap_or(J::Null) } else { J::Null }),
        ("tape", o.tape.as_ref().map(|t| J::Str(t.clone())).unwrap_or(J::Null)),
        ("note", J::Str("tape seq + record hash ride in RESULT lines (kept out of the embedded report to avoid self-reference)".into())),
    ])
}

fn add_key(v: &J, key: &str, val: J) -> J {
    match v {
        J::Obj(m) => {
            let mut m2 = m.clone();
            if let Some(slot) = m2.iter_mut().find(|(k, _)| k == key) {
                slot.1 = val;
            } else {
                m2.push((key.to_string(), val));
            }
            J::Obj(m2)
        }
        other => other.clone(),
    }
}

fn result_line(op: &str, outcome: &OpOutcome, rp: Option<&Path>, cell_note: &str, tape_note: &str) -> String {
    let out = &outcome.output;
    let sel = &outcome.selection;
    let s = |v: &J, k: &str| v.get(k).and_then(|x| x.as_str()).unwrap_or("?").to_string();
    let u = |v: &J, k: &str| v.get(k).and_then(|x| x.as_u64());
    if op == "modify" || op == "undo" {
        let journal = outcome.journal.get("journal_path").and_then(|v| v.as_str()).unwrap_or("?");
        if op == "modify" && sel.get("ops_count").is_some() {
            let verified = matches!(out.get("verified"), Some(J::Bool(true)));
            return format!(
                "RESULT status=ok op=modify batch=true ops={} tensors={} bytes={} journal={} verified={} report={}{}{}",
                u(sel, "ops_count").unwrap_or(0),
                sel.get("tensors_touched").and_then(|v| match v { J::Arr(a) => Some(a.len()), _ => None }).unwrap_or(0),
                u(sel, "total_bytes").unwrap_or(0),
                journal,
                verified,
                rp.map(|p| p.display().to_string()).unwrap_or_else(|| "-".into()),
                cell_note,
                tape_note,
            );
        }
        let scope = if op == "modify" {
            format!("{}@{}+{}", s(sel, "tensor"), u(sel, "offset_in_tensor").unwrap_or(0), u(sel, "len").unwrap_or(0))
        } else {
            format!("{}records", u(sel, "records_undone").unwrap_or(0))
        };
        let verified = matches!(out.get("verified"), Some(J::Bool(true)));
        return format!(
            "RESULT status=ok op={op} file={} scope={} journal={} verified={} report={}{}{}",
            s(out, "path"), scope, journal, verified, rp.map(|p| p.display().to_string()).unwrap_or_else(|| "-".into()), cell_note, tape_note,
        );
    }
    if op == "taskvec" || op == "compose" {
        let verified = matches!(out.get("verified"), Some(J::Bool(true)));
        let moved = u(sel, "tensors_changed")
            .or_else(|| u(sel, "tensors_transplanted"))
            .unwrap_or(0);
        let lam = sel.get("lambda").and_then(|v| v.as_f64());
        let lam_txt = lam.map(|l| format!(" lambda={l}")).unwrap_or_default();
        let ident = u(sel, "tensors_identical").map(|x| format!(" identical={x}")).unwrap_or_default();
        let exact_txt = match sel.get("exactness_at_lambda1") {
            Some(e) => {
                let on = matches!(e.get("applied"), Some(J::Bool(true)));
                if on {
                    format!(" exact1={}/{}", e.get("tensors_exact").and_then(|v| v.as_u64()).unwrap_or(0), e.get("tensors_checked").and_then(|v| v.as_u64()).unwrap_or(0))
                } else {
                    String::new()
                }
            }
            None => String::new(),
        };
        return format!(
            "RESULT status=ok op={op} output={} output_sha256={}{} moved={moved}{ident}{exact_txt} verified={verified} report={}{}{}",
            s(out, "path"),
            s(out, "sha256"),
            lam_txt,
            rp.map(|p| p.display().to_string()).unwrap_or_else(|| "-".into()),
            cell_note,
            tape_note,
        );
    }
    let experts = u(sel, "kept_count")
        .or_else(|| u(sel, "expert"))
        .or_else(|| u(out, "expert_count"))
        .map(|x| x.to_string())
        .unwrap_or_else(|| "?".into());
    let verified = matches!(out.get("verified"), Some(J::Bool(true)));
    format!(
        "RESULT status=ok op={op} output={} output_sha256={} experts={experts} pattern={} layers={} method={} verified={} report={}{}{}",
        s(out, "path"),
        s(out, "sha256"),
        s(sel, "pattern"),
        u(sel, "moe_layers").unwrap_or(0),
        s(&outcome.journal, "method"),
        verified,
        rp.map(|p| p.display().to_string()).unwrap_or_else(|| "-".into()),
        cell_note,
        tape_note,
    )
}

fn finish_op(o: &Opts, outcome: OpOutcome, started_utc: &str, t0: &Instant, argv: &[String], thermal: J, witness_suppressed: bool) -> RunResult {
    let op = outcome.op.to_string();
    let rp = resolve_report_path(o);
    let mut rep = report::assemble(&outcome, started_utc, t0, argv, vec![("thermal_precheck", thermal), ("witness", witness_fields(o, rp.as_deref()))]);
    rep = add_key(&rep, "schema", J::Str(SCHEMA.into())); // defensive: schema stays first
    let text = match &rp {
        Some(p) => report::write_report_file(&rep, p).map_err(|e| forge_err(&op, e))?,
        None => report::report_text(&rep),
    };
    let (mut cell_note, mut tape_note) = (String::new(), String::new());
    if !witness_suppressed && (o.cell || o.tape.is_some()) {
        let (c, t) = emit_witness_capture(&rep, &text, o, argv, rp.as_deref()).map_err(|e| forge_err(&op, e))?;
        cell_note = c;
        tape_note = t;
    } else if witness_suppressed && (o.cell || o.tape.is_some()) {
        tape_note = " witness=deferred-to-energy-outer".to_string();
    }
    let line = result_line(&op, &outcome, rp.as_deref(), &cell_note, &tape_note);
    if o.json {
        print!("{text}");
        let _ = std::io::stdout().flush();
        eprintln!("{line}");
    } else {
        println!("expert-forge {VERSION} {SCHEMA} {op}");
        let outp = outcome.output.get("path").and_then(|v| v.as_str()).unwrap_or("?");
        let osha = outcome.output.get("sha256").and_then(|v| v.as_str()).unwrap_or("?");
        let isizeb = outcome.output.get("size_bytes").and_then(|v| v.as_u64()).unwrap_or(0);
        println!("output: {outp}");
        println!("  sha256 {osha}");
        println!("  bytes {isizeb}");
        println!("  journal method {}", outcome.journal.get("method").and_then(|v| v.as_str()).unwrap_or("?"));
        if let Some(p) = &rp {
            println!("report: {}", p.display());
        }
        println!("{line}");
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_shrink(o: &Opts, op_name: &'static str, argv: &[String], witness_suppressed: bool) -> RunResult {
    let op = op_name.to_string();
    let file = o.files.first().map(PathBuf::from).ok_or_else(|| err(&op, format!("{op_name} needs an input GGUF path")))?;
    let output = o.output.clone().ok_or_else(|| err(&op, format!("{op_name} needs -o/--output")))?;
    let g = GgufFile::open(&file).map_err(|e| err(&op, format!("{}: {e}", file.display())))?;
    let c = census(&g);
    let max_ram = o.max_ram_mib.unwrap_or(DEFAULT_MAX_RAM_MIB).saturating_mul(1 << 20);
    let thermal = report::thermal_precheck(o.max_temp.unwrap_or(DEFAULT_MAX_TEMP)).map_err(|e| forge_err(&op, e))?;
    let t0 = Instant::now();
    let started_utc = report::utc_now();
    let inline_label = |s: &str| -> String {
        if s.trim_start().starts_with('{') || s.trim_start().starts_with('[') { "inline".to_string() } else { format!("file:{s}") }
    };
    let outcome = match (op_name, o.rosters.as_deref(), o.layer) {
        ("prune", Some(rs), None) => {
            // 0.2 headline: per-layer rosters (the prune-demo proved one-layer
            // evidence must not be extrapolated uniformly across 48 layers).
            let (map, declared) = ops::parse_rosters(rs).map_err(|e| forge_err(&op, e))?;
            let absent = match (&o.absent, declared) {
                (Some(s), _) => ops::parse_absent(s).map_err(|e| forge_err(&op, e))?,
                (None, Some(d)) => d,
                (None, None) => ops::AbsentPolicy::Untouched,
            };
            let flat = if absent == ops::AbsentPolicy::Flat {
                let src = o.scores.clone().ok_or_else(|| err(&op, "--absent flat needs --scores for the layers the roster file omits"))?;
                let k = o.keep_top.ok_or_else(|| err(&op, "--absent flat needs --keep-top for the layers the roster file omits"))?;
                let sc = ops::parse_scores(&src).map_err(|e| forge_err(&op, e))?;
                Some((sc, k))
            } else {
                None
            };
            let plans = ops::build_roster_plans(&c, &map, absent, flat.as_ref().map(|(sc, k)| (&*sc, *k)), o.keep_top).map_err(|e| forge_err(&op, e))?;
            let mut extra: Vec<(&'static str, J)> = vec![
                ("rosters_source", J::Str(inline_label(rs))),
                ("absent_policy", J::Str(absent.as_str().to_string())),
                ("scoring_note", J::Str("per-layer rosters supplied by the caller; expert-forge ranked nothing (no scoring model ran here)".into())),
            ];
            if let Some(src) = &o.scores {
                extra.push(("scores_source", J::Str(inline_label(src))));
            }
            if let Some(k) = o.keep_top {
                extra.push(("keep_top", J::num_u(k as u64)));
            }
            ops::shrink_file_planned(&file, Path::new(&output), &plans, "rosters", op_name, extra, o.spot_all, max_ram).map_err(|e| forge_err(&op, e))?
        }
        ("prune", None, None) => {
            let k = o.keep_top.ok_or_else(|| err(&op, "prune needs --keep-top K --scores FILE|JSON (flat) or --rosters FILE|JSON (per-layer)"))?;
            let src = o.scores.clone().ok_or_else(|| err(&op, "prune needs --scores FILE|inline-json (expert-forge does not compute importance itself)"))?;
            let scores = ops::parse_scores(&src).map_err(|e| forge_err(&op, e))?;
            let n = ops::flat_uniform(&c).map_err(|e| forge_err(&op, e))?;
            let missing: Vec<usize> = (0..n).filter(|i| !scores.contains_key(i)).collect();
            if !missing.is_empty() {
                return Err(err(&op, format!("scores must cover every expert 0..{n}; missing {missing:?}")));
            }
            if k == 0 || k > n {
                return Err(err(&op, format!("--keep-top {k} out of range (file has {n} experts; pruning everything is not a thing)")));
            }
            let keep = ops::top_k(&scores, k);
            let label = inline_label(&src);
            let extra = vec![
                ("scores_source", J::Str(label)),
                ("keep_top", J::num_u(k as u64)),
                ("scoring_note", J::Str("importance scores supplied by the caller; expert-forge only ranked them (no scoring model ran here)".into())),
            ];
            ops::shrink_file(&file, Path::new(&output), &keep, op_name, extra, o.spot_all, max_ram).map_err(|e| forge_err(&op, e))?
        }
        ("extract", None, Some(layer)) => {
            // single-layer targeting: prune ONLY blk.N to the listed experts,
            // every other layer untouched (no extrapolation).
            if o.experts.is_empty() {
                return Err(err(&op, "extract --layer needs at least one --expert E[,E...]"));
            }
            let found = c.layers.iter().find(|l| l.layer as usize == layer);
            let lc = match found {
                Some(x) => x,
                None => return Err(err(&op, format!("layer {layer} not found in file (MoE layers: {:?})", c.layers.iter().map(|l| l.layer).collect::<Vec<_>>())))
            };
            let n = lc.n_experts.ok_or_else(|| err(&op, format!("layer {layer} has no usable expert evidence")))?;
            if let Some(&bad) = o.experts.iter().find(|e| **e >= n) {
                return Err(err(&op, format!("expert {bad} out of range for layer {layer} (0..{n})")));
            }
            let mut entry = ops::RosterEntry::default();
            entry.keep = Some(o.experts.clone());
            let mut map = std::collections::BTreeMap::new();
            map.insert(layer as u32, entry);
            let plans = ops::build_roster_plans(&c, &map, ops::AbsentPolicy::Untouched, None, None).map_err(|e| forge_err(&op, e))?;
            let extra = vec![
                ("target_layer", J::num_u(layer as u64)),
                ("rosters_source", J::Str(format!("extract --layer {layer}"))),
            ];
            ops::shrink_file_planned(&file, Path::new(&output), &plans, "rosters", op_name, extra, o.spot_all, max_ram).map_err(|e| forge_err(&op, e))?
        }
        ("extract", None, None) => {
            if o.experts.is_empty() {
                return Err(err(&op, "extract needs at least one --expert E[,E...]"));
            }
            ops::shrink_file(&file, Path::new(&output), &o.experts, op_name, vec![], o.spot_all, max_ram).map_err(|e| forge_err(&op, e))?
        }
        ("extract", Some(_), _) => return Err(err(&op, "extract --rosters is prune's form; for extract use --layer L --expert E...")),
        ("prune", Some(_), Some(_)) => return Err(err(&op, "--layer is for extract; prune targets layers inside the roster file")),
        _ => return Err(err(&op, "unreachable")),
    };
    finish_op(o, outcome, &started_utc, &t0, argv, thermal, witness_suppressed)
}

fn cmd_glue(o: &Opts, argv: &[String], witness_suppressed: bool) -> RunResult {
    let op = "glue".to_string();
    let base = o.files.first().map(PathBuf::from).ok_or_else(|| err(&op, "glue needs BASE DONOR paths"))?;
    let donor = o.files.get(1).map(PathBuf::from).ok_or_else(|| err(&op, "glue needs a DONOR path (second positional)"))?;
    if o.experts.len() != 1 {
        return Err(err(&op, "glue needs exactly one --expert E (multi-expert maps are 0.2 scope)"));
    }
    let output = o.output.clone().ok_or_else(|| err(&op, "glue needs -o/--output"))?;
    let thermal = report::thermal_precheck(o.max_temp.unwrap_or(DEFAULT_MAX_TEMP)).map_err(|e| forge_err(&op, e))?;
    let t0 = Instant::now();
    let started_utc = report::utc_now();
    let outcome = ops::glue_file(
        &base,
        &donor,
        o.experts[0],
        Path::new(&output),
        o.max_replace_mib.unwrap_or(DEFAULT_MAX_REPLACE_MIB).saturating_mul(1 << 20),
        o.stage_bytes,
    )
    .map_err(|e| forge_err(&op, e))?;
    // record the explicit --from-donor marker (direction was already donor->base)
    let mut outcome = outcome;
    if o.from_donor {
        if let J::Obj(m) = &mut outcome.selection {
            m.push(("from_donor".to_string(), J::Bool(true)));
        }
    }
    finish_op(o, outcome, &started_utc, &t0, argv, thermal, witness_suppressed)
}

fn cmd_modify(o: &Opts, argv: &[String], witness_suppressed: bool) -> RunResult {
    if o.ops.is_some() {
        return cmd_modify_batch(o, argv, witness_suppressed);
    }
    let op = "modify".to_string();
    let file = o.files.first().map(PathBuf::from).ok_or_else(|| err(&op, "modify needs a target GGUF path"))?;
    let tensor = o.tensor.clone().ok_or_else(|| err(&op, "modify needs --tensor NAME (or --ops FILE)"))?;
    let offset = o.offset.ok_or_else(|| err(&op, "modify needs --offset O (bytes, tensor-relative)"))?;
    let bsrc = o.bytes.clone().ok_or_else(|| err(&op, "modify needs --bytes HEX|@FILE"))?;
    let bytes = ops::parse_bytes_arg(&bsrc).map_err(|e| forge_err(&op, e))?;
    let journal = ops::modify_journal_path(&file, o.journal.as_deref().map(Path::new), o.backup.as_deref().map(Path::new)).map_err(|e| forge_err(&op, e))?;
    let thermal = report::thermal_precheck(o.max_temp.unwrap_or(DEFAULT_MAX_TEMP)).map_err(|e| forge_err(&op, e))?;
    let t0 = Instant::now();
    let started_utc = report::utc_now();
    let outcome = ops::modify_file(&file, &tensor, offset, &bytes, &journal, o.sha).map_err(|e| forge_err(&op, e))?;
    // anchor the report on the ACTUAL journal path (--backup/--journal aware)
    let mut oc = o.clone();
    oc.journal = Some(journal.display().to_string());
    finish_op(&oc, outcome, &started_utc, &t0, argv, thermal, witness_suppressed)
}

fn cmd_modify_batch(o: &Opts, argv: &[String], witness_suppressed: bool) -> RunResult {
    let op = "modify".to_string();
    let file = o.files.first().map(PathBuf::from).ok_or_else(|| err(&op, "modify needs a target GGUF path"))?;
    let src = o.ops.clone().ok_or_else(|| err(&op, "--ops missing"))?;
    let (_label, ops) = ops::parse_ops_file(&src).map_err(|e| forge_err(&op, e))?;
    let journal = ops::modify_journal_path(&file, o.journal.as_deref().map(Path::new), o.backup.as_deref().map(Path::new)).map_err(|e| forge_err(&op, e))?;
    let thermal = report::thermal_precheck(o.max_temp.unwrap_or(DEFAULT_MAX_TEMP)).map_err(|e| forge_err(&op, e))?;
    let t0 = Instant::now();
    let started_utc = report::utc_now();
    let outcome = ops::modify_ops_file(&file, &ops, &journal, o.sha).map_err(|e| forge_err(&op, e))?;
    let mut oc = o.clone();
    oc.journal = Some(journal.display().to_string());
    finish_op(&oc, outcome, &started_utc, &t0, argv, thermal, witness_suppressed)
}

fn cmd_taskvec(o: &Opts, argv: &[String], witness_suppressed: bool) -> RunResult {
    let op = "taskvec".to_string();
    let base = o.files.first().map(PathBuf::from).ok_or_else(|| err(&op, "taskvec needs BASE TARGET paths"))?;
    let target = o.files.get(1).map(PathBuf::from).ok_or_else(|| err(&op, "taskvec needs a TARGET path (second positional)"))?;
    let output = o.output.clone().ok_or_else(|| err(&op, "taskvec needs -o/--output"))?;
    let lambda = o.lambda.unwrap_or(1.0);
    let thermal = report::thermal_precheck(o.max_temp.unwrap_or(DEFAULT_MAX_TEMP)).map_err(|e| forge_err(&op, e))?;
    let t0 = Instant::now();
    let started_utc = report::utc_now();
    let outcome = ops::taskvec_file(
        &base,
        &target,
        Path::new(&output),
        lambda,
        &o.tensors,
        &o.layers,
        o.max_replace_mib.unwrap_or(DEFAULT_MAX_REPLACE_MIB).saturating_mul(1 << 20),
    )
    .map_err(|e| forge_err(&op, e))?;
    finish_op(o, outcome, &started_utc, &t0, argv, thermal, witness_suppressed)
}

fn cmd_compose(o: &Opts, argv: &[String], witness_suppressed: bool) -> RunResult {
    let op = "compose".to_string();
    let base = o.files.first().map(PathBuf::from).ok_or_else(|| err(&op, "compose needs BASE GGUF and a WEIGHT-DIFF REPORT path"))?;
    let rep = o.files.get(1).map(PathBuf::from).ok_or_else(|| err(&op, "compose needs a weight-diff/v1 report path (second positional)"))?;
    let output = o.output.clone().ok_or_else(|| err(&op, "compose needs -o/--output"))?;
    let thermal = report::thermal_precheck(o.max_temp.unwrap_or(DEFAULT_MAX_TEMP)).map_err(|e| forge_err(&op, e))?;
    let t0 = Instant::now();
    let started_utc = report::utc_now();
    let outcome = ops::compose_file(&base, &rep, Path::new(&output)).map_err(|e| forge_err(&op, e))?;
    finish_op(o, outcome, &started_utc, &t0, argv, thermal, witness_suppressed)
}
fn cmd_undo(o: &Opts, argv: &[String], witness_suppressed: bool) -> RunResult {
    let op = "undo".to_string();
    let journal = o.files.first().map(PathBuf::from).ok_or_else(|| err(&op, "undo needs a JOURNAL path (positional)"))?;
    let file = o.file.clone().map(PathBuf::from).ok_or_else(|| err(&op, "undo needs --file GGUF (journal records store offsets, not paths)"))?;
    let thermal = report::thermal_precheck(o.max_temp.unwrap_or(DEFAULT_MAX_TEMP)).map_err(|e| forge_err(&op, e))?;
    let t0 = Instant::now();
    let started_utc = report::utc_now();
    let outcome = ops::undo_file(&journal, &file, o.sha).map_err(|e| forge_err(&op, e))?;
    finish_op(o, outcome, &started_utc, &t0, argv, thermal, witness_suppressed)
}

fn cmd_inventory(o: &Opts, argv: &[String], witness_suppressed: bool) -> RunResult {
    let op = "inventory".to_string();
    let file = o.files.first().map(PathBuf::from).ok_or_else(|| err(&op, "inventory needs a GGUF path"))?;
    let t0 = Instant::now();
    let started_utc = report::utc_now();
    let g = GgufFile::open(&file).map_err(|e| err(&op, format!("{}: {e}", file.display())))?;
    let c = census(&g);
    let ms = t0.elapsed().as_millis() as u64;
    let (sha, size) = if o.sha {
        let (s, z) = ops::sha256_file(&file).map_err(|e| err(&op, format!("sha256: {e}")))?;
        (J::Str(s), z)
    } else {
        (J::Null, g.file_size())
    };
    let anomalies: usize = c.layers.iter().map(|l| l.anomalies.len()).sum();
    let no_moe = c.layers.is_empty();
    let findings = no_moe || !c.mismatches.is_empty() || anomalies > 0;
    let honesty = vec![
        "census is exact: full tensor-directory scan, metadata-only; no tensor data read, nothing sampled".to_string(),
        if o.sha {
            "whole-file sha256 computed (--sha)".to_string()
        } else {
            "whole-file sha256 NOT computed (pass --sha; hashing reads the entire file)".to_string()
        },
        "naming patterns follow moe-scan 0.1.0 discovery (packed_3d / per_expert / shexp / gpt-oss expert-bias); unknown names count as non-MoE, never guessed".to_string(),
    ];
    let rep = J::obj(vec![
        ("schema", J::Str(SCHEMA.into())),
        ("tool", J::obj(vec![("name", J::Str("expert-forge".into())), ("version", J::Str(VERSION.into()))])),
        ("op", J::Str("inventory".into())),
        ("command", J::Arr(argv.iter().skip(1).cloned().map(J::Str).collect())),
        ("started_utc", J::Str(started_utc)),
        ("elapsed_ms", J::num_u(ms)),
        ("inputs", J::Arr(vec![J::obj(vec![
            ("path", J::Str(file.display().to_string())),
            ("size_bytes", J::num_u(size)),
            ("sha256", sha),
        ])])),
        ("census", census_value(&c)),
        ("status", J::Str(if no_moe { "no_moe".into() } else if findings { "findings".into() } else { "ok".into() })),
        ("energy", J::Null),
        ("honesty", J::Arr(honesty.into_iter().map(J::Str).collect())),
    ]);
    let rp = resolve_report_path(o);
    let mut cell_note = String::new();
    let mut tape_note = String::new();
    if let Some(p) = &rp {
        report::write_report_file(&rep, p).map_err(|e| err(&op, e.to_string()))?;
    }
    if !witness_suppressed && (o.cell || o.tape.is_some()) {
        let (c2, t2) = emit_witness_capture(&rep, &report::report_text(&rep), o, argv, rp.as_deref()).map_err(|e| err(&op, e.to_string()))?;
        cell_note = c2;
        tape_note = t2;
    }
    let experts_per_layer = c.layers.first().and_then(|l| l.n_experts).unwrap_or(0);
    let pattern = c.layers.first().map(|l| l.pattern.as_str()).unwrap_or("none");
    let status = if no_moe { "no-moe" } else if findings { "findings" } else { "ok" };
    let code: u8 = if findings { 1 } else { 0 };
    let rp_txt = rp.map(|p| p.display().to_string()).unwrap_or_else(|| "-".into());
    let line = format!(
        "RESULT status={status} op=inventory file={} layers={} experts_per_layer={experts_per_layer} pattern={pattern} mismatches={} anomalies={anomalies} elapsed_ms={ms} report={rp_txt}{cell_note}{tape_note}",
        file.display(),
        c.layers.len(),
        c.mismatches.len(),
    );
    if o.json {
        print!("{}", report::report_text(&rep));
        let _ = std::io::stdout().flush();
        eprintln!("{line}");
    } else {
        println!("expert-forge {VERSION} {SCHEMA} inventory");
        println!("file:   {} ({} tensors, arch {:?}, alignment {})", file.display(), c.tensor_count, c.architecture, c.alignment);
        if no_moe {
            println!("        no MoE expert tensors found (non-MoE tensors: {})", c.non_moe_tensors);
        }
        for l in &c.layers {
            let roles: Vec<String> = l.roles.values().map(|r| format!("{}:{}x/{}B{}", r.role.as_str(), r.n_tensors, r.byte_len.unwrap_or(0), r.bytes_per_expert.map(|b| format!("/{b}B-each")).unwrap_or_default())).collect();
            println!("blk.{:<3} pattern={:<10} experts={:<4} {}", l.layer, l.pattern.as_str(), l.n_experts.map(|x| x.to_string()).unwrap_or_else(|| "?".into()), roles.join(" "));
            for an in &l.anomalies {
                println!("      ANOMALY {an}");
            }
        }
        for mm in &c.mismatches {
            println!("MISMATCH {mm}");
        }
        println!("{line}");
    }
    Ok(ExitCode::from(code))
}